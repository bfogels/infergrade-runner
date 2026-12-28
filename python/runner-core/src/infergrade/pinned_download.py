"""Fetch files that are pinned by their SHA-256, and wait patiently for a host that is busy.

The content of such a file never changes, so a host that answers "too many requests" is a reason to wait and not a reason to fail.
What is accepted does not depend on the number of tries: size and digest are checked once, after the last byte, and a file that
differs is refused and not fetched again. The build scripts use this too, so it needs the standard library alone.

No request made here carries a token. It names no user and no machine.

`INFERGRADE_PINNED_DOWNLOADS_DIR` names a folder that keeps what was fetched, each file under its own SHA-256. CI saves that folder
between runs. A kept file is read and checked like one that was just fetched, and one that differs is passed over.
"""
from __future__ import annotations

import argparse
import contextlib
import email.utils
import hashlib
import http.client
import os
from pathlib import Path
import random
import re
import socket
import ssl
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Optional, Sequence
import urllib.error
import urllib.parse
import urllib.request

from .tls import verified_https_context

PAUSES = (4, 8, 16, 32)  # seconds between the five tries, a minute in all. Longer where the server asks for it
LONGEST_RETRY_AFTER = 60  # seconds. A server that asks for a longer wait is left alone: never ask again sooner than it said
KEPT_IN = "INFERGRADE_PINNED_DOWNLOADS_DIR"
LARGEST_KEPT = 64 << 20  # bytes. Datasets and models of hundreds of megabytes would push everything else out of CI's cache


class NotThePinnedFile(ValueError):
    """What came is not the file. Asking again would bring the same."""


# When to ask again --------------------------------------------------------------------------------------

def asked_wait(error: BaseException) -> Optional[float]:
    """The seconds for which a server asked to be left alone in `Retry-After`, a number or a date. 0 if it did not ask, None if it cannot be read."""
    said = (error.headers or {}).get("Retry-After") if isinstance(error, urllib.error.HTTPError) else None
    if said is None:
        return 0
    if re.fullmatch(r"\s*[0-9]{1,9}\s*", said):
        return int(said)
    try:
        return max(0.0, email.utils.parsedate_to_datetime(said).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return None


def _may_pass(error: BaseException) -> bool:
    """Whether the same question can have another answer in a minute."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (408, 425, 429) or 500 <= error.code < 600 and error.code not in (501, 505)
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    return isinstance(reason, (TimeoutError, socket.timeout, ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ssl.SSLEOFError,
                               http.client.IncompleteRead)) or (isinstance(reason, socket.gaierror) and reason.errno == socket.EAI_AGAIN)


def _jitter(pause: float) -> float:
    """Up to a quarter more, so that jobs which were refused together do not come back together."""
    return random.uniform(0, pause / 4)


def wait_after(error: BaseException, pause: float, longest: float = LONGEST_RETRY_AFTER) -> Optional[float]:
    """The seconds to wait before the next try, `pause` or what the server asks for if that is longer. None: there is no use in another try."""
    asked = asked_wait(error)
    if not _may_pass(error) or asked is None or asked > longest:
        return None
    return max(pause, asked) + _jitter(pause)


def retrying(get: Callable[[], Any], pauses: Sequence[float] = PAUSES, ended: Optional[threading.Event] = None) -> Any:
    """What `get` returns, which fetches something from its start. Asked again after a pause where the host is busy or the connection
    broke, and the last failure is raised as it came. `ended` is set when nobody waits for it any more."""
    for pause in (*pauses, None):
        try:
            return get()
        except (OSError, http.client.HTTPException) as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            wait = None if pause is None else wait_after(error, pause)
            if wait is None:
                raise
            if ended is None:
                time.sleep(wait)
            elif ended.wait(wait):
                raise


def check_whole(response: Any, got: int, limit: int) -> None:
    """A connection that closes early looks like the end of the file. ConnectionResetError if fewer bytes came than the server announced,
    of the `limit` that were wanted."""
    announced = str((getattr(response, "headers", None) or {}).get("Content-Length") or "").strip()
    if announced.isdecimal() and got < min(int(announced), limit):
        raise ConnectionResetError("the connection closed after %d of %s bytes" % (got, announced))


# What an earlier run fetched ----------------------------------------------------------------------------

def _folder() -> Optional[Path]:
    named = os.environ.get(KEPT_IN)
    return Path(named).expanduser() if named else None


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def kept(sha256: str) -> Optional[bytes]:
    """The file with this digest, if an earlier run left a sound copy. The bytes returned are the ones that were checked."""
    folder = _folder()
    with contextlib.suppress(OSError):
        if folder and (folder / sha256).stat().st_size <= LARGEST_KEPT:
            data = (folder / sha256).read_bytes()
            return data if hashlib.sha256(data).hexdigest() == sha256 else None
    return None


def keep(sha256: str, data: bytes) -> None:
    """Keep a file whose digest was checked, where a folder is named for that. Failing to is no reason to fail."""
    folder = _folder()
    if not folder or len(data) > LARGEST_KEPT:
        return
    with contextlib.suppress(OSError):
        folder.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=str(folder), prefix=".keeping-")
        try:
            with os.fdopen(handle, "wb") as partial:
                partial.write(data)
            os.replace(name, folder / sha256)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(name)


# One file to disk ---------------------------------------------------------------------------------------

class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        _https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _https(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.username is not None or parts.password is not None:
        raise ValueError("pinned files are fetched over https and without a login")


def _open(url: str, timeout: float) -> Any:
    opener = urllib.request.build_opener(_HttpsOnly(), urllib.request.HTTPSHandler(context=verified_https_context(url)))
    return opener.open(urllib.request.Request(url, headers={"User-Agent": "infergrade-pinned-download/1"}), timeout=timeout)


def download(url: str, target: Path, sha256: str, size: Optional[int] = None, most: Optional[int] = None, timeout: float = 60) -> None:
    """Put one pinned file at `target`, in place of whatever is there. `size` is its exact size, or `most` the largest that it may have.

    NotThePinnedFile if other bytes came. A failure leaves `target` as it was.
    """
    _https(url)
    limit = size if size is not None else most
    if limit is None:
        raise ValueError("a pinned file needs a size or a bound")
    target = Path(target)
    partial = target.with_name(target.name + ".partial")

    def get() -> int:
        done = 0
        with _open(url, timeout) as response, partial.open("wb") as handle:
            while done <= limit:  # one byte more than may come, to notice it
                block = response.read(min(1 << 20, limit + 1 - done))
                if not block:
                    break
                handle.write(block)
                done += len(block)
            check_whole(response, done, limit + 1)
        return done

    try:
        data = kept(sha256)
        if data is not None:
            partial.write_bytes(data)
            there = len(data)
        else:
            there = retrying(get)
        if there > limit or (size is not None and there != size) or sha256_of(partial) != sha256:
            raise NotThePinnedFile("%s is not the pinned file: its size or SHA-256 differs" % url)
        if data is None and there <= LARGEST_KEPT:
            keep(sha256, partial.read_bytes())
        os.replace(partial, target)
    except http.client.HTTPException as error:  # a reply cut short is no OSError
        raise ConnectionError("%s: %s" % (type(error).__name__, error)) from error
    finally:
        with contextlib.suppress(FileNotFoundError):
            partial.unlink()


def main(arguments: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m infergrade.pinned_download", description="Fetch one file that is pinned by its SHA-256.")
    parser.add_argument("url")
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--most-bytes", type=int, required=True, help="refuse a file larger than this")
    parser.add_argument("--output", type=Path, required=True)
    asked = parser.parse_args(arguments)
    try:
        download(asked.url, asked.output, asked.sha256, most=asked.most_bytes)
    except (OSError, ValueError) as error:
        print("could not fetch %s: %s" % (asked.url, error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
