"""Atomic replacement of one JSON file.

``write_json_atomic(path, payload)`` writes exactly the bytes that
``utils.write_json`` would write, but never leaves a truncated or partially
written target: the document is serialized in memory first, written to a
unique temporary file in the same directory, flushed and closed, and only then
moved over the target with ``os.replace``. Any failure before the replace
leaves the previous target bytes (or its absence) untouched and removes the
temporary file.

Scope and limits:

- One file at a time. Several calls are not a transaction: a crash between
  two calls leaves the first replaced and the second not.
- Without ``durable=True`` the guarantee is against interruption of this
  process (exceptions, Ctrl-C, a killed process): a reader sees the old or
  the new complete document. It is not a power-loss guarantee.
- ``durable=True`` additionally calls ``fsync`` on the file before the
  replace and on the directory after it (POSIX only; skipped where the
  platform cannot open or sync a directory). That narrows the power-loss
  window on common filesystems but cannot promise durability on every
  device: drive write caches (on macOS a full flush needs ``F_FULLFSYNC``),
  network filesystems and some virtualised disks can still lose recent
  writes.
- A hard kill between creating and replacing the temporary file, or a failure
  to remove it after another error, can leave a stray
  ``.<name>.<random>.tmp`` beside the target. It is never read as the target.
  When removal fails, the original error is raised, not the removal error.
- On Windows only, the replace is retried a few times (about 0.4 s in total)
  when it fails with a sharing or lock violation (winerror 32 or 33), which
  scanners and indexers briefly holding the temporary file or target cause.
  Nothing else is retried: not ``ERROR_ACCESS_DENIED`` (winerror 5), which
  Windows also reports for a target held open without delete sharing but
  equally for real permission problems, a read-only target or a directory;
  not any error on other platforms; never cancellation. The old target is
  never deleted and there is no fallback to a direct write.
- New files are created with ``mode`` (private ``0o600`` by default), unlike
  ``utils.write_json`` which follows the process umask.
"""

from __future__ import annotations

import errno
import json
import os
import tempfile
import time
from typing import Any

__all__ = ["dumps_like_write_json", "write_json_atomic"]

_DIRECTORY_SYNC_UNSUPPORTED = {errno.EINVAL, errno.EBADF, errno.EACCES, errno.EPERM,
                               getattr(errno, "ENOTSUP", errno.EINVAL), getattr(errno, "EOPNOTSUPP", errno.EINVAL)}


# Windows sharing (ERROR_SHARING_VIOLATION) and lock (ERROR_LOCK_VIOLATION) violations only.
_WINDOWS_CONTENTION = frozenset({32, 33})
# Sleeps between replace attempts on Windows contention: six attempts, about 0.38 s of waiting at most.
_RETRY_DELAYS = (0.01, 0.02, 0.05, 0.1, 0.2)
_sleep = time.sleep


def _on_windows() -> bool:
    return os.name == "nt"


def _is_windows_contention(exc: OSError) -> bool:
    return getattr(exc, "winerror", None) in _WINDOWS_CONTENTION


def _replace(source: str, target: str) -> None:
    """``os.replace``, retried briefly on Windows sharing or lock violations only."""
    if _on_windows():
        for delay in _RETRY_DELAYS:
            try:
                os.replace(source, target)
                return
            except OSError as exc:
                if not _is_windows_contention(exc):
                    raise
            _sleep(delay)  # KeyboardInterrupt and other BaseExceptions propagate unchanged
    os.replace(source, target)


def dumps_like_write_json(payload: Any) -> str:
    """The text ``utils.write_json`` writes: two-space indent, sorted keys, trailing newline."""
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _sync_directory(directory: str) -> None:
    if os.name == "nt":  # directories cannot be opened for fsync on Windows
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(directory, flags)
    except OSError as exc:
        if exc.errno in _DIRECTORY_SYNC_UNSUPPORTED:
            return
        raise
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _DIRECTORY_SYNC_UNSUPPORTED:
            raise
    finally:
        os.close(fd)


def write_json_atomic(path: str, payload: Any, *, durable: bool = False, mode: int = 0o600) -> None:
    """Replace ``path`` with ``payload`` serialized as ``utils.write_json`` does, atomically.

    Serialization errors are raised before any file is touched. Write, flush,
    close and replace errors remove the temporary file and are re-raised with
    the target unchanged.
    """
    text = dumps_like_write_json(payload)
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=directory)
    try:
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, mode)
            # Text mode with the same encoding and newline handling as open(path, "w", encoding="utf-8").
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(text)
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        if not hasattr(os, "fchmod"):
            os.chmod(temporary, mode)
        _replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass  # keep the original error; a stray temporary file may remain (see module docstring)
        raise
    if durable:
        _sync_directory(directory)
