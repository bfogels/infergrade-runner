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
  ``utils.write_json`` which follows the process umask. ``mode=None`` keeps
  the permissions ``open(path, "w")`` would have left: an existing regular
  target keeps its permission bits (setuid, setgid and sticky are dropped),
  except that a group change limits both group and other access to their
  intersection. A new target gets ``0o666`` masked by the current umask, read from a
  throwaway probe created exclusively without following symlinks (the process
  umask is never changed). Ownership, ACLs and extended attributes of an
  existing target are not copied: the replacement is a new file owned by the
  writing process. On Windows ``mode=None`` applies no chmod at all.
"""

from __future__ import annotations

import errno
import json
import os
import re
import secrets
import stat
import tempfile
import time
from typing import Any, Optional

__all__ = ["dumps_like_write_json", "is_unfinished_write", "write_json_atomic"]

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


def _umask_mode(directory: str) -> int:
    """Permission bits a new file gets from ``open(..., "w")`` here, without touching the process umask."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    for _ in range(100):
        probe = os.path.join(directory, ".infergrade-mode-probe.%s.tmp" % secrets.token_hex(8))
        try:
            fd = os.open(probe, flags, 0o666)
        except FileExistsError:
            continue
        try:
            return stat.S_IMODE(os.fstat(fd).st_mode) & 0o777
        finally:
            os.close(fd)
            try:
                os.unlink(probe)
            except OSError:
                pass  # a stray dot-prefixed .tmp probe is never read as a document
    raise FileExistsError(errno.EEXIST, "could not create a unique permission probe", directory)


def _bundle_mode(path: str, directory: str, replacement_gid: int) -> int:
    """Keep ordinary bundle permissions without copying special bits or expanding group access."""
    try:
        existing = os.lstat(path)
    except FileNotFoundError:
        existing = None
    if existing is not None and stat.S_ISREG(existing.st_mode):
        mode = existing.st_mode & 0o777
        if existing.st_gid != replacement_gid:
            # Members of either group can move between the group and other
            # classes. Only carry forward permissions already shared by both.
            shared = (mode >> 3) & mode & 0o7
            return (mode & 0o700) | (shared << 3) | shared
        return mode
    return _umask_mode(directory)  # absent target or a symlink (replaced, never followed)


def is_unfinished_write(path: "os.PathLike[str]", name: str) -> bool:
    """Whether this is a temporary file that ``write_json_atomic`` left for the target ``name`` in the same folder, when it was killed before the replace.

    Known by the exact name that it gives one (``tempfile.mkstemp`` puts eight characters between prefix and suffix), and only if it is a
    regular file. What is in it was never the document, so nobody may read it as one.
    """
    path = os.fspath(path)
    if not re.fullmatch(re.escape("." + name + ".") + r"[a-z0-9_]{8}\.tmp", os.path.basename(path)):
        return False
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def write_json_atomic(path: str, payload: Any, *, durable: bool = False, mode: Optional[int] = 0o600) -> None:
    """Replace ``path`` with ``payload`` serialized as ``utils.write_json`` does, atomically.

    Serialization errors are raised before any file is touched. Write, flush,
    close and replace errors remove the temporary file and are re-raised with
    the target unchanged.
    """
    text = dumps_like_write_json(payload)
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    posix = hasattr(os, "fchmod")
    fd, temporary = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=directory)
    try:
        try:
            if posix:
                if mode is None:
                    mode = _bundle_mode(path, directory, os.fstat(fd).st_gid)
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
        if not posix and mode is not None:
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
