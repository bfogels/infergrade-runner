"""Give a finished file its name without ever replacing what is at that name, on disks with hard links and on those without.

A check whether the name is free and a rename after it leave a moment in which somebody else can take the name, and a rename then replaces their file.
So each way here is one step that fails where the name is taken: a hard link, else a rename that the system itself refuses, else a file that is created
only if there is none (`O_EXCL`), which is filled and read back.
"""
from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path
import shutil
import sys

from . import pinned_files

# "This filesystem has no hard links", as link(2) says it: ENOTSUP on macOS (exFAT, FAT, SMB), EPERM on Linux (the kernel's answer where a filesystem has no such
# operation), and EOPNOTSUPP or ENOSYS from network and FUSE filesystems, which pass on what their server says. EPERM has other causes too, such as a protected
# file. That is no danger, because no way below can replace anything. Any other error, such as a full or a broken disk, is no reason to try another way.
NO_LINKS = frozenset((errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.ENOSYS))
NO_LINKS_ON_WINDOWS = (1, 50)  # ERROR_INVALID_FUNCTION and ERROR_NOT_SUPPORTED, from CreateHardLink on FAT and exFAT
# "No rename without replacing here": renamex_np gives ENOTSUP, renameat2 EINVAL for a filesystem that does not know the flag, and ENOSYS is a kernel before it.
NO_SUCH_RENAME = frozenset((errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS))


def rename_exclusive(source: Path, target: Path) -> bool:
    """Rename where the target does not exist, in one step of the system's. False: this system or filesystem has no such rename, and nothing was done."""
    if os.name == "nt":
        os.rename(source, target)  # there it never replaces: MoveFileExW without MOVEFILE_REPLACE_EXISTING
        return True
    names, call = (os.fsencode(source), os.fsencode(target)), None
    try:
        library = ctypes.CDLL(None, use_errno=True)
        if sys.platform == "darwin":
            call, given = library.renamex_np, (*names, 0x4)  # RENAME_EXCL
            call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        elif sys.platform.startswith("linux"):
            call, given = library.renameat2, (-100, names[0], -100, names[1], 0x1)  # AT_FDCWD, RENAME_NOREPLACE
            call.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    except (OSError, AttributeError):
        return False
    if call is None:
        return False
    call.restype = ctypes.c_int
    ctypes.set_errno(0)
    if call(*given) == 0:
        return True
    number = ctypes.get_errno()
    if number in NO_SUCH_RENAME:
        return False
    raise OSError(number, os.strerror(number), str(target))  # FileExistsError where the name is taken


def _copy_exclusive(source: Path, target: Path, sha256: str, size: int) -> None:
    """A copy under a name that nobody has. What this call created is removed again if it does not become the file, and nothing else ever is."""
    made = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    held, whole = os.dup(made), False  # as long as it is open, no other file gets this one's number
    try:
        with os.fdopen(made, "wb") as there, source.open("rb") as here:
            shutil.copyfileobj(here, there, 1 << 20)
            there.flush()
            os.fsync(there.fileno())
        if not pinned_files.is_this_file(target, sha256, size):
            raise OSError(errno.EIO, "the copy is not the file")
        whole = True
    finally:
        try:
            ours = not whole and os.path.samestat(os.lstat(target), os.fstat(held))
        except OSError:
            ours = False
        os.close(held)
        if ours:
            os.unlink(target)
    source.unlink()


def place(source: Path, target: Path, sha256: str, size: int) -> None:
    """Move the finished file to its name. FileExistsError if other data has that name, which then stays as it is. Any other OSError: nothing was moved.

    If the same file came to that name meanwhile, that is as good, and the source is removed.
    """
    try:
        try:
            os.link(source, target)
        except FileExistsError:
            raise
        except OSError as error:
            if error.errno not in NO_LINKS and getattr(error, "winerror", None) not in NO_LINKS_ON_WINDOWS:
                raise
        else:
            source.unlink()
            return
        if not rename_exclusive(source, target):
            _copy_exclusive(source, target, sha256, size)
    except FileExistsError:
        if not pinned_files.is_this_file(target, sha256, size):
            raise
        source.unlink()
