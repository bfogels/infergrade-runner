"""One folder that a run writes large files into, held to be the very same folder from the beginning of the run to its end.

A folder for models is often on a drive that can be taken out. Its path then leads nowhere, or to another folder of that name on another disk, and
a download that goes by the path alone would make it anew there and fill the wrong disk. So the folder is known by what it is and not by its path.
"""
from __future__ import annotations

import os
from pathlib import Path
import stat
from typing import Any, Optional


class Gone(RuntimeError):
    """The folder is not there, or something else is at its path."""


def can_be_made(path: Path) -> bool:
    """Whether nothing is at this path, and a folder could be made there."""
    if os.path.lexists(path):
        return False
    above = next(place for place in path.parents if os.path.lexists(place))
    return above.is_dir() and os.access(above, os.W_OK | os.X_OK)


class KeptFolder:
    """`own`: Runner's own folder, which `make` makes where it is missing. One that a person chose is never made, and neither is a folder above it.

    While it is kept the folder is open, so that the system gives its number to no other one. It cannot be told from its path alone: a link to it is not it."""

    def __init__(self, path: Path, own: bool = False) -> None:
        self.path, self.own = path, own
        self._open: Optional[int] = None
        self._seen: Any = None
        self._take()

    def _take(self) -> None:
        if self._seen is not None:
            return
        try:
            if os.name == "nt":  # a folder cannot be opened there
                self._seen = os.lstat(self.path)
            else:
                self._open = os.open(self.path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
                self._seen = os.fstat(self._open)
        except OSError:
            pass  # not there: `check` says so

    @property
    def to_be_made(self) -> bool:
        """Runner's own folder, and it was not there yet."""
        return self.own and self._seen is None

    def make(self) -> None:
        """Before the first write. Runner's own folder is made if this run has not seen it yet. Any other one has to be there as it was."""
        if self.to_be_made:
            try:
                self.path.mkdir(parents=True, exist_ok=True)
            except OSError:
                raise Gone(str(self.path)) from None
            self._take()
        self.check()

    def check(self) -> None:
        """Before every write. Gone if the path does not lead to the folder that was there at the beginning."""
        try:
            now = os.lstat(self.path)
        except OSError:
            now = None
        if self._seen is None or now is None or not stat.S_ISDIR(now.st_mode) or not os.path.samestat(now, self._seen):
            raise Gone(str(self.path))

    def holds(self, path: Path) -> bool:
        return path == self.path or self.path in path.parents

    def close(self) -> None:
        if self._open is not None:
            os.close(self._open)
            self._open = None

    def __enter__(self) -> "KeptFolder":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
