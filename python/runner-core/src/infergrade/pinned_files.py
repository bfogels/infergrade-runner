"""Where a pinned file goes in a folder that also holds other people's files. Nothing here writes, fetches or removes anything.

A pinned file is known by its size and SHA-256. Its name is only a wish: many repositories name their files alike, and a folder for models is
somebody's own. So a name that holds other data is passed over, and never written over. See `capability_index.fetch`, which asks this under its lock.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

from .public_harness import _sha256_file

MOST_NAMES = 10  # so many names are tried for one file, and then a person has to look


def is_this_file(path: Path, sha256: str, size: int) -> bool:
    """Whether a complete copy of the pinned file is at this path. Only a file of the right size is read."""
    return path.is_file() and path.stat().st_size == size and _sha256_file(path) == sha256


def _names(name: str, sha256: str) -> List[str]:
    """The wished name, then the same with the first 12 digits of the SHA-256, then with a number behind them."""
    end = ".tar.gz" if name.endswith(".tar.gz") else os.path.splitext(name)[1]
    stem = name[:len(name) - len(end)]
    marked = stem if sha256[:12] in stem else "%s-%s" % (stem, sha256[:12])
    return list(dict.fromkeys([name, marked + end, *("%s-%d%s" % (marked, number, end) for number in range(2, MOST_NAMES))]))


def place_for(wished: Path, sha256: str, size: int) -> Tuple[Optional[Path], bool]:
    """The path for this file, and whether it is there already. A name is free only if nothing at all is at it. None: no name is free."""
    paths = [wished.with_name(name) for name in _names(wished.name, sha256)]
    here = next((path for path in paths if is_this_file(path, sha256, size)), None)
    return (here, True) if here else (next((path for path in paths if not os.path.lexists(path)), None), False)


def partial_of(target: Path, sha256: str) -> Path:
    """Where an unfinished download of this very file lies. The SHA-256 is in the name, so that another file's is never continued, cut or removed."""
    return target.with_name("%s%s.partial" % (target.name, "" if sha256[:12] in target.name else "." + sha256[:12]))
