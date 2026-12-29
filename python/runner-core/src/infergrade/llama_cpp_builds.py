"""Experimental: the llama.cpp builds of the capability index and the public-harness lane, from one table.

`runtime/llama_cpp_index_builds.json` names the one build that a run fetches (`current`) and the builds before it, which a run never fetches but
whose results are still known as made on a pinned build. `scripts/propose_llama_cpp_pin.py` writes it. The builds that Runner installs for
everybody are another list with another pace: `runtime/llama_cpp_native_releases.json` and the signed catalog.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import posixpath
import re
import tarfile
from typing import Any, Dict, Optional

from .paths import runner_root

TABLE = "runtime/llama_cpp_index_builds.json"
MACHINES = {"metal": "macos-aarch64-metal", "cuda": "glibc228-x86_64-cuda", "cpu": "glibc228-x86_64-cpu"}


def table() -> Dict[str, Any]:
    from . import public_harness as lane  # the lane's reader refuses a file with a key given twice
    return lane._load(runner_root() / TABLE)


def current() -> str:
    return table()["current"]


def runtime_id(machine: str, build: Optional[str] = None) -> str:
    """The name that a run records, such as llama-cpp-b13368-macos-aarch64-metal."""
    return "llama-cpp-%s-%s" % (build or current(), MACHINES[machine])


def archive(machine: str, build: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """url, sha256 and size_bytes, and what `programs_in` found in it. None where the build has no archive for this kind of machine yet."""
    found = table()
    one = found["builds"][build or found["current"]]["archives"].get(machine)
    return dict(one) if one else None


def programs_in(archive: Path) -> Dict[str, str]:
    """The two digests by which a report names the server that ran: of llama-server, and of the libraries in its folder (`public_harness._libraries_digest`).

    They are read from the archive without unpacking it, so also from one for another system. With them a report can be tied to the pinned archive.
    It takes both: llama-server only loads its libraries, and two builds can have the very same one.
    """
    from . import public_harness as lane

    with tarfile.open(archive) as bundle:
        members, digests = {posixpath.normpath(member.name): member for member in bundle}, {}

        def digest(name: str) -> str:
            for _ in range(10):  # libggml.so -> libggml.so.1 -> libggml.so.1.3.0
                if not members[name].issym():
                    break
                name = posixpath.normpath(posixpath.join(posixpath.dirname(name), members[name].linkname))
            if name not in digests:
                found = hashlib.sha256()
                handle = bundle.extractfile(members[name])
                for block in iter(lambda: handle.read(1 << 20), b""):
                    found.update(block)
                digests[name] = found.hexdigest()
            return digests[name]

        servers = [name for name, member in members.items() if member.isfile() and posixpath.basename(name) == "llama-server"]
        if len(servers) != 1:
            raise ValueError("%s has no single llama-server" % archive.name)
        folder = posixpath.dirname(servers[0])
        beside = sorted(posixpath.basename(name) for name in members if posixpath.dirname(name) == folder and re.search(r"\.(dylib|metallib|so(\.[\d.]+)?)$", name))
        return {"server_sha256": digest(servers[0]), "beside_server_sha256": lane._digest([[name, digest(posixpath.join(folder, name))] for name in beside])}


def pinned(words: Any) -> Optional[str]:
    """The build of the table that these words name, or None: a runtime id, or what a server reports (b13368-7b923e60a)."""
    named = re.search(r"(?<![0-9A-Za-z])b\d+(?![0-9A-Za-z])", str(words or ""))
    return named.group(0) if named and named.group(0) in table()["builds"] else None
