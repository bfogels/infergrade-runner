"""Experimental: the llama.cpp builds of the capability index and the public-harness lane, from one table.

`runtime/llama_cpp_index_builds.json` names the one build that a run fetches (`current`) and the builds before it, which a run never fetches but
whose results are still known as made on a pinned build. `scripts/propose_llama_cpp_pin.py` writes it. The builds that Runner installs for
everybody are another list with another pace: `runtime/llama_cpp_native_releases.json` and the signed catalog.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import platform
import posixpath
import re
import subprocess
import tarfile
from typing import Any, Dict, Optional, Tuple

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

    The table's `beside_server_sha256` and a report's `beside_binary_sha256` are the same thing under two names. The Hub's `scripts/make_index_approved_setup.py`
    reads the first from the table, and its reader of reports the second, so neither can be renamed alone.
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


def by_programs(server: Any, libraries: Any) -> Optional[str]:
    """The runtime whose archive holds this llama-server with these libraries beside it, or None. Both digests decide, and no name does."""
    return every_pair().get((server, libraries)) if server and libraries else None


def every_pair() -> Dict[Tuple[str, str], str]:
    """(SHA-256 of llama-server, SHA-256 of the libraries beside it) -> the runtime id, for every archive of the table."""
    return {(held["server_sha256"], held["beside_server_sha256"]): runtime_id(machine, build) for build, one in table()["builds"].items() for machine, held in one["archives"].items()}


def programs_of(runtime: Any) -> Optional[Tuple[str, str]]:
    """The two digests of the archive with this runtime id, or None where the table has no such archive."""
    return next((pair for pair, name in every_pair().items() if name == runtime), None)


def has_nvidia_card() -> bool:
    try:
        return bool(subprocess.run(("nvidia-smi", "--query-gpu=index", "--format=csv,noheader"), capture_output=True, text=True, timeout=30).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def lacks(machine: Optional[str] = None) -> Optional[str]:
    """Why the index cannot fetch a server on this kind of machine, or None. Without a kind it is this machine's, which is looked at only as far as it matters."""
    if machine is None:
        system = platform.system(), platform.machine()
        if system not in (("Darwin", "arm64"), ("Linux", "x86_64")):
            return "the capability index runs on Linux x86_64 and on Apple Silicon Macs"
        kinds = ["metal"] if system[0] == "Darwin" else ["cuda", "cpu"]
        without = [kind for kind in kinds if archive(kind) is None]
        if not without:
            return None
        machine = kinds[0] if len(kinds) == 1 else "cuda" if has_nvidia_card() else "cpu"
    if archive(machine) is not None:
        return None
    return "the pinned llama.cpp build, %s, has no server for this kind of machine yet (%s)" % (current(), MACHINES[machine])


def pinned(words: Any) -> Optional[str]:
    """The build of the table that these words name, or None: a runtime id, or what a server reports (b13368-7b923e60a)."""
    named = re.search(r"(?<![0-9A-Za-z])b\d+(?![0-9A-Za-z])", str(words or ""))
    return named.group(0) if named and named.group(0) in table()["builds"] else None
