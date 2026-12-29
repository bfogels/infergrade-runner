"""For tests that stand in for a machine with Linux: the pinned llama.cpp build has a server for it there, whether or not its archives are published yet.

  from with_linux_servers import setUpModule, tearDownModule  # noqa: F401

Where the real table lacks one, `plan` and `run` refuse at once. That has tests of its own in test_index_server_identity.py.
"""
import hashlib

from infergrade import llama_cpp_builds as builds

_real = builds.table


def _whole():
    found = _real()
    for machine in ("cuda", "cpu"):
        found["builds"][found["current"]]["archives"].setdefault(machine, {
            "url": "https://example.com/llama-%s-%s.tar.gz" % (found["current"], machine), "size_bytes": 1,
            **{name: hashlib.sha256((name + machine).encode()).hexdigest() for name in ("sha256", "server_sha256", "beside_server_sha256")}})
    return found


def setUpModule():
    builds.table = _whole  # not by mock.patch: a test that calls `stopall` would end it for the ones after it


def tearDownModule():
    builds.table = _real
