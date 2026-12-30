"""For test modules written while capability-index-v1.0-candidate.16 was the current index: they run with it as the current one.

candidate.16 is released and stays: a job or a person can name it, and what it asks, says and pools must not change. These modules hold it
to that. What the current index does is in test_capability_index_v02.py. Use it with

    from candidate_16_is_current import setUpModule, tearDownModule  # noqa: F401
"""
import with_linux_servers  # those tests stand in for Linux too, and a module has one setUpModule
from infergrade import capability_index as index, capability_index_definition as definition

CANDIDATE_16 = definition.LAST_CANDIDATE
_before = []


def setUpModule():
    with_linux_servers.setUpModule()
    _before.append(definition.CURRENT)
    definition.CURRENT = CANDIDATE_16
    index.use(definition.load(CANDIDATE_16))


def tearDownModule():
    with_linux_servers.tearDownModule()
    definition.CURRENT = _before.pop()
    index.use(definition.load())
