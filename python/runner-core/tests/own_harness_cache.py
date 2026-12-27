"""Give a test module its own harness cache folder, and with it its own benchmark lock.

Without it, these tests would use the lock of the person who runs them. They would fail while that machine
measures, and could keep a measurement from starting.
"""
import os
import tempfile
import unittest
from unittest import mock


def use_own_harness_cache():
    """Call it from setUpModule."""
    folder = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(folder.cleanup)
    environment = mock.patch.dict(os.environ, {"INFERGRADE_HARNESS_CACHE_DIR": folder.name})
    environment.start()
    unittest.addModuleCleanup(environment.stop)
