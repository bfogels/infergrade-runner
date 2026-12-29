"""Failure boundaries of infergrade.atomic_json (test-only addition; the helper is unchanged).

Before the replace, a failure keeps the OLD bytes (or absence). After the
replace, a failure while syncing the directory propagates but the target
already holds the complete NEW bytes. No temporary file survives either way.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import errno
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from infergrade import atomic_json
from infergrade.atomic_json import dumps_like_write_json, write_json_atomic

OLD = b'{"old": true}\n'
NEW = {"new": [1, 2, 3], "z": "last"}


def expected_new_bytes():
    return dumps_like_write_json(NEW).replace("\n", os.linesep).encode("utf-8")


def _is_dir_fd(fd):
    return stat.S_ISDIR(os.fstat(fd).st_mode)


class SyncBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.path = os.path.join(self.dir, "summary.json")

    def tearDown(self):
        self.tmp.cleanup()

    def leftovers(self):
        return sorted(p for p in os.listdir(self.dir) if p != "summary.json")

    def fsync_failing(self, on_directory, err=errno.EIO):
        real = os.fsync
        calls = []

        def fsync(fd):
            is_dir = _is_dir_fd(fd)
            calls.append("dir" if is_dir else "file")
            if is_dir == on_directory:
                raise OSError(err, "injected fsync failure")
            return real(fd)
        return fsync, calls

    def test_file_sync_failure_before_replace_keeps_old_bytes(self):
        Path(self.path).write_bytes(OLD)
        fsync, calls = self.fsync_failing(on_directory=False)
        with mock.patch.object(atomic_json.os, "fsync", side_effect=fsync):
            with self.assertRaises(OSError) as ctx:
                write_json_atomic(self.path, NEW, durable=True)
        self.assertEqual(ctx.exception.errno, errno.EIO)
        self.assertEqual(calls, ["file"])  # the replace and the directory sync were never reached
        self.assertEqual(Path(self.path).read_bytes(), OLD)
        self.assertEqual(self.leftovers(), [])

    def test_file_sync_failure_before_replace_keeps_absent_target_absent(self):
        fsync, _ = self.fsync_failing(on_directory=False)
        with mock.patch.object(atomic_json.os, "fsync", side_effect=fsync):
            with self.assertRaises(OSError):
                write_json_atomic(self.path, NEW, durable=True)
        self.assertFalse(os.path.exists(self.path))
        self.assertEqual(self.leftovers(), [])

    @unittest.skipIf(os.name == "nt", "the helper does not sync directories on Windows")
    def test_directory_sync_failure_after_replace_keeps_new_bytes_and_propagates(self):
        Path(self.path).write_bytes(OLD)
        fsync, calls = self.fsync_failing(on_directory=True)
        closed = []
        real_close = os.close

        def close(fd):
            closed.append(_is_dir_fd(fd))
            return real_close(fd)

        with mock.patch.object(atomic_json.os, "fsync", side_effect=fsync), \
                mock.patch.object(atomic_json.os, "close", side_effect=close):
            with self.assertRaises(OSError) as ctx:
                write_json_atomic(self.path, NEW, durable=True)
        self.assertEqual(ctx.exception.errno, errno.EIO)
        self.assertEqual(calls, ["file", "dir"])
        self.assertIn(True, closed)  # the directory descriptor was closed despite the failure
        self.assertEqual(Path(self.path).read_bytes(), expected_new_bytes())  # complete NEW document
        self.assertEqual(self.leftovers(), [])

    @unittest.skipIf(os.name == "nt", "the helper does not sync directories on Windows")
    def test_directory_open_failure_after_replace_keeps_new_bytes_and_propagates(self):
        Path(self.path).write_bytes(OLD)
        real_open = os.open

        def open_(path, flags, *args):
            if os.path.isdir(path):
                raise OSError(errno.EIO, "injected open failure")
            return real_open(path, flags, *args)

        with mock.patch.object(atomic_json.os, "open", side_effect=open_):
            with self.assertRaises(OSError) as ctx:
                write_json_atomic(self.path, NEW, durable=True)
        self.assertEqual(ctx.exception.errno, errno.EIO)
        self.assertEqual(Path(self.path).read_bytes(), expected_new_bytes())
        self.assertEqual(self.leftovers(), [])

    @unittest.skipIf(os.name == "nt", "the helper does not sync directories on Windows")
    def test_unsupported_directory_fsync_is_swallowed(self):
        Path(self.path).write_bytes(OLD)
        fsync, calls = self.fsync_failing(on_directory=True, err=errno.EINVAL)
        with mock.patch.object(atomic_json.os, "fsync", side_effect=fsync):
            write_json_atomic(self.path, NEW, durable=True)
        self.assertEqual(calls, ["file", "dir"])
        self.assertEqual(Path(self.path).read_bytes(), expected_new_bytes())
        self.assertEqual(self.leftovers(), [])

    def test_no_sync_without_durable_even_if_sync_would_fail(self):
        Path(self.path).write_bytes(OLD)
        with mock.patch.object(atomic_json.os, "fsync", side_effect=OSError(errno.EIO, "must not be called")):
            write_json_atomic(self.path, NEW)
        self.assertEqual(Path(self.path).read_bytes(), expected_new_bytes())
        self.assertEqual(self.leftovers(), [])

    def test_windows_branch_never_opens_the_directory(self):
        # Exercises the os.name == "nt" branch on any platform, without touching files.
        with mock.patch.object(atomic_json.os, "name", "nt"), \
                mock.patch.object(atomic_json.os, "open") as opener, \
                mock.patch.object(atomic_json.os, "fsync") as syncer:
            atomic_json._sync_directory(self.dir)
        opener.assert_not_called()
        syncer.assert_not_called()

    def test_cleanup_failure_keeps_original_error_and_target(self):
        # If removing the temporary file fails (for example a Windows scanner holding it), the
        # original error is raised, the target is untouched and the temporary file may remain.
        Path(self.path).write_bytes(OLD)
        with mock.patch.object(atomic_json.os, "replace", side_effect=OSError(errno.EXDEV, "replace failed")), \
                mock.patch.object(atomic_json.os, "unlink", side_effect=PermissionError(errno.EACCES, "busy")):
            with self.assertRaises(OSError) as ctx:
                write_json_atomic(self.path, NEW)
        self.assertNotIsInstance(ctx.exception, PermissionError)
        self.assertEqual(ctx.exception.errno, errno.EXDEV)
        self.assertEqual(Path(self.path).read_bytes(), OLD)
        stray = self.leftovers()
        self.assertEqual(len(stray), 1)
        self.assertTrue(stray[0].startswith(".summary.json.") and stray[0].endswith(".tmp"))


if __name__ == "__main__":
    unittest.main()
