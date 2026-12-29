"""Windows replace contention in infergrade.atomic_json: deterministic simulated controls.

The platform check, the sleep and os.replace are patched, so every control runs
the same way on any OS. One native test runs only on Windows.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import errno
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from infergrade import atomic_json
from infergrade.atomic_json import dumps_like_write_json, write_json_atomic

OLD = b'{"old": true}\n'
NEW = {"new": 1}


def win_error(winerror, err=errno.EACCES, cls=PermissionError):
    exc = cls(err, "simulated Windows error %d" % winerror)
    exc.winerror = winerror  # set explicitly: the constructor ignores winerror outside Windows
    return exc


class _Replace:
    """Fails with the given exceptions in order, then performs the real replace."""

    def __init__(self, *failures):
        self.failures, self.calls, self.real = list(failures), 0, os.replace

    def __call__(self, source, target):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return self.real(source, target)


class ContentionControls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.path = os.path.join(self.dir, "results.json")
        Path(self.path).write_bytes(OLD)
        self.sleeps = []

    def tearDown(self):
        self.tmp.cleanup()

    def leftovers(self):
        return sorted(p for p in os.listdir(self.dir) if p != "results.json")

    def run_with(self, replace, windows=True, sleep=None):
        with mock.patch.object(atomic_json, "_on_windows", return_value=windows), \
                mock.patch.object(atomic_json, "_sleep", side_effect=sleep or self.sleeps.append), \
                mock.patch.object(atomic_json.os, "replace", side_effect=replace):
            write_json_atomic(self.path, NEW)

    def new_bytes(self):
        return dumps_like_write_json(NEW).replace("\n", os.linesep).encode("utf-8")

    def test_retry_budget_is_short_and_bounded(self):
        self.assertEqual(len(atomic_json._RETRY_DELAYS), 5)
        self.assertLessEqual(sum(atomic_json._RETRY_DELAYS), 0.5)
        self.assertEqual(atomic_json._WINDOWS_CONTENTION, frozenset({32, 33}))

    def test_transient_sharing_violation_then_success(self):
        replace = _Replace(win_error(32), win_error(32))
        self.run_with(replace)
        self.assertEqual(replace.calls, 3)
        self.assertEqual(self.sleeps, [0.01, 0.02])
        self.assertEqual(Path(self.path).read_bytes(), self.new_bytes())
        self.assertEqual(self.leftovers(), [])

    def test_transient_lock_violation_then_success(self):
        replace = _Replace(win_error(33))
        self.run_with(replace)
        self.assertEqual((replace.calls, self.sleeps), (2, [0.01]))
        self.assertEqual(Path(self.path).read_bytes(), self.new_bytes())

    def test_permanent_contention_gives_up_keeping_old_target(self):
        replace = _Replace(*[win_error(32) for _ in range(10)])
        with self.assertRaises(PermissionError) as ctx:
            self.run_with(replace)
        self.assertEqual(ctx.exception.winerror, 32)
        self.assertEqual(replace.calls, 6)  # five retries after the first attempt, then the error
        self.assertEqual(self.sleeps, list(atomic_json._RETRY_DELAYS))
        self.assertEqual(Path(self.path).read_bytes(), OLD)  # never deleted, never written directly
        self.assertEqual(self.leftovers(), [])

    def test_access_denied_is_not_retried(self):
        replace = _Replace(win_error(5))
        with self.assertRaises(PermissionError) as ctx:
            self.run_with(replace)
        self.assertEqual(ctx.exception.winerror, 5)
        self.assertEqual((replace.calls, self.sleeps), (1, []))
        self.assertEqual(Path(self.path).read_bytes(), OLD)
        self.assertEqual(self.leftovers(), [])

    def test_other_errors_are_not_retried(self):
        for exc in (OSError(errno.EXDEV, "cross-device"), win_error(2, errno.ENOENT, FileNotFoundError),
                    win_error(112, errno.ENOSPC, OSError)):
            self.sleeps.clear()
            replace = _Replace(exc)
            with self.assertRaises(OSError):
                self.run_with(replace)
            self.assertEqual((replace.calls, self.sleeps), (1, []), exc)
            self.assertEqual(Path(self.path).read_bytes(), OLD)
            self.assertEqual(self.leftovers(), [])

    def test_posix_never_retries_or_delays(self):
        # Even an error that looks like Windows contention is raised at once off Windows.
        replace = _Replace(win_error(32))
        with self.assertRaises(PermissionError):
            self.run_with(replace, windows=False)
        self.assertEqual((replace.calls, self.sleeps), (1, []))
        self.assertEqual(Path(self.path).read_bytes(), OLD)
        self.assertEqual(self.leftovers(), [])

    def test_interruption_during_backoff_propagates(self):
        replace = _Replace(win_error(32), win_error(32))

        def interrupted(delay):
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            self.run_with(replace, sleep=interrupted)
        self.assertEqual(replace.calls, 1)  # no further attempt after cancellation
        self.assertEqual(Path(self.path).read_bytes(), OLD)
        self.assertEqual(self.leftovers(), [])

    def test_interruption_inside_replace_is_not_retried(self):
        replace = _Replace(KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.run_with(replace)
        self.assertEqual((replace.calls, self.sleeps), (1, []))
        self.assertEqual(Path(self.path).read_bytes(), OLD)
        self.assertEqual(self.leftovers(), [])

    def test_cleanup_failure_after_permanent_contention_keeps_original_error(self):
        replace = _Replace(*[win_error(32) for _ in range(10)])
        with mock.patch.object(atomic_json.os, "unlink", side_effect=PermissionError(errno.EACCES, "busy")):
            with self.assertRaises(PermissionError) as ctx:
                self.run_with(replace)
        self.assertEqual(ctx.exception.winerror, 32)  # the replace error, not the cleanup error
        self.assertEqual(Path(self.path).read_bytes(), OLD)
        stray = self.leftovers()
        self.assertEqual(len(stray), 1)  # documented residue
        self.assertTrue(stray[0].startswith(".results.json.") and stray[0].endswith(".tmp"))


@unittest.skipUnless(os.name == "nt", "native Windows sharing behaviour")
class NativeWindowsContention(unittest.TestCase):
    """Runs only on Windows. Python's open() does not grant delete sharing, so a held handle blocks
    MoveFileEx. Windows may report that as winerror 5 (not retried) or 32 (retried); either way the
    old bytes must survive while the handle is held, and the write must succeed once it is released."""

    def test_held_target_fails_safe_then_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.json")
            Path(path).write_bytes(OLD)
            with open(path, "rb"):
                with self.assertRaises(PermissionError):
                    write_json_atomic(path, NEW)
                self.assertEqual(Path(path).read_bytes(), OLD)
            self.assertEqual(sorted(os.listdir(tmp)), ["results.json"])
            write_json_atomic(path, NEW)
            self.assertEqual(Path(path).read_bytes(), dumps_like_write_json(NEW).replace("\n", os.linesep).encode())

    def test_handle_released_during_backoff_may_succeed(self):
        # Informational: passes when the held-open target is reported as a sharing violation
        # (retried) and released within the backoff; skipped when Windows reports access denied.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.json")
            Path(path).write_bytes(OLD)
            handle = open(path, "rb")
            timer = threading.Timer(0.05, handle.close)
            timer.start()
            try:
                write_json_atomic(path, NEW)
            except PermissionError as exc:
                if getattr(exc, "winerror", None) == 5:
                    self.skipTest("Windows reported access denied (not retried by design)")
                raise
            finally:
                timer.join()
                handle.close()
            self.assertEqual(Path(path).read_bytes(), dumps_like_write_json(NEW).replace("\n", os.linesep).encode())


if __name__ == "__main__":
    unittest.main()
