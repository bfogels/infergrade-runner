"""A hold ends only for the records that a person was shown. Nothing is started here."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from infergrade import cleanup_hold, experimental_jobs as jobs


class ClearingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state, self.cache = (Path(folder.name).resolve() / name for name in ("state", "cache"))

    def leave(self, job="job-00000001", claim="a" * 32, pids=(54321,), state=None):
        self.assertTrue(cleanup_hold.write(state or self.state, self.cache, job, claim, "left", list(pids)))

    def shown(self):
        return cleanup_hold.shown_as(self.state, self.cache)

    def clear(self, shown=None):
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            return jobs.clear_hold(self.state, self.cache, shown), said.getvalue()

    def test_exactly_what_was_shown_ends(self):
        self.leave()
        self.assertIn("--clear-hold %s --state" % self.shown(), cleanup_hold.in_words(self.state, self.cache))
        self.assertEqual(self.clear(self.shown())[0], 0)
        self.assertFalse(cleanup_hold.present(self.state, self.cache))
        self.assertEqual(self.clear("0" * 16)[0], 0)  # there is none any more
        self.leave()
        self.assertEqual(self.clear()[0], 0)  # without a name, all of it, as before

    def test_whatever_came_since_stays_held_and_is_shown_again_also_with_the_same_process(self):
        elsewhere = self.state.with_name("another-worker")
        for more in ({"job": "job-00000002"}, {"claim": "b" * 32}, {"pids": (54321, 54322)}, {"job": "job-00000003", "state": elsewhere}):
            with self.subTest(more):
                self.leave()
                shown = self.shown()
                self.leave(**more)
                self.assertNotEqual(self.shown(), shown)
                code, said = self.clear(shown)
                self.assertEqual((code, len(cleanup_hold.entries(self.state, self.cache))), (3, 2))
                self.assertIn("--clear-hold %s --state" % self.shown(), said)
                self.assertEqual(self.clear(self.shown())[0], 0)
                self.assertFalse(cleanup_hold.present(self.state, self.cache) or cleanup_hold.present(elsewhere, self.cache))

    def test_a_record_that_went_or_cannot_be_read_is_a_change_too(self):
        self.leave()
        shown = self.shown()
        for path in cleanup_hold._files(self.state, self.cache):
            path.write_text("{")
        self.assertEqual(self.clear(shown)[0], 3)
        self.assertTrue(cleanup_hold.present(self.state, self.cache))
        self.assertEqual(self.clear(self.shown())[0], 0)

    def test_one_file_or_both_is_the_same_hold(self):
        self.leave()
        both = self.shown()
        for path in cleanup_hold._files(self.state, self.cache):
            kept = path.read_bytes()
            path.unlink()
            self.assertEqual(self.shown(), both)
            path.write_bytes(kept)

    def test_a_record_that_is_written_while_one_is_ended_waits_and_stays(self):
        self.leave()
        compared, clear = threading.Event(), cleanup_hold._clear

        def slow(*folders):
            writer.start()
            compared.wait(0.3)  # the writer cannot be done before this ends
            self.assertTrue(writer.is_alive())
            return clear(*folders)
        writer = threading.Thread(target=lambda: (self.leave("job-00000002"), compared.set()))
        with mock.patch.object(cleanup_hold, "_clear", slow):
            self.assertEqual(self.clear(self.shown())[0], 0)
        writer.join(10)
        self.assertEqual([one["job_id"] for one in cleanup_hold.entries(self.state, self.cache)], ["job-00000002"])

    def test_a_hold_is_written_without_its_lock_and_ended_only_with_it(self):
        with mock.patch.object(cleanup_hold, "file_lock", side_effect=OSError("no lock here")):
            self.leave()
            with self.assertRaises(OSError):
                cleanup_hold.clear(self.state, self.cache, self.shown())
        self.assertTrue(cleanup_hold.present(self.state, self.cache))


if __name__ == "__main__":
    unittest.main()
