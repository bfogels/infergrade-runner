"""What a person is shown of a hold, what they confirm and what ends are the same records. Nothing is started here."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import io
import json
import re
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from infergrade import cleanup_hold, experimental_jobs as jobs, public_harness as lane
from infergrade.worker.hold import Hold

NO_LOCK = mock.patch.object(cleanup_hold, "file_lock", side_effect=OSError("no lock here"))


class ClearingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state, self.cache = (Path(folder.name).resolve() / name for name in ("state", "cache"))
        for patch in (mock.patch.object(cleanup_hold, "LOCK_SECONDS", 0.5), mock.patch.object(lane, "default_cache", return_value=self.cache)):
            patch.start()
            self.addCleanup(patch.stop)

    def record(self, job="job-00000001", claim="a" * 32, pids=(54321,), state=None):
        return cleanup_hold.entry(state or self.state, self.cache, job, claim, "left", list(pids))

    def leave(self, *given, **named):
        self.assertTrue(cleanup_hold.keep(self.record(*given, **named)))

    def look(self):
        return cleanup_hold.look(self.state, self.cache)

    def jobs_on_hold(self):
        return [one.get("job_id") for one in self.look().records]

    def clear(self, shown=None):
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            return jobs.clear_hold(self.state, self.cache, shown), said.getvalue()

    def named(self, words):
        return re.search("--clear-hold ([0-9a-f]{16}) --state ", words)[1]

    def test_exactly_what_was_shown_ends(self):
        self.leave()
        self.assertEqual(self.clear(self.named(self.look().words()))[0], 0)
        self.assertFalse(self.look().held)
        self.assertEqual(self.clear("0" * 16), (0, "there is no hold on this machine\n"))

    def test_without_a_name_nothing_ends_and_the_command_with_it_is_said(self):
        self.leave()
        code, said = self.clear()
        self.assertEqual((code, self.jobs_on_hold()), (3, ["job-00000001"]))
        self.assertIn("Check and end PID 54321 first", said)
        self.assertEqual(self.clear(self.named(said))[0], 0)
        self.assertEqual(self.clear(), (0, "there is no hold on this machine\n"))

    def test_whatever_came_since_stays_held_and_is_shown_again_also_with_the_same_process(self):
        elsewhere = self.state.with_name("another-worker")
        for more in ({"job": "job-00000002"}, {"claim": "b" * 32}, {"pids": (54321, 54322)}, {"job": "job-00000003", "state": elsewhere}):
            with self.subTest(more):
                self.leave()
                shown = self.look().name
                self.leave(**more)
                code, said = self.clear(shown)
                self.assertEqual((code, len(self.look().records)), (3, 2))
                self.assertEqual(self.named(said), self.look().name)
                self.assertEqual(self.clear(self.named(said))[0], 0)
                self.assertFalse(cleanup_hold.present(self.state, self.cache) or cleanup_hold.present(elsewhere, self.cache))

    def test_a_record_that_comes_while_the_words_are_made_is_in_all_of_them_or_in_none(self):
        """B is put in after the records were read and before the words and the name are made, where no lock keeps it out."""
        self.leave()
        both = json.dumps({"holds": [self.record(), self.record("job-00000002", "b" * 32, (54322,))]})
        read, count = cleanup_hold._look, []

        def then_another(*folders):
            found = read(*folders)
            count.append(found)
            if len(count) == 2:  # the first only says which locks to ask for
                for path in cleanup_hold._files(self.state, self.cache):
                    path.write_text(both)
            return found
        with NO_LOCK, mock.patch.object(cleanup_hold, "_look", then_another):
            words = self.look().words()
        self.assertEqual(("job-00000002" in words, "54322" in words), (False, False))
        code, said = self.clear(self.named(words))  # the name is of A alone, so it ends neither
        self.assertEqual((code, self.jobs_on_hold()), (3, ["job-00000001", "job-00000002"]))
        self.assertIn("PID 54321, 54322 first", said)

    def test_a_writer_waits_while_the_hold_is_shown_or_ended(self):
        read, end = cleanup_hold._look, cleanup_hold._end
        for name, real in (("_look", read), ("_end", end)):
            with self.subTest(name):
                self.leave()
                shown, writer = self.look().name, threading.Thread(target=lambda: self.leave("job-00000002"))
                seen = []

                def slow(*given, real=real, writer=writer, seen=seen):
                    if real is end or seen:  # the reading under the lock is the second one
                        if not writer.ident:
                            writer.start()
                            writer.join(0.2)
                        seen.append(writer.is_alive())
                    else:
                        seen.append(None)
                    return real(*given)
                with mock.patch.object(cleanup_hold, name, slow):
                    self.clear(shown) if real is end else self.look()
                writer.join(10)
                self.assertIn(True, seen)
                self.assertEqual(self.jobs_on_hold(), ["job-00000002"] if real is end else ["job-00000001", "job-00000002"])
                self.clear(self.look().name)

    def test_a_folder_that_a_record_leads_to_is_locked_too(self):
        """A is of another worker's folder, which only A's own words name. A record that comes there while A is ended waits, and stays."""
        elsewhere, cache = self.state.with_name("another-worker"), self.state.with_name("another-cache")
        self.leave(state=elsewhere)
        later = cleanup_hold.entry(elsewhere, cache, "job-00000002", "b" * 32, "left", [54322])
        end, written = cleanup_hold._end, []
        writer = threading.Thread(target=lambda: written.append(cleanup_hold.keep(later)))

        def slow(now):
            writer.start()
            writer.join(0.2)
            self.assertTrue(writer.is_alive())
            end(now)
        with mock.patch.object(cleanup_hold, "_end", slow):
            self.assertEqual(self.clear(self.look().name)[0], 0)
        writer.join(10)
        self.assertEqual((written, [one["job_id"] for one in cleanup_hold.look(elsewhere, cache).records]), ([True], ["job-00000002"]))
        self.assertTrue(all(path.is_file() for path in cleanup_hold._files(elsewhere, cache)))

    def test_a_writer_without_the_lock_writes_nothing_that_the_clearing_could_take_and_goes_on_holding(self):
        """It comes right after the confirmed name was compared, and cannot have the lock."""
        self.leave()
        queue, end = SimpleNamespace(left=None), cleanup_hold._end
        hold = Hold(self.state, lambda line: None, queue)

        def meanwhile(now):
            queue.left = self.record("job-00000002", "b" * 32)
            with NO_LOCK:
                self.assertTrue(hold.on())
            end(now)
        with mock.patch.object(cleanup_hold, "_end", meanwhile):
            self.assertEqual(self.clear(self.look().name)[0], 0)
        self.assertFalse(cleanup_hold.present(self.state, self.cache))  # A ended, and B is in no file
        with NO_LOCK:
            self.assertTrue(hold.on())
        self.assertIsNotNone(queue.left)
        self.assertTrue(hold.on())  # the lock is there again: now it is written, and holds from there
        self.assertEqual((queue.left, self.jobs_on_hold()), (None, ["job-00000002"]))
        self.clear(self.look().name)
        self.assertFalse(hold.on())

    def test_without_the_lock_nothing_ends(self):
        self.leave()
        shown = self.look().name
        with NO_LOCK, self.assertRaises(OSError):
            cleanup_hold.clear(self.state, self.cache, shown)
        self.assertTrue(self.look().held)

    def test_what_cannot_be_read_is_said_named_and_kept(self):
        self.leave()
        for text in ("{", '{"holds": []}', '{"holds": [7]}'):
            with self.subTest(text):
                shown = self.look().name
                for path in cleanup_hold._files(self.state, self.cache):
                    path.write_text(text)
                self.assertEqual(self.clear(shown)[0], 3)
                self.assertIn("2 records of it cannot be read", self.look().words())
        self.leave("job-00000002")  # written over them: that there was something is still said
        self.assertEqual(self.jobs_on_hold(), [None, "job-00000002"])
        self.assertIn("an earlier record could not be read", [one["problem"] for one in self.look().records])
        self.assertEqual(self.clear(self.look().name)[0], 0)

    def test_one_file_or_both_is_the_same_hold(self):
        self.leave()
        both = self.look().name
        for path in cleanup_hold._files(self.state, self.cache):
            kept = path.read_bytes()
            path.unlink()
            self.assertEqual(self.look().name, both)
            path.write_bytes(kept)

    def test_a_run_that_went_on_since_is_not_what_was_looked_at(self):
        record = self.state / "job-00000001" / "index" / "index-run.json"
        record.parent.mkdir(parents=True)
        record.write_text("{}")
        self.leave()
        shown = self.look().name
        record.write_text('{"later": 1}')
        self.assertEqual(self.clear(shown)[0], 3)
        self.assertEqual(self.clear(self.look().name)[0], 0)
        self.assertTrue(cleanup_hold.cleared(self.state / "job-00000001", record))


if __name__ == "__main__":
    unittest.main()
