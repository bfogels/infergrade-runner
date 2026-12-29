"""A finished run can be regraded only with the exact package lock it was made with.

So adding a package to a lock that panels already use ends the offline regrade of every earlier run on it,
even if the harness and the scorer stay the same. That has happened twice. The refusal is right and stays.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from pathlib import Path
import json
import tempfile
import unittest
from unittest import mock

from infergrade import public_harness as lane
from infergrade import public_harness_compare as pair
import test_public_harness_compare as fixtures

# The locks behind the runs made so far. A new panel that needs more packages gets a harness entry and a lock of its own.
IN_USE = {
    "evalscope": "90ca77c9e3f1d3b228c23bb7d68c8de51c0c4a04c4eeba5cf05721037c1ebeb3",
    "inspect": "39d55a8ae4ab49bd2cf054c8f9518f879efa17bbbb069efa1bd5369e44936a4f",
}


class LocksInUse(unittest.TestCase):
    def test_a_lock_that_graded_runs_depend_on_does_not_change(self):
        pins = lane.load_pins()["harnesses"]
        for name, known in IN_USE.items():
            spec = pins[name]
            found = {"pin": spec["lock_sha256"], "file": lane._sha256_file(lane._resources() / spec["lock_file"])}
            for where, digest in found.items():
                with self.subTest(harness=name, where=where):
                    self.assertEqual(digest, known, "the %s lock changed, so earlier runs on it can no longer be regraded. Give the new panel its "
                                     "own lock. If the change is meant, say which runs lose their regrade, then update IN_USE" % name)


class EarlierRuns(unittest.TestCase):
    """Synthetic run. Nothing is installed, asked or graded."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.now = {"name": "inspect", "packages": [{"name": "inspect-ai", "version": "1", "files_verified": 9}], "lock_sha256": "b" * 64}
        self.folder = self.finished("earlier", dict(self.now, lock_sha256="a" * 64))

    def finished(self, name, harness):
        writer = fixtures.CompareTests()
        writer.work = self.work
        return writer.made(name, panel="mmlu-pro-28-v1", identity={"harness": harness}, model_label="a", native_logs={})

    def rescore(self, folder):
        with mock.patch.object(lane, "verify_prepared", return_value=self.now):
            return lane.rescore(folder, self.work / "cache")

    def test_only_the_lock_differs_and_the_regrade_is_refused(self):
        before = {path.name: path.read_bytes() for path in self.folder.iterdir()}
        with self.assertRaisesRegex(lane.HarnessError, "not the one that produced this run"):
            self.rescore(self.folder)
        # Nothing of the run is touched. The regrade leaves a note of why it ended without grades: it could not be done here, which
        # says nothing against the run's score.
        after = {path.name: path.read_bytes() for path in self.folder.iterdir()}
        note = json.loads(after.pop(lane.REGRADE_FAILED))
        self.assertEqual((after, note["kind"], "not the one that produced this run" in note["reason"]), (before, lane.REGRADE_NOT_RUN, True))
        # The same run with today's lock gets past this check and stops at the logs, which it does not have.
        # The fixture names no lane code, so it is a run of another version: that it reads otherwise proves nothing against it.
        with self.assertRaisesRegex(lane.HarnessError, "reads from its saved logs, and another version made the run") as refused:
            self.rescore(self.finished("current", self.now))
        self.assertEqual(refused.exception.kind, lane.REGRADE_NOT_RUN)

    def test_a_regrade_made_in_time_still_counts_but_only_if_it_names_its_report(self):
        self.assertEqual(pair.load(self.folder)["identity"]["harness"]["lock_sha256"], "a" * 64)
        again = lane._load(self.folder / "rescore.json")
        del again["report_sha256"]  # as the first writers left it
        lane.write_json_atomic(str(self.folder / "rescore.json"), again)
        with self.assertRaisesRegex(lane.HarnessError, "not the one that was regraded"):
            pair.load(self.folder)


if __name__ == "__main__":
    unittest.main()
