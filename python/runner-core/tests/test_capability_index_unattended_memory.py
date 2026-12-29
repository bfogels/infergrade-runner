"""One memory rule before every start that nobody watches: the real worker and the real index run, with a stand-in Hub, lane and machine.

The machine's free memory is a list of readings that can fall at any look. No model, no server, no network.
"""
import contextlib
import json
import shutil
import unittest
from unittest import mock

from infergrade import experimental_jobs as jobs, llama_cpp_builds, public_harness as lane
from with_linux_servers import setUpModule, tearDownModule  # noqa: F401
import test_capability_index_job as worker
from test_capability_index_job import FakeHub, index

NOT_ATTEMPTED = "memory estimate exceeded available budget, run not attempted"
STOPPED = "run started, stopped before the next benchmark because the memory estimate exceeded available budget, %d of 4 benchmarks complete%s"
ORDER = ["gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench"]
NAMES = ["GPQA Diamond", "MMLU-Pro", "IFBench", "LiveCodeBench v6"]
ROOM, SHORT = 9000.0, 5900.0  # for one question at a time of 40,960 tokens (2 GiB) beside a model of 5,000 MiB, and for none
TAKES = {"cache_mib_per_token": 0.05, "other_mib": 5000.0, "working_set_mib": 27648.0, "processor_mib": 100.0}


def stopped_after(count):
    return STOPPED % (count, " (%s)" % ", ".join(NAMES[:count]) if count else "")


class Killed(BaseException):
    """The worker ends in this moment, and says nothing to anyone."""


class UnattendedMemory(worker.RealRunHere):
    def setUp(self):
        super().setUp()
        self.assertEqual((index.INDEX, index.TIERS["quick"].keys()), ("capability-index-v0.2", set(ORDER)))
        self.room, self.looks = (lambda: ROOM), []

        def free(enough=None):
            self.looks.append(self.room())
            return {"mib": self.looks[-1], "stands": False}

        def warned(why, *_args):
            if index.over_budget(why):
                raise AssertionError("the warning of a run by hand was reached in a run that nobody watches")

        self.loaded = lambda: None
        for target, name, value in ((lane, "default_cache", lambda: self.work / "cache"), (index.escalate, "mac_memory", free), (index.escalate, "MAC_SETTLES_SECONDS", 0),
                                    (index, "warn_over_budget", warned), (index.escalate, "memory_of", lambda request, cache, say: self.loaded() or dict(TAKES)),
                                    (index, "MEASURED_ON", ())):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def begin(self, **more):
        shutil.rmtree(self.work / "state", ignore_errors=True)
        self.looks.clear()
        self.asked.clear()
        self.said.clear()
        self.during, self.ends = (lambda name: None), (lambda name: "finished")
        self.hub, self.sent = FakeHub(dict(self.job, **more)), []
        act = self.hub.act

        def keep(action, claim, payload):
            if action == "result":
                self.sent.append(payload["report"])
            if action in ("fail", "release"):
                self.reason = payload["reason"]
            return act(action, claim, payload)
        self.hub.act = keep

    def names(self):
        return [name for name, _, _ in self.asked]

    def at_once(self):
        return {request.get("concurrency", 1) for _, _, request in self.asked}

    def flags(self, report):
        return [row["component"] for row in report["components"] if ((row.get("at_once_chosen") or {}).get("memory") or {}).get("estimate_exceeded")]

    def goes_on(self):
        """The same job is claimed again, now with room."""
        self.room = lambda: self.enough
        self.asked.clear()
        self.said.clear()
        outcome = self.once(self.hub)
        self.assertEqual((outcome["status"], self.hub.status, len(self.sent), self.flags(self.sent[0])), ("completed", "completed", 1, []), self.said)
        self.assertEqual((self.sent[0]["index"]["complete"], [row["state"] for row in self.sent[0]["components"]]), (True, ["complete"] * 4))
        return self.names()

    enough = ROOM

    def test_a_look_that_finds_no_room_before_any_answer_starts_nothing(self):
        for steady in range(3):  # the first look, the one after the server said what it takes, and the one before the first benchmark
            with self.subTest(steady):
                self.begin()
                self.room = lambda: ROOM if len(self.looks) < steady else SHORT  # noqa: B023 - called here and now
                outcome = self.once(self.hub)
                self.assertEqual((outcome["status"], outcome["reason"], self.reason, self.hub.status, self.names(), self.sent), ("failed", NOT_ATTEMPTED, NOT_ATTEMPTED, "failed", [], []), self.said)
                self.assertEqual((list(self.folder.glob("index/index-report.*")), len(self.looks)), ([], max(2, steady + 1)))  # nothing is kept of this model yet, so the first look goes by its file alone

    def test_a_later_look_that_finds_no_room_keeps_what_is_complete_and_the_same_job_goes_on(self):
        for number in (1, 2, 3):
            with self.subTest(number):
                self.begin()
                self.room = lambda: SHORT if len(self.asked) >= number else ROOM  # noqa: B023 - called here and now
                outcome = self.once(self.hub)
                self.assertEqual((outcome["status"], outcome["reason"], self.reason, self.hub.status, self.hub.started), ("released", stopped_after(number), stopped_after(number), "queued", True), self.said)
                self.assertEqual((self.names(), self.sent, (self.folder / "failed.json").exists(), (self.folder / "result.json").exists()), (ORDER[:number], [], False, False))
                kept = {path: path.read_bytes() for path in (self.folder / "index" / "runs").glob("*/*.json")}
                self.assertEqual({path.parent.name for path in kept}, set(ORDER[:number]))
                rows = json.loads((self.folder / "index" / "index-report.json").read_text())
                self.assertEqual(([row["component"] for row in rows["components"] if row["state"] == "complete"], self.flags(rows), rows["index"]["complete"]), (ORDER[:number], [], False))
                self.assertNotIn(index.OVER, (self.folder / "index" / "index-run.json").read_text())
                # Claimed again while there is still no room: nothing is started, and that uses no attempt.
                self.asked.clear()
                self.room = lambda: SHORT
                again = self.once(self.hub)
                self.assertEqual((again["status"], again["reason"], self.hub.started, self.names(), self.sent), ("released", stopped_after(number), False, [], []), self.said)
                self.assertIn("this machine had this job before: %s" % stopped_after(number), self.said)
                self.assertEqual(self.goes_on(), ORDER[number:])
                self.assertIn("this machine had this job before: %s" % stopped_after(number), self.said)
                self.assertTrue(all(path.read_bytes() == content for path, content in kept.items() if path.name in ("run.json", "report.json")))

    def test_a_job_released_for_memory_is_refused_for_the_build_where_the_pin_moved_meanwhile(self):
        """It is not continued with another llama-server, with room or without, and memory is not looked at to find that out."""
        def pinned(build):
            program, libraries = llama_cpp_builds.programs_of(llama_cpp_builds.runtime_id("metal", build))
            whole = {**llama_cpp_builds.table(), "current": build}
            files = {"server": "/s", "server_sha256": program, index.LIBRARIES: libraries, "server_archive_sha256": llama_cpp_builds.archive("metal", build)["sha256"], "runtime": llama_cpp_builds.runtime_id("metal", build)}
            stack = contextlib.ExitStack()
            for target, name, value in ((llama_cpp_builds, "table", lambda: whole), (index, "RUNTIMES", {kind: llama_cpp_builds.runtime_id(kind, build) for kind in llama_cpp_builds.MACHINES}),
                                        (index, "server_files", lambda *_: files)):
                stack.enter_context(mock.patch.object(target, name, value))
            return stack

        for room in (ROOM, SHORT):
            with self.subTest(room):
                self.begin()
                self.room = lambda: SHORT if len(self.asked) >= 2 else ROOM
                with pinned("b13368"):
                    outcome = self.once(self.hub)
                self.assertEqual((outcome["status"], outcome["reason"], self.names()), ("released", stopped_after(2), ORDER[:2]), self.said)
                kept = {path: path.read_bytes() for path in (self.folder / "index").rglob("*") if path.is_file()}
                self.asked.clear()
                self.looks.clear()
                self.room = lambda: room  # noqa: B023 - called here and now
                nothing = mock.Mock(side_effect=AssertionError("nothing may be prepared, fetched or waited for"))
                with pinned("b13714"), mock.patch.object(index, "prepare", nothing), mock.patch.object(index, "server_files", nothing), mock.patch.object(index, "wait_until_free", nothing):
                    outcome = self.once(self.hub)
                words = "the folder of this job holds a run of another llama.cpp build"
                self.assertEqual((outcome["status"], outcome["reason"], self.reason, self.hub.status), ("failed", words, words, "failed"), self.said)
                self.assertEqual((self.names(), self.looks, self.sent), ([], [], []))
                self.assertEqual({path: path.read_bytes() for path in (self.folder / "index").rglob("*") if path.is_file()}, kept)
                self.assertTrue([line for line in self.said if "It was made with the llama.cpp server llama-cpp-b13368-macos-aarch64-metal, and this run would use llama-cpp-b13714-macos-aarch64-metal" in line], self.said)

    def test_with_room_all_the_time_it_completes_without_a_flag(self):
        for more in ({}, {"slots": 1}):
            self.begin(**more)
            self.assertEqual(self.once(self.hub)["status"], "completed", self.said)
            self.assertEqual((self.names(), self.at_once(), len(self.sent), self.flags(self.sent[0])), (ORDER, {1}, 1, []))
            self.assertFalse([line for line in self.said if "WARNING" in line or "had this job before" in line])

    def test_a_number_that_a_job_names_is_never_changed(self):
        many, few = 16000.0, 12000.0  # room for four of them, and for three
        self.enough = many
        self.begin(slots=4)
        self.room = lambda: few
        outcome = self.once(self.hub)
        self.assertEqual((outcome["status"], outcome["reason"], self.names(), self.sent), ("failed", NOT_ATTEMPTED, [], []), self.said)
        self.assertTrue([line for line in self.said if "4 questions at once, the number that was asked for, need about 12.9 GB with the model" in line and "never changes that number by itself" in line], self.said)
        for number in (1, 2, 3):
            for left in (few, SHORT):
                with self.subTest((number, left)):
                    self.begin(slots=4)
                    self.room = lambda: left if len(self.asked) >= number else many  # noqa: B023 - called here and now
                    outcome = self.once(self.hub)
                    self.assertEqual((outcome["status"], outcome["reason"], self.names(), self.at_once(), self.sent), ("released", stopped_after(number), ORDER[:number], {4}, []), self.said)
                    self.assertEqual((self.goes_on(), self.at_once()), (ORDER[number:], {4}))
        self.begin(slots=4)
        self.room = lambda: many
        self.assertEqual((self.once(self.hub)["status"], self.names(), self.at_once(), self.flags(self.sent[0])), ("completed", ORDER, {4}, []), self.said)

    def test_nor_where_the_server_cannot_load_the_model_for_it(self):
        self.enough, tried = 16000.0, []

        def run(request, folder, cache, **more):
            tried.append(request.get("concurrency", 1))
            raise lane.HarnessError(index.NO_ROOM + "; see private/server.log")
        self.begin(slots=4)
        self.room = lambda: self.enough
        with mock.patch.object(lane, "run", run):
            outcome = self.once(self.hub)
        self.assertEqual((outcome["status"], set(tried), self.sent), ("failed", {4}, []), self.said)

    def test_a_server_that_broke_down_is_started_again_only_with_room(self):
        self.begin()
        self.ends = lambda name: sorted(index.BREAKDOWNS - {"interrupted", "killed"})[0]
        self.room = lambda: SHORT if self.asked else ROOM
        outcome = self.once(self.hub)
        self.assertEqual((outcome["status"], outcome["reason"], self.names(), self.sent), ("released", stopped_after(0), ORDER[:1], []), self.said)
        self.ends = lambda name: "finished"
        self.assertEqual(self.goes_on(), ORDER)

    def test_a_worker_that_was_killed_looks_before_its_first_start_and_says_what_was_before(self):
        def killed(name):
            if name == "ifbench":
                raise Killed

        self.begin()
        self.during = killed
        with self.assertRaises(Killed):
            self.once(self.hub)
        self.assertEqual((self.hub.status, (self.work / "state" / "claim.json").exists()), ("claimed", True))
        self.during, self.room = (lambda name: None), lambda: SHORT
        self.asked.clear()
        outcome = self.once(self.hub)
        self.assertEqual((outcome["status"], outcome["reason"], self.names(), self.hub.status), ("released", stopped_after(2), [], "queued"), self.said)
        self.assertEqual(self.goes_on(), ORDER[2:])
        # Killed while the model was loaded for its figures: no question was asked, so it was not attempted.
        self.begin()
        self.room = lambda: ROOM

        def loading():
            raise Killed
        self.loaded = loading
        with self.assertRaises(Killed):
            self.once(self.hub)
        self.loaded, self.room = (lambda: None), lambda: SHORT
        outcome = self.once(self.hub)
        self.assertEqual((outcome["status"], outcome["reason"], self.names(), self.hub.status), ("failed", NOT_ATTEMPTED, [], "failed"), self.said)

    def test_a_job_taken_up_again_says_which_of_the_three_it_was(self):
        def unheard(action):
            """The Hub does not hear how the job ended, so the next claim gets it again."""
            act = self.hub.act

            def lost(asked, claim, payload):
                if asked == action:
                    raise jobs.Unreachable("no answer")
                return act(asked, claim, payload)
            return mock.patch.object(self.hub, "act", lost)

        self.begin()
        self.room = lambda: SHORT
        with unheard("fail"):
            self.assertEqual(self.once(self.hub)["status"], "unconfirmed")
        self.said.clear()
        self.assertEqual(self.once(self.hub)["reason"], NOT_ATTEMPTED)
        self.assertIn("this machine had this job before: %s" % NOT_ATTEMPTED, self.said)

        self.begin()
        self.room = lambda: SHORT if self.asked else ROOM
        with unheard("release"):
            self.assertEqual(self.once(self.hub)["status"], "unconfirmed")
        self.goes_on()
        self.assertIn("this machine had this job before: %s" % stopped_after(1), self.said)

        self.begin()  # the guard's ending is of a benchmark that was being asked, and the run's report is sent
        self.room, self.ends = (lambda: ROOM), lambda name: "memory_pressure_critical" if name == "livecodebench" else "finished"
        with unheard("result"):
            self.assertEqual(self.once(self.hub)["status"], "unconfirmed")
        self.said.clear()
        self.assertEqual(self.once(self.hub)["status"], "completed", self.said)
        before = [line for line in self.said if line.startswith("this machine had this job before: ")]
        self.assertEqual(len(before), 1)
        self.assertIn("LiveCodeBench v6 started, stopped at the memory guard", before[0])
        self.assertFalse(any(words in before[0] for words in (NOT_ATTEMPTED, index.STOPPED_OVER_BUDGET)))

    def test_a_reason_fits_what_the_hub_keeps(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(index, "finished_here", lambda _output: list(index.COMPONENTS)))
            stack.enter_context(mock.patch.object(index, "asked_before", lambda _folder: True))
            for names in (*(tier for tier in index.TIERS.values()), index.COMPONENTS):
                words = index.over_budget_ending(self.work, names)
                self.assertTrue(len(words) <= 300 and words.isprintable() and ": " not in words, words)


if __name__ == "__main__":
    unittest.main()
