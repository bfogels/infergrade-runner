"""One memory rule before every start that nobody watches: the real worker and the real index run, with a stand-in Hub, lane and machine.

The machine's free memory is a list of readings that can fall at any look. No model, no server, no network.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ast
import contextlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest import mock

from infergrade import experimental_jobs as jobs, llama_cpp_builds, public_harness as lane
from with_linux_servers import setUpModule, tearDownModule  # noqa: F401
import test_capability_index_job as worker
from test_capability_index_job import FakeHub, index

NOT_ATTEMPTED = "memory estimate exceeded available budget, run not attempted"
UNKNOWN = "run stopped before the next start because the free memory or the model's own memory figure was unavailable, %d of 4 benchmarks complete%s"
STOPPED = "run started, stopped before the next benchmark because the memory estimate exceeded available budget, %d of 4 benchmarks complete%s"
ORDER = ["gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench"]
NAMES = ["GPQA Diamond", "MMLU-Pro", "IFBench", "LiveCodeBench v6"]
ROOM, SHORT = 9000.0, 5900.0  # for one question at a time of 40,960 tokens (2 GiB) beside a model of 5,000 MiB, and for none
TAKES = {"cache_mib_per_token": 0.05, "other_mib": 5000.0, "working_set_mib": 27648.0, "processor_mib": 100.0}


REAL_MEMORY_OF = index.escalate.memory_of


def stopped_after(count):
    return STOPPED % (count, " (%s)" % ", ".join(NAMES[:count]) if count else "")


def unknown_after(count):
    return UNKNOWN % (count, " (%s)" % ", ".join(NAMES[:count]) if count else "")


class Killed(BaseException):
    """The worker ends in this moment, and says nothing to anyone."""


class UnattendedMemory(worker.RealRunHere):
    def setUp(self):
        super().setUp()
        self.assertEqual((index.INDEX, index.TIERS["quick"].keys()), ("capability-index-v0.2", set(ORDER)))
        self.room, self.looks = (lambda: ROOM), []

        def free(enough=None):
            self.looks.append(self.room())
            return self.looks[-1] if self.looks[-1] is None else {"mib": self.looks[-1], "stands": False}

        self.takes = TAKES
        self.loaded, self.real_memory_of = (lambda: None), REAL_MEMORY_OF
        for target, name, value in ((lane, "default_cache", lambda: self.work / "cache"), (index.escalate, "mac_memory", free), (index.escalate, "MAC_SETTLES_SECONDS", 0),
                                    (index.escalate, "memory_of", lambda request, cache, say, go=None: self.loaded() or (self.takes and dict(self.takes))),
                                    (index, "MEASURED_ON", ())):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def begin(self, **more):
        shutil.rmtree(self.work / "state", ignore_errors=True)
        self.looks.clear()
        self.asked.clear()
        self.assertFalse([line for line in self.said if "WARNING" in line])  # it is for a person, and nobody would see it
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

    @contextlib.contextmanager
    def measuring(self, fails=None):
        """The real choice of the number at once, with stand-ins for its server and its readings, of which more at once is faster."""
        measured, self.bursts = index.at_once_measured, []

        def burst(_base, _sampler, count, *_):
            self.bursts.append(count)
            if fails:
                raise fails
            return count * 100.0
        with contextlib.ExitStack() as stack:
            for target, name, value in ((index, "MEASURED_ON", ("metal",)), (measured, "burst", burst), (measured, "busy", lambda *_, **__: None), (lane, "_free_port", lambda: 18080),
                                        (lane, "leashed", lambda *_: contextlib.nullcontext()), (lane, "_wait_ready", lambda *_: None)):
                stack.enter_context(mock.patch.object(target, name, value))
            plain = lane.run
            stack.enter_context(mock.patch.object(lane, "run", lambda *given, settle=None, by_this_macs_memory=False, **named: plain(*given, **named)))
            yield

    def test_a_number_chosen_before_a_measurement_is_held_against_the_memory_after_it(self):
        many, one = 16000.0, 9000.0  # room for four at once, and for one
        for fails in (None, OSError("the server went away"), lane.HarnessError("the server did not answer")):
            for left, places in ((many, 1 if fails else 4), (one, 1), (SHORT, 0)):  # without a reading it is one from the start, and nothing is left to make smaller
                with self.subTest((fails, left)), self.measuring(fails):
                    self.begin()
                    shutil.rmtree(self.work / "cache", ignore_errors=True)
                    self.room = lambda: left if self.bursts else many  # noqa: B023 - called here and now
                    outcome = self.once(self.hub)
                    self.assertTrue(self.bursts)
                    if not places:
                        self.assertEqual((outcome["status"], outcome["reason"], self.names(), self.sent), ("failed", NOT_ATTEMPTED, [], []), self.said)
                        continue
                    self.assertEqual((outcome["status"], self.names(), [request.get("concurrency", 1) for _, _, request in self.asked], self.flags(self.sent[0])), ("completed", ORDER, [places] * 4, []), self.said)
                    first = self.sent[0]["components"][0]["at_once_chosen"]
                    self.assertEqual((first["used"], first.get("capped"), "measurement" in first),
                                     (places, None if places == 4 or fails else {"from": 4, "to": 1, "because": "less_memory_was_free_at_the_start"}, True))

    def numbers(self):
        """With how many at once each server was really started, in order."""
        return [request.get("concurrency", 1) for _, _, request in self.asked]

    def reported(self):
        return [row["slots"] for row in self.sent[0]["components"]]

    def test_nothing_starts_where_the_free_memory_cannot_be_read(self):
        many = 16000.0
        for named in ({}, {"slots": 4}):
            for number in range(4):  # no reading from the first look on, after the measurement or the load, and after one or two benchmarks
                for broken in (None, float("nan"), "many"):
                    with self.subTest((named, number, broken)), self.measuring():
                        self.begin(**named)
                        shutil.rmtree(self.work / "cache", ignore_errors=True)
                        self.room = lambda: broken if (number == 0 or number == 1 and (self.bursts or named and len(self.looks) > 1) or number > 1 and len(self.asked) >= number - 1) else many  # noqa: B023
                        outcome, complete = self.once(self.hub), max(0, number - 1)
                        self.assertEqual((outcome["status"], outcome["reason"], self.hub.status, self.hub.started), ("released", unknown_after(complete), "queued", True), self.said)
                        self.assertEqual((self.names(), self.numbers(), self.sent), (ORDER[:complete], [4] * complete, []))
                        self.assertFalse([line for line in self.said if "exceeded available budget" in line])  # it is not known to be too little
                        if not complete:
                            self.assertFalse(list(self.folder.glob("index/index-report.*")))
                        self.enough = many
                        self.assertEqual((self.goes_on(), self.numbers(), self.reported()), (ORDER[complete:], [4] * (4 - complete), [4] * 4), self.said)
                        self.assertIn("this machine had this job before: %s" % unknown_after(complete), self.said)

    def test_nor_where_what_the_model_takes_is_not_known(self):
        for named in ({}, {"slots": 4}, {"slots": 1}):
            for takes in (None, {name: value for name, value in TAKES.items() if name != "cache_mib_per_token"}, {**TAKES, "other_mib": float("nan")}, {**TAKES, "working_set_mib": None}):
                with self.subTest((named, takes)), self.measuring():
                    self.begin(**named)
                    self.room, self.takes = (lambda: 16000.0), takes
                    outcome = self.once(self.hub)
                    self.assertEqual((outcome["status"], outcome["reason"], self.hub.started, self.names(), self.bursts), ("released", unknown_after(0), True, [], []), self.said)

    def test_an_answer_that_has_expired_is_renewed_only_by_a_reading(self):
        room = []
        self.room = lambda: room.pop(0)
        for later, error in ((16000.0, None), (9000.0, lane.NoRoom), (SHORT, lane.NoRoom), (None, lane.NoReading)):
            gate = index.Gate("metal", None, [dict(TAKES)], True, False, self.said.append, lambda _context: 0)
            room[:] = [16000.0, later]
            go = gate.ask(4, 40960)
            go.until = 0.0
            with contextlib.nullcontext() if error is None else self.assertRaises(error) as raised:
                go.spend(4, 40960)
            self.assertEqual((room, error and type(raised.exception)), ([], error))
        # The load that shows what the model takes needs a reading as well, and a person's run is held by none of it.
        for reading, error in ((None, lane.NoReading), ({"mib": 16000.0}, None)):
            room[:] = [None]
            with contextlib.nullcontext() if error is None else self.assertRaises(error):
                index.Gate("metal", None, [], True, False, self.said.append, lambda _context: 0).first({"bytes": 1 << 20}, 4096).spend(1, 4096, reading)
        by_hand = index.Gate("metal", None, [None], False, True, self.said.append, lambda _context: 9)
        self.assertEqual(by_hand.ask(4, 40960).at_once, 4)
        # On a card a server that finds no room ends by itself.
        with mock.patch.object(index.escalate, "free_gpu_mib", lambda: None):
            self.assertEqual(index.Gate("cuda", None, [dict(TAKES)], True, True, self.said.append, lambda _context: 0).ask(4, 40960).at_once, 4)

    def test_the_gate_itself_holds_a_run_to_the_number_it_began_with(self):
        self.room = lambda: 16000.0
        gate = index.Gate("metal", None, [dict(TAKES)], True, False, self.said.append, lambda context: 4 if context == 40960 else 0)
        self.assertEqual((gate.ask(4, 40960).at_once, gate.ask(2, 8192).at_once), (4, 2))
        for other in (1, 2, 3, 5):
            with self.assertRaisesRegex(lane.NotCleared, "this run has asked with 4 at once"):
                gate.ask(other, 40960)
        self.assertEqual([gate.ask(1, 40960, alone=True).at_once, gate.ask(2, 40960, own=True).at_once, gate.ask(2, 40960, trial=True).at_once], [1, 2, 2])
        self.room = lambda: 9000.0
        with self.assertRaisesRegex(lane.NoRoom, "4 questions at once, the number that this run began with"):
            gate.ask(4, 40960)

    def test_a_later_measurement_changes_nothing_once_the_run_has_asked(self):
        def readings(first_fails, all_fail=False):
            def burst(_base, _sampler, count, *_):
                self.bursts.append(count)
                if all_fail or first_fails and len(self.bursts) <= 2:  # both tries of the first measurement
                    raise OSError("the server went away")
                return 700.0 if count == 2 else 100.0  # two at once would be fastest
            return burst

        self.enough = 16000.0
        for case, burst, places in (("the first fails", readings(True), 1), ("all fail", readings(False, True), 1), ("all succeed", readings(False), 2)):
            for stops_after in (0, 1, 2, 3):
                with self.subTest((case, stops_after)), self.measuring(), mock.patch.object(index.at_once_measured, "burst", burst):
                    self.begin()
                    shutil.rmtree(self.work / "cache", ignore_errors=True)
                    self.room = lambda: SHORT if stops_after and len(self.asked) >= stops_after else self.enough  # noqa: B023 - called here and now
                    outcome = self.once(self.hub)
                    if stops_after:
                        self.assertEqual((outcome["reason"], self.numbers()), (stopped_after(stops_after), [places] * stops_after), self.said)
                        # Room for the smaller number alone is no reason to go on with that.
                        self.asked.clear()
                        self.room = lambda: 9000.0 if places > 1 else SHORT  # noqa: B023
                        self.assertEqual((self.once(self.hub)["reason"], self.numbers()), (stopped_after(stops_after), []), self.said)
                        self.assertEqual((self.goes_on(), self.numbers()), (ORDER[stops_after:], [places] * (4 - stops_after)), self.said)
                    else:
                        self.assertEqual((outcome["status"], self.numbers()), ("completed", [places] * 4), self.said)
                    self.assertEqual((self.reported(), self.flags(self.sent[0])), ([places] * 4, []))
                    self.assertEqual({row["at_once_chosen"]["used"] for row in self.sent[0]["components"]}, {places})

    def test_a_number_that_this_run_has_asked_with_is_never_made_smaller(self):
        self.enough = 16000.0
        with self.measuring():
            for left in (9000.0, SHORT):  # room for one at once, and for none
                with self.subTest(left):
                    self.begin()
                    self.room = lambda: left if len(self.asked) >= 2 else 16000.0  # noqa: B023 - called here and now
                    outcome = self.once(self.hub)
                    self.assertEqual((outcome["status"], outcome["reason"], self.names(), self.at_once(), self.sent), ("released", stopped_after(2), ORDER[:2], {4}, []), self.said)
                    self.asked.clear()
                    self.room = lambda: left  # noqa: B023
                    self.assertEqual((self.once(self.hub)["reason"], self.names()), (stopped_after(2), []), self.said)
                    self.assertEqual((self.goes_on(), self.at_once()), (ORDER[2:], {4}))

    def test_an_answer_is_good_for_one_start_of_its_own_number_in_that_moment(self):
        looks = []
        go = lambda **named: lane.Go(4, 4096, lambda *given: looks.append(given), **named)  # noqa: E731
        one = go()
        one.spend(4, 4096)
        self.assertEqual(looks, [])
        one.spend(4, 4096)  # a second start, after the first took its time
        self.assertEqual(looks, [(4, 4096, None)])
        with mock.patch.object(lane, "FRESH_SECONDS", -1.0):  # a digest, a lock or a wait came between
            go().spend(4, 4096)
        go(read=False).spend(4, 4096, {"mib": 1})
        self.assertEqual(looks[1:], [(4, 4096, None), (4, 4096, {"mib": 1})])
        for other in ((3, 4096), (5, 4096), (4, 8192)):
            with self.assertRaisesRegex(lane.NotCleared, "the memory was looked at for 4 at once"):
                go().spend(*other)

    def test_every_start_of_a_model_server_needs_the_answer(self):
        """The five places that start one, each called for real up to the start itself."""
        class Started(Exception):
            pass

        request = {"model": {"path": "/m", "label": "m", "sha256": "0" * 64}, "server": {"mode": "managed", "binary": str(self.server), "binary_sha256": "0" * 64, "context_tokens": 4096, "gpu_layers": 99},
                   "sampler": self.job["sampler"], "customer": {"path": "/c", "context_tokens": 4096, "threads": 1}}
        private = self.work / "private"
        private.mkdir()
        stop = SimpleNamespace(reason=None)
        measure = lambda go: index.at_once_measured.measured(request, 4, {}, self.work / "cache", lambda _line: None, gate=(lambda places, context: go) if go else None)  # noqa: E731
        memory_of = self.real_memory_of
        starts = {"the load that shows what a model takes": (1, lambda go: memory_of(request, self.work / "cache", lambda _line: None, go)),
                  "the measurement": (4, measure),
                  "one queue": (4, lambda go: index.queue.Queue(self.work / "queue", 4).serves(request, stop, lambda _line: None, go).__enter__()),
                  "agent tasks": (1, lambda go: index.agent_tasks._server(request, private, stop, 0.0, go=go).__enter__()),
                  "a second model beside it": (None, lambda go: lane.tau2.customer(request, {}, 18081, private, {}, lambda *_: None, go).__enter__())}
        with contextlib.ExitStack() as stack:
            for target, name, value in ((lane, "leashed", mock.Mock(side_effect=Started)), (index.at_once_measured, "busy", lambda *_, **__: None), (index.agent_tasks, "_as_panel", lambda one: one),
                                        (index.agent_tasks, "_with_pi", lambda _one: False), (lane.tau2, "_taken", lambda _port: False), (index.escalate, "mac_look", lambda: None)):
                stack.enter_context(mock.patch.object(target, name, value))
            stack.enter_context(lane.every_start_needs_an_answer())
            for name, (places, start) in starts.items():
                with self.subTest(name):
                    try:
                        self.assertIn("without a look at the memory", start(None)["not_measured"])
                    except lane.NotCleared as error:
                        self.assertIn("without a look at the memory", str(error))
                    lane.leashed.assert_not_called()
                    if places:  # an answer for another number
                        try:
                            self.assertIn("the memory was looked at for 7", start(lane.Go(7, 4096, None))["not_measured"])
                        except lane.NotCleared as error:
                            self.assertIn("the memory was looked at for 7", str(error))
                        lane.leashed.assert_not_called()
                    with self.assertRaises(Started):
                        start(lane.Go(places or 1, 4096, lambda *_: None))
                    lane.leashed.reset_mock()

    def test_no_code_of_an_index_run_starts_a_model_server_in_another_way(self):
        source, found = Path(index.__file__).parent, {}
        others = {"endpoint_performance.py", "engine_qualification.py", "ifbench_cell.py", "packet_a_verifier.py", "public_harness_compare.py"}  # other commands, and two that only compare a line
        for path in source.glob("*.py"):
            for function in (node for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
                for call in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
                    name = getattr(call.func, "attr", getattr(call.func, "id", None))
                    if name == "leashed" and "server_command" in ast.dump(call) or name == "serving":
                        found.setdefault(path.name, set()).add(function.name)
                    if path.name == "capability_index.py" and ast.unparse(call.func) in ("lane.run", "queue.run", "agent_tasks.run", "at_once_measured.measured", "escalate.memory_of"):
                        self.assertTrue(any(word.arg in ("go", "gate") for word in call.keywords) or ast.unparse(call.args[-1]) == "go", ast.unparse(call)[:100])
        self.assertEqual({name: functions for name, functions in found.items() if name not in others},
                         {"public_harness.py": {"serving", "_run_locked", "launched"}, "public_harness_queue.py": {"serves"}, "public_harness_escalate.py": {"memory_of"}, "capability_index_at_once.py": {"measured", "server"},
                          "agent_tasks.py": {"_server"}, "public_harness_tau2.py": {"customer"}})

    def test_a_person_is_warned_with_the_number_that_is_started(self):
        said, memory = [], [dict(TAKES)]
        gate = index.Gate("metal", None, memory, False, False, said.append, lambda _context: 0)
        self.room = lambda: 9000.0
        go = gate.ask(4, 40960)
        self.assertEqual((go.at_once, go.capped), (4, None))
        self.assertIn("4 questions at once, the number that was chosen, need about 12.9 GB with the model, and 7.9 GB can be used. The run starts all the same, with 4 at once.", said[0])
        gate.ask(4, 40960)
        self.assertEqual(len(said), 1)
        self.room = lambda: SHORT
        gate.ask(1, 40960)
        self.assertIn("one question at a time needs about 6.9 GB with the model, and 5.0 GB can be used. The run starts all the same, one at a time.", said[1])

    def test_a_reason_fits_what_the_hub_keeps(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(index, "finished_here", lambda _output: list(index.COMPONENTS)))
            stack.enter_context(mock.patch.object(index, "asked_before", lambda _folder: True))
            for names in (*(tier for tier in index.TIERS.values()), index.COMPONENTS):
                for error in (lane.NoRoom("x"), lane.NoReading("x")):
                    words = index.over_budget_ending(self.work, names, error)
                    self.assertTrue(len(words) <= 300 and words.isprintable() and ": " not in words, words)


if __name__ == "__main__":
    unittest.main()
