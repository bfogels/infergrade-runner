"""Agent-task lane. The opt-in half needs Docker on Linux, the prepared Harbor and a stand-in model server."""
import contextlib
from datetime import datetime, timedelta, timezone
import inspect
import errno
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import agent_tasks as agents
from infergrade import public_harness as lane
from test_public_harness import make_request

PINS = agents.load_tasks()
TASK = next(task for task in PINS["tasks"] if task["name"] == "log-summary-date-ranges")
# What the tests' setup printed on 21 December 2026, when the agent's own `apt-get install` still ran at its deadline.
LOCKED = b"""Reading package lists...
E: Could not get lock /var/lib/dpkg/lock-frontend. It is held by process 496 (apt-get)
E: Unable to acquire the dpkg frontend lock (/var/lib/dpkg/lock-frontend), is another process using it?
/tests/test.sh: line 8: curl: command not found
/tests/test.sh: line 19: uvx: command not found
"""


def agent_request(work, tasks="log-summary-date-ranges", trials=1, limits=None, **behavior):
    base = make_request(work, **behavior)
    return {"request_version": agents.REQUEST_VERSION, "tasks": tasks, "trials": trials, "protocol": "paired_v1", "model": base["model"],
            "server": dict(base["server"], context_tokens=32768),
            "limits": {"turns_per_task": 2, "output_tokens_per_reply": 512, "total_output_tokens": 100000, "wall_seconds": 900, "time_multiplier": 1,
                       "free_disk_gb": 5, **(limits or {})}}


# A container that did not start: the model was never asked, so this trial may run once more.
NOT_STARTED = {"error": "RuntimeError", "rewards": None, "agent": False, "tests": None}
SILENT = {"tokens": 0, "read": 0}  # Harbor counted nothing, in or out: the model never answered
GUARD = lane._resources() / "agent_tasks/network-guard.yaml"


def harbor_records(settings, digest):
    """(lock, agent_info) as Harbor 0.30.0 writes them for this job file: the settings it was given, and its own defaults."""
    agent = settings["agents"][0]
    lock = {"schema_version": 2, "install_only": False, "timeout_multiplier": 1.0, "agent_timeout_multiplier": settings["agent_timeout_multiplier"], "artifacts": [], "bridge_inputs": {},
            "task": {"name": Path(settings["tasks"][0]["path"]).name, "type": "local", "digest": digest, "path": settings["tasks"][0]["path"]},
            "agent": {**agent, "extra_allowed_hosts": [], "mcp_servers": [], "resume_trajectory": False, "skills": [], "skip_model_parsing": False},
            "environment": {**settings["environment"], "cpu_enforcement_policy": "auto", "memory_enforcement_policy": "auto", "extra_allowed_hosts": [], "force_build": False,
                            "kwargs": {}, "record": False, "stream": False},
            "extra_docker_compose": [{"path": name, "digest": "sha256:" + lane._sha256_file(Path(name))} for name in settings["environment"]["extra_docker_compose"]],
            "override_error_policy": {}, "skills": [], "verifier": {"disable": False, "environment_mode": "shared"}}
    provider, _, name = agent["model_name"].partition("/")
    return lock, {"name": agent["name"], "version": agent["kwargs"].get("version", "2.0.0"), "model_info": {"name": name, "provider": provider}}


def listed(tests, passed=True):
    """The counts of a test listing, as every pinned task writes them. With `passed` False, one test fails."""
    if type(tests) is not int:
        return tests if isinstance(tests, dict) else {"tests": tests}
    failed = 0 if passed else min(1, tests)
    return {"tests": tests, "passed": tests - failed, "failed": failed, "skipped": 0, "pending": 0, "other": 0}


def listing(tests, passed=True):
    """The part of a test listing that is read: its counts, and one row for each test. A dict gives both, or only the counts."""
    if isinstance(tests, dict) and "summary" in tests:
        return tests
    counts = listed(tests, passed)
    rows = [{"name": "test", "status": name} for name, count in counts.items() if name != "tests" and type(count) is int for _ in range(count)]
    return {"summary": counts, "tests": rows}


class AccountingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        # A link that lets nothing pass beyond the stop, so the allowance is also the stop. One test changes it.
        patcher = mock.patch.object(agents, "rated_mbit", return_value=0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def trial(self, digest=TASK["digest"], error=None, rewards=({"reward": 1.0}), turns=3, copies=1, tests=4, printed=None, tokens=5):
        self.trial_into(self.work / "job", digest, error, rewards, turns, copies, tests, tokens, printed=printed)
        return agents.read_trial(self.work / "job", TASK)

    def trial_into(self, job, digest=TASK["digest"], error=None, rewards=({"reward": 1.0}), turns=3, copies=1, tests=4, tokens=5, read=10, agent=True, printed=None, done=None, failed=None, where="_run_agent_phase", began=None, result=True):
        """What Harbor leaves for one job. `agent=False`: the task failed in setup, before the agent was installed.
        `done` and `failed` are when the agent stopped and when the error came, in seconds from now, or as Harbor wrote it.
        `where` is the part of Harbor's trial that the error passed through, and `began` whether the tests had begun.
        `result=False`: Harbor ended before it wrote one, as after a crash of its own."""
        shutil.rmtree(job, ignore_errors=True)
        job.parent.mkdir(parents=True, exist_ok=True)
        if not (job.parent / "job.json").exists():  # Runner writes it before every try
            (job.parent / "job.json").write_text(json.dumps(agents.job_config(agent_request(self.work), TASK, Path("/tasks"), GUARD, job.parent, "http://127.0.0.1:1/v1", 32768)))
        lock, info = harbor_records(json.loads((job.parent / "job.json").read_text()), digest)
        for n in range(copies):
            folder = job / ("trial-%d" % n)
            folder.mkdir(parents=True)
            when = lambda moment: (datetime.now(timezone.utc) + timedelta(seconds=moment)).isoformat() if type(moment) is int else moment  # noqa: E731
            (folder / "verifier").mkdir()
            began = where == "_run_verifier" if began is None else began
            trace = "".join('  File "trial.py", line 1, in %s\n    await it\n' % name for name in ("run", *(("_run",) if agent else ()), where if agent else "_prepare")) + "%s%s\n" % ("asyncio.exceptions." if error == "CancelledError" else "", error)
            if error:
                (folder / "exception.txt").write_text(trace)
            if tests is not None:
                (folder / "verifier/ctrf.json").write_text(json.dumps({"results": listing(tests, bool((rewards or {}).get("reward")))}))
            if printed is not None:
                (folder / "verifier/test-stdout.txt").write_bytes(printed)
            (folder / "lock.json").write_text(json.dumps(lock))
            (folder / "result.json").write_text(json.dumps({"agent_info": info,
                "exception_info": error and {"exception_type": error, "exception_message": "secret /srv/x", "exception_traceback": trace, "occurred_at": when(failed) or "2026-12-19T10:01:31Z"}, "verifier_result": {"rewards": rewards},
                "agent_result": {"n_input_tokens": read, "n_output_tokens": tokens, "metadata": {"n_episodes": turns, "summarization_count": 0}} if agent else None,
                "environment_setup": {"started_at": "2026-12-19T09:59:50Z", "finished_at": "2026-12-19T09:59:57Z"},
                "agent_setup": {"started_at": "2026-12-19T09:59:57Z", "finished_at": "2026-12-19T10:00:00Z"} if agent else None,
                "agent_execution": {"started_at": "2026-12-19T10:00:00Z", "finished_at": when(done) or "2026-12-19T10:01:30.5Z"} if agent else None, "verifier": {"started_at": when(failed) or "2026-12-19T10:01:31Z"} if began else None}))
            if not result:
                (folder / "result.json").unlink()
                (folder / "verifier/ctrf.json").unlink()

    def test_only_a_trial_whose_tests_ran_counts(self):
        for change, status, passed, ending in (
                ({}, "graded", True, "finished"), ({"rewards": {"reward": 0}}, "graded", False, "finished"),
                ({"error": "AgentTimeoutError", "rewards": {"reward": 0.0}}, "graded", False, "out_of_time"),
                ({"error": "AgentTimeoutError"}, "graded", True, "out_of_time"), ({"error": "VerifierTimeoutError"}, "ungraded", None, "error:VerifierTimeoutError"),
                ({"error": "bad /srv/name"}, "ungraded", None, "error"), ({"rewards": None}, "ungraded", None, "finished"),
                ({"rewards": {"reward": 0.5}}, "ungraded", None, "finished"), ({"rewards": {"reward": 1, "x": 1}}, "ungraded", None, "finished"),
                ({"turns": 0}, "ungraded", None, "no_reply_on_record"), ({"turns": None, "tokens": 0, "error": "AgentTimeoutError", "rewards": {"reward": 0}}, "ungraded", None, "out_of_time"), ({"turns": 1, "tokens": 0}, "ungraded", None, "no_reply_on_record"),
                ({"turns": 1, "tokens": 0, "error": "AgentTimeoutError", "rewards": {"reward": 0}}, "graded", False, "out_of_time"), ({"turns": 2, "tokens": 0}, "graded", True, "finished"), ({"copies": 0}, "ungraded", None, "no_result"),
                ({"rewards": {"reward": 0}, "tests": None}, "ungraded", None, "tests_did_not_start"), ({"tests": 0}, "ungraded", None, "the_tests_show_no_pass"),
                # WD-321: a 1 that the listing contradicts is no grade. A 0 needs no more than a listing, also if the tests could not be read.
                ({"tests": 0, "rewards": {"reward": 0}}, "graded", False, "finished"), ({"tests": {**listed(4), "passed": 0, "failed": 4}}, "ungraded", None, "the_tests_show_no_pass"),
                ({"tests": {**listed(4), "passed": 0, "skipped": 4}}, "ungraded", None, "the_tests_show_no_pass"), ({"tests": {**listed(4), "passed": 3, "failed": 1}}, "ungraded", None, "the_tests_show_no_pass"),
                ({"tests": {**listed(4), "passed": 3, "skipped": 1}}, "graded", True, "finished"), ({"tests": {**listed(4), "passed": 5}}, "ungraded", None, "the_tests_show_no_pass"),
                ({"tests": {"tests": 4}}, "ungraded", None, "the_tests_show_no_pass"), ({"tests": {"tests": 4}, "rewards": {"reward": 0}}, "graded", False, "finished"),
                ({"tests": {**listed(4), "failed": None}}, "ungraded", None, "the_tests_show_no_pass"), ({"tests": listed(4), "rewards": {"reward": 0}}, "graded", False, "finished"),
                ({"tests": 0, "error": "AgentTimeoutError"}, "ungraded", None, "the_tests_show_no_pass"),
                # A result that can earn no grade needs no test listing, whatever shape that has.
                ({"error": "VerifierTimeoutError", "tests": "x"}, "ungraded", None, "error:VerifierTimeoutError"), ({"turns": 0, "tests": "x"}, "ungraded", None, "no_reply_on_record")):
            with self.subTest(change=change):
                row = self.trial(**change)
                self.assertEqual((row["status"], row["passed"], row["ending"]), (status, passed, ending))
                self.assertNotIn("srv", json.dumps(row))
        # Not known is never "no result" and never "the tests did not start": a rerun could replace a grade that is there.
        for change, why in (({"tests": "x"}, "test listing of a shape"), ({"tests": True}, "test listing of a shape"), ({"tests": -1}, "counts that are none"),
                            ({"tests": {**listed(4), "failed": True}}, "counts that are none"), ({"tests": {**listed(4), "passed": 4.0}}, "counts that are none"), ({"copies": 2}, "more than one result")):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, why):
                self.trial(**change)
        self.assertEqual(self.trial()["test_counts"], listed(4))
        self.assertEqual(self.trial(tests=0)["test_counts"], listed(0))
        self.assertNotIn("test_counts", self.trial(rewards={"reward": 0}, tests=None))
        # The counts and the rows of one listing have to agree before a 1 counts. Beside a 0 they only stand in the report.
        def rows(*names):
            return [{"name": "test%d" % n, "status": name} for n, name in enumerate(names)]
        whole, all_passed = listed(4), rows(*["passed"] * 4)
        for name, summary, tests, status in (
                ("agree", whole, all_passed, "graded"), ("one of four passed", {**whole, "passed": 1, "skipped": 3}, rows("passed", *["skipped"] * 3), "graded"),
                ("counts too high", {**whole, "skipped": 4}, rows(*["skipped"] * 4), "ungraded"), ("rows failed", whole, rows(*["failed"] * 4), "ungraded"),
                ("no rows", whole, [], "ungraded"), ("no list", whole, None, "ungraded"), ("rows of another shape", whole, ["passed"] * 4, "ungraded"), ("unknown word", whole, rows("passed", "passed", "passed", "fine"), "ungraded"),
                ("counts too low", {**whole, "passed": 1}, rows("passed"), "ungraded"), ("rows too few", whole, rows("passed"), "ungraded"), ("rows too many", whole, all_passed + rows("passed"), "ungraded"),
                ("both do not add up", {**whole, "passed": 3}, rows("passed", "passed", "passed", "fine"), "ungraded")):
            with self.subTest(listing=name):
                row = self.trial(tests={"summary": summary, "tests": tests})
                self.assertEqual((row["status"], row["harbor_wrote"], row["test_counts"]), (status, 1, summary))
                self.assertEqual(self.trial(tests={"summary": summary, "tests": tests}, rewards={"reward": 0})["passed"], False)
        row = self.trial()
        self.assertEqual((row["agent_seconds"], row["setup_seconds"], row["test_seconds"]), (90.5, 10.0, None))
        with self.assertRaisesRegex(lane.HarnessError, "other files"):
            self.trial(digest="sha256:other")

    def test_a_deadline_that_ran_on_while_the_machine_slept_is_no_grade(self):
        """Harbor's clock runs on during sleep. Awake, it stops an agent at the limit. Asleep, it may be 30 seconds late or more."""
        started = datetime(2026, 12, 19, 10, tzinfo=timezone.utc)

        def ended(seconds, reward=0, error="AgentTimeoutError"):
            return {"error": error, "rewards": {"reward": reward}, "done": (started + timedelta(seconds=seconds)).isoformat()}

        def read(**ending):
            self.trial_into(self.work / "one/job", **ending)
            return agents.read_trial(self.work / "one/job", TASK)
        limit = TASK["agent_seconds"]
        for reward in (0, 1):
            for seconds, graded in ((limit, True), (limit + 29.94, True), (limit + 29.96, True), (limit + 29.999999, True), (limit + 30, False), (limit + 30.01, False), (8 * 3600, False)):
                with self.subTest(reward=reward, seconds=seconds):
                    row = read(**ended(seconds, reward))
                    self.assertEqual((row["status"], row["passed"], row["ending"]), ("graded", bool(reward), "out_of_time") if graded else ("ungraded", None, "time_ran_on_without_the_agent"))
                    self.assertEqual((row["harbor_wrote"], row["agent_out_of_time"], row["agent_seconds"], row.get("harbors_clock_seconds"), "test_counts" in row),
                                     (reward, True, *((seconds, None) if graded else (None, seconds)), graded))
        self.assertEqual(read(**ended(limit + 30, 1, None))["status"], "graded", "an agent that ended by itself lost no time")
        # A longer limit was asked for: then it is that one.
        row = {"agent_seconds": limit * 2 + 29}
        self.assertEqual((agents.time_ran_on(row, TASK, 2.0), agents.time_ran_on(row, TASK, 1.0), agents.time_ran_on({"agent_seconds": None}, TASK, 1.0)), (False, True, False))
        # The model had answered, so there is no second answer, whatever Harbor wrote.
        for reward in (0, 1):
            with self.subTest(resumed=reward), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, reports = self.logged([(1, [5]), (1, [5])], [ended(8 * 3600, reward), {}], times=2)
                self.assertEqual((len(ran), reports[1]["state"], reports[1]["summary"]["rate"], reports[1]["summary"]["tries_used_up"]), (1, "incomplete", None, 1))
                self.assertEqual((reports[1]["summary"]["time_per_task"]["total_seconds"], reports[1]["trials"][0]["agent_started"]), (None, True), "nobody knows how long it was awake")

    def test_a_grade_says_that_the_terminal_was_gone(self):
        """Harbor calls it a normal end, also if one Docker command failed. Only its own log on this machine tells."""
        line, job = "Session has ended, breaking out of agent loop\n", self.work / "one/job"
        for log, error, said in ((line, None, True), ("a reply: " + line, None, False), ("", None, False), (None, None, False), (line, "AgentTimeoutError", False)):
            with self.subTest(log=log, error=error):
                self.trial_into(job, rewards={"reward": 0}, error=error)
                if log is not None:
                    (job / "trial-0/trial.log").write_text("Building\n" + log + "Verifying\n")
                row = agents.read_trial(job, TASK)
                self.assertEqual((row["status"], row["passed"], row.get("terminal_was_gone", False)), ("graded", False, said))

    def test_a_file_that_the_container_nested_too_deeply_cannot_hold_a_run_up(self):
        nested, real = "[" * 100000, self.trial_into

        def trial(job, **ending):
            real(job, **ending)
            (job / "trial-0/agent").mkdir()
            (job / "trial-0/agent/trajectory.json").write_text(nested)
        with mock.patch.object(self, "trial_into", trial):
            ran, reports = self.logged([(1, [5]), (1, [5])], [{"rewards": {"reward": 0}}, {}], times=2)
        self.assertEqual((len(ran), [report["state"] for report in reports], reports[1]["summary"]["passed"], reports[1]["summary"]["unreadable_replies"]), (1, ["complete"] * 2, 0, None))
        # A test listing decides about a grade. If it cannot be read, the run stops in order.
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)

            def listed(job, **ending):
                real(job, **ending)
                (job / "trial-0/verifier/ctrf.json").write_text(nested)
            with mock.patch.object(self, "trial_into", listed):
                ran, reports = self.logged([(1, [5]), (1, [5])], [{"rewards": {"reward": 0}}, {}], times=2)
            self.assertEqual((len(ran), [report["stopped_by"] for report in reports]), (1, ["a_trial_could_not_be_read"] * 2))
        with self.assertRaises(lane.HarnessError):
            agents.agent_pi.read_session(nested.encode())

    def test_a_missed_deadline_stays_on_record_beside_a_missing_grade(self):
        late, zero = {"error": "AgentTimeoutError"}, {"rewards": {"reward": 0}}
        for name, change, status, ending, missed, lost in (
                ("the Mac failure", {**late, **zero, "tests": None, "printed": LOCKED}, "ungraded", "tests_did_not_start", True, "package_lock"),
                ("late, no reason printed", {**late, **zero, "tests": None}, "ungraded", "tests_did_not_start", True, None),
                ("in time, lock still held", {**zero, "tests": None, "printed": LOCKED}, "ungraded", "tests_did_not_start", False, "package_lock"),
                ("in time, network gone", {**zero, "tests": None, "printed": b"curl: (6) Could not resolve host: astral.sh"}, "ungraded", "tests_did_not_start", False, None),
                ("late, tests failed", {**late, **zero}, "graded", "out_of_time", True, None),
                ("late, tests passed", late, "graded", "out_of_time", True, None),
                # The lock was free again before the tests ran: a grade is a grade.
                ("tests failed after a lock message", {**zero, "printed": LOCKED}, "graded", "finished", False, None),
                ("passed", {}, "graded", "finished", False, None),
                ("another error hides it", {"error": "VerifierTimeoutError"}, "ungraded", "error:VerifierTimeoutError", None, None),
                ("nothing was left", {"copies": 0}, "ungraded", "no_result", None, None)):
            with self.subTest(name):
                row = self.trial(**change)
                self.assertEqual((row["status"], row["ending"], row.get("agent_out_of_time"), row.get("tests_lost_to")), (status, ending, missed, lost))
                if row["ending"] == "tests_did_not_start":  # what it cost stays, and no outcome is made of it
                    self.assertEqual((row["passed"], row["agent_seconds"], row["turns"], row["output_tokens"]), (None, 90.5, 3, 5))
                self.assertNotIn("496", json.dumps(row), "no text of the task is copied")

    def test_a_model_that_had_its_turn_gets_no_second_answer(self):
        lost, no_result = {"rewards": {"reward": 0}, "tests": None}, {"error": "RewardFileNotFoundError", "rewards": None}
        for name, ending, starts, missed in (
                ("late", {**lost, "error": "AgentTimeoutError"}, 1, 1), ("lock", {**lost, "printed": LOCKED}, 1, 0), ("tests had no network", lost, 1, 0),
                ("tests out of time", {"error": "VerifierTimeoutError", "rewards": None}, 1, 0), ("no reward file", no_result, 1, 0), ("server lost midway", {**no_result, "error": "APIConnectionError"}, 1, 0),
                # The model was never asked, or nothing shows a reply: one more try, and it counts.
                ("container did not start", NOT_STARTED, 2, 0), ("server lost before a reply", {**no_result, "error": "APIConnectionError", **SILENT, "turns": 1}, 2, 0)):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, reports = self.whole_runs(self.attached(), [ending, {}], 2)
                self.assertEqual((len(ran), reports[-1]["state"]), (starts, "complete" if starts == 2 else "incomplete"))
                first = reports[0]["summary"]
                self.assertEqual((first["agent_out_of_time"], first["ungraded"], first["passed"], first["rate"]), (missed, 1, None, None))
                self.assertEqual(reports[-1]["trials"][0]["status"], "graded" if starts == 2 else "ungraded")
                self.assertEqual(first["tries_used_up"], 2 - starts, "says whether a resume can still earn a grade")

    def test_a_pipe_in_the_place_of_a_file_never_holds_the_runner_up(self):
        """The task's container can write in these folders. Opening a pipe waits for a writer that never comes."""
        late = {"error": "AgentTimeoutError", "rewards": {"reward": 0}, "tests": None}
        for name in ("verifier/test-stdout.txt", "agent/trajectory.json"):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                self.trial_into(self.work / "job", **late)
                (self.work / "job/trial-0/agent").mkdir()
                os.mkfifo(self.work / "job/trial-0" / name)
                found = []
                reader = threading.Thread(target=lambda: found.append((agents.read_trial(self.work / "job", TASK), agents.unreadable_replies(self.work / "job"))), daemon=True)  # noqa: B023
                reader.start()
                reader.join(10)
                self.assertFalse(reader.is_alive(), "the Runner waits for the pipe")
                self.assertEqual((found[0][0]["ending"], found[0][0]["agent_out_of_time"], found[0][0].get("tests_lost_to"), found[0][1]), ("tests_did_not_start", True, None, None if name.startswith("agent") else 0))

    def test_a_try_with_other_settings_than_asked_for_is_not_read(self):
        """Harbor's own record against the job file. The control is every other test: they all read such a record."""
        def lock(change):
            return lambda result, lock: change(lock)
        cases = {"agent": lock(lambda lock: lock["agent"].update(name="pi")), "version": lambda result, lock: result["agent_info"].update(version="2.0.1"),
                 "model": lambda result, lock: result["agent_info"]["model_info"].update(name="other"), "address": lock(lambda lock: lock["agent"].update(base_url="http://127.0.0.1:2/v1")),
                 "seed": lock(lambda lock: lock["agent"]["kwargs"]["llm_call_kwargs"].update(seed=2)), "a setting nobody asked for": lock(lambda lock: lock["agent"]["kwargs"].update(enable_summarize=False)),
                 "added option": lock(lambda lock: lock["agent"].update(override_timeout_sec=9.0)), "turns": lock(lambda lock: lock["agent"]["kwargs"].update(max_turns=9)),
                 "time": lock(lambda lock: lock.update(agent_timeout_multiplier=2.0)), "all times": lock(lambda lock: lock.update(timeout_multiplier=2.0)), "tests' time": lock(lambda lock: lock.update(verifier_timeout_multiplier=2.0)),
                 "guard": lock(lambda lock: lock["extra_docker_compose"][0].update(digest="sha256:0")), "no guard": lock(lambda lock: lock.pop("extra_docker_compose")),
                 "memory": lock(lambda lock: lock["environment"].update(override_memory_mb=1)), "verifier": lock(lambda lock: lock["verifier"].update(environment_mode="separate")),
                 "tests switched off": lock(lambda lock: lock["verifier"].update(disable=True)), "regraded": lock(lambda lock: lock.update(source_trial={"action": "regrade"})),
                 "task": lock(lambda lock: lock["task"].update(name="fix-git")), "no agent": lock(lambda lock: lock.pop("agent"))}
        for name, change in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                self.trial_into(self.work / "job")
                paths = [self.work / "job/trial-0" / file for file in ("result.json", "lock.json")]
                records = [json.loads(path.read_text()) for path in paths]
                change(*records)
                for path, record in zip(paths, records):
                    path.write_text(json.dumps(record))
                with self.assertRaisesRegex(lane.HarnessError, "than the one asked for"):
                    agents.read_trial(self.work / "job", TASK)
        self.trial_into(self.work / "job")
        (self.work / "job.json").unlink()
        with self.assertRaisesRegex(lane.HarnessError, "job file is gone"):
            agents.read_trial(self.work / "job", TASK)

    def test_an_agent_outside_the_container_needs_no_short_folder_for_a_socket(self):
        with mock.patch.object(tempfile, "gettempdir", return_value="/tmp/" + "x" * 90):
            self.assertEqual(self.whole_runs(self.attached(), [{}], 1)[1][0]["state"], "complete")

    def test_an_agents_own_count_is_a_total_only_if_nothing_can_be_missing(self):
        def row(tokens, **values):
            return {"task": "a", "status": "ungraded", "passed": None, "ending": "finished", "output_tokens": tokens, "input_tokens": 1, "agent_out_of_time": False, "agent_started": True, "server_output_tokens": tokens, **values}
        for rows, total, least in (([row(5), row(6)], 11, 11), ([row(5), row(6, agent_out_of_time=True)], None, 11), ([row(5), row(0)], 5, 5), ([row(5), row(6, server_output_tokens=8198)], None, 11), ([row(5), row(6, server_output_tokens=None)], None, 11), ([row(5), row(None, agent_out_of_time=None)], None, 5),
                                   ([row(5), row(None, agent_out_of_time=None, agent_started=False)], 5, 5), ([row(5), row(None, interrupted=True)], None, 5), ([], 0, 0)):
            found = agents.summarize(rows, 3)
            self.assertEqual((found["output_tokens"], found["output_tokens_at_least"]), (total, least), rows)
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            for number, ending in enumerate(({}, {"error": "AgentTimeoutError"})):
                self.work = Path(folder) / str(number)
                self.work.mkdir()
                report = self.whole_runs(self.attached(), [ending], 1)[1][0]
                self.assertEqual((report["state"], report["summary"]["output_tokens"], report["summary"]["output_tokens_at_least"], report["summary"]["token_limit_kept"], report["agent"]),
                                 ("complete", None, 5, None, {"name": "terminus-2", "version": "2.0.0"}), "an attached server shows no reply that was cut at the length limit")

    def test_the_conditions_of_a_run_say_what_is_not_known(self):
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
            _ran, (report,) = self.answered([{}], 5)
        said, limits = report["protocol"], report["identity"]["request"]["limits"]
        self.assertEqual((said["agent"]["name"], said["agent"]["version_seen"], said["agent"]["not_pinned"], said["agent"]["client_seen"]), ("terminus-2", "2.0.0", ["tmux"], None))
        self.assertEqual((said["context"]["summarizes_below_free_tokens"], said["context"]["reply_limit_asked"]), (8000 + limits["output_tokens_per_reply"], limits["output_tokens_per_reply"]))
        self.assertEqual((said["sampler"]["set_by"], said["sampler"]["seen_in_the_servers_log"], said["sampler"]["sent_by_the_agent"]), ("each_request", True, None))
        self.assertEqual((said["benchmark"]["changed_by_runner"], said["network"]["replies_during_the_tests"], said["reasoning"]["obeyed_by_the_model"]), (["network", "container_capabilities"], None, None))
        self.assertEqual((said["retries"]["tries_started"], said["retries"]["interrupted_tries"], said["retries"]["cut_short_after_replies"], said["retries"]["after_an_interruption"]), (1, 0, 0, "again_from_scratch"))
        self.assertEqual((said["load"]["another_benchmark_at_the_start"], said["load"]["other_model_servers_looked_for"], said["for_rankings"]), (False, True, False))
        self.work = Path(self.work) / "attached"
        self.work.mkdir()
        request = self.attached(time_multiplier=2)
        _ran, (report,) = self.whole_runs(request, [], 1)
        said = report["protocol"]
        self.assertEqual((said["sampler"]["seen_in_the_servers_log"], said["load"]["other_model_servers_looked_for"], said["engine"]["prompt_cache"], said["model"]["name_the_agent_sees"]), (None, False, None, None), "an attached server has no log here")
        self.assertEqual((said["benchmark"]["changed_by_runner"][-1], said["benchmark"]["tasks"][0]["agent_deadline_seconds"]), ("agent_deadline", 2 * TASK["agent_seconds"]))

    def test_the_log_shows_the_sampler_only_if_it_accounts_for_every_try(self):
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
            _ran, (report,) = self.answered([{}], 5)
        (row,), chosen = report["trials"], agents.chosen_tasks(PINS, report["identity"]["request"]["tasks"])
        for label, rows, aside, seen in (("graded and read", [row], [], True), ("no grade", [{**row, "status": "ungraded"}], [], None), ("no reply in the log", [{**row, "server_output_tokens": None}], [], None),
                                         ("another try was not proven", [row], [{**row, "unproven": "server_log_does_not_account_for_every_reply"}], None),
                                         ("another sampler in one try", [row], [{**row, "unproven": agents.agent_protocol.ANOTHER_SAMPLER[0]}], False)):
            said = agents.agent_protocol.record(report["identity"]["request"], report["agent"], chosen, PINS, report["identity"], report["reported_server"], rows, aside, agents.MAX_TRIES, report["summary"], False)
            self.assertIs(said["sampler"]["seen_in_the_servers_log"], seen, label)
        for looked in (False, None):  # the same look finds another benchmark and another model server
            said = agents.agent_protocol.record(report["identity"]["request"], report["agent"], chosen, PINS, report["identity"], report["reported_server"], [row], [], agents.MAX_TRIES, report["summary"], looked)
            self.assertEqual((said["load"]["another_benchmark_at_the_start"], said["load"]["other_model_servers_looked_for"]), (looked, None if looked is None else True))

    def test_one_start_in_which_nobody_could_look_stays_on_record(self):
        for looked, found in (((False, False), False), ((None, False), None), ((False, None), None)):
            with self.subTest(looked=looked), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, reports = self.whole_runs(self.attached(), [NOT_STARTED, {}], 2, looked=looked)
                self.assertEqual((len(ran), reports[1]["state"], reports[1]["protocol"]["load"]["another_benchmark_at_the_start"]), (2, "complete", found))
        # A finished run keeps the facts it was made with.
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            _ran, reports = self.whole_runs(self.attached(), [{}], 2, looked=(False, None))
            self.assertEqual([report["protocol"] for report in reports], [reports[0]["protocol"]] * 2)

    def test_a_kept_limit_follows_from_the_counts_and_not_from_the_stop(self):
        for used, least, reserved, kept in ((60, 60, 0, True), (100, 100, 0, True), (90, 90, 10, True), (101, 101, 0, False), (90, 90, 11, None), (None, 60, 0, None), (None, 101, 0, False), (0, 0, 0, True)):
            self.assertIs(agents.limit_kept(used, least, reserved, 100), kept, (used, least, reserved))
        for label, limit, logged, kept in (("within", 1000, 60, True), ("passed as the task ended", 40, 60, False)):
            with self.subTest(label), tempfile.TemporaryDirectory() as folder, mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}) as sample:
                self.work = Path(folder)
                request = agent_request(self.work)
                request["limits"].update(total_output_tokens=limit)
                with mock.patch.object(agents.TrafficWatch, "__enter__", lambda watch: sample.configure_mock(return_value={"pressure_level": 4}) or watch):
                    _ran, (report,) = self.answered([{}], logged, request=request, polls=[None, 0])
                self.assertIs(report["summary"]["token_limit_kept"], kept, report["stopped_by"])

    def test_a_log_that_cannot_be_read_leaves_the_count_open_until_it_can(self):
        """Zero would say that the model never answered, and the task would run again."""
        for more in (0, 7):
            with self.subTest(more=more), tempfile.TemporaryDirectory() as folder, mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
                self.work = Path(folder)
                request, broken, real = agent_request(self.work), [], agents.log_count
                none = {"error": "VerifierTimeoutError", "rewards": None}

                def read(log, asked, kept=None):
                    return None if broken else real(log, asked, kept)  # noqa: B023
                with mock.patch.object(agents, "log_count", read), mock.patch.object(agents, "read_trial", side_effect=lambda *args, real=agents.read_trial: (real(*args), broken.append(1))[0]):  # noqa: B023
                    ran, (first,) = self.answered([none], 5, request=request)
                (row,) = first["trials"]
                self.assertEqual((row["server_output_tokens"], row["server_output_tokens_at_least"], first["stopped_by"]), (None, 5, "server_log_could_not_be_read"))
                self.assertEqual((first["summary"]["server_output_tokens"], first["summary"]["server_output_tokens_at_least"], first["summary"]["token_limit_kept"]), (None, 5, None))
                if more:
                    self.generate(request, more)
                again, (last,) = self.answered([{}], 9, request=request, resumed=True)
                self.assertEqual((len(ran), len(again), [row["server_output_tokens"] for row in last["trials"]], "server_output_tokens_at_least" in last["trials"][0]), (1, 0, [5 + more], False))

    def test_missed_deadlines_are_counted_once_for_each_trial(self):
        def row(trial, missed, **more):
            return {"task": "a", "trial": trial, "status": "graded", "passed": True, "ending": "finished", "agent_out_of_time": missed, **more}
        rows = [row(0, True, ending="out_of_time"), row(1, False), row(2, None)]
        found = agents.summarize(rows, 3, [row(0, True, status="ungraded", passed=None, interrupted=True), row(1, True, status="ungraded", passed=None, interrupted=True)])
        self.assertEqual((found["agent_out_of_time"], found["out_of_time"]), (2, 1))
        older = [{key: value for key, value in one.items() if key != "agent_out_of_time"} for one in rows]
        self.assertEqual(agents.summarize(older, 3)["passed"], 3, "a report made before this field is still read")

    def test_no_score_unless_every_trial_was_graded(self):
        def row(task, passed, status="graded"):
            return {"task": task, "status": status, "passed": passed, "ending": "finished", "output_tokens": 5, "server_output_tokens": 5, "agent_out_of_time": False}
        full = agents.summarize([row("a", True), row("b", False)], 2)
        self.assertEqual((full["passed"], full["rate"], full["output_tokens"]), (1, 0.5, 10))
        self.assertIsNotNone(full["wilson_95"])
        self.assertIsNone(agents.summarize([row("a", True), row("a", False)], 2)["wilson_95"])
        for rows in ([row("a", True)], [row("a", True), row("b", None, "ungraded")], []):
            self.assertIsNone(agents.summarize(rows, 2)["passed"])

    def test_a_successful_retry_has_one_grade_and_both_tries_cost_resources(self):
        final = {"task": "a", "trial": 0, "status": "graded", "passed": True, "ending": "finished", "turns": 2,
                 "agent_seconds": 10.0, "server_output_tokens": 20, "input_tokens": 100, "output_tokens": 20, "unreadable_replies": 1, "agent_out_of_time": False}
        first = dict(final, status="ungraded", passed=None, ending="tests_did_not_start", server_output_tokens=30, output_tokens=30)
        found = agents.summarize([final], 1, [first])
        self.assertEqual((found["graded"], found["passed"], found["run_again"]), (1, 1, 1))
        self.assertEqual((found["turns"], found["input_tokens"], found["output_tokens"], found["server_output_tokens"], found["unreadable_replies"]),
                         (4, 200, 50, 50, 2))
        # One try that does not say makes the total unknown, and never smaller. A try without an agent used nothing.
        for name, change, total, least in (("turns", {"turns": None}, None, 2), ("unreadable_replies", {"unreadable_replies": None}, None, 1), ("server_output_tokens", {"server_output_tokens": None}, None, 20),
                                           ("turns", {"turns": None, "agent_started": False}, 2, 2), ("input_tokens", {"input_tokens": None}, None, 100)):
            changed = agents.summarize([final], 1, [{**first, **change}])
            self.assertEqual((changed[name], changed[name + "_at_least"]), (total, least), name)
        self.assertEqual(found["time_per_task"]["total_seconds"], 20.0)

    def test_time_per_task_counts_first_tries_and_never_fills_in_a_missing_time(self):
        def row(task, seconds, trial=0, passed=True, ending="finished"):
            return {"task": task, "trial": trial, "status": "graded", "passed": passed, "ending": ending, "agent_seconds": seconds}
        rows = [row(str(n), float(n)) for n in range(1, 20)] + [row("late", 100.0, ending="out_of_time")]
        found = agents.summarize(rows, 20)
        self.assertEqual(found["time_per_task"], {"timed": 20, "without_a_time": 0, "median_seconds": 10.5, "p95_seconds": 19.0, "longest_seconds": 100.0, "total_seconds": 290.0})
        self.assertEqual((found["passed"], found["passed_in_time"]), (20, 19))
        again = agents.summarize([row("a", 10.0), row("a", 20.0, trial=1), row("b", 5.0)], 4, [row("a", 7.0, passed=None), row("b", None, passed=None)])
        self.assertEqual(again["time_per_task"], {"timed": 2, "without_a_time": 2, "median_seconds": 18.5, "p95_seconds": 20.0, "longest_seconds": 20.0, "total_seconds": None}, "b's first try has no time, and one task never ran")
        self.assertIsNone(again["passed_in_time"])
        self.assertEqual(agents.summarize([], 2)["time_per_task"], {"timed": 0, "without_a_time": 2, "median_seconds": None, "p95_seconds": None, "longest_seconds": None, "total_seconds": None})

    def test_a_time_that_cannot_be_used_is_missing_and_costs_no_grade(self):
        good = {"started_at": "2026-12-19T10:00:00Z", "finished_at": "2026-12-19T10:00:09Z"}
        self.assertEqual(agents._seconds(good), 9.0)
        for bad in (None, {}, "x", {"started_at": None, "finished_at": None}, {**good, "started_at": "soon"}, {**good, "started_at": 5}, {**good, "finished_at": "2026-12-19T09:59:00Z"}, {**good, "finished_at": "2026-12-19T10:00:09"}):
            with self.subTest(bad=bad):
                self.assertIsNone(agents._seconds(bad))

    def test_requests_and_the_job_they_become(self):
        good = agent_request(self.work)
        self.assertEqual(len(agents.chosen_tasks(PINS, "sample_12")), 12)
        for change, message in (({"tasks": "other"}, "tasks must be"), ({"trials": 6}, "trials must be"), ({"extra": 1}, "unknown fields"),
                                ({"limits": dict(good["limits"], turns_per_task=0)}, "turns_per_task"), ({"limits": dict(good["limits"], output_tokens_per_reply=20000)}, "at least 16384"),
                                ({"server": {"mode": "attach", "url": "http://10.0.0.1/v1"}}, "")):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, message):
                agents.validate_request({**good, **change})
        job = agents.job_config(agents.validate_request(good), TASK, Path("/d"), Path("/guard.yaml"), Path("/j"), "http://127.0.0.1:9/v1", 32768)
        agent, settings = job["agents"][0], lane.generation_config(agents._as_panel(good))
        self.assertEqual((agent["name"], agent["base_url"], job["retry"], job["tasks"]), ("terminus-2", "http://127.0.0.1:9/v1", {"max_retries": 0}, [{"path": "/d/log-summary-date-ranges"}]))
        self.assertEqual(agent["kwargs"]["llm_call_kwargs"]["extra_body"], settings["extra_body"])
        self.assertEqual(job["environment"]["extra_docker_compose"], ["/guard.yaml"])
        self.assertEqual((agent["kwargs"]["llm_call_kwargs"]["timeout"], agent["kwargs"]["model_info"]["max_input_tokens"]), (7200, 32768 - 512))
        with self.assertRaisesRegex(lane.HarnessError, "at least 16384"):
            agents.job_config(good, TASK, Path("/d"), Path("/g"), Path("/j"), "x", 8192)  # what an attached server reported

    def test_a_reply_cannot_time_out_and_be_asked_again_before_the_outer_limit(self):
        for wall in (7200, 14 * 24 * 3600):
            with self.subTest(wall=wall):
                request = agents.validate_request(agent_request(self.work, limits={"wall_seconds": wall}))
                job = agents.job_config(request, TASK, Path("/d"), Path("/g"), Path("/j"), "http://127.0.0.1:9/v1", 32768)
                self.assertGreater(job["agents"][0]["kwargs"]["llm_call_kwargs"]["timeout"], wall)
                self.assertEqual(job["retry"]["max_retries"], 0)

    def test_the_server_log_must_cover_the_agents_tokens(self):
        panel = agents._as_panel(agent_request(self.work))

        def problem(lengths, reported, logged):
            return agents._evidence_problem(panel, {"lengths": lengths, "samplers": [], "sampler_chains": []}, {"output_tokens": reported, "server_output_tokens": logged})
        self.assertEqual(problem([5], 9, 5), "server_log_does_not_account_for_every_reply")
        self.assertEqual(problem([5], 5, 5), "server_used_another_sampler")
        self.assertIsNone(problem([], 0, 0), "out of time before the first reply ended")

    def test_new_run_preserves_existing_output(self):
        out = self.work / "out"
        request = agent_request(self.work)
        trial = out / "private" / (request["tasks"] + "-0")
        trial.mkdir(parents=True)
        for path in (out / "report.json", trial / "sentinel"):
            path.write_text("keep")
        with self.assertRaisesRegex(lane.HarnessError, "empty output"):
            agents.run(request, out, self.work / "cache")
        self.assertFalse((out / "run.json").exists())
        for path in (out / "report.json", trial / "sentinel"):
            self.assertEqual(path.read_text(), "keep")

    IDENTIFIED = {"build": "b1", "chat_template_sha256": "t", "served_model_sha256": "m", "context_tokens_per_slot": 65536, "slots": 1,
                  "gpu_layers_offloaded": None, "gpu_layers_total": None}

    server_start = ""  # what the server logs before its first request, in the tests that need it

    def whole_runs(self, request, endings, times, seen=None, after=None, resumed=False, listed=None, machines=None, pressure=None, docker=None, killed=False, cleaned=True, polls=None, stopping=None, prepared=None, looked=None, pulled=None):
        """Runs and resumes with Harbor, Docker and the model replaced. `endings` are the options of each trial in turn."""
        ran = []

        @contextlib.contextmanager
        def harbor(_command, _env, log, _cwd):
            ran.append(log.parent)
            if killed == "after it ended":  # Harbor wrote everything, and the Runner had not read it yet
                self.trial_into(log.parent / "job", **endings.pop(0))
                raise SystemExit
            if killed:
                # Harbor makes its job folder and the trial's folder first, before the agent asks anything
                (log.parent / "job/trial-0").mkdir(parents=True, exist_ok=True)
                raise SystemExit  # as a kill would: nothing after this line runs, not even the final save
            self.trial_into(log.parent / "job", **(endings.pop(0) if endings else {}))
            yield mock.Mock(poll=mock.Mock(side_effect=list(polls))) if polls else mock.Mock(poll=lambda: 0)

        servers = list(seen or [self.IDENTIFIED] * times)
        now = []

        @contextlib.contextmanager
        def server(*_args):
            now[:] = [servers.pop(0)]
            (self.work / "out/private").mkdir(parents=True, exist_ok=True)
            with open(self.work / "out/private/server.log", "a") as log:  # a started server has its log, empty or not
                log.write(getattr(self, "server_start", ""))
            yield "http://127.0.0.1:1/v1", mock.Mock(poll=lambda: None), now[0]
            if stopping:
                stopping()  # what the server writes as it shuts down

        patches = {agents: {"fetch_tasks": self.work, "check_docker": docker or {"emulated": False}, "clean_up": cleaned, "fetch_guard": None, "pull": None, "put_back": None, "environment": {}, "image_disk": self.work},
                   lane: {"verify_prepared": prepared or {}, "readiness_problem": None, "competing_benchmark": False}}
        with contextlib.ExitStack() as stack:
            for module, values in patches.items():
                for name, value in values.items():
                    stack.enter_context(mock.patch.object(module, name, return_value=value))
            if pulled:
                stack.enter_context(mock.patch.object(agents, "pull", pulled))
            stack.enter_context(mock.patch.object(agents, "_server", server))
            stack.enter_context(mock.patch.object(lane, "observe_server", side_effect=lambda *_args: after or now[0]))
            stack.enter_context(mock.patch.object(agents, "this_machine", side_effect=lambda: machines if isinstance(machines, dict) else {"gpus": machines.pop(0) if machines else []}))
            if looked:
                stack.enter_context(mock.patch.object(lane, "competing_benchmark", side_effect=looked))
            if pressure:
                stack.enter_context(mock.patch.object(lane, "machine_sample", side_effect=pressure))
            stack.enter_context(mock.patch.object(agents, "_listed", side_effect=lambda *_args: listed.pop(0) if listed else "same"))
            stack.enter_context(mock.patch.object(agents, "_reported_context", side_effect=lambda *_args: now[0]["vllm"]))
            stack.enter_context(mock.patch.object(lane, "leashed", harbor))
            return ran, [agents.run(request, self.work / "out", self.work / "cache", resume=resumed or n > 0) for n in range(times)]

    def whole_runs_resumed(self, **options):
        ran, reports = self.whole_runs(self.attached(), [], 1, resumed=True, **options)
        return ran, reports[0]

    def attached(self, **limits):
        return dict(agent_request(self.work, limits=limits), server={"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}, model={"label": "m"})

    def test_an_ungraded_trial_gets_one_more_try_and_never_a_made_up_grade(self):
        for ending in (NOT_STARTED, {"error": "APIConnectionError", "rewards": None, **SILENT, "turns": 1}):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, reports = self.whole_runs(self.attached(), [ending] * 5, 4)
                self.assertEqual(len(ran), agents.MAX_TRIES)
                self.assertEqual(len(set(ran)), len(ran))
                self.assertTrue(all((path / "job.json").is_file() for path in ran), "both tries are kept")
                self.assertEqual(len(list((self.work / "out/private").glob("report-*.json"))), 3)
                self.assertEqual([(r["state"], r["summary"]["passed"], r["summary"]["run_again"], r["summary"]["tries_used_up"]) for r in reports],
                                 [("incomplete", None, 0, 0)] + [("incomplete", None, 1, 1)] * 3)

    def test_trials_from_two_attached_servers_never_share_a_score(self):
        anonymous = dict(self.IDENTIFIED, build=None, chat_template_sha256=None, context_tokens_per_slot=None, vllm=131072)
        fail = NOT_STARTED
        for label, seen, stopped in (("the same server", [self.IDENTIFIED] * 2, None), ("another model", [self.IDENTIFIED, dict(self.IDENTIFIED, served_model_sha256="x")], "server_cannot"),
                                     ("another context", [self.IDENTIFIED, dict(self.IDENTIFIED, context_tokens_per_slot=32768)], "server_cannot"),
                                     ("a server that does not say who it is", [anonymous] * 2, "server_cannot")):
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, reports = self.whole_runs(dict(self.attached(), trials=2), [{}, fail], 2, seen)
                self.assertEqual((reports[0]["summary"]["graded"], reports[0]["state"]), (1, "incomplete"))
                self.assertEqual((reports[1]["state"], len(ran)), ("incomplete", 2) if stopped else ("complete", 3))
                self.assertTrue((reports[1]["stopped_by"] or "").startswith(stopped or ""))
        for label, after in (("model", dict(self.IDENTIFIED, served_model_sha256="x")), ("context", dict(self.IDENTIFIED, context_tokens_per_slot=32768))):
            with self.subTest("swapped while running: " + label), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                _ran, reports = self.whole_runs(self.attached(), [], 1, after=after)
                self.assertEqual((reports[0]["stopped_by"], reports[0]["trials"]), ("server_changed_during_the_run", []))

    def test_another_model_under_the_same_name_is_noticed_if_the_server_tells(self):
        _ran, reports = self.whole_runs(self.attached(), [], 1, listed=["q8", "q2"])
        self.assertEqual((reports[0]["stopped_by"], reports[0]["trials"]), ("server_changed_during_the_run", []))
        listing = {"data": [{"id": "m", "root": "/models/q8", "created": 1}]}
        with mock.patch.object(lane, "_http_json", side_effect=lambda _url: listing):
            first = agents._listed("b", {"model_name": "m"})
            listing = {"data": [{"id": "m", "root": "/models/q8", "created": 2}]}
            self.assertEqual(agents._listed("b", {"model_name": "m"}), first)
            listing = {"data": [{"id": "m", "root": "/models/q2", "created": 2}]}
            self.assertNotEqual(agents._listed("b", {"model_name": "m"}), first)

    def test_a_gpu_line_from_an_earlier_attempt_proves_nothing(self):
        private = self.work / "private"
        (private / "home").mkdir(parents=True)
        deadline = agents.time.monotonic() + 30

        def start(request):
            with lane._Stop() as stop, agents._server(agents.validate_request(request), private, stop, deadline) as (_base, _process, seen):
                return seen["gpu_layers_offloaded"]
        self.assertEqual(start(agent_request(self.work)), 10)
        with self.assertRaisesRegex(lane.HarnessError, "any layer runs on the GPU"):
            start(agent_request(self.work, no_gpu=True))

    def test_one_run_on_a_server_that_does_not_identify_itself_is_fine(self):
        anonymous = dict(self.IDENTIFIED, build=None, chat_template_sha256=None, context_tokens_per_slot=None, vllm=131072)
        _ran, reports = self.whole_runs(self.attached(), [], 1, [anonymous])
        self.assertEqual((reports[0]["state"], reports[0]["reported_server"]["context_tokens_for_the_agent"]), ("complete", 131072))

    def test_an_unknown_token_count_is_never_taken_for_zero(self):
        for tokens in (None, -1, True, 5.0, "5"):
            with self.subTest(tokens=tokens), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, reports = self.whole_runs(dict(self.attached(), trials=2), [{"tokens": tokens}], 3)
                self.assertEqual([(r["state"], r["stopped_by"], r["summary"]["passed"]) for r in reports], [("incomplete", "output_tokens_unknown", None)] * 3)
                self.assertEqual(len(ran), 1, "no further work once the budget is unknown")
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            self.assertEqual(self.whole_runs(self.attached(), [{"tokens": 0}], 1)[1][0]["state"], "complete")

    def test_trials_from_two_gpus_never_share_a_score(self):
        fail = NOT_STARTED
        for machines, state in (([["RTX 4090"], ["RTX 4090"]], "complete"), ([["RTX 4090"], ["RTX 3060"]], "incomplete")):
            with self.subTest(machines=machines), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                _ran, reports = self.whole_runs(dict(self.attached(), trials=2), [{}, fail], 2, machines=list(machines))
                self.assertEqual((reports[1]["state"], reports[1]["stopped_by"]), (state, None if state == "complete" else "machine_changed_since_the_earlier_attempt"))

    def test_a_grade_that_arrives_together_with_a_stop_is_kept(self):
        calls = []

        def pressure():  # calm at the start, before the guard image, before the first task and after its pull, critical once it has ended
            calls.append(1)
            return {"pressure_level": 1 if len(calls) in (1, 2, 3, 4) or len(calls) > 7 else 4}
        ran, reports = self.whole_runs(dict(self.attached(), trials=2), [{"rewards": {"reward": 0}}], 2, pressure=pressure)
        self.assertEqual((reports[0]["stopped_by"], [row["passed"] for row in reports[0]["trials"]]), ("memory_pressure_critical", [False]))
        self.assertEqual((reports[1]["state"], reports[1]["summary"]["passed"], len(ran), reports[1]["summary"]["interrupted_tries"]), ("complete", 1, 2, 0))

    def test_a_finished_report_keeps_the_docker_host_it_was_made_on(self):
        self.whole_runs(self.attached(), [], 1)
        with mock.patch.dict(os.environ):
            _ran, again = self.whole_runs_resumed(docker={"emulated": True})
        self.assertFalse(again["docker"]["emulated"])

    def test_a_death_just_before_the_first_record_got_its_name_leaves_a_folder_that_can_begin(self):
        from infergrade import atomic_json
        out, left, replace = self.work / "out", self.work / "left", atomic_json._replace

        def named(temporary, target):
            if Path(target).name == "run.json" and not left.exists():
                shutil.copytree(out, left)
            return replace(temporary, target)

        with mock.patch.object(atomic_json, "_replace", named):
            self.whole_runs(self.attached(), [], 1)
        shutil.rmtree(out)
        left.rename(out)
        self.assertRegex(" ".join(sorted(str(path.relative_to(out)) for path in out.rglob("*"))), r"^\.lock \.run\.json\.[a-z0-9_]{8}\.tmp private private/home$")
        for stranger in ("unknown.data", "private/unknown.data", "private/home/.run.json.abcdefgh.tmp"):
            (out / stranger).write_text("somebody's")
            with self.subTest(stranger), self.assertRaisesRegex(lane.HarnessError, "choose an empty output folder"):
                agents.run(self.attached(), out, self.work / "cache")
            (out / stranger).unlink()
        self.assertEqual(self.whole_runs(self.attached(), [], 1)[1][0]["state"], "complete")

    def test_a_killed_runner_leaves_its_try_on_record(self):
        out = self.work / "out"
        on_disk, real = [], agents.write_json_atomic
        with mock.patch.object(agents, "write_json_atomic", side_effect=lambda path, value, **k: (real(path, value, **k), on_disk.append(json.dumps(value)) if path.endswith("run.json") else None)), \
                self.assertRaises(SystemExit):
            self.whole_runs(self.attached(), [], 1, killed=True)
        marked = next(json.loads(text) for text in reversed(on_disk) if json.loads(text)["trying"])
        self.assertEqual({key: marked["trying"][key] for key in ("task", "trial")}, {"task": TASK["name"], "trial": 0})
        (out / "run.json").write_text(json.dumps(marked))  # what the disk holds if nothing ran after the kill
        ran, after = self.whole_runs_resumed()
        self.assertEqual((ran, after["state"], after["stopped_by"], after["summary"]["interrupted_tries"], after["summary"]["passed"]), ([], "incomplete", "output_tokens_unknown", 1, None))

    def generate(self, request, tokens):
        """What llama-server logs for one reply under the requested sampler."""
        log = self.work / "out/private/server.log"
        settings = {("temp" if name == "temperature" else name): value for name, value in lane.sampler(agents._as_panel(request)).items()}
        with log.open("a") as handle:
            handle.write("sampler chain: logits -> greedy\nsampler params: %s |\nslot print_timing: id  0 | task 7 | eval time = 1.0 ms / %d tokens\n" % (
                ", ".join("%s = %s" % item for item in settings.items()), tokens))

    def answered(self, endings, tokens, times=1, request=None, **options):
        """Managed runs in which the server logs `tokens` for each try."""
        request, real = request or agent_request(self.work), self.trial_into

        def logged(job, **ending):
            self.generate(request, tokens)
            real(job, **ending)
        with mock.patch.object(self, "trial_into", logged):
            return self.whole_runs(request, endings, times, **options)

    def test_a_completed_retry_keeps_its_grade_but_cannot_claim_a_total_time(self):
        request = agent_request(self.work)
        with self.assertRaises(SystemExit):
            self.whole_runs(request, [], 1, killed=True)

        def finish(*args, read=agents.read_trial):
            self.generate(request, 5)
            return read(*args)

        with mock.patch.object(agents, "read_trial", side_effect=finish):
            _, (report,) = self.whole_runs(request, [], 1, resumed=True)
        summary = report["summary"]
        self.assertEqual((report["state"], summary["passed"], summary["interrupted_tries"]), ("complete", 1, 1))
        self.assertEqual(summary["unlogged_tokens_at_most"], 512)
        timing = summary["time_per_task"]
        killed = report["set_aside"][0]
        self.assertEqual((killed["interrupted"], killed["ending"], killed["server_output_tokens"]), (True, "interrupted:killed", 0))
        self.assertEqual((timing["timed"], timing["total_seconds"], "partial" in timing), (1, round(90.5 + killed["agent_seconds"], 1), False),
                         "the killed try is charged, so the total stands")
        self.assertEqual((summary["run_again"], summary["tries_used_up"]), (0, 0), "an interruption is no try of the task")

    def test_tokens_logged_just_before_a_kill_are_charged(self):
        request = agent_request(self.work, limits={"total_output_tokens": 6})
        with self.assertRaises(SystemExit):
            self.whole_runs(request, [], 1, killed=True)
        self.generate(request, 9)
        ran, reports = self.whole_runs(request, [], 2, resumed=True)
        self.assertEqual((ran, [(r["state"], r["stopped_by"], r["summary"]["passed"]) for r in reports]), ([], [("incomplete", "output_token_limit", None)] * 2))
        self.assertEqual(lane._load(self.work / "out/run.json")["output_tokens"], 9)

    def test_a_reply_cut_short_is_charged_at_its_maximum(self):
        for label, first, options in (("killed", [], {"killed": True}), ("out of time", [{"error": "AgentTimeoutError", "rewards": {"reward": 0}}], {}), ("container failed", [{"error": "VerifierTimeoutError"}], {})):
            # 9 tokens logged and one reply of at most 512 unaccounted for. At exactly 521 nothing is left to spend.
            for limit, stopped in ((9 + 513, False), (9 + 512, True), (9 + 511, True)):
                with self.subTest(label, limit=limit), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    request = agent_request(self.work, trials=2, limits={"total_output_tokens": limit})
                    with contextlib.suppress(SystemExit), mock.patch.object(agents, "read_trial", side_effect=lambda *a, real=agents.read_trial: (self.generate(request, 9) if len(written) == 0 else None, written.append(1), real(*a))[2]):
                        written = []
                        self.whole_runs(request, list(first), 1, **options)
                    if options:
                        self.generate(request, 9)
                    with mock.patch.object(agents, "_evidence_problem", return_value=None):  # nothing is logged for these, so their agent received nothing either
                        _ran, reports = self.whole_runs(request, [{"tokens": 0}] * 2, 1, resumed=True)
                    self.assertEqual(reports[0]["stopped_by"] == "output_token_limit", stopped, reports[0]["summary"])
                    self.assertEqual(reports[0]["summary"]["unlogged_tokens_at_most"], 512)

    def test_a_shorter_server_log_means_the_count_is_unknown(self):
        request = agent_request(self.work)
        with self.assertRaises(SystemExit):
            self.whole_runs(request, [], 1, killed=True)
        self.generate(request, 9)
        record = lane._load(self.work / "out/run.json")
        (self.work / "out/run.json").write_text(json.dumps(dict(record, output_tokens=50)))
        report = self.whole_runs(request, [], 1, resumed=True)[1][0]
        self.assertEqual(report["stopped_by"], "output_tokens_unknown")
        (cut,) = report["set_aside"]
        self.assertEqual((cut["server_output_tokens"], cut["server_output_tokens_at_least"]), (None, 50 - record["trying"]["output_tokens"]), "what was counted from the lost lines is still known")
        self.assertEqual((report["summary"]["server_output_tokens"], report["summary"]["token_limit_kept"]), (None, None))

    def test_a_long_docker_command_keeps_time_and_can_time_out(self):
        ticks = []
        with mock.patch.dict(os.environ, {"PATH": str(self.work) + os.pathsep + os.environ["PATH"]}):
            (self.work / "docker").write_text("#!/bin/sh\nsleep $1\necho done\n")
            (self.work / "docker").chmod(0o755)
            self.assertEqual(agents.docker("2", timeout=10, tick=lambda: ticks.append(1)), "done")
            self.assertGreaterEqual(len(ticks), 1)
            with self.assertRaises(subprocess.TimeoutExpired):
                agents.docker("30", timeout=1)

    def test_resuming_a_finished_run_cannot_take_its_score_away(self):
        _ran, reports = self.whole_runs(self.attached(), [], 1)
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 4}):
            ran, again = self.whole_runs_resumed()
        self.assertEqual((ran, again["state"], again["summary"]), ([], "complete", reports[0]["summary"]))

    def test_another_lanes_folder_is_refused_untouched(self):
        (self.work / "out").mkdir()
        (self.work / "out/run.json").write_text(json.dumps({"identity": {}, "state": "complete"}))
        with self.assertRaisesRegex(lane.HarnessError, "another kind of run"):
            agents.run(self.attached(), self.work / "out", self.work / "cache", resume=True)

    def test_a_graded_trial_is_final(self):
        ran, reports = self.whole_runs(self.attached(), [{"rewards": {"reward": 0}}], 2)
        self.assertEqual((len(ran), [(r["state"], r["summary"]["passed"]) for r in reports]), (1, [("complete", 0)] * 2))

    def test_the_token_limit_covers_attached_servers_and_the_last_task(self):
        ran, reports = self.whole_runs(self.attached(total_output_tokens=4), [], 2)  # the stand-in agent reports 5
        self.assertEqual([(r["state"], r["stopped_by"], r["summary"]["passed"], r["summary"]["graded"]) for r in reports], [("incomplete", "output_token_limit", None, 1)] * 2)
        self.assertEqual((len(ran), lane._load(self.work / "out/run.json")["output_tokens"]), (1, 5))

    def test_images_are_left_as_they_were(self):
        for was_here, tag_was, expected in ((False, None, [("rmi", "t:1"), ("rmi", "t@x")]), (True, None, []), (True, "sha256:old", [("tag", "sha256:old", "t:1")]),
                                            (False, "sha256:old", [("tag", "sha256:old", "t:1"), ("rmi", "t@x")])):
            calls = []
            with mock.patch.object(agents, "docker", side_effect=lambda *a, **k: calls.append(a) or ""), mock.patch.object(agents, "_image_id", return_value="sha256:same"):
                agents.put_back({"pinned": "t@x", "tag": "t:1", "was_here": was_here, "tag_was": tag_was})
            self.assertEqual(calls, expected)
        agents.put_back(None)
        calls = []
        with mock.patch.object(agents, "docker", side_effect=lambda *a, **k: calls.append(a) or ""), mock.patch.object(agents, "_image_id", side_effect=lambda name: name):
            agents.put_back({"pinned": "t@x", "tag": "t:1", "was_here": True, "tag_was": "sha256:old"})
        self.assertEqual(calls, [], "the user moved the name since")

    def test_a_full_disk_where_docker_keeps_its_images_stops_the_run(self):
        """The output folder can have room while the images' disk runs full."""
        with mock.patch.object(agents.shutil, "disk_usage", side_effect=lambda path: mock.Mock(free=(900 if Path(path).name == "out" else 1) * 10**9)):
            ran, reports = self.whole_runs(agent_request(self.work), [{}], 1)
        self.assertEqual((ran, reports[0]["stopped_by"]), ([], "disk_almost_full"))
        with mock.patch.object(agents, "docker", return_value=str(self.work / "not/here/docker")):
            self.assertEqual(agents.image_disk(), self.work)

    def test_traffic_is_counted_from_outside_over_all_tries(self):
        record, bridge = {}, self.work / "br-0123456789ab/statistics"

        def moved(sent, received):
            bridge.mkdir(parents=True, exist_ok=True)
            (bridge / "tx_bytes").write_text("%d\n" % sent)
            (bridge / "rx_bytes").write_text("%d\n" % received)

        with mock.patch.object(agents.Traffic, "COUNTERS", self.work), mock.patch.object(agents, "docker", return_value="") as listed:
            traffic = agents.Traffic(record, "run", 1)
            self.assertEqual((traffic.look(), record["traffic"]["bytes"]), (None, 0), "no network yet")
            listed.return_value = "0123456789abcdef\n"
            moved(300_000_000, 1_000_000)
            self.assertEqual((traffic.look(), record["traffic"]["bytes"]), (None, 301_000_000), "also what was moved before the first look")
            moved(600_000_000, 2_000_000)
            traffic.look()
            shutil.rmtree(bridge.parent)
            listed.return_value = ""  # Docker confirms the network went away
            self.assertEqual((traffic.look(), record["traffic"]["bytes"]), (None, 602_000_000), "the bridge went away with its task")
            again = agents.Traffic(record, "run", 1)  # another try, or Runner started again
            listed.return_value = "0123456789abcdef"
            moved(500_000_000, 0)
            self.assertEqual((again.look(), record["traffic"]["bytes"]), ("traffic_limit", 1_102_000_000))
            shutil.rmtree(bridge)
            self.assertEqual(agents.Traffic({}, "run", 1).look(), "traffic_cannot_be_counted", "a network without a counter must not pass for no traffic")
            free: dict = {}
            self.assertEqual((agents.Traffic(free, "run", None).look(), free), (None, {"traffic": None}))

    def test_a_missing_network_never_becomes_a_completed_run_or_a_free_retry(self):
        for ending in ({}, {"error": "VerifierTimeoutError"}):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as folder, mock.patch.object(agents, "image_bytes", return_value=60_000_000), \
                    mock.patch.object(agents.Traffic, "_networks", return_value=[]):  # never the machine's own Docker
                self.work = Path(folder)
                ran, reports = self.whole_runs(self.attached(traffic_gb=5), [ending], 3)
                self.assertEqual(len(ran), 1)
                for report in reports:
                    self.assertEqual((report["state"], report["stopped_by"], report["summary"]["passed"]),
                                     ("incomplete", "traffic_cannot_be_counted", None))
                    self.assertTrue(report["traffic"]["unknown"])
                    self.assertEqual(report["summary"]["graded"], int(not ending))
                    self.assertEqual(report["traffic"]["bytes"], 60_000_000)

    def test_a_killed_try_cannot_claim_to_have_met_its_transfer_limit(self):
        request = self.attached(traffic_gb=5)
        with mock.patch.object(agents, "image_bytes", return_value=100), self.assertRaises(SystemExit):
            self.whole_runs(request, [], 1, killed=True)
        ran, reports = self.whole_runs(request, [], 2, resumed=True)
        self.assertEqual(ran, [])
        for report in reports:
            self.assertEqual((report["state"], report["stopped_by"], report["summary"]["interrupted_tries"]),
                             ("incomplete", "traffic_cannot_be_counted", 1))

    def test_a_counter_cannot_disappear_reset_or_borrow_from_the_other_direction(self):
        bridge = self.work / "br-0123456789ab/statistics"
        bridge.mkdir(parents=True)
        with mock.patch.object(agents.Traffic, "COUNTERS", self.work), mock.patch.object(agents, "docker", return_value="0123456789abcdef"):
            for broken in (None, "bad", "-1", "5"):
                record = {}
                meter = agents.Traffic(record, "run", 1)
                (bridge / "rx_bytes").write_text("800000000")
                (bridge / "tx_bytes").write_text("0")
                self.assertIsNone(meter.look())
                (bridge / "tx_bytes").write_text("900000000")
                if broken is None:
                    (bridge / "rx_bytes").unlink()
                else:
                    (bridge / "rx_bytes").write_text(broken)
                self.assertEqual(meter.look(), "traffic_cannot_be_counted")
                self.assertEqual(record["traffic"]["bytes"], 800_000_000)
                self.assertEqual(agents.Traffic(record, "run", 1).over(), "traffic_cannot_be_counted")

    def test_discovery_is_bounded_and_ambiguous_networks_are_refused(self):
        with mock.patch.object(agents, "docker", return_value="") as listed, mock.patch.object(agents.time, "monotonic", return_value=1) as now:
            traffic = agents.Traffic({}, "run", 1)
            self.assertIsNone(traffic.look())
            self.assertLessEqual(listed.call_args.kwargs["timeout"], 2)
            now.return_value = 1 + agents.NETWORK_WAIT - 1
            self.assertIsNone(traffic.look(), "Compose may take minutes; the counters count from the network's creation")
            now.return_value = 1 + agents.NETWORK_WAIT + 1
            self.assertEqual(traffic.look(), "traffic_cannot_be_counted")
            listed.side_effect = [subprocess.TimeoutExpired("docker", 1), "0123456789abcdef 23456789abcdef01"]
            for _ in range(2):
                self.assertEqual(agents.Traffic({}, "run", 1).look(), "traffic_cannot_be_counted")

    def test_an_interrupted_pull_keeps_its_reservation_and_stops_retries(self):
        request = self.attached(traffic_gb=5)
        with mock.patch.object(agents, "image_bytes", side_effect=SystemExit), self.assertRaises(SystemExit):
            self.whole_runs(request, [], 1)
        ran, reports = self.whole_runs(request, [], 2, resumed=True)
        self.assertEqual(ran, [])
        for report in reports:
            self.assertEqual((report["state"], report["stopped_by"], report["traffic"]["bytes"]),
                             ("incomplete", "traffic_cannot_be_counted", agents.PULL_AHEAD))

    def test_a_pull_that_failed_is_charged_and_the_run_goes_on(self):
        """One hiccup of the registry, or Ctrl-C during a pull, ended the run for good, although nothing was unknown but the size."""
        size, failed = 3 * 10**9, lane.HarnessError("docker: no such host")
        for pulls, stops, moved in (([failed, None], 1, 2 * size), ([failed, failed, None], 2, 3 * size), ([None], 0, size)):
            with self.subTest(pulls=len(pulls)), tempfile.TemporaryDirectory() as folder, mock.patch.object(agents, "image_bytes", return_value=size), \
                    mock.patch.object(agents.TrafficWatch, "__enter__", lambda watch: watch), \
                    mock.patch.object(agents.TrafficWatch, "__exit__", lambda *_args: None), mock.patch.object(agents, "_agent_worked", return_value=False):
                self.work = Path(folder)
                _ran, reports = self.whole_runs(self.attached(traffic_gb=20), [{}], stops + 1, pulled=mock.Mock(side_effect=list(pulls)))
                self.assertEqual([report["stopped_by"] for report in reports], ["a_task_image_could_not_be_fetched"] * stops + [None])
                for number, report in enumerate(reports[:-1], 1):
                    self.assertEqual((report["traffic"]["bytes"], sum(report["traffic"]["failed_pulls"].values())), (number * agents.PULL_AHEAD, number))
                self.assertEqual((reports[-1]["state"], reports[-1]["traffic"]["bytes"], "failed_pulls" in reports[-1]["traffic"]), ("complete", moved, False))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(agents, "image_bytes", side_effect=failed):  # it is here, and nobody knows its size
            self.work = Path(folder)
            self.assertEqual([report["stopped_by"] for report in self.whole_runs(self.attached(traffic_gb=20), [], 2)[1]], ["a_task_image_could_not_be_fetched", "traffic_cannot_be_counted"])

    def test_a_pull_does_not_start_without_room_for_its_reservation(self):
        with mock.patch.object(agents, "image_bytes", side_effect=AssertionError("unexpected image")):
            ran, reports = self.whole_runs(self.attached(traffic_gb=1), [], 2)
        self.assertEqual(ran, [])
        for report in reports:
            self.assertEqual((report["state"], report["stopped_by"], report["traffic"]["bytes"]), ("incomplete", "traffic_limit", 0))

    def test_readings_too_far_apart_stop_the_count_after_booking_what_they_saw(self):
        record, bridge = {}, self.work / "br-0123456789ab/statistics"
        bridge.mkdir(parents=True)

        def counted(each):
            for name in ("tx_bytes", "rx_bytes"):
                (bridge / name).write_text("%d\n" % each)
        clock = [100.0]
        counted(1000)
        with mock.patch.object(agents.Traffic, "COUNTERS", self.work), mock.patch.object(agents, "docker", side_effect=["", "0123456789abcdef\n"]), \
                mock.patch.object(agents.time, "monotonic", side_effect=lambda: clock[0]):
            traffic = agents.Traffic(record, "run", 1)
            clock[0] += 13.6
            self.assertIsNone(traffic.look(), "not there yet")
            clock[0] += 0.4  # the network appeared late, after a listing proved it absent: everything since then is counted
            self.assertEqual((traffic.look(), record["traffic"]["longest_gap_seconds"]), (None, 0.4))
            clock[0] += agents.MAX_GAP
            counted(2000)
            self.assertEqual((traffic.look(), record["traffic"]["bytes"]), (None, 4000))
            clock[0] += agents.MAX_GAP + 0.5  # say, the machine was too busy
            counted(600_000_000)
            self.assertEqual((traffic.look(), record["traffic"]["unknown"], record["traffic"]["bytes"]), ("traffic_cannot_be_counted", True, 1_200_000_000),
                             "what the late reading saw is booked before the count is given up")

    def test_the_stop_keeps_room_for_the_worst_overshoot_of_both_directions(self):
        self.assertEqual(agents.overshoot_bytes(1000), 1_500_000_000, "1 s between readings and 5 s to remove, both directions at 1 Gbit/s")
        cards = self.work / "net"
        for name, speed, real, plugged in (("eno1", "1000", True, True), ("eno2", "1000", True, True), ("enp3", "2500", True, False),
                                           ("br-abc", "10000", False, True), ("bond0", "2000", False, True)):
            (cards / name).mkdir(parents=True)
            (cards / name / "speed").write_text(speed + "\n")
            (cards / name / "carrier").write_text("1\n" if plugged else "0\n")
            if real:
                (cards / name / "device").mkdir()
        with mock.patch.object(agents.Traffic, "COUNTERS", cards):
            self.assertEqual(self._real_rated(), 2000, "two plugged 1 Gbit/s cards, bonded or side by side, carry 2 Gbit/s together; "
                                                         "an unplugged card, bridges and bonds are not counted again")
            (cards / "eno2" / "speed").write_text("-1\n")
            self.assertEqual(self._real_rated(), 1000 + agents.ASSUMED_MBIT, "a plugged card that states no speed is taken as fast")
            for card in cards.iterdir():
                (card / "carrier").write_text("0\n")
            self.assertEqual(self._real_rated(), agents.ASSUMED_MBIT)
        with mock.patch.object(agents, "rated_mbit", return_value=2500):
            record = {}
            agents.Traffic(record, "run", 20)
            self.assertEqual(record["traffic"]["stop_at_bytes"], 20 * 10**9 - 3_750_000_000)

    def _real_rated(self):
        mock.patch.stopall()
        try:
            return agents.rated_mbit()
        finally:
            patcher = mock.patch.object(agents, "rated_mbit", return_value=0)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_late_reading_after_a_zero_one_is_still_a_gap(self):
        """18 GB booked, a first reading of zero, then 12 s at 800 Mbit/s each way."""
        record, bridge = {"traffic": {"bytes": 18 * 10**9, "longest_gap_seconds": 0.8}}, self.work / "br-x/statistics"
        bridge.mkdir(parents=True)
        clock = [0.0]

        def counted(each):
            for name in ("tx_bytes", "rx_bytes"):
                (bridge / name).write_text("%d\n" % each)
        with mock.patch.object(agents.Traffic, "COUNTERS", self.work), mock.patch.object(agents, "docker", return_value="x\n"), \
                mock.patch.object(agents.time, "monotonic", side_effect=lambda: clock[0]):
            traffic = agents.Traffic(record, "run", 20)
            counted(0)
            self.assertIsNone(traffic.look())
            clock[0], _ = 12.0, counted(1_200_000_000)
            self.assertEqual(traffic.look(), "traffic_cannot_be_counted")
        self.assertEqual((record["traffic"]["bytes"], record["traffic"]["longest_gap_seconds"], record["traffic"]["unknown"]), (20_400_000_000, 12.0, True),
                         "booked, then given up: the spending was not prevented, and the record says so")

    def test_a_counter_lost_long_after_its_last_reading_is_unknown(self):
        record, bridge = {}, self.work / "br-x/statistics"
        bridge.mkdir(parents=True)
        for name in ("tx_bytes", "rx_bytes"):
            (bridge / name).write_text("5\n")
        clock = [0.0]
        with mock.patch.object(agents.Traffic, "COUNTERS", self.work), mock.patch.object(agents, "docker", return_value="x\n") as listed, \
                mock.patch.object(agents.time, "monotonic", side_effect=lambda: clock[0]):
            traffic = agents.Traffic(record, "run", 20)
            self.assertIsNone(traffic.look())
            shutil.rmtree(bridge.parent)
            listed.return_value = ""
            clock[0] = 0.5
            self.assertIsNone(traffic.look(), "removed right after a reading: nothing could pass unseen")
            clock[0] = 30.0
            self.assertIsNone(traffic.look(), "and a gone network stays gone while Harbor finishes")
            clock[0] = 0.0
            traffic.new_task()
            (bridge).mkdir(parents=True)
            for name in ("tx_bytes", "rx_bytes"):
                (bridge / name).write_text("5\n")
            listed.return_value = "x\n"
            self.assertIsNone(traffic.look())
            shutil.rmtree(bridge.parent)
            listed.return_value = ""
            clock[0] = 5.0
            self.assertEqual(traffic.look(), "traffic_cannot_be_counted")

    def test_a_resume_on_a_faster_link_stops_earlier(self):
        record = {}
        agents.Traffic(record, "run", 20)  # rated 0 in these tests: the stop is the allowance
        self.assertEqual(record["traffic"]["stop_at_bytes"], 20 * 10**9)
        with mock.patch.object(agents, "rated_mbit", return_value=5000):
            agents.Traffic(record, "run", 20)
        self.assertEqual((record["traffic"]["rated_mbit"], record["traffic"]["stop_at_bytes"]), (5000, 20 * 10**9 - 7_500_000_000))
        agents.Traffic(record, "run", 5, assumed_mbit=100)
        self.assertEqual(record["traffic"]["stop_at_bytes"], 5 * 10**9 - 150_000_000)

    def _bridge_task(self, traffic, clock, name, each):
        """A task whose network carries `each` bytes per direction by its last reading."""
        traffic.new_task()
        bridge = self.work / ("br-" + name) / "statistics"
        bridge.mkdir(parents=True)
        traffic._networks = lambda: [name] if bridge.exists() else []
        for value in (0, each):
            for side in ("tx_bytes", "rx_bytes"):
                (bridge / side).write_text("%d\n" % value)
            clock[0] += 0.5
            self.assertIsNone(traffic.look())
        return bridge

    def test_every_network_end_is_charged_at_full_rate_in_both_directions(self):
        """Each task's network lives on after its last reading. Over many tasks those moments add up."""
        clock, record = [0.0], {}
        with mock.patch.object(agents.Traffic, "COUNTERS", self.work), mock.patch.object(agents, "rated_mbit", return_value=1000), \
                mock.patch.object(agents.time, "monotonic", side_effect=lambda: clock[0]):
            traffic = agents.Traffic(record, "run", 20)
            for n in range(3):
                bridge = self._bridge_task(traffic, clock, "seen%d" % n, 1000)
                clock[0] += 0.8
                shutil.rmtree(bridge.parent)
                self.assertIsNone(traffic.look(), "seen gone by the watch")
            for n in range(2):
                bridge = self._bridge_task(traffic, clock, "closed%d" % n, 1000)
                clock[0] += 0.18
                shutil.rmtree(bridge.parent)  # the watch had ended; the next task's start must close this one
            traffic.new_task()
            rate = 2 * 125_000_000
            self.assertEqual(record["traffic"]["bytes"], 5 * 2000 + int(3 * 0.8 * rate) + int(2 * 0.18 * rate) + 5 * 0, record)
            self.assertEqual(record["traffic"]["tails_seconds"], 2.76)
            bridge = self._bridge_task(traffic, clock, "stays", 10)
            traffic.new_task()  # its network was never removed: what it carries next would go uncounted
            self.assertTrue(record["traffic"]["unknown"])

    def test_the_guard_image_is_fetched_and_charged_only_when_it_is_not_here(self):
        self.assertTrue(agents.guard_image().startswith("gogost/gost@sha256:"))
        record = {}
        traffic = agents.Traffic(record, "run", 20)
        with mock.patch.object(agents, "_image_id", return_value="sha256:x"), mock.patch.object(agents, "docker") as called:
            self.assertIsNone(agents.fetch_guard(traffic, lambda: None))
        self.assertEqual((called.call_count, record["traffic"]["bytes"]), (0, 0))
        with mock.patch.object(agents, "_image_id", return_value=None), \
                mock.patch.object(agents, "docker", side_effect=lambda *words, **_: "30000000" if "inspect" in words else ""):
            self.assertIsNone(agents.fetch_guard(traffic, lambda: None))
        self.assertEqual((record["traffic"]["bytes"], "pulling" in record["traffic"]), (30_000_000, False))
        # A failed pull keeps its 2 GB, as a task image's does. The image is then charged for each pull, also if somebody else fetched it.
        image, failed = agents.guard_image(), "the_network_guard_image_could_not_be_fetched"
        for fetched_by_somebody in (False, True):
            record = {}
            traffic = agents.Traffic(record, "run", 20)
            with self.subTest(fetched_by_somebody=fetched_by_somebody):
                with mock.patch.object(agents, "_image_id", return_value=None), mock.patch.object(agents, "docker", side_effect=lane.HarnessError("no")):
                    self.assertEqual([agents.fetch_guard(traffic, lambda: None) for _ in range(2)], [failed] * 2)
                self.assertEqual(record["traffic"], {**record["traffic"], "bytes": 2 * agents.PULL_AHEAD, "failed_pulls": {image: 2}})
                self.assertNotIn("pulling", record["traffic"])
                with mock.patch.object(agents, "_image_id", return_value="sha256:x" if fetched_by_somebody else None), \
                        mock.patch.object(agents, "docker", side_effect=lambda *words, **_: "30000000" if "inspect" in words else "") as called:
                    self.assertIsNone(agents.fetch_guard(traffic, lambda: None))
                self.assertEqual((record["traffic"]["bytes"], "failed_pulls" in record["traffic"], called.call_count), (60_000_000, False, 1) if fetched_by_somebody else (90_000_000, False, 2))
        with mock.patch.object(agents, "_image_id", side_effect=lane.HarnessError("no")):  # nothing was booked and nothing moved
            self.assertEqual((agents.fetch_guard(traffic, lambda: None), "failed_pulls" in record["traffic"]), (failed, False))

        def no_size(*words, **_):
            if "inspect" in words:
                raise lane.HarnessError("no")
        with mock.patch.object(agents, "_image_id", return_value=None), mock.patch.object(agents, "docker", side_effect=no_size):
            self.assertEqual(agents.fetch_guard(traffic, lambda: None), "traffic_cannot_be_counted", "it is here, and nobody knows its size")

    def test_a_clean_up_that_docker_does_not_answer_makes_the_traffic_unknown(self):
        record = {}
        traffic = agents.Traffic(record, "run", 1)
        traffic.look = mock.Mock(return_value="traffic_limit")
        with mock.patch.object(agents, "docker", side_effect=lane.HarnessError("no answer")):
            self.assertFalse(agents.clean_up("run"))
            watch = agents.TrafficWatch(traffic, "run")
            watch._done.wait = lambda _seconds: False
            watch._watch()
        self.assertEqual((watch.reason, record["traffic"].get("unknown")), ("traffic_cannot_be_counted", True))

    def test_a_dead_watch_fails_closed(self):
        record = {}
        traffic = agents.Traffic(record, "run", 1)
        traffic.look = mock.Mock(side_effect=RuntimeError("broken"))
        watch = agents.TrafficWatch(traffic, "run")
        watch._done.wait = lambda _seconds: False
        watch._watch()
        self.assertEqual((watch.reason, record["traffic"]["unknown"]), ("traffic_cannot_be_counted", True))

    def test_the_time_of_a_reading_is_taken_before_the_counters_are_read(self):
        """A pause after the counters were read must count as unread time, not as already counted."""
        record, bridge, clock = {}, self.work / "br-x/statistics", [0.0]
        bridge.mkdir(parents=True)
        for side in ("tx_bytes", "rx_bytes"):
            (bridge / side).write_text("0\n")
        real = Path.read_text

        def slow(path, *args, **kwargs):
            value = real(path, *args, **kwargs)
            if path.name == "rx_bytes":
                clock[0] += 0.75
            return value
        listed = []

        def listing(*_args, **_kwargs):
            listed.append(1)
            return "x\n" if len(listed) > 1 and bridge.exists() else ""
        with mock.patch.object(agents.Traffic, "COUNTERS", self.work), mock.patch.object(agents, "docker", side_effect=listing), \
                mock.patch.object(agents.time, "monotonic", side_effect=lambda: clock[0]), mock.patch.object(agents, "rated_mbit", return_value=1000):
            traffic = agents.Traffic(record, "run", 20)
            self.assertIsNone(traffic.look())
            clock[0] += 0.1
            with mock.patch.object(Path, "read_text", slow):
                self.assertIsNone(traffic.look())
            self.assertEqual(traffic.read_at, 0.1, "the moment the reading began")
            clock[0] += 0.2
            shutil.rmtree(bridge.parent)
            self.assertIsNone(traffic.look())
        self.assertEqual(record["traffic"]["tails_seconds"], 0.95, "the 0.75 s pause after the reading began is unread time too")

    def test_a_network_found_late_is_counted_from_the_last_listing_that_proved_it_absent(self):
        record, bridge, clock = {}, self.work / "br-x/statistics", [0.0]

        def listing(*_args, **_kwargs):
            clock[0] += 0.6  # a slow listing: the network may appear right after it looked
            if not bridge.exists():
                bridge.mkdir(parents=True)
                for side in ("tx_bytes", "rx_bytes"):
                    (bridge / side).write_text("0\n")
                return ""
            return "x\n"
        with mock.patch.object(agents.Traffic, "COUNTERS", self.work), mock.patch.object(agents, "docker", side_effect=listing), \
                mock.patch.object(agents.time, "monotonic", side_effect=lambda: clock[0]), mock.patch.object(agents, "rated_mbit", return_value=2500):
            traffic = agents.Traffic(record, "run", 20)
            self.assertIsNone(traffic.look())
            self.assertEqual(traffic.look(), "traffic_cannot_be_counted", "1.2 s since absence was last proven: more than the bound allows")

    def test_both_accounting_steps_happen_whatever_stopped_the_try(self):
        """Memory pressure stops the try; the failed clean-up still makes the traffic unknown, and the end is still closed.
        The try itself never started (no agent, no tokens), so nothing but the clean-up can make the traffic unknown."""
        for cleaned in (False, True):
            with self.subTest(cleaned=cleaned), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = dict(self.attached(), limits={**self.attached()["limits"], "traffic_gb": 10})

                def pressure():  # critical once Harbor has started
                    return {"pressure_level": 4 if trial.called else 1}  # noqa: B023
                with mock.patch.object(self, "trial_into", wraps=self.trial_into) as trial, \
                        mock.patch.object(agents, "image_bytes", return_value=0), mock.patch.object(agents.Traffic, "_networks", return_value=[]), \
                        mock.patch.object(agents.Traffic, "close", autospec=True, return_value=None) as closed:
                    ran, reports = self.whole_runs(request, [{"error": "RuntimeError", "agent": False}], 1, pressure=pressure, cleaned=cleaned)
                self.assertEqual(len(ran), 1)
                self.assertGreaterEqual(closed.call_count, 1)
                if cleaned:
                    self.assertNotIn("unknown", reports[0]["traffic"], "a clean-up that Docker answered leaves the count standing")
                else:
                    self.assertIn(reports[0]["stopped_by"], ("memory_pressure_critical", "traffic_cannot_be_counted"))
                    self.assertTrue(reports[0]["traffic"].get("unknown"), "a clean-up Docker did not answer leaves nothing proven gone")

    def test_the_earlier_log_is_counted_once_even_without_its_last_line_end(self):
        for ending in (True, False):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as folder, mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
                self.work = Path(folder)
                request = agent_request(self.work, limits={"total_output_tokens": 520})
                with self.assertRaises(SystemExit):
                    self.whole_runs(request, [], 1, killed=True)
                self.generate(request, 9)
                log = self.work / "out/private/server.log"
                if not ending:
                    log.write_bytes(log.read_bytes().rstrip(b"\n"))
                ran, _reports = self.whole_runs(request, [], 1, resumed=True)
                record = lane._load(self.work / "out/run.json")
                self.assertEqual((len(ran), record["output_tokens"]), (0, 9), "9 logged tokens leave no room for another task")

    def test_the_guard_image_waits_for_the_limits_and_saves_while_it_comes(self):
        calls = []

        def fake(*words, **options):
            calls.append((words[0], options.get("timeout"), options.get("tick")))
            return "12345" if words[0] == "image" else ""
        with mock.patch.object(agents, "_image_id", return_value=None), mock.patch.object(agents, "docker", side_effect=fake):
            traffic, saved = agents.Traffic({}, "run", None), mock.Mock()
            self.assertIsNone(agents.fetch_guard(traffic, saved, 120))
            self.assertEqual(calls[0], ("pull", 120, saved))
            calls.clear()
            self.assertEqual((agents.fetch_guard(traffic, saved, 30), calls), ("wall_time_limit", []))
        source = inspect.getsource(agents)
        self.assertLess(source.index("reason = over(process, stop) or fetch_guard("), source.index("for task, trial in schedule:"))

    def _graded(self, request, logged, won, stop=None):
        """One try whose grade is read; the server has logged `logged` tokens by then. `stop` may end the Runner there."""
        def trial(*args, read=agents.read_trial):
            if logged:
                self.generate(request, logged)
            outcome = read(*args)
            if stop:
                raise stop
            return outcome
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), mock.patch.object(agents, "read_trial", side_effect=trial):
            try:
                return self.whole_runs(request, [{"rewards": {"reward": int(won)}}], 1)
            except (SystemExit, OSError):
                return None

    def _resumed(self, request, won):
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
            return self.whole_runs(request, [{"rewards": {"reward": int(won)}}], 1, resumed=True)

    def test_a_grade_that_could_not_be_proven_is_final_and_never_run_again(self):
        """WD-138: 5 tokens reported against 4 logged. A resume must not run the task again for the opposite grade."""
        for won in (False, True):
            with self.subTest(won=won), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = agent_request(self.work)
                _ran, (first,) = self._graded(request, 4, won)
                self.assertEqual(first["stopped_by"], "server_log_does_not_account_for_every_reply")
                kept = [row for row in first["set_aside"] if row.get("unproven")]
                self.assertEqual([(row["status"], row["passed"]) for row in kept], [("graded", won)], "the first evidence is kept")
                ran, (after,) = self._resumed(request, not won)
                self.assertEqual((len(ran), after["state"], after["stopped_by"], after["summary"]["passed"]), (0, "incomplete", "server_log_does_not_account_for_every_reply", None))

    def test_a_grade_read_just_before_a_kill_is_final_but_an_empty_killed_try_runs_again(self):
        for won in (False, True):
            with self.subTest(won=won), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = agent_request(self.work)
                self.assertIsNone(self._graded(request, 5, won, stop=SystemExit("killed after the grade was read")))
                ran, (after,) = self._resumed(request, not won)
                self.assertEqual((len(ran), after["state"]), (0, "incomplete"), "a readable grade may not be replaced")
                self.assertEqual([row["passed"] for row in after["set_aside"] if row.get("unproven")], [won])
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            request = agent_request(self.work)
            with self.assertRaises(SystemExit):
                self.whole_runs(request, [], 1, killed=True)
            ran, (after,) = self._resumed(request, True)
            self.assertEqual(len(ran), 1, "a killed try with nothing to read runs again: %s" % after["stopped_by"])

    def test_a_proof_that_cannot_be_read_and_an_older_ambiguous_checkpoint_are_final_too(self):
        request = agent_request(self.work)
        real = Path.read_bytes
        failed = []

        def flaky(path):
            if path.name == "server.log" and not failed and (self.work / "out/private").exists() and any((self.work / "out/private").glob("*/job")):
                failed.append(1)
                raise OSError("the log could not be read once")
            return real(path)
        with mock.patch.object(Path, "read_bytes", flaky):
            _ran, (first,) = self._graded(request, 5, False)
        self.assertEqual(first["stopped_by"], "server_log_could_not_be_read")
        record = lane._load(self.work / "out/run.json")
        record["set_aside"] = [row for row in record["set_aside"] if not row.get("unproven")]  # as an older Runner left it
        record.pop("last_try", None)
        record.pop("folders", None)
        (self.work / "out/run.json").write_text(json.dumps(record))
        ran, (after,) = self._resumed(request, True)
        self.assertEqual((len(ran), after["state"], after["stopped_by"]), (0, "incomplete", "a_graded_try_was_not_proven"))
        self.assertEqual([row["passed"] for row in after["set_aside"] if row.get("unproven")], [False])

    def test_replies_logged_after_the_last_poll_belong_to_the_try(self):
        """WD-137: 19 tokens written while the task is cleaned up, after the last poll."""
        request = agent_request(self.work)
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}) as sample, mock.patch.object(agents.time, "sleep"):
            def enter(watch):
                sample.return_value = {"pressure_level": 4}  # the next poll stops the try
                return watch

            def leave(_watch, *_args):
                self.generate(request, 19)
            with mock.patch.object(agents.TrafficWatch, "__enter__", enter), mock.patch.object(agents.TrafficWatch, "__exit__", leave):
                _ran, (first,) = self.whole_runs(request, [{"error": "CancelledError", "rewards": None, "turns": 0}], 1, polls=[None, 0])
        self.assertEqual(first["stopped_by"], "memory_pressure_critical")
        self.assertEqual([(row.get("interrupted"), row["server_output_tokens"]) for row in first["set_aside"]], [(True, 19)])

    PASSED = {"turns": 3}

    def test_a_stop_that_removes_the_containers_is_not_taken_for_the_end_of_the_try(self):
        """Harbor keeps the first error, and that is the command that failed in a container that was gone. Seen with
        Harbor's own command line: RuntimeError with Terminus 2, NonZeroAgentExitCodeError with Pi."""
        none = {"rewards": None}
        for label, ending, more, kept in (
                ("a command failed", {"error": "RuntimeError", **none, "done": 60, "failed": 60}, 1, None), ("the same, and Harbor went on to the tests", {"error": "RuntimeError", **none, "done": 60, "failed": 60, "began": True}, 1, None), ("Pi's command failed", {"error": "NonZeroAgentExitCodeError", **none, "done": 60, "failed": 60}, 1, None),
                ("the agent gave up, then the tests could not start", {"error": "RuntimeError", **none, "done": 60, "failed": 61}, 1, None),
                ("in the setup", {**NOT_STARTED, "failed": 60}, 1, None),
                # These had ended before the stop. A second answer would replace the first.
                ("the agent was done", {"error": "RuntimeError", **none, "done": -5, "failed": 60}, 0, agents.AFTER_ITS_WORK), ("its own error, before the stop", {"error": "RuntimeError", **none, "done": -5, "failed": -5}, 0, "error:RuntimeError"), ("it was late", {"error": "AgentTimeoutError", **none, "done": -5, "failed": -5}, 0, "out_of_time"),
                ("its tests ran", {"error": "DownloadVerifierDirError", **none, "done": -5, "failed": 60, "where": "_run_verifier"}, 0, agents.AFTER_ITS_WORK),
                ("cancelled in its tests", {"error": "CancelledError", **none, "done": -5, "failed": 60, "where": "_run_verifier"}, 0, agents.AFTER_ITS_WORK),
                ("no zone in a time", {"error": "RuntimeError", **none, "done": 60, "failed": "2126-12-19T10:01:31"}, 0, "error:RuntimeError")):
            for killed in (None, "while it is read"):
                with self.subTest(label, killed=killed), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    ran, _first, last = self.stopped(ending, 0 if ending.get("agent") is False else 60, killed)
                    self.assertEqual((ran, last["state"], last["summary"]["passed"], last["summary"]["tries_used_up"]), (more, *(("complete", 1, 0) if more else ("incomplete", None, 1))))
                    self.assertEqual([row["ending"] for row in last["trials"] if row["status"] != "graded"], [kept] if kept else [])
                    self.assertEqual((last["summary"]["interrupted_tries"], last["summary"]["cut_short_after_replies"]), (more, more if ending.get("agent") is not False else 0))

    def test_stops_during_the_setup_never_use_up_the_one_more_try(self):
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}) as sample, mock.patch.object(agents.time, "sleep"):
            for number in range(3):
                with mock.patch.object(agents.TrafficWatch, "__enter__", lambda watch: sample.configure_mock(return_value={"pressure_level": 4}) or watch):
                    self.whole_runs(agent_request(self.work), [{**NOT_STARTED, "failed": 60}], 1, polls=[None, None], resumed=number > 0)
                sample.return_value = {"pressure_level": 0}
            _ran, (last,) = self.answered([{}], 5, resumed=True)
        self.assertEqual((last["state"], last["summary"]["interrupted_tries"], last["summary"]["run_again"], last["summary"]["cut_short_after_replies"]), ("complete", 3, 0, 0))

    def stopped(self, ending, tokens=0, killed=None, polls=(None, None)):
        """One managed run that is stopped, or killed, just when Harbor wrote `ending`. Then it resumes twice with a task that would pass.
        With `polls=(None, 0)` Harbor had ended by itself when the stop came."""
        request = agent_request(self.work)
        real = self.trial_into

        def answered(job, **options):
            count = 5 if options == self.PASSED else tokens
            if count:
                self.generate(request, count)
            real(job, **options)
        with mock.patch.object(self, "trial_into", answered), mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}) as sample, mock.patch.object(agents.time, "sleep"):
            def enter(watch):
                sample.return_value = {"pressure_level": 4}
                return watch
            if killed:
                now = contextlib.ExitStack()
                if killed == "while it is read":  # after the stop had removed the containers
                    now.enter_context(mock.patch.object(agents, "read_trial", side_effect=SystemExit))
                    now.enter_context(mock.patch.object(agents.TrafficWatch, "__enter__", enter))
                with now, self.assertRaises(SystemExit):
                    self.whole_runs(request, [ending], 1, **({"polls": list(polls)} if killed == "while it is read" else {"killed": killed}))
                first = None
            else:
                with mock.patch.object(agents.TrafficWatch, "__enter__", enter):
                    _ran, (first,) = self.whole_runs(request, [ending], 1, polls=list(polls))
                self.assertEqual(first["stopped_by"], "memory_pressure_critical")
            sample.return_value = {"pressure_level": 0}
            ran, reports = self.whole_runs(request, [dict(self.PASSED)] * 2, 2, resumed=True)
        return len(ran), first, reports[-1]

    def test_a_stop_in_the_second_in_which_harbor_ended_by_itself_cuts_nothing_short(self):
        """Without a result nothing but the order of the two shows it: Harbor had already ended when the stop came."""
        for polls, more in (((None, 0), 0), ((None, None), 1)):
            for killed in (None, "while it is read"):
                with self.subTest(polls=polls, killed=killed), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    ran, _first, last = self.stopped({"result": False}, 60, killed, polls)
                    self.assertEqual((ran, last["state"], last["summary"]["interrupted_tries"], last["summary"]["tries_used_up"]), (more, *(("complete", 1, 0) if more else ("incomplete", 0, 1))))
                    self.assertEqual([row["ending"] for row in last["trials"]], ["finished" if more else "no_result"])

    def test_an_agent_that_took_the_loss_of_its_container_for_its_own_end_was_cut_short(self):
        for done, more in ((60, 1), (-5, 0)):
            with self.subTest(done=done), tempfile.TemporaryDirectory() as folder:
                self.work, real = Path(folder), self.trial_into

                def without_an_error(job, real=real, **options):
                    real(job, **options)
                with mock.patch.object(self, "trial_into", without_an_error):
                    ran, _first, _last = self.stopped({"rewards": None, "done": done}, 60)
                self.assertEqual(ran, more)

    def test_a_deadline_that_passed_before_the_first_request_is_no_turn_of_the_model(self):
        late = {"error": "AgentTimeoutError", "rewards": {"reward": 0}, **SILENT}
        for turns, tokens, tries, marked in ((0, 0, 2, True), (None, 0, 1, False), (0, 5, 1, False)):
            with self.subTest(turns=turns, tokens=tokens), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, reports = self.answered([{**late, "turns": turns}] * 2, tokens, 3)
                self.assertEqual((len(ran), reports[-1]["state"], "never_asked" in reports[-1]["trials"][0], reports[-1]["trials"][0]["agent_out_of_time"]), (tries, "incomplete", marked, True))

    def test_a_stopped_try_keeps_what_harbor_had_counted_as_the_least_that_it_was(self):
        ran, first, last = self.stopped({"error": "CancelledError", "rewards": None, "turns": 9, "tokens": 70}, 60)
        (cut,) = first["set_aside"]
        self.assertEqual((ran, cut["turns_at_least"], cut["input_tokens_at_least"], cut["output_tokens_at_least"], cut["server_output_tokens"]), (1, 9, 10, 70, 60))
        self.assertEqual([cut.get(name) for name in ("turns", "input_tokens", "output_tokens")], [None] * 3, "none of them is a total")
        self.assertIsNone(last["summary"]["token_limit_kept"], "the agent received more than the log shows, so the log is no full count")

    def test_an_agent_that_received_more_than_the_log_shows_leaves_the_limit_unknown(self):
        self.assertEqual(agents.output_known([{"server_output_tokens": 50, "output_tokens": 40}, {"server_output_tokens": 5, "output_tokens": 9}, {"server_output_tokens": None, "output_tokens": 7},
                                              {"server_output_tokens": None, "server_output_tokens_at_least": 8}, {"server_output_tokens": 3, "output_tokens_at_least": 2}]), (50 + 9 + 7 + 8 + 3, True))
        self.assertEqual(agents.output_known([{"server_output_tokens": None, "output_tokens": 7}, {"server_output_tokens": 3, "output_tokens": 3}]), (10, False), "an attached server has no log to be short")
        for logged, kept in ((60, True), (50, None)):
            with self.subTest(logged=logged), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                _ran, (report,) = self.answered([{"error": "VerifierTimeoutError", "rewards": None, "tokens": 60}], logged)
                self.assertIs(report["summary"]["token_limit_kept"], kept)

    def test_a_try_that_nobody_could_read_yet_leaves_every_total_unknown(self):
        with mock.patch.object(agents, "read_trial", side_effect=OSError("busy")):
            _ran, (report,) = self.answered([{"error": "VerifierTimeoutError", "rewards": None}], 60)
        self.assertEqual((report["stopped_by"], report["trials"], report["set_aside"], report["summary"]["pending_tries"]), ("a_trial_could_not_be_read", [], [], 1))
        self.assertEqual([report["summary"][name] for name in ("server_output_tokens", "output_tokens", "input_tokens", "turns", "unreadable_replies", "token_limit_kept", "unlogged_tokens_at_most")], [None] * 7)
        protocol = report["protocol"]
        self.assertEqual((protocol["retries"]["tries_started"], protocol["turns"]["taken"], protocol["context"]["summaries"], protocol["retries"]["failed_replies"]), (1, None, None, None))
        beside = agents.agent_protocol.record(report["identity"]["request"], agents.TERMINUS, [TASK], agents.load_tasks(), report["identity"], None, [{"turns": 3, "status": "graded"}], [], 2, report["summary"], False)
        self.assertIsNone(beside["turns"]["taken"], "also beside a try that is known")
        _ran, (last,) = self.answered([], 0, resumed=True)
        self.assertEqual((last["trials"][0]["ending"], last["summary"].get("pending_tries"), last["summary"]["server_output_tokens"], last["protocol"]["retries"]["tries_started"]), ("error:VerifierTimeoutError", None, 60, 1))

    def test_no_server_starts_once_the_time_is_used_up_and_the_run_still_reports(self):
        request = agent_request(self.work)
        self.answered([NOT_STARTED], 0, request=request)
        kept = self.work / "out/run.json"
        saved = json.loads(kept.read_text())
        kept.write_text(json.dumps({**saved, "wall_seconds": request["limits"]["wall_seconds"] + 5.0}))
        started = []
        ran, (report,) = self.whole_runs(request, [{}], 1, resumed=True, stopping=lambda: started.append(1))
        self.assertEqual((ran, started, report["state"], report["stopped_by"], len(report["set_aside"])), ([], [], "incomplete", "wall_time_limit", 1))

    def test_a_silent_log_beside_an_agent_that_went_on_is_no_proof_of_silence(self):
        """WD-314: the agent's second turn needs a reply. If the log has none, one of the two is wrong, and nothing runs again."""
        row = {"task": "t", "trial": 0, "status": "ungraded", "ending": "tests_did_not_start", "harbor_wrote": 0, "agent_started": True, "agent_out_of_time": False,
               "input_tokens": 0, "output_tokens": 0, "turns": 1, "server_output_tokens": 0}
        late = {"ending": "out_of_time", "agent_out_of_time": True, "never_asked": True}
        for change, again in (({}, True), ({"turns": None}, True), ({"turns": 5}, False), ({"turns": 2}, False), ({"input_tokens": 9}, False), ({**late, "turns": 0}, True), ({**late, "turns": 3}, False), ({**late, "turns": 1}, False),
                              ({"ending": "out_of_time", "agent_out_of_time": True}, False), ({"turns": 1, "failed_replies": 0}, False), ({"turns": 0, "failed_replies": 4}, True)):
            with self.subTest(change=change):
                self.assertIs(agents.may_run_again({**row, **change}, []), again)
        for change, tries, ending in (({"turns": 1}, 2, "no_reply_on_record"), ({"turns": 5}, 1, "tests_did_not_start"), ({"turns": 1, "read": 10}, 1, "no_reply_on_record")):
            with self.subTest(whole_run=change), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, reports = self.answered([{"rewards": {"reward": 0}, "tests": None, **SILENT, **change}] * 2, 0, 3)
                self.assertEqual((len(ran), reports[-1]["state"], reports[-1]["trials"][0]["ending"]), (tries, "incomplete", ending))

    def test_a_stop_after_an_agent_that_got_no_reply_leaves_the_one_more_try(self):
        """An attached server has no log here, so an error and the agent's own record have to show it."""
        row = {"task": "t", "trial": 0, "status": "ungraded", "ending": agents.AFTER_ITS_WORK, "agent_started": True, "agent_out_of_time": None, "output_tokens": 0, "turns": 1, "server_output_tokens": None}
        for change, again in (({}, True), ({"ending": "finished"}, False), ({"output_tokens": 1}, False), ({"output_tokens": None}, False), ({"turns": 2}, False), ({"agent_out_of_time": True}, False)):
            with self.subTest(change=change):
                self.assertIs(agents.may_run_again({**row, **change}, []), again)

    def test_a_try_that_ended_keeps_its_ending_through_a_stop_and_a_kill(self):
        """WD-295: an answer that cannot be graded is not replaced by a second one, whatever stopped the Runner next."""
        none = {"rewards": None}
        for label, ending, tokens, more, kept in (
                ("tests out of time", {"error": "VerifierTimeoutError", **none}, 60, 0, "error:VerifierTimeoutError"), ("no reward file", {"error": "RewardFileNotFoundError", **none}, 60, 0, "error:RewardFileNotFoundError"),
                ("server lost midway", {"error": "APIConnectionError", **none}, 20, 0, "error:APIConnectionError"), ("late and never tested", {"error": "AgentTimeoutError", **none}, 60, 0, "out_of_time"),
                ("cancelled during its tests", {"error": "CancelledError", **none, "where": "_run_verifier"}, 60, 0, agents.AFTER_ITS_WORK), ("cancelled while its files were fetched", {"error": "CancelledError", **none, "where": "_collect_artifacts"}, 60, 0, agents.AFTER_ITS_WORK),
                ("cancelled while its log was fetched", {"error": "CancelledError", **none, "where": "_sync_agent_output"}, 60, 0, agents.AFTER_ITS_WORK),
                # The model was never asked: one more try, and it counts.
                ("container did not start", NOT_STARTED, 0, 1, "error:RuntimeError"),
                # Cut while the agent worked. Harbor's own resume runs it again as well. The report says that it happened.
                ("stopped while it worked", {"error": "CancelledError", **none}, 60, 1, None), ("stopped before a reply", {"error": "CancelledError", **none, "turns": 1, **SILENT}, 0, 1, None)):
            for killed in (None, "after it ended"):
                with self.subTest(label, killed=killed), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    ran, first, last = self.stopped(ending, tokens, killed)
                    self.assertEqual((ran, last["state"], last["summary"]["passed"]), (more, "complete" if more else "incomplete", 1 if more else None))
                    rows = [*last["trials"], *last["set_aside"]]
                    self.assertEqual([row["ending"] for row in rows if not row.get("interrupted") and row["status"] != "graded"], [kept] if kept else [])
                    self.assertEqual((last["summary"]["cut_short_after_replies"], last["summary"]["server_output_tokens"]), (int(not kept), tokens + 5 * more))
                    if first and kept and not more:
                        self.assertEqual([(row["ending"], row["server_output_tokens"]) for row in first["trials"]], [(kept, tokens)])

    def test_a_kill_during_the_tests_gives_no_second_answer(self):
        """No result was written, as after a power cut. Harbor 0.30.0 keeps the tests' output in the container until they
        are over, but it had listed the artifacts, or had written down why the agent stopped."""
        cancelled = 'in _run\n in _run_agent\n in %s\nasyncio.exceptions.CancelledError\n'
        for label, error, listed, more in (
                ("the artifacts are listed", None, True, 0), ("the deadline was noted", "harbor.trial.errors.AgentTimeoutError: Agent timed out\n", False, 0),
                ("cancelled in the tests", cancelled % "_run_verifier", True, 0), ("the agent was at work", None, False, 1),
                ("cancelled at work, and then listed", cancelled % "_run_agent_phase", True, 1)):
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                self.work, real = Path(folder), self.trial_into

                def unfinished(job, error=error, listed=listed, **options):
                    self.generate(agent_request(self.work), 5)
                    real(job, **options)
                    if len(list((self.work / "out/private").glob("*/job"))) == 1:
                        (job / "trial-0/result.json").unlink()
                        (job / "trial-0/verifier/ctrf.json").unlink()
                        if error:
                            (job / "trial-0/exception.txt").write_text(error)
                        if listed:
                            (job / "trial-0/artifacts").mkdir()
                            (job / "trial-0/artifacts/manifest.json").write_text("[]")
                with mock.patch.object(self, "trial_into", unfinished), mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
                    with self.assertRaises(SystemExit):
                        self.whole_runs(agent_request(self.work), [{}], 1, killed="after it ended")
                    ran, reports = self.whole_runs(agent_request(self.work), [{}, {}], 2, resumed=True)
                self.assertEqual((len(ran), reports[-1]["state"], reports[-1]["trials"][0]["ending"]), (more, *(("complete", "finished") if more else ("incomplete", agents.AFTER_ITS_WORK))))

    def test_a_deadline_noted_before_a_kill_was_the_models_turn(self):
        """Its first reply was still being written when the time was over, so the log shows none. A second answer would replace a miss."""
        with self.assertRaises(SystemExit):
            self.whole_runs(agent_request(self.work), [{"error": "AgentTimeoutError", "turns": 1, **SILENT, "result": False}], 1, killed="after it ended")
        ran, reports = self.whole_runs(agent_request(self.work), [{}, {}], 2, resumed=True)
        (row,) = reports[-1]["trials"]
        self.assertEqual((ran, row["ending"], row["agent_out_of_time"], reports[-1]["summary"]["agent_out_of_time"], reports[-1]["summary"]["passed"]), ([], agents.AFTER_ITS_WORK, True, 1, None))
        self.assertIsNone(reports[-1]["protocol"]["agent"]["version_seen"], "no result was read, so nothing named a version")

    def test_what_an_error_without_a_result_says_of_the_agent(self):
        """Harbor writes the error down at once, wherever it came from. `after`: seconds from the removal of the containers."""
        at_work, later, setup = "in _run_agent\n in _run_agent_phase\n", "in run\n in _run\n in _run_verifier\n", "in run\n in _prepare\n in _setup_agent\n"
        late = {"agent_started": True, "agent_out_of_time": True}
        for label, error, after, listed, wanted in (
                ("a deadline", at_work + "harbor.trial.errors.AgentTimeoutError: x", None, False, late), ("a deadline before a stop", at_work + "harbor.trial.errors.AgentTimeoutError: x", -5, True, late),
                ("an error of the agent", at_work + "RuntimeError: x", None, True, {"agent_started": True}), ("the same before a stop", at_work + "RuntimeError: x", -5, True, {"agent_started": True}),
                ("a command into a container that a stop removed", at_work + "RuntimeError: x", 1, True, None), ("an error of the tests after a stop", later + "RuntimeError: x", 1, True, {"agent_started": True}),
                ("a container that did not start", setup + "RuntimeError: x", None, True, {"ending": "error", "agent_started": False}), ("a setup that a stop broke off", setup + "RuntimeError: x", 1, True, None),
                ("cancelled after the agent took the loss for its end", "in run\n in _run\n in _run_agent\n in _sync_agent_output\nasyncio.exceptions.CancelledError", 5, True, None),
                ("cancelled after the agent's own end", "in run\n in _run\n in _run_agent\n in _sync_agent_output\nasyncio.exceptions.CancelledError", -5, True, {"agent_started": True}), ("an error from nowhere known", "RuntimeError: x", None, False, {"agent_started": None}),
                ("nothing", None, None, False, None), ("only the list", None, 1, True, {"agent_started": True})):
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                run, removed = Path(folder), 1_000_000_000.0
                if error:
                    (run / "exception.txt").write_text(error + "\n")
                    os.utime(run / "exception.txt", (removed, removed + (after or 0)))
                if "end" in label:
                    (run / "agent").mkdir()
                    (run / "agent/trajectory.json").write_text("{}")
                    os.utime(run / "agent/trajectory.json", (removed, removed + after))
                if listed:
                    (run / "artifacts").mkdir()
                    (run / "artifacts/manifest.json").write_text("[]")
                self.assertEqual(agents._went_on(run, agents._entries(run), None if after is None else removed), wanted)

    def test_a_stop_that_harbor_could_not_finish_is_no_end_of_the_agents_work(self):
        """The containers were removed, the agent's next command failed, and Harbor was killed before it wrote its result."""
        real = self.trial_into

        def later(job, **options):
            real(job, **options)
            os.utime(job / "trial-0/exception.txt", (time.time(), time.time() + 60))
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}) as sample, mock.patch.object(agents.time, "sleep"), mock.patch.object(self, "trial_into", later):
            def enter(watch):
                sample.return_value = {"pressure_level": 4}
                return watch
            with mock.patch.object(agents.TrafficWatch, "__enter__", enter):
                _ran, (report,) = self.whole_runs(agent_request(self.work), [{"error": "RuntimeError", "result": False}], 1, polls=[None, None])
        self.assertEqual((report["trials"], [row["ending"] for row in report["set_aside"]]), ([], ["interrupted:memory_pressure_critical"]))

    def test_a_log_that_becomes_unreadable_stops_a_try_and_loses_no_row(self):
        request, real = agent_request(self.work), self.trial_into
        log = self.work / "out/private/server.log"

        def trial(job, **options):
            real(job, **options)
            if options:
                log.chmod(0)
            else:
                self.generate(request, 5)
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), mock.patch.object(agents.time, "sleep"), mock.patch.object(self, "trial_into", trial):
            _ran, (first,) = self.whole_runs(request, [{"result": False}], 1, polls=[None, None])
            self.assertEqual((first["stopped_by"], [row["ending"] for row in first["set_aside"]], first["summary"]["interrupted_tries"]),
                             ("server_log_could_not_be_read", ["interrupted:server_log_could_not_be_read"], 1))
            log.chmod(0o600)
            _ran, (last,) = self.whole_runs(request, [], 1, resumed=True)
        self.assertEqual((last["state"], last["attempts"], last["summary"]["interrupted_tries"], len(last["set_aside"])), ("complete", 2, 1, 1))

    def test_a_shutdown_that_reaches_every_process_is_not_taken_for_harbors_end(self):
        """The program that holds Harbor died of the signal at once, while Harbor was still writing down what it had."""
        ready = self.work / "ready"
        harbor = "import os,signal,sys,time\ndef end(*a):\n  time.sleep(0.5); sys.exit(3)\nsignal.signal(signal.SIGTERM,end)\nopen(sys.argv[1]+'.x','w').write(str(os.getpid())); os.rename(sys.argv[1]+'.x',sys.argv[1])\nwhile True: time.sleep(0.05)"
        with lane.leashed([sys.executable, "-c", harbor, str(ready)], dict(os.environ), self.work / "log", self.work) as process:
            deadline = time.monotonic() + 20
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            for number in (process.pid, int(ready.read_text())):
                os.kill(number, signal.SIGTERM)
            self.assertEqual(process.wait(20), 3)
        # Harbor was not ready for the signal yet and died of it. That is the stop's doing. Any other end stays its own.
        real = self.trial_into
        for stopped, code, more in ((True, 143, 1), (False, 143, 0), (True, 137, 0)):
            with self.subTest(stopped=stopped, code=code), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)

                def trial(job, stopped=stopped, **options):
                    real(job, **options)
                    if stopped and options:
                        os.kill(os.getpid(), signal.SIGTERM)
                with mock.patch.object(self, "trial_into", trial):
                    _ran, reports = self.whole_runs(self.attached(), [{"result": False}], 1, polls=[code])
                self.assertEqual(([row["ending"] for row in reports[0]["trials"]], [row["ending"] for row in reports[0]["set_aside"]], reports[0]["summary"]["interrupted_tries"]),
                                 ([], ["interrupted:interrupted"], 1) if more else (["no_result"], [], 0))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # Killed outright, it says nothing of Harbor: the try was cut short, and the run stops.
        ran, reports = self.whole_runs(self.attached(), [{"result": False}, {}], 2, polls=[-9])
        self.assertEqual((reports[0]["stopped_by"], reports[0]["trials"], [row["ending"] for row in reports[0]["set_aside"]]), ("harness_failed", [], ["interrupted:harness_failed"]))

    def test_harbors_end_in_the_second_of_a_removal_is_the_removals_doing(self):
        def enter(watch):
            watch.removed_at, watch.reason = time.time(), "traffic_limit"
            return watch
        with mock.patch.object(agents.TrafficWatch, "__enter__", enter):
            _ran, (report,) = self.whole_runs(self.attached(), [{"result": False}], 1)
        self.assertEqual((report["trials"], [row["ending"] for row in report["set_aside"]]), ([], ["interrupted:traffic_limit"]))

    def test_harbors_own_word_that_the_tests_had_begun_is_enough(self):
        """A cancelled try whose traceback shows neither place. Without both nothing says that the agent was done."""
        for result, wanted in (({"verifier": {"started_at": "2026-12-19T10:01:31Z"}}, agents.AFTER_ITS_WORK), ({}, agents.CANCELLED)):
            self.assertEqual(agents._after_a_stop({**result, "exception_info": {"exception_traceback": "no frames"}}, agents.CANCELLED, None, ""), wanted)

    def test_a_shutdown_that_ended_the_agent_before_its_containers_were_removed_cut_it_short(self):
        """Seconds: 0 is the signal, 1 the removal. Harbor 0.30.0 writes each of these traces, the last after a second signal."""
        moment = 1_000_000_000.0
        at = lambda seconds: datetime.fromtimestamp(moment + seconds, timezone.utc).isoformat()  # noqa: E731
        work, torn = "in run\n  in _run\n  in _run_agent_phase\n", "in run\nGeneratorExit\n\nDuring handling\nRuntimeError: Event loop is closed\n"
        for label, done, failed, kind, trace, gone, verifier, wanted in (
                ("torn down by the second signal", 0.2, 1.1, "RuntimeError", torn, False, None, agents.REMOVED), ("a Docker command died of the signal", 0.2, 0.2, "RuntimeError", work, False, None, agents.REMOVED),
                ("the terminal seemed gone", 0.2, 1.1, "RuntimeError", "in run\n", True, None, agents.REMOVED), ("the same without any error", 0.2, None, None, "", True, None, agents.REMOVED),
                ("torn down, and Harbor calls it cancelled", 0.2, 1.1, "CancelledError", torn, False, None, agents.CANCELLED),
                ("an end of its own in that moment", 0.2, 1.1, "RuntimeError", "in run\n  in _run\n", False, None, agents.AFTER_ITS_WORK), ("its deadline in that moment", 0.2, 0.2, "AgentTimeoutError", work, False, None, "out_of_time"),
                ("done before the signal", -0.2, 1.1, "RuntimeError", torn, True, None, agents.AFTER_ITS_WORK), ("its tests had begun", 0.2, 1.1, "RuntimeError", torn, True, {"started_at": at(0.3)}, agents.AFTER_ITS_WORK)):
            result = {"agent_execution": {"finished_at": at(done)}, "verifier": verifier, "exception_info": kind and {"exception_type": kind, "occurred_at": at(failed), "exception_traceback": trace}}
            ending = "finished" if kind is None else "out_of_time" if kind == "AgentTimeoutError" else "error:" + kind
            with self.subTest(label):
                self.assertEqual(agents._after_a_stop(result, ending, moment + 1, trace, moment, gone), wanted)
                if failed is None or failed < 1 or wanted != agents.AFTER_ITS_WORK:  # Harbor can have ended before Runner looked
                    self.assertEqual(agents._after_a_stop(result, ending, None, trace, moment, gone), wanted)
                self.assertNotEqual(agents._after_a_stop(result, ending, moment + 1, trace, None, gone), agents.REMOVED, "without a signal nothing shows it")
        for label, words, signalled, removed, wanted in (("a Docker command", work + "RuntimeError: x", 0, 1, None), ("before Runner looked", work + "RuntimeError: x", 0, None, None), ("before the signal", work + "RuntimeError: x", 0.7, 1, {"agent_started": True}),
                                                         ("the signal after the removal", work + "RuntimeError: x", 9, 0, None), ("a deadline", work + "harbor.trial.errors.AgentTimeoutError: x", 0, 1, {"agent_started": True, "agent_out_of_time": True})):
            with self.subTest(label, result="not written"), tempfile.TemporaryDirectory() as folder:
                run = Path(folder)
                (run / "exception.txt").write_text(words + "\n")
                os.utime(run / "exception.txt", (moment, moment + 0.5))
                self.assertEqual(agents._went_on(run, agents._entries(run), None if removed is None else moment + removed, moment + signalled), wanted)

    def test_the_time_of_a_signal_reaches_the_judgment_of_a_try(self):
        """Both when Harbor is still there as Runner looks, and when it had ended by then. And again after a kill. Ctrl-C
        reaches Runner alone, so what the agent did before the removal is its own, and it gets no second answer."""
        real = self.trial_into
        for number, polls in ((signal.SIGTERM, (None, None)), (signal.SIGTERM, (None, 1)), (signal.SIGINT, (None, None))):
            for killed in (False, True):
                with self.subTest(number=number, polls=polls, killed=killed), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)

                    def trial(job, real=real, number=number, **options):
                        if options:
                            os.kill(os.getpid(), number)
                            time.sleep(0.01)
                        real(job, **options)
                        if options:  # a second one does not move the time
                            time.sleep(0.01)
                            os.kill(os.getpid(), number)
                    reads = mock.patch.object(agents, "read_trial", side_effect=SystemExit) if killed else contextlib.nullcontext()
                    with mock.patch.object(self, "trial_into", trial):
                        with reads, self.assertRaises(SystemExit) if killed else contextlib.nullcontext():
                            _ran, (report,) = self.whole_runs(self.attached(), [{"error": "RuntimeError", "rewards": None, "done": 0}], 1, polls=list(polls))
                        if killed:
                            _ran, (report,) = self.whole_runs(self.attached(), [], 1, resumed=True)  # nobody knows an attached server's tokens now, so nothing runs
                    shown = [[row["ending"] for row in report[part]] for part in ("set_aside", "trials")]
                    cut = [["interrupted:killed" if killed else "interrupted:interrupted"], []], 1, 0
                    self.assertEqual((shown, report["summary"]["interrupted_tries"], report["summary"]["tries_used_up"]), cut if number == signal.SIGTERM else ([[], ["error:RuntimeError"]], 0, 1))

    def begun(self, requests):
        """What llama-server b13368 logs as it begins each request, before the first word."""
        with (self.work / "out/private/server.log").open("a") as handle:
            handle.write("0.01.070.919 I slot launch_slot_: id  0 | task 7 | processing task, is_child = 0\n" * requests)

    def logged(self, tries, endings, request=None, times=1, **options):
        """Managed runs. For each try: how many requests the server begins, and how many tokens each finished reply has."""
        request, real, tries = request or agent_request(self.work), self.trial_into, iter(tries)

        def trial(job, **ending):
            requests, replies = next(tries)
            self.begun(requests)
            for tokens in replies:
                self.generate(request, tokens)
            real(job, **ending)
        with mock.patch.object(self, "trial_into", trial), mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
            return self.whole_runs(request, endings, times, **options)

    def test_a_model_that_was_never_asked_failed_no_task(self):
        """Terminus 2 can hang in the container before its first request: before it counts a turn, or just after."""
        hung = {"error": "AgentTimeoutError", "rewards": {"reward": 0}, **SILENT}
        for turns in (None, 0, 1):
            with self.subTest(turns=turns), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = dict(agent_request(self.work), trials=2)
                ran, reports = self.logged([(1, [5]), (0, []), (1, [5])], [{}, {**hung, "turns": turns}, {}], request, times=2)
                row = reports[0]["trials"][1]
                self.assertEqual((row["status"], row["ending"], row["never_asked"], row["agent_out_of_time"]), ("ungraded", "out_of_time", True, True))
                self.assertEqual((len(ran), reports[1]["state"], reports[1]["summary"]["run_again"]), (3, "complete", 1))
        # WD-319: the agent counted no turn, and the server's log shows a request. One of the two is wrong, so there is no second
        # answer. It is no failed task either, as Harbor's own record says that nothing was asked.
        for turns in (None, 0):
            for reward in (None, {"reward": 0}, {"reward": 1}):
                with self.subTest(contradicted=turns, reward=reward), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    ran, reports = self.logged([(1, [5]), (1, []), (1, [5])], [{}, {**hung, "turns": turns, "rewards": reward}, {}], dict(agent_request(self.work), trials=2), times=2)
                    row = reports[1]["trials"][1]
                    self.assertEqual((len(ran), row["status"], row["ending"], row.get("never_asked"), row["replies_without_an_end"]), (2, "ungraded", "out_of_time", None, 1))
                    self.assertEqual((reports[1]["state"], reports[1]["summary"]["passed"], reports[1]["summary"]["tries_used_up"]), ("incomplete", None, 1))
        for turns, again in ((0, 2), (1, 3)):  # the same without a deadline. An error after a turn that was asked gets its one more try
            with self.subTest(failed=turns), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, _reports = self.logged([(1, [5]), (1, []), (1, [5])], [{}, {**SILENT, "error": "VerifierTimeoutError", "rewards": None, "turns": turns}, {}], dict(agent_request(self.work), trials=2), times=2)
                self.assertEqual(len(ran), again)
        # The server had begun a request: then the deadline was the model's. If its log cannot tell, there is no grade and no second answer.
        for tries, state in (([(1, [5]), (1, [])], "complete"), ([(0, [5]), (0, [])], "incomplete")):
            with self.subTest(tries=tries), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                ran, reports = self.logged(tries, [{}, {**hung, "turns": 1}], dict(agent_request(self.work), trials=2), times=2)
                row = reports[1]["trials"][1]
                self.assertEqual((len(ran), reports[1]["state"], reports[1]["summary"]["passed"]), (2, state, 1 if state == "complete" else None))
                self.assertEqual((row["status"], row["passed"], row["ending"], row["agent_out_of_time"], "never_asked" in row),
                                 ("graded" if state == "complete" else "ungraded", False if state == "complete" else None, "out_of_time", True, False))
        # The first task of a run: no request is in the log yet, but the server's start shows that it would be.
        for ready, asked, status, runs in ((True, 0, "ungraded", 2), (True, 1, "graded", 1), (False, 0, "ungraded", 1), (False, 1, "graded", 1)):
            for killed in (None, "after it ended"):
                with self.subTest(ready=ready, asked=asked, killed=killed), tempfile.TemporaryDirectory() as folder, \
                        mock.patch.object(self, "server_start", "0.00.362.968 I slot   load_model: id  0 | task -1 | new slot, n_ctx = 8192\n" if ready else ""):
                    self.work = Path(folder)
                    with contextlib.suppress(SystemExit):
                        self.logged([(asked, [])], [{**hung, "turns": 1}], killed=killed)
                    ran, reports = self.logged([(1, [5])], [{}], resumed=True)
                    # A grade that is first read after a kill has no proof beside it. It is kept, and nothing runs again.
                    unproven = bool(killed and asked)
                    self.assertEqual((1 + len(ran), reports[0]["state"]), (runs, "complete" if runs == 2 or status == "graded" and not unproven else "incomplete"))
                    row = reports[0]["set_aside" if runs == 2 or unproven else "trials"][0]
                    self.assertEqual((row["status"], row.get("requests_begun")), (status, 0 if ready and not asked else None))
        self.assertFalse(agents.never_answered({"agent_out_of_time": True, "never_asked": True, "turns": 1, "server_output_tokens": 0}), "a turn, and no log that explains it")

    def test_each_request_without_an_end_in_the_log_is_charged(self):
        """After an error of the server Terminus 2 asks again by itself, and its try can still end well."""
        for tries, options, charged in (((1, [5]), {}, 0), ((3, [5]), {}, 1024), ((0, [5]), {}, 0), ((3, [5]), {"error": "AgentTimeoutError"}, 1024), ((1, [5]), {"error": "AgentTimeoutError"}, 512)):
            with self.subTest(tries=tries, options=options), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                _ran, (report,) = self.logged([tries], [options])
                self.assertEqual(report["summary"]["unlogged_tokens_at_most"], charged)
                self.assertEqual((report["trials"][0].get("replies_without_an_end", 0), report["summary"]["output_tokens"]), (max(0, tries[0] - 1), 5 if not charged else None))
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            with self.assertRaises(SystemExit):
                self.logged([(4, [5])], [{"error": "CancelledError", "rewards": None}], killed="after it ended")
            _ran, (report,) = self.logged([(1, [5])], [{}], resumed=True)
            self.assertEqual((report["state"], report["summary"]["unlogged_tokens_at_most"]), ("complete", 1536))

    def test_a_prompt_that_the_server_refused_is_no_lost_reply(self):
        """A long task outgrows the context, and Terminus 2 then shortens its history. That is ordinary and costs no token."""
        refused = "slot launch_slot_: id  0 | task 8 | processing task, is_child = 0\n0.01.070.938 E srv    send_error: task id = 8, error: request (40000 tokens) exceeds the available context size (32768 tokens), try increasing it\n"
        real = self.begun

        def begun(count):
            real(count)
            with open(self.work / "out/private/server.log", "a") as log:
                log.write(refused)
        with mock.patch.object(self, "begun", begun):
            _ran, (report,) = self.logged([(1, [5])], [{}])
        self.assertNotIn("replies_without_an_end", report["trials"][0])
        self.assertEqual((report["state"], report["summary"]["output_tokens"], report["summary"]["unlogged_tokens_at_most"], report["summary"]["token_limit_kept"]), ("complete", 5, 0, True))
        # It was a request all the same, so nobody can say that the model was never asked.
        log = self.work / "log"
        log.write_text(refused)
        self.assertEqual(agents.log_requests(log, 0), {"begun": 1, "finished": 1})
        saved = Path(__file__).with_name("llama_server_b13368_one_reply.txt")
        self.assertEqual((agents.log_requests(saved, 0), agents.log_requests(saved, saved.stat().st_size)), ({"begun": 1, "finished": 1}, {"begun": 0, "finished": 0}), "a real server's log")

    def test_a_success_that_the_tests_do_not_bear_out_is_no_grade_and_no_second_try(self):
        """WD-321. What Harbor wrote stays, the cost stays, and the task is not done again, also after a kill and after a deadline."""
        for ending in ({}, {"error": "AgentTimeoutError"}):
            for killed in (None, "after it ended"):
                with self.subTest(ending=ending, killed=killed), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    with contextlib.suppress(SystemExit):
                        self.logged([(1, [5])], [{**ending, "tests": 0}], killed=killed)
                    ran, (report,) = self.logged([(1, [5])], [{}], resumed=True)
                    (row,) = report["trials"]
                    self.assertEqual((len(ran), report["state"], report["summary"]["graded"], report["summary"]["passed"], report["summary"]["tries_used_up"]), (0, "incomplete", 0, None, 1))
                    self.assertEqual((row["status"], row["passed"], row["ending"], row["harbor_wrote"], row["test_counts"] == row["test_rows"] and row["test_counts"], row["agent_out_of_time"], row["server_output_tokens"]),
                                     ("ungraded", None, agents.NO_PASS_SHOWN, 1, listed(0), bool(ending), 5))
        self.assertFalse(agents.may_run_again({"status": "ungraded", "ending": agents.NO_PASS_SHOWN, "agent_started": False, "server_output_tokens": 0, "task": "t", "trial": 0}, []))

    def test_replies_lost_in_a_log_that_could_not_be_read_are_charged_once_it_can(self):
        """The same try with a log that is readable all along, and with one that is not when the try ends, gives the same last report."""
        log, real = lambda: self.work / "out/private/server.log", self.trial_into
        cut = {"rewards": None, **SILENT}
        cases = {"no turn beside a request": ([(1, [])], [{**cut, "error": "VerifierTimeoutError", "turns": 0}], 10000, None, (1, 0, 1, 512)),
                 "no turn before the deadline": ([(1, [])], [{**cut, "error": "AgentTimeoutError", "rewards": {"reward": 0}, "turns": 0}], 10000, None, (1, 0, 1, 512)),
                 "four lost, the limit used up": ([(4, [])], [{**cut, "error": "APIConnectionError", "turns": 1}], 1500, None, (1, 0, 4, 2048)),
                 "finished without a reward": ([(3, [5])], [{"rewards": None, "turns": 1}], 10000, None, (1, 5, 2, 1024)),
                 "stopped": ([(4, [5])], [{"result": False}], 1500, [None, None], (1, 5, 3, 1536)),
                 "nothing lost": ([(1, [5])], [{"rewards": None, "turns": 1}], 10000, None, (1, 5, None, 0))}
        for name, (tries, endings, limit, polls, wanted) in cases.items():
            for locked in (False, True):
                with self.subTest(name, locked=locked), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    request = agent_request(self.work, limits={"total_output_tokens": limit})

                    def trial(job, **ending):
                        real(job, **ending)
                        if locked:  # noqa: B023
                            log().chmod(0)
                    if polls and not locked:  # something else stops the try whose log can be read
                        polls = [None, -9]
                    with mock.patch.object(agents.time, "sleep"), mock.patch.object(self, "trial_into", trial):
                        ran, (first,) = self.logged(tries, list(endings), request, polls=polls and list(polls))
                    self.assertEqual(first["stopped_by"] == "server_log_could_not_be_read", locked)
                    self.assertIsNot(first["summary"]["token_limit_kept"], locked)
                    log().chmod(0o600)
                    again, (report,) = self.logged([(1, [5])], [{}], request, resumed=True)
                    (row,) = [row for row in [*report["set_aside"], *report["trials"]] if row["ending"] != "finished" or row["status"] != "graded"]
                    self.assertNotIn("server_output_tokens_at_least", row)
                    self.assertNotIn("unread_try", lane._load(self.work / "out/run.json"))
                    self.assertEqual((len(ran), row["server_output_tokens"], row.get("replies_without_an_end"), report["summary"]["unlogged_tokens_at_most"]), wanted)
                    self.assertNotIn("never_asked", row)
                    self.assertEqual((len(again), report["summary"]["passed"]), (0, None), "no second answer")
                    self.assertIs(report["summary"]["token_limit_kept"], None if limit == 1500 else True)

    def test_a_charge_waits_for_the_log_and_is_made_once(self):
        request, record = agent_request(self.work), {"output_tokens": 5, "unlogged_tokens": 512, "last_try": ["trials", 0], "trials": [{"never_asked": True}], "set_aside": [],
                                                     "unread_try": {"log_offset": 0, "charged": 1, "longest_reply": 512}}
        panel, log = agents._as_panel(request), self.work / "out/private/server.log"
        log.parent.mkdir(parents=True)
        self.assertEqual((agents.settle_requests(record, log, panel), record["unlogged_tokens"]), ("server_log_could_not_be_read", 512))
        self.begun(3)
        self.assertEqual([(agents.settle_requests(record, log, panel), record["unlogged_tokens"], record["trials"]) for _ in range(2)], [(None, 512 * 3, [{"replies_without_an_end": 3}])] * 2)
        # A log that writes no beginnings says nothing of them, and holds nothing up.
        log.unlink()
        self.generate(request, 5)
        record.update(trials=[{"never_asked": True}], unread_try={"log_offset": 0, "charged": 1, "longest_reply": 512})
        self.assertEqual((agents.settle_requests(record, log, panel), record["unlogged_tokens"], record["trials"], "unread_try" in record), (None, 512 * 3, [{"never_asked": True}], False))
        # The sampler that the log shows is known only now, too.
        with mock.patch.object(lane, "sampler", return_value=dict(lane.sampler(panel), temperature=1.5)):
            self.generate(request, 5)
        record.update(trials=[{}], unread_try={"log_offset": 0, "charged": 0, "longest_reply": 512})
        self.assertEqual((agents.settle_requests(record, log, panel), record["trials"]), (None, [{"another_sampler": "server_used_another_sampler"}]))
        record["unread_try"] = {"log_offset": log.stat().st_size + 1, "charged": 1, "longest_reply": 512}
        self.assertEqual((agents.settle_requests(record, log, panel), record["tokens_unknown"], "unread_try" in record), ("output_tokens_unknown", True, True), "a log that shrank")

    def test_no_total_is_given_while_the_requests_of_a_try_are_unread(self):
        """WD-327. Its tokens can be read, and its requests cannot."""
        read = agents._read_requests
        request = dict(agent_request(self.work, limits={"total_output_tokens": 1500}), trials=2)
        with mock.patch.object(agents, "_read_requests", side_effect=lambda log, start: read(log, start) if not start else (_ for _ in ()).throw(OSError(5, "read"))):
            ran, (first,) = self.logged([(1, [5]), (5, [5])], [{}, {}], request)
        names = ("output_tokens", "unlogged_tokens_at_most", "token_limit_kept")
        self.assertEqual((len(ran), first["state"], first["stopped_by"], [first["summary"][name] for name in names]), (2, "incomplete", "server_log_could_not_be_read", [None] * 3))
        again, (last,) = self.logged([(1, [5])], [{}], request, resumed=True)
        self.assertEqual((len(again), [last["summary"][name] for name in names]), (0, [None, 2048, None]))

    def test_one_failed_read_of_the_log_gives_no_second_answer(self):
        """The agent counted no turn before its deadline, and the log shows a request. Each read of the requests fails once."""
        read, hung = agents._read_requests, {**SILENT, "error": "AgentTimeoutError", "rewards": {"reward": 0}, "turns": 0}
        for killed in (False, "after it ended"):
            for failing in (None, 0, 1):
                with self.subTest(killed=killed, failing=failing), tempfile.TemporaryDirectory() as folder:
                    self.work, calls = Path(folder), []

                    def once(log, start):
                        calls.append(start)
                        if len(calls) - 1 == failing:  # noqa: B023
                            raise OSError(5, "read")
                        return read(log, start)
                    if killed:
                        with self.assertRaises(SystemExit):
                            self.logged([(1, [])], [hung], killed=killed)
                    with mock.patch.object(agents, "_read_requests", side_effect=once):
                        ran, _reports = self.logged([(1, [])], [hung], resumed=bool(killed))
                    again, (last,) = self.logged([(1, [5])], [{}], resumed=True)
                    (row,) = last["trials"]
                    self.assertEqual((len(ran) + len(again), last["state"], row["status"], row["replies_without_an_end"], "never_asked" in row), (int(not killed), "incomplete", "ungraded", 1, False))
                    self.assertEqual(last["summary"]["unlogged_tokens_at_most"], 512)

    def test_a_log_that_lost_lines_does_not_show_that_nothing_was_asked(self):
        """After a power loss `run.json` can hold a count that the log no longer shows."""
        for cut in (0, 1):  # back to the start of the try, and one byte further
            with self.subTest(cut=cut), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                self.server_start = "0.00.362.968 I slot   load_model: id  0 | task -1 | new slot, n_ctx = 8192\n"
                self.addCleanup(self.__dict__.pop, "server_start", None)
                with self.assertRaises(SystemExit):
                    self.logged([(1, [5])], [{**SILENT, "error": "AgentTimeoutError", "rewards": {"reward": 0}, "turns": 1}], killed="after it ended")
                path, log = self.work / "out/run.json", self.work / "out/private/server.log"
                record = lane._load(path)
                offset = record["trying"]["log_offset"]
                path.write_text(json.dumps(dict(record, output_tokens=5)))
                os.truncate(log, offset - cut)
                ran, (report,) = self.logged([(1, [5])], [{}], resumed=True)
                (row,) = report["set_aside"]
                self.assertEqual((len(ran), report["stopped_by"], row["status"], row["unproven"], "never_asked" in row, row["server_output_tokens_at_least"]), (0, "output_tokens_unknown", "graded", "a_graded_try_was_not_proven", False, 5))
                self.assertIsNone(report["summary"]["token_limit_kept"])

    def test_a_log_that_lost_lines_proves_nothing_where_no_count_shows_the_loss(self):
        """The log is shorter than at the try's start, and no reply was counted yet."""
        hung = {**SILENT, "error": "AgentTimeoutError", "rewards": {"reward": 0}, "turns": 1}
        self.server_start = "0.00.362.968 I slot   load_model: id  0 | task -1 | new slot, n_ctx = 8192\n"
        self.addCleanup(self.__dict__.pop, "server_start", None)
        with self.assertRaises(SystemExit):
            self.logged([(1, [])], [hung], killed="after it ended")
        os.truncate(self.work / "out/private/server.log", lane._load(self.work / "out/run.json")["trying"]["log_offset"] - 1)
        ran, (report,) = self.logged([(1, [5])], [{}], resumed=True)
        (row,) = report["trials"]
        self.assertEqual((len(ran), report["state"], report["stopped_by"], row["status"], "never_asked" in row), (0, "incomplete", "output_tokens_unknown", "ungraded", False))
        self.assertEqual((row["server_output_tokens"], row["server_output_tokens_at_least"]), (None, 0), "no exact count from a log that lost lines")
        self.assertEqual([report["summary"][name] for name in ("output_tokens", "unlogged_tokens_at_most", "token_limit_kept")], [None, None, None])

    def test_a_log_whose_earlier_lines_are_gone_does_not_show_that_nothing_was_asked(self):
        """A power loss can leave a block of zeros. The first try's reply is gone, and the second try's part shows no request."""
        real, hung = agents.read_trial, {**SILENT, "error": "AgentTimeoutError", "rewards": {"reward": 0}, "turns": 1}
        request = dict(agent_request(self.work), trials=2)
        self.server_start = "0.00.362.968 I slot   load_model: id  0 | task -1 | new slot, n_ctx = 8192\n"
        self.addCleanup(self.__dict__.pop, "server_start", None)
        with mock.patch.object(agents, "read_trial", side_effect=lambda job, *args: real(job, *args) if "-0/" in str(job) else sys.exit(1)), self.assertRaises(SystemExit):
            self.logged([(1, [5]), (0, [])], [{}, hung], request)
        path, log = self.work / "out/run.json", self.work / "out/private/server.log"
        record, whole = lane._load(path), log.read_bytes()
        # The count of tokens in this try is unknown, as in a checkpoint of an older Runner, so only the log could tell.
        path.write_text(json.dumps(dict(record, trying={key: value for key, value in record["trying"].items() if key != "output_tokens"})))
        start = record["trying"]["log_offset"]
        log.write_bytes(self.server_start.encode() + bytes(start - len(self.server_start)) + whole[start:])
        ran, (report,) = self.logged([(1, [5])], [{}], request, resumed=True)
        self.assertEqual((len(ran), report["state"], report["stopped_by"], ["never_asked" in row for row in report["trials"]]), (0, "incomplete", "output_tokens_unknown", [False, False]))

    def test_a_kill_keeps_what_harbor_had_counted(self):
        """Harbor gets some seconds after a kill of Runner. It then writes the agent's own counts, as after a stop."""
        counted = {"error": "CancelledError", "rewards": None, "turns": 9, "tokens": 70, "read": 900}
        for attached, kept in ((True, False), (False, None)):
            with self.subTest(attached=attached), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = self.attached(total_output_tokens=50) if attached else agent_request(self.work)
                with self.assertRaises(SystemExit):
                    self.logged([(1, [] if attached else [60])], [counted], request, killed="after it ended")
                ran, (report,) = self.logged([(1, [5])], [{}], request, resumed=True)
                (row,) = report["set_aside"]
                self.assertEqual((row["ending"], row["turns_at_least"], row["input_tokens_at_least"], row["output_tokens_at_least"]), ("interrupted:killed", 9, 900, 70))
                self.assertEqual((len(ran), report["summary"]["token_limit_kept"]), (0 if attached else 1, kept))

    def test_a_kill_while_a_stop_is_carried_out_leaves_no_exact_time(self):
        for removed, unread, seconds in ((None, False, 0.0), (1.0, False, None), (1.0, True, 0.0)):  # an unread try had ended before, with its time on record
            with self.subTest(removed=removed, unread=unread), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                with self.assertRaises(SystemExit):
                    self.logged([(1, [5])], [{}], killed=True)
                path = self.work / "out/run.json"
                record = lane._load(path)
                record["trying"].update({"removed_at": removed} if removed else {}, **({"unread": True} if unread else {}))
                path.write_text(json.dumps(record))
                _ran, (report,) = self.logged([(1, [5])], [{}], resumed=True)
                self.assertEqual((report["state"], report["set_aside"][0]["agent_seconds"]), ("complete", seconds))
                self.assertIs(report["summary"]["time_per_task"]["total_seconds"] is None, seconds is None)

    def test_a_kill_before_the_agent_began_counts_as_a_stop_then_does(self):
        """Harbor's own result says that no agent had started. So nothing was asked, whoever stopped it."""
        cut = {"error": "CancelledError", "rewards": None, "agent": False, "tests": None}
        for attached in (True, False):
            with self.subTest(attached=attached), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = self.attached() if attached else agent_request(self.work)
                with self.assertRaises(SystemExit):
                    self.logged([(0, [])], [cut], request, killed="after it ended")
                ran, (report,) = self.logged([(1, [] if attached else [5])], [{}], request, resumed=True)
                summary, (row,) = report["summary"], report["set_aside"]
                self.assertEqual((len(ran), report["state"], row["ending"], row["agent_started"]), (1, "complete", "interrupted:killed", False))
                self.assertEqual((summary["cut_short_after_replies"], summary["turns"], summary["output_tokens"]), (0, 3, None if attached else 5))
                self.assertEqual(summary["unlogged_tokens_at_most"], None if attached else 0)

    def test_a_refused_start_leaves_the_docker_of_the_tries_on_record(self):
        x86, arm = ({"architecture": name, "emulated": name == "aarch64"} for name in ("x86_64", "aarch64"))
        for docker, tries, stopped in ((x86, 1, None), (arm, 0, "machine_changed_since_the_earlier_attempt")):
            with self.subTest(docker=docker):
                ran, (report,) = self.logged([(1, [])] * tries, [{"error": "x", "rewards": None, **SILENT}] * tries, resumed=not tries, docker=docker)
                self.assertEqual((len(ran), report["state"], report["stopped_by"], report["docker"]), (tries, "incomplete", stopped, x86))
                self.assertEqual((report["protocol"]["machine"]["docker_architecture"], report["protocol"]["machine"]["docker_emulated"]), ("x86_64", False))

    def test_nobody_knows_what_an_attached_server_wrote_beyond_the_agents_count(self):
        for ending, wanted in (({}, None), ({"error": "AgentTimeoutError"}, None), (NOT_STARTED, 0)):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                _ran, (report,) = self.whole_runs(self.attached(), [ending], 1)
                self.assertEqual(report["summary"]["unlogged_tokens_at_most"], wanted)

    def test_a_harbor_that_broke_off_leaves_no_count_of_unreadable_replies(self):
        for agent, wanted in ((True, None), (False, None)):
            with self.subTest(agent=agent), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                _ran, (report,) = self.logged([(1, [60])], [{"result": False, "agent": agent}])
                (row,) = report["trials"]
                self.assertEqual((row["ending"], row["unreadable_replies"], report["summary"]["unreadable_replies"]), ("no_result", wanted, wanted))

    def test_another_sampler_shows_also_where_no_reply_ended(self):
        """llama-server names the sampler as a reply begins."""
        late = {"error": "AgentTimeoutError", "rewards": {"reward": 0}, **SILENT, "turns": 1}
        for temperature, stopped, seen in ((None, None, True), (0.8, "server_used_another_sampler", False)):
            with self.subTest(temperature=temperature), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request, real, tries = dict(agent_request(self.work), trials=2), self.trial_into, iter((True, False))

                def trial(job, request=request, real=real, tries=tries, asked=lane.sampler(agents._as_panel(request)), temperature=temperature, **ending):
                    first, log = next(tries), self.work / "out/private/server.log"
                    before = log.read_text()
                    self.begun(1)
                    with mock.patch.object(lane, "sampler", return_value=asked if first or temperature is None else dict(asked, temperature=temperature)):
                        self.generate(request, 5)
                    if not first:  # the reply never ended
                        log.write_text(before + log.read_text()[len(before):].partition("slot print_timing")[0])
                    real(job, **ending)
                with mock.patch.object(self, "trial_into", trial), mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
                    _ran, (report,) = self.whole_runs(request, [{}, late], 1)
                self.assertEqual((report["stopped_by"], report["protocol"]["sampler"]["seen_in_the_servers_log"], report["summary"]["rate"]), (stopped, seen, None if stopped else 0.5))

    def test_the_sampler_of_a_try_without_a_grade_is_judged_by_its_own_requests(self):
        """The end of a request from the try before names no sampler. A request that began and never ended names one."""
        for own, marked in ((False, False), (True, True)):
            with self.subTest(own=own), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request, real, tries = dict(agent_request(self.work), trials=2), self.trial_into, iter((True, False))

                def trial(job, request=request, real=real, tries=tries, own=own, **ending):
                    log, asked = self.work / "out/private/server.log", lane.sampler(agents._as_panel(request))
                    if next(tries) or own:  # the reply begins and does not end
                        before = log.read_text()
                        self.begun(1)
                        with mock.patch.object(lane, "sampler", return_value=dict(asked, temperature=0.8) if before.count("sampler chain") else asked):
                            self.generate(request, 5)
                        log.write_text(before + log.read_text()[len(before):].partition("slot print_timing")[0])
                    else:
                        with log.open("a") as more:
                            more.write("slot print_timing: id  0 | task 7 | eval time = 1.0 ms / 5 tokens\n")
                    real(job, **ending)
                late, broken = {"error": "AgentTimeoutError", "rewards": {"reward": 0}, **SILENT}, {"error": "x", "rewards": None, **SILENT}
                with mock.patch.object(self, "trial_into", trial), mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
                    _ran, (report,) = self.whole_runs(request, [late, broken], 1)
                self.assertEqual((report["trials"][1]["status"], report["trials"][1].get("another_sampler")), ("ungraded", "server_used_another_sampler" if marked else None))
                self.assertIs(report["protocol"]["sampler"]["seen_in_the_servers_log"], False if marked else None)

    def test_a_report_says_whether_the_attached_server_lists_the_named_model(self):
        for listed, wanted in (([{"id": "m"}], True), ([{"id": "small"}], False), ([], False), (None, None), ("x", None)):
            with self.subTest(listed=listed), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                with mock.patch.object(lane, "_http_json", return_value={"data": listed}):
                    _ran, (report,) = self.whole_runs(self.attached(), [{}], 1)
                self.assertEqual((report["reported_server"]["lists_the_named_model"], report["protocol"]["model"]["listed_by_the_server"]), (wanted, wanted))
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            _ran, (report,) = self.logged([(1, [5])], [{}])
        self.assertNotIn("lists_the_named_model", report["reported_server"])
        self.assertIsNone(report["protocol"]["model"]["listed_by_the_server"])

    def test_the_conditions_tell_two_machines_and_two_models_apart(self):
        def conditions(machine=None, emulated=False, model="m", trials=1):
            with tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                seen = {**self.IDENTIFIED, "served_model_sha256": model}
                _ran, (report,) = self.whole_runs(dict(self.attached(), trials=trials), [{}] * trials, 1, seen=[seen], machines=machine or {"gpus": ["a, 1"], "architecture": "x86_64"}, docker={"emulated": emulated, "architecture": "x86_64"})
            self.assertEqual(report["state"], "complete")
            return report["protocol"]
        first = conditions()
        self.assertEqual(first, conditions())
        self.assertEqual([conditions(trials=trials)["benchmark"]["trials_per_task"] for trials in (1, 2)], [1, 2])
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            _ran, (report,) = self.logged([(1, [5])], [{}])
        self.assertEqual(report["protocol"]["engine"]["libraries_sha256"], report["identity"]["beside_binary_sha256"])
        self.assertIsNotNone(report["protocol"]["engine"]["libraries_sha256"])
        self.assertEqual(first["machine"], {"system": None, "architecture": "x86_64", "cpus": None, "chip": None, "gpus": ["a, 1"], "visible_gpus": None, "docker_architecture": "x86_64", "docker_emulated": False})
        for change in ({"machine": {"gpus": ["b, 1"], "architecture": "x86_64"}}, {"machine": {"gpus": ["a, 1"], "architecture": "arm64"}}, {"emulated": True}, {"model": "other"}, {"trials": 2}):
            with self.subTest(change=change):
                self.assertNotEqual(first, conditions(**change))

    def test_a_run_goes_on_only_with_the_same_code_of_this_lane(self):
        self.assertEqual(len(set(agents.code_digests())), 5)
        self.logged([(1, [5])], [{**SILENT, "error": "x", "rewards": None}])
        same = agents.code_digests()
        for changed in range(5):
            with self.subTest(changed=changed), mock.patch.object(agents, "code_digests", return_value=[*same[:changed], "0" * 64, *same[changed + 1:]]), self.assertRaisesRegex(lane.HarnessError, "other settings or code"):
                self.logged([], [], resumed=True)

    def test_the_late_end_of_the_try_before_is_no_answer(self):
        """The server finishes the first try's reply when the second one has begun, and the second one never asks."""
        hung = {"rewards": {"reward": 0}, **SILENT, "turns": 1}
        for name, second, killed, ending in (("until its deadline", {**hung, "error": "AgentTimeoutError"}, False, "out_of_time"), ("and ends by itself", hung, False, agents.NO_REPLY),
                                             ("and Runner is killed", {**hung, "error": "AgentTimeoutError"}, True, "out_of_time")):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request, late = dict(agent_request(self.work), trials=2), {**SILENT, "error": "AgentTimeoutError", "rewards": {"reward": 0}, "turns": 2}
                if killed:
                    real = agents.read_trial
                    with mock.patch.object(agents, "read_trial", side_effect=lambda job, *args: real(job, *args) if "-0/" in str(job) else sys.exit(1)), self.assertRaises(SystemExit):  # noqa: B023
                        self.logged([(1, []), (0, [5])], [late, second], request)
                else:
                    self.logged([(1, []), (0, [5])], [late, second], request)
                ran, (report,) = self.logged([(1, [5])], [{}], request, resumed=True)
                row = report["trials"][1]
                self.assertEqual((len(ran), row["status"], row["ending"], row["passed"], row["server_output_tokens"]), (0, "ungraded", ending, None, 5))
                self.assertEqual((report["state"], report["summary"]["graded"]), ("incomplete", 1))

    def test_a_log_that_cannot_tell_says_nothing_of_requests(self):
        log = self.work / "log"
        self.assertIsNone(agents.log_requests(log, 0), "no log")
        def line(number, text="processing task, is_child = 0", name="launch_slot_"):
            return "0.01.070.921 I slot %12s: id  0 | task %d | %s\n" % (name, number, text)

        def ended(number):
            return line(number, "prompt eval time =      68.03 ms /    15 tokens", "print_timing") + line(number, "       eval time =     121.52 ms /    12 tokens", "print_timing")

        def refused(number):
            return "0.01.070.938 E srv    send_error: task id = %d, error: request (40000 tokens) exceeds the available context size (32768 tokens), try increasing it\n" % number
        one, end = line(7), ended(7)
        ready = "0.00.362.968 I slot   load_model: id  0 | task -1 | new slot, n_ctx = 8192\n"
        self.assertIn(ready, Path(__file__).with_name("llama_server_b13368_kv_cache.txt").read_text(), "a real server's log")
        for before, after, wanted in ((one, "", (0, 0)), ("", "", None), ("", one, (1, 0)), (end, end, None), (one, one + one + end, (2, 1)), (ready, "", (0, 0)), (ready + one + end, "", (0, 0)),
                                      (one, end, (0, 0)),  # the late end of an earlier request
                                      (ready, end, (1, 0)), (ready, one + end + end, (2, 1)), (one + ready, end, (1, 0)),  # an end without a beginning: lines are missing
                                      # WD-324: a refusal ends its own request and no other
                                      ("", one + end + line(8), (2, 1)), ("", one + end + line(8) + refused(8), (2, 2)), ("", one + end + line(8) + refused(9), (3, 1)),
                                      ("", one + end + line(8) + refused(7), (3, 1)), ("", one + end + refused(8) + line(8), (3, 1)),
                                      ("", one + end + line(8) + refused(8) + line(9) + refused(8), (4, 2)), ("", one + end + line(8) + ended(9), (3, 1)),
                                      ("", one + line(8) + ended(8) + end, (2, 2)), (line(8), one + end + refused(8), (1, 1))):
            log.write_text(before + after)
            self.assertEqual(agents.log_requests(log, len(before)), wanted and dict(zip(("begun", "finished"), wanted)), (before, after))
        self.assertIsNone(agents.log_requests(log, log.stat().st_size + 1), "a log that shrank")
        self.assertIsNone(agents.log_requests(log, None), "a try of an older Runner")

    def test_another_sampler_belongs_to_the_try_that_used_it(self):
        """It took the grade of a clean later try, and beside a clean earlier one the run said that the log had shown the right one."""
        lost = {"error": "NonZeroAgentExitCodeError", "rewards": None}
        for first_is_clean in (True, False):
            with self.subTest(first_is_clean=first_is_clean), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request, real, tries = dict(agent_request(self.work), trials=2), self.trial_into, iter((first_is_clean, not first_is_clean))

                def trial(job, request=request, real=real, tries=tries, asked=lane.sampler(agents._as_panel(request)), **ending):
                    with mock.patch.object(lane, "sampler", return_value=dict(asked, temperature=asked["temperature"] if next(tries) else 1.5)):
                        self.generate(request, 5)
                    real(job, **ending)
                with mock.patch.object(self, "trial_into", trial), mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
                    ran, (report,) = self.whole_runs(request, [{}, lost] if first_is_clean else [lost, {}], 1)
                self.assertEqual((len(ran), report["set_aside"], sorted(row["status"] for row in report["trials"])), (2, [], ["graded", "ungraded"]))
                self.assertEqual([row.get("another_sampler") for row in report["trials"] if row["status"] == "ungraded"], ["server_used_another_sampler"])
                self.assertIs(report["protocol"]["sampler"]["seen_in_the_servers_log"], False)

    def test_what_an_agent_received_beyond_the_log_counts_against_the_limit(self):
        """A stopped try had received 9 tokens, and the log shows none of them."""
        # WD-320: 9 received and 512 that can be missing. At 521 nothing is left, so no task starts. From 522 on one starts.
        for limit, started, wanted in ((512, 0, ("incomplete", "output_token_limit", None, None)), (513, 0, ("incomplete", "output_token_limit", None, None)), (521, 0, ("incomplete", "output_token_limit", None, None)),
                                       (522, 1, ("incomplete", "output_token_limit", None, None)), (525, 1, ("incomplete", "output_token_limit", None, None)), (526, 1, ("complete", None, 1, None)),
                                       (100000, 1, ("complete", None, 1, None))):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as folder, mock.patch.object(agents.time, "sleep"):
                self.work = Path(folder)
                request = agent_request(self.work, limits={"total_output_tokens": limit})
                with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}) as sample:
                    def enter(watch, sample=sample):
                        sample.return_value = {"pressure_level": 4}
                        return watch
                    with mock.patch.object(agents.TrafficWatch, "__enter__", enter):
                        self.whole_runs(request, [{"error": "CancelledError", "rewards": None, "tokens": 9}], 1, polls=[None, 0])
                ran, (report,) = self.answered([{}], 5, resumed=True, request=request)
                self.assertEqual((report["state"], report["stopped_by"], report["summary"]["passed"], report["summary"]["token_limit_kept"]), wanted)
                self.assertEqual((len(ran), report["summary"]["unlogged_tokens_at_most"]), (started, 512))

    def test_the_least_that_a_run_spent(self):
        log_misses, log_has_more, attached = {"server_output_tokens": 2, "output_tokens": 9}, {"server_output_tokens": 8, "output_tokens": 3}, {"server_output_tokens": None, "output_tokens": 7}
        for total, rows, least in ((0, [], 0), (None, [], 0), (10, [log_misses, log_has_more], 17), (12, [log_misses, log_has_more], 19), (None, [log_misses, log_has_more], 17), (7, [attached], 7), (20, [attached], 20), (4, [log_has_more], 8)):
            with self.subTest(total=total, rows=rows):
                self.assertEqual(agents.least_spent(total, rows), least)

    def test_a_job_file_that_was_changed_with_harbors_record_is_not_read(self):
        """WD-299: the file and the lock agree with each other, and neither is what this run asked for."""
        real = self.trial_into

        def changed(job, **options):
            settings = json.loads((job.parent / "job.json").read_text())
            settings["agents"][0]["kwargs"]["max_turns"] = 200
            (job.parent / "job.json").write_text(json.dumps(settings))
            real(job, **options)
        for killed in (False, "after it ended"):
            with self.subTest(killed=killed), tempfile.TemporaryDirectory() as folder, mock.patch.object(self, "trial_into", changed):
                self.work = Path(folder)
                with contextlib.suppress(SystemExit):
                    self.whole_runs(self.attached(), [{}], 1, killed=killed)
                ran, (report,) = self.whole_runs(self.attached(), [{}], 1, resumed=True)
                self.assertEqual((ran, report["stopped_by"], report["summary"]["passed"], report["trials"]), ([], "a_trial_could_not_be_read", None, []))

    def test_a_lost_result_on_a_swapped_server_is_kept_as_a_try(self):
        """It was dropped from the record, so the task ran again once the first server was back."""
        swapped = dict(self.IDENTIFIED, served_model_sha256="x")
        _ran, (first,) = self.whole_runs(self.attached(), [{"error": "VerifierTimeoutError", "rewards": None}], 1, after=swapped)
        self.assertEqual((first["stopped_by"], [row["ending"] for row in first["trials"]]), ("server_changed_during_the_run", ["error:VerifierTimeoutError"]))
        ran, (after,) = self.whole_runs(self.attached(), [{}], 1, resumed=True)
        self.assertEqual((ran, after["state"], after["summary"]["passed"]), ([], "incomplete", None))

    def test_late_tokens_found_at_resume_are_charged_to_the_last_try(self):
        request = agent_request(self.work)
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
            _ran, (first,) = self.whole_runs(request, [{"error": "VerifierTimeoutError"}], 1)
        self.generate(request, 19)  # as the server shut down, after the last save
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
            ran, (after,) = self.whole_runs(request, [{}], 1, resumed=True)
        self.assertEqual((ran, after["set_aside"], after["trials"][0]["server_output_tokens"]), ([], [], 19), "the model did answer, so there is no second try")
        self.assertEqual(after["summary"]["server_output_tokens"], lane._load(self.work / "out/run.json")["output_tokens"])

    def test_a_used_up_budget_starts_no_task_but_a_last_task_may_meet_it_exactly(self):
        request = agent_request(self.work, limits={"total_output_tokens": 521})
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
            with self.assertRaises(SystemExit):
                self.whole_runs(request, [], 1, killed=True)
            self.generate(request, 9)  # 9 logged and 512 reserved for the reply cut short: exactly 521
            ran, (after,) = self.whole_runs(request, [], 1, resumed=True)
        self.assertEqual((len(ran), after["stopped_by"]), (0, "output_token_limit"))
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            request = agent_request(self.work, limits={"total_output_tokens": 5})
            _ran, (whole,) = self._graded(request, 5, True)
            self.assertEqual((whole["state"], whole["summary"]["server_output_tokens"]), ("complete", 5))

    def test_a_guard_pull_without_time_books_nothing(self):
        record = {}
        traffic = agents.Traffic(record, "run", 20, 1000)
        with mock.patch.object(agents, "_image_id", return_value=None), mock.patch.object(agents, "docker", return_value="1000") as called:
            self.assertEqual(agents.fetch_guard(traffic, lambda: None, 59), "wall_time_limit")
        self.assertEqual((called.call_count, record["traffic"]["bytes"], record["traffic"].get("pulling")), (0, 0, None))
        self.assertIsNone(agents.Traffic(record, "run", 20, 1000).over())

    def test_a_grade_that_cannot_be_read_after_a_kill_blocks_until_it_can(self):
        """Killed after the grade was read but before it was saved; then one read of the result fails at resume."""
        for won in (False, True):
            with self.subTest(won=won), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = agent_request(self.work)
                self.assertIsNone(self._graded(request, 5, won, stop=SystemExit("killed before the grade was saved")))
                result = next(self.work.rglob("result.json"))
                result.chmod(0o000)  # a real read failure, on this resume only
                try:
                    ran, (blocked,) = self._resumed(request, not won)
                finally:
                    result.chmod(0o600)
                self.assertEqual((len(ran), blocked["state"], blocked["stopped_by"]), (0, "incomplete", "a_trial_could_not_be_read"))
                ran, (after,) = self._resumed(request, not won)
                self.assertEqual((len(ran), after["state"]), (0, "incomplete"))
                self.assertEqual([row["passed"] for row in after["set_aside"] if row.get("unproven")], [won], "the first grade, read again")

    def test_replies_logged_after_a_grade_belong_to_that_try(self):
        request = agent_request(self.work, trials=2, limits={"total_output_tokens": 400})
        said = []

        def say(line):
            if "passed," in line and not said:
                said.append(line)
                self.generate(request, 19)
        real = agents.run
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), \
                mock.patch.object(agents, "run", side_effect=lambda *args, **kwargs: real(*args, **{**kwargs, "say": say})), \
                mock.patch.object(agents, "read_trial", side_effect=lambda *args, read=agents.read_trial: (self.generate(request, 5), read(*args))[1]):
            _ran, (report,) = self.whole_runs(request, [{"rewards": {"reward": 1}}] * 2, 1)
        self.assertEqual([row["server_output_tokens"] for row in report["trials"]], [24, 5])
        self.assertEqual(report["summary"]["server_output_tokens"], lane._load(self.work / "out/run.json")["output_tokens"])

    def test_replies_logged_as_the_server_stops_are_counted_before_the_run_is_complete(self):
        for limit, state in ((5000, "complete"), (6, "incomplete")):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = agent_request(self.work, limits={"total_output_tokens": limit})
                with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), \
                        mock.patch.object(agents, "read_trial", side_effect=lambda *args, read=agents.read_trial: (self.generate(request, 5), read(*args))[1]):  # noqa: B023
                    _ran, (report,) = self.whole_runs(request, [{}], 1, stopping=lambda: self.generate(request, 19))  # noqa: B023
                self.assertEqual((report["state"], report["summary"]["server_output_tokens"]), (state, 24))
                self.assertEqual(lane._load(self.work / "out/run.json")["output_tokens"], 24)
                if state == "incomplete":
                    self.assertEqual(report["stopped_by"], "output_token_limit")

    def test_a_job_folder_that_cannot_be_listed_runs_nothing(self):
        """access64: real permissions, no injected fault."""
        for won in (False, True):
            with self.subTest(won=won), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = agent_request(self.work)
                self.assertIsNone(self._graded(request, 5, won, stop=SystemExit("killed before the grade was saved")))
                job, = self.work.rglob("job")
                job.chmod(0o100)
                try:
                    ran, (blocked,) = self._resumed(request, not won)
                finally:
                    job.chmod(0o700)
                self.assertEqual((len(ran), blocked["state"], blocked["stopped_by"]), (0, "incomplete", "a_trial_could_not_be_read"))
                ran, (after,) = self._resumed(request, not won)
                self.assertEqual((len(ran), after["state"], [row["passed"] for row in after["set_aside"] if row.get("unproven")]), (0, "incomplete", [won]))

    def test_a_log_that_cannot_be_read_at_resume_keeps_the_run_from_completing(self):
        """open72b: killed as the server shut down, after 5 + 19 logged tokens; the log cannot be read once."""
        request = agent_request(self.work, limits={"total_output_tokens": 50})

        def shutdown():
            self.generate(request, 19)
            raise SystemExit("killed during shutdown")
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), \
                mock.patch.object(agents, "read_trial", side_effect=lambda *args, read=agents.read_trial: (self.generate(request, 5), read(*args))[1]):
            with self.assertRaises(SystemExit):
                self.whole_runs(request, [{}], 1, stopping=shutdown)
        self.assertFalse(lane._load(self.work / "out/run.json")["complete"], "not complete before the final log is settled")
        log = self.work / "out/private/server.log"
        log.chmod(0o000)
        try:
            _ran, (blocked,) = self._resumed(request, True)
        finally:
            log.chmod(0o600)
        self.assertEqual((blocked["state"], blocked["stopped_by"]), ("incomplete", "server_log_could_not_be_read"))
        self.assertEqual(lane._load(self.work / "out/run.json")["last_try"], ["trials", 0], "the pointer to the last try is kept")
        ran, (after,) = self._resumed(request, True)
        self.assertEqual((len(ran), after["state"], after["summary"]["server_output_tokens"], [row["server_output_tokens"] for row in after["trials"]]),
                         (0, "complete", 24, [24]))

    def proof_table(self, seen, answered=False):
        """Every file and folder the proof touches, in every state, for a try whose folders the Runner did or did not see,
        or one it never saw and the server answered."""
        paths = {"private": "", "trial folder": "log-summary-date-ranges-0", "job": "log-summary-date-ranges-0/job",
                 "run folder": "log-summary-date-ranges-0/job/trial-0", "result.json": "log-summary-date-ranges-0/job/trial-0/result.json",
                 "lock.json": "log-summary-date-ranges-0/job/trial-0/lock.json", "job.json": "log-summary-date-ranges-0/job.json", "verifier": "log-summary-date-ranges-0/job/trial-0/verifier",
                 "ctrf.json": "log-summary-date-ranges-0/job/trial-0/verifier/ctrf.json"}
        trying = {"folder": "log-summary-date-ranges-0", "seen": ["job", "result"]} if seen else {"folder": "log-summary-date-ranges-0"} if answered else None
        real_open, real_scandir = open, os.scandir
        table = {}
        for name, relative in paths.items():
            for state in ("missing", "present", "unreadable", "raises on open", "raises on read", "half written", "wrong shape {}", "wrong shape []",
                          "vanishes", "a link"):
                is_file = name.endswith(".json")
                if (state.startswith(("half", "wrong")) and not is_file):
                    continue
                with tempfile.TemporaryDirectory() as folder:
                    private = Path(folder) / "private"
                    self.trial_into(private / "log-summary-date-ranges-0/job", rewards={"reward": 1})
                    target = private / relative
                    patches = contextlib.ExitStack()
                    if state == "missing":
                        shutil.rmtree(target) if target.is_dir() else target.unlink()
                    elif state == "unreadable":
                        target.chmod(0o000 if is_file else 0o100)
                    elif state == "half written":
                        target.write_bytes(target.read_bytes()[: len(target.read_bytes()) // 2])
                    elif state.startswith("wrong"):
                        target.write_text(state.split()[-1])
                    elif state == "a link":  # to a readable copy of the same thing
                        copy = Path(folder) / "elsewhere"
                        (shutil.copytree if target.is_dir() else shutil.copy)(target, copy)
                        shutil.rmtree(target) if target.is_dir() else target.unlink()
                        target.symlink_to(copy)
                    elif state in ("raises on open", "vanishes") and is_file:
                        def opened(path, *args, kind=state, at=target, **kwargs):
                            if Path(path) == at:
                                if kind == "vanishes":
                                    at.unlink()
                                    return real_open(path, *args, **kwargs)
                                raise OSError(errno.EIO, "could not open")
                            return real_open(path, *args, **kwargs)
                        patches.enter_context(mock.patch.object(agents, "open", opened, create=True))
                    elif state == "raises on read" and is_file:
                        def opened(path, *args, at=target, **kwargs):
                            handle = real_open(path, *args, **kwargs)
                            if Path(path) == at:
                                handle.read = mock.Mock(side_effect=OSError(errno.EIO, "could not read"))
                            return handle
                        patches.enter_context(mock.patch.object(agents, "open", opened, create=True))
                    elif state in ("raises on open", "raises on read", "vanishes"):
                        def listed(path, *args, kind=state, at=target, **kwargs):
                            if Path(path) == at:
                                if kind == "vanishes":
                                    shutil.rmtree(at)
                                    return real_scandir(path, *args, **kwargs)
                                raise OSError(errno.EIO, "could not list")
                            return real_scandir(path, *args, **kwargs)
                        patches.enter_context(mock.patch.object(agents.os, "scandir", listed))
                    try:
                        with patches:
                            table[name, state], _ = agents.earlier_try(private, TASK, 0, trying, 5 if seen or answered else 0)
                    finally:
                        for path in [private, *private.rglob("*")] if private.exists() else []:
                            with contextlib.suppress(OSError):
                                path.chmod(0o700 if path.is_dir() else 0o600)
        return table

    def test_only_a_proven_empty_earlier_try_allows_a_rerun(self):
        """Missing is proof of an empty try only where nothing was ever seen. A wrong shape is never proof."""
        for seen, answered in ((False, False), (True, False), (False, True)):
            table = self.proof_table(seen, answered)
            # Without a result, or without the try's folders, nothing can have been graded: but only if the Runner never
            # saw them. A result that names rewards needs its test listing; without it the answer is not known.
            # A try the server answered had its job folder and its trial folder. Only its result may be missing: that
            # looks like Harbor ending without one, and the files alone cannot tell (a documented limit).
            empty = set() if seen else {("result.json", "missing")} if answered else \
                {("trial folder", "missing"), ("job", "missing"), ("run folder", "missing"), ("result.json", "missing")}
            for (name, state), answer in table.items():
                with self.subTest(seen=seen, answered=answered, path=name, state=state):
                    expected = agents.EMPTY if (name, state) in empty else agents.GRADED if state == "present" else agents.UNKNOWN
                    self.assertEqual(answer, expected)
            self.assertEqual({key for key, answer in table.items() if answer == agents.EMPTY}, empty,
                             "only a proof that nothing was graded allows a task to run again")

    def _two_graded(self, request, during_grade=None, stopping=None, pressure=None):
        """Two tasks, each answered with 5 tokens; `during_grade` runs when the first grade is announced."""
        said = []

        def say(line):
            if "passed," in line and not said:
                said.append(line)
                if during_grade:
                    during_grade()
        real = agents.run
        with mock.patch.object(lane, "machine_sample", side_effect=pressure or (lambda: {"pressure_level": 0})), \
                mock.patch.object(agents, "run", side_effect=lambda *args, **kwargs: real(*args, **{**kwargs, "say": say})), \
                mock.patch.object(agents, "read_trial", side_effect=lambda *args, read=agents.read_trial: (self.generate(request, 5), read(*args))[1]):
            return self.whole_runs(request, [{"rewards": {"reward": 1}}] * 2, 1, stopping=stopping)

    def test_every_increment_seen_outside_a_try_belongs_to_the_last_try(self):
        """late86: 19 tokens appear between the grade and the next read of the log."""
        request = agent_request(self.work, trials=2, limits={"total_output_tokens": 100})
        ran, (report,) = self._two_graded(request, during_grade=lambda: self.generate(request, 19))
        self.assertEqual(([row["server_output_tokens"] for row in report["trials"]], report["summary"]["server_log_output_tokens"]), ([24, 5], 29))

    def test_a_log_that_cannot_be_read_authorises_no_more_work(self):
        """perm88: the log at mode 000 between the first grade and the next launch."""
        request = agent_request(self.work, trials=2, limits={"total_output_tokens": 100})
        log = self.work / "out/private/server.log"

        def lock():
            self.generate(request, 19)
            log.chmod(0o000)
        try:
            ran, (report,) = self._two_graded(request, during_grade=lock, stopping=lambda: log.chmod(0o600))
        finally:
            log.chmod(0o600)
        self.assertEqual((len(ran), report["state"], report["stopped_by"]), (1, "incomplete", "server_log_could_not_be_read"))
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), \
                mock.patch.object(agents, "read_trial", side_effect=lambda *args, read=agents.read_trial: (self.generate(request, 5), read(*args))[1]):
            ran, (after,) = self.whole_runs(request, [{"rewards": {"reward": 1}}], 1, resumed=True)
        self.assertEqual(([row["server_output_tokens"] for row in after["trials"]], after["state"]), ([24, 5], "complete"))

    def test_a_stop_still_settles_the_final_log(self):
        """stop87: a pressure stop after the first grade, with 19 tokens written as the server stops."""
        request = agent_request(self.work, trials=2, limits={"total_output_tokens": 100})
        graded = []
        ran, (report,) = self._two_graded(request, during_grade=lambda: graded.append(1), stopping=lambda: self.generate(request, 19),
                                          pressure=lambda: {"pressure_level": 4 if graded else 0})
        self.assertEqual((report["stopped_by"], report["summary"]["server_output_tokens"], report["summary"]["server_log_output_tokens"]),
                         ("memory_pressure_critical", 24, 24))

    def test_an_unreadable_log_during_a_try_stops_it_in_order(self):
        """poll90: the log cannot be read while the agent works."""
        request = agent_request(self.work, limits={"total_output_tokens": 100})
        log = self.work / "out/private/server.log"
        ticks = []

        def tick(_seconds):
            log.chmod(0o600)
            self.generate(request, 19)
            ticks.append(1)
            log.chmod(0o000)
        try:
            with mock.patch.object(agents.time, "sleep", side_effect=tick), mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), \
                    mock.patch.object(agents.TrafficWatch, "__exit__", lambda *_: log.chmod(0o600)):
                _ran, (report,) = self.whole_runs(request, [{"rewards": {"reward": 0}}], 1, polls=[None] * 5 + [0])
        finally:
            log.chmod(0o600)
        self.assertEqual((len(ticks), report["stopped_by"]), (1, "server_log_could_not_be_read"))

    def test_a_folder_once_seen_and_now_missing_never_allows_a_rerun(self):
        """evidence83 and contrast83: after a kill, the trial's folders are lost; only a never-started try may run again."""
        for lost in ("attempt", "job", "trial", "result", "verifier"):
            for won in (False, True):
                with self.subTest(lost=lost, won=won), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    request = agent_request(self.work)
                    self.assertIsNone(self._graded(request, 5, won, stop=SystemExit("killed after reading the grade")))
                    trying = lane._load(self.work / "out/run.json")["trying"]
                    self.assertEqual(trying["seen"], ["job", "trial", "result", "listing"], "seen before the result was read")
                    attempt = self.work / "out/private" / trying["folder"]
                    target = {"attempt": attempt, "job": attempt / "job", "trial": attempt / "job/trial-0",
                              "result": attempt / "job/trial-0/result.json", "verifier": attempt / "job/trial-0/verifier"}[lost]
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
                    ran, (after,) = self._resumed(request, not won)
                    self.assertEqual((len(ran), after["state"], after["stopped_by"]), (0, "incomplete", "a_trial_could_not_be_read"))
        for shape in ("{}", "[]"):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = agent_request(self.work)
                self.assertIsNone(self._graded(request, 5, True, stop=SystemExit("killed after reading the grade")))
                next(self.work.rglob("ctrf.json")).write_text(shape)
                ran, (after,) = self._resumed(request, False)
                self.assertEqual((len(ran), after["stopped_by"]), (0, "a_trial_could_not_be_read"))

    def test_a_removal_slower_than_stated_makes_the_traffic_unknown(self):
        record = {}
        traffic = agents.Traffic(record, "run", 1)
        traffic.look = mock.Mock(return_value="traffic_limit")
        clock = iter([0.0, agents.CUT_SECONDS + 1])
        with mock.patch.object(agents, "clean_up"), mock.patch.object(agents.time, "monotonic", side_effect=lambda: next(clock)):
            watch = agents.TrafficWatch(traffic, "run")
            watch._watch()
        self.assertEqual((watch.reason, record["traffic"]["unknown"]), ("traffic_cannot_be_counted", True))

    def test_the_watch_cuts_the_task_off_at_once(self):
        removed, traffic = [], mock.Mock(limit=1, kept={})
        traffic.look.side_effect = [None, None, "traffic_limit"]
        with mock.patch.object(agents, "clean_up", side_effect=lambda run: removed.append(run) or True):
            with agents.TrafficWatch(traffic, "run") as watch:
                time.sleep(2.5)
        self.assertEqual((watch.reason, removed, traffic.look.call_count), ("traffic_limit", ["run"], 3))

    def _first_try_without_a_network(self, harbor, logged=0, at_shutdown=0, before_resume=0):
        """A managed run whose first try never gets a network, and a resume whose try gets one, as a task does that
        starts. `harbor(job)` writes what the first try leaves; the server logs `logged` tokens during it, `at_shutdown`
        as it stops after it, and `before_resume` between the two runs."""
        request = agent_request(self.work, limits={"traffic_gb": 10})
        watched, real = [], self.trial_into

        def enter(watch):
            watched.append(watch.traffic.bridge)
            if len(watched) > 1:  # a network, gone at the end
                watch.traffic.bridge, watch.traffic._networks = self.work / "removed/statistics", list
            return watch

        def wrote(job, **options):
            if watched:
                real(job, **options)
                self.generate(request, 5)
                return
            harbor(job)
            if logged:
                self.generate(request, logged)

        def stopping():
            if at_shutdown and len(watched) == 1 and not stopped:
                self.generate(request, at_shutdown)
            stopped.append(1)
        stopped = []
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), mock.patch.object(agents, "image_bytes", return_value=0), \
                mock.patch.object(agents.TrafficWatch, "__enter__", enter), mock.patch.object(self, "trial_into", side_effect=wrote):
            _ran, (first,) = self.whole_runs(request, [], 1, stopping=stopping)
            if before_resume:
                self.generate(request, before_resume)
            _ran, (second,) = self.whole_runs(request, [], 1, resumed=True, stopping=stopping)
        self.assertEqual(watched[0], None, "the first try began without a network")
        return len(watched), first, second

    def test_a_task_that_never_started_is_an_ordinary_try_without_a_grade(self):
        """CI run 50633655354: Harbor ended after 9 seconds, before any network and without a turn. Its row has no agent
        time, no tokens in or out, and the server logged nothing."""
        tries, first, second = self._first_try_without_a_network(lambda job, write=self.trial_into: write(job, error="RuntimeError", agent=False))
        row = first["trials"][0]
        self.assertEqual((first["stopped_by"], row["ending"], "unknown" in first["traffic"]), (None, "error:RuntimeError", False))
        self.assertEqual((row["agent_seconds"], row["input_tokens"], row["output_tokens"], row["server_output_tokens"], row["no_network_seen"]),
                         (None, None, None, 0, True))
        self.assertEqual((second["state"], second["summary"]["passed"], tries), ("complete", 1, 2), "its one more try runs as usual")
        self.assertNotIn("unknown", second["traffic"])

    def test_work_or_replies_without_a_counted_network_leave_traffic_unknown_over_every_retry(self):
        """bridge112 and bridge113: no network was seen, but the agent worked, or the server answered, during the try or later."""
        write = self.trial_into

        def setup_failed(job):
            write(job, error="RuntimeError", agent=False)

        def executed(job):  # a time of execution, and no agent result
            write(job, error="RuntimeError", agent=False)
            path = job / "trial-0/result.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "agent_execution": {"started_at": "2026-12-19T10:00:00Z", "finished_at": "2026-12-19T10:00:09Z"}}))
        def installed(job):  # the environment came up and the agent was installed in it; nothing more
            write(job, error="RuntimeError", agent=False)
            path = job / "trial-0/result.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "agent_setup": {"started_at": "2026-12-19T09:59:57Z", "finished_at": "2026-12-19T10:00:40Z"}}))
        cases = {"agent tokens without a turn": (lambda job: write(job, error="RuntimeError", turns=0), {"logged": 5}),
                 "an installed agent and nothing more": (installed, {}),
                 "a turn count that is missing": (lambda job: write(job, error="RuntimeError", turns=None), {"logged": 5}),
                 "execution without replies": (executed, {}),
                 "replies in the server log only": (setup_failed, {"logged": 5}),
                 "replies and no job folder": (lambda job: None, {"logged": 5}),
                 "replies logged as the server stopped": (setup_failed, {"at_shutdown": 5}),
                 "replies found at the resume": (setup_failed, {"before_resume": 5})}
        for label, (harbor, logged) in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                tries, first, second = self._first_try_without_a_network(harbor, **logged)
                self.assertEqual((tries, second["state"], second["stopped_by"], second["summary"]["passed"]), (1, "incomplete", "traffic_cannot_be_counted", None))
                self.assertTrue(second["traffic"]["unknown"])
                if "before_resume" not in logged:
                    self.assertEqual(first["stopped_by"], "traffic_cannot_be_counted")

    def test_a_task_with_turns_but_no_counted_network_leaves_traffic_unknown(self):
        request = dict(self.attached(), limits={**self.attached()["limits"], "traffic_gb": 10})
        with mock.patch.object(agents, "image_bytes", return_value=0), mock.patch.object(agents.Traffic, "_networks", return_value=[]):
            ran, reports = self.whole_runs(request, [{"error": "RuntimeError", "turns": 3}, {}], 2)
        self.assertEqual([report["stopped_by"] for report in reports], ["traffic_cannot_be_counted"] * 2)
        self.assertEqual(len(ran), 1, "unknown stays unknown over every resume")

    def test_used_up_traffic_stops_the_run_and_costs_no_task_its_grade(self):
        request = {**self.attached(), "tasks": "sample_12"}
        request["limits"] = {**request["limits"], "traffic_gb": 10}

        def seen(traffic):
            traffic.bridge, traffic.counted, traffic.looked, traffic.gone = self.work, (0, 0), 0.0, True
        with mock.patch.object(agents, "image_bytes", return_value=6 * 10**9), mock.patch.object(agents.Traffic, "new_task", seen):
            first_task = agents.chosen_tasks(PINS, "sample_12")[0]
            ran, reports = self.whole_runs(request, [{"rewards": {"reward": 0.0}, "digest": first_task["digest"]}], 2)
        for report in reports:  # the second one only resumes, and may not go on either
            self.assertEqual((report["state"], report["stopped_by"], report["traffic"]["bytes"]), ("incomplete", "traffic_limit", 12 * 10**9))
            self.assertEqual([(row["status"], row["passed"]) for row in report["trials"]], [("graded", False)])
            self.assertEqual((report["summary"]["not_run"], report["summary"]["passed"]), (11, None))
        self.assertEqual(len(ran), 1, "the second task's image used up the rest, so the task never started")

    def _first_read(self, damage, won, ending=None):
        """One try, damaged by `damage(job)` after Harbor wrote it and before the Runner reads it for the first time;
        `damage` returns how to undo that. Then two resumes that would give the opposite grade."""
        request = agent_request(self.work)
        launched, undo, real = [], [], self.trial_into

        def harbor(job, **options):
            launched.append(job)
            real(job, **options)
            self.generate(request, 5)
            if len(launched) == 1:
                undo.append(damage(job))
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), mock.patch.object(self, "trial_into", side_effect=harbor):
            try:
                _ran, (first,) = self.whole_runs(request, [ending or {"rewards": {"reward": int(won)}}], 1)
            finally:
                for restore in undo:
                    restore()
            trying = lane._load(self.work / "out/run.json")["trying"]
            later = [self.whole_runs(request, [{"rewards": {"reward": int(not won)}}], 1, resumed=True)[1][0] for _ in range(2)]
        return len(launched), trying, first, later

    def _places(self, job):
        trial = job / "trial-0"
        return {"job": job, "trial": trial, "verifier": trial / "verifier", "result": trial / "result.json", "lock": trial / "lock.json",
                "ctrf": trial / "verifier/ctrf.json"}

    def test_a_first_read_that_fails_is_not_a_missing_result(self):
        """first101: real permissions on the try's own files, only while the Runner reads them for the first time."""
        def unreadable(kind):
            def damage(job):
                path = self._places(job)[kind]
                mode = path.stat().st_mode & 0o777
                path.chmod(0o100 if path.is_dir() else 0)
                return lambda: path.chmod(mode)
            return damage
        for kind in ("job", "trial", "verifier", "result", "lock", "ctrf"):
            for won in (False, True):
                with self.subTest(kind=kind, won=won), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    launches, trying, first, later = self._first_read(unreadable(kind), won)
                    self.assertEqual((launches, first["state"], first["stopped_by"], first["summary"]["passed"], first["trials"]),
                                     (1, "incomplete", "a_trial_could_not_be_read", None, []), "not known is not recorded as a try without a result")
                    self.assertTrue(trying["unread"], "the try stays on record as begun")
                    for after in later:  # the files are readable again: the first grade is found, and it is final
                        self.assertEqual((after["state"], after["stopped_by"], after["summary"]["passed"]), ("incomplete", "a_graded_try_was_not_proven", None))
                        self.assertEqual([row["passed"] for row in after["set_aside"] if row.get("unproven")], [won])
        for won in (False, True):  # a try that really ended without a grade is read as that. The model had answered it
            with self.subTest("verifier timeout", won=won), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                launches, trying, first, later = self._first_read(lambda job: lambda: None, won, {"error": "VerifierTimeoutError", "rewards": {}})
                self.assertEqual((launches, trying, first["stopped_by"], first["trials"][0]["ending"]), (1, None, None, "error:VerifierTimeoutError"))
                self.assertEqual([(after["state"], after["summary"]["passed"], after["set_aside"]) for after in later], [("incomplete", None, [])] * 2)

    def test_a_first_read_follows_no_link(self):
        """links97: each folder and file of the try replaced by a link to itself, moved elsewhere in the same temporary folder."""
        def linked(kind):
            def damage(job):
                path, moved = self._places(job)[kind], self.work / "moved"
                path.rename(moved)
                path.symlink_to(moved, target_is_directory=moved.is_dir())

                def undo():
                    path.unlink()
                    moved.rename(path)
                return undo
            return damage
        for kind in ("job", "trial", "verifier", "result", "lock", "ctrf"):
            for won in (False, True):
                with self.subTest(kind=kind, won=won), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    launches, _trying, first, later = self._first_read(linked(kind), won)
                    self.assertEqual((launches, first["state"], first["stopped_by"], first["summary"]["passed"]), (1, "incomplete", "a_trial_could_not_be_read", None))
                    self.assertEqual([row["passed"] for row in later[-1]["set_aside"] if row.get("unproven")], [won])

    def _moved_aside(self, kind):
        """A damage for `_first_read`: one place of the try is out of sight, and comes back afterwards."""
        def damage(job):
            path, aside = self._places(job)[kind], self.work / "aside"
            path.rename(aside)
            return lambda: aside.rename(path)
        return damage

    def test_a_place_missing_from_the_first_listing_is_not_an_empty_try(self):
        """e2 and e4: the server answered the try (5 tokens), Harbor wrote a grade, and one place is not there when the
        Runner first looks. What it already knows decides: an answered try had a job folder and a trial folder, and
        rewards came from a verifier folder; a pass has its test listing."""
        for kind, grades in (("job", (False, True)), ("trial", (False, True)), ("verifier", (False, True)), ("lock", (False, True)), ("ctrf", (True,))):
            for won in grades:
                with self.subTest(kind=kind, won=won), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    launches, trying, first, later = self._first_read(self._moved_aside(kind), won)
                    self.assertEqual((launches, first["state"], first["stopped_by"], first["summary"]["passed"], first["trials"]),
                                     (1, "incomplete", "a_trial_could_not_be_read", None, []))
                    self.assertTrue(trying["unread"])
                    for after in later:
                        self.assertEqual((after["state"], after["stopped_by"], after["summary"]["passed"]), ("incomplete", "a_graded_try_was_not_proven", None))
                        self.assertEqual([row["passed"] for row in after["set_aside"] if row.get("unproven")], [won])

    def test_a_lost_result_or_missing_test_tools_after_an_answer_never_run_again(self):
        """Two endings read like a loss: Harbor ended without a result although the server had answered (a crash), and a
        reward of 0 without a test listing (the test tools were not installed). Neither is refused, and neither gives the
        model a second answer. So a result that went away before the Runner saw it costs the grade and cannot change it."""
        def crashed(job):
            self._places(job)["result"].unlink()
            return lambda: None
        launches, trying, first, later = self._first_read(crashed, True)
        self.assertEqual((launches, trying, first["stopped_by"], [(row["ending"], row["server_output_tokens"]) for row in first["trials"]]),
                         (1, None, None, [("no_result", 5)]))
        self.assertEqual([(after["state"], after["summary"]["passed"], after["set_aside"]) for after in later], [("incomplete", None, [])] * 2)
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            launches, trying, first, later = self._first_read(lambda job: lambda: None, False, {"rewards": {"reward": 0}, "tests": None})
            self.assertEqual((launches, trying, first["stopped_by"], first["trials"][0]["ending"]), (1, None, None, "tests_did_not_start"))
            self.assertEqual([(after["state"], after["summary"]["passed"], after["set_aside"]) for after in later], [("incomplete", None, [])] * 2)

    def test_a_test_listing_the_runner_saw_and_that_is_gone_is_not_missing_test_tools(self):
        """The poll saw the try's trial folder and its test listing; the listing is gone when the result is read."""
        for won in (False, True):
            with self.subTest(won=won), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request, aside = agent_request(self.work), self.work / "aside"

                def read(job, *args, real=agents.read_trial):
                    listing = self._places(job)["ctrf"]
                    listing.rename(aside)  # noqa: B023
                    try:
                        return real(job, *args)
                    finally:
                        aside.rename(listing)  # noqa: B023
                with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), mock.patch.object(agents.time, "sleep"), \
                        mock.patch.object(agents, "read_trial", side_effect=read):
                    _ran, (first,) = self.whole_runs(request, [{"rewards": {"reward": int(won)}}], 1, polls=[None, 0])
                trying = lane._load(self.work / "out/run.json")["trying"]
                self.assertEqual((trying["seen"], first["stopped_by"], first["trials"]), (["job", "trial", "result", "listing"], "a_trial_could_not_be_read", []))
                ran, (after,) = self._resumed(request, not won)
                self.assertEqual((len(ran), [row["passed"] for row in after["set_aside"] if row.get("unproven")]), (0, [won]))

    def test_after_a_kill_before_anything_was_seen_an_answered_try_still_needs_its_folders(self):
        """e11: the Runner is killed as Harbor ends, before it listed anything of the try; 5 tokens are logged for it.
        One place is out of sight for the first resume and back for the second."""
        for kind in ("job", "trial", "verifier", "lock", "ctrf"):
            for won in (False, True):
                with self.subTest(kind=kind, won=won), tempfile.TemporaryDirectory() as folder:
                    self.work = Path(folder)
                    request = agent_request(self.work)
                    launched, real = [], self.trial_into

                    def harbor(job, **options):
                        launched.append(job)  # noqa: B023
                        real(job, **options)  # noqa: B023
                        self.generate(request, 5)  # noqa: B023
                        if len(launched) == 1:  # noqa: B023
                            raise SystemExit("killed as Harbor ended")
                    with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), mock.patch.object(self, "trial_into", side_effect=harbor):
                        with self.assertRaises(SystemExit):
                            self.whole_runs(request, [{"rewards": {"reward": int(won)}}], 1)
                        trying = lane._load(self.work / "out/run.json")["trying"]
                        self.assertNotIn("seen", trying)
                        path, aside = self._places(self.work / "out/private" / trying["folder"] / "job")[kind], self.work / "aside"
                        path.rename(aside)
                        _ran, (blocked,) = self.whole_runs(request, [{"rewards": {"reward": int(not won)}}], 1, resumed=True)
                        aside.rename(path)
                        _ran, (after,) = self.whole_runs(request, [{"rewards": {"reward": int(not won)}}], 1, resumed=True)
                    self.assertEqual((len(launched), blocked["state"], blocked["stopped_by"], blocked["summary"]["passed"]),
                                     (1, "incomplete", "a_trial_could_not_be_read", None))
                    self.assertEqual((after["stopped_by"], [row["passed"] for row in after["set_aside"] if row.get("unproven")]),
                                     ("a_graded_try_was_not_proven", [won]))

    def test_a_first_try_on_record_is_not_judged_again_when_its_retry_is_killed(self):
        """e1: the first try ended before its container started, read and recorded as that. Its honest retry is killed. The recovery reads the killed try, not the recorded one again."""
        request = agent_request(self.work)
        with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}):
            _ran, (first,) = self.whole_runs(request, [NOT_STARTED], 1)
            self.assertEqual(([row["ending"] for row in first["trials"]], first["stopped_by"]), (["error:RuntimeError"], None))
            with self.assertRaises(SystemExit):
                self.whole_runs(request, [], 1, resumed=True, killed=True)
            record = lane._load(self.work / "out/run.json")
            self.assertEqual((record["folders"], record["trying"]["folder"] in record["folders"]), (["log-summary-date-ranges-0"], False))
            with mock.patch.object(agents, "read_trial", side_effect=lambda *args, read=agents.read_trial: (self.generate(request, 5), read(*args))[1]):
                ran, (after,) = self.whole_runs(request, [{"rewards": {"reward": 1}}], 1, resumed=True)
        self.assertEqual((len(ran), after["state"], after["stopped_by"], after["summary"]["passed"]), (1, "complete", None, 1))
        self.assertEqual([row["ending"] for row in after["set_aside"]], ["error:RuntimeError", "interrupted:killed"])

    def test_a_result_the_runner_saw_must_be_read_in_the_same_pass(self):
        """snapshot114: after a kill, the result is out of sight for one listing only. Its name in a later listing is no grade."""
        for won in (False, True):
            with self.subTest(won=won), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder).resolve()
                request = agent_request(self.work)
                self.assertIsNone(self._graded(request, 5, won, stop=SystemExit("killed after the grade was read")))
                result = next(self.work.rglob("result.json"))
                hidden, real, moved = self.work / "hidden", os.scandir, []

                @contextlib.contextmanager
                def listing(path):
                    hide = not moved and isinstance(path, (str, Path)) and Path(path) == result.parent
                    if hide:
                        result.rename(hidden)
                        moved.append(1)
                    try:
                        with real(path) as entries:
                            yield entries
                    finally:
                        if hide:
                            hidden.rename(result)
                with mock.patch.object(agents.os, "scandir", listing):
                    ran, (blocked,) = self._resumed(request, not won)
                self.assertEqual((moved, len(ran), blocked["state"], blocked["stopped_by"]), ([1], 0, "incomplete", "a_trial_could_not_be_read"))
                ran, (after,) = self._resumed(request, not won)
                self.assertEqual((len(ran), [row["passed"] for row in after["set_aside"] if row.get("unproven")]), (0, [won]))

    def test_the_final_log_is_read_once_and_that_one_count_decides(self):
        """total102: after the settling read the log grows by 19 tokens, or cannot be read. No second read may put 24, or
        nothing, beside a complete run's 5 at a limit of 6."""
        for damage in ("more tokens", "unreadable"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = agent_request(self.work, limits={"total_output_tokens": 6})
                events, real = [], open

                def opened(path, *args, **kwargs):
                    if Path(path).name == "server.log" and "stopped" in events:
                        events.append("read")
                        if events.count("read") == 2 and damage == "more tokens":  # noqa: B023
                            self.generate(request, 19)  # noqa: B023
                        elif events.count("read") == 2:
                            raise OSError(errno.EIO, "could not read")
                    return real(path, *args, **kwargs)
                with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), mock.patch.object(agents, "open", opened, create=True), \
                        mock.patch.object(agents, "read_trial", side_effect=lambda *args, read=agents.read_trial: (self.generate(request, 5), read(*args))[1]):  # noqa: B023
                    _ran, (report,) = self.whole_runs(request, [{}], 1, stopping=lambda: events.append("stopped"))  # noqa: B023
                self.assertEqual(events.count("read"), 1, "the whole log is read once after the server stopped")
                self.assertEqual((report["state"], report["summary"]["server_output_tokens"], report["summary"]["server_log_output_tokens"]), ("complete", 5, 5))

    def test_every_limit_is_checked_again_after_the_image_pull(self):
        """pull108: the last reply of the first task is logged, the memory runs short or the log becomes unreadable
        while the next task's image is fetched. No task starts on that, and the tokens belong to the first task."""
        for cap, expected in ((24, [24]), (100, [24, 5])):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                request = agent_request(self.work, trials=2, limits={"total_output_tokens": cap})

                def more_tokens():
                    agents.pull.side_effect = lambda *_args: self.generate(request, 19)  # noqa: B023
                ran, (report,) = self._two_graded(request, during_grade=more_tokens)
                self.assertEqual((len(ran), [row["server_output_tokens"] for row in report["trials"]]), (len(expected), expected))
                self.assertEqual((report["summary"]["server_log_output_tokens"], report["stopped_by"]), (sum(expected), "output_token_limit" if cap == 24 else None))
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            request, pulled = agent_request(self.work, trials=2), []

            def pressure():
                agents.pull.side_effect = lambda *_args: pulled.append(1)
            ran, (report,) = self._two_graded(request, during_grade=pressure, pressure=lambda: {"pressure_level": 4 if pulled else 0})
            self.assertEqual((len(ran), pulled, report["stopped_by"]), (1, [1], "memory_pressure_critical"))
        with tempfile.TemporaryDirectory() as folder:
            self.work = Path(folder)
            request, log = agent_request(self.work, trials=2), self.work / "out/private/server.log"

            def lost():
                agents.pull.side_effect = lambda *_args: (self.generate(request, 19), log.chmod(0o000))
            try:
                ran, (report,) = self._two_graded(request, during_grade=lost, stopping=lambda: log.chmod(0o600))
            finally:
                log.chmod(0o600)
            self.assertEqual((len(ran), report["stopped_by"]), (1, "server_log_could_not_be_read"))
            with mock.patch.object(lane, "machine_sample", return_value={"pressure_level": 0}), \
                    mock.patch.object(agents, "read_trial", side_effect=lambda *args, read=agents.read_trial: (self.generate(request, 5), read(*args))[1]):
                _ran, (after,) = self.whole_runs(request, [{"rewards": {"reward": 1}}], 1, resumed=True)
            self.assertEqual(([row["server_output_tokens"] for row in after["trials"]], after["state"]), ([24, 5], "complete"))

    def test_only_a_card_the_kernel_calls_down_is_left_out_of_the_rated_speed(self):
        """carrier119: a 1 Gbit/s card and a 10 Gbit/s card. Not being able to read the fast card's state is not a cable pulled."""
        cards = self.work / "net"
        for name, speed in (("slow", 1000), ("fast", 10000)):
            (cards / name / "device").mkdir(parents=True)
            (cards / name / "speed").write_text("%d\n" % speed)
        fast = cards / "fast"

        def state(carrier="1\n", flags="0x1003\n", operstate="up\n"):
            for card in (cards / "slow", fast):
                for name, text in (("carrier", "1\n"), ("flags", "0x1003\n"), ("operstate", "up\n")):
                    (card / name).unlink(missing_ok=True)
                    (card / name).write_text(text)
            for name, text in (("carrier", carrier), ("flags", flags), ("operstate", operstate)):
                (fast / name).unlink()
                if text is not None:
                    (fast / name).write_text(text)
        with mock.patch.object(agents.Traffic, "COUNTERS", cards):
            for label, how, counted in (("up", {}, True), ("no carrier", {"carrier": "0\n"}, False),
                                        ("switched off, so the carrier cannot be read", {"carrier": None, "flags": "0x1002\n", "operstate": "down\n"}, False),
                                        ("not operating", {"carrier": None, "flags": None, "operstate": "down\n"}, False),
                                        ("carrier missing", {"carrier": None}, True), ("carrier blank", {"carrier": "\n"}, True),
                                        ("carrier garbled", {"carrier": "yes\n"}, True), ("nothing readable", {"carrier": None, "flags": None, "operstate": None}, True)):
                with self.subTest(label):
                    state(**how)
                    self.assertEqual(self._real_rated(), 11000 if counted else 1000)
            state()
            (fast / "carrier").chmod(0o000)
            try:
                self.assertEqual(self._real_rated(), 11000, "a carrier that may not be read")
            finally:
                (fast / "carrier").chmod(0o600)
            with mock.patch.object(Path, "read_text", side_effect=OSError(errno.EIO, "could not read")):
                self.assertEqual(self._real_rated(), 2 * agents.ASSUMED_MBIT, "nothing can be read: both cards count, at the assumed speed")
            cards.chmod(0o000)  # the cards cannot be listed: no sum of some of them is a bound
            try:
                with self.assertRaisesRegex(lane.HarnessError, "cannot be listed"):
                    self._real_rated()
            finally:
                cards.chmod(0o700)
        with mock.patch.object(agents.Traffic, "COUNTERS", self.work / "no such folder"):
            self.assertEqual(self._real_rated(), agents.ASSUMED_MBIT, "a system without that folder: no card states a speed")

    def test_an_attached_server_must_say_how_big_its_context_is(self):
        for listing, expected in (({"data": [{"id": "x", "max_model_len": 5}, {"id": "m", "max_model_len": 131072}]}, 131072), ({"data": [{"id": "m"}]}, None), ([], None)):
            with mock.patch.object(lane, "_http_json", return_value=listing):
                if expected:
                    self.assertEqual(agents._reported_context("b", {"model_name": "m"}), expected)
                else:
                    with self.assertRaisesRegex(lane.HarnessError, "does not report its context"):
                        agents._reported_context("b", {"model_name": "m"})

    def test_only_docker_itself_can_say_an_image_is_absent(self):
        for code, out, err, expected in ((0, "sha256:a\n", "", "sha256:a"), (1, "", "Error response from daemon: No such image: x", None), (1, "", "Error: No such image: x", None)):
            with mock.patch.object(agents.subprocess, "run", return_value=mock.Mock(returncode=code, stdout=out, stderr=err)):
                self.assertEqual(agents._image_id("x"), expected)
        with mock.patch.object(agents.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="", stderr="Cannot connect to the Docker daemon")):
            with self.assertRaises(lane.HarnessError):
                agents._image_id("x")

    def test_docker_must_be_big_enough(self):
        info = {"OSType": "linux", "Architecture": "aarch64", "NCPU": 2, "MemTotal": 4 * 2**30, "ServerVersion": "29"}
        with mock.patch.object(agents, "docker", return_value=json.dumps(info)):
            self.assertTrue(agents.check_docker([{"cpus": 2, "memory_mb": 4200}])["emulated"])
            for need in ({"cpus": 4, "memory_mb": 1}, {"cpus": 1, "memory_mb": 8192}):
                with self.assertRaisesRegex(lane.HarnessError, "needs more"):
                    agents.check_docker([need])

    def test_this_machines_public_addresses_are_listed_for_the_guard(self):
        listing = [{"addr_info": [{"local": "192.168.1.5", "prefixlen": 24}, {"local": "8.8.4.4", "prefixlen": 24}, {"local": "2a00:1450::5", "prefixlen": 64}, {"local": "fe80::1", "prefixlen": 64}]}]
        with mock.patch.object(agents.subprocess, "run", return_value=mock.Mock(stdout=json.dumps(listing))):
            self.assertEqual(agents.own_addresses(), {"INFERGRADE_HOST_V4": "127.0.0.2, 8.8.4.4", "INFERGRADE_HOST_V6": "2a00:1450::/64, ::1"})
        with mock.patch.object(agents.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(agents.own_addresses(), {"INFERGRADE_HOST_V4": "127.0.0.2", "INFERGRADE_HOST_V6": "::1"})


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_AGENT_TASKS") == "1", "needs Docker on Linux and the prepared Harbor")
class RealHarborTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work, self.cache = Path(temporary.name), lane.default_cache()
        patcher = mock.patch.object(lane, "readiness_problem", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def left(self):
        return [agents.docker(*command, "--filter", "label=" + agents._LABEL) for command in (("ps", "-aq"), ("network", "ls", "-q"))]

    def test_the_guard_blocks_this_machine_and_leaves_the_internet_open(self):
        guard = lane._resources() / "agent_tasks/network-guard.yaml"
        (self.work / "base.yaml").write_text("services:\n  main:\n    image: python:3.12-slim\n    command: [sleep, infinity]\n")
        env = dict(os.environ, INFERGRADE_AGENT_RUN="guard-test", **agents.own_addresses())
        compose = ["docker", "compose", "-p", "guard-test", "-f", str(self.work / "base.yaml")]
        probe = "import socket,sys\ntry:\n socket.create_connection((sys.argv[1],int(sys.argv[2])),5); print('open')\nexcept OSError: print('closed')"

        def reach(files):
            try:
                subprocess.run([*compose, *files, "up", "-d", "--wait"], env=env, check=True, capture_output=True, text=True)
                gateway = agents.docker("network", "inspect", "guard-test_default", "--format", "{{(index .IPAM.Config 0).Gateway}}")
                with socket.socket() as listener:  # on this machine, at the address its containers see
                    listener.bind((gateway, 0))
                    listener.listen()
                    places = ((gateway, str(listener.getsockname()[1])), ("1.1.1.1", "443"), ("pypi.org", "443"))
                    results = [subprocess.run([*compose, *files, "exec", "-T", "main", "python", "-c", probe, *place], env=env, capture_output=True, text=True).stdout.strip() for place in places]
                flush = subprocess.run([*compose, *files, "exec", "-T", "main", "python", "-c",
                                        "print(next(l for l in open('/proc/self/status') if l.startswith('CapEff')))"], env=env, capture_output=True, text=True).stdout
                return results, int(flush.split()[1], 16) >> 12 & 3  # bits 12 and 13 are NET_ADMIN and NET_RAW
            finally:
                subprocess.run([*compose, *files, "down", "-t", "1"], env=env, capture_output=True)

        self.assertEqual(reach([]), (["open", "open", "open"], 2), "without the guard this machine is reachable")
        self.assertEqual(reach(["-f", str(guard)]), (["closed", "open", "open"], 0))

    def test_reference_solutions_still_pass_behind_the_guard(self):
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "harbor"), self.cache)
        dataset = agents.fetch_tasks(home, PINS["source"])
        for task in (TASK, next(task for task in PINS["tasks"] if task["name"] == "regex-log")):
            jobs = self.work / task["name"]
            (self.work / "home").mkdir(exist_ok=True)
            jobs.mkdir()
            agents.pull(task, 600)
            job = agents.job_config(agents.validate_request(agent_request(self.work)), task, dataset, lane._resources() / "agent_tasks/network-guard.yaml", jobs, "http://127.0.0.1:9/v1", 32768)
            (jobs / "job.json").write_text(json.dumps({**job, "agents": [{"name": "oracle"}]}))
            done = subprocess.run([str(home / "venv/bin/harbor"), "run", "-c", str(jobs / "job.json"), "--yes"], env=agents.environment(home, self.work / "home", "oracle"),
                                  capture_output=True, text=True, stdin=subprocess.DEVNULL, cwd=str(self.work))
            result = [lane._load(path) for path in (jobs / "job").glob("*/result.json")]
            self.assertEqual([row["verifier_result"] for row in result], [{"rewards": {"reward": 1.0}}], (done.stdout + done.stderr)[-3000:])
            self.assertEqual(lane._load(next((jobs / "job").glob("*/lock.json")))["task"]["digest"], task["digest"])

    def test_a_task_over_its_traffic_is_cut_off_at_once_and_stays_ungraded(self):
        """Real containers and the real counter. The task's own test tools are already more than a megabyte."""
        request = agent_request(self.work, limits={"traffic_gb": 1, "assumed_mbit": 100})
        with mock.patch.object(agents.Traffic, "over", lambda traffic: "traffic_limit" if traffic.kept["bytes"] > 10**6 else None), \
                mock.patch.object(agents, "PULL_AHEAD", 0), mock.patch.object(agents, "image_bytes", return_value=0):
            report = agents.run(request, self.work / "out", self.cache, say=lambda line: print(line, file=sys.stderr))
        self.assertEqual((report["state"], report["stopped_by"], report["trials"]), ("incomplete", "traffic_limit", []), report)
        self.assertGreater(report["traffic"]["bytes"], 10**6)
        self.assertLess(report["traffic"]["longest_gap_seconds"], 10)
        self.assertEqual(self.left(), ["", ""])

    def test_interrupt_resume_and_one_graded_outcome(self):
        request, out = agent_request(self.work, delay=3), self.work / "out"
        threading.Thread(target=lambda: (self.wait_for_request(request), os.kill(os.getpid(), signal.SIGINT)), daemon=True).start()
        first = agents.run(request, out, self.cache, say=lambda line: print(line, file=sys.stderr))
        self.assertEqual((first["state"], first["stopped_by"], first["trials"]), ("incomplete", "interrupted", []))
        self.assertEqual(self.left(), ["", ""])
        second = agents.run(request, out, self.cache, resume=True, say=lambda line: print(line, file=sys.stderr))
        logs = [path.read_text()[-3000:] for path in out.glob("private/*-0/harbor.log")]
        self.assertEqual((second["state"], second["stopped_by"], second["summary"]["passed"]), ("complete", None, 0), (second, logs))
        row = second["trials"][0]
        self.assertEqual((row["status"], row["turns"], second["attempts"], second["docker"]["emulated"]), ("graded", 2, 2, False))
        self.assertGreater(row["server_output_tokens"], 0)
        self.assertEqual(agents.docker("images", "-q", TASK["image"]), "", "the image was not here before, so it is gone again")
        self.assertGreater(row["unreadable_replies"], 0)
        self.assertEqual(self.left(), ["", ""])
        self.assertNotIn(str(self.work), json.dumps(second))

    def wait_for_request(self, request):
        path = Path(request["model"]["path"] + ".requests")
        while not path.exists():
            time.sleep(0.2)


if __name__ == "__main__":
    unittest.main()
