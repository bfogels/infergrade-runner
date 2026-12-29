"""Terminal-Bench 4.1 in the agent-task lane. Harbor, Docker, the download and the model are stand-ins: no container,
no task and no model ran here."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest import mock

from infergrade import agent_protocol
from infergrade import agent_tasks as agents
from infergrade import public_harness as lane
import test_agent_tasks as lane_tests

NAME = "terminal-bench-4.1"
PINS = agents.load_tasks(NAME)
TASK = next(task for task in PINS["tasks"] if task["name"] == "layout-config-recreation")
OLD = lane_tests.TASK  # a task of Terminal-Bench 2.1, whose tests run in the agent's own container


def request_for(work, tasks=TASK["name"], limits=None, **more):
    return {**lane_tests.agent_request(work, tasks, limits=limits), "benchmark": NAME, **more}


def attached(work, **more):
    return dict(request_for(work, **more), server={"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}, model={"label": "m"})


def criteria(passed, failed=0):
    """A test listing as the tasks' own checks write it: one row for each criterion, and their counts."""
    rows = [{"name": "criterion-%d" % n, "status": "passed" if n < passed else "failed", "duration": 0, "message": ""} for n in range(passed + failed)]
    return {"results": {"tool": {"name": "rewardkit"}, "tests": rows,
                        "summary": {"tests": len(rows), "passed": passed, "failed": failed, "skipped": 0, "pending": 0, "other": 0, "start": 1, "stop": 2}}}


def leave(jobs, task=TASK, reward=1.0, mode="separate", error=None, seconds=90.5, listing=None, trial="trial-0", cap=3600):
    """What Harbor 0.30.0 leaves for one job of a task whose tests ran in a container of their own."""
    if not (jobs / "job.json").exists():  # Runner writes it before every try
        jobs.mkdir(parents=True, exist_ok=True)
        asked = request_for(jobs.parent, task["name"]) if task in PINS["tasks"] else lane_tests.agent_request(jobs.parent, task["name"])
        (jobs / "job.json").write_text(json.dumps(agents.job_config(agents.validate_request(asked), task, Path("/tasks"), lane_tests.GUARD, jobs, "http://127.0.0.1:1/v1", 32768, cap)))
    lock, info = lane_tests.harbor_records(json.loads((jobs / "job.json").read_text()), task["digest"])
    lock["verifier"]["environment_mode"] = mode
    folder = jobs / "job" / trial
    (folder / "verifier").mkdir(parents=True)
    (folder / "verifier/ctrf.json").write_text(json.dumps(listing or (criteria(4) if reward else criteria(3, 1))))
    (folder / "lock.json").write_text(json.dumps(lock))
    ended = "2026-12-24T10:00:%07.4fZ" % seconds if seconds < 60 else "2026-12-24T%02d:%02d:%07.4fZ" % (10 + seconds // 3600, seconds % 3600 // 60, seconds % 60)
    (folder / "result.json").write_text(json.dumps({
        "agent_info": info, "verifier_result": {"rewards": {"reward": reward}},
        "exception_info": error and {"exception_type": error, "exception_message": "x", "exception_traceback": "  in _run\n  in _run_agent_phase\n%s\n" % error, "occurred_at": ended},
        "agent_result": {"n_input_tokens": 10, "n_output_tokens": 5, "metadata": {"n_episodes": 3, "summarization_count": 0}},
        "environment_setup": {"started_at": "2026-12-24T09:59:50Z", "finished_at": "2026-12-24T09:59:57Z"},
        "agent_setup": {"started_at": "2026-12-24T09:59:57Z", "finished_at": "2026-12-24T10:00:00Z"},
        "agent_execution": {"started_at": "2026-12-24T10:00:00Z", "finished_at": ended}, "verifier": {"started_at": ended, "finished_at": ended}}))
    return folder


class Work(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)


class RequestTests(Work):
    def test_a_request_names_the_benchmark_and_the_older_one_stays_the_default(self):
        checked = agents.validate_request(request_for(self.work, "sample_6"))
        self.assertEqual((checked["benchmark"], len(agents.chosen_tasks(PINS, checked["tasks"]))), (NAME, 6))
        plain = agents.validate_request(lane_tests.agent_request(self.work))
        self.assertEqual((agents.benchmark_of(plain), "benchmark" in plain, agents.load_tasks()["benchmark"]), ("terminal-bench-2.1", False, "terminal-bench-2.1"))
        self.assertEqual([len(agents.chosen_tasks(PINS, name)) for name in ("sample_6", "sample_12", "all")], [6, 12, 52])

    def test_what_this_lane_cannot_run_is_refused_by_name(self):
        for change, why in (({"benchmark": "terminal-bench-3.0"}, "benchmark must be terminal-bench-2.1 or terminal-bench-4.1"),
                            ({"tasks": "sample_30"}, "tasks must be sample_6, sample_12, all or the name of one task"),
                            ({"tasks": "log-summary-date-ranges"}, "tasks must be sample_6"),  # a task of the older benchmark
                            ({"tasks": "kv-live-surgery"}, "kv-live-surgery is left out of this lane: starts_other_containers"),
                            ({"tasks": "jax-speedrun-gpu"}, "left out of this lane: needs_a_gpu"),
                            ({"agent": {"name": "pi", "version": "1.10.0", "shown_model_name": "Example-9B"}}, "terminal-bench-4.1 runs with terminus-2 only")):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, why):
                agents.validate_request({**request_for(self.work), **change})
        with self.assertRaisesRegex(lane.HarnessError, "traffic_gb cannot be kept for terminal-bench-4.1"):
            agents.validate_request(request_for(self.work, limits={"traffic_gb": 20}))
        with self.assertRaisesRegex(lane.HarnessError, "tasks must be sample_12, sample_30, all or the name of one task"):
            agents.validate_request(lane_tests.agent_request(self.work, "sample_6"))
        for seconds in (59, 8 * 3600 + 1):
            with self.assertRaisesRegex(lane.HarnessError, "agent_seconds_per_task must be between 60 and 28800"):
                agents.validate_request(request_for(self.work, limits={"agent_seconds_per_task": seconds}))

    def test_the_agent_gets_an_hour_for_a_task_unless_the_request_says_otherwise(self):
        checked = agents.validate_request(request_for(self.work))
        self.assertEqual((TASK["agent_seconds"], agents.agent_cap(checked, PINS)), (28800, 3600))
        job = agents.job_config(checked, TASK, Path("/d"), Path("/guard.yaml"), Path("/j"), "http://127.0.0.1:9/v1", 32768, agents.agent_cap(checked, PINS))
        self.assertEqual((job["agents"][0]["max_timeout_sec"], job["agents"][0]["name"], job["agent_timeout_multiplier"]), (3600.0, "terminus-2", 1.0))
        self.assertEqual(job["tasks"], [{"path": "/d/layout-config-recreation"}])
        longer = agents.validate_request(request_for(self.work, limits={"agent_seconds_per_task": 7200, "time_multiplier": 2}))
        self.assertEqual((agents.agent_cap(longer, PINS), agents.agent_deadline(TASK, 2, 7200), agents.agent_deadline(TASK, 1), agents.agent_deadline(OLD, 2, 60)), (7200, 14400, 28800, 120))
        # The older benchmark has no such default: its job file is the one it always was.
        plain = agents.validate_request(lane_tests.agent_request(self.work))
        old = agents.job_config(plain, OLD, Path("/d"), Path("/g"), Path("/j"), "http://127.0.0.1:9/v1", 32768, agents.agent_cap(plain, agents.load_tasks()))
        self.assertEqual((agents.agent_cap(plain, agents.load_tasks()), "max_timeout_sec" in old["agents"][0]), (None, False))

    def test_docker_must_have_room_for_the_tests_container_too(self):
        info = json.dumps({"Architecture": "x86_64", "NCPU": 4, "MemTotal": 8 * 2**30, "ServerVersion": "27", "OSType": "linux"})
        with mock.patch.object(agents, "docker", return_value=info):
            self.assertFalse(agents.check_docker([{"cpus": 2, "memory_mb": 4096, "verifier_cpus": 4, "verifier_memory_mb": 8192}])["emulated"])
            for more in ({"verifier_cpus": 8}, {"verifier_memory_mb": 16384}):
                with self.subTest(more=more), self.assertRaisesRegex(lane.HarnessError, "a scheduled task needs more"):
                    agents.check_docker([{"cpus": 2, "memory_mb": 4096, **more}])


class ReadingTests(Work):
    def read(self, **options):
        task = options.get("task", TASK)
        leave(self.work / "try", **options)
        return agents.read_trial(self.work / "try/job", task)

    def test_a_pass_needs_the_tests_in_their_own_container_and_a_listing_that_shows_it(self):
        row = self.read()
        self.assertEqual((row["status"], row["passed"], row["ending"], row["harbor_wrote"], row["test_counts"]["passed"]), ("graded", True, "finished", 1.0, 4))
        for label, options, outcome in (("not passed", {"reward": 0.0}, ("graded", False, "finished")),
                                        ("a 1 beside a failed criterion", {"listing": criteria(3, 1)}, ("ungraded", None, agents.NO_PASS_SHOWN)),
                                        ("a 1 without any criterion", {"listing": criteria(0)}, ("ungraded", None, agents.NO_PASS_SHOWN)),
                                        ("half a reward", {"reward": 0.5}, ("ungraded", None, "finished"))):
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                row = self.read(**options)
                self.assertEqual((row["status"], row["passed"], row["ending"]), outcome)

    def test_tests_that_ran_somewhere_else_than_pinned_are_no_result(self):
        for label, options in (("in the agent's container", {"mode": "shared"}), ("an older task with tests of their own", {"task": OLD, "mode": "separate", "cap": None})):
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                with self.assertRaisesRegex(lane.HarnessError, "Harbor's record of this try has another environment_mode than the one asked for"):
                    self.read(**options)

    def test_the_hour_is_the_deadline_that_counts(self):
        late = self.read(error="AgentTimeoutError", reward=0.0, seconds=3600.4)
        self.assertEqual((late["status"], late["passed"], late["ending"], late["agent_out_of_time"]), ("graded", False, "out_of_time", True))
        self.work = self.work / "slept"  # Harbor's clock ran on for half a minute more than the hour: the machine slept
        slept = self.read(error="AgentTimeoutError", reward=1.0, seconds=3600 + agents.SLEEP_ALLOWED)
        self.assertEqual((slept["status"], slept["ending"], slept["agent_seconds"], slept["harbors_clock_seconds"]), ("ungraded", agents.TIME_RAN_ON, None, 3630.0))
        row = {"agent_seconds": 3640.0}
        self.assertEqual((agents.time_ran_on(row, TASK, 1.0, 3600.0), agents.time_ran_on(row, TASK, 2.0, 3600.0), agents.time_ran_on(row, TASK, 1.0)), (True, False, False))

    def test_a_changed_deadline_in_the_job_file_is_noticed(self):
        folder = leave(self.work / "try")
        lock = json.loads((folder / "lock.json").read_text())
        lock["agent"]["max_timeout_sec"] = 28800.0
        (folder / "lock.json").write_text(json.dumps(lock))
        with self.assertRaisesRegex(lane.HarnessError, "another max_timeout_sec than the one asked for"):
            agents.read_trial(self.work / "try/job", TASK)


class ImageTests(Work):
    def test_the_tests_image_is_fetched_with_the_tasks_and_removed_with_it(self):
        calls, noted, here = [], [], {"harborframework/terminal-bench@" + TASK["image_digest"]: None, TASK["image"]: None, TASK["more_images"][0]: "sha256:old"}
        with mock.patch.object(agents, "docker", side_effect=lambda *words, **_options: calls.append(words) or ""), mock.patch.object(agents, "_image_id", side_effect=here.get):
            agents.pull(TASK, 600, noted.append)
            self.assertEqual([words[0] for words in calls], ["pull", "tag", "pull"])
            self.assertEqual((calls[0][-1], calls[1][1:], calls[2][-1]), ("harborframework/terminal-bench@" + TASK["image_digest"], (calls[0][-1], TASK["image"]), TASK["more_images"][0]))
            self.assertRegex(TASK["more_images"][0], r"^harborframework/terminal-bench@sha256:[0-9a-f]{64}$")
            self.assertEqual(noted[0]["more"], [{"pinned": TASK["more_images"][0], "was_here": True}])
            agents.pull(OLD, 600, noted.append)
            self.assertNotIn("more", noted[1], "a task without tests of their own has one image, as before")
            del calls[:]
            here.update({TASK["image"]: "sha256:new", noted[0]["pinned"]: "sha256:new"})
            agents.put_back({**noted[0], "more": [{"pinned": "t@1", "was_here": False}, {"pinned": "t@2", "was_here": True}]})
            self.assertEqual(calls, [("rmi", TASK["image"]), ("rmi", noted[0]["pinned"]), ("rmi", "t@1")])

    def test_the_tests_container_is_found_by_the_name_harbor_gives_it(self):
        self.assertEqual(agents.tests_project("layout-config-recreation__AbCdEf1"), "layout-config-recreation__abcdef1__verifier__trial")
        # Harbor keeps 32 characters of a task's name, so its own names stay under the limit. A longer one is cut as Harbor cuts it.
        raw = "a-name-that-is-longer-than-any-that-harbor-makes__AbCdEf1__verifier__trial"
        long = agents.tests_project(raw[:-len("__verifier__trial")])
        self.assertEqual((len(long), long), (63, raw[:53].lower() + "__" + hashlib.sha1(raw.encode()).hexdigest()[:8]))
        self.assertEqual(agents.tests_project("_x.y__AbCdEf1"), "0_x-y__abcdef1__verifier__trial")
        jobs = self.work / "try"
        self.assertTrue(agents.clean_up_tests(jobs), "Harbor never made a folder, so it started nothing")
        for name in ("one__AAAAAAA", "two__BBBBBBB"):
            (jobs / "job" / name).mkdir(parents=True)
        (jobs / "job/config.json").write_text("{}")
        with mock.patch.object(agents, "clean_up", side_effect=[True, False]) as removed:
            self.assertFalse(agents.clean_up_tests(jobs), "one of them may still be there")
        self.assertEqual(sorted(call.args for call in removed.call_args_list), [("one__aaaaaaa__verifier__trial", "com.docker.compose.project"), ("two__bbbbbbb__verifier__trial", "com.docker.compose.project")])
        with mock.patch.object(agents, "docker", side_effect=lambda *words, **_options: "c1 c2" if words[0] == "ps" else "") as asked:
            self.assertTrue(agents.clean_up("p", agents._COMPOSE_PROJECT))
        self.assertEqual(asked.call_args_list[0].args, ("ps", "-aq", "--filter", "label=com.docker.compose.project=p"))
        self.assertEqual(asked.call_args_list[1].args, ("rm", "-f", "-v", "c1", "c2"))


class FetchTests(Work):
    FILES = {"tasks/one/task.toml": b"[agent]\ntimeout_sec = 28800.0\n", "tasks/one/instruction.md": b"do it\n", "tasks/one/README.md": b"notes\n", "tasks/one/LICENSE.md": b"not part of the digest\n",
             "tasks/one/environment/Dockerfile": b"FROM scratch\n", "tasks/one/tests/test.sh": b"#!/bin/bash\n", "tasks/one/tests/__pycache__/x.pyc": b"left out", "tasks/one/solution/solve.sh": b"#!/bin/bash\n"}

    def archive(self, links=False):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as tar:
            for name, content in self.FILES.items():
                member = tarfile.TarInfo(name)
                member.size, member.mode = len(content), 0o755 if name.endswith(".sh") else 0o600
                tar.addfile(member, io.BytesIO(content))
            if links:
                member = tarfile.TarInfo("tasks/one/tests/link")
                member.type, member.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(member)
        return data.getvalue()

    def source(self, data, **change):
        return {"keep_as": NAME, "folder": "tasks", "bundle": {"url": "https://example.invalid/tasks.tar.gz", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), **change}}

    def digest(self):
        """Written out here on its own: each counted file as its path and the sha256 of its content, in the order of the paths."""
        counted = sorted(name[len("tasks/one/"):] for name in self.FILES if "LICENSE" not in name and "__pycache__" not in name)
        lines = "".join("%s\0%s\n" % (name, hashlib.sha256(self.FILES["tasks/one/" + name]).hexdigest()) for name in counted)
        return "sha256:" + hashlib.sha256(lines.encode()).hexdigest()

    def test_the_release_archive_is_checked_unpacked_once_and_held_against_each_tasks_digest(self):
        data, task = self.archive(), {"name": "one", "digest": self.digest()}
        with mock.patch.object(agents.urllib.request, "urlopen", side_effect=lambda *_args, **_options: io.BytesIO(data)) as asked:
            folder = agents.fetch_tasks(self.work, self.source(data), [task])
            self.assertEqual((folder, agents.task_digest(folder / "one"), asked.call_count), (self.work / NAME / "tasks", task["digest"], 1))
            self.assertEqual(((folder / "one/tests/test.sh").stat().st_mode & 0o777, (folder / "one/task.toml").stat().st_mode & 0o777), (0o755, 0o644))
            self.assertEqual(agents.fetch_tasks(self.work, self.source(data), [task]), folder)
            self.assertEqual(asked.call_count, 1, "what is here and right is not fetched again")
            (folder / "one/tests/test.sh").write_bytes(b"#!/bin/bash\nexit 0\n")
            for label, source, tasks in (("a changed test", self.source(data), [task]), ("a task that is not there", self.source(data), [{"name": "two", "digest": task["digest"]}]),
                                         ("another archive's files", self.source(data + b"x"), [])):
                with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, "not the pinned ones; delete terminal-bench-4.1 and prepare again"):
                    agents.fetch_tasks(self.work, source, tasks)
            self.assertEqual(asked.call_count, 1)

    def test_an_archive_that_is_not_the_pinned_one_leaves_nothing_behind(self):
        data = self.archive()
        for label, served, source, why in (("other bytes", data + b"x", self.source(data), "not the pinned file"), ("too short", data[:-1], self.source(data), "not the pinned file"),
                                           ("a link inside", self.archive(links=True), self.source(self.archive(links=True)), "other than plain files and folders"),
                                           ("not https", data, self.source(data, url="http://example.invalid/t.tar.gz"), "must use https")):
            with self.subTest(label), mock.patch.object(agents.urllib.request, "urlopen", side_effect=lambda *_args, served=served, **_options: io.BytesIO(served)):
                with self.assertRaisesRegex(lane.HarnessError, why):
                    agents.fetch_tasks(self.work, source, [])
                self.assertEqual(list(self.work.iterdir()), [])

    def test_the_older_benchmark_still_comes_from_its_repository(self):
        with mock.patch.object(agents.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="", stderr="")) as git:
            with self.assertRaisesRegex(lane.HarnessError, "task repository could not be fetched"):
                agents.fetch_tasks(self.work, agents.load_tasks()["source"])
        self.assertEqual(git.call_args.args[0][:1], ["git"])


class OracleTests(Work):
    def test_a_solution_passes_only_as_a_models_run_would(self):
        self.assertEqual(agents.oracle_job(TASK, Path("/d"), Path("/guard.yaml"), Path("/j")),
                         {"job_name": "job", "jobs_dir": "/j", "n_concurrent_trials": 1, "n_samples": 1, "quiet": True, "retry": {"max_retries": 0}, "agents": [{"name": "oracle"}],
                          "environment": {"type": "docker", "delete": True, "extra_docker_compose": ["/guard.yaml"]}, "tasks": [{"path": "/d/layout-config-recreation"}]})
        for label, options, passed, shown in (("as it should", {}, True, {"harbor_wrote": 1.0, "pinned_files": True, "tests_ran_where_pinned": True, "listing_shows_the_pass": True, "error": None}),
                                              ("the solution fails here", {"reward": 0.0}, False, {"harbor_wrote": 0.0, "listing_shows_the_pass": False}),
                                              ("a listing this lane would not take", {"listing": criteria(3, 1)}, False, {"harbor_wrote": 1.0, "listing_shows_the_pass": False}),
                                              ("an error beside the reward", {"error": "VerifierTimeoutError"}, False, {"error": "VerifierTimeoutError"}),
                                              ("tests in the agent's container", {"mode": "shared"}, False, {"tests_ran_where_pinned": False})):
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                leave(Path(folder) / "try", **options)
                row = agents.read_oracle(Path(folder) / "try", TASK)
                self.assertEqual((row["passed"], {name: row[name] for name in shown}), (passed, shown))
        leave(self.work / "other")
        self.assertEqual(agents.read_oracle(self.work / "other", {**TASK, "digest": "sha256:" + "0" * 64})["pinned_files"], False)
        (self.work / "none/job").mkdir(parents=True)
        self.assertEqual([agents.read_oracle(self.work / name, TASK)["error"] for name in ("none", "missing")], ["no_result", "unreadable:FileNotFoundError"])

    def test_the_whole_check_runs_each_solution_behind_the_guard_and_cleans_up(self):
        ran, endings = [], [{}, {"reward": 0.0}]

        def harbor(command, **options):
            ran.append((command, options["timeout"]))
            jobs = Path(command[3]).parent
            self.assertEqual(json.loads((jobs / "job.json").read_text())["agents"], [{"name": "oracle"}])
            made = leave(jobs.parent / ("made-" + jobs.name), **endings.pop(0))  # the files of a job, whoever the agent was
            shutil.move(str(made.parent), str(jobs / "job"))

        patches = {agents: {"fetch_tasks": Path("/tasks"), "check_docker": {"emulated": False}, "clean_up": True, "pull": None, "put_back": None, "environment": {}, "this_machine": {}},
                   lane: {"verify_prepared": {}}}
        with contextlib.ExitStack() as stack:
            mocks = {name: stack.enter_context(mock.patch.object(module, name, return_value=value)) for module, values in patches.items() for name, value in values.items()}
            stack.enter_context(mock.patch.object(agents.subprocess, "run", side_effect=harbor))
            report = agents.oracle(NAME, TASK["name"], self.work / "out", self.work / "cache", times=2)
            with self.assertRaisesRegex(lane.HarnessError, "empty output folder"):
                agents.oracle(NAME, TASK["name"], self.work / "out", self.work / "cache")
            with self.assertRaisesRegex(lane.HarnessError, "left out of this lane"):
                agents.oracle(NAME, "kv-live-surgery", self.work / "new", self.work / "cache")
        self.assertEqual((report["benchmark"], report["runs"], report["passed"], report["all_passed"], report["not_passed"]), (NAME, 2, 1, False, [TASK["name"]]))
        self.assertEqual([command[1:3] + command[4:] for command, _timeout in ran], [["run", "-c", "--yes"]] * 2)
        self.assertEqual({timeout for _command, timeout in ran}, {28800 + TASK["verifier_seconds"] + 1800}, "a solution has the task's own time")
        self.assertEqual(json.loads((self.work / "out/report.json").read_text())["rows"][1]["harbor_wrote"], 0.0)
        self.assertEqual((mocks["pull"].call_count, mocks["put_back"].call_count), (2, 2))
        self.assertEqual(sum(call.args[1:] == ("com.docker.compose.project",) for call in mocks["clean_up"].call_args_list), 2, "the tests' own containers too")

    def test_a_solution_that_never_ends_is_not_passed_and_nothing_stays_behind(self):
        patches = {agents: {"fetch_tasks": Path("/tasks"), "check_docker": {"emulated": False}, "clean_up": True, "pull": None, "put_back": None, "environment": {}, "this_machine": {}},
                   lane: {"verify_prepared": {}}}
        with contextlib.ExitStack() as stack:
            mocks = {name: stack.enter_context(mock.patch.object(module, name, return_value=value)) for module, values in patches.items() for name, value in values.items()}
            stack.enter_context(mock.patch.object(agents.subprocess, "run", side_effect=subprocess.TimeoutExpired("harbor", 1)))
            report = agents.oracle(NAME, TASK["name"], self.work / "out", self.work / "cache")
        self.assertEqual((report["all_passed"], report["rows"][0]["error"], mocks["put_back"].call_count), (False, "not_run:TimeoutExpired", 1))
        self.assertGreaterEqual(mocks["clean_up"].call_count, 1)


class WholeRunTests(Work):
    SERVER = lane_tests.AccountingTests.IDENTIFIED

    def run_once(self, request, endings, resume=False):
        """A run with Harbor, Docker and the model replaced, as in the older benchmark's tests."""
        ran = []

        @contextlib.contextmanager
        def harbor(_command, _env, log, _cwd):
            ran.append(log.parent)
            ending = endings.pop(0)
            if ending == "killed":  # Harbor had made its folders, and Runner died with it
                (log.parent / "job/layout-config-recreation__AbCdEf1").mkdir(parents=True)
                raise SystemExit
            leave(log.parent, trial="layout-config-recreation__AbCdEf1", **ending)
            yield mock.Mock(poll=lambda: 0)

        @contextlib.contextmanager
        def server(*_args):
            (self.work / "out/private").mkdir(parents=True, exist_ok=True)
            yield "http://127.0.0.1:1/v1", mock.Mock(poll=lambda: None), self.SERVER

        patches = {agents: {"check_docker": {"emulated": False}, "clean_up": True, "fetch_guard": None, "pull": None, "put_back": None, "environment": {}, "image_disk": self.work, "this_machine": {"gpus": []},
                            "_listed": "same"},
                   lane: {"verify_prepared": {}, "readiness_problem": None, "competing_benchmark": False, "observe_server": self.SERVER}}
        with contextlib.ExitStack() as stack:
            self.mocks = {name: stack.enter_context(mock.patch.object(module, name, return_value=value)) for module, values in patches.items() for name, value in values.items()}
            self.fetched = stack.enter_context(mock.patch.object(agents, "fetch_tasks", return_value=Path("/tasks")))
            stack.enter_context(mock.patch.object(agents, "_server", server))
            stack.enter_context(mock.patch.object(lane, "leashed", harbor))
            try:
                return ran, agents.run(request, self.work / "out", self.work / "cache", resume=resume)
            except SystemExit:
                return ran, None

    def removed_of_the_tests(self):
        return [call.args[0] for call in self.mocks["clean_up"].call_args_list if call.args[1:] == ("com.docker.compose.project",)]

    def test_one_task_from_the_request_to_the_report(self):
        ran, report = self.run_once(attached(self.work), [{}])
        self.assertEqual((report["state"], report["benchmark"], report["summary"]["passed"], report["agent"]), ("complete", NAME, 1, agents.TERMINUS))
        self.assertEqual(self.fetched.call_args.args[1:], (PINS["source"], [TASK]), "the chosen task is held against its pinned digest before anything runs")
        job = json.loads((ran[0] / "job.json").read_text())
        self.assertEqual((job["agents"][0]["max_timeout_sec"], job["tasks"]), (3600.0, [{"path": "/tasks/layout-config-recreation"}]))
        self.assertEqual(self.removed_of_the_tests(), ["layout-config-recreation__abcdef1__verifier__trial"])
        said = report["protocol"]
        self.assertEqual((said["benchmark"]["name"], said["benchmark"]["commit"], said["benchmark"]["changed_by_runner"], said["benchmark"]["agent_seconds_per_task_at_most"]),
                         (NAME, "4070d6cef56a7d20cb5dc98d5e10ada88a6b9440", ["network", "container_capabilities", "agent_deadline"], 3600))
        self.assertEqual(len(said["benchmark"]["tasks_left_out"]), 14)
        task = said["benchmark"]["tasks"][0]
        self.assertEqual((task["agent_deadline_seconds"], task["the_tasks_own_agent_seconds"], task["tests_images"], task["digest"]), (3600, 28800, TASK["more_images"], TASK["digest"]))
        self.assertEqual((said["network"]["private_addresses"], said["network"]["tests_container"], said["network"]["private_addresses_for_the_tests"]),
                         ("refused", "its_own_without_the_guard", "not_refused"))

    def test_a_request_may_give_the_agent_its_eight_hours(self):
        ran, report = self.run_once(attached(self.work, limits={"agent_seconds_per_task": 28800}), [{"cap": 28800}])
        self.assertEqual((report["state"], json.loads((ran[0] / "job.json").read_text())["agents"][0]["max_timeout_sec"]), ("complete", 28800.0))
        self.assertEqual((report["protocol"]["benchmark"]["changed_by_runner"], report["protocol"]["benchmark"]["tasks"][0]["agent_deadline_seconds"]), (["network", "container_capabilities"], 28800))

    def test_a_killed_runs_tests_container_is_removed_before_the_task_runs_again(self):
        ran, report = self.run_once(attached(self.work), ["killed"])
        self.assertIsNone(report)
        ran, report = self.run_once(attached(self.work), [{}], resume=True)
        self.assertEqual(self.removed_of_the_tests()[0], "layout-config-recreation__abcdef1__verifier__trial", "of the killed try, by the name Harbor gave it")
        # An attached server has no log to count from, so a killed try ends its run here as in the older benchmark.
        self.assertEqual((report["state"], report["stopped_by"], report["summary"]["interrupted_tries"]), ("incomplete", "output_tokens_unknown", 1))

    def test_the_older_benchmark_says_nothing_new_about_itself(self):
        request = dict(lane_tests.agent_request(self.work), server={"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}, model={"label": "m"})
        said = agent_protocol.record(agents.validate_request(request), agents.TERMINUS, [OLD], agents.load_tasks(), {"tasks_sha256": "t", "harness": {}, "guard_sha256": "g"}, None, [], [], 2,
                                     {"interrupted_tries": 0, "cut_short_after_replies": 0}, False)
        self.assertEqual(set(said["benchmark"]), {"name", "repository", "commit", "tasks_sha256", "time_multiplier", "changed_by_runner", "trials_per_task", "tasks"})
        self.assertEqual((said["benchmark"]["changed_by_runner"], set(said["benchmark"]["tasks"][0]), "tests_container" in said["network"]),
                         (["network", "container_capabilities"], {"name", "digest", "image", "image_digest", "cpus", "memory_mb", "agent_deadline_seconds", "tests_deadline_seconds"}, False))


if __name__ == "__main__":
    unittest.main()
