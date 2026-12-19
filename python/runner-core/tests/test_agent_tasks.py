"""Agent-task lane. The opt-in half needs Docker on Linux, the prepared Harbor and a stand-in model server."""
import contextlib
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


def agent_request(work, tasks="log-summary-date-ranges", trials=1, limits=None, **behavior):
    base = make_request(work, **behavior)
    return {"request_version": agents.REQUEST_VERSION, "tasks": tasks, "trials": trials, "protocol": "paired_v1", "model": base["model"],
            "server": dict(base["server"], context_tokens=32768),
            "limits": {"turns_per_task": 2, "output_tokens_per_reply": 512, "total_output_tokens": 100000, "wall_seconds": 900, "time_multiplier": 1,
                       "free_disk_gb": 5, **(limits or {})}}


class AccountingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def trial(self, digest=TASK["digest"], error=None, rewards=({"reward": 1.0}), turns=3, copies=1, tests=4):
        self.trial_into(self.work / "job", digest, error, rewards, turns, copies, tests)
        return agents.read_trial(self.work / "job", TASK)

    def trial_into(self, job, digest=TASK["digest"], error=None, rewards=({"reward": 1.0}), turns=3, copies=1, tests=4):
        shutil.rmtree(job, ignore_errors=True)
        for n in range(copies):
            folder = job / ("trial-%d" % n)
            folder.mkdir(parents=True)
            (folder / "verifier").mkdir()
            if tests is not None:
                (folder / "verifier/ctrf.json").write_text(json.dumps({"results": {"summary": {"tests": tests}}}))
            (folder / "lock.json").write_text(json.dumps({"task": {"digest": digest}}))
            (folder / "result.json").write_text(json.dumps({
                "exception_info": error and {"exception_type": error, "exception_message": "secret /srv/x"}, "verifier_result": {"rewards": rewards},
                "agent_result": {"n_input_tokens": 10, "n_output_tokens": 5, "metadata": {"n_episodes": turns, "summarization_count": 0}},
                "agent_execution": {"started_at": "2026-12-19T10:00:00Z", "finished_at": "2026-12-19T10:01:30.5Z"}, "verifier": None}))

    def test_only_a_trial_whose_tests_ran_counts(self):
        for change, status, passed, ending in (
                ({}, "graded", True, "finished"), ({"rewards": {"reward": 0}}, "graded", False, "finished"),
                ({"error": "AgentTimeoutError", "rewards": {"reward": 0.0}}, "graded", False, "out_of_time"),
                ({"error": "AgentTimeoutError"}, "graded", True, "out_of_time"), ({"error": "VerifierTimeoutError"}, "ungraded", None, "error:VerifierTimeoutError"),
                ({"error": "bad /srv/name"}, "ungraded", None, "error"), ({"rewards": None}, "ungraded", None, "finished"),
                ({"rewards": {"reward": 0.5}}, "ungraded", None, "finished"), ({"rewards": {"reward": 1, "x": 1}}, "ungraded", None, "finished"),
                ({"turns": 0}, "ungraded", None, "finished"), ({"copies": 0}, "ungraded", None, "no_result"),
                ({"rewards": {"reward": 0}, "tests": None}, "ungraded", None, "tests_did_not_start"), ({"tests": 0}, "graded", True, "finished"), ({"tests": "x"}, "ungraded", None, "tests_did_not_start"), ({"copies": 2}, "ungraded", None, "no_result")):
            with self.subTest(change=change):
                row = self.trial(**change)
                self.assertEqual((row["status"], row["passed"], row["ending"]), (status, passed, ending))
                self.assertNotIn("srv", json.dumps(row))
        self.assertEqual(self.trial()["agent_seconds"], 90.5)
        with self.assertRaisesRegex(lane.HarnessError, "other files"):
            self.trial(digest="sha256:other")

    def test_no_score_unless_every_trial_was_graded(self):
        def row(task, passed, status="graded"):
            return {"task": task, "status": status, "passed": passed, "ending": "finished", "output_tokens": 5}
        full = agents.summarize([row("a", True), row("b", False)], 2)
        self.assertEqual((full["passed"], full["rate"], full["output_tokens"]), (1, 0.5, 10))
        self.assertIsNotNone(full["wilson_95"])
        self.assertIsNone(agents.summarize([row("a", True), row("a", False)], 2)["wilson_95"])
        for rows in ([row("a", True)], [row("a", True), row("b", None, "ungraded")], []):
            self.assertIsNone(agents.summarize(rows, 2)["passed"])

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

    def test_the_server_log_must_cover_the_agents_tokens(self):
        panel = agents._as_panel(agent_request(self.work))

        def problem(lengths, reported, logged):
            return agents._evidence_problem(panel, {"lengths": lengths, "samplers": [], "sampler_chains": []}, {"output_tokens": reported, "server_output_tokens": logged})
        self.assertEqual(problem([5], 9, 5), "server_log_does_not_account_for_every_reply")
        self.assertEqual(problem([5], 5, 5), "server_used_another_sampler")
        self.assertIsNone(problem([], 0, 0), "out of time before the first reply ended")

    def test_a_failed_start_counts_as_0_only_with_evidence_against_the_agent(self):
        row = {"task": "a", "trial": 0, "status": "ungraded", "passed": None, "ending": "tests_did_not_start"}
        started = {"task": "b", "trial": 0, "status": "graded", "passed": False, "ending": "finished"}
        for label, record, reachable, status in (
                ("first time", {"set_aside": [], "trials": [started]}, True, "ungraded"),
                ("another trial's failure", {"set_aside": [dict(row, trial=1), dict(row, task="c")], "trials": [started]}, True, "ungraded"),
                ("another reason before", {"set_aside": [dict(row, ending="error")], "trials": [started]}, True, "ungraded"),
                ("nothing ever started here", {"set_aside": [row], "trials": [dict(row, task="c", status="graded")]}, True, "ungraded"),
                ("the network is down", {"set_aside": [row], "trials": [started]}, False, "ungraded"),
                ("twice, and the tools are reachable", {"set_aside": [row], "trials": [started]}, True, "graded")):
            with self.subTest(label):
                self.assertEqual(agents.settled(row, record, lambda: reachable)["status"], status)
                self.assertEqual(agents.settled(dict(row, ending="error"), record, lambda: reachable)["status"], "ungraded")
        summary = agents.summarize([dict(row, status="graded", passed=False), started], 2, [row])
        self.assertEqual((summary["run_again"], summary["counted_as_0"], summary["passed"]), (1, 1, 0))

    def test_an_ungraded_trial_gets_one_more_try_and_a_graded_one_none(self):
        """The whole run, with Harbor, Docker and the model replaced."""
        request = dict(agent_request(self.work), server={"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}, model={"label": "m"})
        endings, ran = ["VerifierTimeoutError"] * 5, []

        @contextlib.contextmanager
        def harbor(_command, _env, log, _cwd):
            ran.append(1)
            self.trial_into(log.parent / "job", error=endings.pop(0) if endings else None)
            yield mock.Mock(poll=lambda: 0)

        @contextlib.contextmanager
        def server(*_args):
            yield "http://127.0.0.1:1/v1", None, {"context_tokens_per_slot": 65536}

        patches = {agents: {"fetch_tasks": self.work, "check_docker": {"emulated": False}, "clean_up": None, "pull": None, "put_back": None, "environment": {}},
                   lane: {"verify_prepared": {}, "readiness_problem": None, "competing_benchmark": False, "_replaced": False}}
        with contextlib.ExitStack() as stack:
            for module, values in patches.items():
                for name, value in values.items():
                    stack.enter_context(mock.patch.object(module, name, return_value=value))
            stack.enter_context(mock.patch.object(agents, "_server", server))
            stack.enter_context(mock.patch.object(lane, "leashed", harbor))
            reports = [agents.run(request, self.work / "out", self.work / "cache", resume=n > 0) for n in range(4)]
        self.assertEqual(len(ran), agents.MAX_TRIES)
        self.assertEqual([(r["state"], r["summary"]["passed"], r["summary"]["run_again"]) for r in reports], [("incomplete", None, 0)] + [("incomplete", None, 1)] * 3)

    def test_images_are_left_as_they_were(self):
        for was_here, tag_was, expected in ((False, None, [("rmi", "t:1"), ("rmi", "t@x")]), (True, None, []), (True, "sha256:old", [("tag", "sha256:old", "t:1")]),
                                            (False, "sha256:old", [("tag", "sha256:old", "t:1"), ("rmi", "t@x")])):
            calls = []
            with mock.patch.object(agents, "docker", side_effect=lambda *a, **k: calls.append(a) or ""):
                agents.put_back({"pinned": "t@x", "tag": "t:1", "was_here": was_here, "tag_was": tag_was})
            self.assertEqual(calls, expected)
        agents.put_back(None)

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

    def test_the_probe_uses_the_guards_own_image(self):
        self.assertIn(agents._GUARD_IMAGE, (lane._resources() / "agent_tasks/network-guard.yaml").read_text())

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

    def test_the_test_tools_can_be_fetched_from_behind_the_guard(self):
        guard, env = lane._resources() / "agent_tasks/network-guard.yaml", dict(os.environ, INFERGRADE_AGENT_RUN="probe-test", **agents.own_addresses())
        self.assertTrue(agents.test_tools_reachable(guard, env, self.work))
        with mock.patch.object(agents, "_TEST_TOOLS", ("https://unknown.invalid/",)):
            self.assertFalse(agents.test_tools_reachable(guard, env, self.work))
        self.assertEqual(self.left(), ["", ""])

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
