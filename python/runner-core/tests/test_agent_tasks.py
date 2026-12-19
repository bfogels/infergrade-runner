"""Agent-task lane. The opt-in half needs Docker on Linux, the prepared Harbor and a stand-in model server."""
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
            "server": dict(base["server"], context_tokens=16384),
            "limits": {"turns_per_task": 2, "output_tokens_per_reply": 512, "total_output_tokens": 100000, "wall_seconds": 900, "time_multiplier": 1,
                       "free_disk_gb": 5, **(limits or {})}}


class AccountingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def trial(self, digest=TASK["digest"], error=None, rewards=({"reward": 1.0}), turns=3, copies=1):
        job = self.work / "job"
        shutil.rmtree(job, ignore_errors=True)
        for n in range(copies):
            folder = job / ("trial-%d" % n)
            folder.mkdir(parents=True)
            (folder / "lock.json").write_text(json.dumps({"task": {"digest": digest}}))
            (folder / "result.json").write_text(json.dumps({
                "exception_info": error and {"exception_type": error, "exception_message": "secret /srv/x"}, "verifier_result": {"rewards": rewards},
                "agent_result": {"n_input_tokens": 10, "n_output_tokens": 5, "metadata": {"n_episodes": turns, "summarization_count": 0}},
                "agent_execution": {"started_at": "2026-12-19T10:00:00Z", "finished_at": "2026-12-19T10:01:30.5Z"}, "verifier": None}))
        return agents.read_trial(job, TASK)

    def test_only_a_trial_whose_tests_ran_counts(self):
        for change, status, passed, ending in (
                ({}, "graded", True, "finished"), ({"rewards": {"reward": 0}}, "graded", False, "finished"),
                ({"error": "AgentTimeoutError", "rewards": {"reward": 0.0}}, "graded", False, "out_of_time"),
                ({"error": "AgentTimeoutError"}, "graded", True, "out_of_time"), ({"error": "VerifierTimeoutError"}, "ungraded", None, "error:VerifierTimeoutError"),
                ({"error": "bad /srv/name"}, "ungraded", None, "error"), ({"rewards": None}, "ungraded", None, "finished"),
                ({"rewards": {"reward": 0.5}}, "ungraded", None, "finished"), ({"rewards": {"reward": 1, "x": 1}}, "ungraded", None, "finished"),
                ({"turns": 0}, "ungraded", None, "finished"), ({"copies": 0}, "ungraded", None, "no_result"), ({"copies": 2}, "ungraded", None, "no_result")):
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
                                ({"limits": dict(good["limits"], turns_per_task=0)}, "turns_per_task"), ({"limits": dict(good["limits"], output_tokens_per_reply=9000)}, "two replies"),
                                ({"server": {"mode": "attach", "url": "http://10.0.0.1/v1"}}, "")):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, message):
                agents.validate_request({**good, **change})
        job = agents.job_config(agents.validate_request(good), TASK, Path("/d"), Path("/guard.yaml"), Path("/j"), "http://127.0.0.1:9/v1")
        agent, settings = job["agents"][0], lane.generation_config(agents._as_panel(good))
        self.assertEqual((agent["name"], agent["base_url"], job["retry"], job["tasks"]), ("terminus-2", "http://127.0.0.1:9/v1", {"max_retries": 0}, [{"path": "/d/log-summary-date-ranges"}]))
        self.assertEqual(agent["kwargs"]["llm_call_kwargs"]["extra_body"], settings["extra_body"])
        self.assertEqual(job["environment"]["extra_docker_compose"], ["/guard.yaml"])

    def test_the_server_log_must_cover_the_agents_tokens(self):
        panel = agents._as_panel(agent_request(self.work))
        evidence = {"lengths": [5], "samplers": [], "sampler_chains": []}
        self.assertEqual(agents._evidence_problem(panel, evidence, {"output_tokens": 9}, 5), "server_log_does_not_account_for_every_reply")
        self.assertEqual(agents._evidence_problem(panel, evidence, {"output_tokens": 5}, 5), "server_used_another_sampler")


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
        env = dict(os.environ, INFERGRADE_AGENT_RUN="guard-test")
        compose = ["docker", "compose", "-p", "guard-test", "-f", str(self.work / "base.yaml")]
        probe = "import socket,sys\ntry:\n socket.create_connection((sys.argv[1],int(sys.argv[2])),5); print('open')\nexcept OSError: print('closed')"
        with socket.socket() as listener:
            listener.bind(("0.0.0.0", 0))
            listener.listen()
            port = str(listener.getsockname()[1])

            def reach(files):
                try:
                    subprocess.run([*compose, *files, "up", "-d", "--wait"], env=env, check=True, capture_output=True, text=True)
                    gateway = agents.docker("network", "inspect", "guard-test_default", "--format", "{{(index .IPAM.Config 0).Gateway}}")
                    places = ((gateway, port), ("1.1.1.1", "443"), ("pypi.org", "443"))
                    results = [subprocess.run([*compose, *files, "exec", "-T", "main", "python", "-c", probe, *place], env=env, capture_output=True, text=True).stdout.strip() for place in places]
                    flush = subprocess.run([*compose, *files, "exec", "-T", "main", "python", "-c",
                                            "print(next(l for l in open('/proc/self/status') if l.startswith('CapEff')))"], env=env, capture_output=True, text=True).stdout
                    return results, int(flush.split()[1], 16) >> 12 & 1  # bit 12 is NET_ADMIN
                finally:
                    subprocess.run([*compose, *files, "down", "-t", "1"], env=env, capture_output=True)
            self.assertEqual(reach([]), (["open", "open", "open"], 0), "without the guard this machine is reachable")
            self.assertEqual(reach(["-f", str(guard)]), (["closed", "open", "open"], 0))

    def test_reference_solutions_still_pass_behind_the_guard(self):
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "harbor"), self.cache)
        dataset = agents.fetch_tasks(home, PINS["source"])
        for task in (TASK, next(task for task in PINS["tasks"] if task["name"] == "regex-log")):
            jobs = self.work / task["name"]
            (self.work / "home").mkdir(exist_ok=True)
            jobs.mkdir()
            agents.pull(task, 600)
            job = agents.job_config(agents.validate_request(agent_request(self.work)), task, dataset, lane._resources() / "agent_tasks/network-guard.yaml", jobs, "http://127.0.0.1:9/v1")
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
        self.assertEqual((row["status"], row["turns"], second["attempts"]), ("graded", 2, 2))
        self.assertGreater(row["unreadable_replies"], 0)
        self.assertEqual(self.left(), ["", ""])
        self.assertNotIn(str(self.work), json.dumps(second))

    def wait_for_request(self, request):
        path = Path(request["model"]["path"] + ".requests")
        while not path.exists():
            time.sleep(0.2)


if __name__ == "__main__":
    unittest.main()
