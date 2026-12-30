"""Typed Hub jobs: what is accepted, and that no job runs twice. No network, model or real Hub."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from infergrade import cli, endpoint_performance as perf
from infergrade import experimental_jobs as jobs
from infergrade import public_harness as lane
from with_linux_servers import setUpModule, tearDownModule  # noqa: E402,F401

EXAMPLES = json.loads((Path(__file__).parent / "experimental_jobs_v1.examples.json").read_text())
PANEL_JOB, SPEED_JOB = EXAMPLES["valid"][:2]


class FakeHub:
    """One job and the rules the Hub promises. `lose` drops that many answers after acting on them."""

    def __init__(self, job):
        self.job, self.status, self.claim_id, self.digest, self.lose, self.calls = job, "queued", None, None, 0, []

    def call(self, path, payload):
        action, claim = path.rsplit("/", 1)[1], payload["claim_id"]
        self.calls.append(action)
        status, body = self.act(action, claim, payload)
        if self.lose and action in ("claim", "result"):
            self.lose -= 1
            raise jobs.Unreachable("answer lost")
        return status, body

    def act(self, action, claim, payload):
        if action == "claim":
            self.offer = payload
            ready = payload.get("capability_index", {}).get("options", {}).get("ready") if "model" in self.job else self.job.get("setup", "small-q4") in payload["ready"] + ["other"]
            if (self.status == "queued" and ready) or (self.status == "claimed" and claim == self.claim_id):
                self.status, self.claim_id = "claimed", claim
                return 200, {"job": {"job_id": "job-00000001", "job": self.job}}
            return 200, {"job": None}
        if action == "result" and self.status == "completed" and payload["report_sha256"] == self.digest:
            return 200, self.receipt()
        if self.status != "claimed" or claim != self.claim_id:
            return 409, {}
        if action == "result":
            self.status, self.digest = "completed", payload["report_sha256"]
            return 200, self.receipt()
        self.started = payload.get("started")
        if action in ("release", "fail"):
            self.status = {"release": "queued", "fail": "failed"}[action]
        return 200, {}

    def receipt(self):
        return {"job_id": "job-00000001", "status": self.status, "report_sha256": self.digest}


class ExperimentalJobTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work, self.ran, self.busy = Path(temporary.name), [], None
        self.setups = {"small-q4": {"model": {"label": "m"}, "server": {"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}}}
        for patch in (mock.patch.object(lane, "run", self.panel), mock.patch.object(perf, "run", self.speed), mock.patch.object(jobs.time, "sleep"),
                      mock.patch.object(jobs, "HEARTBEAT_SECONDS", 0.02),
                      mock.patch.object(lane, "readiness_problem", side_effect=lambda *_args: self.busy)):
            patch.start()
            self.addCleanup(patch.stop)
        self.ends, self.during = "finished", lambda: None

    def panel(self, request, output, _cache, resume=False, say=None):
        self.ran.append(("panel", resume))
        output.mkdir(parents=True, exist_ok=True)
        ends, self.ends = self.ends, "finished"
        (output / "run.json").write_text(json.dumps({"state": "complete" if ends == "finished" else "incomplete"}))
        self.during()
        report = {"state": "complete" if ends == "finished" else "incomplete", "attempts": [{"outcome": ends}], "model": request["model"]["label"]}
        (output / "report.json").write_text(json.dumps(report))
        return report

    def speed(self, _request, output, _cache, _say=None):
        self.ran.append(("speed", output.name))
        output.mkdir(parents=True)
        ends, self.ends = self.ends, "finished"
        report = {"state": "complete" if ends == "finished" else "incomplete", "stopped_by": None if ends == "finished" else ends}
        (output / "report.json").write_text(json.dumps(report))
        return report

    def once(self, hub):
        queue = jobs.Queue("http://127.0.0.1:1")
        queue.call = hub.call
        return jobs.work_once(queue, self.setups, self.work / "state", self.work / "cache", lambda line: None)

    def test_shared_examples(self):
        self.assertEqual({job["type"] for job in EXAMPLES["valid"]}, set(jobs.TYPES))  # a copy of the file from before a job type existed proves nothing about it
        for job in EXAMPLES["valid"]:
            jobs.validate_job(job)
        for example in EXAMPLES["invalid"]:
            with self.subTest(example["why"]), self.assertRaises(jobs.JobError):
                jobs.validate_job(example["job"])

    def test_both_kinds_finish_and_are_acknowledged(self):
        for job, ran in ((PANEL_JOB, ("panel", False)), (SPEED_JOB, ("speed", "run-1"))):
            hub, self.ran = FakeHub(job), []
            with tempfile.TemporaryDirectory() as folder:
                self.work = Path(folder)
                self.assertEqual((self.once(hub)["status"], hub.status, self.ran), ("completed", "completed", [ran]))
                self.assertEqual(self.once(hub), {"claimed": False})
                self.assertFalse((self.work / "state/claim.json").exists())

    def test_lost_answers_never_run_a_job_twice(self):
        for job in (PANEL_JOB, SPEED_JOB):
            with self.subTest(job["type"]), tempfile.TemporaryDirectory() as folder:
                self.work, self.ran, hub = Path(folder), [], FakeHub(job)
                hub.lose = 1  # the claim's answer
                with self.assertRaises(jobs.Unreachable):
                    self.once(hub)
                hub.lose = 0
                original = hub.act

                def lose_completions(action, claim, payload):
                    if action == "result" and len(self.ran) and hub.calls.count("result") <= 5:
                        raise jobs.Unreachable("the Hub is down")
                    return original(action, claim, payload)
                hub.act = lose_completions
                self.assertEqual((self.once(hub)["status"], hub.status), ("unconfirmed", "claimed"))
                self.assertEqual((self.once(hub)["status"], hub.status, len(self.ran)), ("completed", "completed", 1))
                hub.act = original

    def test_an_answer_lost_after_the_hub_saved_the_result_is_settled(self):
        hub = FakeHub(PANEL_JOB)
        original = hub.call

        def lose_first_receipt(path, payload):
            answer = original(path, payload)
            if path.endswith("/result") and hub.calls.count("result") == 1:
                raise jobs.Unreachable("answer lost")
            return answer
        hub.call = lose_first_receipt
        self.assertEqual((self.once(hub)["status"], hub.calls.count("result"), len(self.ran)), ("completed", 2, 1))

    def test_a_crash_after_the_run_sends_the_saved_result(self):
        hub = FakeHub(PANEL_JOB)
        with mock.patch.object(jobs.Queue, "complete", side_effect=SystemExit), self.assertRaises(SystemExit):
            self.once(hub)
        self.assertEqual((self.once(hub)["status"], len(self.ran)), ("completed", 1))

    def test_a_crash_before_the_result_was_saved_reuses_a_finished_panel(self):
        hub = FakeHub(PANEL_JOB)
        with mock.patch.object(jobs, "write_json_atomic", side_effect=lambda path, value, **_options: (_ for _ in ()).throw(SystemExit()) if path.endswith("result.json") else Path(path).write_text(json.dumps(value))), \
                self.assertRaises(SystemExit):
            self.once(hub)
        self.assertEqual((self.once(hub)["status"], len(self.ran)), ("completed", 1))

    def test_an_interrupted_panel_goes_back_to_the_queue_and_continues(self):
        hub, self.ends = FakeHub(PANEL_JOB), "interrupted"
        self.assertEqual((self.once(hub)["status"], hub.status), ("interrupted", "queued"))
        self.assertEqual((self.once(hub)["status"], self.ran), ("completed", [("panel", False), ("panel", True)]))

    def test_an_interrupted_timed_run_starts_over_in_a_new_folder(self):
        hub, self.ends = FakeHub(SPEED_JOB), "interrupted"
        self.assertEqual(self.once(hub)["status"], "interrupted")
        self.assertEqual((self.once(hub)["status"], self.ran), ("completed", [("speed", "run-1"), ("speed", "run-2")]))

    def test_a_job_the_hub_took_back_is_stopped_and_not_reported(self):
        hub = FakeHub(PANEL_JOB)

        def taken_back():
            with lane._Stop() as stop:
                hub.status = "cancelled"
                for _ in range(500):
                    if stop.reason:
                        self.ends = "interrupted"
                        return
                    threading.Event().wait(0.01)
        self.during = taken_back
        original = self.panel

        def run(*args, **kwargs):
            report = original(*args, **kwargs)
            return dict(report, state="incomplete", attempts=[{"outcome": "interrupted"}])
        with mock.patch.object(lane, "run", run):
            self.assertEqual((self.once(hub)["status"], hub.status), ("lost", "cancelled"))
        self.assertNotIn("result", hub.calls)

    def test_a_job_cancelled_just_before_its_result_arrives_is_lost_not_failed(self):
        hub = FakeHub(PANEL_JOB)
        self.during = lambda: setattr(hub, "status", "cancelled")
        with mock.patch.object(jobs, "HEARTBEAT_SECONDS", 60):
            self.assertEqual((self.once(hub)["status"], hub.status), ("lost", "cancelled"))
        self.assertNotIn("fail", hub.calls)

    def test_ctrl_c_before_the_run_listens_still_stops_it(self):
        heard = []

        def starts_slowly():
            os.kill(os.getpid(), signal.SIGINT)  # too early: only the worker's own handler is there
            with lane._Stop() as stop:
                for _ in range(500):
                    if stop.reason:
                        heard.append(stop.reason)
                        return
                    threading.Event().wait(0.01)
        self.during = starts_slowly
        self.assertTrue(self.once(FakeHub(PANEL_JOB))["stop"])
        self.assertEqual(heard, ["interrupted"])
        self.assertEqual(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_a_stop_while_the_model_loads_gives_the_job_back(self):
        """The lane hears the signal itself and raises, so the worker has to notice on its own."""
        for taken_back, status, hub_status in ((False, "interrupted", "queued"), (True, "lost", "cancelled")):
            for job, where in ((PANEL_JOB, lane), (SPEED_JOB, perf)):
                with self.subTest(status, job=job["type"]), tempfile.TemporaryDirectory() as folder:
                    self.work, hub = Path(folder), FakeHub(job)

                    def loading(*_args, **_options):
                        with lane._Stop() as stop:
                            if taken_back:
                                hub.status = "cancelled"
                            else:
                                os.kill(os.getpid(), signal.SIGTERM)
                            for _ in range(500):
                                if stop.reason:
                                    raise lane.HarnessError("interrupted while the server was starting")
                                threading.Event().wait(0.01)
                    with mock.patch.object(where, "run", loading):
                        outcome = self.once(hub)
                    self.assertEqual((outcome["status"], outcome["stop"], hub.status), (status, not taken_back, hub_status))

    def test_a_stop_is_remembered_even_if_the_run_finishes(self):
        def ignored():
            with lane._Stop():
                os.kill(os.getpid(), signal.SIGTERM)
        self.during, hub = ignored, FakeHub(PANEL_JOB)
        with mock.patch.object(jobs, "HEARTBEAT_SECONDS", 60):
            outcome = self.once(hub)
        self.assertEqual((outcome["status"], outcome["stop"], hub.status), ("completed", True, "completed"))

    def test_a_busy_machine_does_not_claim(self):
        hub, self.busy = FakeHub(PANEL_JOB), "memory pressure is elevated"
        self.assertEqual((self.once(hub)["status"], hub.status, hub.offer["setups"], hub.offer["ready"]), ("busy", "queued", ["small-q4"], []))
        with mock.patch.object(lane, "run", side_effect=RuntimeError("Another public benchmark run is active.")):
            self.busy = None
            self.assertEqual((self.once(hub)["status"], hub.status, hub.started), ("released", "queued", False))

    def test_an_attached_server_does_not_make_its_own_setup_busy(self):
        self.setups["managed-q4"] = {"model": {"label": "m"}, "server": {"mode": "managed"}}
        with mock.patch.object(lane, "competing_benchmark", side_effect=lambda servers: servers), \
                mock.patch.object(lane, "readiness_problem", side_effect=lambda _sample, other: "another local model server is running" if other else None):
            self.assertEqual(jobs.ready_now(self.setups), (["small-q4"], "another local model server is running"))
            hub = FakeHub(PANEL_JOB)
            hub.status = "cancelled"
            self.assertEqual(self.once(hub), {"claimed": False})  # one setup was ready, so nothing was in the way
            hub = FakeHub(PANEL_JOB)
            self.assertEqual((self.once(hub)["status"], hub.offer["setups"]), ("completed", ["managed-q4", "small-q4"]))

    def test_ctrl_c_after_the_hub_took_the_job_back_still_ends_the_worker(self):
        hub = FakeHub(PANEL_JOB)

        def both():
            with lane._Stop() as stop:
                hub.status = "cancelled"
                for _ in range(500):
                    if stop.reason:
                        break
                    threading.Event().wait(0.01)
                os.kill(os.getpid(), signal.SIGINT)
        self.during = both
        outcome = self.once(hub)
        self.assertEqual((outcome["status"], outcome["stop"]), ("lost", True))

    def test_heartbeat_refusal_during_ctrl_c_prevents_result_and_release(self):
        for status in (401, 403, 409):
            for ends in ("finished", "interrupted"):
                with self.subTest(status=status, ends=ends), tempfile.TemporaryDirectory() as folder:
                    self.work, self.ends = Path(folder), ends
                    hub = FakeHub(PANEL_JOB)
                    original = hub.act
                    pending, reply = threading.Event(), threading.Event()

                    def act(action, claim, payload):
                        if action == "heartbeat":
                            pending.set()
                            if not reply.wait(3):
                                return 503, {}
                            return status, {}
                        return original(action, claim, payload)

                    def interrupt():
                        self.assertTrue(pending.wait(3))
                        os.kill(os.getpid(), signal.SIGINT)
                        reply.set()

                    hub.act, self.during = act, interrupt
                    outcome = self.once(hub)
                    self.assertTrue(outcome["stop"])
                    self.assertEqual(outcome["status"], "lost" if status == 409 else "unconfirmed")
                    self.assertEqual(hub.calls, ["claim", "heartbeat"])
                    self.assertEqual((self.work / "state/claim.json").exists(), status != 409)

    def test_explicit_heartbeat_refusal_stops_work_and_retains_the_claim(self):
        def during():
            with lane._Stop() as stop:
                for _ in range(100):
                    if stop.reason:
                        return
                    threading.Event().wait(0.01)
                self.fail("the lane kept running after access ended")

        for status in (401, 403):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as folder:
                self.work, self.during, hub = Path(folder), during, FakeHub(PANEL_JOB)
                self.ends = "interrupted" if status == 401 else "finished"
                original = hub.act
                hub.act = lambda action, claim, payload: (status, {}) if action == "heartbeat" else original(action, claim, payload)
                outcome = self.once(hub)
                self.assertEqual((outcome["status"], outcome["stop"]), ("unconfirmed", True))
                self.assertEqual(hub.calls, ["claim", "heartbeat"])
                self.assertTrue((self.work / "state/claim.json").is_file())
                hub.act, self.during = original, lambda: None
                self.assertEqual(self.once(hub)["status"], "completed")

    def test_a_pairing_that_ends_during_a_run_keeps_the_result(self):
        hub = FakeHub(PANEL_JOB)
        queue = jobs.Queue("http://127.0.0.1:1")
        with mock.patch.object(jobs.transport, "_json_request", side_effect=jobs.transport.RunnerTokenInvalidError("revoked")):
            with self.assertRaises(jobs.transport.RunnerTokenInvalidError):
                queue.claim("a" * 32, {})
            self.assertEqual(queue.call("/job-00000001/heartbeat", {})[0], 401)
            self.assertFalse(queue.complete("job-00000001", "a" * 32, {"x": 1}))
        original = hub.act
        hub.act = lambda action, claim, payload: (_ for _ in ()).throw(jobs.Unreachable("x")) if action == "result" else original(action, claim, payload)
        self.assertEqual(self.once(hub)["status"], "unconfirmed")
        (self.work / "state/job-00000001/failed.json").write_text(json.dumps({"reason": "old"}))
        hub.act = original
        self.assertEqual((self.once(hub)["status"], len(self.ran)), ("completed", 1))

    def test_only_the_main_thread_may_work(self):
        errors = []

        def elsewhere():
            try:
                self.once(FakeHub(PANEL_JOB))
            except jobs.JobError as error:
                errors.append(str(error))
        thread = threading.Thread(target=elsewhere)
        thread.start()
        thread.join()
        self.assertIn("main thread", errors[0])

    def test_only_a_final_refusal_fails_a_finished_job(self):
        for status, expected in ((401, "unconfirmed"), (403, "unconfirmed"), (400, "failed"), (413, "failed")):
            with self.subTest(status), tempfile.TemporaryDirectory() as folder:
                self.work, self.ran, hub = Path(folder), [], FakeHub(PANEL_JOB)
                original = hub.act
                hub.act = lambda action, claim, payload: (status, {}) if action == "result" else original(action, claim, payload)
                self.assertEqual(self.once(hub)["status"], expected)
                hub.act = original
                self.assertEqual((self.once(hub).get("status"), len(self.ran)), ("completed" if expected == "unconfirmed" else None, 1))

    def test_a_failure_the_hub_did_not_hear_is_reported_again_without_a_second_run(self):
        hub = FakeHub(PANEL_JOB)
        original = hub.act

        def deaf(action, claim, payload):
            if action == "fail":
                raise jobs.Unreachable("down")
            return original(action, claim, payload)
        hub.act, calls = deaf, []
        with mock.patch.object(lane, "run", side_effect=lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(ValueError("x"))):
            self.assertEqual(self.once(hub)["status"], "unconfirmed")
            hub.act = original
            self.assertEqual((self.once(hub)["reason"], hub.status, len(calls)), ("unexpected ValueError", "failed", 1))

    def test_a_damaged_claim_file_and_a_run_killed_at_birth_do_not_block(self):
        hub = FakeHub(PANEL_JOB)
        (self.work / "state/job-00000001/run-1/private").mkdir(parents=True)
        (self.work / "state/claim.json").write_text("")
        self.assertEqual((self.once(hub)["status"], self.ran), ("completed", [("panel", False)]))

    def test_every_transport_fault_is_one_kind_of_trouble(self):
        queue = jobs.Queue("http://127.0.0.1:1")
        for fault in (ConnectionError(), jobs.HTTPException(), json.JSONDecodeError("x", "", 0)):
            with mock.patch.object(jobs.transport, "_json_request", side_effect=fault), self.assertRaises(jobs.Unreachable):
                queue.call("/claim", {})
        for status in (429, 500, 503):
            with mock.patch.object(jobs.transport, "_json_request", return_value=(status, {})), self.assertRaises(jobs.Unreachable):
                queue.call("/claim", {})

    def test_refusals_say_why_without_private_text(self):
        for error, reason, status in ((lane.HarnessError("not started: memory pressure is elevated"), "not started: memory pressure is elevated", "queued"),
                                      (lane.HarnessError("port 5 of the earlier run is taken; try again later"), "not started: the port of the earlier attempt is in use", "queued"),
                                      (lane.HarnessError("the authors' scorer failed: REPLY /srv/x"), "the authors' scorer failed", "failed"),
                                      (ValueError("/srv/x"), "unexpected ValueError", "failed")):
            with self.subTest(reason), tempfile.TemporaryDirectory() as folder, mock.patch.object(lane, "run", side_effect=error):
                self.work, hub = Path(folder), FakeHub(PANEL_JOB)
                outcome = self.once(hub)
                self.assertEqual((outcome["reason"], hub.status), (reason, status))
        for job, reason in ((dict(PANEL_JOB, setup="other"), "no setup"), (dict(PANEL_JOB, type="shell"), "does not support")):
            with tempfile.TemporaryDirectory() as folder:
                self.work, hub = Path(folder), FakeHub(job)
                self.assertIn(reason, self.once(hub)["reason"])
                self.assertEqual((hub.status, self.ran), ("failed", []))

    def test_a_panel_whose_programs_may_still_run_holds_the_machine_too(self):
        hub = FakeHub(PANEL_JOB)
        with mock.patch.object(lane, "run", side_effect=lane.CleanupUnconfirmed("PID 54321 may still run", [54321])):
            outcome = self.once(hub)
        self.assertEqual((outcome["status"], outcome["reason"], outcome["stop"], hub.status), ("failed", jobs.cleanup_hold.REASON, True, "failed"))
        later = FakeHub(SPEED_JOB)  # a timed load beside what is left would be a wrong measurement
        with self.assertRaisesRegex(jobs.OnHold, "PID 54321"):
            self.once(later)
        self.assertEqual((later.calls, self.ran), ([], []))

    def test_a_changed_job_is_refused(self):
        hub, self.ends = FakeHub(PANEL_JOB), "interrupted"
        self.once(hub)
        hub.job = dict(PANEL_JOB, limits=dict(PANEL_JOB["limits"], wall_seconds=99))
        self.assertIn("changed a job", self.once(hub)["reason"])

    def test_worker_keeps_queue_credentials_out_of_children(self):
        path = self.work / "setups.json"
        path.write_text(json.dumps({"setups": self.setups}))
        args = argparse.Namespace(state=str(self.work), setups=str(path), once=True)  # as a caller from before --files and --capability-index makes it
        keys = ("INFERGRADE_RUN_TOKEN", "INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN")

        def check(queue, *_):
            headers = jobs.transport._request_headers(api_token=queue.api_token, api_url=queue.api_url)
            self.assertEqual(headers["Authorization"], "Bearer " + expected)
            probe = "import os,sys; sys.exit(int(any(k in os.environ for k in sys.argv[1:])))"
            self.assertEqual(subprocess.run([sys.executable, "-I", "-c", probe, *keys]).returncode, 0)
            return {"claimed": False}

        for index, expected in enumerate((*keys, "profile")):
            with self.subTest(source=expected), mock.patch.dict(os.environ), \
                    mock.patch.object(jobs.transport, "load_runner_profile", return_value={"access_token": "profile", "api_url": "http://127.0.0.1:1"}), \
                    mock.patch.object(jobs, "work_once", side_effect=check), mock.patch("builtins.print"):
                for key in keys:
                    os.environ.pop(key, None)
                os.environ.update({key: key for key in keys[index:]})
                self.assertEqual(jobs.command(args, "http://127.0.0.1:1"), 0)

    def test_the_paired_token_goes_to_its_own_hub_alone(self):
        path, sent = self.work / "setups.json", []
        path.write_text(json.dumps({"setups": self.setups}))
        (self.work / "config").mkdir()
        profile = self.work / "config/runner_profile.json"

        def paired(api_url):
            profile.write_text(json.dumps({"api_url": api_url, "access_token": "paired-token"}))

        def opened(_opener, request, *_args, **_kwargs):
            sent.append((request.host, request.get_header("Authorization")))
            raise ConnectionError("nothing is sent")

        def worker(api_url):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                try:
                    code = cli.main(["experimental-worker", "--once", "--state", str(self.work / "state"), "--setups", str(path), "--api-url", api_url])
                except SystemExit as error:
                    code = str(error)
            return code, err.getvalue()
        with mock.patch.dict(os.environ, {"INFERGRADE_CONFIG_DIR": str(self.work / "config")}), mock.patch("urllib.request.OpenerDirector.open", opened):
            for name in ("INFERGRADE_RUN_TOKEN", "INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN"):
                os.environ.pop(name, None)
            paired("https://hub.example")
            for other in ("https://different.example", "https://hub.example:8443", "http://127.0.0.1:8000"):
                self.assertIn("This machine is paired with https://hub.example, and that pairing's token is sent nowhere else", worker(other)[0])
            self.assertEqual((sent, (self.work / "state").exists()), ([], False))
            self.assertEqual(worker("https://HUB.example:443/")[0], 2)  # the stand-in for the network lets nothing through
            self.assertEqual(sent, [("HUB.example:443", "Bearer paired-token")])
            sent.clear()
            os.environ["INFERGRADE_HUB_TOKEN"] = "for-the-other-hub"
            worker("https://different.example")
            self.assertEqual(sent, [("different.example", "Bearer for-the-other-hub")])
            sent.clear()
            # Paired with another Hub while the worker runs: it ends, and a result that it has stays saved.
            queue = jobs.Queue("https://hub.example")
            paired("https://different.example")
            with self.assertRaisesRegex(jobs.JobError, "is paired with https://different.example"):
                queue.claim("0" * 32, {})
            with self.assertRaises(jobs.Unreachable):
                queue.call("/xjob-1/heartbeat", {})
            self.assertFalse(queue.complete("xjob-1", "0" * 32, {}, tries=1, wait=0))
            self.assertEqual(sent, [])

    def test_a_redirect_is_not_followed(self):
        with mock.patch.object(jobs.transport, "_json_request", return_value=(302, {})) as request, self.assertRaisesRegex(jobs.Unreachable, "HTTP 302"):
            jobs.Queue("http://127.0.0.1:1").claim("0" * 32, {})
        self.assertIs(request.call_args.kwargs["follow_redirects"], False)

    def start(self, outcomes, *, step=0.0, url="http://127.0.0.1:1", label="Test Machine", **options):
        """The command until its outcomes are used up, and what it said. Each look at the queue takes `step` seconds of a clock that is not real."""
        path, clock = self.work / "setups.json", [0.0]
        path.write_text(json.dumps({"setups": self.setups}))

        def once(*_args):
            clock[0] += step
            outcome = outcomes.pop(0) if outcomes else KeyboardInterrupt()
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        args = argparse.Namespace(**{"state": str(self.work / "state"), "setups": str(path), "once": False, "poll_seconds": 15.0, **options})
        with mock.patch.object(jobs, "work_once", once), mock.patch.object(jobs.time, "monotonic", lambda: clock[0]), mock.patch.dict(os.environ), \
                mock.patch.object(jobs.pairing, "resolve_runner_label", return_value=label), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            jobs.command(args, url)
        return err.getvalue().splitlines(), out.getvalue()

    def test_the_worker_says_at_its_start_which_hub_and_what_it_offers(self):
        with mock.patch.dict(os.environ, {"INFERGRADE_RUN_TOKEN": "token-that-stays-secret"}):
            said, out = self.start([], url="https://name:password@hub.invalid:8443/base?key=secret")
        self.assertEqual(said, ["worker started: Hub hub.invalid:8443, this machine is Test Machine", "offers 1 setup for endpoint-performance, public-benchmark"])
        self.assertEqual(out, "")
        place = self.work / "models"
        place.mkdir()
        said, _ = self.start([], capability_index=True, files=str(place))
        self.assertEqual(said[1:], ["offers 1 setup for endpoint-performance, public-benchmark and capability-index jobs that name their model",
                                    "models and servers that it fetches are kept in %s" % place.resolve(), jobs.index_job.WORKER_NOTICE])
        said, _ = self.start([], capability_index=True, setups=None)
        self.assertEqual(said[1:], ["offers capability-index jobs that name their model", "models and servers that it fetches are kept in %s" % (self.work / "state" / "capability_index_files"), jobs.index_job.WORKER_NOTICE])
        self.setups["small-q4"]["server"], self.setups["small-q4"]["capability_index"] = {"mode": "managed"}, {}
        with mock.patch.object(jobs, "check_setup"):
            said, _ = self.start([], label=None)
        self.assertEqual(said, ["worker started: Hub 127.0.0.1:1, this machine is %s" % jobs.socket.gethostname(), "offers 1 setup for endpoint-performance, public-benchmark, capability-index",
                                "servers that it fetches are kept in %s" % (self.work / "state" / "capability_index_files"), jobs.index_job.WORKER_NOTICE])
        self.assertIn("Index results are public there once its public index is open; until then only your account can see it.", jobs.index_job.WORKER_NOTICE)

    def test_an_idle_worker_says_the_same_thing_only_every_few_minutes(self):
        idle, busy = {"claimed": False}, {"claimed": False, "status": "busy", "reason": "another benchmark is running"}
        said, _ = self.start([idle] * 41, step=15.0)  # ten minutes
        self.assertEqual(said[2:], ["waiting for jobs"] * 3)
        said, _ = self.start([busy] * 9 + [idle] * 2, step=60.0)
        self.assertEqual(said[2:], ["waiting: another benchmark is running"] * 2 + ["waiting for jobs"])
        said, _ = self.start([jobs.Unreachable("the Hub cannot be reached")] * 4 + [idle], step=15.0)
        self.assertEqual(said[2:], ["the Hub cannot be reached; trying again", "waiting for jobs"])
        done = {"claimed": True, "job_id": "job-00000001", "status": "completed", "stop": False}
        self.assertEqual(self.start([idle, done, idle, idle], step=15.0)[0][2:], ["waiting for jobs"] * 2)  # said again after a job

    def test_a_job_is_named_when_it_is_taken_and_when_it_ends(self):
        def said(hub, run_job=jobs.run_job):
            queue, lines = jobs.Queue("http://127.0.0.1:1"), []
            queue.call = hub.call
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(jobs, "run_job", run_job):
                jobs.work_once(queue, self.setups, Path(folder) / "state", Path(folder) / "cache", lines.append)
            return lines
        taken = "job job-00000001: public-benchmark, %s, setup small-q4" % PANEL_JOB["panel"]
        self.assertEqual(said(FakeHub(PANEL_JOB)), [taken, "delivered the report of job job-00000001 to the Hub"])
        self.assertEqual(said(FakeHub(SPEED_JOB))[0], "job job-00000001: endpoint-performance, %s, setup small-q4" % SPEED_JOB["workload"])
        for error, last in ((lane.HarnessError("not started: another benchmark is running"), "gave job job-00000001 back to the queue: not started: another benchmark is running"),
                            (lane.HarnessError("the server exited: /private/log"), "failed job job-00000001: the server exited"),
                            (InterruptedError(), "gave job job-00000001 back to the queue: interrupted"), (jobs.ClaimEnded(), "ended job job-00000001: the Hub took it back, so nothing was sent")):
            lines = said(FakeHub(PANEL_JOB), run_job=mock.Mock(side_effect=error))
            self.assertEqual((lines[0], lines[-1]), (taken, last))
        lines = said(FakeHub(dict(PANEL_JOB, type="a type from \x1b[31m elsewhere")))  # nothing of a refused job is repeated
        self.assertEqual((lines[0], lines[-1]), ("job job-00000001", "failed job job-00000001: this Runner does not support that kind of job"))

    def test_a_hub_that_refuses_progress_keeps_the_claim_alive_without_it(self):
        queue, sent, enough, progress = jobs.Queue("http://127.0.0.1:1"), [], threading.Event(), {"component": "ifbench", "answered": 3, "of": 30, "done": 0, "components": 4}

        def call(_path, payload):
            sent.append(payload)
            if len(sent) >= 4:
                enough.set()
            return (400 if refuses and "progress" in payload else 200), {}
        queue.call, before = call, {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
        for refuses, expected in ((True, [True, False, False, False]), (False, [True] * 4)):
            with self.subTest(refuses=refuses):
                sent.clear()
                enough.clear()
                said = []
                with jobs._kept_alive(queue, "job-00000001", "a" * 32, jobs.Stop(), progress=lambda: progress, say=said.append):
                    self.assertTrue(enough.wait(10))
                self.assertEqual(["progress" in payload for payload in sent[:4]], expected)
                self.assertEqual({payload["claim_id"] for payload in sent}, {"a" * 32})
                self.assertEqual(len(said), 1 if refuses else 0)
        self.assertEqual({number: signal.getsignal(number) for number in before}, before)

    def test_setup_files_are_checked_before_anything_is_claimed(self):
        path = self.work / "setups.json"
        path.write_text(json.dumps({"setups": self.setups}))
        self.assertEqual(list(jobs.load_setups(path)), ["small-q4"])
        for bad in ({}, {"setups": {}}, {"setups": {"Bad Name": self.setups["small-q4"]}}, {"setups": {"x": {"model": {}}}}, []):
            path.write_text(json.dumps(bad))
            with self.assertRaises(jobs.JobError):
                jobs.load_setups(path)
        request = jobs.build_request(SPEED_JOB, self.setups)
        self.assertEqual((request["server"]["url"], request["request_version"]), ("http://127.0.0.1:1/v1", perf.REQUEST_VERSION))


if __name__ == "__main__":
    unittest.main()
