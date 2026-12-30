"""A Hub job and an experimental measurement never run at the same time on one machine."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error

from infergrade import endpoint_performance, experimental_jobs, transport
from infergrade import public_harness as lane
from infergrade.admission import set_admission_paused
from infergrade.one_benchmark import BUSY
from infergrade.process_locks import file_lock
from infergrade.worker import run_worker_loop, run_worker_once

HUB = "http://localhost:8000"
JOB = {"run": {"run_id": "run_test", "run_config_id": "config_test"}}


class OneBenchmark(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.cache = self.home / "harness"
        self.cache.mkdir()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.patch(mock.patch.dict(os.environ, {"HOME": str(self.home), "INFERGRADE_CONFIG_DIR": str(self.home / "config"),
                                                "INFERGRADE_HARNESS_CACHE_DIR": str(self.cache), "INFERGRADE_RUNNER_OUTPUT_ROOT": str(self.home / "runs")}))
        self.claim = self.patch(mock.patch("infergrade.transport.claim_run_job", return_value=JOB))
        self.patch(mock.patch("infergrade.transport.heartbeat_run_job"))
        self.really_held = transport.run_claim_held
        self.still_ours = self.patch(mock.patch("infergrade.transport.run_claim_held", return_value=True))
        self.failed = self.patch(mock.patch("infergrade.transport.fail_run_job", return_value={}))
        for name in ("policy_heartbeat_metadata", "choice_heartbeat_metadata"):  # they ask nvidia-smi
            self.patch(mock.patch("infergrade.worker.status." + name, side_effect=lambda metadata: metadata))
        for name in ("heartbeat_runner", "register_runner"):
            self.patch(mock.patch("infergrade.transport." + name))
        self.patch(mock.patch("infergrade.transport.fetch_run_config", return_value={}))
        self.patch(mock.patch("infergrade.transport.upload_run_bundle", return_value={"stored": True}))
        self.patch(mock.patch("infergrade.transport.complete_run_job", return_value={"run": {"run_id": "run_test", "status": "completed", "bundle_id": "b"}}))
        self.patch(mock.patch("infergrade.worker.job.request_from_run_config_document", side_effect=self.request))
        self.patch(mock.patch("infergrade.worker.job.run_doctor", return_value={"ok": True, "checks": []}))
        self.patch(mock.patch("infergrade.worker.job.apply_job_choice"))
        self.run_benchmark = self.patch(mock.patch("infergrade.worker.job.run_infergrade", side_effect=self.benchmark))
        # Tests that wait replace this. In the others, waiting is a mistake and must not hang.
        self.patch(mock.patch("infergrade.one_benchmark.time.sleep", side_effect=AssertionError("waited for a benchmark")))
        self.lock_during_the_job = None

    def patch(self, patcher):
        return self.stack.enter_context(patcher)

    def request(self, _document, simulate=False):
        from infergrade.models import RunRequest

        return RunRequest(model="m", backend="llama.cpp", tier="canary", execution_mode="local_native", simulate=simulate)

    def benchmark(self, _request, emit_progress=None):
        self.lock_during_the_job = self.held()
        return {"bundle_id": "b", "bundle_dir": str(self.home), "output_dir": str(self.home)}

    def measuring(self):
        """What every experimental lane holds from its first check until its report is written."""
        return file_lock(self.cache / "benchmark.lock", blocking=False)

    def held(self):
        try:
            with self.measuring():
                return False
        except RuntimeError:
            return True

    def test_the_lanes_and_the_listener_mean_the_same_file(self):
        self.assertEqual(lane.default_cache(), self.cache.resolve())
        source = Path(endpoint_performance.__file__).read_text(encoding="utf-8")
        self.assertIn('file_lock(cache / "benchmark.lock", blocking=False', source)

    def test_no_job_is_taken_while_a_measurement_runs(self):
        with self.measuring():
            result = run_worker_once(HUB, "local_native", worker_id="w")
        self.assertEqual((result["claimed"], result["held_back_by"]), (False, BUSY))
        self.claim.assert_not_called()
        self.run_benchmark.assert_not_called()
        self.failed.assert_not_called()

    def test_a_free_machine_works_as_before_and_holds_the_lock_during_the_job(self):
        self.assertTrue(run_worker_once(HUB, "local_native", worker_id="w")["completed"])
        self.claim.assert_called_once()
        self.assertIs(self.lock_during_the_job, True)
        self.assertFalse(self.held(), "the lock is free again after the job")

    def test_a_job_that_fails_or_is_interrupted_gives_the_lock_back(self):
        self.run_benchmark.side_effect = RuntimeError("engine stopped")
        self.assertFalse(run_worker_once(HUB, "local_native", worker_id="w")["completed"])
        self.failed.assert_called_once()
        self.assertFalse(self.held())
        self.run_benchmark.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            run_worker_once(HUB, "local_native", worker_id="w")
        self.assertFalse(self.held())

    def late_measurement(self, looks=1):
        """A measurement that starts after the listener looked, and ends after the job looked `looks` times."""
        measurement = self.measuring()
        self.claim.side_effect = lambda *_args, **_options: measurement.__enter__() or JOB
        self.looks = 0

        def look_again(_seconds):
            self.run_benchmark.assert_not_called()
            self.looks += 1
            self.assertLess(self.looks, 20, "waits without end")
            if self.looks == looks:
                measurement.__exit__(None, None, None)

        self.patch(mock.patch("infergrade.one_benchmark.time.sleep", side_effect=look_again))
        return measurement

    def test_a_measurement_that_starts_during_the_claim_is_waited_for(self):
        self.late_measurement(looks=3)
        self.assertTrue(run_worker_once(HUB, "local_native", worker_id="w")["completed"])
        self.assertEqual(self.looks, 3)
        self.run_benchmark.assert_called_once()
        self.assertEqual([call.kwargs["message"] for call in self.still_ours.call_args_list], [BUSY] * 3 + ["The other benchmark has finished."])

    def test_a_job_lost_while_it_waits_never_runs(self):
        """Cancelled during the measurement, or just before its end: nothing runs and nothing is reported as failed."""
        for answers in ([False], [True, False]):
            with self.subTest(answers=answers):
                self.still_ours.side_effect = list(answers)
                measurement = self.late_measurement()
                result = run_worker_once(HUB, "local_native", worker_id="w")
                self.assertEqual((result["claimed"], result["completed"]), (True, False))
                self.assertIn("was not started. It was cancelled", result["error"])
                self.run_benchmark.assert_not_called()
                self.failed.assert_not_called()
                if not self.looks:
                    measurement.__exit__(None, None, None)
                self.assertFalse(self.held())

    def test_a_job_that_waited_starts_only_when_the_hub_confirms_it(self):
        self.late_measurement()
        self.still_ours.side_effect = [None, None, None, True]  # no answer three times, twice after the lock is free
        self.assertTrue(run_worker_once(HUB, "local_native", worker_id="w")["completed"])
        self.assertEqual((self.still_ours.call_count, self.looks), (4, 3))

    def test_waiting_for_a_confirmation_has_an_end_and_waiting_for_a_benchmark_has_none(self):
        self.patch(mock.patch("infergrade.one_benchmark._MOST_UNCONFIRMED", 3))
        self.still_ours.return_value = None
        self.late_measurement(looks=10)
        result = run_worker_once(HUB, "local_native", worker_id="w")
        self.assertEqual((self.looks, result["completed"]), (12, False))  # ten beside the measurement, then three tries
        self.assertIn("Hub did not confirm", result["error"])
        self.run_benchmark.assert_not_called()
        self.failed.assert_not_called()
        self.assertFalse(self.held())

    def test_a_pairing_that_ends_while_a_job_waits_stops_the_listener(self):
        """As when a claim is refused for that reason. The run is not reported as failed."""
        self.still_ours.side_effect = transport.RunnerTokenInvalidError("revoked")
        measurement = self.late_measurement()
        with self.assertRaises(transport.RunnerTokenInvalidError):
            run_worker_once(HUB, "local_native", worker_id="w")
        self.run_benchmark.assert_not_called()
        self.failed.assert_not_called()
        measurement.__exit__(None, None, None)
        self.assertFalse(self.held())

    def test_an_interruption_is_not_a_missing_answer(self):
        self.patch(mock.patch("infergrade.transport.run_claim_held", self.really_held))
        for error in (InterruptedError("stop"), urllib.error.URLError(InterruptedError("stop"))):
            measurement = self.late_measurement()
            with self.subTest(error=error), mock.patch("infergrade.transport._json_request", side_effect=error):
                self.assertFalse(run_worker_once(HUB, "local_native", worker_id="w")["completed"])
                self.assertEqual(self.looks, 0)
            measurement.__exit__(None, None, None)
        self.run_benchmark.assert_not_called()

    def test_what_counts_as_an_answer(self):
        def run(**fields):
            return 200, {"run": {"run_id": "run_test", "status": "running", "worker": {"worker_id": "w"}, **fields}}

        refused = {"error": {"code": "heartbeat_rejected", "message": "run cannot be heartbeated from status cancelled"}}
        for answer, held in (run(), True), (run(worker={"worker_id": "other"}), False), \
                (run(worker=None), None), (run(worker={}), None), (run(worker="w"), None), (run(worker={"worker_id": 1}), None), \
                (run(worker={"worker_id": ""}), None), (run(status="cancelled"), False), (run(status=None), None), (run(run_id="another"), None), ((409, refused), False), ((404, refused), False), ((401, {}), False), \
                ((403, {}), False), ((429, {}), None), ((502, {"error": "bad gateway"}), None), ((200, {}), None), \
                (OSError("no route"), None):
            with self.subTest(answer=answer), mock.patch("infergrade.transport._json_request", side_effect=[answer]):
                self.assertIs(self.really_held(HUB, "run_test", "w", message="m"), held)

    def test_the_listener_tells_the_hub_why_it_waits(self):
        class EndLoop(BaseException):
            pass

        self.patch(mock.patch("infergrade.worker.listener.collect_runner_diagnostics", return_value={}))
        self.patch(mock.patch("infergrade.worker.listener.time.sleep", side_effect=EndLoop))
        with mock.patch("infergrade.transport.heartbeat_runner") as heartbeat, self.measuring(), self.assertRaises(EndLoop):
            run_worker_loop(HUB, "local_native", worker_id="w", max_jobs=1)
        self.assertEqual(heartbeat.call_args.kwargs["status"], "listening")
        self.assertIn("benchmark is running", heartbeat.call_args.kwargs["metadata"]["message"])

    def test_a_machine_that_never_measured_needs_no_preparation(self):
        self.cache.rmdir()
        self.assertTrue(run_worker_once(HUB, "local_native", worker_id="w")["completed"])
        self.assertIs(self.lock_during_the_job, True)

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "needs file permissions that bind this user")
    def test_a_lock_that_cannot_be_opened_counts_as_taken(self):
        """A measurement that opened the file earlier may still hold it."""
        path = self.cache / "benchmark.lock"
        with self.measuring():
            path.chmod(0o400)
            result = run_worker_once(HUB, "local_native", worker_id="w")
        self.assertIn("cannot check whether another benchmark is running (PermissionError)", result["held_back_by"])
        self.assertNotIn(str(self.home), result["held_back_by"], "the Hub sees this text")
        self.claim.assert_not_called()
        path.chmod(0o600)
        self.assertTrue(run_worker_once(HUB, "local_native", worker_id="w")["completed"])

    def test_a_linked_lock_counts_as_taken(self):
        path = self.cache / "benchmark.lock"
        path.symlink_to(self.home / "elsewhere")
        self.assertIn("cannot check", run_worker_once(HUB, "local_native", worker_id="w")["held_back_by"])
        self.claim.assert_not_called()
        path.unlink()
        self.assertTrue(run_worker_once(HUB, "local_native", worker_id="w")["completed"])

    def test_a_pause_still_comes_first(self):
        set_admission_paused(True)
        with self.measuring():
            result = run_worker_once(HUB, "local_native", worker_id="w")
        self.assertTrue(result["admission_paused"])
        self.claim.assert_not_called()

    def test_a_simulated_job_uses_no_hardware_and_needs_no_lock(self):
        with self.measuring():
            self.assertTrue(run_worker_once(HUB, "local_native", worker_id="w", simulate=True)["completed"])
        self.run_benchmark.assert_called_once()

    def test_the_experimental_worker_gives_its_job_back_while_a_hub_job_runs(self):
        """No attempt is used up: the worker already does this for any other benchmark."""
        error = RuntimeError("Another public benchmark run is active.")
        self.assertEqual(experimental_jobs.reason_text(error), "not started: another benchmark is running")


if __name__ == "__main__":
    unittest.main()
