"""Exercise the live worker against the same event stream the Rust listener parses."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import transport
from infergrade.admission import set_admission_paused
from infergrade.worker import run_worker_loop


class DesktopWorkerContractTests(unittest.TestCase):
    def test_idle_to_completion_preserves_identity_and_refreshes_machine_status(self):
        snapshot = {
            "environment": {"platform": "test"},
            "contract": {"contract_version": "test"},
            "diagnostics": {"status": "ready"},
        }
        claim = {"run_id": "run_example", "run_config_id": "rcfg_example"}
        weights = {
            "uri": "hf://fixture/model/Model-Q5_K_M.gguf",
            "filename": "Model-Q5_K_M.gguf",
            "revision": "a" * 40,
            "sha256": "b" * 64,
        }
        config = {
            "run_config_id": claim["run_config_id"],
            "request": {
                "run": {"model": "example", "backend": "llama.cpp", "tier": "canary"},
                "artifacts": {"quantized_weights": weights},
                "ontology_hints": {"quantization_scheme": "Q5_K_M"},
            },
        }
        lines = []
        executed = []

        def run_benchmark(request, emit_progress):
            # Pausing during a job affects the next claim, not the current result.
            executed.append(request)
            set_admission_paused(True)
            return {"bundle_id": "bundle_example", "output_dir": request.output_dir}

        with ExitStack() as stack:
            root = stack.enter_context(tempfile.TemporaryDirectory())
            env = {
                "INFERGRADE_CONFIG_DIR": root,
                "INFERGRADE_RUNNER_OUTPUT_ROOT": root,
                "INFERGRADE_DESKTOP_EVENTS": "1",
            }
            stack.enter_context(mock.patch.dict(os.environ, env))
            stack.enter_context(mock.patch("infergrade.worker.listener.collect_runner_diagnostics", return_value=snapshot))
            stack.enter_context(mock.patch("infergrade.worker.listener.time.sleep", side_effect=[None]))
            stack.enter_context(mock.patch("infergrade.worker.job.run_doctor", return_value={"ok": True}))
            stack.enter_context(mock.patch("infergrade.worker.job.run_infergrade", side_effect=run_benchmark))
            register = stack.enter_context(mock.patch.object(transport, "register_runner"))
            heartbeat = stack.enter_context(mock.patch.object(transport, "heartbeat_runner"))
            stack.enter_context(mock.patch.object(transport, "claim_run_job", side_effect=[{"run": None}, {"run": claim}]))
            stack.enter_context(mock.patch.object(transport, "fetch_run_config", return_value=config))
            stack.enter_context(mock.patch.object(transport, "heartbeat_run_job"))
            stack.enter_context(mock.patch.object(transport, "upload_run_bundle", return_value={"stored": True}))
            # Exercise completion validation through the real transport method.
            acknowledgement = {
                "run": {"run_id": "run_example", "bundle_id": "bundle_example", "status": "completed"},
                "result_id": "result_example",
            }
            complete = stack.enter_context(mock.patch.object(transport, "_json_request", return_value=(200, acknowledgement)))
            fail = stack.enter_context(mock.patch.object(transport, "fail_run_job"))
            result = run_worker_loop(
                api_url="http://localhost:8000",
                execution_mode="local_native",
                worker_id="runner_example",
                api_token="fixture-only",
                emit_progress=lines.append,
                max_jobs=1,
                simulate=True,
            )

        self.assertEqual(result["completed_jobs"], 1)
        fail.assert_not_called()
        complete.assert_called_once()
        self.assertEqual(complete.call_args.args[1], "/v1/runs/run_example/complete")
        self.assertEqual(complete.call_args.kwargs["payload"]["bundle_id"], "bundle_example")
        request, = executed
        self.assertEqual(request.quant_artifact, weights["uri"])
        self.assertEqual(request.quant_artifact_filename, weights["filename"])
        self.assertEqual(request.quant_artifact_revision, weights["revision"])
        self.assertEqual(request.quant_artifact_sha256, weights["sha256"])
        self.assertEqual(request.ontology_hints["quantization_scheme"], "Q5_K_M")

        reports = [register.call_args.kwargs] + [call.kwargs for call in heartbeat.call_args_list]
        self.assertEqual([r["status"] for r in reports], ["starting", "listening", "listening", "busy", "listening"])
        self.assertEqual([r["metadata"]["admission_paused"] for r in reports], [False] * 4 + [True])
        for report in reports:
            self.assertEqual(report["runner_id"], "runner_example")
            for key, value in snapshot.items():
                self.assertEqual(report[key], value)
            self.assertIn("native_device_policy", report["metadata"])
            self.assertIn("native_device_choices", report["metadata"])

        # Rust consumes these same lines. Exclude clocks and intermediate UI updates.
        fixture = Path(__file__).parent / "fixtures" / "desktop_listener_events.txt"
        prefix = "INFERGRADE_DESKTOP_EVENT "
        events = [json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)]
        milestones = [event for event in events if event["type"] == "assignment_idle" or event.get("progress") in (16, 100)]
        for event in milestones:
            event.pop("lifecycle_timing", None)
        self.assertEqual(milestones, [json.loads(line[len(prefix):]) for line in fixture.read_text().splitlines()])


if __name__ == "__main__":
    unittest.main()
