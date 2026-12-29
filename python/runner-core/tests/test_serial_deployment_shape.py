"""Deployment records describe the request shape the real llama.cpp path executed (serial, one at a time)."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from infergrade import runner
from infergrade.adapters import llama_cpp as ll
from infergrade.models import CapabilityExecution, FidelityExecution

from test_contracts import _validate_schema_subset

PROFILES = ("interactive_chat_v1", "batch_generation_v1", "long_context_v1")
LATENCIES = [9000, 9000, 500, 800, 1000, 1200, 6500]  # two warmups, five measured
SERIAL_LABELS = {
    "request_execution": "serial",
    "request_throughput_basis": "serial_single_request_estimate_from_median_latency",
    "aggregate_throughput_measured": False,
}
SCHEMA = Path(__file__).resolve().parents[3] / "schemas" / "json" / "result_record.schema.json"


def _capability():
    return CapabilityExecution("general_assistant", None, [], "standard", [], [], [], None, None, {}, None, "skipped")


class SerialDeploymentShapeTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.model = os.path.join(self.tempdir.name, "fake.gguf")
        open(self.model, "wb").close()

    def tearDown(self):
        self.tempdir.cleanup()

    def _request(self, simulate=False):
        return runner.RunRequest(model="local/synthetic", backend="llama.cpp", tier="standard",
                                 execution_mode="local_native", simulate=simulate, capability="none",
                                 use_case="general_assistant", deployment_profiles=list(PROFILES))

    def _record(self, request, metrics, profile):
        return runner._build_result_record("fixture", request, {}, {}, "fake", {}, _capability(),
                                           FidelityExecution("not_yet_measured"), metrics, profile,
                                           "2026-12-13T00:00:00Z", "2026-12-13T00:01:00Z")

    def _real_profile(self, profile):
        """Real adapter loop with mocked process, readiness, monitors and streaming boundaries."""
        adapter, request = ll.LlamaCppAdapter(), self._request()
        observed = {"calls": 0, "active": 0, "peak": 0}

        def stream(**kwargs):
            observed["active"] += 1
            observed["peak"] = max(observed["peak"], observed["active"])
            elapsed = LATENCIES[observed["calls"]]
            observed["calls"] += 1
            time.sleep(0.001)
            observed["active"] -= 1
            return {"elapsed_ms": elapsed, "first_token_ms": 50,
                    "final_payload": {"timings": {"predicted_n": 10, "predicted_per_second": 10,
                                                  "prompt_per_second": 100}}}

        with mock.patch.multiple(adapter, _native_server_path=lambda *_: "mock",
                                 _require_local_gguf_artifact=lambda *_: self.model,
                                 _ensure_backend_model_compatibility=lambda *_: None,
                                 _backend_flags=lambda *_: []), \
                mock.patch.multiple(ll, _stop_gpu_monitor=lambda *_: None, _stop_process_rss_monitor=lambda *_: None,
                                    _find_free_local_port=lambda: 1234, _start_gpu_monitor=lambda *_: None,
                                    _start_process_rss_monitor=lambda *_: None, _stop_process=lambda *_: None,
                                    _wait_for_native_server_ready=lambda *_: ("mock", 100),
                                    _stream_server_chat_completion=stream, _stream_server_completion=stream), \
                mock.patch.object(ll.subprocess, "Popen", return_value=SimpleNamespace(pid=0)) as popen:
            execution = adapter.run_deployment_profile(request, profile)
        slots = [call.args[0][call.args[0].index("-np") + 1] for call in popen.call_args_list]
        return request, execution, observed, slots

    def test_real_profiles_record_serial_execution_through_normal_result_construction(self):
        schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
        for profile in PROFILES:
            with self.subTest(profile=profile):
                request, execution, observed, slots = self._real_profile(profile)
                self.assertEqual((observed["calls"], observed["peak"], slots), (7, 1, ["1"] * 7))
                record = self._record(request, execution.metrics, profile)
                deployment = record["deployment"]
                self.assertEqual((deployment["batch_size"], deployment["concurrency"]), (1, 1))
                self.assertEqual({key: deployment[key] for key in SERIAL_LABELS}, SERIAL_LABELS)
                # Value and field name are unchanged; only its basis is now stated.
                self.assertEqual(deployment["request_throughput_per_minute"], 60.0)
                self.assertNotEqual(deployment["request_throughput_per_minute"],
                                    round(60000.0 * 5 / sum(LATENCIES[2:]), 2))
                self.assertEqual(deployment["deployment_profile_id"], profile)
                self.assertNotIn("executed_batch_size", deployment)
                _validate_schema_subset(deployment, schema["properties"]["deployment"], "$.deployment")

    def test_resume_artifact_carries_the_executed_shape(self):
        request, execution, _, _ = self._real_profile("batch_generation_v1")
        artifact = runner._deployment_metrics_from_record(self._record(request, execution.metrics,
                                                                       "batch_generation_v1"))
        rebuilt = self._record(request, artifact, "batch_generation_v1")["deployment"]
        self.assertEqual((rebuilt["batch_size"], rebuilt["concurrency"]), (1, 1))
        self.assertEqual({key: rebuilt[key] for key in SERIAL_LABELS}, SERIAL_LABELS)

    def test_simulated_and_historical_metrics_keep_previous_values(self):
        request = self._request(simulate=True)
        simulated = ll.LlamaCppAdapter().run_deployment_profile(request, "batch_generation_v1").metrics
        historical = {key: value for key, value in simulated.items()}  # an adapter that reports no shape
        for metrics, req in ((simulated, request), (historical, self._request())):
            deployment = self._record(req, metrics, "batch_generation_v1")["deployment"]
            self.assertEqual((deployment["batch_size"], deployment["concurrency"]), (8, 4))
            for key in SERIAL_LABELS:
                self.assertNotIn(key, deployment)
            artifact = runner._deployment_metrics_from_record({"deployment": deployment})
            self.assertFalse(set(SERIAL_LABELS) & set(artifact))
            self.assertNotIn("executed_batch_size", artifact)
        interactive = self._record(request, simulated, "interactive_chat_v1")["deployment"]
        self.assertEqual((interactive["batch_size"], interactive["concurrency"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
