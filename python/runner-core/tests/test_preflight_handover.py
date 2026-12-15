"""The native compatibility probe and the capability session load the model once.

These tests count fake ``llama-server`` starts through the real adapter path
and fail if any start happens while an earlier fake server is still loaded.
"""

import glob
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade.adapters.llama_cpp import LlamaCppAdapter
from infergrade.models import RunRequest
from infergrade.runner import run_infergrade


_COMPLETION = {
    "elapsed_ms": 720.0,
    "first_token_ms": 180.0,
    "text": "READY",
    "final_payload": {
        "stop_type": "stop",
        "usage": {"prompt_tokens": 12, "completion_tokens": 1},
        "timings": {"prompt_n": 12, "predicted_n": 1, "predicted_per_second": 20.0},
    },
}


class _FakeServer(object):
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


class _FakeServers(object):
    """Counts starts and records any start made while another server is loaded."""

    def __init__(self):
        self.commands = []
        self.environments = []
        self.processes = []
        self.overlapping_starts = 0

    def popen(self, command, **kwargs):
        if any(process.returncode is None for process in self.processes):
            self.overlapping_starts += 1
        self.commands.append(list(command))
        self.environments.append(kwargs.get("env"))
        process = _FakeServer()
        self.processes.append(process)
        return process

    def contexts(self):
        return [int(command[command.index("-c") + 1]) for command in self.commands]

    def all_stopped(self):
        return all(process.returncode is not None for process in self.processes)


class PreflightHandoverTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="infergrade-handover-")
        self.addCleanup(self.tempdir.cleanup)
        self.model_path = os.path.join(self.tempdir.name, "model.gguf")
        with open(self.model_path, "w", encoding="utf-8") as handle:
            handle.write("fake gguf")
        self.output_dir = os.path.join(self.tempdir.name, "bundle")
        self.servers = _FakeServers()
        self.healthy = mock.Mock(return_value=True)
        self.stream = mock.Mock(return_value=dict(_COMPLETION))
        for patcher in (
            mock.patch.dict(os.environ, {"INFERGRADE_RUNTIME_CACHE_DIR": self.tempdir.name}),
            mock.patch("infergrade.adapters.llama_cpp._supports_automatic_fit", return_value=False),
            mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen", side_effect=self.servers.popen),
            mock.patch(
                "infergrade.adapters.llama_cpp._wait_for_native_server_ready",
                side_effect=lambda process, port, started, log_path: ("http://127.0.0.1:%s" % port, 321.0),
            ),
            mock.patch("infergrade.adapters.llama_cpp._native_server_healthy", self.healthy),
            mock.patch("infergrade.adapters.llama_cpp._stream_server_chat_completion", self.stream),
            mock.patch.object(LlamaCppAdapter, "_native_server_path", return_value="/managed/llama-server"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, **overrides):
        values = dict(
            model="google/gemma-4-E4B-it",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            execution_mode="local_native",
            quant_artifact=self.model_path,
            output_dir=self.output_dir,
            simulate=False,
        )
        values.update(overrides)
        return RunRequest(**values)

    def run_suite(self, adapter, request, prompts):
        rows = []

        def suite(attempt, progress_callback=None):
            for prompt in prompts:
                rows.append(adapter.generate_text(attempt, prompt, 32))
            return "suite-result"

        with mock.patch("infergrade.adapters.base.BaseAdapter.run_capability", side_effect=suite):
            self.assertEqual(adapter.run_capability(request), "suite-result")
        return rows

    def placement_roles(self):
        paths = glob.glob(os.path.join(self.output_dir, "artifacts", "runtime-placement", "*.json"))
        receipts = []
        for path in paths:
            with open(path, encoding="utf-8") as handle:
                receipts.append(json.load(handle))
        return sorted((item["role"], item["requested_context_tokens"]) for item in receipts)

    def test_capability_suite_adopts_the_probe_and_loads_the_model_once(self):
        adapter = LlamaCppAdapter()
        request = self.request()

        adapter.preflight_model(request)
        self.assertEqual(len(self.servers.commands), 1)
        self.assertIsNone(self.servers.processes[0].returncode)

        rows = self.run_suite(adapter, request, ["Reply READY.", "Reply READY again.", "Once more."])

        self.assertEqual(len(self.servers.commands), 1)
        self.assertEqual(self.servers.contexts(), [4096])
        self.assertEqual(self.servers.overlapping_starts, 0)
        self.assertEqual(self.stream.call_count, 3)
        self.assertEqual([row["status"] for row in rows], ["completed"] * 3)
        # The adopted process's own Popen-to-ready time is reported once, as for a fresh session.
        self.assertEqual([row["load_time_ms"] for row in rows], [321.0, None, None])
        self.assertEqual(len({row["runtime_placement"]["invocation_id"] for row in rows}), 1)
        self.assertEqual(rows[0]["runtime_placement"]["role"], "capability_server")
        self.assertEqual(self.placement_roles(), [("capability_server", 4096), ("preflight", 4096)])
        self.assertTrue(self.servers.all_stopped())
        self.assertIsNone(adapter._retained_preflight_server)
        self.assertIsNone(adapter._capability_server_session)

    def test_runs_without_a_capability_suite_keep_the_small_probe_and_stop_it(self):
        for overrides in ({"capability": "none"}, {"use_case": None}):
            with self.subTest(overrides=overrides):
                servers_before = len(self.servers.commands)
                adapter = LlamaCppAdapter()
                adapter.preflight_model(self.request(**overrides))
                self.assertEqual(self.servers.contexts()[servers_before:], [512])
                self.assertTrue(self.servers.all_stopped())
                self.assertIsNone(adapter._retained_preflight_server)

    def test_incompatible_sessions_stop_the_probe_before_loading_again(self):
        def long_prompt(adapter, request):
            return self.run_suite(adapter, request, ["x" * 3000])

        def child_environment(adapter, request):
            with adapter.capability_server_session(child_environment={"PATH": "/usr/bin"}):
                return [adapter.generate_text(request, "Reply READY.", 32)]

        def changed_flags(adapter, request):
            request.backend_flags = ["--n-gpu-layers", "0"]
            return self.run_suite(adapter, request, ["Reply READY."])

        def probe_exited(adapter, request):
            self.servers.processes[-1].returncode = 1
            return self.run_suite(adapter, request, ["Reply READY."])

        def probe_unhealthy(adapter, request):
            self.healthy.return_value = False
            try:
                return self.run_suite(adapter, request, ["Reply READY."])
            finally:
                self.healthy.return_value = True

        cases = (
            (long_prompt, [4096, 8192]),
            (child_environment, [4096, 4096]),
            (changed_flags, [4096, 4096]),
            (probe_exited, [4096, 4096]),
            (probe_unhealthy, [4096, 4096]),
        )
        for scenario, contexts in cases:
            with self.subTest(scenario=scenario.__name__):
                self.servers.__init__()
                adapter = LlamaCppAdapter()
                request = self.request()
                adapter.preflight_model(request)
                probe = self.servers.processes[0]

                rows = scenario(adapter, request)

                self.assertEqual(self.servers.contexts(), contexts)
                self.assertEqual(self.servers.overlapping_starts, 0)
                self.assertIsNotNone(probe.returncode)
                self.assertEqual(rows[0]["status"], "completed")
                self.assertTrue(self.servers.all_stopped())
                self.assertIsNone(adapter._retained_preflight_server)

    def test_probe_failures_stay_fatal_and_leave_nothing_loaded(self):
        failures = (
            mock.patch(
                "infergrade.adapters.llama_cpp._wait_for_native_server_ready",
                side_effect=RuntimeError("server exited"),
            ),
            mock.patch(
                "infergrade.adapters.llama_cpp._require_native_cuda_offload",
                side_effect=RuntimeError("CPU fallback is not accepted"),
            ),
        )
        for failure in failures:
            with self.subTest(target=failure.attribute):
                self.servers.__init__()
                adapter = LlamaCppAdapter()
                with failure, self.assertRaisesRegex(RuntimeError, "failed before capability execution"):
                    adapter.preflight_model(self.request())
                self.assertEqual(len(self.servers.commands), 1)
                self.assertTrue(self.servers.all_stopped())
                self.assertIsNone(adapter._retained_preflight_server)

    def test_suites_without_generation_or_interrupted_suites_release_the_probe(self):
        def resumed(attempt, progress_callback=None):
            return "all-cases-checkpointed"

        def interrupted(attempt, progress_callback=None):
            raise KeyboardInterrupt

        for suite in (resumed, interrupted):
            with self.subTest(suite=suite.__name__):
                self.servers.__init__()
                adapter = LlamaCppAdapter()
                adapter.preflight_model(self.request())
                with mock.patch("infergrade.adapters.base.BaseAdapter.run_capability", side_effect=suite):
                    try:
                        adapter.run_capability(self.request())
                    except KeyboardInterrupt:
                        pass
                self.assertEqual(len(self.servers.commands), 1)
                self.assertTrue(self.servers.all_stopped())
                self.assertIsNone(adapter._retained_preflight_server)

    def test_speed_and_fidelity_runs_never_start_beside_a_retained_probe(self):
        simulated = self.request(simulate=True)
        for stage in (
            lambda adapter: adapter.run_deployment_profile(simulated, "interactive_chat_v1"),
            lambda adapter: adapter.run_fidelity(simulated),
        ):
            self.servers.__init__()
            adapter = LlamaCppAdapter()
            adapter.preflight_model(self.request())
            self.assertIsNone(self.servers.processes[0].returncode)
            stage(adapter)
            self.assertTrue(self.servers.all_stopped())
            self.assertIsNone(adapter._retained_preflight_server)
            self.assertEqual(len(self.servers.commands), 1)


class RunnerReleasesRetainedProbeTests(unittest.TestCase):
    """A failed or interrupted run reaps an actual retained child process."""

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="infergrade-handover-runner-")
        self.addCleanup(self.tempdir.cleanup)
        self.model_path = os.path.join(self.tempdir.name, "model.gguf")
        with open(self.model_path, "w", encoding="utf-8") as handle:
            handle.write("fake gguf")

    def run_until_ontology(self, failure):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(lambda: child.poll() is None and (child.kill(), child.wait()))
        output_dir = os.path.join(self.tempdir.name, "bundle-%s" % failure.__name__)
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            execution_mode="local_native",
            quant_artifact=self.model_path,
            output_dir=output_dir,
            simulate=False,
        )
        adapter = LlamaCppAdapter()
        artifact = mock.Mock(resolved_path=self.model_path, sha256="0" * 64, filename="model.gguf", cache_hit=True)
        popen = mock.Mock(return_value=child)
        with mock.patch.dict(os.environ, {"INFERGRADE_RUNTIME_CACHE_DIR": self.tempdir.name}), mock.patch(
            "infergrade.runner.get_adapter", return_value=adapter
        ), mock.patch("infergrade.runner.capture_environment", return_value={"accelerator_type": "metal"}), mock.patch(
            "infergrade.runner.resolve_quant_artifact", return_value=artifact
        ), mock.patch("infergrade.runner.resolve_runtime_lock", return_value=None), mock.patch(
            # Popen is patched process-wide below, so the host reading is injected: one normal macOS sample.
            "infergrade.runner.capture_machine_state", return_value={"memory_pressure_level": 1}
        ), mock.patch(
            "infergrade.native_ifeval.preflight", return_value={"protocol_id": "ifeval_native_packaged_v1"}
        ), mock.patch("infergrade.runner.build_ontology", side_effect=failure), mock.patch.object(
            adapter, "resolve_version", return_value="version: 1"
        ), mock.patch.object(adapter, "runtime_metadata", return_value={}), mock.patch.object(
            adapter, "_native_server_path", return_value=sys.executable
        ), mock.patch(
            "infergrade.adapters.llama_cpp._supports_automatic_fit", return_value=False
        ), mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen", popen), mock.patch(
            "infergrade.adapters.llama_cpp._wait_for_native_server_ready", return_value=("http://127.0.0.1:9", 1.0)
        ):
            with self.assertRaises(failure):
                run_infergrade(request)
        popen.assert_called_once()
        command = popen.call_args[0][0]
        self.assertEqual(command[command.index("-c") + 1], "4096")
        self.assertIsNotNone(child.poll())
        self.assertIsNone(adapter._retained_preflight_server)
        return output_dir

    def test_failure_after_preflight_reaps_retained_probe(self):
        output_dir = self.run_until_ontology(RuntimeError)
        with open(os.path.join(output_dir, "progress.json"), encoding="utf-8") as handle:
            progress = json.load(handle)
        self.assertEqual(progress["status"], "failed")
        self.assertEqual(progress["current_stage"], "ontology_build")

    def test_interrupt_after_preflight_reaps_retained_probe(self):
        self.run_until_ontology(KeyboardInterrupt)


if __name__ == "__main__":
    unittest.main()
