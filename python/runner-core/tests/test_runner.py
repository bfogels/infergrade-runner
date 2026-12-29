import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade.models import DeploymentExecution
from infergrade.models import RunRequest
from infergrade.runner import _memory_fit_payload, _recorded_elapsed_seconds, _verification_level, run_infergrade
from infergrade.validators import validate_bundle


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="infergrade-test-")

    def tearDown(self):
        shutil.rmtree(self.tempdir)

    def test_explicit_qualification_selection_runs_without_use_case(self):
        request = RunRequest(
            model="fixture/reasoning-v2",
            backend="llama.cpp",
            tier="canary",
            tier_was_explicit=True,
            benchmark_check_ids=["reasoning_constraint_stress_v2_qualification_v1"],
            output_dir=self.tempdir,
            simulate=True,
        )

        result = run_infergrade(request)
        with open(
            os.path.join(result["output_dir"], "results", "interactive_chat_v1.json"),
            "r",
            encoding="utf-8",
        ) as handle:
            record = json.load(handle)

        self.assertEqual(request.capability, "auto")
        self.assertNotEqual(record["capability"]["capability_status"], "skipped")
        self.assertIn(
            "reasoning_constraint_stress_v2_qualification_v1",
            record["capability"]["benchmark_selection"]["benchmark_check_ids"],
        )
        with open(os.path.join(result["output_dir"], "report.md"), "r", encoding="utf-8") as handle:
            report = handle.read()
        self.assertIn("## Qualification Diagnostics", report)
        self.assertIn("Evidence role: diagnostic only", report)

    def test_native_runtime_provenance_bounds_verified_tier(self):
        request = RunRequest(
            model="Qwen/Qwen3.5-4B",
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            quant_artifact="model.gguf",
            quant_artifact_sha256="a" * 64,
            simulate=False,
        )
        hardware = {"accelerator_type": "metal"}
        request.runtime_lock = {
            "runtime_build_id": "b" * 64,
            "content_scope": "selected_binary_set",
            "provenance_strength": "local_fingerprint_only",
        }
        self.assertEqual(_verification_level(request, hardware, "b9994"), "community")
        request.runtime_lock = {
            "runtime_build_id": "c" * 64,
            "content_scope": "managed_package",
            "provenance_strength": "checksum_verified",
        }
        self.assertEqual(_verification_level(request, hardware, "b9994"), "verified")

    def test_result_runtime_uses_recorded_wall_clock_interval(self):
        self.assertEqual(
            _recorded_elapsed_seconds("2026-07-16T20:22:40Z", "2026-07-16T20:50:01Z"),
            1641,
        )
        self.assertEqual(
            _recorded_elapsed_seconds("2026-07-16T20:50:01Z", "2026-07-16T20:22:40Z"),
            0,
        )
        self.assertEqual(
            _recorded_elapsed_seconds("2026-07-16T20:22:40", "2026-07-16T20:50:01Z"),
            0,
        )
        self.assertEqual(_recorded_elapsed_seconds("not-a-time", "2026-07-16T20:50:01Z"), 0)

    @mock.patch("infergrade.adapters.llama_cpp.LlamaCppAdapter.runtime_metadata", return_value={})
    def test_llama_run_does_not_inject_layers_before_automatic_fitting(self, metadata):
        for mode in ("local_native", "local_container"):
            request = RunRequest(
                model="Qwen/Qwen2.5-7B-Instruct", backend="llama.cpp", tier="canary",
                execution_mode=mode, simulate=True,
                output_dir=os.path.join(self.tempdir, "fit-default-" + mode),
            )
            with mock.patch("infergrade.adapters.llama_cpp.LlamaCppAdapter.default_backend_flags",
                            return_value=["--n-gpu-layers", "99"]) as defaults:
                run_infergrade(request)
            defaults.assert_not_called()
            self.assertEqual(request.backend_flags, [])

    def test_simulated_deployment_preserves_explicit_iteration_counts(self):
        output_dir = os.path.join(self.tempdir, "explicit-counts")
        run_infergrade(
            RunRequest(
                model="Qwen/Qwen2.5-7B-Instruct",
                backend="llama.cpp",
                tier="canary",
                output_dir=output_dir,
                simulate=True,
                deployment_warmup_runs=0,
                deployment_measured_runs=3,
            )
        )
        with open(os.path.join(output_dir, "results", "interactive_chat_v1.json"), "r", encoding="utf-8") as handle:
            result = json.load(handle)
        self.assertEqual(result["deployment"]["warmup_runs"], 0)
        self.assertEqual(result["deployment"]["measured_runs"], 3)

    def test_runtime_kv_without_reported_context_is_not_assigned_to_fallback_context(self):
        payload = _memory_fit_payload(
            {"kv_cache_bytes": 123456, "kv_cache_context_tokens": None},
            "interactive_chat_v1",
            4 * 1024**3,
        )
        self.assertEqual(payload["current_context_status"], "unknown")
        self.assertIsNone(payload["current_context"])

    def test_zero_context_and_measurements_are_treated_as_absent_at_runner_boundary(self):
        payload = _memory_fit_payload(
            {"kv_cache_bytes": 0, "kv_cache_context_tokens": 0, "model_buffer_bytes": 0, "peak_memory_mb": 0},
            "interactive_chat_v1",
            0,
        )
        self.assertEqual(payload["current_context_status"], "unknown")
        self.assertIsNone(payload["current_context"])

    def test_non_integer_runtime_context_is_rejected(self):
        for invalid in ("8192", 8192.0, True, False):
            with self.assertRaises(ValueError):
                _memory_fit_payload({"kv_cache_context_tokens": invalid}, "interactive_chat_v1", None)

    def test_non_integer_runtime_memory_evidence_is_rejected(self):
        for field in ("model_buffer_bytes", "kv_cache_bytes"):
            for invalid in (1.0, 0.0, True, False, "1"):
                with self.assertRaises(ValueError):
                    _memory_fit_payload({field: invalid}, "interactive_chat_v1", None)
        for invalid in (True, False, "1"):
            with self.assertRaises(ValueError):
                _memory_fit_payload({"peak_memory_mb": invalid}, "interactive_chat_v1", None)

    def test_run_creates_multi_profile_bundle_for_agentic_coding(self):
        output_dir = os.path.join(self.tempdir, "bundle")
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="agentic_coding",
            output_dir=output_dir,
            simulate=True,
        )
        result = run_infergrade(request)
        self.assertTrue(os.path.exists(os.path.join(output_dir, "manifest.json")))
        self.assertTrue(os.path.exists(os.path.join(output_dir, "validation.json")))
        self.assertTrue(os.path.exists(os.path.join(output_dir, "report.md")))
        self.assertTrue(result["report_path"].endswith("report.md"))
        self.assertTrue(os.path.isdir(os.path.join(output_dir, "results")))
        result_files = sorted(os.listdir(os.path.join(output_dir, "results")))
        self.assertEqual(result["result_count"], 2)
        self.assertEqual(result_files, ["interactive_chat_v1.json", "long_context_v1.json"])
        with open(os.path.join(output_dir, "results", "interactive_chat_v1.json"), "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertIn("ontology", payload)
        self.assertEqual(payload["ontology"]["checkpoint"]["checkpoint_name"], "Qwen2.5-7B-Instruct")
        self.assertEqual(payload["ontology"]["benchmark_subject"]["subject_kind"], "artifact_runtime_binding")
        self.assertEqual(payload["deployment"]["deployment_profile_id"], "interactive_chat_v1")
        self.assertEqual(payload["deployment"]["memory_fit"]["current_context_status"], "unknown")
        self.assertIsNone(payload["deployment"]["memory_fit"]["current_context"])
        self.assertEqual(
            sorted(payload["deployment"]["memory_fit"]["standard_contexts"]),
            ["2048", "32768", "8192"],
        )
        self.assertEqual(payload["capability"]["use_case"], "agentic_coding")
        self.assertEqual(payload["capability"]["capability_state"], "scored")
        self.assertEqual(payload["capability"]["benchmark_coverage"]["planned_count"], 3)
        self.assertEqual(payload["capability"]["benchmark_coverage"]["scored_count"], 2)
        self.assertIn("perplexity_reference_v1", payload["capability"]["selected_benchmark_check_ids"])
        self.assertEqual(len(payload["capability"]["capability_component_reports"]), 3)
        self.assertEqual(payload["fidelity"]["fidelity_state"], "not_yet_measured")
        self.assertEqual(payload["verification"]["verification_level"], "experimental")
        with open(os.path.join(output_dir, "report.md"), "r", encoding="utf-8") as handle:
            report = handle.read()
        self.assertIn("# InferGrade Runner Report", report)
        self.assertIn("Qwen2.5-7B-Instruct", report)
        self.assertIn("Deployment Metrics", report)
        self.assertIn("Reference suite", report)
        with open(os.path.join(output_dir, "progress.json"), "r", encoding="utf-8") as handle:
            progress = json.load(handle)
        self.assertEqual(progress["status"], "completed")
        self.assertEqual(progress["deployment_profiles"]["interactive_chat_v1"]["status"], "completed")

    def test_generation_policy_changes_normalized_configuration_identity(self):
        ids = []
        for index, preset in enumerate(("deterministic_v1", "deterministic_direct_answer_v1")):
            output_dir = os.path.join(self.tempdir, "policy-%d" % index)
            run_infergrade(
                RunRequest(
                    model="Qwen/Qwen3-4B",
                    backend="llama.cpp",
                    tier="canary",
                    use_case="general_assistant",
                    output_dir=output_dir,
                    generation_preset=preset,
                    simulate=True,
                )
            )
            with open(os.path.join(output_dir, "results", "interactive_chat_v1.json"), "r", encoding="utf-8") as handle:
                result = json.load(handle)
            ids.append(result["configuration"]["configuration_id"])
            self.assertEqual(result["configuration"]["generation_preset_id"], preset)
        self.assertNotEqual(ids[0], ids[1])

    def test_result_preserves_pinned_artifact_revision_in_configuration_identity(self):
        ids = []
        for index, revision in enumerate(("a" * 40, "b" * 40)):
            output_dir = os.path.join(self.tempdir, "artifact-revision-%d" % index)
            run_infergrade(
                RunRequest(
                    model="Qwen/Qwen3.5-4B",
                    backend="llama.cpp",
                    tier="canary",
                    output_dir=output_dir,
                    quant_artifact="hf://unsloth/Qwen3.5-4B-GGUF/model.gguf",
                    quant_artifact_revision=revision,
                    simulate=True,
                )
            )
            with open(
                os.path.join(output_dir, "results", "interactive_chat_v1.json"),
                "r",
                encoding="utf-8",
            ) as handle:
                result = json.load(handle)
            ids.append(result["configuration"]["configuration_id"])
            self.assertEqual(result["configuration"]["model_revision"], revision)
        self.assertNotEqual(ids[0], ids[1])

    def test_standalone_agent_dogfood_is_attributed_and_never_official_eligible(self):
        output_dir = os.path.join(self.tempdir, "agent-dogfood-bundle")
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            output_dir=output_dir,
            evidence_source="agent_dogfood",
            simulate=False,
        )
        with mock.patch("infergrade.runner.get_adapter") as get_adapter_mock, mock.patch(
            "infergrade.runner.capture_environment",
            return_value={"accelerator_type": "gpu", "accelerator_count": 1, "accelerator_vram_gb": 24},
        ):
            adapter = get_adapter_mock.return_value
            adapter.default_backend_flags.return_value = []
            adapter.resolve_version.return_value = "llama.cpp-test"
            adapter.runtime_metadata.return_value = {}
            from infergrade.models import CapabilityExecution, FidelityExecution
            adapter.run_capability.return_value = CapabilityExecution(
                use_case="general_assistant", suite_id=None, suite_ids=[], benchmark_tier="standard",
                benchmark_group_ids=[], benchmark_check_ids=[], components=["test"], score=0.8,
                score_method="test", component_scores={"test": 0.8}, confidence=0.5, status="completed",
            )
            adapter.run_fidelity.return_value = FidelityExecution(state="not_yet_measured")
            adapter.run_deployment_profile.return_value = DeploymentExecution(
                profile_id="interactive_chat_v1",
                metrics={
                    "ttft_p50_ms": 100.0, "ttft_p95_ms": 110.0,
                    "latency_p50_ms": 400.0, "latency_p95_ms": 450.0,
                    "decode_tokens_per_second_p50": 50.0, "decode_tokens_per_second_p95": 48.0,
                    "request_throughput_per_minute": 150.0, "peak_vram_mb": 1024.0,
                    "peak_memory_mb": 6144.0, "peak_memory_measurement_method": "process_rss",
                    "model_weights_bytes": 4 * 1024**3, "model_buffer_bytes": 5 * 1024**3,
                    "kv_cache_bytes": 256 * 1024**2, "kv_cache_context_tokens": 8192,
                    "load_time_ms": 250.0, "oom_or_failure_rate": 0.0,
                    "deployment_confidence": 0.9,
                },
                status="completed",
            )
            run_infergrade(request)
        payload = self.read_json(os.path.join(output_dir, "results", "interactive_chat_v1.json"))
        self.assertEqual(payload["provenance"]["evidence_source"], "agent_dogfood")
        self.assertEqual(payload["verification"]["local_comparison_grade_candidate"], "comparable")
        memory_fit = payload["deployment"]["memory_fit"]["current_context"]
        self.assertEqual(memory_fit["status"], "estimated")
        self.assertEqual(memory_fit["components"]["model_weights"]["source"], "artifact_exact")
        self.assertEqual(memory_fit["components"]["model_buffer"]["source"], "runtime_reported")
        self.assertEqual(memory_fit["components"]["kv_cache"]["source"], "runtime_reported")
        self.assertEqual(memory_fit["fit_verdict"], "not_evaluated")
        self.assertIsNone(memory_fit["required_memory"]["upper_bound_bytes"])
        self.assertEqual(
            payload["deployment"]["memory_fit"]["standard_contexts"]["8192"]
            ["components"]["observed_peak"]["source"],
            "unknown",
        )
        validation = self.read_json(os.path.join(output_dir, "validation.json"))
        self.assertEqual(validation["comparison_grade"], "comparable")

    @mock.patch("infergrade.native_ifeval.preflight", return_value={"protocol_id":"ifeval_native_packaged_v1"})
    def test_local_native_run_records_path_free_exact_runtime_receipt(self, evaluator_mock):
        from infergrade.models import CapabilityExecution, FidelityExecution

        output_dir = os.path.join(self.tempdir, "runtime-receipt")
        runtime_dir = os.path.join(self.tempdir, "llama-runtime")
        os.makedirs(runtime_dir)
        paths = {}
        for role, name in (("cli", "llama-cli"), ("server", "llama-server"), ("perplexity", "llama-perplexity")):
            path = os.path.join(runtime_dir, name)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("#!/bin/sh\necho %s\n" % role)
            os.chmod(path, 0o755)
            paths[role] = path
        request = RunRequest(
            model="Qwen/Qwen3.5-4B",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            output_dir=output_dir,
            execution_mode="local_native",
            llama_cpp_cli_path=paths["cli"],
            llama_cpp_server_path=paths["server"],
            llama_cpp_perplexity_path=paths["perplexity"],
            simulate=False,
        )
        messages = []
        with mock.patch("infergrade.runner.get_adapter") as get_adapter_mock, mock.patch(
            "infergrade.runner.capture_environment",
            return_value={"accelerator_type": "metal", "accelerator_count": 1},
        ):
            adapter = get_adapter_mock.return_value
            adapter.default_backend_flags.return_value = []
            adapter.resolve_version.return_value = "version: 9994"
            adapter.runtime_metadata.return_value = {
                "native_binary": paths["cli"],
                "native_server_binary": paths["server"],
            }
            adapter.run_capability.return_value = CapabilityExecution(
                use_case="general_assistant", suite_id=None, suite_ids=[], benchmark_tier="canary",
                benchmark_group_ids=[], benchmark_check_ids=[], components=[], score=None,
                score_method=None, component_scores={}, confidence=None, status="skipped",
            )
            adapter.run_fidelity.return_value = FidelityExecution(state="not_yet_measured")
            adapter.run_deployment_profile.return_value = DeploymentExecution(
                profile_id="interactive_chat_v1",
                metrics={
                    "ttft_p50_ms": 100.0, "ttft_p95_ms": 110.0,
                    "latency_p50_ms": 400.0, "latency_p95_ms": 450.0,
                    "decode_tokens_per_second_p50": 50.0, "decode_tokens_per_second_p95": 48.0,
                    "request_throughput_per_minute": 150.0, "peak_vram_mb": 0.0,
                    "load_time_ms": 250.0, "oom_or_failure_rate": 0.0,
                    "deployment_confidence": 0.5,
                },
                status="completed",
            )
            run_infergrade(request, emit_progress=messages.append)

        self.assertIn("Immutable runtime bound to this run.", messages)
        self.assertIn("Exact model loaded with the locked runtime before scoring.", messages)

        record = self.read_json(os.path.join(output_dir, "results", "interactive_chat_v1.json"))
        receipt = record["execution"]["runtime_receipt"]
        self.assertEqual(receipt["receipt_version"], "infergrade_runtime_receipt_v1")
        self.assertEqual(receipt["verification"]["postrun"], "passed")
        self.assertNotIn("files", receipt)
        self.assertEqual(len(receipt["role_files"]), 3)
        self.assertTrue(record["verification"]["backend_version_pinned"])
        self.assertEqual(record["verification"]["verification_level"], "community")
        self.assertIn("managed_runtime_provenance", record["verification"]["missing_requirements"])
        self.assertNotIn(self.tempdir, json.dumps(receipt, sort_keys=True))
        progress = self.read_json(os.path.join(output_dir, "progress.json"))
        self.assertEqual(progress["runtime_lock"]["runtime_build_id"], receipt["runtime_build_id"])
        backend_config = self.read_json(os.path.join(output_dir, "provenance", "backend_config.json"))
        self.assertEqual(backend_config["runtime_metadata"]["native_binary"], "llama-cli")
        manifest = self.read_json(os.path.join(output_dir, "manifest.json"))
        self.assertEqual(manifest["files"]["runtime_receipt"], "artifacts/receipts/runtime_receipt.json")
        full_receipt = self.read_json(os.path.join(output_dir, manifest["files"]["runtime_receipt"]))
        self.assertEqual(len(full_receipt["role_files"]), 3)
        self.assertGreaterEqual(len(full_receipt["files"]), len(full_receipt["role_files"]))
        self.assertNotIn(self.tempdir, json.dumps(full_receipt, sort_keys=True))

    def test_missing_native_evaluator_aborts_before_artifact_and_model_loading(self):
        request = RunRequest(model="fixture", backend="llama.cpp", tier="canary", use_case="general_assistant",
                             output_dir=os.path.join(self.tempdir, "missing-evaluator"), execution_mode="local_native", simulate=False)
        with mock.patch("infergrade.runner.get_adapter") as adapter_mock, mock.patch(
            "infergrade.runner.capture_environment", return_value={}
        ), mock.patch("infergrade.runner.resolve_quant_artifact") as artifact_mock, mock.patch(
            "infergrade.native_ifeval.preflight", side_effect=ValueError("native evaluator missing")
        ):
            with self.assertRaisesRegex(ValueError, "native evaluator missing"):
                run_infergrade(request)
        artifact_mock.assert_not_called()
        adapter_mock.return_value.preflight_model.assert_not_called()
        adapter_mock.return_value.run_capability.assert_not_called()

    @mock.patch("infergrade.native_ifeval.preflight", return_value={"protocol_id":"ifeval_native_packaged_v1"})
    def test_model_preflight_failure_aborts_before_capability_cases(self, evaluator_mock):
        output_dir = os.path.join(self.tempdir, "preflight-failure")
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            output_dir=output_dir,
            execution_mode="local_native",
            simulate=False,
        )
        with mock.patch("infergrade.runner.get_adapter") as get_adapter_mock, mock.patch(
            "infergrade.runner.capture_environment",
            return_value={"accelerator_type": "metal", "accelerator_count": 1},
        ), mock.patch(
            "infergrade.runner.resolve_runtime_lock",
            return_value=None,
        ):
            adapter = get_adapter_mock.return_value
            adapter.default_backend_flags.return_value = []
            adapter.resolve_version.return_value = "version: 8590"
            adapter.runtime_metadata.return_value = {"native_binary": "/opt/homebrew/bin/llama-cli"}
            adapter.preflight_model.side_effect = RuntimeError(
                "Native llama.cpp model compatibility preflight failed before capability execution. "
                "unknown model architecture: 'gemma4'"
            )

            with self.assertRaisesRegex(RuntimeError, "unknown model architecture"):
                run_infergrade(request)

        adapter.run_capability.assert_not_called()
        progress = self.read_json(os.path.join(output_dir, "progress.json"))
        self.assertEqual(progress["status"], "failed")
        self.assertEqual(progress["current_stage"], "backend_resolution")
        self.assertEqual(progress["errors"][-1]["stage"], "backend_resolution")

    def read_json(self, path):
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def test_default_output_dir_writes_capability_summary_inside_bundle(self):
        class FakeAdapter(object):
            def default_backend_flags(self):
                return []

            def resolve_version(self, simulate=True, request=None):
                return "llama.cpp-test"

            def runtime_metadata(self, request):
                return {"container_image": None, "container_runtime": None}

            def run_capability(self, request, progress_callback=None):
                from infergrade.capabilities import execute_capability_suite

                return execute_capability_suite(self, request, progress_callback=progress_callback)

            def generate_text(self, request, prompt, max_tokens):
                if "HARBOR-17" in prompt:
                    return {
                        "text": "HARBOR-17 uses q4_k_m.",
                        "status": "completed",
                        "error": None,
                        "latency_ms": 2400,
                        "time_to_first_token_ms": 120,
                        "tokens_per_second": 25,
                        "input_tokens": 40,
                        "output_tokens": 60,
                        "measurement_source": "test_runtime",
                    }
                if "READY" in prompt:
                    return {
                        "text": "READY local runner",
                        "status": "completed",
                        "error": None,
                        "latency_ms": 1600,
                        "time_to_first_token_ms": 80,
                        "tokens_per_second": 20,
                        "input_tokens": 32,
                        "output_tokens": 32,
                        "measurement_source": "test_runtime",
                    }
                return {
                    "text": "simulated answer",
                    "status": "completed",
                    "error": None,
                    "latency_ms": 2000,
                    "time_to_first_token_ms": 100,
                    "tokens_per_second": 22,
                    "input_tokens": 36,
                    "output_tokens": 44,
                    "measurement_source": "test_runtime",
                }

            def run_deployment_profile(self, request, profile_id, progress_callback=None):
                return DeploymentExecution(
                    profile_id=profile_id,
                    metrics={
                        "ttft_p50_ms": 100.0,
                        "ttft_p95_ms": 100.0,
                        "latency_p50_ms": 400.0,
                        "latency_p95_ms": 400.0,
                        "decode_tokens_per_second_p50": 50.0,
                        "decode_tokens_per_second_p95": 50.0,
                        "request_throughput_per_minute": 150.0,
                        "peak_vram_mb": 1024.0,
                        "load_time_ms": 250.0,
                        "oom_or_failure_rate": 0.0,
                        "deployment_confidence": 0.9,
                    },
                    status="completed",
                    artifacts={},
                )

        output_dir = os.path.join("runs", "capability-summary-default-output-test")
        shutil.rmtree(output_dir, ignore_errors=True)
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["multiturn_chat_memory_v1"],
            simulate=False,
        )

        result = None
        try:
            with mock.patch("infergrade.runner.get_adapter", return_value=FakeAdapter()):
                with mock.patch("infergrade.runner._bundle_id", return_value="capability-summary-default-output-test"):
                    result = run_infergrade(request)
            output_dir = result["output_dir"]
            with open(os.path.join(output_dir, "manifest.json"), "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.assertEqual(manifest["files"]["capability_summary"], "artifacts/capability/capability_summary.json")
            self.assertTrue(os.path.exists(os.path.join(output_dir, "artifacts", "capability", "capability_summary.json")))
            with open(os.path.join(output_dir, "results", "interactive_chat_v1.json"), "r", encoding="utf-8") as handle:
                result_record = json.load(handle)
            task_performance = result_record["capability"]["task_performance"]
            self.assertEqual(task_performance["measurement_status"], "measured")
            self.assertEqual(task_performance["measurement_sources"], ["test_runtime"])
            self.assertGreater(task_performance["time_per_task_seconds_median"], 0)
            self.assertGreater(task_performance["output_tokens_per_task_median"], 0)
        finally:
            shutil.rmtree(output_dir, ignore_errors=True)

    def test_real_run_records_artifact_resolution_metadata(self):
        artifact_path = os.path.join(self.tempdir, "model.gguf")
        with open(artifact_path, "wb") as handle:
            handle.write(b"runner-artifact-test")

        class FakeAdapter(object):
            def default_backend_flags(self):
                return []

            def resolve_version(self, simulate=True, request=None):
                return "llama.cpp-test"

            def runtime_metadata(self, request):
                return {"container_image": "infergrade-llama-cpp:test", "container_runtime": "docker"}

            def run_capability(self, request, progress_callback=None):
                from infergrade.models import CapabilityExecution

                return CapabilityExecution(
                    use_case=None,
                    suite_id=None,
                    suite_ids=[],
                    benchmark_tier=request.tier,
                    benchmark_group_ids=[],
                    benchmark_check_ids=[],
                    components=[],
                    score=None,
                    score_method=None,
                    component_scores={},
                    confidence=None,
                    status="skipped",
                )

            def run_fidelity(self, request):
                from infergrade.models import FidelityExecution

                return FidelityExecution(
                    state="measured",
                    reason_codes=["perplexity_measured"],
                    metrics={
                        "perplexity": {
                            "metric_name": "perplexity",
                            "value": 4.21,
                            "stderr": 0.12,
                            "status": "measured",
                            "comparability_key": "llama.cpp:infergrade_preview_text_v1:ctx128:stride0:out0",
                        }
                    },
                    context={"corpus_id": "infergrade_preview_text_v1"},
                )

            def run_deployment_profile(self, request, profile_id, progress_callback=None):
                return DeploymentExecution(
                    profile_id=profile_id,
                    metrics={
                        "ttft_p50_ms": 100.0,
                        "ttft_p95_ms": 100.0,
                        "latency_p50_ms": 400.0,
                        "latency_p95_ms": 400.0,
                        "decode_tokens_per_second_p50": 50.0,
                        "decode_tokens_per_second_p95": 50.0,
                        "request_throughput_per_minute": 150.0,
                        "peak_vram_mb": 1024.0,
                        "load_time_ms": 250.0,
                        "oom_or_failure_rate": 0.0,
                        "deployment_confidence": 0.9,
                    },
                    status="completed",
                    artifacts={},
                )

        output_dir = os.path.join(self.tempdir, "real-bundle")
        with open("schemas/examples/runtime_selector.macos_metal_managed.json", "r", encoding="utf-8") as handle:
            runtime_selector = json.load(handle)
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=artifact_path,
            output_dir=output_dir,
            runtime_selector=runtime_selector,
            simulate=False,
        )
        messages = []
        with mock.patch("infergrade.runner.get_adapter", return_value=FakeAdapter()):
            run_infergrade(request, emit_progress=messages.append)
        self.assertIn(
            "Exact model artifact resolved; configured size and digest constraints passed.",
            messages,
        )
        self.assertNotIn("Exact model loaded with the locked runtime before scoring.", messages)
        self.assertTrue(os.path.exists(os.path.join(output_dir, "artifacts", "receipts", "artifact_resolution.json")))
        with open(os.path.join(output_dir, "provenance", "model_artifact.json"), "r", encoding="utf-8") as handle:
            provenance = json.load(handle)
        self.assertEqual(provenance["quant_artifact"], artifact_path)
        self.assertIsNotNone(provenance["quant_artifact_sha256"])
        self.assertTrue(provenance["quant_artifact_resolved_path"].endswith("model.gguf"))
        with open(os.path.join(output_dir, "results", "interactive_chat_v1.json"), "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertTrue(payload["verification"]["artifact_pinned"])
        self.assertEqual(payload["execution"]["runtime_selector"]["support"]["tier"], "reference")
        self.assertEqual(payload["execution"]["runtime_selector"]["fallback"]["allowed"], False)
        self.assertEqual(payload["execution"]["container_image"], "infergrade-llama-cpp:test")
        self.assertEqual(payload["fidelity"]["fidelity_state"], "measured")
        self.assertEqual(payload["fidelity"]["perplexity"]["value"], 4.21)

    @mock.patch("infergrade.runner.windows_cuda_preflight")
    @mock.patch("infergrade.runner.get_adapter")
    def test_cuda_runtime_selector_blocks_before_backend_resolution(self, get_adapter_mock, windows_cuda_preflight_mock):
        windows_cuda_preflight_mock.return_value = {
            "selector": {
                "runtime_selector_version": "0.3",
                "runtime_family": "llama.cpp",
                "platform": {"system": "windows", "arch": "x86_64", "version": "11"},
                "accelerator": {"vendor": "nvidia", "api": "cuda"},
                "delivery": {
                    "mode": "user_selected",
                    "binary_set": "llama_cpp_windows_cuda_x86_64",
                    "source": "run_config",
                    "selected_by": "run_config",
                },
                "compatibility": {
                    "status": "blocked",
                    "reason_codes": ["fallback_not_allowed", "full_loop_not_proven"],
                    "probes": [],
                },
                "support": {"tier": "preview", "claim_boundary": "preflight only"},
                "fallback": {"allowed": False, "mode": None, "reason": "No silent fallback."},
            },
        }
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            output_dir=os.path.join(self.tempdir, "blocked-cuda"),
            execution_mode="local_native",
            runtime_selector={
                "accelerator": {"vendor": "nvidia", "api": "cuda"},
                "driver": {"cuda_major": "12"},
                "delivery": {"binary_set": "llama_cpp_windows_cuda_x86_64"},
            },
            simulate=False,
        )

        with self.assertRaisesRegex(ValueError, "refusing silent fallback"):
            run_infergrade(request)

        self.assertEqual(request.runtime_selector["compatibility"]["status"], "blocked")
        get_adapter_mock.assert_not_called()

    def test_selected_quant_fidelity_emits_capability_artifact_and_summary(self):
        artifact_path = os.path.join(self.tempdir, "model-q4_k_m.gguf")
        with open(artifact_path, "wb") as handle:
            handle.write(b"runner-quant-fidelity-test")

        class FakeAdapter(object):
            def default_backend_flags(self):
                return []

            def resolve_version(self, simulate=True, request=None):
                return "llama.cpp-test"

            def runtime_metadata(self, request):
                return {"native_perplexity_binary": "/opt/llama-perplexity", "runtime_source": "test"}

            def run_capability(self, request, progress_callback=None):
                from infergrade.models import CapabilityExecution

                return CapabilityExecution(
                    use_case=None,
                    suite_id=None,
                    suite_ids=[],
                    benchmark_tier=request.tier,
                    benchmark_group_ids=[],
                    benchmark_check_ids=[],
                    components=[],
                    score=None,
                    score_method=None,
                    component_scores={},
                    confidence=None,
                    status="skipped",
                    artifacts={},
                )

            def run_fidelity(self, request):
                from infergrade.models import FidelityExecution

                return FidelityExecution(
                    state="measured",
                    reason_codes=["perplexity_measured"],
                    metrics={
                        "perplexity": {
                            "metric_name": "perplexity",
                            "value": 3.25,
                            "stderr": 0.01,
                            "bits_per_byte": 1.44,
                            "duration_seconds": 12.5,
                            "corpus_token_count": 2048,
                            "corpus_byte_count": 8192,
                            "status": "measured",
                            "comparability_key": "legacy-key-replaced",
                            "protocol_id": "infergrade_perplexity_v1",
                            "corpus_id": "infergrade_quantfidelity_v1",
                            "corpus_revision": "sha256:test",
                            "protocol_parameters": {"ctx_size": 128, "stride": 0},
                        }
                    },
                    context={
                        "corpus_id": "infergrade_quantfidelity_v1",
                        "corpus_revision": "sha256:test",
                        "protocol_id": "infergrade_perplexity_v1",
                        "protocol_parameters": {"ctx_size": 128, "stride": 0},
                    },
                )

            def run_deployment_profile(self, request, profile_id, progress_callback=None):
                return DeploymentExecution(
                    profile_id=profile_id,
                    metrics={
                        "ttft_p50_ms": 100.0,
                        "ttft_p95_ms": 100.0,
                        "latency_p50_ms": 400.0,
                        "latency_p95_ms": 400.0,
                        "decode_tokens_per_second_p50": 50.0,
                        "decode_tokens_per_second_p95": 50.0,
                        "request_throughput_per_minute": 150.0,
                        "peak_vram_mb": 1024.0,
                        "load_time_ms": 250.0,
                        "oom_or_failure_rate": 0.0,
                        "deployment_confidence": 0.9,
                    },
                    status="completed",
                    artifacts={},
                )

        output_dir = os.path.join(self.tempdir, "quant-fidelity-bundle")
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["perplexity_reference_v1"],
            benchmark_group_ids=["quant_fidelity"],
            capability_suite_ids=["quant_fidelity"],
            quant_artifact=artifact_path,
            output_dir=output_dir,
            simulate=False,
        )

        with mock.patch("infergrade.runner.get_adapter", return_value=FakeAdapter()):
            run_infergrade(request)

        capability_run_path = os.path.join(output_dir, "artifacts", "capability", "perplexity_reference_v1", "capability_run.json")
        self.assertTrue(os.path.exists(capability_run_path))
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["evidence"]["surface"], "quant_fidelity")
        self.assertEqual(artifact["evidence"]["lane"], "reference")
        self.assertEqual(artifact["evidence"]["confidence_label"], "sampled_reference")
        self.assertTrue(artifact["evidence"]["experimental"])
        self.assertEqual(artifact["summary"]["score"], 3.25)
        self.assertEqual(artifact["summary"]["metrics"]["bits_per_byte"], 1.44)
        self.assertEqual(artifact["subject"]["model"]["model_family"]["family_name"], "Qwen2.5")
        self.assertTrue(artifact["subject"]["model"]["comparability_key"])
        self.assertNotEqual(artifact["subject"]["model"]["comparability_key"], "legacy-key-replaced")
        self.assertIn("not a global model-quality score", " ".join(artifact["claim_boundary"]["unsupported_claims"]))

        with open(os.path.join(output_dir, "artifacts", "capability", "perplexity_reference_v1", "summary.json"), "r", encoding="utf-8") as handle:
            fidelity_summary = json.load(handle)
        with open(os.path.join(output_dir, "artifacts", "capability", "perplexity_reference_v1", "fidelity_raw.json"), "r", encoding="utf-8") as handle:
            fidelity_raw = json.load(handle)
        self.assertEqual(fidelity_summary["comparability_key"], artifact["subject"]["model"]["comparability_key"])
        self.assertEqual(
            fidelity_raw["metrics"]["perplexity"]["comparability_key"],
            artifact["subject"]["model"]["comparability_key"],
        )

        with open(os.path.join(output_dir, "artifacts", "capability", "capability_summary.json"), "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        by_surface = {item["surface"]: item for item in summary["surfaces"]}
        quant = by_surface["quant_fidelity"]
        self.assertEqual(quant["state"], "scored")
        self.assertEqual(quant["lane"], "reference")
        self.assertEqual(quant["confidence_label"], "sampled_reference")
        self.assertEqual(quant["capability_artifacts"][0]["benchmark_id"], "perplexity_reference_v1")
        with open(os.path.join(output_dir, "results", "interactive_chat_v1.json"), "r", encoding="utf-8") as handle:
            result_record = json.load(handle)
        self.assertIn("perplexity_reference_v1", result_record["capability"]["selected_benchmark_check_ids"])
        self.assertIn("perplexity_reference_v1", result_record["capability"]["benchmark_coverage"]["planned_benchmark_ids"])
        self.assertIn(
            "perplexity_reference_v1",
            [item["benchmark_id"] for item in result_record["capability"]["benchmark_registry"]],
        )

    def test_skipped_capability_still_records_use_case(self):
        output_dir = os.path.join(self.tempdir, "capability-skipped")
        request = RunRequest(
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            capability="none",
            output_dir=output_dir,
            simulate=True,
        )
        run_infergrade(request)
        with open(os.path.join(output_dir, "results", "interactive_chat_v1.json"), "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["capability"]["use_case"], "general_assistant")
        self.assertEqual(payload["capability"]["capability_status"], "skipped")
        self.assertEqual(payload["capability"]["capability_state"], "skipped")
        self.assertIn("capability_disabled", payload["capability"]["capability_reason_codes"])
        self.assertEqual(payload["capability"]["capability_run_count"], 0)

    def test_failed_capability_still_records_failed_state_in_bundle(self):
        class FakeAdapter(object):
            def default_backend_flags(self):
                return []

            def resolve_version(self, simulate=True, request=None):
                return "llama.cpp-test"

            def runtime_metadata(self, request):
                return {"container_image": "infergrade-llama-cpp:test", "container_runtime": "docker"}

            def run_capability(self, request, progress_callback=None):
                from infergrade.models import CapabilityExecution

                return CapabilityExecution(
                    use_case="general_assistant",
                    suite_id="assistant_standard_v2",
                    suite_ids=["chat_instruction_following"],
                    benchmark_tier=request.tier,
                    benchmark_group_ids=["instruction_following"],
                    benchmark_check_ids=["ifeval"],
                    components=["IFEval"],
                    score=None,
                    score_method=None,
                    component_scores={},
                    confidence=None,
                    status="failed",
                    benchmark_results={
                        "ifeval": {
                            "benchmark_id": "ifeval",
                            "display_name": "IFEval",
                            "status": "failed",
                            "message": "container exited non-zero",
                        }
                    },
                )

            def run_fidelity(self, request):
                from infergrade.models import FidelityExecution

                return FidelityExecution(state="skipped", reason_codes=["fidelity_not_requested"], metrics={}, context={})

            def run_deployment_profile(self, request, profile_id, progress_callback=None):
                return DeploymentExecution(
                    profile_id=profile_id,
                    metrics={
                        "ttft_p50_ms": 100.0,
                        "ttft_p95_ms": 100.0,
                        "latency_p50_ms": 400.0,
                        "latency_p95_ms": 400.0,
                        "decode_tokens_per_second_p50": 50.0,
                        "decode_tokens_per_second_p95": 50.0,
                        "request_throughput_per_minute": 150.0,
                        "peak_vram_mb": 1024.0,
                        "load_time_ms": 250.0,
                        "oom_or_failure_rate": 0.0,
                        "deployment_confidence": 0.9,
                    },
                    status="completed",
                    artifacts={},
                )

        output_dir = os.path.join(self.tempdir, "capability-failed")
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            output_dir=output_dir,
            simulate=False,
        )
        with mock.patch("infergrade.runner.get_adapter", return_value=FakeAdapter()):
            run_infergrade(request)
        with open(os.path.join(output_dir, "results", "interactive_chat_v1.json"), "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["capability"]["capability_status"], "failed")
        self.assertEqual(payload["capability"]["capability_state"], "failed")
        self.assertIn("benchmark_execution_failed", payload["capability"]["capability_reason_codes"])
        self.assertEqual(payload["capability"]["benchmark_coverage"]["scored_count"], 0)
        self.assertEqual(payload["capability"]["capability_component_reports"][0]["status"], "failed")
        with open(os.path.join(output_dir, "report.md"), "r", encoding="utf-8") as handle:
            report = handle.read()
        self.assertIn("Capability state: failed", report)

    def test_existing_output_dir_requires_resume(self):
        output_dir = os.path.join(self.tempdir, "bundle")
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            output_dir=output_dir,
            simulate=True,
        )
        run_infergrade(request)
        with self.assertRaises(ValueError):
            run_infergrade(
                RunRequest(
                    model="Qwen/Qwen2.5-7B-Instruct",
                    backend="llama.cpp",
                    tier="canary",
                    output_dir=output_dir,
                    simulate=True,
                )
            )

    def test_resume_skips_completed_profiles(self):
        class FlakyAdapter(object):
            def __init__(self):
                self.calls = []

            def default_backend_flags(self):
                return []

            def resolve_version(self, simulate=True, request=None):
                return "llama.cpp-test"

            def runtime_metadata(self, request):
                return {"container_image": "infergrade-llama-cpp:test", "container_runtime": "docker"}

            def run_capability(self, request, progress_callback=None):
                from infergrade.models import CapabilityExecution

                return CapabilityExecution(
                    use_case=request.use_case,
                    suite_id="sim_suite",
                    suite_ids=["coding_code_editing"],
                    benchmark_tier=request.tier,
                    benchmark_group_ids=["coding_core"],
                    benchmark_check_ids=["evalplus_humaneval"],
                    components=["component_a"],
                    score=0.75,
                    score_method="simulated",
                    component_scores={"component_a": 0.75},
                    confidence=0.8,
                    status="completed",
                )

            def run_fidelity(self, request):
                from infergrade.models import FidelityExecution

                return FidelityExecution(
                    state="measured",
                    reason_codes=["perplexity_measured"],
                    metrics={"perplexity": {"value": 5.1, "status": "measured"}},
                    context={"corpus_id": "infergrade_preview_text_v1"},
                )

            def run_deployment_profile(self, request, profile_id, progress_callback=None):
                self.calls.append(profile_id)
                if profile_id == "long_context_v1" and self.calls.count(profile_id) == 1:
                    raise RuntimeError("simulated interruption")
                return DeploymentExecution(
                    profile_id=profile_id,
                    metrics={
                        "ttft_p50_ms": 120.0,
                        "ttft_p95_ms": 120.0,
                        "latency_p50_ms": 500.0,
                        "latency_p95_ms": 500.0,
                        "decode_tokens_per_second_p50": 40.0,
                        "decode_tokens_per_second_p95": 40.0,
                        "request_throughput_per_minute": 120.0,
                        "peak_vram_mb": 1500.0,
                        "load_time_ms": 200.0,
                        "oom_or_failure_rate": 0.0,
                        "deployment_confidence": 0.9,
                    },
                    status="completed",
                    artifacts={},
                )

        adapter = FlakyAdapter()
        output_dir = os.path.join(self.tempdir, "resume-bundle")
        initial_request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="agentic_coding",
            output_dir=output_dir,
            simulate=True,
        )
        with mock.patch("infergrade.runner.get_adapter", return_value=adapter):
            with self.assertRaises(RuntimeError):
                run_infergrade(initial_request)
            with open(os.path.join(output_dir, "report.md"), "r", encoding="utf-8") as handle:
                failure_report = handle.read()
            self.assertIn("failed before a complete bundle was finalized", failure_report)
            self.assertIn("simulated interruption", failure_report)
            resumed = run_infergrade(
                RunRequest(
                    model="Qwen/Qwen2.5-7B-Instruct",
                    backend="llama.cpp",
                    tier="standard",
                    use_case="agentic_coding",
                    output_dir=output_dir,
                    resume=True,
                    simulate=True,
                )
            )

        self.assertEqual(adapter.calls, ["interactive_chat_v1", "long_context_v1", "long_context_v1"])
        self.assertEqual(resumed["result_count"], 2)
        with open(os.path.join(output_dir, "progress.json"), "r", encoding="utf-8") as handle:
            progress = json.load(handle)
        self.assertEqual(progress["status"], "completed")
        self.assertEqual(progress["deployment_profiles"]["interactive_chat_v1"]["status"], "completed")
        self.assertEqual(progress["deployment_profiles"]["long_context_v1"]["status"], "completed")
        with open(os.path.join(output_dir, "summary.json"), "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        self.assertEqual(summary["result_count"], 2)

    def test_resume_stops_on_checkpoint_mismatch_even_before_first_deployment(self):
        from dataclasses import replace
        from infergrade.adapters.base import BaseAdapter
        from infergrade.answer_constraints import RAW_CONSTRAINT_PROTOCOL

        # Exercise the real suite and adapter exception handling with synthetic answers.
        class Adapter(BaseAdapter):
            def run_capability(self, request, progress_callback=None):
                return super().run_capability(replace(request, simulate=False), progress_callback)

        check = "reasoning_exact_answer_v1"
        profiles = ["interactive_chat_v1", "long_context_v1"]
        for stopped_profile in profiles:
            with self.subTest(profile=stopped_profile):
                root = Path(self.tempdir) / stopped_profile
                request = RunRequest(
                    model="fixture/checkpoint", backend="llama.cpp", simulate=True, tier="canary",
                    use_case="reasoning", benchmark_check_ids=[check, *profiles], output_dir=str(root),
                )
                adapter = Adapter()
                adapter.generate_text = mock.Mock(return_value={"text": "no"})
                adapter.native_raw_constraint_protocol = mock.Mock(return_value=None)
                adapter.run_deployment_profile = mock.Mock(wraps=adapter.run_deployment_profile)

                def interrupt(message):
                    if message.startswith("Running deployment profile " + stopped_profile):
                        raise RuntimeError("fixture interrupted")

                with mock.patch("infergrade.runner.get_adapter", return_value=adapter), \
                     mock.patch("infergrade.runner.capture_environment", return_value={}):
                    with self.assertRaisesRegex(RuntimeError, "fixture interrupted"):
                        run_infergrade(request, emit_progress=interrupt)
                    evidence = root / "artifacts" / "capability"
                    originals = {p: p.read_bytes() for p in evidence.rglob("*") if p.is_file()}
                    self.assertIn(evidence / check / "summary.json", originals)
                    adapter.generate_text.reset_mock()
                    adapter.run_deployment_profile.reset_mock()
                    adapter.native_raw_constraint_protocol.return_value = RAW_CONSTRAINT_PROTOCOL
                    with self.assertRaisesRegex(ValueError, "refusing unsafe reuse.*different output directory"):
                        run_infergrade(replace(request, resume=True))
                    adapter.generate_text.assert_not_called()
                    adapter.run_deployment_profile.assert_not_called()
                    self.assertEqual({p: p.read_bytes() for p in originals}, originals)
                    self.assertEqual(json.loads((root / "progress.json").read_text())["status"], "failed")
                    adapter.native_raw_constraint_protocol.return_value = None
                    self.assertTrue(run_infergrade(replace(request, resume=True))["validation"]["valid"])
                    adapter.generate_text.assert_not_called()
                    self.assertEqual(adapter.run_deployment_profile.call_count, 2 - profiles.index(stopped_profile))

    def _resume_fixture(self, change=None, *, capability="auto", after_cleanup=False):
        from infergrade.adapters.base import BaseAdapter

        check = "reasoning_exact_answer_v1"
        request = RunRequest(
            model="fixture/resume", backend="llama.cpp", tier="canary", simulate=True,
            deployment_profiles=["interactive_chat_v1", "long_context_v1"],
            capability=capability, benchmark_check_ids=[check] if capability != "none" else [],
            output_dir=self.tempdir, resume=change is not None,
        )
        adapter = BaseAdapter()

        def run_capability(attempt, progress_callback=None):
            execution = BaseAdapter.run_capability(adapter, attempt)
            if capability == "none":
                self.assertEqual(attempt.output_dir, self.tempdir)
                return execution
            directory = Path(attempt.output_dir, "artifacts", "capability", check)
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint = directory / "case-checkpoint.jsonl"
            summary = directory / "summary.json"
            if attempt.resume:
                if after_cleanup:
                    self.assertFalse(checkpoint.exists())
                else:
                    self.assertEqual(checkpoint.read_text(), "original")
            checkpoint.write_text("attempt" if attempt.resume else "original")
            summary.write_text(json.dumps({"status": "completed", "attempt": attempt.resume}))
            prediction = {"case_id": "second", "completion": "8" if change == "answer" else "9"}
            if change == "retry":
                prediction["direct_answer_protocol_recovery"] = {"status": "recovered"}
            (directory / "predictions.jsonl").write_text(
                json.dumps({"case_id": "first", "completion": "no"}) + "\n" + json.dumps(prediction) + "\n"
            )
            if change == "interrupt":
                raise KeyboardInterrupt()
            execution.artifacts[check] = {"summary_path": str(summary)}
            execution.status = "failed" if change == "status" else "completed"
            execution.score = 1.0 if change == "score" else 0.5
            execution.component_scores = {check: 1.0 if change == "component" else 0.5}
            execution.task_performance = {
                "item_observations": [{"task_key": "first", "protocol_recovery": change == "recovery"}],
            }
            execution.benchmark_results[check] = {
                "status": "failed" if change == "check_status" else "completed",
                "primary_metric": {"name": "exact_answer_accuracy", "value": 0.5},
                "protocol_identity": {"fingerprint_sha256": ("b" if change == "protocol" else "a") * 64},
                "phase_timings": {"total_wall_seconds": 1 if attempt.resume else 10},
                "case_results": [
                    {
                        "case_id": "different" if change == "case_id" else "first",
                        "score": 0 if change == "swap" else 1,
                        "format_valid": change != "format",
                        "output_token_budget": 512 if change == "budget" else 32,
                        "output_tokens": 2 if change == "tokens" else 1,
                        "latency_ms": 123 if change == "latency" else 45,
                    },
                    {"case_id": "second", "score": 1 if change == "swap" else 0},
                ],
            }
            return execution

        def interrupt(message):
            if not after_cleanup and not request.resume and message.startswith("Running deployment profile long_context_v1"):
                raise RuntimeError("fixture interrupted")

        with mock.patch("infergrade.runner.get_adapter", return_value=adapter), \
             mock.patch("infergrade.runner.capture_environment", return_value={}), \
             mock.patch.object(adapter, "run_capability", side_effect=run_capability):
            return run_infergrade(request, emit_progress=interrupt)

    def test_partial_resume_rejects_changed_capability_before_replacing_evidence(self):
        with self.assertRaisesRegex(RuntimeError, "fixture interrupted"):
            self._resume_fixture()
        root = Path(self.tempdir)
        profile = root / "results" / "interactive_chat_v1.json"
        evidence = root / "artifacts" / "capability" / "reasoning_exact_answer_v1"
        originals = {path: path.read_bytes() for path in [profile, *evidence.iterdir()]}
        for change in ("protocol", "status", "score", "component", "check_status", "interrupt"):
            with self.subTest(change=change):
                if change == "interrupt":
                    with self.assertRaises(KeyboardInterrupt):
                        self._resume_fixture(change)
                else:
                    with self.assertRaisesRegex(ValueError, "capability evidence differs.*interactive_chat_v1"):
                        self._resume_fixture(change)
                    progress = json.loads((root / "progress.json").read_text())
                    self.assertEqual(progress["status"], "failed")
                    self.assertEqual(progress["current_stage"], "capability")
                    self.assertEqual(progress["deployment_profiles"]["interactive_chat_v1"]["status"], "completed")
                self.assertEqual({path: path.read_bytes() for path in originals}, originals)
                self.assertFalse((root / "results" / "long_context_v1.json").exists())
                self.assertFalse((root / "validation.json").exists())
                self.assertFalse(validate_bundle(self.tempdir).valid)
                self.assertFalse(list(root.glob(".resume-*")))

    def _legacy_failure_after_cleanup(self):
        # Older versions could rewrite completed progress when the final callback failed.
        from infergrade.progress import load_progress, mark_failed

        self._resume_fixture(after_cleanup=True)
        mark_failed(self.tempdir, load_progress(self.tempdir), "finalization", None, "fixture interrupted")

    def test_completed_bundle_notifications_are_best_effort(self):
        from infergrade.adapters.base import BaseAdapter

        root = Path(self.tempdir)
        messages = []

        def notify(message):
            if message.startswith(("Completed bundle ", "Reused completed bundle ")):
                messages.append(message)
                if len(messages) == 1:
                    raise BrokenPipeError("closed progress stream")
                raise RuntimeError("observer unavailable")

        def request(resume=False):
            return RunRequest(model="fixture/terminal", backend="llama.cpp", tier="canary",
                              deployment_profiles=["interactive_chat_v1"], output_dir=self.tempdir,
                              simulate=True, resume=resume)

        with mock.patch("infergrade.runner.mark_runtime_lock_failed") as failed, \
             mock.patch("infergrade.runner.get_adapter", return_value=BaseAdapter()), \
             mock.patch("infergrade.runner.capture_environment", return_value={}) as capture:
            first = run_infergrade(request(), notify)
            originals = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            resumed = run_infergrade(request(True), notify)
            self.assertEqual(capture.call_count, 1)
            failed.assert_not_called()

        self.assertEqual(len(messages), 2)
        self.assertEqual(first, resumed)
        self.assertTrue(first["validation"]["valid"])
        self.assertEqual(json.loads((root / "progress.json").read_text())["status"], "completed")
        self.assertNotIn("failed before a complete bundle", (root / "report.md").read_text())
        self.assertEqual({p: p.read_bytes() for p in originals}, originals)

    def test_completed_bundle_notifications_preserve_interrupts(self):
        from infergrade.adapters.base import BaseAdapter

        def notify(message):
            if message.startswith(("Completed bundle ", "Reused completed bundle ")):
                raise KeyboardInterrupt()

        with mock.patch("infergrade.runner.get_adapter", return_value=BaseAdapter()), \
             mock.patch("infergrade.runner.capture_environment", return_value={}) as capture:
            for resume in (False, True):
                request = RunRequest(model="fixture/terminal", backend="llama.cpp", tier="canary",
                                     deployment_profiles=["interactive_chat_v1"], output_dir=self.tempdir,
                                     simulate=True, resume=resume)
                with self.assertRaises(KeyboardInterrupt):
                    run_infergrade(request, notify)
                progress = json.loads(Path(self.tempdir, "progress.json").read_text())
                self.assertEqual(progress["status"], "completed")
            self.assertEqual(capture.call_count, 1)

    def test_resume_after_checkpoint_cleanup_requires_same_cases_even_when_score_matches(self):
        self._legacy_failure_after_cleanup()
        root = Path(self.tempdir)
        paths = [root / "results", root / "artifacts" / "capability"]
        original = {path: path.read_bytes() for folder in paths for path in folder.rglob("*") if path.is_file()}
        self.assertFalse(list(root.rglob("case-checkpoint.jsonl")))
        for change in ("swap", "case_id", "format", "budget", "tokens", "latency", "recovery", "retry", "answer"):
            with self.subTest(change=change):
                reason = "answer predictions differ" if change in ("retry", "answer") else "capability evidence differs"
                with self.assertRaisesRegex(ValueError, reason):
                    self._resume_fixture(change, after_cleanup=True)
                self.assertEqual({path: path.read_bytes() for path in original}, original)
                self.assertEqual(json.loads((root / "progress.json").read_text())["status"], "failed")
                self.assertFalse(list(root.rglob("case-checkpoint.jsonl")))
        self.assertTrue(self._resume_fixture("matching", after_cleanup=True)["validation"]["valid"])

    def test_resume_cannot_replace_missing_predictions_with_a_different_answer_at_the_same_score(self):
        self._legacy_failure_after_cleanup()
        root = Path(self.tempdir)
        original = {path: path.read_bytes() for path in (root / "results").glob("*.json")}
        predictions = root / "artifacts" / "capability" / "reasoning_exact_answer_v1" / "predictions.jsonl"
        predictions.unlink()
        with self.assertRaisesRegex(ValueError, "missing answer predictions"):
            self._resume_fixture("answer", after_cleanup=True)
        self.assertEqual({path: path.read_bytes() for path in original}, original)
        self.assertFalse(predictions.exists())
        self.assertFalse(list(root.rglob("case-checkpoint.jsonl")))

    def test_partial_resume_accepts_matching_legacy_checks_without_aggregate_identity(self):
        with self.assertRaisesRegex(RuntimeError, "fixture interrupted"):
            self._resume_fixture()
        root = Path(self.tempdir)
        profile = root / "results" / "interactive_chat_v1.json"
        legacy = json.loads(profile.read_text())
        del legacy["capability"]["benchmark_protocol_identity"]
        profile.write_text(json.dumps(legacy))
        result = self._resume_fixture("matching")
        self.assertTrue(result["validation"]["valid"])
        self.assertEqual(json.loads(profile.read_text()), legacy)
        resumed = json.loads((root / "results" / "long_context_v1.json").read_text())
        paths = resumed["capability"]["capability_artifacts"]["reasoning_exact_answer_v1"]
        self.assertTrue(json.loads(Path(paths["summary_path"]).read_text())["attempt"])
        self.assertFalse(list(root.glob(".resume-*")))
        for path in root.rglob("*.json"):
            self.assertNotIn(".resume-", path.read_text(), path)

    def test_partial_resume_skips_capability_guard_when_disabled(self):
        with self.assertRaisesRegex(RuntimeError, "fixture interrupted"):
            self._resume_fixture(capability="none")
        result = self._resume_fixture("matching", capability="none")
        self.assertEqual(result["result_count"], 2)
        self.assertTrue(result["validation"]["valid"])

    def test_resume_completed_bundle_reuses_existing_summary(self):
        output_dir = os.path.join(self.tempdir, "completed-bundle")
        first = run_infergrade(
            RunRequest(
                model="Qwen/Qwen2.5-7B-Instruct",
                backend="llama.cpp",
                tier="canary",
                output_dir=output_dir,
                simulate=True,
            )
        )
        with mock.patch("infergrade.runner.capture_environment", side_effect=AssertionError("should not recapture")):
            resumed = run_infergrade(
                RunRequest(
                    model="Qwen/Qwen2.5-7B-Instruct",
                    backend="llama.cpp",
                    tier="canary",
                    output_dir=output_dir,
                    resume=True,
                    simulate=True,
                )
            )
        self.assertEqual(first["bundle_id"], resumed["bundle_id"])
        self.assertEqual(first["summary_path"], resumed["summary_path"])


if __name__ == "__main__":
    unittest.main()
