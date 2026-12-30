import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import io
import json
import os
import runpy
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade import __version__
from infergrade.adapters.llama_cpp import (
    LlamaCppAdapter,
    _DEFAULT_IMAGE,
    _capability_context_size,
    _compute_ttft_ms,
    _decode_utf8_lossy,
    _fetch_container_logs,
    _llama_generation_protocol_error,
    _metrics_from_server_completion,
    _parse_llama_memory_allocations,
    _parse_llama_timings,
    _parse_perplexity_output,
    _prepare_llama_prompt,
    _prepare_llama_server_chat,
    _read_log_file,
    _read_gguf_architecture,
    _safe_tokens_per_second,
    _sample_container_cgroup_memory,
    _sample_process_rss_mb,
    _start_container_memory_monitor,
    _stop_container_memory_monitor,
    _stream_server_completion,
    _stream_server_chat_completion,
    _uses_native_chat_template_server,
    _uses_native_direct_answer_server,
    _validate_direct_answer_server_completion,
)
from infergrade.answer_constraints import GPQA, MMLU, constraint_fields, exact_constraint
from infergrade.generation_policies import (
    REASONING_CONSTRAINT_STRESS_QUALIFICATION_THINKING_POLICY_ID,
    resolve_generation_policy,
)
from infergrade.models import RunRequest
from infergrade.profiles import DIRECT_ANSWER_GENERATION_PRESET
from infergrade.runtimes import select_llama_cpp_runtime
from infergrade.utils import stable_hash
from infergrade.capabilities import (
    CAPABILITY_BENCHMARKS,
    CapabilityCheckpointError,
    _append_case_checkpoint,
    _case_checkpoint_fingerprint,
    _case_checkpoint_path,
    _coding_static_repair_cases,
    _generate_predictions,
    _reasoning_exact_answer_cases,
)


_FAKE_TIMING_LOG = """
llama_print_timings:        load time =     617.57 ms
llama_print_timings: prompt eval time =     574.22 ms /    16 tokens (35.89 ms per token, 27.87 tokens per second)
llama_print_timings:        eval time =    1285.25 ms /    32 runs   (40.16 ms per token, 24.90 tokens per second)
llama_print_timings:       total time =    1901.48 ms /    48 tokens
"""

_FAKE_SUMMARY_LOG = """
[ Prompt: 65.2 t/s | Generation: 25.1 t/s ]
"""

_FAKE_SERVER_LOG = """
llama_model_load:        CPU_Mapped model buffer size =   108.50 MiB
llama_model_load:      Metal_Mapped model buffer size =  3776.15 MiB
llama_kv_cache_init:      Metal0 KV buffer size =   512.00 MiB
slot print_timing: id  2 | task 2 |
prompt eval time =    2185.99 ms /     8 tokens (  273.25 ms per token,     3.66 tokens per second)
       eval time =     908.05 ms /     6 tokens (  151.34 ms per token,     6.61 tokens per second)
      total time =    3094.04 ms /    14 tokens
"""

_FAKE_SERVER_COMPLETION = {
    "elapsed_ms": 3145.85,
    "first_token_ms": 2242.26,
    "first_content_ms": 2242.26,  # stream parsers report the first answer-content time for deployment TTFT
    "text": "Good day to you.",
    "final_payload": {
        "tokens_predicted": 6,
        "tokens_evaluated": 8,
        "timings": {
            "prompt_n": 8,
            "prompt_ms": 2189.581,
            "prompt_per_second": 3.6536670714625306,
            "predicted_n": 6,
            "predicted_ms": 904.755,
            "predicted_per_second": 6.631629557172937,
        },
    },
}

_FAKE_PERPLEXITY_LOG = """
perplexity: calculating perplexity over 16 chunks, n_ctx=128, batch_size=2048, n_seq=16
perplexity: 28.96 seconds per pass - ETA Final estimate: PPL = 1.6244 +/- 0.07827
llama_perf_context_print:       total time =   28989.04 ms /  2049 tokens
"""


class LlamaCppAdapterTests(unittest.TestCase):
    def setUp(self):
        # Process tests mock Popen; fitting's separate help probe is covered by
        # test_native_cuda_guards and must not launch a host-installed runtime.
        fit_probe = mock.patch("infergrade.adapters.llama_cpp._supports_automatic_fit", return_value=False)
        fit_probe.start()
        self.addCleanup(fit_probe.stop)
        self.tempdir = tempfile.TemporaryDirectory(prefix="infergrade-llama-adapter-")
        self.env_patch = mock.patch.dict(os.environ, {"INFERGRADE_RUNTIME_CACHE_DIR": self.tempdir.name})
        self.env_patch.start()
        self.model_path = os.path.join(self.tempdir.name, "model.gguf")
        with open(self.model_path, "w", encoding="utf-8") as handle:
            handle.write("fake gguf")

    def tearDown(self):
        self.env_patch.stop()
        self.tempdir.cleanup()

    def test_capability_context_size_honors_only_anchored_reviewed_buckets(self):
        self.assertEqual(
            _capability_context_size("InferGrade nominal context bucket: 8192 tokens.\nfixture"),
            8192,
        )
        self.assertEqual(_capability_context_size("short ordinary prompt"), 4096)
        self.assertEqual(
            _capability_context_size("InferGrade nominal context bucket: 32768 tokens.\nfixture"),
            32768,
        )
        self.assertEqual(
            _capability_context_size("InferGrade nominal context bucket: 65536 tokens.\nfixture"),
            65536,
        )
        self.assertEqual(
            _capability_context_size("InferGrade nominal context bucket: 131072 tokens.\nfixture"),
            131072,
        )
        self.assertEqual(
            _capability_context_size("source text\nInferGrade nominal context bucket: 65536 tokens."),
            4096,
        )

    @mock.patch(
        "infergrade.adapters.llama_cpp._start_gpu_monitor",
        return_value={"baseline_vram_mb": None, "samples": [], "stop_event": None, "thread": None},
    )
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen", side_effect=OSError("launch failed"))
    @mock.patch.object(LlamaCppAdapter, "_native_server_path", return_value="/missing/llama-server")
    def test_native_startup_failure_preserves_original_error(self, _server_path_mock, _popen_mock, _gpu_monitor_mock):
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            llama_cpp_server_path="/missing/llama-server",
            simulate=False,
        )

        result = adapter._run_native_benchmark(
            request=request,
            model_path=self.model_path,
            profile_id="interactive_chat_v1",
            profile_spec={"ctx_size": 2048, "prompt": "hello", "max_tokens": 8},
            is_warmup=False,
            iteration=1,
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "launch failed")
        self.assertIsNone(result["peak_memory_mb"])

    def test_parse_llama_timings_extracts_expected_metrics(self):
        parsed = _parse_llama_timings(_FAKE_TIMING_LOG)
        self.assertEqual(parsed["load_time_ms"], 617.57)
        self.assertEqual(parsed["prompt_eval_time_ms"], 574.22)
        self.assertEqual(parsed["eval_tokens_per_second"], 24.9)
        self.assertEqual(_compute_ttft_ms(parsed), 614.38)
        self.assertEqual(_safe_tokens_per_second(parsed), 24.9)

    def test_parse_llama_timings_extracts_summary_throughput(self):
        parsed = _parse_llama_timings(_FAKE_SUMMARY_LOG)
        self.assertEqual(parsed["prompt_tokens_per_second"], 65.2)
        self.assertEqual(parsed["eval_tokens_per_second"], 25.1)

    def test_parse_llama_memory_allocations_keeps_model_and_kv_distinct(self):
        parsed = _parse_llama_memory_allocations(_FAKE_SERVER_LOG)
        self.assertEqual(parsed["model_buffer_bytes"], 4073350758)
        self.assertEqual(parsed["kv_cache_bytes"], 536870912)

    def test_sample_process_rss_reports_current_process_working_set(self):
        self.assertGreater(_sample_process_rss_mb(os.getpid()), 0)

    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_sample_container_memory_prefers_kernel_cgroup_peak(self, run_mock):
        run_mock.return_value = mock.Mock(returncode=0, stdout="container_cgroup_v2_peak:1258291200\n")
        value, method = _sample_container_cgroup_memory("infergrade-test")
        self.assertEqual(value, 1200.0)
        self.assertEqual(method, "container_cgroup_v2_peak")
        self.assertEqual(run_mock.call_args[0][0][0:3], ["docker", "exec", "infergrade-test"])

    @mock.patch("infergrade.adapters.llama_cpp._sample_container_cgroup_memory")
    def test_stop_container_memory_monitor_keeps_largest_sample_and_method(self, sample_mock):
        sample_mock.return_value = (900.0, "container_cgroup_v2_peak")
        stop_event = mock.Mock()
        handle = {
            "stop_event": stop_event,
            "thread": None,
            "samples": [
                (850.0, "container_cgroup_current_sampled"),
                (950.0, "container_cgroup_v2_peak"),
            ],
            "container_name": "infergrade-test",
        }
        value, method = _stop_container_memory_monitor(handle)
        self.assertEqual(value, 950.0)
        self.assertEqual(method, "container_cgroup_v2_peak")
        stop_event.set.assert_called_once_with()

    @mock.patch("infergrade.adapters.llama_cpp.threading.Thread")
    @mock.patch("infergrade.adapters.llama_cpp._sample_container_cgroup_memory")
    def test_container_kernel_peak_counter_does_not_start_polling_thread(self, sample_mock, thread_mock):
        sample_mock.return_value = (900.0, "container_cgroup_v2_peak")
        handle = _start_container_memory_monitor("infergrade-test")
        self.assertFalse(handle["polling"])
        self.assertIsNone(handle["thread"])
        thread_mock.assert_not_called()

    @mock.patch("infergrade.adapters.llama_cpp.threading.Thread")
    @mock.patch("infergrade.adapters.llama_cpp._sample_container_cgroup_memory")
    def test_container_current_counter_starts_bounded_polling_fallback(self, sample_mock, thread_mock):
        sample_mock.return_value = (850.0, "container_cgroup_current_sampled")
        thread = mock.Mock()
        thread_mock.return_value = thread
        handle = _start_container_memory_monitor("infergrade-test")
        self.assertTrue(handle["polling"])
        self.assertIs(handle["thread"], thread)
        thread.start.assert_called_once_with()

    def test_metrics_from_server_completion_extracts_ttft_load_and_prompt_speed(self):
        metrics = _metrics_from_server_completion(
            completion=_FAKE_SERVER_COMPLETION,
            parsed_timings=_parse_llama_timings(_FAKE_SERVER_LOG),
            load_time_ms=1675.42,
            peak_vram_mb=1536.0,
        )
        self.assertEqual(metrics["ttft_ms"], 2242.26)
        self.assertEqual(metrics["latency_ms"], 3145.85)
        self.assertEqual(metrics["prompt_tokens_per_second"], 3.6537)
        self.assertEqual(metrics["decode_tokens_per_second"], 6.6316)
        self.assertEqual(metrics["load_time_ms"], 1675.42)
        self.assertEqual(metrics["peak_vram_mb"], 1536.0)

    def test_parse_perplexity_output_extracts_value_and_context(self):
        parsed = _parse_perplexity_output(_FAKE_PERPLEXITY_LOG)
        self.assertEqual(parsed["perplexity"], 1.6244)
        self.assertEqual(parsed["stderr"], 0.07827)
        self.assertEqual(parsed["corpus_token_count"], 2049)
        self.assertEqual(parsed["duration_seconds"], 28.989)

    def test_decode_utf8_lossy_replaces_invalid_bytes(self):
        self.assertEqual(_decode_utf8_lossy(b"ok\xc4bad"), "ok\ufffdbad")
        self.assertEqual(_decode_utf8_lossy("already text"), "already text")
        self.assertEqual(_decode_utf8_lossy(None), "")

    @mock.patch("infergrade.adapters.llama_cpp._stop_process")
    @mock.patch(
        "infergrade.adapters.llama_cpp._wait_for_native_server_ready",
        return_value=("http://127.0.0.1:8123", 321.0),
    )
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen")
    @mock.patch.object(LlamaCppAdapter, "_native_server_path", return_value="/opt/homebrew/bin/llama-server")
    def test_native_model_preflight_loads_exact_artifact_before_benchmarking(
        self,
        _server_path_mock,
        popen_mock,
        wait_mock,
        stop_mock,
    ):
        process = mock.Mock()
        popen_mock.return_value = process
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            backend="llama.cpp",
            tier="standard",
            execution_mode="local_native",
            quant_artifact=self.model_path,
            simulate=False,
        )

        LlamaCppAdapter().preflight_model(request)

        command = popen_mock.call_args[0][0]
        self.assertEqual(command[0], "/opt/homebrew/bin/llama-server")
        self.assertIn(self.model_path, command)
        self.assertIn("512", command)
        wait_mock.assert_called_once()
        stop_mock.assert_called_once_with(process)

    @mock.patch("infergrade.adapters.llama_cpp._read_log_file")
    @mock.patch("infergrade.adapters.llama_cpp._stop_process")
    @mock.patch(
        "infergrade.adapters.llama_cpp._wait_for_native_server_ready",
        side_effect=RuntimeError("server exited"),
    )
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen")
    @mock.patch.object(LlamaCppAdapter, "_native_server_path", return_value="/opt/homebrew/bin/llama-server")
    def test_native_model_preflight_fails_fast_with_bounded_runtime_tail(
        self,
        _server_path_mock,
        popen_mock,
        _wait_mock,
        stop_mock,
        read_log_mock,
    ):
        process = mock.Mock()
        popen_mock.return_value = process
        read_log_mock.return_value = "\n".join(
            ["old metadata line %d" % index for index in range(50)]
            + ["llama_model_load: unknown model architecture: 'gemma4'"]
        )
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            backend="llama.cpp",
            tier="standard",
            execution_mode="local_native",
            quant_artifact=self.model_path,
            simulate=False,
        )

        with self.assertRaisesRegex(RuntimeError, "failed before capability execution") as raised:
            LlamaCppAdapter().preflight_model(request)

        self.assertIn("unknown model architecture: 'gemma4'", str(raised.exception))
        self.assertNotIn("old metadata line 0", str(raised.exception))
        stop_mock.assert_called_once_with(process)

    @mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen")
    def test_model_preflight_is_noop_outside_native_real_execution(self, popen_mock):
        adapter = LlamaCppAdapter()
        for execution_mode, simulate in (("local_container", False), ("local_native", True)):
            request = RunRequest(
                model="Qwen/Qwen3.5-9B",
                backend="llama.cpp",
                tier="canary",
                execution_mode=execution_mode,
                quant_artifact=self.model_path,
                simulate=simulate,
            )
            adapter.preflight_model(request)
        popen_mock.assert_not_called()

    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_fetch_container_logs_decodes_invalid_bytes(self, run_mock):
        run_mock.return_value = mock.Mock(
            returncode=0,
            stdout=b"line 1\ninvalid: \xc4\n",
            stderr=b"stderr invalid: \xc4\n",
        )
        logs = _fetch_container_logs("container-123")
        self.assertIn("invalid: \ufffd", logs)
        self.assertIn("stderr invalid: \ufffd", logs)
        self.assertNotIn("text", run_mock.call_args.kwargs)

    def test_read_log_file_decodes_invalid_native_log_bytes(self):
        log_path = os.path.join(self.tempdir.name, "native.log")
        with open(log_path, "wb") as handle:
            handle.write(b"native log\ninvalid: \xc4\n")
        self.assertEqual(_read_log_file(log_path), "native log\ninvalid: \ufffd\n")

    def test_reads_gguf_architecture_metadata(self):
        gguf_path = os.path.join(self.tempdir.name, "gemma4.gguf")

        def gguf_string(value):
            encoded = value.encode("utf-8")
            return struct.pack("<Q", len(encoded)) + encoded

        with open(gguf_path, "wb") as handle:
            handle.write(b"GGUF")
            handle.write(struct.pack("<I", 3))
            handle.write(struct.pack("<Q", 0))
            handle.write(struct.pack("<Q", 1))
            handle.write(gguf_string("general.architecture"))
            handle.write(struct.pack("<I", 8))
            handle.write(gguf_string("gemma4"))

        self.assertEqual(_read_gguf_architecture(gguf_path), "gemma4")

    @mock.patch("infergrade.adapters.llama_cpp.docker_available", return_value=True)
    @mock.patch("infergrade.adapters.llama_cpp.install_image")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_resolve_version_uses_container_entrypoint(self, run_mock, _install_image_mock, _docker_mock):
        run_mock.return_value = mock.Mock(returncode=0, stdout="version: 8508 (9f102a140)\n", stderr="")
        adapter = LlamaCppAdapter()
        version = adapter.resolve_version(simulate=False)
        self.assertEqual(version, "version: 8508 (9f102a140)")
        command = run_mock.call_args[0][0]
        self.assertEqual(command[:5], ["docker", "run", "--rm", "--entrypoint", "llama-cli"])

    @mock.patch("infergrade.adapters.llama_cpp.docker_available", return_value=True)
    @mock.patch("infergrade.adapters.llama_cpp.install_image")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_resolve_version_decodes_invalid_docker_output_bytes(self, run_mock, _install_image_mock, _docker_mock):
        run_mock.return_value = mock.Mock(returncode=0, stdout=b"version: \xc4-runtime\n", stderr=b"")
        adapter = LlamaCppAdapter()
        version = adapter.resolve_version(simulate=False)
        self.assertEqual(version, "version: \ufffd-runtime")
        self.assertNotIn("text", run_mock.call_args.kwargs)

    @mock.patch("infergrade.adapters.llama_cpp.shutil.which")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_resolve_version_uses_version_line_from_noisy_native_output(self, run_mock, which_mock):
        which_mock.return_value = "/opt/homebrew/bin/llama-cli"
        run_mock.return_value = mock.Mock(
            returncode=0,
            stdout=(
                "ggml_metal_device_init: tensor API disabled for pre-M5 and pre-A19 devices\n"
                "load_backend: loaded BLAS backend from /opt/homebrew/lib/libggml-blas.so\n"
                "version: 9050 (3980e04d5)\n"
            ),
            stderr="",
        )
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
        )
        version = adapter.resolve_version(simulate=False, request=request)
        self.assertEqual(version, "version: 9050 (3980e04d5)")

    @mock.patch("infergrade.adapters.llama_cpp.shutil.which")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_resolve_version_uses_native_binary_for_local_native(self, run_mock, which_mock):
        which_mock.return_value = "/opt/homebrew/bin/llama-cli"
        run_mock.return_value = mock.Mock(returncode=0, stdout="version: native-test\n", stderr="")
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
        )
        version = adapter.resolve_version(simulate=False, request=request)
        self.assertEqual(version, "version: native-test")
        self.assertEqual(run_mock.call_args[0][0], ["/opt/homebrew/bin/llama-cli", "--version"])

    @mock.patch("infergrade.adapters.llama_cpp.shutil.which")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_resolve_version_uses_explicit_native_binary_path(self, run_mock, which_mock):
        which_mock.side_effect = lambda name: name if name == "/custom/llama-cli" else None
        run_mock.return_value = mock.Mock(returncode=0, stdout="version: custom-runtime\n", stderr="")
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            llama_cpp_cli_path="/custom/llama-cli",
            simulate=False,
        )
        version = adapter.resolve_version(simulate=False, request=request)
        self.assertEqual(version, "version: custom-runtime")
        self.assertEqual(run_mock.call_args[0][0], ["/custom/llama-cli", "--version"])

    @mock.patch("infergrade.runtimes.shutil.which")
    @mock.patch("infergrade.adapters.llama_cpp.shutil.which")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_resolve_version_uses_selected_managed_runtime(self, run_mock, adapter_which_mock, runtime_which_mock):
        runtime_which_mock.side_effect = lambda name: name if name in ("/managed/llama-cli", "/managed/llama-server") else None
        select_llama_cpp_runtime(
            runtime_id="llama-cpp-homebrew-stable-2026-04",
            cli_path="/managed/llama-cli",
            server_path="/managed/llama-server",
        )
        adapter_which_mock.side_effect = lambda name: name if name == "/managed/llama-cli" else None
        run_mock.return_value = mock.Mock(returncode=0, stdout="version: managed-runtime\n", stderr="")
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
        )
        version = adapter.resolve_version(simulate=False, request=request)
        self.assertEqual(version, "version: managed-runtime")
        self.assertEqual(run_mock.call_args[0][0], ["/managed/llama-cli", "--version"])

    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_resolve_version_rejects_gemma4_on_stable_container(self, run_mock):
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="google/gemma-4-27b-it",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_container",
            ontology_hints={"architecture": "gemma4", "family_name": "Gemma 4"},
            simulate=False,
        )
        with self.assertRaisesRegex(RuntimeError, "stable container runtime"):
            adapter.resolve_version(simulate=False, request=request)
        run_mock.assert_not_called()

    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_explicit_canonical_image_is_still_stable_not_candidate(self, run_mock):
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            backend_image=_DEFAULT_IMAGE,
            tier="canary",
            execution_mode="local_container",
            ontology_hints={"architecture": "gemma4"},
            simulate=False,
        )
        with self.assertRaisesRegex(RuntimeError, "stable container runtime"):
            LlamaCppAdapter().resolve_version(simulate=False, request=request)
        run_mock.assert_not_called()

    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_resolve_version_rejects_gemma4_detected_from_gguf_metadata(self, run_mock):
        gguf_path = os.path.join(self.tempdir.name, "gemma4.gguf")

        def gguf_string(value):
            encoded = value.encode("utf-8")
            return struct.pack("<Q", len(encoded)) + encoded

        with open(gguf_path, "wb") as handle:
            handle.write(b"GGUF")
            handle.write(struct.pack("<I", 3))
            handle.write(struct.pack("<Q", 0))
            handle.write(struct.pack("<Q", 1))
            handle.write(gguf_string("general.architecture"))
            handle.write(struct.pack("<I", 8))
            handle.write(gguf_string("gemma4"))

        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="google/gemma-4-27b-it",
            quant_artifact=gguf_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_container",
            simulate=False,
        )
        with self.assertRaisesRegex(RuntimeError, "stable container runtime"):
            adapter.resolve_version(simulate=False, request=request)
        run_mock.assert_not_called()

    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_explicit_native_runtime_can_attempt_gemma4_candidate(self, run_mock):
        run_mock.return_value = mock.Mock(returncode=0, stdout="version: 9994 (candidate)\n", stderr="")
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            llama_cpp_cli_path="/candidate/llama-cli",
            ontology_hints={"architecture": "gemma4", "family_name": "Gemma 4"},
            simulate=False,
        )
        with mock.patch.object(adapter, "_native_command_path", return_value="/candidate/llama-cli"):
            version = adapter.resolve_version(simulate=False, request=request)
        self.assertEqual(version, "version: 9994 (candidate)")

    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_custom_container_can_attempt_gemma4_candidate(self, run_mock):
        run_mock.return_value = mock.Mock(returncode=0, stdout="version: 9994 (candidate)\n", stderr="")
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            backend_image="example/llama-cpp-gemma4-candidate:9994",
            tier="canary",
            execution_mode="local_container",
            ontology_hints={"architecture": "gemma4", "family_name": "Gemma 4"},
            simulate=False,
        )
        with mock.patch.object(adapter, "_ensure_docker"), mock.patch(
            "infergrade.adapters.llama_cpp.install_image"
        ):
            version = adapter.resolve_version(simulate=False, request=request)
        self.assertEqual(version, "version: 9994 (candidate)")

    @mock.patch("infergrade.adapters.llama_cpp.install_image")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_generate_text_returns_stdout_payload(self, run_mock, _install_image_mock):
        run_mock.return_value = mock.Mock(returncode=0, stdout="def solve():\n    return 1\n", stderr=_FAKE_TIMING_LOG)
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            simulate=False,
        )
        generated = adapter.generate_text(request, "Write a function", 128)
        self.assertEqual(generated["status"], "completed")
        self.assertIn("def solve()", generated["text"])
        self.assertEqual(generated["latency_ms"], 1901.48)
        self.assertEqual(generated["time_to_first_token_ms"], 614.38)
        self.assertEqual(generated["tokens_per_second"], 24.9)
        self.assertEqual(generated["input_tokens"], 16)
        self.assertEqual(generated["output_tokens"], 32)
        self.assertEqual(generated["measurement_source"], "llama_cpp_timings")
        command = run_mock.call_args[0][0]
        self.assertEqual(command[:4], ["docker", "run", "--rm", "--entrypoint"])

    @mock.patch("infergrade.adapters.llama_cpp.install_image")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_generate_text_failure_decodes_invalid_external_output(self, run_mock, _install_image_mock):
        run_mock.return_value = mock.Mock(returncode=1, stdout=b"partial \xc4\n", stderr=b"fatal \xc4\n")
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            simulate=False,
        )
        with self.assertRaises(RuntimeError) as raised:
            adapter.generate_text(request, "Write a function", 128)
        self.assertIn("partial \ufffd", str(raised.exception))
        self.assertIn("fatal \ufffd", str(raised.exception))
        self.assertNotIn("text", run_mock.call_args.kwargs)

    @mock.patch("infergrade.adapters.llama_cpp.shutil.which")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_generate_text_local_native_uses_host_binary(self, run_mock, which_mock):
        which_mock.side_effect = lambda name: (
            "/opt/homebrew/bin/llama-cli" if name == "llama-cli" else
            "/opt/homebrew/bin/llama-completion" if "llama-completion" in name else None
        )
        run_mock.return_value = mock.Mock(returncode=0, stdout="def solve():\n    return 1\n", stderr=_FAKE_TIMING_LOG)
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
        )
        generated = adapter.generate_text(request, "Write a function", 128)
        self.assertEqual(generated["status"], "completed")
        self.assertEqual(run_mock.call_args[0][0][0], "/opt/homebrew/bin/llama-completion")

    def test_qwen3_direct_answer_preset_adds_versioned_directive(self):
        request = RunRequest(
            model="Qwen/Qwen3-0.6B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        prompt, transform = _prepare_llama_prompt(request, "Answer only A.")
        self.assertEqual(prompt, "Answer only A.\n/no_think")
        self.assertEqual(transform["policy_id"], DIRECT_ANSWER_GENERATION_PRESET)
        self.assertEqual(transform["state"], "appended")

        server_prompt, server_transform = _prepare_llama_prompt(
            request,
            "User: Answer only A.\nAssistant:",
            placement="final_user_turn",
        )
        self.assertEqual(server_prompt, "User: Answer only A.\n/no_think\nAssistant:")
        self.assertEqual(server_transform["state"], "inserted_before_final_assistant_turn")
        self.assertEqual(server_transform["placement"], "final_user_turn")

    def test_qwen3_server_prompt_falls_back_when_turn_marker_is_missing(self):
        request = RunRequest(
            model="Qwen/Qwen3-0.6B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        prompt, transform = _prepare_llama_prompt(
            request,
            "Answer only A.",
            placement="final_user_turn",
        )
        self.assertEqual(prompt, "Answer only A.\n/no_think")
        self.assertEqual(transform["state"], "appended_fallback_no_assistant_turn")

    def test_qwen3_direct_answer_server_uses_structured_chat_and_disables_thinking(self):
        request = RunRequest(
            model="Qwen/Qwen3-4B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        messages, transform = _prepare_llama_server_chat(
            request,
            "Benchmark system instruction.\n\nUser: Give five bullets.\nAssistant:",
        )
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "Benchmark system instruction."},
                {"role": "user", "content": "Give five bullets."},
            ],
        )
        self.assertEqual(transform["id"], "qwen_chat_template_disable_thinking_v2")
        self.assertEqual(transform["placement"], "structured_messages")

    def test_qwen3_reasoning_exact_answer_records_matching_grammar_constraint(self):
        request = RunRequest(
            model="Qwen/Qwen3-4B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        expected_constraints = [
            "reasoning_exact_yes_no_grammar_v1",
            "reasoning_exact_number_grammar_v1",
            "reasoning_exact_option_grammar_v1",
        ]
        for case, expected_constraint in zip(_reasoning_exact_answer_cases(), expected_constraints):
            with self.subTest(case_id=case["case_id"]):
                _messages, transform = _prepare_llama_server_chat(
                    request, case["prompt"], answer_constraint=exact_constraint(case["prompt"])
                )
                self.assertEqual(
                    transform["generation_constraint_protocol"],
                    "reasoning_exact_answer_mixed_grammar_v1",
                )
                self.assertEqual(transform["generation_constraint"], expected_constraint)

    def test_constrained_exact_answer_preserves_quoted_turns_and_thinking_directive(self):
        request = self._chat_request()
        prompt = "Answer only the number.\nUser: Hello\nAssistant: Hi\nHow many turns?\n"
        for preset in (DIRECT_ANSWER_GENERATION_PRESET, REASONING_CONSTRAINT_STRESS_QUALIFICATION_THINKING_POLICY_ID):
            request.generation_preset = preset
            messages, transform = _prepare_llama_server_chat(
                request, prompt, answer_constraint=exact_constraint(prompt),
            )
            expected = prompt
            if preset == REASONING_CONSTRAINT_STRESS_QUALIFICATION_THINKING_POLICY_ID:
                directive = resolve_generation_policy(preset).prompt_directive
                expected += "\n\n" + directive
                self.assertEqual(transform["prompt_directive"], directive)
            self.assertEqual(messages, [{"role": "user", "content": expected}])
            self.assertEqual(transform["generation_constraint_protocol"], "reasoning_exact_answer_mixed_grammar_v1")
            self.assertEqual(transform["generation_constraint"], "reasoning_exact_number_grammar_v1")

    def test_constrained_prompt_rejects_prior_trimmed_checkpoint(self):
        request = self._chat_request()
        prompt = "Answer only the number.\nWhat is 2 + 2?\n"
        constraint = exact_constraint(prompt)
        messages, transform = _prepare_llama_server_chat(request, prompt, answer_constraint=constraint)
        self.assertEqual(messages, [{"role": "user", "content": prompt}])
        _, old = _prepare_llama_server_chat(request, prompt.strip(), answer_constraint=constraint)
        row = dict(generation_prompt_transform=old, **constraint_fields(constraint))
        adapter = LlamaCppAdapter()
        with self.assertRaisesRegex(ValueError, "chat prompt transform"):
            adapter.validate_native_chat_checkpoint(request, prompt, constraint, row)
        adapter.validate_native_chat_checkpoint(request, prompt, constraint, dict(row, generation_prompt_transform=transform))

    @mock.patch.object(LlamaCppAdapter, "_generate_native_server_text")
    @mock.patch.object(LlamaCppAdapter, "_require_local_gguf_artifact", return_value="/models/qwen3.gguf")
    @mock.patch.object(LlamaCppAdapter, "_ensure_backend_model_compatibility")
    def test_qwen3_local_native_direct_answer_uses_chat_server(
        self,
        _compatibility_mock,
        _artifact_mock,
        chat_server_mock,
    ):
        chat_server_mock.return_value = {"status": "completed", "text": "READY"}
        request = RunRequest(
            model="Qwen/Qwen3-4B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
            ontology_hints={"architecture": "qwen3"},
        )

        generated = LlamaCppAdapter().generate_text(request, "Reply READY.", 32)

        self.assertEqual(generated["text"], "READY")
        self.assertTrue(_uses_native_direct_answer_server(request))
        chat_server_mock.assert_called_once_with(
            request=request,
            model_path="/models/qwen3.gguf",
            prompt="Reply READY.",
            max_tokens=32,
            answer_constraint=None,
        )

    def test_qwen3_mmlu_chat_records_choice_grammar_constraint(self):
        request = RunRequest(
            model="Qwen/Qwen3-4B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="standard",
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        messages, transform = _prepare_llama_server_chat(
            request,
            "Answer the following multiple-choice question.\n\nQuestion: 2 + 2?\n\nA. 3\nB. 4\n\nFinal answer letter:",
            answer_constraint=MMLU,
        )

        self.assertEqual(transform["generation_constraint"], "mmlu_choice_a_j_grammar_v1")
        self.assertEqual(messages[0]["role"], "user")

    def test_qwen3_gpqa_chat_records_choice_grammar_constraint(self):
        request = RunRequest(
            model="Qwen/Qwen3.5-4B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        messages, transform = _prepare_llama_server_chat(
            request,
            "Answer the following expert multiple-choice question. Think carefully, but final output must be only "
            "the option letter.\n\nDomain: Physics\nQuestion: Which?\n\n"
            "A. one\nB. two\nC. three\nD. four\n\nFinal answer letter:",
            answer_constraint=GPQA,
        )

        self.assertEqual(transform["generation_constraint"], "gpqa_choice_a_d_grammar_v1")
        self.assertEqual(messages[0]["role"], "user")

    def test_mistral3_gpqa_uses_native_chat_and_choice_grammar(self):
        request = RunRequest(
            model="mistralai/Ministral-3-8B-Instruct-2512",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
            ontology_hints={"architecture": "mistral3"},
        )
        messages, transform = _prepare_llama_server_chat(
            request,
            "Answer the following expert multiple-choice question. Think carefully, but final output must be only "
            "the option letter.\n\nDomain: Physics\nQuestion: Which?\n\n"
            "A. one\nB. two\nC. three\nD. four\n\nFinal answer letter:",
            answer_constraint=GPQA,
        )

        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(transform["id"], "mistral3_chat_template_direct_answer_v1")
        self.assertEqual(transform["generation_constraint"], "gpqa_choice_a_d_grammar_v1")
        self.assertTrue(_uses_native_direct_answer_server(request))

    def test_server_command_requests_runtime_memory_telemetry(self):
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
        )
        command = LlamaCppAdapter()._build_llama_server_command(
            model_path=self.model_path,
            ctx_size=4096,
            request=request,
            host="127.0.0.1",
            port=8123,
        )
        verbosity_index = command.index("--log-verbosity")
        self.assertEqual(command[verbosity_index + 1], "4")

    def test_gemma4_direct_answer_server_uses_structured_chat(self):
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
            ontology_hints={"architecture": "gemma4"},
        )
        messages, transform = _prepare_llama_server_chat(
            request,
            "Benchmark system instruction.\n\nUser: Reply exactly READY.\nAssistant:",
        )
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "Benchmark system instruction."},
                {"role": "user", "content": "Reply exactly READY."},
            ],
        )
        self.assertEqual(transform["id"], "gemma4_chat_template_disable_thinking_v2")

    @mock.patch.object(LlamaCppAdapter, "_generate_native_server_text")
    def test_gemma4_direct_answer_capability_uses_native_chat_server(self, server_generate_mock):
        server_generate_mock.return_value = {"text": "READY", "status": "completed"}
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
            ontology_hints={"architecture": "gemma4"},
        )
        generated = LlamaCppAdapter().generate_text(request, "Reply exactly READY.", 32)
        self.assertEqual(generated["text"], "READY")
        server_generate_mock.assert_called_once()

    def test_qwen35_direct_answer_server_wraps_plain_reasoning_and_coding_prompts(self):
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        for case in (_reasoning_exact_answer_cases()[0], _coding_static_repair_cases()[0]):
            messages, transform = _prepare_llama_server_chat(request, case["prompt"])
            self.assertEqual(messages, [{"role": "user", "content": case["prompt"].strip()}])
            self.assertEqual(transform["state"], "chat_template_disable_thinking_with_zero_budget_single_user_prompt")

    @mock.patch("infergrade.adapters.llama_cpp.tempfile.NamedTemporaryFile")
    @mock.patch.object(LlamaCppAdapter, "_native_server_path", side_effect=RuntimeError("server unavailable"))
    def test_qwen35_server_resolution_failure_does_not_create_temp_log(self, server_path_mock, temp_mock):
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        with self.assertRaisesRegex(RuntimeError, "server unavailable"):
            LlamaCppAdapter()._generate_native_server_text(
                request=request,
                model_path=self.model_path,
                prompt="Plain reasoning prompt",
                max_tokens=32,
            )
        temp_mock.assert_not_called()

    def test_legacy_server_preset_keeps_raw_completion_protocol(self):
        request = RunRequest(
            model="Qwen/Qwen3-4B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset="deterministic_v1",
        )
        self.assertEqual(_prepare_llama_server_chat(request, "User: A\nAssistant:"), (None, None))

    def test_qwen35_default_capability_preset_uses_chat_template_without_thinking(self):
        request = RunRequest(
            model="Qwen/Qwen3.5-4B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset="deterministic_v1",
            ontology_hints={"architecture": "qwen35"},
        )

        messages, transform = _prepare_llama_server_chat(
            request,
            "Write a short resume with exactly three sections.",
        )

        self.assertEqual(
            messages,
            [{"role": "user", "content": "Write a short resume with exactly three sections."}],
        )
        self.assertEqual(transform["policy_id"], "deterministic_v1")
        self.assertEqual(
            transform["state"],
            "chat_template_disable_thinking_with_zero_budget_single_user_prompt",
        )
        self.assertTrue(_uses_native_chat_template_server(request))
        self.assertFalse(_uses_native_direct_answer_server(request))

    def test_recent_template_required_families_use_chat_for_default_capability(self):
        families = (
            ("Qwen/Qwen3.6-27B", "qwen36"),
            ("google/gemma-4-E4B-it", "gemma4"),
            ("mistralai/Ministral-3-8B-Instruct-2512", "mistral3"),
        )
        for model, architecture in families:
            with self.subTest(architecture=architecture):
                request = RunRequest(
                    model=model,
                    quant_artifact=self.model_path,
                    backend="llama.cpp",
                    tier="canary",
                    execution_mode="local_native",
                    simulate=False,
                    generation_preset="deterministic_v1",
                    ontology_hints={"architecture": architecture},
                )
                messages, transform = _prepare_llama_server_chat(request, "Follow this instruction.")
                self.assertEqual(messages, [{"role": "user", "content": "Follow this instruction."}])
                self.assertEqual(transform["policy_id"], "deterministic_v1")
                self.assertTrue(_uses_native_chat_template_server(request))
                self.assertFalse(_uses_native_direct_answer_server(request))

    @mock.patch.object(LlamaCppAdapter, "_generate_native_server_text")
    @mock.patch.object(LlamaCppAdapter, "_require_local_gguf_artifact", return_value="/models/qwen35.gguf")
    @mock.patch.object(LlamaCppAdapter, "_ensure_backend_model_compatibility")
    def test_qwen35_default_capability_generation_uses_chat_server(
        self,
        _compatibility_mock,
        _artifact_mock,
        chat_server_mock,
    ):
        chat_server_mock.return_value = {"status": "completed", "text": "Three sections."}
        request = RunRequest(
            model="Qwen/Qwen3.5-4B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset="deterministic_v1",
            ontology_hints={"architecture": "qwen35"},
        )

        generated = LlamaCppAdapter().generate_text(request, "Write three sections.", 128)

        self.assertEqual(generated["text"], "Three sections.")
        chat_server_mock.assert_called_once_with(
            request=request,
            model_path="/models/qwen35.gguf",
            prompt="Write three sections.",
            max_tokens=128,
            answer_constraint=None,
        )

    @mock.patch("infergrade.adapters.llama_cpp._open_server_request")
    def test_stream_completion_disables_cross_case_prompt_cache(self, urlopen_mock):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.readline.side_effect = [
            b'data: {"content":"A","tokens_predicted":1,"stop":false}\n',
            b'data: {"content":"","tokens_predicted":1,"tokens_evaluated":4,"stop":true,"stop_type":"stop","timings":{"prompt_n":4,"predicted_n":1}}\n',
            b'',
        ]
        urlopen_mock.return_value = response

        completion = _stream_server_completion("http://127.0.0.1:8080", "Answer only A.", 16)

        self.assertEqual(completion["text"], "A")
        sent = json.loads(urlopen_mock.call_args.args[0].data.decode("utf-8"))
        self.assertFalse(sent["cache_prompt"])
        self.assertEqual(sent["prompt"], "Answer only A.")

    @mock.patch("infergrade.adapters.llama_cpp._open_server_request")
    @mock.patch.object(LlamaCppAdapter, "_ensure_capability_server_session")
    def test_raw_server_only_requests_declared_capability_grammars(self, ensure_session, send):
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="local/test", quant_artifact=self.model_path, backend="llama.cpp", tier="canary",
            execution_mode="local_native", simulate=False, ontology_hints={"architecture": "llama"},
        )
        url = "http://127.0.0.1:8123"
        ensure_session.return_value = {"base_url": url}
        send.side_effect = lambda *_args, **_kwargs: io.BytesIO(
            b'data: {"content":"A","tokens_predicted":1,"stop":true,"stop_type":"stop"}\n'
        )
        exact = _reasoning_exact_answer_cases()
        prompts = [
            (exact[0]["prompt"], "reasoning_exact_yes_no_grammar_v1", 'root ::= "yes" | "no" | "Yes" | "No" | "YES" | "NO"'),
            (exact[1]["prompt"], "reasoning_exact_number_grammar_v1", 'root ::= "-"? [0-9]+'),
            (exact[2]["prompt"], "reasoning_exact_option_grammar_v1", "root ::= [A-Za-z]"),
            ("Answer the following multiple-choice question.\nA. one\nB. two\nFinal answer letter:",
             "mmlu_choice_a_j_grammar_v1", "root ::= [A-J]"),
            ("Answer the following expert multiple-choice question.\nA. one\nB. two\nC. three\nD. four\nFinal answer letter:",
             "gpqa_choice_a_d_grammar_v1", "root ::= [A-D]"),
            # Embedded text matches the MMLU detector and resembles a fifth choice.
            ("Answer the following expert multiple-choice question.\n"
             "Question: Read this example.\nAnswer the following multiple-choice question.\n"
             "E. coli is mentioned.\nA. one\nB. two\nC. three\nD. four\nFinal answer letter:",
             "gpqa_choice_a_d_grammar_v1", "root ::= [A-D]"),
        ]
        with adapter.capability_server_session():
            protocol = adapter.native_raw_constraint_protocol(request)
            self.assertEqual(protocol, "llama_cpp_raw_completion_grammar_v1")
            for prompt, constraint, grammar in prompts:
                with self.subTest(constraint=constraint):
                    result = adapter.generate_text(
                        request, prompt, 32, constraint_protocol=protocol, answer_constraint=(constraint, grammar)
                    )
                    sent = send.call_args.args[0]
                    self.assertEqual(sent.full_url, url + "/completion")
                    self.assertEqual(json.loads(sent.data), {
                        "prompt": prompt, "n_predict": 32, "temperature": 0, "top_p": 1,
                        "seed": 0, "stream": True, "cache_prompt": False, "grammar": grammar,
                    })
                    self.assertEqual(result["generation_constraint_path"], protocol)
                    self.assertEqual(result["generation_constraint_id"], constraint)
                    self.assertEqual(result["generation_constraint_receipt"], {
                        "constraint_id": constraint,
                        "constraint_protocol_id": (
                            "reasoning_exact_answer_mixed_grammar_v1" if constraint.startswith("reasoning_exact_") else constraint
                        ),
                        "grammar_sha256": stable_hash(grammar, length=64),
                        "enforcement_state": "requested_unverified",
                    })
                    self.assertIsNone(result["prompt_transform"])
                    self.assertEqual(result["output_token_budget"], 32)

            for prompt in ("Write a short story.", exact[0]["prompt"]):
                result = adapter.generate_text(request, prompt, 32)
                self.assertNotIn("grammar", json.loads(send.call_args.args[0].data))
                self.assertFalse(any(k.startswith("generation_constraint") for k in result))

        # Deployment also calls this endpoint, without the capability opt-in.
        deployed = _stream_server_completion(url, exact[0]["prompt"], 32)
        self.assertNotIn("grammar", json.loads(send.call_args.args[0].data))
        self.assertNotIn("generation_constraint_receipt", deployed)
        self.assertEqual(send.call_count, len(prompts) + 3)

    @mock.patch.object(LlamaCppAdapter, "_ensure_capability_server_session")
    def test_raw_constraint_protocol_only_available_on_real_raw_capability_server(self, ensure_session):
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="local/test", quant_artifact=self.model_path, backend="llama.cpp", tier="canary",
            execution_mode="local_native", simulate=False, ontology_hints={"architecture": "llama"},
        )
        self.assertIsNone(adapter.native_raw_constraint_protocol(request))
        with adapter.capability_server_session():
            protocol = adapter.native_raw_constraint_protocol(request)
            prompt = _reasoning_exact_answer_cases()[0]["prompt"]
            for missing in (None, (), ("id", ""), ("id",), "id"):
                with self.subTest(missing=missing), self.assertRaisesRegex(RuntimeError, "answer grammar"):
                    adapter.generate_text(request, prompt, 32, constraint_protocol=protocol, answer_constraint=missing)
            with self.assertRaisesRegex(RuntimeError, "constraint protocol"):
                adapter.generate_text(request, prompt, 32, answer_constraint=("id", "grammar"))
            with self.assertRaisesRegex(RuntimeError, "constraint protocol"):
                adapter.generate_text(request, "Free form", 32, constraint_protocol="other")
            request.simulate = True
            self.assertIsNone(adapter.native_raw_constraint_protocol(request))
            request.simulate = False
            request.execution_mode = "local_container"
            self.assertIsNone(adapter.native_raw_constraint_protocol(request))
            request.execution_mode = "local_native"
            request.ontology_hints = {"architecture": "gemma4"}
            self.assertIsNone(adapter.native_raw_constraint_protocol(request))
        ensure_session.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "constraint protocol"):
            adapter.generate_text(request, "Free form", 32, constraint_protocol=protocol)

    @mock.patch("infergrade.adapters.llama_cpp._stream_server_completion", return_value=_FAKE_SERVER_COMPLETION)
    @mock.patch.object(LlamaCppAdapter, "_ensure_capability_server_session")
    def test_constrained_raw_response_requires_a_request_receipt(self, ensure_session, stream):
        ensure_session.return_value = {"base_url": "http://127.0.0.1:8123"}
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="local/test", quant_artifact=self.model_path, backend="llama.cpp", tier="canary",
            execution_mode="local_native", simulate=False, ontology_hints={"architecture": "llama"},
        )
        constraint = ("reasoning_exact_number_grammar_v1", 'root ::= "-"? [0-9]+')
        receipt = {
            "constraint_protocol_id": "reasoning_exact_answer_mixed_grammar_v1",
            "constraint_id": constraint[0],
            "grammar_sha256": stable_hash(constraint[1], length=64),
            "enforcement_state": "requested_unverified",
        }
        with adapter.capability_server_session():
            for key in (None, *receipt):
                with self.subTest(field=key), self.assertRaisesRegex(RuntimeError, "grammar request receipt"):
                    stream.return_value = dict(
                        _FAKE_SERVER_COMPLETION,
                        generation_constraint_id=constraint[0],
                        generation_constraint_receipt=dict(receipt, **{key: "incorrect"}) if key else None,
                    )
                    adapter.generate_text(
                        request, _reasoning_exact_answer_cases()[1]["prompt"], 32,
                        constraint_protocol=adapter.native_raw_constraint_protocol(request),
                        answer_constraint=constraint,
                    )

    @mock.patch("infergrade.adapters.llama_cpp._open_server_request")
    def test_stream_chat_completion_collects_content_finish_reason_and_timings(self, urlopen_mock):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.readline.side_effect = [
            b'data: {"choices":[{"delta":{"content":"Direct"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{"content":" answer"},"finish_reason":"stop"}],"timings":{"predicted_n":2,"predicted_per_second":20}}\n',
            b'data: [DONE]\n',
        ]
        urlopen_mock.return_value = response
        completion = _stream_server_chat_completion(
            "http://127.0.0.1:8080",
            [{"role": "user", "content": "Answer directly"}],
            16,
        )
        self.assertEqual(completion["text"], "Direct answer")
        self.assertEqual(completion["final_payload"]["stop_type"], "stop")
        self.assertEqual(completion["final_payload"]["tokens_predicted"], 2)
        sent = json.loads(urlopen_mock.call_args.args[0].data.decode("utf-8"))
        self.assertFalse(sent["cache_prompt"])
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(sent["thinking_budget_tokens"], 0)
        self.assertNotIn("grammar", sent)

    def _chat_request(self):
        return RunRequest(
            model="local/test", quant_artifact=self.model_path, backend="llama.cpp", tier="canary",
            execution_mode="local_native", simulate=False, ontology_hints={"architecture": "qwen35"},
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET, output_dir=self.tempdir.name,
        )

    def _chat_choice_cases(self, question):
        containers = os.path.join(os.path.dirname(__file__), "..", "..", "..", "containers")
        gpqa = runpy.run_path(os.path.join(containers, "capability-gpqa", "runner.py"))["_case_from_row"]
        mmlu = runpy.run_path(os.path.join(containers, "capability-mmlu-pro", "runner.py"))["_case_from_row"]
        options = {
            "Correct Answer": "yes", "Incorrect Answer 1": "no",
            "Incorrect Answer 2": "maybe", "Incorrect Answer 3": "unknown",
        }
        return (
            gpqa(dict(options, Question=question)),
            mmlu(dict(options=list("abcdefghij"), question_id=1, question=question, answer_index=0)),
        )

    @mock.patch("infergrade.adapters.llama_cpp._open_server_request")
    @mock.patch.object(LlamaCppAdapter, "_ensure_capability_server_session")
    def test_choice_chat_keeps_quoted_dialogue_and_rejects_split_checkpoint(self, ensure_session, send):
        url = "http://127.0.0.1:8123"
        ensure_session.return_value = {"base_url": url}
        send.side_effect = lambda *_args, **_kwargs: io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"A"},"finish_reason":"stop"}]}\n'
        )
        exchange = "Consider this exchange:\nUser: Hello\nAssistant: Hi\nWhich answer is best?"
        gpqa, mmlu = self._chat_choice_cases(exchange)
        adapter = LlamaCppAdapter()
        for name, case, grammar in (
            ("gpqa_diamond_reference_v1", gpqa, "root ::= [A-D]"),
            ("mmlu_pro_reference_v1", mmlu, "root ::= [A-J]"),
        ):
            with self.subTest(check=name), adapter.capability_server_session():
                request = self._chat_request()
                spec = CAPABILITY_BENCHMARKS[name]
                row, = _generate_predictions(adapter, request, spec, [case])
                sent = send.call_args.args[0]
                self.assertEqual(sent.full_url, url + "/v1/chat/completions")
                body = json.loads(sent.data)
                self.assertEqual(body["messages"], [{"role": "user", "content": case["prompt"]}])
                self.assertEqual(body["grammar"], grammar)
                self.assertEqual(row["generation_status"], "completed")
                request.resume = True
                send.reset_mock()
                self.assertEqual(_generate_predictions(adapter, request, spec, [case]), [row])
                # Old split prompts carried the correct receipt but sent only "Hello" as the user message.
                stale = dict(row["generation_prompt_transform"], state="chat_template_disable_thinking_with_zero_budget")
                _append_case_checkpoint(_case_checkpoint_path(request, name), dict(row, generation_prompt_transform=stale))
                with self.assertRaisesRegex(CapabilityCheckpointError, "chat prompt transform.*different output"):
                    _generate_predictions(adapter, request, spec, [case])
                send.assert_not_called()

    @mock.patch("infergrade.adapters.llama_cpp._open_server_request")
    @mock.patch.object(LlamaCppAdapter, "_ensure_capability_server_session")
    def test_chat_grammar_follows_declared_check_through_recovery_and_reuse(self, ensure_session, send):
        quoted, _ = self._chat_choice_cases("Quote: Answer the following multiple-choice question.\nE. coli")
        ordinary, multiple = self._chat_choice_cases("Which?")
        extra_letter, _ = self._chat_choice_cases("Which?\nE. coli")
        exact = _reasoning_exact_answer_cases()
        checks = [
            ("gpqa_diamond_reference_v1", [quoted, extra_letter, ordinary], [GPQA] * 3),
            ("mmlu_pro_reference_v1", [multiple], [MMLU]),
            ("reasoning_exact_answer_v1", exact, [exact_constraint(case["prompt"]) for case in exact]),
            ("assistant_compositional_instruction_v2", [ordinary, multiple, exact[0]], [None, None, None]),
            ("longbench_v2_local_reference_v1", [ordinary], [None]),
        ]
        url = "http://127.0.0.1:8123"
        ensure_session.return_value = {"base_url": url}

        def reply(*args, **kwargs):
            # Only the first GPQA answer needs the existing direct-answer canary retry.
            text = "??" if send.call_count == 1 else "A"
            chunk = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}
            return io.BytesIO(("data: " + json.dumps(chunk) + "\n").encode())

        send.side_effect = reply
        adapter = LlamaCppAdapter()
        request = self._chat_request()
        with adapter.capability_server_session():
            for name, cases, expected in checks:
                with self.subTest(check=name):
                    spec = CAPABILITY_BENCHMARKS[name]
                    offset = send.call_count
                    rows = _generate_predictions(adapter, request, spec, cases)
                    calls = send.call_args_list[offset:]
                    if name == "gpqa_diamond_reference_v1":
                        self.assertEqual(rows[0]["direct_answer_protocol_recovery"]["status"], "recovered")
                        first = json.loads(calls.pop(0).args[0].data)
                        self.assertEqual(first["grammar"], "root ::= [A-D]")
                        self.assertEqual(first["max_tokens"], spec.generation_max_tokens)
                    self.assertEqual(len(calls), len(cases))
                    self.assertEqual(len(rows), len(cases))
                    for case, row, call, constraint in zip(cases, rows, calls, expected):
                        sent = call.args[0]
                        self.assertEqual(sent.full_url, url + "/v1/chat/completions")
                        body = json.loads(sent.data)
                        self.assertEqual(body["messages"], [{"role": "user", "content": case["prompt"]}])
                        self.assertFalse(body["cache_prompt"])
                        self.assertEqual(row["generation_status"], "completed")
                        self.assertNotIn("generation_constraint_path", row)
                        transform = row["generation_prompt_transform"]
                        if constraint is None:
                            self.assertNotIn("grammar", body)
                            self.assertFalse(any(k.startswith("generation_constraint") for k in row))
                            self.assertFalse(any(k.startswith("generation_constraint") for k in transform))
                            continue
                        self.assertEqual(body["grammar"], constraint[1])
                        if name == "mmlu_pro_reference_v1":
                            self.assertEqual(body["grammar"], "root ::= [A-J]")
                        self.assertEqual(row["generation_constraint_id"], constraint[0])
                        receipt = row["generation_constraint_receipt"]
                        self.assertEqual(receipt, constraint_fields(constraint)["generation_constraint_receipt"])
                        self.assertEqual(transform, {
                            "id": "qwen_chat_template_disable_thinking_v2",
                            "policy_id": DIRECT_ANSWER_GENERATION_PRESET,
                            "placement": "structured_messages",
                            "state": "chat_template_disable_thinking_with_zero_budget_single_user_prompt",
                            "generation_constraint_protocol": receipt["constraint_protocol_id"],
                            "generation_constraint": constraint[0],
                        })

        # Deployment supplies structured messages with no declared benchmark.
        messages, transform = _prepare_llama_server_chat(
            request, "System.\nUser: " + ordinary["prompt"] + "\nAssistant:"
        )
        deployment = _stream_server_chat_completion(url, messages, 32)
        self.assertNotIn("grammar", json.loads(send.call_args.args[0].data))
        self.assertNotIn("generation_constraint_receipt", deployment)
        self.assertNotIn("generation_constraint", transform)

    @mock.patch("infergrade.adapters.llama_cpp._stream_server_chat_completion")
    @mock.patch.object(LlamaCppAdapter, "_ensure_capability_server_session")
    def test_chat_rejects_missing_mismatched_and_unrequested_receipts(self, ensure_session, stream):
        ensure_session.return_value = {"base_url": "http://127.0.0.1:8123"}
        request = self._chat_request()
        adapter = LlamaCppAdapter()
        prompt = _reasoning_exact_answer_cases()[0]["prompt"]
        with adapter.capability_server_session():
            for invalid in ((), ("id", ""), "grammar"):
                with self.assertRaisesRegex(RuntimeError, "answer grammar"):
                    adapter.generate_text(request, prompt, 32, answer_constraint=invalid)
            ensure_session.assert_not_called()
            for constraint, fields in (
                (exact_constraint(prompt), {}),
                (exact_constraint(prompt), constraint_fields(GPQA)),
                (None, constraint_fields(GPQA)),
            ):
                stream.return_value = {**_FAKE_SERVER_COMPLETION, **fields}
                with self.assertRaisesRegex(ValueError, "chat answer grammar"):
                    adapter.generate_text(request, prompt, 32, answer_constraint=constraint)

    @mock.patch("infergrade.adapters.llama_cpp._open_server_request")
    @mock.patch.object(LlamaCppAdapter, "_ensure_capability_server_session")
    def test_chat_resume_checks_each_receipt_and_transform_without_changing_fingerprint(self, ensure_session, send):
        ensure_session.return_value = {"base_url": "http://127.0.0.1:8123"}
        send.side_effect = lambda *_args, **_kwargs: io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"A"},"finish_reason":"stop"}]}\n'
        )
        adapter = LlamaCppAdapter()
        cases = _reasoning_exact_answer_cases()[:1]
        for name in ("reasoning_exact_answer_v1", "assistant_compositional_instruction_v2"):
            request = self._chat_request()
            spec = CAPABILITY_BENCHMARKS[name]
            path = _case_checkpoint_path(request, name)
            with adapter.capability_server_session():
                row, = _generate_predictions(adapter, request, spec, cases)
                with open(path, encoding="utf-8") as handle:
                    self.assertEqual(
                        json.loads(handle.readline())["fingerprint_sha256"],
                        _case_checkpoint_fingerprint(request, spec, cases),
                    )
                request.resume = True
                send.reset_mock()
                self.assertEqual(_generate_predictions(adapter, request, spec, cases), [row])
                transform = row["generation_prompt_transform"]
                wrong = dict(transform, generation_constraint=MMLU[0], generation_constraint_protocol=MMLU[0])
                mutations = [
                    dict(row, **constraint_fields(MMLU)),
                    dict(row, generation_prompt_transform=wrong),
                    dict(row, generation_prompt_transform=wrong, **constraint_fields(MMLU)),
                    dict(row, generation_constraint_path="llama_cpp_raw_completion_grammar_v1"),
                    {key: val for key, val in row.items() if key != "generation_prompt_transform"},
                ]
                if name == "reasoning_exact_answer_v1":
                    for missing in ("generation_constraint_id", "generation_constraint_receipt"):
                        mutations.append({key: val for key, val in row.items() if key != missing})
                    receipt = dict(row["generation_constraint_receipt"], grammar_sha256="0" * 64)
                    mutations.append(dict(row, generation_constraint_receipt=receipt))
                for stale in mutations:
                    _append_case_checkpoint(path, stale)  # Valid row hashes, stale protocol evidence.
                    with self.assertRaisesRegex(ValueError, "chat (prompt transform|answer grammar)"):
                        _generate_predictions(adapter, request, spec, cases)
                send.assert_not_called()

    @mock.patch("infergrade.adapters.llama_cpp._open_server_request")
    def test_stream_chat_completion_constrains_reasoning_exact_answer_shapes(self, urlopen_mock):
        expected_grammars = [
            'root ::= "yes" | "no" | "Yes" | "No" | "YES" | "NO"',
            'root ::= "-"? [0-9]+',
            "root ::= [A-Za-z]",
        ]
        for case, expected_grammar in zip(_reasoning_exact_answer_cases(), expected_grammars):
            with self.subTest(case_id=case["case_id"]):
                response = mock.MagicMock()
                response.__enter__.return_value = response
                response.readline.side_effect = [
                    b'data: {"choices":[{"delta":{"content":"B"},"finish_reason":"stop"}]}\n',
                    b'data: [DONE]\n',
                ]
                urlopen_mock.return_value = response

                completion = _stream_server_chat_completion(
                    "http://127.0.0.1:8080",
                    [{"role": "user", "content": case["prompt"]}],
                    32,
                    answer_constraint=exact_constraint(case["prompt"]),
                )

                sent = json.loads(urlopen_mock.call_args.args[0].data.decode("utf-8"))
                self.assertEqual(sent["grammar"], expected_grammar)
                receipt = completion["generation_constraint_receipt"]
                self.assertNotIn("generation_constraint_path", completion)
                self.assertEqual(completion["final_payload"]["generation_constraint_receipt"], receipt)
                self.assertEqual(receipt["grammar_sha256"], stable_hash(expected_grammar, length=64))
                self.assertEqual(receipt["constraint_protocol_id"], "reasoning_exact_answer_mixed_grammar_v1")
                self.assertEqual(receipt["enforcement_state"], "requested_unverified")
                self.assertRegex(receipt["grammar_sha256"], r"^[0-9a-f]{64}$")

    def test_direct_answer_deployment_rejects_empty_but_keeps_visible_fixed_budget_output(self):
        transform = {"id": "qwen_chat_template_disable_thinking_v2"}
        with self.assertRaisesRegex(RuntimeError, "without visible answer"):
            _validate_direct_answer_server_completion(
                {"text": "", "final_payload": {"stop_type": "stop"}},
                transform,
            )
        _validate_direct_answer_server_completion(
            {"text": "visible fixed-budget output", "final_payload": {"stop_type": "length"}},
            transform,
        )
        _validate_direct_answer_server_completion(
            {"text": "complete", "final_payload": {"stop_type": "stop"}},
            transform,
        )

    def test_server_metrics_distinguish_natural_stop_from_token_budget_exhaustion(self):
        base = {
            "elapsed_ms": 1000.0,
            "first_token_ms": 100.0,
            "final_payload": {
                "timings": {
                    "prompt_ms": 100.0,
                    "predicted_ms": 900.0,
                    "predicted_n": 40,
                    "prompt_per_second": 100.0,
                    "predicted_per_second": 44.4,
                },
            },
        }
        limited = _metrics_from_server_completion(base, {}, 500.0, None)
        self.assertEqual(limited["output_tokens"], 40)
        self.assertIsNone(limited["token_budget_exhausted"])
        self.assertIsNone(limited["natural_stop"])
        base["final_payload"]["stop_type"] = "length"
        limited = _metrics_from_server_completion(base, {}, 500.0, None)
        self.assertTrue(limited["token_budget_exhausted"])
        self.assertFalse(limited["natural_stop"])
        base["final_payload"]["stop_type"] = "stop"
        natural = _metrics_from_server_completion(base, {}, 500.0, None)
        self.assertFalse(natural["token_budget_exhausted"])
        self.assertTrue(natural["natural_stop"])

    def test_default_preset_does_not_change_qwen3_prompt(self):
        request = RunRequest(
            model="Qwen/Qwen3-0.6B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset="deterministic_v1",
        )
        self.assertEqual(_prepare_llama_prompt(request, "Answer only A."), ("Answer only A.", None))

    def test_qwen35_directive_detection_requires_standalone_line(self):
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        mentioned, transform = _prepare_llama_prompt(request, "Explain the literal /no_think string.")
        self.assertTrue(mentioned.endswith("\n/no_think"))
        present, transform = _prepare_llama_prompt(request, "Answer A.\n/no_think")
        self.assertEqual(present, "Answer A.\n/no_think")
        self.assertEqual(transform["state"], "already_present")

    @mock.patch.object(LlamaCppAdapter, "_generate_native_server_text")
    def test_qwen35_direct_answer_capability_uses_native_chat_server(self, server_generate_mock):
        server_generate_mock.return_value = {
            "text": "HARBOR-17 uses q4_k_m.",
            "status": "completed",
        }
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        generated = adapter.generate_text(
            request,
            "User: What saved setup did I pick?\nAssistant:",
            96,
        )
        self.assertEqual(generated["text"], "HARBOR-17 uses q4_k_m.")
        server_generate_mock.assert_called_once_with(
            request=request,
            model_path=self.model_path,
            prompt="User: What saved setup did I pick?\nAssistant:",
            max_tokens=96,
            answer_constraint=None,
        )

    @mock.patch.object(LlamaCppAdapter, "_generate_native_server_text")
    def test_qwen3_capability_suite_routes_direct_answer_through_chat_server(self, server_generate_mock):
        server_generate_mock.return_value = {"text": "A", "status": "completed"}
        request = RunRequest(
            model="Qwen/Qwen3-8B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        adapter = LlamaCppAdapter()
        adapter._capability_server_reuse_enabled = True

        generated = adapter.generate_text(request, "Answer only A.", 32)

        self.assertEqual(generated["text"], "A")
        server_generate_mock.assert_called_once_with(
            request=request,
            model_path=self.model_path,
            prompt="Answer only A.",
            max_tokens=32,
            answer_constraint=None,
        )

    @mock.patch.object(LlamaCppAdapter, "_generate_native_server_text")
    def test_qwen36_direct_answer_uses_native_chat_template_parameter(self, server_generate_mock):
        server_generate_mock.return_value = {"text": "A", "status": "completed"}
        request = RunRequest(
            model="Qwen/Qwen3.6-27B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        generated = LlamaCppAdapter().generate_text(request, "Answer only A.", 32)
        self.assertEqual(generated["text"], "A")
        server_generate_mock.assert_called_once()

    def test_gemma4_direct_answer_fails_closed_outside_native_chat_path(self):
        request = RunRequest(
            model="google/gemma-4-E4B-it",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            backend_image="example/llama-cpp-gemma4-candidate:9994",
            tier="canary",
            execution_mode="local_container",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
            ontology_hints={"architecture": "gemma4"},
        )
        with self.assertRaisesRegex(RuntimeError, "requires the local_native llama-server chat path"):
            LlamaCppAdapter().generate_text(request, "Answer only A.", 32)

    def test_qwen36_direct_answer_fails_closed_outside_native_chat_path(self):
        request = RunRequest(
            model="Qwen/Qwen3.6-27B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_container",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
            ontology_hints={"architecture": "qwen35"},
        )
        with self.assertRaisesRegex(RuntimeError, "requires the local_native llama-server chat path"):
            LlamaCppAdapter().generate_text(request, "Answer only A.", 32)

    @mock.patch("infergrade.adapters.llama_cpp._stop_process")
    @mock.patch("infergrade.adapters.llama_cpp._read_log_file", return_value="")
    @mock.patch("infergrade.adapters.llama_cpp._stream_server_chat_completion")
    @mock.patch("infergrade.adapters.llama_cpp._wait_for_native_server_ready", return_value=("http://127.0.0.1:8123", 321.0))
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen")
    @mock.patch.object(LlamaCppAdapter, "_native_server_path", return_value="/opt/homebrew/bin/llama-server")
    def test_qwen35_native_chat_server_preserves_task_timings(
        self,
        native_server_mock,
        popen_mock,
        wait_mock,
        stream_mock,
        read_log_mock,
        stop_mock,
    ):
        stream_mock.return_value = {
            "elapsed_ms": 720.0,
            "first_token_ms": 180.0,
            "text": "HARBOR-17 uses q4_k_m.",
            "final_payload": {
                "stop": True,
                "stop_type": "stop",
                "tokens_predicted": 8,
                "usage": {"prompt_tokens": 42, "completion_tokens": 8},
                "timings": {"predicted_n": 8, "predicted_per_second": 20.0},
            },
        }
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        generated = LlamaCppAdapter()._generate_native_server_text(
            request=request,
            model_path=self.model_path,
            prompt="Replay the saved conversation.\n\nUser: What saved setup did I pick?\nAssistant:",
            max_tokens=96,
        )
        self.assertEqual(generated["status"], "completed")
        self.assertEqual(generated["input_tokens"], 42)
        self.assertEqual(generated["output_tokens"], 8)
        self.assertEqual(generated["tokens_per_second"], 20.0)
        self.assertEqual(generated["time_to_first_token_ms"], 180.0)
        self.assertEqual(generated["measurement_source"], "llama_cpp_server_chat_timings")
        sent_messages = stream_mock.call_args.kwargs["messages"]
        self.assertEqual(sent_messages[-1], {"role": "user", "content": "What saved setup did I pick?"})
        stop_mock.assert_called_once_with(popen_mock.return_value)

    @mock.patch("infergrade.adapters.llama_cpp._stop_process")
    @mock.patch("infergrade.adapters.llama_cpp._stream_server_chat_completion")
    @mock.patch("infergrade.adapters.llama_cpp._wait_for_native_server_ready", return_value=("http://127.0.0.1:8123", 321.0))
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen")
    @mock.patch.object(LlamaCppAdapter, "_native_server_path", return_value="/opt/homebrew/bin/llama-server")
    def test_capability_suite_reuses_one_native_chat_server_across_cases(
        self,
        native_server_mock,
        popen_mock,
        wait_mock,
        stream_mock,
        stop_mock,
    ):
        popen_mock.return_value.poll.return_value = None
        stream_mock.return_value = {
            "elapsed_ms": 720.0,
            "first_token_ms": 180.0,
            "text": "READY",
            "final_payload": {
                "stop_type": "stop",
                "usage": {"prompt_tokens": 12, "completion_tokens": 1},
                "timings": {"prompt_n": 12, "predicted_n": 1, "predicted_per_second": 20.0},
            },
        }
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        adapter = LlamaCppAdapter()
        adapter._capability_server_reuse_enabled = True

        first = adapter._generate_native_server_text(request, self.model_path, "Reply READY.", 32)
        second = adapter._generate_native_server_text(request, self.model_path, "Reply READY again.", 32)
        stream_mock.return_value = {
            "elapsed_ms": 100.0,
            "first_token_ms": None,
            "text": "",
            "final_payload": {"stop_type": "stop", "timings": {}},
        }
        with self.assertRaisesRegex(RuntimeError, "without visible answer"):
            adapter._generate_native_server_text(request, self.model_path, "Fail visibly.", 32)
        self.assertIsNotNone(adapter._capability_server_session)
        adapter._stop_capability_server_session()

        self.assertEqual(first["load_time_ms"], 321.0)
        self.assertIsNone(second["load_time_ms"])
        self.assertEqual(first["runtime_placement"]["invocation_id"], second["runtime_placement"]["invocation_id"])
        self.assertEqual(first["runtime_placement"]["layer_placement"], "unknown")
        self.assertEqual(stream_mock.call_count, 3)
        popen_mock.assert_called_once()
        wait_mock.assert_called_once()
        stop_mock.assert_called_once_with(popen_mock.return_value)

    @mock.patch("infergrade.adapters.llama_cpp._stream_server_completion")
    def test_capability_suite_reuses_raw_completion_server_without_prompt_cache_state(self, stream_mock):
        stream_mock.return_value = {
            "elapsed_ms": 400.0,
            "first_token_ms": 100.0,
            "text": "A",
            "final_payload": {
                "stop": True,
                "stop_type": "stop",
                "tokens_evaluated": 8,
                "tokens_predicted": 1,
                "timings": {
                    "prompt_n": 8,
                    "prompt_ms": 100.0,
                    "predicted_n": 1,
                    "predicted_ms": 50.0,
                    "predicted_per_second": 20.0,
                },
            },
        }
        process = mock.MagicMock()
        process.poll.return_value = None
        session = {
            "base_url": "http://127.0.0.1:8123",
            "load_time_ms": 321.0,
            "load_time_reported": False,
            "process": process,
            "runtime_placement": {"invocation_id": "raw-completion-invocation"},
        }
        request = RunRequest(
            model="Qwen/Qwen3-8B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        adapter = LlamaCppAdapter()
        with mock.patch.object(adapter, "_ensure_capability_server_session", return_value=session):
            first = adapter._generate_native_completion_server_text(
                request,
                self.model_path,
                "Answer only A.\n/no_think",
                {"id": "qwen_no_think_directive_v1"},
                32,
            )
            second = adapter._generate_native_completion_server_text(
                request,
                self.model_path,
                "Answer only A again.\n/no_think",
                {"id": "qwen_no_think_directive_v1"},
                32,
            )

        self.assertEqual(first["load_time_ms"], 321.0)
        self.assertIsNone(second["load_time_ms"])
        self.assertEqual(first["input_tokens"], 8)
        self.assertEqual(first["output_tokens"], 1)
        self.assertEqual(first["measurement_source"], "llama_cpp_server_completion_timings")
        self.assertEqual(first["runtime_placement"], session["runtime_placement"])
        self.assertEqual(second["runtime_placement"], session["runtime_placement"])
        self.assertEqual(
            [call.kwargs["prompt"] for call in stream_mock.call_args_list],
            ["Answer only A.\n/no_think", "Answer only A again.\n/no_think"],
        )

    def test_interrupt_during_native_server_startup_reaps_actual_child(self):
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"])
        request = RunRequest(model="local", quant_artifact=self.model_path, backend="llama.cpp", tier="canary", execution_mode="local_native", simulate=False)
        adapter = LlamaCppAdapter()
        try:
            with mock.patch.object(adapter, "_native_server_path", return_value=sys.executable), mock.patch(
                "infergrade.adapters.llama_cpp.subprocess.Popen", return_value=child
            ), mock.patch("infergrade.adapters.llama_cpp._wait_for_native_server_ready", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    adapter._ensure_capability_server_session(request, self.model_path, 4096)
            self.assertIsNotNone(child.poll())
            self.assertIsNone(adapter._capability_server_session)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()

    def test_interrupt_during_active_suite_reaps_actual_server(self):
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"])
        request = RunRequest(model="local", quant_artifact=self.model_path, backend="llama.cpp", tier="canary", execution_mode="local_native", simulate=False)
        adapter = LlamaCppAdapter()
        def interrupted(*args, **kwargs):
            adapter._capability_server_session = {"process": child, "log_path": ""}
            raise KeyboardInterrupt
        try:
            with mock.patch.object(adapter, "_ensure_backend_model_compatibility"), mock.patch.object(
                adapter, "_native_server_path", return_value=sys.executable
            ), mock.patch(
                "infergrade.adapters.base.BaseAdapter.run_capability", side_effect=interrupted
            ):
                with self.assertRaises(KeyboardInterrupt):
                    adapter.run_capability(request)
            self.assertIsNotNone(child.poll())
            self.assertIsNone(adapter._capability_server_session)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()

    def test_capability_suite_always_disables_reuse_and_cleans_up(self):
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        adapter = LlamaCppAdapter()
        with mock.patch.object(adapter, "_ensure_backend_model_compatibility"), mock.patch.object(
            adapter,
            "_stop_capability_server_session",
        ) as stop_mock, mock.patch(
            "infergrade.adapters.base.BaseAdapter.run_capability",
            side_effect=RuntimeError("suite failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "suite failed"):
                adapter.run_capability(request)

        self.assertFalse(adapter._capability_server_reuse_enabled)
        stop_mock.assert_called_once_with()

    def test_raw_capability_keeps_one_shot_fallback_when_server_binary_is_missing(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
        )
        adapter = LlamaCppAdapter()
        with mock.patch.object(adapter, "_ensure_backend_model_compatibility"), mock.patch.object(
            adapter,
            "_native_server_path",
            side_effect=RuntimeError("server unavailable"),
        ), mock.patch(
            "infergrade.adapters.base.BaseAdapter.run_capability",
            return_value="legacy-one-shot-result",
        ) as base_run_mock:
            result = adapter.run_capability(request)

        self.assertEqual(result, "legacy-one-shot-result")
        self.assertFalse(adapter._capability_server_reuse_enabled)
        base_run_mock.assert_called_once()

    @mock.patch("infergrade.adapters.llama_cpp._stop_process")
    @mock.patch("infergrade.adapters.llama_cpp._wait_for_native_server_ready", return_value=("http://127.0.0.1:8123", 100.0))
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen")
    @mock.patch.object(LlamaCppAdapter, "_native_server_path", return_value="/opt/homebrew/bin/llama-server")
    def test_capability_server_restarts_only_for_context_growth_or_process_exit(
        self,
        native_server_mock,
        popen_mock,
        wait_mock,
        stop_mock,
    ):
        processes = [mock.MagicMock(), mock.MagicMock(), mock.MagicMock()]
        for process in processes:
            process.poll.return_value = None
        popen_mock.side_effect = processes
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
            generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        )
        adapter = LlamaCppAdapter()

        first = adapter._ensure_capability_server_session(request, self.model_path, 5000)
        same = adapter._ensure_capability_server_session(request, self.model_path, 7000)
        grown = adapter._ensure_capability_server_session(request, self.model_path, 9000)
        processes[1].poll.return_value = 1
        recovered = adapter._ensure_capability_server_session(request, self.model_path, 12000)
        adapter._stop_capability_server_session()

        self.assertIs(first, same)
        self.assertEqual(first["ctx_size"], 8192)
        self.assertIsNot(first, grown)
        self.assertEqual(grown["ctx_size"], 16384)
        self.assertNotEqual(first["runtime_placement"]["invocation_id"], grown["runtime_placement"]["invocation_id"])
        self.assertEqual(first["runtime_placement"]["requested_context_tokens"], 8192)
        self.assertEqual(grown["runtime_placement"]["requested_context_tokens"], 16384)
        self.assertIsNot(grown, recovered)
        self.assertEqual(popen_mock.call_count, 3)
        self.assertEqual(wait_mock.call_count, 3)
        self.assertEqual(
            [call.args[0] for call in stop_mock.call_args_list],
            processes,
        )

    @mock.patch("infergrade.adapters.llama_cpp.shutil.which")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_generate_text_local_native_requires_noninteractive_completion_binary(self, run_mock, which_mock):
        which_mock.side_effect = lambda name: "/opt/homebrew/bin/llama-cli" if name == "llama-cli" else None
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen3-0.6B",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            execution_mode="local_native",
            simulate=False,
        )
        with self.assertRaisesRegex(RuntimeError, "requires llama-completion beside llama-cli"):
            adapter.generate_text(request, "Answer only A", 64)
        run_mock.assert_not_called()

    def test_generation_protocol_rejects_observed_interactive_llama_cli_output(self):
        observed = (
            "Loading model...\n\navailable commands:\n  /exit stop or exit\n\n"
            "> Question ... (truncated)\n\n[Start thinking]\nunfinished"
        )
        error = _llama_generation_protocol_error(observed, max_tokens=64, output_tokens=None)
        self.assertIn("interactive llama-cli output contaminated", error)

    def test_generation_protocol_preserves_token_exhaustion_as_model_output(self):
        self.assertIsNone(
            _llama_generation_protocol_error(
                "<think>Still reasoning and no final answer",
                max_tokens=64,
                output_tokens=64,
            )
        )

    def test_generation_protocol_accepts_closed_thinking_with_answer(self):
        self.assertIsNone(
            _llama_generation_protocol_error(
                "<think>brief</think>\nB",
                max_tokens=64,
                output_tokens=12,
            )
        )

    @mock.patch("infergrade.adapters.llama_cpp.shutil.which")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_run_fidelity_uses_native_perplexity_binary(self, run_mock, which_mock):
        which_mock.side_effect = lambda name: "/opt/homebrew/bin/%s" % name
        run_mock.return_value = mock.Mock(returncode=0, stdout=_FAKE_PERPLEXITY_LOG, stderr="")
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="standard",
            execution_mode="local_native",
            simulate=False,
        )
        fidelity = adapter.run_fidelity(request)
        self.assertEqual(fidelity.state, "measured")
        self.assertEqual(fidelity.metrics["perplexity"]["value"], 1.6244)
        self.assertEqual(run_mock.call_args[0][0][0], "/opt/homebrew/bin/llama-perplexity")

    @mock.patch("infergrade.adapters.llama_cpp.shutil.which")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_run_fidelity_perplexity_invalid_output_becomes_structured_failure(self, run_mock, which_mock):
        which_mock.side_effect = lambda name: "/opt/homebrew/bin/%s" % name
        run_mock.return_value = mock.Mock(returncode=1, stdout=b"perplexity output \xc4\n", stderr=b"fatal \xc4\n")
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="standard",
            execution_mode="local_native",
            simulate=False,
        )
        fidelity = adapter.run_fidelity(request)
        self.assertEqual(fidelity.state, "not_yet_measured")
        self.assertEqual(fidelity.reason_codes, ["perplexity_measurement_failed"])
        self.assertIn("perplexity output \ufffd", fidelity.artifacts["error"])
        self.assertIn("fatal \ufffd", fidelity.artifacts["error"])
        self.assertNotIn("UnicodeDecodeError", fidelity.artifacts["error"])
        self.assertNotIn("text", run_mock.call_args.kwargs)

    @mock.patch("infergrade.adapters.llama_cpp.docker_available", return_value=True)
    @mock.patch("infergrade.adapters.llama_cpp.install_image")
    @mock.patch("infergrade.adapters.llama_cpp._stop_container")
    @mock.patch("infergrade.adapters.llama_cpp._fetch_container_logs")
    @mock.patch("infergrade.adapters.llama_cpp._stream_server_completion")
    @mock.patch("infergrade.adapters.llama_cpp._wait_for_server_ready")
    @mock.patch("infergrade.adapters.llama_cpp._resolve_published_port")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_real_run_returns_completed_deployment_metrics(
        self,
        run_mock,
        _resolve_port_mock,
        wait_ready_mock,
        stream_mock,
        logs_mock,
        _stop_container_mock,
        _install_image_mock,
        _docker_mock,
    ):
        run_mock.return_value = mock.Mock(returncode=0, stdout="container-123\n", stderr="")
        _resolve_port_mock.return_value = 38080
        wait_ready_mock.return_value = ("http://127.0.0.1:38080", 1675.42)
        stream_mock.return_value = _FAKE_SERVER_COMPLETION
        logs_mock.return_value = _FAKE_SERVER_LOG
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            deployment_warmup_runs=0,
            deployment_measured_runs=2,
            simulate=False,
        )
        execution = adapter.run_deployment_profile(request, "interactive_chat_v1")
        self.assertEqual(execution.status, "completed")
        self.assertEqual(execution.metrics["load_time_ms"], 1675.42)
        self.assertEqual(execution.metrics["ttft_p50_ms"], 2242.26)
        self.assertEqual(execution.metrics["prompt_tokens_per_second_p50"], 3.65)
        self.assertEqual(execution.metrics["decode_tokens_per_second_p50"], 6.63)
        self.assertEqual(execution.metrics["warmup_runs"], 0)
        self.assertEqual(execution.metrics["measured_runs"], 2)
        self.assertEqual(execution.metrics["output_tokens_p50"], 6.0)
        self.assertIsNone(execution.metrics["token_budget_exhaustion_rate"])
        self.assertFalse(execution.metrics["semantic_task_completion_proof"])
        self.assertIn("capability task-time", execution.metrics["completion_semantics"])
        self.assertIsNone(execution.metrics["peak_vram_mb"])
        self.assertEqual(len(execution.artifacts["runs"]), 2)
        command = execution.artifacts["runs"][0]["command"]
        self.assertEqual(command[0:2], ["docker", "run"])
        self.assertIn("ghcr.io/bfogels/infergrade-llama-cpp:%s" % __version__, command)
        self.assertIn("llama-server", command)

    def test_real_run_requires_local_gguf_artifact(self):
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            quant_artifact="hf://bartowski/qwen.gguf",
            backend="llama.cpp",
            tier="canary",
            simulate=False,
        )
        with self.assertRaises(ValueError):
            adapter.run_deployment_profile(request, "interactive_chat_v1")

    @mock.patch("infergrade.adapters.llama_cpp.docker_available", return_value=True)
    @mock.patch("infergrade.adapters.llama_cpp.install_image")
    @mock.patch("infergrade.adapters.llama_cpp._stop_container")
    @mock.patch("infergrade.adapters.llama_cpp._fetch_container_logs")
    @mock.patch("infergrade.adapters.llama_cpp._stream_server_completion")
    @mock.patch("infergrade.adapters.llama_cpp._wait_for_server_ready")
    @mock.patch("infergrade.adapters.llama_cpp._resolve_published_port")
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_real_run_reports_iteration_progress(
        self,
        run_mock,
        _resolve_port_mock,
        wait_ready_mock,
        stream_mock,
        logs_mock,
        _stop_container_mock,
        _install_image_mock,
        _docker_mock,
    ):
        run_mock.return_value = mock.Mock(returncode=0, stdout="container-123\n", stderr="")
        _resolve_port_mock.return_value = 38080
        wait_ready_mock.return_value = ("http://127.0.0.1:38080", 1675.42)
        stream_mock.return_value = _FAKE_SERVER_COMPLETION
        logs_mock.return_value = _FAKE_SERVER_LOG
        adapter = LlamaCppAdapter()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            quant_artifact=self.model_path,
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            simulate=False,
        )
        events = []
        adapter.run_deployment_profile(request, "interactive_chat_v1", progress_callback=events.append)
        event_types = [event["event"] for event in events]
        self.assertIn("profile_started", event_types)
        self.assertIn("iteration_started", event_types)
        self.assertIn("iteration_completed", event_types)


if __name__ == "__main__":
    unittest.main()
