"""Deployment TTFT is the first non-empty answer-channel content observed on the stream (llama.cpp).

Real deployment loop for local_native and local_container (run_deployment_profile -> benchmark -> stream parser ->
metrics -> aggregate) and real result-record construction with a JSON round trip. Mocked: processes, Docker
commands, readiness, monitors, model-file checks, the HTTP body (synthetic SSE) and a fake perf_counter.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from infergrade import runner
from infergrade.adapters import llama_cpp as ll
from infergrade.models import CapabilityExecution, FidelityExecution
from test_contracts import _validate_schema_subset

SCHEMA = Path(__file__).resolve().parents[3] / "schemas" / "json" / "result_record.schema.json"
PROFILE = "interactive_chat_v1"
MODES = ("local_native", "local_container")
THINKING = sorted(ll._REASONING_THINKING_POLICY_IDS)[0]
TIMINGS = {"prompt_n": 40, "prompt_ms": 40.0, "prompt_per_second": 1000.0,
           "predicted_n": 10, "predicted_ms": 200.0, "predicted_per_second": 50.0}
DERIVED = 60.0  # prompt_ms + predicted_ms / predicted_n: the proxy that must never enter deployment TTFT


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Stream:
    def __init__(self, clock, events):
        self.clock, self.lines = clock, list(events)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def readline(self):
        if not self.lines:
            return b""
        advance, payload = self.lines.pop(0)
        self.clock.now += advance / 1000.0
        return ("data: %s\n" % (payload if isinstance(payload, str) else json.dumps(payload))).encode()


def raw(content, n=None, stop=False, **extra):
    item = {"content": content, "stop": stop, **extra}
    if n is not None:
        item["tokens_predicted"] = n
    return item


def raw_final(content=""):
    return raw(content, 10, stop=True, stop_type="eos", timings=TIMINGS)


def chat(delta=None, finish=None):
    return {"choices": [{"delta": delta or {}, "finish_reason": finish}]}


def chat_end(finish):
    return [(1, chat(finish=finish)), (1, {"choices": [], "timings": TIMINGS,
                                           "usage": {"completion_tokens": 10, "prompt_tokens": 40}}), (0, "[DONE]")]


RAW_COUNTED_TEXT = [(120, raw("Hello", 1)), (20, raw(" world", 2)), (60, raw_final())]
RAW_TEXT_BEFORE_COUNTER = [(110, raw("Hello")), (10, raw(" world", 1)), (80, raw_final())]
RAW_EMPTY_COUNTER_THEN_TEXT = [(120, raw("", 1)), (30, raw("Hello", 2)), (50, raw_final())]
RAW_EMPTY_COUNTERS_ONLY = [(120, raw("", 1)), (20, raw("", 2)), (60, raw_final())]
RAW_FINAL_TEXT_ONLY = [(200, raw_final("Hello world"))]
RAW_TIMING_ONLY = [(200, raw_final())]
RAW_TEXT_AT_ZERO = [(0, raw("Hello", 1)), (20, raw(" world", 2)), (60, raw_final())]
RAW_TEXT_ROUNDS_TO_ZERO = [(0.004, raw("Hello", 1)), (20, raw(" world", 2)), (60, raw_final())]
RAW_TRUNCATED = [(120, raw("Hello", 1))]
CHAT_ROLE_THEN_TEXT = [(50, chat({"role": "assistant"})), (100, chat({"content": "Hello"}))] + chat_end("stop")
CHAT_WHITESPACE = [(90, chat({"content": "\n"})), (60, chat({"reasoning_content": "thinking"}))] + chat_end("length")
CHAT_REASONING_ONLY = [(150, chat({"reasoning_content": "thinking"}))] + chat_end("length")


class DeploymentTtftAnswerContentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = os.path.join(self.tmp.name, "synthetic.gguf")
        open(self.model, "wb").close()

    def deploy(self, streams, mode, architecture="llama", preset=None, warmups=0):
        clock, queue = Clock(), list(streams)
        request = runner.RunRequest(
            model="local/synthetic", backend="llama.cpp", tier="standard", execution_mode=mode,
            simulate=False, capability="none", use_case="general_assistant", deployment_profiles=[PROFILE],
            ontology_hints={"architecture": architecture}, generation_preset=preset,
            deployment_warmup_runs=warmups, deployment_measured_runs=len(streams) - warmups)
        adapter = ll.LlamaCppAdapter()
        common = dict(_stop_gpu_monitor=lambda *_: None, _start_gpu_monitor=lambda *_: None,
                      _open_server_request=lambda *_a, **_k: Stream(clock, queue.pop(0)))
        native = dict(_stop_process_rss_monitor=lambda *_: None, _find_free_local_port=lambda: 1234,
                      _start_process_rss_monitor=lambda *_: None, _stop_process=lambda *_: None,
                      _wait_for_native_server_ready=lambda *_: ("http://127.0.0.1:1234", 100.0))
        container = dict(install_image=lambda *_: None, _start_container_memory_monitor=lambda *_: None,
                         _stop_container_memory_monitor=lambda *_: (None, None), _stop_container=lambda *_: None,
                         _resolve_published_port=lambda *_: 1234, _fetch_container_logs=lambda *_: "",
                         _wait_for_server_ready=lambda **_: ("http://127.0.0.1:1234", 100.0))
        with mock.patch.multiple(adapter, _native_server_path=lambda *_: "mock",
                                 _require_local_gguf_artifact=lambda *_: self.model,
                                 _ensure_backend_model_compatibility=lambda *_: None,
                                 _ensure_docker=lambda *_: None, _backend_flags=lambda *_: []), \
                mock.patch.multiple(ll, **common, **(native if mode == "local_native" else container)), \
                mock.patch.object(ll.time, "perf_counter", clock), \
                mock.patch.object(ll.subprocess, "Popen", return_value=SimpleNamespace(pid=0)), \
                mock.patch.object(ll.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=b"id",
                                                                                     stderr=b"")):
            execution = adapter.run_deployment_profile(request, PROFILE)
        capability = CapabilityExecution("general_assistant", None, [], "standard", [], [], [], None, None, {}, None,
                                         "skipped")
        record = runner._build_result_record("fixture", request, {}, {}, "fake", {}, capability,
                                             FidelityExecution("not_yet_measured"), execution.metrics, PROFILE,
                                             "2026-12-13T00:00:00Z", "2026-12-13T00:01:00Z")
        deployment = json.loads(json.dumps(record))["deployment"]
        schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
        _validate_schema_subset(deployment, schema["properties"]["deployment"], "$.deployment")
        return execution, deployment

    def check(self, streams, expected, **kwargs):
        for mode in MODES:
            with self.subTest(mode=mode):
                execution, deployment = self.deploy(streams, mode, **kwargs)
                self.assertEqual(execution.artifacts["runs"][0]["status"], "completed")
                self.assertEqual((deployment["ttft_p50_ms"], deployment["ttft_p95_ms"]), (expected, expected))
                self.assertEqual(deployment["deployment_status"], "completed")
                # Other metrics preserved: request latency is the stream's elapsed time on the fake clock.
                elapsed = sorted(round(sum(advance for advance, _ in events), 2) for events in streams)
                self.assertEqual(deployment["latency_p50_ms"], elapsed[len(elapsed) // 2])

    def test_same_chunk_uses_one_timestamp_for_both_measurements(self):
        for parser, prompt, events in (
            (ll._stream_server_completion, "prompt", RAW_COUNTED_TEXT),
            (ll._stream_server_chat_completion, [{"role": "user", "content": "prompt"}],
             [(120, chat({"content": "Hello"}))] + chat_end("stop")),
        ):
            with self.subTest(parser=parser.__name__), \
                    mock.patch.object(ll, "_open_server_request", return_value=Stream(Clock(), events)), \
                    mock.patch.object(ll.time, "perf_counter", side_effect=[1.0, 1.12, 1.20]):
                completion = parser("http://x", prompt, 16)
                self.assertEqual(completion["first_token_ms"], 120.0)
                self.assertEqual(completion["first_content_ms"], 120.0)
                self.assertEqual(completion["elapsed_ms"], 200.0)

    def test_control_counted_text_chunk(self):
        self.check([RAW_COUNTED_TEXT] * 3, 120.0)
        _, deployment = self.deploy([RAW_COUNTED_TEXT] * 3, "local_native")
        self.assertEqual((deployment["decode_tokens_per_second_p50"], deployment["natural_stop_rate"]), (50.0, 1.0))

    def test_control_chat_role_delta_does_not_start_the_clock(self):
        self.check([CHAT_ROLE_THEN_TEXT] * 3, 150.0, architecture="qwen3", preset=ll.DIRECT_ANSWER_GENERATION_PRESET)

    def test_control_chat_whitespace_content_counts(self):
        self.check([CHAT_WHITESPACE] * 3, 90.0, architecture="qwen3", preset=THINKING)

    def test_control_truncated_stream_still_fails_profile(self):
        for mode in MODES:
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "without a final payload"):
                self.deploy([RAW_TRUNCATED] * 2, mode)

    def test_control_unobserved_warmup_does_not_invalidate_measured_runs(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                _, deployment = self.deploy([RAW_TIMING_ONLY, RAW_COUNTED_TEXT, RAW_COUNTED_TEXT], mode, warmups=1)
                self.assertEqual((deployment["ttft_p50_ms"], deployment["ttft_p95_ms"]), (120.0, 120.0))

    def test_control_capability_raw_token_clock_and_fallback_unchanged(self):
        for events, expected in (
            (RAW_COUNTED_TEXT, 120.0),
            (RAW_TEXT_BEFORE_COUNTER, 120.0),
            (RAW_EMPTY_COUNTER_THEN_TEXT, 120.0),
            (RAW_EMPTY_COUNTERS_ONLY, 120.0),
            (RAW_FINAL_TEXT_ONLY, None),
            (RAW_TIMING_ONLY, None),
            (RAW_TEXT_AT_ZERO, 0.0),
        ):
            clock = Clock()
            with mock.patch.object(ll, "_open_server_request", lambda *_a, **_k: Stream(clock, events)), \
                    mock.patch.object(ll.time, "perf_counter", clock):
                completion = ll._stream_server_completion("http://x", "p", 16)
            self.assertEqual(completion["first_token_ms"], expected)
            self.assertEqual(ll._metrics_from_server_completion(completion, {}, None, None)["ttft_ms"],
                             expected or DERIVED)

    def test_raw_content_before_first_counter_wins(self):
        self.check([RAW_TEXT_BEFORE_COUNTER] * 3, 110.0)

    def test_counter_on_empty_content_does_not_start_clock(self):
        self.check([RAW_EMPTY_COUNTER_THEN_TEXT] * 3, 150.0)

    def test_counters_without_content_withhold(self):
        self.check([RAW_EMPTY_COUNTERS_ONLY] * 3, None)

    def test_final_chunk_content_counts(self):
        self.check([RAW_FINAL_TEXT_ONLY] * 3, 200.0)

    def test_timing_only_withholds_instead_of_proxy(self):
        self.check([RAW_TIMING_ONLY] * 3, None)

    def test_chat_reasoning_only_withholds_instead_of_proxy(self):
        self.check([CHAT_REASONING_ONLY] * 3, None, architecture="qwen3", preset=THINKING)

    def test_zero_and_rounded_zero_are_unavailable(self):
        self.check([RAW_TEXT_AT_ZERO] * 3, None)
        self.check([RAW_TEXT_ROUNDS_TO_ZERO] * 3, None)

    def test_complete_sample_uses_distinct_median_and_tail(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                _, deployment = self.deploy([RAW_FINAL_TEXT_ONLY, RAW_TEXT_BEFORE_COUNTER, RAW_COUNTED_TEXT], mode)
                self.assertEqual((deployment["ttft_p50_ms"], deployment["ttft_p95_ms"]), (120.0, 200.0))

    def test_one_unavailable_measured_observation_withholds_both_quantiles(self):
        self.check([RAW_COUNTED_TEXT, RAW_TIMING_ONLY, RAW_COUNTED_TEXT], None)

    def test_invalid_observations_are_unavailable(self):
        helper = getattr(ll, "_deployment_ttft_ms", None)
        self.assertIsNotNone(helper)
        for value in (None, -1.0, 0.0, 0.004, float("nan"), float("inf"), True, "120"):
            self.assertIsNone(helper({"first_content_ms": value, "first_token_ms": 120.0}), value)
        self.assertEqual(helper({"first_content_ms": 0.005}), 0.01)
        self.assertEqual(helper({"first_content_ms": 110}), 110.0)


if __name__ == "__main__":
    unittest.main()
