"""Check llama.cpp completion timing eligibility using synthetic server streams."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import sys
import unittest
from io import BytesIO
from unittest.mock import patch

sys.path.insert(0, "python/runner-core/src")

from infergrade.adapters import llama_cpp as llama  # noqa: E402
from infergrade.capabilities import _task_performance_fields  # noqa: E402

_ABSENT = object()


def chat(finish_reason, previous=_ABSENT):
    choice = {"delta": {"content": "A"}}
    if finish_reason is not _ABSENT:
        choice["finish_reason"] = finish_reason
    body = {"choices": [choice], "timings": {"prompt_ms": 10, "predicted_ms": 70, "predicted_n": 1}}
    lines = b"data: " + json.dumps(body).encode() + b"\n\ndata: [DONE]\n\n"
    if previous is not _ABSENT:
        first = {"choices": [{"delta": {}, "finish_reason": previous}]}
        lines = b"data: " + json.dumps(first).encode() + b"\n\n" + lines
    with patch.object(llama, "_open_server_request", return_value=BytesIO(lines)), \
            patch.object(llama.time, "perf_counter", side_effect=[1, 1.05, 1.1]):
        return llama.LlamaCppAdapter()._complete_native_server_text(
            {"base_url": "http://fixture.invalid"}, [{"role": "user", "content": "test"}],
            {"policy_id": "fixture"}, 32, True)


def native(stop_type):
    final = {"stop": True, "timings": {"prompt_ms": 10, "predicted_ms": 70, "predicted_n": 1}}
    if stop_type is not None:
        final["stop_type"] = stop_type
    return llama._metrics_from_server_completion({"final_payload": final, "elapsed_ms": 100.0}, {}, None, None)


class ChatNaturalStopTests(unittest.TestCase):
    def outcome(self, metrics):
        return metrics["natural_stop"], metrics["token_budget_exhausted"], metrics["latency_measurement_source"]

    def test_stop_is_natural(self):
        for reason in ("stop", "STOP"):
            with self.subTest(reason):
                self.assertEqual(self.outcome(chat(reason)), (True, False, "request_elapsed"))

    def test_length_is_exhausted_not_natural(self):
        self.assertEqual(self.outcome(chat("length")), (False, True, "request_elapsed"))

    def test_non_answer_reasons_are_not_natural(self):
        for reason in ("content_filter", "tool_calls", "function_call", "error", "cancelled"):
            with self.subTest(reason):
                metrics = chat(reason)
                self.assertEqual(metrics["status"], "completed")
                # Not natural; exhaustion stays False, so scoring and recovery see no change.
                self.assertEqual(self.outcome(metrics)[:2], (False, False))

    def test_inconsistent_reasons_do_not_qualify_even_when_stop_is_last(self):
        for previous in ("length", "error", "tool_calls", "other"):
            with self.subTest(previous=previous):
                self.assertEqual(self.outcome(chat("stop", previous))[:2], (None, None))
        self.assertEqual(self.outcome(chat("length", "stop"))[:2], (False, True))
        self.assertEqual(self.outcome(chat("stop", "stop"))[:2], (True, False))

    def test_unrecognized_reasons_are_unknown(self):
        for reason in (7, True, {"kind": "stop"}, "unknown", "word", "eos", ""):
            with self.subTest(reason=reason):
                self.assertEqual(self.outcome(chat(reason))[:2], (None, None))

    def test_missing_finish_reason_still_fails(self):
        with self.assertRaises(RuntimeError):
            chat(_ABSENT)
        with self.assertRaises(RuntimeError):
            chat(None)

    def test_projection_keeps_only_stop_as_natural(self):
        self.assertIs(_task_performance_fields(chat("stop"))["natural_stop"], True)
        for reason in ("length", "content_filter"):
            fields = _task_performance_fields(chat(reason))
            self.assertIs(fields["natural_stop"], False)


class NativeCompletionTests(unittest.TestCase):
    def test_native_stop_types(self):
        expected = {"eos": (True, False), "word": (True, False), "limit": (False, True),
                    "length": (False, True), "max_tokens": (False, True), "none": (None, None), "other": (None, None),
                    None: (None, None)}
        for stop_type, (natural, exhausted) in expected.items():
            with self.subTest(stop_type=stop_type):
                metrics = native(stop_type)
                self.assertEqual((metrics["natural_stop"], metrics["token_budget_exhausted"]), (natural, exhausted))


if __name__ == "__main__":
    unittest.main()
