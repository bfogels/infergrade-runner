"""Exercise Runner's HTTP serializers and parsers over synthetic, in-memory data only."""
import base64
import io
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from infergrade import public_harness as lane, session_recording as recording
from infergrade.adapters import llama_cpp


def frame(**fields):
    return b"data: " + json.dumps(fields, ensure_ascii=False).encode("utf-8") + b"\n\n"


def chat(chunks, capture=None, *, native=False):
    """Deliver timed reads to the unchanged adapter. Only the transport and clock are stand-ins."""
    sent = []
    now_ns = 0

    def lines():
        nonlocal now_ns
        pending = b""
        for now_ns, chunk in chunks:
            if capture:
                capture.observe("chunk", id=0, body=chunk)
            pending += chunk
            while b"\n" in pending:
                line, _, pending = pending.partition(b"\n")
                yield line + b"\n"
        if pending:
            yield pending

    @contextmanager
    def open_request(request, timeout):
        sent.append((request.get_method(), request.selector, request.data))
        if capture:
            capture.observe("request", id=0, method=request.get_method(), path=request.selector, body=request.data)
            capture.observe("response", id=0, status=200, media_type="text/event-stream")
        stream = lines()
        yield SimpleNamespace(readline=lambda: next(stream, b""))
        if capture:
            capture.observe("end", id=0, outcome="complete", response_bytes=sum(len(body) for _, body in chunks))

    clock = SimpleNamespace(monotonic_ns=lambda: now_ns, perf_counter=lambda: now_ns / 1e9)
    with patch.object(llama_cpp, "_open_server_request", open_request), \
            patch.object(llama_cpp, "time", clock), patch.object(recording, "time", clock):
        if capture:
            capture.observe("start", engine="llama.cpp", build_sha256="a" * 64)
            capture.observe("ready", model_sha256="b" * 64, slots=1, context_tokens_per_slot=4096)
            capture.observe("sample", name="resident_bytes", value=4096)
        if native:
            result = llama_cpp._stream_server_completion("http://fixture.invalid", "line\n☃", 32)
        else:
            result = llama_cpp._stream_server_chat_completion(
                "http://fixture.invalid", [{"role": "user", "content": "line\n☃"}], 32)
    return sent, result


class AdapterRecordingTests(unittest.TestCase):
    def test_native_completion_keeps_the_adapter_path_and_prompt(self):
        chunks = [(1_000_000, frame(content="A", tokens_predicted=1, stop=False)),
                  (3_000_000, frame(content="", tokens_predicted=1, stop=True))]
        sent, result = chat(chunks, native=True)
        self.assertEqual((sent[0][:2], result["text"]), (("POST", "/completion"), "A"))
        with tempfile.TemporaryDirectory() as directory:
            capture = recording.Recorder(Path(directory), simulated=True)
            self.assertEqual(chat(chunks, capture, native=True), (sent, result))
            path = capture.close(expected_requests=1)
            events = recording.load_complete(path, expected_requests=1)["events"]
        request = next(e for e in events if e["event"] == "request")
        self.assertEqual((request["method"], request["path"], base64.b64decode(request["body_b64"])), sent[0])
        self.assertEqual([base64.b64decode(e["body_b64"]) for e in events if e["event"] == "chunk"], [b for _, b in chunks])

    def test_qualification_template_uses_the_existing_json_serializer(self):
        payload = {"messages": [{"role": "user", "content": "line\n☃"}], "chat_template_kwargs": {"enable_thinking": False}}
        reply = b'{"prompt":"rendered fixture"}'
        with patch.object(lane._OPENER, "open", return_value=io.BytesIO(reply)) as transport:
            self.assertEqual(lane._http_json("http://fixture.invalid/apply-template", payload), json.loads(reply))
        request = transport.call_args[0][0]
        with tempfile.TemporaryDirectory() as directory:
            capture = recording.Recorder(Path(directory), simulated=True)
            capture.observe("start", engine="llama.cpp", build_sha256="a" * 64)
            capture.observe("ready", model_sha256="b" * 64, slots=1, context_tokens_per_slot=4096)
            capture.observe("request", id=0, method=request.get_method(), path=request.selector, body=request.data)
            capture.observe("response", id=0, status=200, media_type="application/json")
            capture.observe("chunk", id=0, body=reply)
            capture.observe("end", id=0, outcome="complete", response_bytes=len(reply))
            path = capture.close(expected_requests=1)
            events = recording.load_complete(path, expected_requests=1)["events"]
        self.assertEqual((events[2]["path"], base64.b64decode(events[2]["body_b64"])), ("/apply-template", request.data))
        self.assertEqual(base64.b64decode(events[4]["body_b64"]), reply)

    def recorded_chat(self):
        content = frame(choices=[{"delta": {"content": "☃"}}])
        split = content.index(b"\xe2") + 1
        chunks = [
            (1_000_000, frame(choices=[{"delta": {"reasoning_content": "fixture"}}])),
            (4_000_000, content[:split]),
            (7_000_000, content[split:]),
            (9_000_000, frame(choices=[{"delta": {}, "finish_reason": "stop"}],
                              usage={"prompt_tokens": 4, "completion_tokens": 3}) + b"data: [DONE]\n\n"),
        ]
        sent, baseline = chat(chunks)
        self.assertEqual(len(sent), 1)

        with tempfile.TemporaryDirectory() as directory:
            capture = recording.Recorder(Path(directory), simulated=True)
            observed, result = chat(chunks, capture)
            self.assertEqual((observed, result), (sent, baseline))
            path = capture.close(expected_requests=len(observed))
            record = recording.load_complete(path, expected_requests=len(sent))

        self.assertEqual((record["evidence_class"], record["publishable"]), ("simulated", False))
        events = record["events"]
        self.assertEqual([e["event"] for e in events],
                         ["start", "ready", "sample", "request", "response", "chunk", "chunk", "chunk", "chunk", "end"])
        request = events[3]
        self.assertEqual((request["method"], request["path"], base64.b64decode(request["body_b64"])), sent[0])
        reads = [(e["at_ns"] - request["at_ns"], base64.b64decode(e["body_b64"])) for e in events if e["event"] == "chunk"]
        self.assertEqual(reads, chunks)
        self.assertEqual(chat(reads), (sent, baseline))
        return sent, reads, baseline

    def test_chat_reproduces_from_recorded_reads_and_clock(self):
        _, _, baseline = self.recorded_chat()
        self.assertEqual((baseline["text"], baseline["reasoning_content_chars"]), ("☃", 7))
        self.assertEqual((baseline["first_content_ms"], baseline["elapsed_ms"]), (7, 9))
        self.assertEqual(baseline["final_payload"]["tokens_predicted"], 3)

    def test_delay_in_a_split_character_moves_answer_time_and_total_time_together(self):
        sent, reads, _ = self.recorded_chat()
        # Stall the read completing the UTF-8 character, after the reasoning and first byte.
        delayed = reads[:2] + [(at + 12_000_000_000, body) for at, body in reads[2:]]
        requests, result = chat(delayed)
        self.assertEqual(requests, sent)
        self.assertEqual((result["text"], result["reasoning_content_chars"]), ("☃", 7))
        self.assertEqual((result["first_content_ms"], result["elapsed_ms"]), (12_007, 12_009))
        metrics = llama_cpp._metrics_from_server_completion(result, {}, None, None, deployment=True)
        self.assertEqual((metrics["ttft_ms"], metrics["latency_ms"]), (12_007, 12_009))

    def test_missing_token_count_stays_unknown_but_missing_finish_fails(self):
        sent, reads, _ = self.recorded_chat()
        at, last = reads[-1]
        body, trailer = last.split(b"\n\n", 1)
        final = json.loads(body[len(b"data: "):])
        del final["usage"]["completion_tokens"]
        requests, result = chat(reads[:-1] + [(at, frame(**final) + trailer)])
        self.assertEqual(requests, sent)
        self.assertEqual(result["text"], "☃")
        self.assertEqual(result["final_payload"]["usage"], {"prompt_tokens": 4})
        self.assertIsNone(result["final_payload"]["tokens_predicted"])
        with self.assertRaisesRegex(RuntimeError, "without a finish reason"):
            chat(reads[:-1])

    def test_an_error_finish_is_not_natural_even_with_a_later_stop(self):
        sent, reads, baseline = self.recorded_chat()
        self.assertIs(llama_cpp._metrics_from_server_completion(baseline, {}, None, None)["natural_stop"], True)
        at, last = reads[-1]
        error = frame(choices=[{"delta": {}, "finish_reason": "error"}])
        for ending, expected in ((error, False), (error + last, None)):
            with self.subTest(later_stop=ending != error):
                requests, result = chat(reads[:-1] + [(at, ending)])
                self.assertEqual(requests, sent)
                self.assertEqual(result["text"], "☃")
                metrics = llama_cpp._metrics_from_server_completion(result, {}, None, None)
                self.assertIs(metrics["natural_stop"], expected)
                self.assertEqual(metrics["latency_ms"], 9)

    def test_parser_success_cannot_hide_an_unobserved_read(self):
        # The adapter stops at [DONE]. The transport has another read it never consumed.
        chunks = [(1, frame(choices=[{"delta": {"content": "x"}, "finish_reason": "stop"}])),
                  (2, b"data: [DONE]\n\n"), (3, b": trailing bytes\n\n")]
        with tempfile.TemporaryDirectory() as directory:
            capture = recording.Recorder(Path(directory), simulated=True)
            sent, result = chat(chunks, capture)
            self.assertEqual(result["text"], "x")
            path = capture.close(expected_requests=len(sent))
            record = json.loads(path.read_bytes())
            self.assertEqual((record["missing"], record["events"]), (["missing_events"], []))
            with self.assertRaises(ValueError):
                recording.load_complete(path, expected_requests=len(sent))
