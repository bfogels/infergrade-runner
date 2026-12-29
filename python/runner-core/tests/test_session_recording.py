"""Synthetic transport only. Nothing listens and no request leaves the process."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import base64
import hashlib
import http.client
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from infergrade import session_recording as recording
from infergrade.json_schema_subset import validate_json_schema


PATH = "/v1/chat/completions"
ASK = b'{ "stream": true, "messages": [{"role":"user","content":"fixture \\u2603"}] }\n'
STREAM = (b'data: {"choices":[{"delta":{"reasoning_content":"x"}}]}\n\n'
          b'data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}\n\n'
          b'data: {"choices":[{"delta":{"content":"\xe2\x98\x83"}}]}\n\n'
          b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n\n')


def send(request, recorder=None):
    """Use the stdlib request serializer, replacing just the socket write with an in-memory sink."""
    wire = []
    client = http.client.HTTPConnection("127.0.0.1")
    client.send = wire.append
    client.request("POST", PATH, request, headers={"Authorization": "Bearer fixture-not-for-disk"})
    if recorder:
        recorder.observe("request", id=0, method="POST", path=PATH, body=wire[-1])
    return wire


class RecordingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for target in ("socket.socket.connect", "socket.socket.bind", "subprocess.Popen"):
            forbid = patch(target, side_effect=AssertionError(target))
            forbid.start()
            self.addCleanup(forbid.stop)

    def opened(self, **options):
        capture = recording.Recorder(self.root, simulated=True, **options)
        capture.observe("start", engine="llama.cpp", build_sha256="a" * 64)
        capture.observe("ready", model_sha256="b" * 64, context_tokens_per_slot=4096, slots=2, gpu_layers=0)
        return capture

    def read(self, capture, expected=1):
        path = capture.close(expected_requests=expected)
        result = json.loads(path.read_bytes())
        schema = recording.repo_root() / recording._SCHEMA
        self.assertEqual(validate_json_schema(result, json.loads(schema.read_text()), schema), [])
        self.assertFalse(result["publishable"])
        self.assertIn(result["evidence_class"], ("simulated", "replayed"))
        return result

    def response(self, capture, contents=STREAM, media_type="text/event-stream"):
        capture.observe("response", id=0, status=200, media_type=media_type)
        split = contents.index(b"\xe2") + 1 if b"\xe2" in contents else len(contents) // 2
        capture.observe("chunk", id=0, body=contents[:split])
        capture.observe("chunk", id=0, body=contents[split:])
        capture.observe("end", id=0, outcome="complete", response_bytes=len(contents))

    def test_identical_http_bytes_no_credentials_and_split_utf8_event(self):
        before = send(ASK)
        self.assertEqual(list(self.root.iterdir()), [])
        with patch.object(recording.time, "monotonic_ns", side_effect=range(0, 1000, 10)):
            capture = self.opened()
            self.assertEqual(send(ASK, capture), before)
            self.response(capture)
            capture.observe("sample", name="free_memory_mb", value=0)
        record = self.read(capture)
        self.assertEqual(record["missing"], [])
        events = record["events"]
        self.assertEqual([event["at_ns"] for event in events], [0, 10, 20, 30, 40, 50, 60, 70])
        self.assertEqual(base64.b64decode(events[2]["body_b64"]), ASK)
        self.assertEqual(b"".join(base64.b64decode(item["body_b64"]) for item in events if item["event"] == "chunk"), STREAM)
        self.assertIn(b"fixture-not-for-disk", before[0])
        self.assertNotIn(b"fixture-not-for-disk", capture.path.read_bytes())
        if os.name == "posix":
            self.assertEqual(capture.path.stat().st_mode & 0o077, 0)

    def test_kill_leaves_only_an_incomplete_marker_and_unclosed_exchange_is_refused(self):
        capture = self.opened()
        send(ASK, capture)
        self.assertEqual(json.loads(capture.path.read_text())["missing"], ["interrupted"])
        result = self.read(capture)
        self.assertEqual((result["missing"], result["events"]), (["missing_events"], []))

    def test_failed_commit_cannot_be_read_from_the_staging_file(self):
        for operation in ("fsync", "replace"):
            capture = self.opened()
            send(ASK, capture)
            self.response(capture)
            marker = capture.path.read_bytes()
            with patch.object(recording.os, operation, side_effect=OSError("storage failed")):
                with self.assertRaisesRegex(OSError, "storage failed"):
                    capture.close(expected_requests=1)
            self.assertEqual(capture.path.read_bytes(), marker)
            partial = capture.path.with_suffix(".partial")
            # The staging file already contains a complete JSON document.
            self.assertEqual(json.loads(partial.read_bytes())["missing"], [])
            for path in (capture.path, partial):
                for reader in (recording.load_complete, recording.digest_view):
                    with self.subTest(operation=operation, suffix=path.suffix, reader=reader.__name__):
                        with self.assertRaises(ValueError):
                            reader(path, expected_requests=1)

    def test_interleaved_failures_are_observations_without_invented_replies(self):
        capture = self.opened()
        send(ASK, capture)
        for i in (1, 2):
            capture.observe("request", id=i, method="GET", path="/health", body=b"")
        capture.observe("end", id=2, outcome="cancelled", response_bytes=0)
        capture.observe("response", id=0, status=200, media_type="application/json")
        capture.observe("chunk", id=0, body=b"{")
        capture.observe("end", id=1, outcome="dropped", response_bytes=0)
        capture.observe("end", id=0, outcome="incomplete", response_bytes=1)
        result = self.read(capture, 3)
        self.assertEqual(result["missing"], [])
        self.assertEqual([item["outcome"] for item in result["events"] if item["event"] == "end"], ["cancelled", "dropped", "incomplete"])

    def test_unexpected_headers_query_strings_and_secrets_never_reach_disk(self):
        for options in ({"path": PATH + "?token=private"}, {"headers": "private"}, {"body": b'{"nested":{"api\\u005fkey":"private"}}'},
                        {"body": b'{"messages":[{"content":"Bearer private"}]}'}):
            with self.subTest(options=list(options)):
                capture = self.opened()
                capture.observe("request", **{"id": 0, "method": "POST", "path": PATH, "body": ASK, **options})
                self.response(capture)
                result = self.read(capture)
                self.assertTrue(result["missing"])
                self.assertEqual(result["events"], [])
        capture = self.opened()
        send(ASK, capture)
        self.response(capture, b'data: {"delta":{"content":"sk-abc"}}\n\ndata: {"delta":{"content":"defghijklmnop"}}\n\n')
        self.assertEqual(self.read(capture)["missing"], ["sensitive_content"])

    def test_count_mismatch_changed_byte_count_and_clock_reversal_withhold_bodies(self):
        for mode in ("count", "bytes", "clock", "ordering"):
            with self.subTest(mode=mode):
                capture = self.opened()
                send(ASK, capture)
                if mode == "ordering":
                    capture.observe("chunk", id=0, body=b"bad order")
                capture.observe("response", id=0, status=500, media_type="application/json")
                capture.observe("chunk", id=0, body=b"{}")
                if mode == "clock":
                    with patch.object(recording.time, "monotonic_ns", return_value=0):
                        capture.observe("sample", name="free_memory_mb", value=1)
                capture.observe("end", id=0, outcome="complete", response_bytes=3 if mode == "bytes" else 2)
                result = self.read(capture, 2 if mode == "count" else 1)
                self.assertTrue(result["missing"])
                self.assertFalse(result["events"])

    def test_clock_starts_at_the_start_event_and_not_at_file_creation(self):
        capture = recording.Recorder(self.root, simulated=False)
        with patch.object(recording.time, "monotonic_ns", side_effect=range(100, 200, 5)):
            capture.observe("start", engine="vllm", build_sha256="a" * 64)
            capture.observe("ready", model_sha256="b" * 64, context_tokens_per_slot=4096, slots=2)
            send(ASK, capture)
            self.response(capture)
        result = self.read(capture)
        self.assertEqual(result["evidence_class"], "replayed")
        self.assertEqual([e["at_ns"] for e in result["events"]], list(range(0, 35, 5)))

    def test_stream_fields_between_tokens_cannot_hide_a_credential(self):
        capture = self.opened()
        send(ASK, capture)
        self.response(capture, b'data: {"id":"one","choices":[{"delta":{"content":"Bear"}}]}\n\n'
                               b'data: {"id":"one","choices":[{"delta":{"content":"er private"}}]}\n\n')
        self.assertEqual(self.read(capture)["missing"], ["sensitive_content"])

    def test_credential_split_over_stream_events_is_withheld_even_with_other_choices(self):
        first = b'data: {"choices":[{"index":0,"delta":{"content":"Bear"}},\r\ndata: {"index":1,"delta":{"content":"other"}}]}\r\n\r\n'
        last = b'id: 42\rdata: {"choices":[{"index":0,"delta":{"content":"er private"}}]}\r\r'
        for prefix in (b"event: message\n", b"id: 0\n", b"\n", b"\xef\xbb\xbf: warmup\nretry: 42\n"):
            with self.subTest(prefix=prefix):
                capture = self.opened()
                send(ASK, capture)
                self.response(capture, prefix + first + last)
                self.assertEqual(self.read(capture)["missing"], ["sensitive_content"])

    def test_wrong_media_type_cannot_hide_a_credential(self):
        stream = (b'\xef\xbb\xbfid: 1\rdata: {"content":"Bear"}\r\r'
                  b'data: {"content":"er example"}\r\r')
        error = b'{"detail":"Be\\u0061rer example"}'
        for media, body in (("application/json", stream), ("text/plain", stream), ("text/event-stream", error)):
            with self.subTest(media=media):
                capture = self.opened()
                send(ASK, capture)
                self.response(capture, body, media)
                result = self.read(capture)
                self.assertEqual(result["missing"], ["sensitive_content"])
                self.assertEqual(result["events"], [])

        capture = self.opened()
        send(ASK, capture)
        self.response(capture, STREAM, "text/plain")
        events = self.read(capture)["events"]
        self.assertEqual([e["media_type"] for e in events if e["event"] == "response"], ["text/plain"])
        self.assertEqual(b"".join(base64.b64decode(e["body_b64"]) for e in events if e["event"] == "chunk"), STREAM)

    def test_stream_detection_cannot_hide_escaped_text_outside_data_fields(self):
        errors = [b'{"detail":"Be\\u0061rer fixture"}']
        for detail in ("Bearer\tfixture", "Bearer\nfixture", "Bearer\rfixture", "Bearer\ffixture",
                       '"api_key": "fixture"', "path\\file", "back\bspace"):
            errors.append(json.dumps({"detail": detail}).encode())
        errors.append(b'{"detail":"a\\/b"}')
        root = self.root
        for index, error in enumerate(errors):
            self.root = root / str(index)
            self.root.mkdir()
            for body in (error + b"\n" + STREAM, STREAM + error, b": " + error + b"\r" + STREAM,
                         b"id: " + error + b"\r\n" + STREAM, error[:-2], error[:error.index(b"\\") + 1]):
                with self.subTest(body=body):
                    capture = self.opened()
                    send(ASK, capture)
                    self.response(capture, body)
                    record = self.read(capture)
                    self.assertEqual(record["missing"], ["invalid_event"])
                    self.assertEqual(record["events"], [])

        # Keep escaped JSON data and ordinary comments byte-for-byte.
        body = b': warmup\ndata: {"delta":"\\u2603"}\n\n' + STREAM
        capture = self.opened()
        send(ASK, capture)
        self.response(capture, body)
        events = self.read(capture)["events"]
        self.assertEqual(b"".join(base64.b64decode(e["body_b64"]) for e in events if e["event"] == "chunk"), body)

    def test_multiline_stream_remains_byte_exact_and_start_cannot_move(self):
        capture = self.opened()
        send(ASK, capture)
        body = b'event: message\r\nid: 0\r\ndata: {"id": 1,\r\ndata: "choices":[]}\r\n\r\ndata: [DONE]\n\n'
        self.response(capture, body)
        events = self.read(capture)["events"]
        self.assertEqual(b"".join(base64.b64decode(e["body_b64"]) for e in events if e["event"] == "chunk"), body)
        events[0]["at_ns"] = events[-1]["at_ns"] + 1
        self.assertEqual(recording.problem(events, 1), "invalid_event")

    def test_a_drop_inside_a_utf8_character_cannot_be_inspected(self):
        capture = self.opened()
        send(ASK, capture)
        capture.observe("response", id=0, status=200, media_type="text/event-stream")
        capture.observe("chunk", id=0, body=b"data: \xe2\x98")
        capture.observe("end", id=0, outcome="dropped", response_bytes=8)
        result = self.read(capture)
        self.assertEqual((result["missing"], result["events"]), (["invalid_event"], []))

    def test_unexpected_metadata_is_not_a_body_channel(self):
        capture = self.opened()
        send(ASK, capture)
        self.response(capture)
        capture.observe("sample", name="power_mw", value=7, extra="private")
        self.assertEqual(self.read(capture)["events"], [])

    def test_escaped_tool_arguments_are_checked_on_write_and_on_read(self):
        def message(arguments):
            call = {"function": {"name": "lookup", "arguments": arguments}}
            return json.dumps({"messages": [{"role": "assistant", "tool_calls": [call]}]}).encode()

        bad = message(r'{"filters":[{"api\u005fkey":"fixture"}]}')
        reply = {"function_call": {"arguments": r'{"text":"Bearer\tfixture"}'}}
        capture = self.opened()
        send(ASK, capture)
        self.response(capture, json.dumps(reply).encode(), "application/json")
        result = self.read(capture)
        self.assertEqual((result["missing"], result["events"]), (["sensitive_content"], []))

        safe = message(r'{"filters":[{"index":"place","city":"\u0050aris"}]}')
        capture = self.opened()
        send(bad, capture)
        self.response(capture)
        result = self.read(capture)
        self.assertEqual((result["missing"], result["events"]), (["sensitive_content"], []))

        capture = self.opened()
        send(safe, capture)
        self.response(capture)
        record = self.read(capture)
        request = record["events"][2]
        self.assertEqual(base64.b64decode(request["body_b64"]), safe)
        request["body_b64"] = base64.b64encode(bad).decode()
        capture.path.write_text(json.dumps(record))
        for reader in (recording.load_complete, recording.digest_view):
            with self.assertRaises(ValueError):
                reader(capture.path, expected_requests=1)

    def test_streamed_tool_arguments_are_decoded_once_per_call_after_reassembly(self):
        def call(index, fragment):
            return {"index": index, "function": {"arguments": fragment}}

        def frame(*calls):
            delta = {"tool_calls": calls}
            return b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode() + b"\n\n"

        for tail, expected in (
            (r'61rer fixture"}', ["sensitive_content"]),
            (r'61rer\tfixture"}', ["sensitive_content"]),
            (r'61rer fixture', ["invalid_event"]),
            (r'61r","text":"other"}', ["invalid_event"]),
            (r'61r"}', []),
        ):
            with self.subTest(tail=tail):
                stream = (frame(call(0, r'{"text":"Be\u00'), call(1, '{"city":'))
                          + frame(call(1, r'"\u0050aris"}'), call(0, tail)))
                capture = self.opened()
                send(ASK, capture)
                self.response(capture, stream)
                result = self.read(capture)
                self.assertEqual(result["missing"], expected)
                if expected:
                    self.assertEqual(result["events"], [])
                else:
                    chunks = [e for e in result["events"] if e["event"] == "chunk"]
                    self.assertEqual(b"".join(base64.b64decode(e["body_b64"]) for e in chunks), stream)

    def test_ambiguous_json_cannot_hide_an_earlier_secret(self):
        body = b'{"event":{"api\\u005fkey":"private"},"event":{}}'
        for stream in (False, True):
            capture = self.opened()
            send(ASK if stream else body, capture)
            self.response(capture, b"data: " + body + b"\n\n" if stream else STREAM)
            self.assertEqual(self.read(capture)["events"], [])
        capture = self.opened()
        send(body[:23], capture)
        self.response(capture)
        self.assertEqual(self.read(capture)["events"], [])

    def test_digest_view_keeps_order_without_bodies_or_per_chunk_fingerprints(self):
        capture = self.opened()
        send(ASK, capture)
        for n in (1, 2):
            capture.observe("request", id=n, method="GET", path="/health", body=b"")
        capture.observe("end", id=2, outcome="dropped", response_bytes=0)
        capture.observe("response", id=1, status=204, media_type="text/plain")
        self.response(capture)
        capture.observe("end", id=1, outcome="complete", response_bytes=0)
        self.read(capture, 3)
        original = capture.path.read_bytes()
        empty = hashlib.sha256(b"").hexdigest()
        expected = [
            dict(request_sha256=hashlib.sha256(ASK).hexdigest(), response_sha256=hashlib.sha256(STREAM).hexdigest(), outcome="complete"),
            dict(request_sha256=empty, response_sha256=empty, outcome="complete"),
            dict(request_sha256=empty, response_sha256=None, outcome="dropped")]
        self.assertEqual(recording.digest_view(capture.path, expected_requests=3),
                         dict(evidence_class="simulated", publishable=False, exchanges=expected))
        self.assertEqual(capture.path.read_bytes(), original)
        with self.assertRaises(ValueError):
            recording.digest_view(capture.path, expected_requests=2)

    def test_reader_rechecks_structure_privacy_and_completeness(self):
        capture = self.opened()
        send(ASK, capture)
        self.response(capture)
        record = self.read(capture)
        self.assertEqual(recording.load_complete(capture.path, expected_requests=1), record)
        for key, val in (("missing", ["interrupted"]), ("publishable", True), ("evidence_class", "observed"),
                         ("events", record["events"][:-1]), ("unexpected", "private")):
            capture.path.write_text(json.dumps(dict(record, **{key: val})))
            with self.assertRaises(ValueError):
                recording.digest_view(capture.path, expected_requests=1)
        for body in ("?", base64.b64encode(b"Authorization: Bearer hidden").decode()):
            record["events"][2]["body_b64"] = body
            capture.path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                recording.digest_view(capture.path, expected_requests=1)

    def test_reader_refuses_links_duplicates_and_oversize_before_projection(self):
        capture = self.opened()
        send(ASK, capture)
        self.response(capture)
        self.read(capture)
        link = self.root / "link.json"
        link.symlink_to(capture.path)
        with self.assertRaises(ValueError):
            recording.digest_view(link, expected_requests=1)
        with patch.object(recording, "MAX_BYTES", 512), self.assertRaises(ValueError):
            recording.digest_view(capture.path, expected_requests=1)
        capture.path.write_text('{"publishable":true,' + capture.path.read_text()[1:])
        with self.assertRaises(ValueError):
            recording.digest_view(capture.path, expected_requests=1)

    def test_an_unreadable_store_cannot_reserve_another_session(self):
        with patch.object(recording, "MAX_SESSIONS", 2):
            first = self.opened()
            folder = first.path.parent
            before = set(folder.iterdir())
            with patch.object(os, "scandir", side_effect=PermissionError), self.assertRaises(PermissionError):
                self.opened()
            self.assertEqual(set(folder.iterdir()), before)
            self.opened()  # A readable listing proves one slot is still free.
            with self.assertRaisesRegex(ValueError, "full"):
                self.opened()

    def test_size_and_retention_limits_do_not_overwrite_earlier_records(self):
        with patch.object(recording, "MAX_SESSIONS", 2):
            first = self.opened(limit=512)
            before = send(ASK * 50)
            self.assertEqual(send(ASK * 50, first), before)
            self.assertEqual(self.read(first)["missing"], ["size_limit"])
            self.assertLessEqual(first.path.stat().st_size, 512)
            snapshot = first.path.read_bytes()
            self.opened()
            with self.assertRaisesRegex(ValueError, "full"):
                self.opened()
            self.assertEqual(first.path.read_bytes(), snapshot)
