"""Recorder of simultaneous-request waves (infergrade.workload_capacity_recorder).

No model and no real server: a small threaded stdlib HTTP fake of the llama-server endpoints the recorder uses, on a
loopback port, scripted per test. Every timing here comes from that fake and means nothing.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import random
import socket
import stat
import struct
import tempfile
import threading
import unittest
from unittest import mock

from infergrade import workload_capacity as wc
from infergrade import workload_capacity_recorder as rec

SOURCE = Path(rec.__file__)
MARKER = "SECRET-ANSWER-TEXT-123"
NORMAL = {"memory_pressure_level": 1, "memory_free_percent": 60, "swap_used_mib": 0.0, "power_source": "ac"}
LIMITS = {"first_visible_s": 3000.0, "quantile": 1, "max_failed_requests": 0, "max_dispatch_skew_s": 10.0}
COLD = {"context_tokens": 64, "cache": "cold", "concurrency": [1, 2, 4]}
REUSE = {"context_tokens": 64, "cache": "reuse", "shared_prefix_tokens": 48, "concurrency": [1, 2, 4]}


def gguf_bytes(context=4096, pad=b""):
    """A minimal GGUF header: architecture, file type, block count and trained context. Not a model."""
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    def number(key, value):
        return text(key) + struct.pack("<I", 4) + struct.pack("<I", value)

    fields = [text("general.architecture") + struct.pack("<I", 8) + text("llama"), number("general.file_type", 0),
              number("llama.block_count", 2), number("llama.context_length", context)]
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + b"".join(fields) + pad


def plan_doc(series=(COLD, REUSE), output=4, waves=3, deadline=None, **labels):
    doc = {"labels": dict({"machine": "test machine", "backend": "fake", "generation": "fixed 4"}, **labels),
           "limits": dict(LIMITS),
           "plan": {"waves_per_level": waves, "output_tokens": output, "series": [dict(s) for s in series]}}
    if deadline is not None:
        doc["request_deadline_s"] = deadline
    return doc


def common_prefix(a, b):
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


class FakeServer:
    """Scripted stand-in for the endpoints the recorder uses. `act(n, body)` may change the n-th timed request."""

    def __init__(self, slots=2, context=4096, model_path="model.gguf", build="fake-1", trained=4096):
        self.slots, self.context, self.model_path, self.build, self.trained = slots, context, model_path, build, trained
        self.act = lambda n, body: {}
        self.sizes = []        # requests per wave, in order: a wave is held until all of it has arrived
        self.lock = threading.Condition()
        self.free = threading.Semaphore(slots)
        self.held = {i: [] for i in range(slots)}
        self.busy = set()
        self.arrived = 0
        self.open = 0
        self.peak = {}         # wave index -> most timed requests open at once
        self.timed = []        # bodies of timed requests
        self.primes = []       # (timed requests seen so far, slot id)
        self.paths = []
        self.release = threading.Event()  # ends stalled requests at teardown
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                fake.paths.append(self.path)
                self._json(fake.get(self.path))

            def do_POST(self):
                fake.paths.append(self.path)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    self._json({"tokens": [10 + ord(c) % 40 for c in body["content"]]})
                elif body.get("stream"):
                    fake.stream(self, body)
                else:
                    self._json(fake.prime(body))

            def _json(self, payload, status=200):
                raw = json.dumps(payload).encode()
                self.send_response(status if payload is not None else 404)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def event(self, payload):
                self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
                self.wfile.flush()

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        # A client that hung up mid-reply (a cut or failed request) is not news. Left alone, socketserver prints the
        # handler's broken-pipe traceback to stderr, where it races into tests that assert the recorder printed nothing.
        self.httpd.handle_error = lambda request, address: None
        self.port = self.httpd.server_address[1]
        self.endpoint = "http://127.0.0.1:%d" % self.port
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.release.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path):
        if path == "/props":
            return {"total_slots": self.slots, "model_path": self.model_path, "build_info": self.build,
                    "chat_template": MARKER}
        if path == "/slots":
            return [{"id": i, "n_ctx": self.context, "is_processing": False} for i in range(self.slots)]
        if path == "/v1/models":
            return {"data": [{"id": "model", "meta": {"n_ctx_train": self.trained}}]}
        return None

    def prime(self, body):
        slot, prompt = body["id_slot"], body["prompt"]
        with self.lock:
            self.primes.append((len(self.timed), slot))
            reused = common_prefix(self.held[slot], prompt) if body["cache_prompt"] else 0
            reused = min(reused, len(prompt) - 1)  # a fully held prompt has its last token processed again
            self.held[slot] = list(prompt) + [0]
        return {"id_slot": slot, "timings": {"prompt_n": len(prompt) - reused, "cache_n": reused, "predicted_n": 1}}

    def _wave(self, n):
        total = 0
        for index, size in enumerate(self.sizes):
            total += size
            if n <= total:
                return index, total
        return None, n

    def stream(self, handler, body):
        with self.lock:
            self.timed.append(body)
            n = self.arrived = self.arrived + 1
            wave, last = self._wave(n)
            self.open += 1
            self.peak[wave] = max(self.peak.get(wave, 0), self.open)
            self.lock.notify_all()
            self.lock.wait_for(lambda: self.arrived >= last, timeout=5)
        try:
            self._answer(handler, body, self.act(n, body))
        finally:
            with self.lock:
                self.open -= 1

    def _answer(self, handler, body, act):
        mode = act.get("mode", "ok")
        if mode == "drop":
            handler.connection.close()
            return
        with self.free:
            with self.lock:
                slot = max((s for s in self.held if s not in self.busy),
                           key=lambda s: common_prefix(self.held[s], body["prompt"]))
                self.busy.add(slot)
                reused = common_prefix(self.held[slot], body["prompt"]) if body["cache_prompt"] else 0
                self.held[slot] = list(body["prompt"]) + [0] * body["n_predict"]
            try:
                self._events(handler, body, act, mode, reused)
            finally:
                with self.lock:
                    self.busy.discard(slot)

    def _events(self, handler, body, act, mode, reused):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        self.release.wait(0.02)  # every request of the wave has been sent before any reply ends
        handler.event({"content": " \n", "stop": False})
        if mode == "stall":
            self.release.wait(30)
            return
        if mode != "no_text":
            handler.event({"content": MARKER, "stop": False})
        if mode == "cut":
            return
        if mode == "deep":  # one line nested far deeper than a JSON parser will follow
            handler.wfile.write(b"data: " + b"[" * 200000 + b"\n\n")
            handler.wfile.flush()
            return
        if mode == "late":  # the final chunk only after the deadline
            self.release.wait(act["wait"])
        if mode == "error":
            handler.event({"error": {"code": 500, "message": MARKER, "type": "server_error"}})
            return
        timings = {"prompt_n": len(body["prompt"]) - reused, "cache_n": reused, "predicted_n": body["n_predict"]}
        timings.update(act.get("timings", {}))
        handler.event({"content": "", "stop": True, "timings": timings, "prompt": MARKER})


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.model = os.path.join(self.dir, "model.gguf")
        Path(self.model).write_bytes(gguf_bytes())
        self.out = os.path.join(self.dir, "session.json")
        self.samples = []

    def fake(self, **settings):
        fake = FakeServer(**settings)
        self.addCleanup(fake.close)
        return fake

    def sample(self, stage, where):
        self.samples.append((stage, where.get("wave")))
        return dict(NORMAL)

    def record(self, fake, plan, endpoint=None, model=None, sample=None):
        """Run the recorder as the command line does. Returns (exit status, stdout, stderr)."""
        fake.sizes = [level for _ in range(plan["plan"]["waves_per_level"]) for s in plan["plan"]["series"]
                      for level in s["concurrency"]] if isinstance(plan.get("plan"), dict) else []
        path = os.path.join(self.dir, "plan.json")
        Path(path).write_text(json.dumps(plan))
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                print(rec.record(endpoint or fake.endpoint, model or self.model, path, self.out,
                                 sample=sample or self.sample, rng=random.Random(7)))
                code = 0
            except rec.Stop as stop:
                print(stop.reason, file=err)
                code = stop.status
        return code, out.getvalue(), err.getvalue()

    def session(self):
        return json.loads(Path(self.out).read_text())

    def read(self):
        return wc.derive(wc.validate(wc.load(Path(self.out).read_bytes())))

    def statuses(self):
        return {(s["cache"], lv["concurrency"]): lv["status"] for s in self.read()["series"] for lv in s["levels"]}

    def refused(self, result, status, *words):
        code, out, err = result
        self.assertEqual((code, out), (status, ""))
        for word in words:
            self.assertIn(word, err)
        self.assertFalse(os.path.lexists(self.out))
        return err


class HappyPath(Case):
    def test_session_is_accepted_and_every_level_reads_as_recorded(self):
        fake = self.fake(slots=2, context=4096)
        code, out, err = self.record(fake, plan_doc())
        self.assertEqual((code, err), (0, ""))
        session = self.session()
        wc.validate(wc.load(Path(self.out).read_bytes()))
        self.assertIs(session["synthetic"], False)
        raw = Path(self.model).read_bytes()
        self.assertEqual(session["model"], {"label": "model.gguf", "sha256": hashlib.sha256(raw).hexdigest(),
                                            "size_bytes": len(raw)})
        self.assertEqual(session["conditions"], {
            "machine": "test machine", "runtime": "llama-server fake-1", "backend": "fake", "generation": "fixed 4",
            "server_slots": 2, "observed_context_per_sequence_tokens": 4096})
        self.assertEqual(session["limits"], LIMITS)
        self.assertEqual(session["plan"], plan_doc()["plan"])
        order = [(w["cache"], w["concurrency"]) for w in session["waves"]]
        self.assertEqual(order, [(c, n) for c in ("cold", "reuse") for n in (1, 2, 4)] * 3)
        for number, wave in enumerate(session["waves"], 1):
            self.assertEqual((wave["wave"], wave["send_at_s"], len(wave["requests"])), (number, 0.0, wave["concurrency"]))
            self.assertEqual((wave["served_sha256"], wave["runtime"]),
                             (session["model"]["sha256"], "llama-server fake-1"))
        self.assertEqual(set(self.statuses().values()), {"pass"})
        self.assertIn("Recorded 18 waves (42 requests)", out)
        self.assertIn("were not verified", out)

    def test_the_file_is_new_and_private(self):
        fake = self.fake()
        self.assertEqual(self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1]),)))[0], 0)
        self.assertEqual(stat.S_IMODE(os.stat(self.out).st_mode), 0o600)
        before = Path(self.out).read_bytes()
        seen = len(fake.paths)
        code, out, err = self.record(fake, plan_doc())
        self.assertEqual((code, out), (2, ""))
        self.assertIn("already exists", err)
        self.assertEqual(Path(self.out).read_bytes(), before)
        self.assertEqual(len(fake.paths), seen)  # refused before the server was contacted

    def test_every_request_presents_the_exact_planned_tokens(self):
        fake = self.fake()
        self.assertEqual(self.record(fake, plan_doc(output=5))[0], 0)
        pool = {10 + ord(c) % 40 for c in rec.WORDS}
        for body in fake.timed:
            self.assertEqual((len(body["prompt"]), body["n_predict"], body["ignore_eos"], body["stream"]),
                             (64, 5, True, True))
            self.assertLessEqual(set(body["prompt"]), pool)
            self.assertNotIn("id_slot", body)
        cold = [tuple(b["prompt"]) for b in fake.timed if not b["cache_prompt"]]
        self.assertEqual((len(cold), len(set(cold))), (21, 21))
        reuse = [b["prompt"] for b in fake.timed if b["cache_prompt"]]
        self.assertEqual(len({tuple(p[:48]) for p in reuse}), 1)
        self.assertEqual(len({tuple(p) for p in reuse}), 21)

    def test_a_wave_is_dispatched_together(self):
        fake = self.fake(slots=2)
        plan = plan_doc(series=(dict(COLD, concurrency=[1, 3, 6]),))
        self.assertEqual(self.record(fake, plan)[0], 0)
        self.assertEqual([fake.peak[i] for i in range(9)], [1, 3, 6] * 3)  # the server saw them open at once
        for level in self.read()["series"][0]["levels"]:
            self.assertEqual(level["peak_in_flight"], {"min": level["concurrency"], "max": level["concurrency"]})
            self.assertLessEqual(level["peak_receiving"]["max"], 2)


class Counts(Case):
    def test_counts_are_copied_not_estimated(self):
        fake = self.fake()
        fake.act = lambda n, body: {"timings": {"prompt_n": 7, "cache_n": 3, "predicted_n": 5}} if n == 2 else {}
        self.assertEqual(self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1, 2]),)))[0], 0)
        odd = [(r["prompt_processed"], r["prompt_reused"], r["output_tokens"])
               for w in self.session()["waves"] for r in w["requests"]]
        self.assertEqual(sorted(set(odd)), [(7, 3, 5), (64, 0, 4)])
        self.assertEqual(odd.count((7, 3, 5)), 1)
        self.assertEqual(self.statuses(), {("cold", 1): "pass", ("cold", 2): "invalid"})

    def test_cold_with_unexpected_reuse_is_recorded_as_reported(self):
        fake = self.fake()
        fake.act = lambda n, body: {"timings": {"prompt_n": 59, "cache_n": 5}} if n == 3 else {}
        code, out, _ = self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1, 2]),)))
        self.assertEqual(code, 0)
        self.assertIn("did not confirm cold, nothing reused in 1 of 9", out)
        self.assertEqual(self.statuses(), {("cold", 1): "pass", ("cold", 2): "unverified"})

    def test_reuse_is_confirmed_by_the_servers_counts_after_priming_every_slot(self):
        fake = self.fake(slots=2)
        self.assertEqual(self.record(fake, plan_doc(series=(dict(REUSE, concurrency=[1, 2, 4]),)))[0], 0)
        waves = self.session()["waves"]
        self.assertEqual({(r["prompt_processed"], r["prompt_reused"]) for w in waves for r in w["requests"]},
                         {(16, 48)})  # also above the slot count, where requests wait for a slot
        self.assertEqual(set(self.statuses().values()), {"pass"})
        starts = [0, 1, 3, 7, 8, 10, 14, 15, 17]  # timed requests sent before each wave
        self.assertEqual(fake.primes, [(seen, slot) for seen in starts for slot in (0, 1)])
        self.assertEqual(sum(len(w["requests"]) for w in waves), 21)  # priming is never part of a wave

    def test_partial_reuse_is_recorded_as_reported(self):
        fake = self.fake()
        fake.act = lambda n, body: {"timings": {"prompt_n": 63, "cache_n": 1}} if n == 2 else {}
        code, out, _ = self.record(fake, plan_doc(series=(dict(REUSE, concurrency=[1, 2]),)))
        self.assertEqual(code, 0)
        self.assertIn("did not confirm reuse of the whole 48-token prefix in 1 of 9", out)
        self.assertEqual(self.statuses(), {("reuse", 1): "pass", ("reuse", 2): "unverified"})

    def test_a_slot_that_cannot_be_primed_stops_the_run(self):
        fake = self.fake()
        fake.prime = lambda body: {"id_slot": 0, "timings": {"prompt_n": 1, "cache_n": 1, "predicted_n": 1}}
        self.refused(self.record(fake, plan_doc(series=(REUSE,))), 1, "could not be primed")
        self.assertEqual(fake.timed, [])


class Outcomes(Case):
    def outcome(self, mode, deadline=None):
        fake = self.fake()
        fake.act = lambda n, body: {"mode": mode} if n == 2 else {}
        plan = plan_doc(series=(dict(COLD, concurrency=[1, 2]),), deadline=deadline)
        self.assertEqual(self.record(fake, plan)[0], 0)
        requests = [r for w in self.session()["waves"] for r in w["requests"]]
        other = [r for r in requests if r["outcome"] != "completed"]
        self.assertEqual((len(requests), len(other)), (9, 1))
        self.assertEqual(set(other[0]), {"id", "dispatch_at_s", "outcome", "end_at_s"})  # no counts, no first text
        self.assertEqual(self.statuses()[("cold", 2)], "fail")
        return other[0]

    def test_timeout(self):
        request = self.outcome("stall", deadline=0.4)
        self.assertEqual(request["outcome"], "timeout")
        self.assertGreaterEqual(request["end_at_s"], 0.4)

    def test_no_visible_text(self):
        self.assertEqual(self.outcome("no_text")["outcome"], "no_visible_text")

    def test_stream_cut_error_event_and_dropped_connection_are_failures(self):
        for mode in ("cut", "error", "drop"):
            with self.subTest(mode=mode):
                self.assertEqual(self.outcome(mode)["outcome"], "failed")
                os.unlink(self.out)

    def test_a_final_chunk_after_the_deadline_is_a_timeout(self):
        fake = self.fake()
        fake.act = lambda n, body: {"mode": "late", "wait": 0.8} if n == 2 else {}
        plan = plan_doc(series=(dict(COLD, concurrency=[1, 2]),), deadline=0.4)
        self.assertEqual(self.record(fake, plan)[0], 0)
        late = [r for w in self.session()["waves"] for r in w["requests"] if r["outcome"] != "completed"]
        self.assertEqual([r["outcome"] for r in late], ["timeout"])
        self.assertGreaterEqual(late[0]["end_at_s"], 0.4)

    def test_a_final_chunk_stamped_after_the_deadline_is_a_timeout_even_when_it_is_read(self):
        lines = [b'data: {"content": "text", "stop": false}\n',
                 b'data: {"content": "", "stop": true, "timings": {"prompt_n": 1, "cache_n": 0, "predicted_n": 1}}\n']

        class Response:
            status = 200

            def readline(self, limit):
                return lines.pop(0)

        class Conn:
            def getresponse(self):
                return Response()

        for final, expected in ((1.0, "completed"), (1.000001, "timeout")):
            with self.subTest(final=final):
                request = rec.TimedRequest.__new__(rec.TimedRequest)
                request.deadline, request.conn = 1.0, Conn()
                saved = list(lines)
                stamps = iter([0.5, final, final + 0.1])
                result = request._read(lambda: next(stamps))
                lines[:] = saved
                self.assertEqual(result["outcome"], expected)
                if expected == "timeout":
                    self.assertEqual(set(result), {"outcome", "end"})
                    self.assertGreaterEqual(result["end"], 1.0)

    def test_a_line_nested_too_deeply_to_parse_is_a_failure_not_a_crash(self):
        self.assertEqual(rec._event(b"data: " + b"[" * 200000), {"error": True})
        self.assertEqual(self.outcome("deep")["outcome"], "failed")

    def test_an_unexpected_error_in_a_request_thread_is_a_failed_request(self):
        fake = self.fake()
        real = rec._event
        seen = []

        def event(line):
            if line.startswith(b"data:"):
                seen.append(line)
                if len(seen) == 1:
                    raise RuntimeError("unexpected")
            return real(line)
        with mock.patch.object(rec, "_event", event):
            code, _, err = self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1]),)))
        self.assertEqual((code, err), (0, ""))
        requests = [w["requests"][0] for w in self.session()["waves"]]
        self.assertEqual([r["outcome"] for r in requests], ["failed", "completed", "completed"])
        self.assertEqual(set(requests[0]), {"id", "dispatch_at_s", "outcome", "end_at_s"})

    def test_a_completion_without_counts_is_not_completed(self):
        fake = self.fake()
        fake.act = lambda n, body: {"timings": {"cache_n": None}} if n == 1 else {}
        self.assertEqual(self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1]),)))[0], 0)
        self.assertEqual([w["requests"][0]["outcome"] for w in self.session()["waves"]],
                         ["failed", "completed", "completed"])


class Refusals(Case):
    def test_non_loopback_endpoint(self):
        fake = self.fake()
        for endpoint in ("http://192.0.2.10:8080", "http://example.com:8080", "https://127.0.0.1:8080",
                         "http://127.0.0.1:8080/v1", "http://user@127.0.0.1:8080"):
            with self.subTest(endpoint=endpoint):
                self.refused(self.record(fake, plan_doc(), endpoint=endpoint), 2, "Refused")
        self.assertIn("not a loopback address",
                      self.refused(self.record(fake, plan_doc(), endpoint="http://192.0.2.10:8080"), 2))
        self.assertEqual((fake.paths, self.samples), ([], []))

    def test_endpoint_forms(self):
        self.assertEqual(rec.parse_endpoint("http://127.0.0.1:8080"), ("127.0.0.1", 8080, ["127.0.0.1"]))
        self.assertEqual(rec.parse_endpoint("http://[::1]:8080"), ("::1", 8080, ["::1"]))
        host, port, addresses = rec.parse_endpoint("http://localhost:8080")
        self.assertEqual((host, port), ("localhost", 8080))
        self.assertTrue(addresses)
        self.assertLessEqual(set(addresses), {"127.0.0.1", "::1"})
        for endpoint in ("http://127.1:8080", "http://2130706433:8080", "http://0x7f.0.0.1:8080",
                         "http://0.0.0.0:8080", "http://[::]:8080", "http://[::ffff:127.0.0.1]:8080",
                         "http://user@127.0.0.1:8080", "http://user:pass@localhost:8080",
                         "http://127.0.0.1@example.com:8080", "http://localhost@192.0.2.10:8080",
                         "http://localhost.example.com:8080", "https://localhost:8080", "https://[::1]:8080",
                         "http://127.0.0.1:8080?x=1", "ftp://127.0.0.1:8080", "127.0.0.1:8080"):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(rec.Stop) as caught:
                    rec.parse_endpoint(endpoint)
                self.assertEqual(caught.exception.status, 2)
                self.assertIn("Refused", caught.exception.reason)

    def test_localhost_resolving_to_another_machine_is_refused(self):
        def lookup(host, *args, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.10", 0))]
        with mock.patch.object(socket, "getaddrinfo", lookup):
            with self.assertRaises(rec.Stop) as caught:
                rec.loopback_addresses("localhost")
        self.assertEqual(caught.exception.status, 2)

    def test_localhost_is_resolved_before_the_run_and_never_again(self):
        fake = self.fake()
        real = socket.getaddrinfo
        names = []

        def lookup(host, *args, **kwargs):
            if host == "localhost":
                names.append(host)
                if len(names) > 2:  # the shared endpoint check and the recorder's own lookup; anything later
                    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.10", 0))]  # is another machine
            return real(host, *args, **kwargs)
        with mock.patch.object(socket, "getaddrinfo", lookup):
            code, _, err = self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1, 2]),)),
                                       endpoint="http://localhost:%d" % fake.port)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(names), 2)
        self.assertEqual(len(fake.timed), 9)

    def test_the_host_header_keeps_the_name_given(self):
        server = rec.Server("localhost", 8080, ["127.0.0.1"])
        conn = server.connection(1.0)
        sent = []
        conn.connect = lambda: None
        conn.send = sent.append
        conn.request("GET", "/props")
        self.assertIn(b"Host: localhost:8080\r\n", sent[0])

    def test_nothing_listening(self):
        fake = self.fake()
        fake.close()
        self.refused(self.record(fake, plan_doc()), 1, "did not answer")

    def test_server_reports_a_different_model(self):
        other = os.path.join(self.dir, "elsewhere")
        os.mkdir(other)
        Path(other, "model.gguf").write_bytes(gguf_bytes(pad=b"other"))
        for settings, words in (({"model_path": "other-model.gguf"}, "different name"),
                                ({"model_path": os.path.join(other, "model.gguf")}, "different file"),
                                ({"trained": 2048}, "different trained context")):
            with self.subTest(settings=settings):
                fake = self.fake(**settings)
                self.refused(self.record(fake, plan_doc()), 1, "Refused", words)
                self.assertEqual(fake.timed, [])
                self.assertNotIn("/completion", fake.paths)

    def test_what_was_compared_is_named(self):
        for path, expected in ((self.model, "file name, same file on disk, trained context"),
                               ("model.gguf", "file name, trained context")):
            with self.subTest(path=path):
                fake = self.fake(model_path=path)
                out = self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1]),)))[1]
                self.assertIn("Compared with the server's report: %s." % expected, out)
                os.unlink(self.out)

    def test_model_file_must_be_gguf(self):
        Path(self.model).write_bytes(b"not a model")
        fake = self.fake()
        self.refused(self.record(fake, plan_doc()), 2, "GGUF")
        self.assertEqual(fake.paths, [])

    def test_plan_exceeding_the_context_one_slot_holds(self):
        fake = self.fake(context=67)  # 64 prompt + 4 reply tokens need 68
        err = self.refused(self.record(fake, plan_doc()), 2, "does not fit this server", "per-sequence context")
        self.assertNotIn("67", err)
        self.assertEqual(fake.timed + fake.primes, [])
        self.assertNotIn("/completion", fake.paths)
        fits = self.fake(context=68)
        self.assertEqual(self.record(fits, plan_doc(series=(dict(COLD, concurrency=[1]),)))[0], 0)
        self.assertEqual(self.session()["conditions"]["observed_context_per_sequence_tokens"], 68)

    def test_invalid_plan_is_refused_by_the_readers_rules_before_anything_runs(self):
        fake = self.fake()
        bad = plan_doc(waves=2)
        self.refused(self.record(fake, bad), 2, "Invalid plan file", "plan.waves_per_level")
        smuggled = plan_doc()
        smuggled["prompt"] = MARKER
        self.assertNotIn(MARKER, self.refused(self.record(fake, smuggled), 2, "unknown field 'prompt'"))
        pathy = plan_doc(machine="/Users/" + MARKER)
        self.assertNotIn(MARKER, self.refused(self.record(fake, pathy), 2, "labels.machine"))
        self.refused(self.record(fake, plan_doc(deadline=0)), 2, "request_deadline_s")
        self.assertEqual((fake.paths, self.samples), ([], []))

    def test_declared_runtime_must_match_the_servers_build(self):
        fake = self.fake()
        self.refused(self.record(fake, plan_doc(runtime="llama-server other")), 1, "different runtime")
        self.assertEqual(fake.timed, [])
        one = plan_doc(series=(dict(COLD, concurrency=[1]),), runtime="llama-server fake-1")
        self.assertEqual(self.record(fake, one)[0], 0)

    def test_reuse_level_above_the_distinct_tokens_available(self):
        fake = self.fake()
        self.refused(self.record(fake, plan_doc(series=(dict(REUSE, concurrency=[1, 200]),))), 2, "distinct")
        self.assertEqual(fake.timed, [])

    def test_server_report_changing_mid_session_writes_nothing(self):
        fake = self.fake()
        real = fake.get

        def get(path):
            reply = real(path)
            if path == "/props" and len(fake.timed) >= 3:
                reply["build_info"] = "fake-2"
            return reply
        fake.get = get
        self.refused(self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1, 2]),))), 1, "report changed")

    def test_server_gone_mid_session_writes_nothing(self):
        fake = self.fake()

        def act(n, body):
            if n == 2:
                threading.Thread(target=fake.close).start()
            return {}
        fake.act = act
        self.refused(self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1, 2]),))), 1, "stopped answering")


class Output(Case):
    def test_an_unusable_output_directory_is_refused_before_anything_is_sent(self):
        blocker = os.path.join(self.dir, "a-file")
        Path(blocker).write_text("x")
        locked = os.path.join(self.dir, "locked")
        os.mkdir(locked, 0o500)
        self.addCleanup(os.chmod, locked, 0o700)
        cases = [(os.path.join(self.dir, "missing", "session.json"), "does not exist"),
                 (os.path.join(blocker, "session.json"), "not a directory")]
        if os.access(locked, os.W_OK):  # a superuser may write anywhere
            os.chmod(locked, 0o700)
        else:
            cases.append((os.path.join(locked, "session.json"), "not writable"))
        fake = self.fake()
        for out, words in cases:
            with self.subTest(words=words):
                self.out = out
                self.refused(self.record(fake, plan_doc()), 2, "Refused", words, "Nothing was recorded")
                self.assertEqual((fake.paths, fake.timed, self.samples), ([], [], []))
        self.assertEqual(sorted(os.listdir(self.dir)), ["a-file", "locked", "model.gguf", "plan.json"])
        self.assertEqual(os.listdir(locked), [])

    def test_a_bare_file_name_is_written_to_the_current_directory(self):
        self.assertIsNone(rec._output_directory_refusal("session.json"))

    def test_a_write_that_fails_part_way_leaves_no_file_and_does_not_block_a_retry(self):
        fake = self.fake()
        plan = plan_doc(series=(dict(COLD, concurrency=[1]),))
        real = os.fdopen
        written = []

        def fdopen(fd, *args, **kwargs):
            handle = real(fd, *args, **kwargs)

            class Full:
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    handle.close()

                def write(self, data):
                    handle.write(data[:5])
                    handle.flush()
                    written.append(os.path.getsize(path))
                    raise OSError(28, "No space left on device")
            return Full()
        path = self.out
        with mock.patch.object(rec.os, "fdopen", fdopen):
            self.refused(self.record(fake, plan), 2, "could not be written", "Nothing was written")
        self.assertEqual(written, [5])  # the partial file did exist
        self.assertEqual(len(fake.timed), 3)  # after a whole session
        self.assertEqual(self.record(fake, plan)[0], 0)  # the same output path can be used again
        wc.validate(wc.load(Path(self.out).read_bytes()))

    def test_write_new_never_removes_a_file_it_did_not_create(self):
        Path(self.out).write_text("mine")
        with self.assertRaises(FileExistsError):
            rec._write_new(self.out, b"other")
        self.assertEqual(Path(self.out).read_text(), "mine")


class AbandonedWave(Case):
    def settled(self, before):
        """The request threads are gone (the fake's own handler threads end a moment after their connections)."""
        until = rec.time.monotonic() + 5
        while threading.active_count() > before and rec.time.monotonic() < until:
            rec.time.sleep(0.01)
        self.assertLessEqual(threading.active_count(), before)

    def abandoned(self, fake, expected, **patches):
        made = []
        real = rec.TimedRequest

        def timed(*args):
            made.append(real(*args))
            return made[-1]
        before = threading.active_count()
        server = rec.Server("127.0.0.1", fake.port)
        with mock.patch.object(rec, "TimedRequest", timed), mock.patch.object(rec, "ABANDON_JOIN_S", 5.0):
            with self.assertRaises(expected):
                rec.run_wave(server, [rec.request_body([11, 12], 1, False)] * 3, 30.0, **patches)
        self.assertEqual(len(made), 3)
        self.assertTrue(all(r.sock is not None for r in made))  # every one had connected
        self.assertEqual([r.conn.sock for r in made], [None] * 3)  # and every connection is closed
        self.assertEqual([r.result for r in made], [{}] * 3)
        self.assertEqual(fake.timed, [])  # nothing was sent
        self.settled(before)

    def test_an_interrupt_during_a_wave_lets_every_request_go(self):
        def clock():
            raise KeyboardInterrupt
        self.abandoned(self.fake(), KeyboardInterrupt, clock=clock)

    def test_a_thread_that_cannot_start_lets_every_request_go(self):
        real, timed = threading.Thread, rec.TimedRequest
        count = []

        class Thread(real):
            def start(self):
                if isinstance(getattr(self._target, "__self__", None), timed):  # not the fake's threads
                    count.append(1)
                    if len(count) == 2:
                        raise RuntimeError("can't start new thread")
                super().start()
        with mock.patch.object(rec.threading, "Thread", Thread):
            self.abandoned(self.fake(), RuntimeError, clock=rec.time.monotonic)

    def test_an_interrupt_after_the_release_cuts_open_requests(self):
        fake = self.fake()
        fake.sizes = [2]
        fake.act = lambda n, body: {"mode": "stall"}
        calls = []

        def clock():
            if threading.current_thread() is threading.main_thread():
                calls.append(1)
                if len(calls) > 1:  # after the release: once both requests are with the server, interrupt
                    with fake.lock:
                        fake.lock.wait_for(lambda: len(fake.timed) == 2, timeout=5)
                    raise KeyboardInterrupt
            return rec.time.monotonic()
        before = threading.active_count()
        server = rec.Server("127.0.0.1", fake.port)
        with self.assertRaises(KeyboardInterrupt):
            rec.run_wave(server, [rec.request_body([11, 12], 1, False)] * 2, 30.0, clock)
        fake.release.set()
        self.assertEqual(len(fake.timed), 2)
        self.settled(before)


class Proxies(Case):
    def test_proxy_settings_are_never_used(self):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        dead = "http://127.0.0.1:%d" % probe.getsockname()[1]
        probe.close()  # nothing listens there: a request sent to the proxy would fail
        names = ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
        fake = self.fake()
        with mock.patch.dict(os.environ, {name: dead for name in names}):
            os.environ.pop("NO_PROXY", None)
            os.environ.pop("no_proxy", None)
            code, out, err = self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1, 2]),)))
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(fake.timed), 9)
        self.assertEqual(set(self.statuses().values()), {"pass"})


class Readiness(Case):
    def pressure_at(self, stage, wave=None, level=2):
        def sample(at, where):
            self.samples.append((at, where.get("wave")))
            return dict(NORMAL, memory_pressure_level=level if (at, where.get("wave")) == (stage, wave) else 1)
        return sample

    def test_pressure_before_hashing_touches_nothing(self):
        fake = self.fake()
        err = self.refused(self.record(fake, plan_doc(), sample=self.pressure_at("before_hashing")), 75, "Deferred")
        self.assertIn("warning memory pressure before hashing", err)
        self.assertEqual((fake.paths, self.samples), ([], [("before_hashing", None)]))

    def test_pressure_before_a_wave_stops_and_writes_nothing(self):
        fake = self.fake()
        sample = self.pressure_at("before_measurement", wave=3, level=4)
        err = self.refused(self.record(fake, plan_doc(series=(COLD,)), sample=sample), 75, "Deferred")
        self.assertIn("critical memory pressure before wave 3", err)
        self.assertEqual(len(fake.timed), 3)  # waves 1 and 2 only; nothing after the deferral
        self.assertEqual(self.samples[-1], ("before_measurement", 3))

    def test_unknown_samples_are_counted_but_do_not_stop(self):
        fake = self.fake()

        def sample(stage, where):
            if where.get("wave") == 2:
                raise OSError("unreadable")
            return {} if where.get("wave") == 3 else dict(NORMAL)
        code, out, _ = self.record(fake, plan_doc(series=(dict(COLD, concurrency=[1]),)), sample=sample)
        self.assertEqual(code, 0)
        self.assertIn("normal at 2 of 4 checks; 2 could not be read or are not monitored", out)


class Privacy(Case):
    def test_no_prompt_or_answer_text_reaches_the_file_or_the_output(self):
        fake = self.fake()
        fake.act = lambda n, body: {"mode": "error"} if n == 2 else {}
        code, out, err = self.record(fake, plan_doc())
        self.assertEqual(code, 0)
        raw = Path(self.out).read_text()
        for text in (raw, out, err):
            self.assertNotIn(MARKER, text)
            self.assertNotIn(rec.WORDS[:20], text)
        session = json.loads(raw)
        self.assertEqual(set(session), {"format", "synthetic", "model", "conditions", "limits", "plan", "waves"})
        allowed = {"id", "dispatch_at_s", "outcome", "end_at_s"} | set(wc.COMPLETED_FIELDS)
        self.assertTrue(all(set(r) <= allowed for w in session["waves"] for r in w["requests"]))
        self.assertNotIn(self.dir, raw + out)  # no paths either

    def test_source_is_ascii_and_starts_no_process(self):
        text = SOURCE.read_text(encoding="utf-8")
        self.assertTrue(text.isascii())
        self.assertNotIn("subprocess", text)
        self.assertNotIn("urllib", text)  # http.client only: it never consults proxy settings


class CommandLine(Case):
    def test_main_reports_refusals_on_stderr_with_the_documented_status(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = rec.main(["--endpoint", "http://192.0.2.10:1", "--model-file", self.model, "--plan",
                             os.path.join(self.dir, "missing.json"), "--out", self.out])
        self.assertEqual((code, out.getvalue()), (2, ""))
        self.assertIn("not a loopback address", err.getvalue())
        self.assertFalse(os.path.lexists(self.out))


if __name__ == "__main__":
    unittest.main()
