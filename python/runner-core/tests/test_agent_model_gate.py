"""The way from a task's container to the model server. A stand-in server answers, and no container is started."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import stat
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import agent_model_gate as gates
from infergrade import public_harness as lane

KEY = "infergrade-0123456789abcdef0123456789abcdef"
ASKED = {"model": "Example-9B", "stream": True, "stream_options": {"include_usage": True}, "store": False, "max_completion_tokens": 512,
         "messages": [{"role": "system", "content": "SECRET system"}, {"role": "user", "content": "SECRET task"}],
         "tools": [{"type": "function", "function": {"name": "bash", "description": "SECRET tool"}}]}
PI = "pi/1.10.0 (linux; node/v22.21.1; x64)"  # what Pi 1.10.0 calls itself, from its public source
USAGE = {"prompt_tokens": 40, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 30}}


def line(part):
    return b"data: " + json.dumps(part).encode() + b"\n\n"


STREAM = [line({"choices": [{"delta": {"content": "SECRET reply"}, "finish_reason": None}]}), line({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
          line({"choices": [], "usage": USAGE}), b"data: [DONE]\n\n"]


class StandIn(ThreadingHTTPServer):
    """A model server that keeps what reached it. `plan` says how it answers."""
    daemon_threads = True
    request_queue_size = 128  # with Python's own 5, a burst of requests loses some of them

    def __init__(self, plan):
        self.plan, self.got, self.writing, self.cut = plan, [], threading.Event(), threading.Event()
        super().__init__(("127.0.0.1", 0), Answer)


class Answer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.got.append((self.path, dict(self.headers), body))
        plan = self.server.plan
        if plan == "dies":
            self.close_connection = True
            return self.connection.shutdown(socket.SHUT_RDWR)
        parts = [json.dumps({"choices": [{"finish_reason": "stop"}], "usage": USAGE}).encode()] if plan == "whole" else [b'{"error": "SECRET"}'] if plan == "error" else [b":\n\n"] if plan == "waits" else STREAM
        self.send_response(500 if plan == "error" else 200)
        self.send_header("Content-Type", "text/event-stream" if parts is STREAM or plan == "waits" else "application/json")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        with contextlib.suppress(OSError):
            if plan == "slow":  # it still reads the prompt
                self.wfile.write(b"3\r\n:\n\n\r\n")
                time.sleep(0.5)
            if plan == "fails late":
                parts = [b":\n\n", b"event: error\n" + line({"error": {"code": 500, "message": "SECRET"}}), b"\ndata: [DONE]\n\n"]
            if plan == "in pieces":  # each piece arrives on its own
                for part in (b":\n\n", STREAM[0][:9], STREAM[0][9:]):
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
                    time.sleep(0.2)
            for part in parts[:1] if plan in ("breaks", "endless") else parts:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
            if plan == "breaks":
                self.close_connection = True
                return self.connection.shutdown(socket.SHUT_RDWR)
            while plan in ("endless", "waits"):
                self.server.writing.set()
                self.wfile.write(b"3\r\n: \n\r\n")
                time.sleep(0.02)
            if plan == "lingers":
                self.server.writing.wait(10)
            self.wfile.write(b"0\r\n\r\n")
        if plan in ("endless", "waits"):
            self.server.cut.set()


class NoUnixSocketsTests(unittest.TestCase):
    """Windows: Python has no socketserver.UnixStreamServer there. Every command loads this module, so it must load, and only the gate refuses."""

    CODE = ("import socketserver, sys\n"
            "del socketserver.UnixStreamServer\n"
            "from infergrade import agent_model_gate as gates, public_harness as lane\n"
            "assert not gates.UNIX_SOCKETS\n"
            "try:\n"
            "    gates.ModelGate('http://127.0.0.1:1/v1', 'Example-9B', 'infergrade-' + 'a' * 32).__enter__()\n"
            "except lane.HarnessError as error:\n"
            "    print('refused:', error)\n"
            "from infergrade import cli\n"
            "sys.argv = ['infergrade', '--version']\n"
            "cli.main()\n")

    def test_without_unix_sockets_every_command_still_starts_and_the_gate_refuses(self):
        import subprocess
        import sys
        from pathlib import Path
        found = subprocess.run([sys.executable, "-c", self.CODE], capture_output=True, text=True, timeout=120,
                               env={**__import__("os").environ, "PYTHONPATH": str(Path(gates.__file__).resolve().parents[1])})
        self.assertEqual(found.returncode, 0, found.stderr)
        self.assertIn("refused: " + gates.NO_UNIX_SOCKETS, found.stdout)
        self.assertRegex(found.stdout.strip().splitlines()[-1], r"\d+\.\d+\.\d+")


class GateTests(unittest.TestCase):
    @contextlib.contextmanager
    def way(self, plan="stream", **options):
        with StandIn(plan) as server, tempfile.TemporaryDirectory() as folder:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            thread.start()
            log = Path(folder) / "gate.jsonl"
            try:
                with gates.ModelGate("http://127.0.0.1:%d/v1" % server.server_port, "Example-9B", KEY, log=log, **options) as gate:
                    yield gate, server
                    for text in (json.dumps(gate.summary()), log.read_text() if log.exists() else ""):
                        self.assertNotIn("SECRET", text)
                        self.assertNotIn(KEY, text)
            finally:
                server.shutdown()

    def connect(self, gate):
        client = socket.socket(socket.AF_UNIX)
        self.addCleanup(client.close)
        client.settimeout(10)
        client.connect(str(gate.folder / "model.sock"))
        return client

    def request(self, body=None, method="POST", path=gates.PATH, key=KEY, **headers):
        body = json.dumps(ASKED).encode() if body is None else body
        found = {"Host": "x", "Content-Length": str(len(body)), "Authorization": "Bearer " + key, "User-Agent": PI, "X-Stainless-Runtime-Version": "v22.21.1", **headers}
        return ("%s %s HTTP/1.1\r\n" % (method, path)).encode() + b"".join(b"%s: %s\r\n" % (name.encode(), value.encode()) for name, value in found.items() if value is not None) + b"\r\n" + body

    def ask(self, gate, *args, **options):
        """The status and the raw rest of the answer, read to its end."""
        client, raw, deadline = self.connect(gate), b"", time.monotonic() + 20
        client.sendall(self.request(*args, **options))
        with contextlib.suppress(ConnectionResetError):
            while True:
                self.assertLess(time.monotonic(), deadline, "a reply without an end")
                part = client.recv(65536)
                if not part:
                    break
                raw += part
        head, _, rest = raw.partition(b"\r\n\r\n")
        return (int(head.split()[1]) if head else None), rest

    def settled(self, gate, count=1):
        """The gate notes a request just after its last byte."""
        deadline = time.monotonic() + 10
        while len(gate.entries) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        return gate.summary()

    def test_a_chat_completion_passes_unchanged_and_is_counted(self):
        with self.way() as (gate, server):
            body = json.dumps(ASKED, indent=3).encode()  # not the gate's own way to write it
            status, rest = self.ask(gate, body)
            self.assertEqual((status, server.got[0][0], server.got[0][2]), (200, gates.PATH, body))
            self.assertEqual(rest, b"".join(b"%x\r\n%s\r\n" % (len(part), part) for part in STREAM) + b"0\r\n\r\n")
            self.assertNotIn("Authorization", server.got[0][1], "the try's key ends here")
            found = self.settled(gate)
            self.assertEqual((found["requests"], found["answered"], found["input_tokens"], found["output_tokens"], found["cached_tokens"]), (1, 1, 40, 7, 30))
            self.assertEqual((found["sampler_sent"], found["reply_limit_sent"], found["reasoning_effort_sent"], found["other_fields_sent"]), ([{}], [512], [None], []))
            self.assertEqual(found["client"], [{"node": "v22.21.1", "program": "pi/1.10.0"}], "the platform in brackets is left out")
            self.assertEqual((len(found["system_sha256"]), len(found["tools_sha256"]), found["gate_fault"]), (1, 1, False))

    def test_only_one_kind_of_request_reaches_the_server(self):
        other = {**ASKED, "model": "Another"}
        cases = (({"path": "/v1/models", "method": "GET"}, 404), ({"path": "/props"}, 404), ({"path": "/slots", "method": "GET"}, 404), ({"path": "/lora-adapters"}, 404),
                 ({"path": gates.PATH + "?x=1"}, 404), ({"path": "/v1/../props"}, 404), ({"path": "http://169.254.169.254/latest"}, 404), ({"path": "/v1/chat/completions/control"}, 404),
                 ({"method": "PUT"}, 404), ({"method": "DELETE"}, 404), ({"key": KEY[:-1]}, 401), ({"key": ""}, 401), ({"Authorization": None}, 401), ({"Authorization": KEY}, 401),
                 ({"body": json.dumps(other).encode()}, 404), ({"body": b"{"}, 400), ({"body": b"[]"}, 400), ({"body": b'{"model": "Example-9B"}'}, 400),
                 ({"Transfer-Encoding": "chunked"}, 411), ({"Content-Encoding": "gzip"}, 411), ({"Content-Length": None}, 411), ({"Content-Length": "-1"}, 411), ({"Content-Length": str(gates.MAX_REQUEST + 1)}, 413))
        with self.way() as (gate, server):
            for number, (change, status) in enumerate(cases, 1):
                with self.subTest(change=change):
                    self.assertEqual(self.ask(gate, **change)[0], status)
                    self.assertEqual(self.settled(gate, number)["refused"], number)
            number = len(cases)
            for raw in (b"CONNECT 10.0.0.1:80 HTTP/1.1\r\n\r\n", b"PROPFIND / HTTP/1.1\r\n\r\n", b"GET / HTTP/9.9\r\n\r\n", b"GET / SECRET\r\n\r\n", b"GET /" + b"x" * 70000 + b" HTTP/1.1\r\n\r\n", b"GET / HTTP/1.1\r\n" + b"a: b\r\n" * 200 + b"\r\n"):
                with self.subTest(raw=raw[:20]):  # refused by Python's own server class, and counted all the same
                    client, number = self.connect(gate), number + 1
                    client.sendall(raw)
                    answer = client.recv(65536)
                    self.assertNotIn(b"SECRET", answer)
                    self.assertNotIn(b"PROPFIND", answer)
                    self.assertEqual(self.settled(gate, number)["refused"], number)
            self.assertEqual(server.got, [])
            self.assertEqual(gate.summary()["requests"], 0)
            self.assertIsNone(gate.started, "a refused request doesn't start the task's time")

    def test_the_gate_only_leads_to_this_machine(self):
        for base in ("http://10.0.0.1:80/v1", "https://127.0.0.1:80/v1", "http://127.0.0.1/v1", "http://127.0.0.1:80/", "http://a@127.0.0.1:80/v1", "http://127.0.0.1:80/v1?x", "http://example.com:80/v1"):
            with self.subTest(base=base), self.assertRaises(lane.HarnessError):
                gates.ModelGate(base, "m", KEY)
        with self.assertRaisesRegex(lane.HarnessError, "blank a common word"):
            gates.ModelGate("http://127.0.0.1:80/v1", "m", "none")

    def test_its_socket_is_for_this_user_only_and_goes_away(self):
        with self.way() as (gate, _server):
            folder = gate.folder
            self.assertEqual((stat.S_IMODE(os.stat(folder).st_mode), stat.S_IMODE(os.stat(folder / "model.sock").st_mode)), (0o700, 0o600))
            self.assertEqual(self.ask(gate, b"", method="GET", path=gates.READY, key="")[0], 200)
            self.assertEqual(gate.entries, [], "a health check is no request")
        self.assertFalse(folder.exists())

    def test_an_answer_that_is_not_whole_never_looks_like_one(self):
        for plan, end, whole in (("whole", "answered", True), ("error", "server_error", True), ("dies", "server_lost", False), ("breaks", "server_lost", False)):
            with self.subTest(plan=plan), self.way(plan) as (gate, _server):
                status, rest = self.ask(gate)
                found = self.settled(gate)
                self.assertEqual((found["requests"], found[end], found["answered"]), (1, 1, int(end == "answered")))
                self.assertEqual(rest.endswith(b"0\r\n\r\n"), whole and plan != "dies")
                self.assertEqual(status, {"error": 500, "dies": 502}.get(plan, 200))
                self.assertEqual((found["output_tokens"], found["output_tokens_at_least"], found["requests_without_output_count"]), (7, 7, 0) if plan == "whole" else (None, 0, 1))

    def test_a_server_that_is_gone(self):
        with self.way() as (gate, server):
            server.server_close()
            server.shutdown()
            self.assertEqual(self.ask(gate)[0], 502)
            found = self.settled(gate)
            self.assertEqual((found["server_lost"], found["reached_the_server"], found["output_tokens"]), (1, 0, 0), "nothing was asked, so nothing was spent")

    def test_a_runner_with_more_than_a_thousand_open_files_still_hands_replies_over(self):
        try:
            import resource
        except ImportError:
            self.skipTest("this system has no such limit")
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard != resource.RLIM_INFINITY and hard < 1500:
            self.skipTest("this user may not open that many files")
        if soft != resource.RLIM_INFINITY and soft < 1500:
            resource.setrlimit(resource.RLIMIT_NOFILE, (1500, hard))
            self.addCleanup(resource.setrlimit, resource.RLIMIT_NOFILE, (soft, hard))
        with open(os.devnull, "rb") as nothing:
            for _ in range(1100):
                self.addCleanup(os.close, os.dup(nothing.fileno()))
        with self.way("slow") as (gate, _server):  # slow enough for the gate to look whether the agent is still there
            self.assertEqual(self.ask(gate)[0], 200)
            self.assertEqual((self.settled(gate)["answered"], gate.summary()["left_by_the_agent"]), (1, 0))

    def test_an_agent_that_leaves_stops_the_servers_reply(self):
        with self.way("endless") as (gate, server):
            client = self.connect(gate)
            client.sendall(self.request())
            self.assertTrue(server.writing.wait(10))
            client.close()
            self.assertTrue(server.cut.wait(10), "the server went on writing")
            self.assertEqual(self.settled(gate)["left_by_the_agent"], 1)

    def test_nothing_passes_after_the_deadline(self):
        with self.way("endless", seconds=0.5) as (gate, server):
            started = time.monotonic()
            status, rest = self.ask(gate)
            self.assertLess(time.monotonic() - started, 5)
            self.assertEqual((status, rest.endswith(b"0\r\n\r\n")), (200, False))
            self.assertTrue(server.cut.wait(10), "the server went on writing")
            self.assertEqual(self.ask(gate)[0], 503)
            self.assertEqual(self.ask(gate, b"", method="GET", path=gates.READY)[0], 503)
            found = self.settled(gate, 2)
            self.assertEqual((found["cut_at_the_deadline"], found["refused_after_the_deadline"], found["closed_because"], len(server.got)), (1, 1, "deadline", 1))

    def test_closing_it_by_hand_cuts_what_is_on_its_way(self):
        with self.way("endless") as (gate, server):
            client = self.connect(gate)
            client.sendall(self.request())
            self.assertTrue(server.writing.wait(10))
            gate.close_route("the_agent_ended")
            self.assertTrue(server.cut.wait(10))
            self.assertEqual((self.settled(gate)["cut_at_the_deadline"], gate.summary()["closed_because"]), (1, "the_agent_ended"))

    def test_idle_connections_keep_nobody_out(self):
        """Any program in the task's container can open one. Each would hold an open file of Runner's."""
        with self.way() as (gate, _server):
            idle = [self.connect(gate) for _ in range(gates.WAITING + 40)]
            self.assertEqual(self.ask(gate)[0], 200)
            self.assertLessEqual(len(gate._server.waiting), gates.WAITING)
            found = self.settled(gate)
            self.assertEqual((found["answered"], found["connections_closed_for_room"], found["gate_fault"]), (1, 41, False))
            self.assertEqual(idle[0].recv(1), b"", "the oldest one went first")

    def test_requests_on_their_way_have_a_limit_too(self):
        with self.way("endless") as (gate, server):
            for _ in range(gates.AT_ONCE):
                self.connect(gate).sendall(self.request())
            deadline = time.monotonic() + 10
            while gate.underway < gates.AT_ONCE and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(gate.underway, gates.AT_ONCE)
            self.assertEqual(self.ask(gate)[0], 429)
            self.assertEqual((gate.summary()["refused"], gate.summary()["replies_not_finished"]), (1, gates.AT_ONCE), "one on its way counts as well")
        self.assertEqual((len(gate.entries), gate.underway, gate.summary()["replies_not_finished"], gate.summary()["gate_fault"]), (gates.AT_ONCE + 1, 0, gates.AT_ONCE, False), "all are written down before the gate is gone")

    def test_an_agent_is_seen_also_with_many_open_files(self):
        """select() cannot look at a file with a number above 1,023."""
        with self.way() as (gate, _server), mock.patch.object(gates.select, "select", side_effect=ValueError("filedescriptor out of range in select()")):
            self.assertEqual(self.ask(gate)[0], 200)
            self.assertEqual(self.settled(gate)["answered"], 1)

    def test_a_sign_of_life_is_no_part_of_a_reply(self):
        """llama-server sends an empty comment line every 30 seconds while it reads the prompt."""
        with self.way("slow") as (gate, _server):
            self.ask(gate)
            found = self.settled(gate)
            self.assertGreaterEqual(found["longest_wait_seconds"], 0.5)
            self.assertEqual((found["replies_begun"], found["answered"]), (1, 1))
        with self.way("waits", seconds=0.3) as (gate, _server):
            self.ask(gate)
            found = self.settled(gate)
            self.assertEqual((found["replies_begun"], found["cut_at_the_deadline"], found["replies_not_finished"], found["last_reply_at"] is None), (0, 1, 1, False))
        for parts, began in (((b":\n\n", b": x\n"), False), ((b":\n\nda",), True), ((b'data: {"cho',), True), ((b"\r\n",), False)):
            reading = gates.Reading("text/event-stream")
            for part in parts:
                reading.see(part)
            self.assertIs(reading.began(), began, parts)

    def test_an_error_inside_a_stream_is_no_word_of_the_model(self):
        """The status went out with the first empty comment line, so a server that fails later can only say so in the stream."""
        failed, word = line({"error": {"code": 500, "message": "SECRET"}}), line({"choices": [{"delta": {"content": "SECRET"}}]})
        for parts, began in (((b":\n\n", failed), False), ((failed[:9], failed[9:]), False), ((word, failed), True), ((line({"error": None, "choices": [{"delta": {}}]}),), True),
                             ((b'data: {"error": {"co',), True), ((b'data: "error"\n',), True)):
            with self.subTest(parts=parts):  # a line that was cut can have been anything, so it counts as begun
                reading = gates.Reading("text/event-stream")
                for part in parts:
                    reading.see(part)
                self.assertIs(reading.began(), began)
        stop, done, counts = line({"choices": [{"finish_reason": "stop"}]}), b"data: [DONE]\n\n", line({"choices": [], "usage": USAGE})
        # WD-315: a reply with an error in it is never whole, and every word of the model in it still counts as one.
        for parts, whole, began in (((failed, done), False, False), ((failed, word, done), False, True), ((failed, stop, done), False, True), ((word, stop, failed, done), False, True), ((word, stop, done, failed), False, True),
                                    ((word, failed, done), False, True), ((word, stop, counts, done), True, True), ((done,), True, True), ((line({"error": {"code": 1}, "choices": [{"delta": {}}]}), done), False, True)):
            with self.subTest(parts=parts):
                reading = gates.Reading("text/event-stream")
                reading.see(b"".join(parts))
                self.assertEqual((reading.whole(), reading.began()), (whole, began))
        found = gates.summarize([self.entry(status=200), self.entry(status=200, end="server_lost", error_inside=True, output_tokens=7)])
        self.assertEqual((found["output_tokens"], found["output_tokens_at_least"], found["replies_not_finished"]), (None, 12, 1), "a count beside an error is no total")
        with self.way("fails late") as (gate, _server):
            self.ask(gate)
            found = self.settled(gate)
        self.assertEqual((found["replies_begun"], found["answered"], found["server_lost"], found["replies_not_finished"]), (0, 0, 1, 1), "what it wrote before the error can have been paid for")
        with self.way() as (gate, _server), mock.patch.dict(globals(), {"STREAM": [failed, counts, done]}):
            self.ask(gate)
            found = self.settled(gate)
        self.assertEqual((gate.entries[0]["error_inside"], found["output_tokens"], found["output_tokens_at_least"]), (True, None, 7), "a count came with it, and is no total")

    def test_a_handover_that_was_cut_counts_with_its_time(self):
        """The agent reads late, so the gate waits in the middle of a part. Then the tests begin."""
        big = [STREAM[0]] + [line({"choices": [{"delta": {"content": "x" * 60000}, "finish_reason": None}]})] * 60
        with mock.patch(__name__ + ".STREAM", big), self.way() as (gate, _server):
            client = self.connect(gate)
            client.sendall(self.request())
            deadline, before = time.monotonic() + 10, None
            while (before is None or before != gate.last_reply_at) and time.monotonic() < deadline:  # until nothing moves any more
                before = gate.last_reply_at
                time.sleep(0.3)
            self.assertIsNotNone(before)
            tests_began = time.time()
            gate.close_route("the_agent_ended")
            self.settled(gate)
            self.assertGreater(gate.last_reply_at, tests_began)

    def test_a_folder_name_that_is_too_long_is_found_before_a_run(self):
        self.assertIsNone(gates.path_problem())
        room = (103 if gates.sys.platform == "darwin" else 107) - len("/ig-gate-12345678/model.sock")
        for length, fine in ((room, True), (room + 1, False)):
            with tempfile.TemporaryDirectory(dir="/tmp") as folder:
                name = os.path.join(os.path.realpath(folder), "x" * length)[:length]
                os.makedirs(name)
                with self.subTest(length=length), mock.patch.object(tempfile, "tempdir", name):
                    self.assertEqual(gates.path_problem() is None, fine)
                    with contextlib.ExitStack() as stack:
                        gate = gates.ModelGate("http://127.0.0.1:1/v1", "m", KEY)
                        if fine:
                            stack.enter_context(gate)
                        else:
                            self.assertRaises(OSError, gate.__enter__)

    def test_what_a_gate_wrote_down_can_be_read_after_a_kill(self):
        with self.way("breaks") as (gate, _server), tempfile.TemporaryDirectory() as folder:
            self.ask(gate)
            self.settled(gate)
            kept = Path(folder) / "gate.jsonl"
            self.assertEqual(gates.read(kept), [])
            kept.write_bytes(gate.log.read_bytes() + b'{"end": "answ')
            self.assertEqual(gates.summarize(gates.read(kept))["replies_not_finished"], 1)
            for broken in (b'{"end": "answ\n{}\n', b"[]\n", b'{"end": "x"}\n'):
                kept.write_bytes(broken)
                self.assertRaises(lane.HarnessError, gates.read, kept)

    def entry(self, **change):
        return {"end": "answered", "settings": {}, "other_fields": [], "system_sha256": None, "tools_sha256": None, "client": {}, "seconds": 2, "output_tokens": 5, **change}

    def test_what_a_cut_reply_cost_is_never_free(self):
        for end in ("cut_at_the_deadline", "server_lost", "left_by_the_agent", "server_error"):
            for count, total, least in ((7, 12, 12), (None, None, 5)):
                found = gates.summarize([self.entry(), self.entry(end=end, output_tokens=count)])
                self.assertEqual((found["output_tokens"], found["output_tokens_at_least"], found["answered"], found[end]), (total, least, 1, 1))
                self.assertEqual((found["seconds"], found["seconds_without_an_answer"]), (4, 2))
        for change, lost in (({"status": 200}, 1), ({}, 1), ({"status": 500}, 0), ({"reached_the_server": False}, 0)):
            self.assertEqual(gates.summarize([self.entry(status=200), self.entry(end="server_lost", **change)])["replies_not_finished"], lost, change)
        self.assertEqual(gates.summarize([self.entry(), {"end": "refused", "why": "x"}])["output_tokens"], 5, "a refused request never reached the server")

    def test_a_list_that_was_cut_says_so(self):
        for number, shown, more in ((20, 20, []), (21, 20, ["sampler_sent"])):
            found = gates.summarize([self.entry(settings={"temperature": step / 30}) for step in range(number)])
            self.assertEqual((len(found["sampler_sent"]), found["more_values_than_shown"]), (shown, more))
        found = gates.summarize([self.entry(settings={"temperature": 0.7}), self.entry(settings={"temperature": 0.7}), self.entry(end="server_lost")])
        self.assertEqual((found["sampler_sent"], found["requests"], found["answered"]), ([{"temperature": 0.7}, {}], 3, 2))

    def test_many_different_requests_do_not_take_quadratic_time(self):
        """A program in the task can send as many as it likes. 17,822 of them once took four seconds for each summary."""
        compared = []

        class Limit(int):
            def __eq__(self, other):
                compared.append(1)
                return int(self) == int(other)
            __hash__ = int.__hash__
        found = gates.summarize([self.entry(settings={"max_completion_tokens": Limit(step)}) for step in range(3000)])
        self.assertEqual((len(found["reply_limit_sent"]), found["requests"], found["more_values_than_shown"]), (20, 3000, ["reply_limit_sent"]))
        self.assertLess(len(compared), 3000 * 25)

    def test_a_flood_closes_the_route_and_loses_no_count(self):
        with mock.patch.object(gates, "MOST_NOTED", 5), self.way("whole") as (gate, server):
            for number in range(1, 9):
                self.ask(gate, key="wrong")
                self.settled(gate, min(number, 5))
            self.assertEqual((self.refused(gate, 8), len(gate.entries), gate.open), (8, 5, True), "refusals alone close nothing, and only some are listed")
            self.assertEqual([self.ask(gate)[0] for _ in range(4)], [200] * 4)
            self.settled(gate, 9)
            self.assertTrue(gate.open)
            self.ask(gate)
            found = self.settled(gate, 10)
            self.assertEqual((found["answered"], found["output_tokens"], found["closed_because"], gate.open), (5, 35, "too_many_requests", False))
            self.assertNotEqual(self.ask(gate)[0], 200)
            self.assertEqual((len(server.got), len(gate.entries)), (5, 10))

    def refused(self, gate, count):
        deadline = time.monotonic() + 10
        while gate.summary()["refused"] < count and time.monotonic() < deadline:
            time.sleep(0.01)
        return gate.summary()["refused"]

    def test_a_request_that_cannot_be_examined_is_refused_and_breaks_nothing(self):
        """Python 3.11 reads deeper nesting than it can write again, so the second step can fail where the first did not."""
        with self.way() as (gate, server):
            for number in range(1, gates.AT_ONCE + 2):
                with mock.patch.object(gates, "facts", side_effect=RecursionError):
                    self.assertEqual(self.ask(gate)[0], 400)
                self.assertEqual(self.settled(gate, number)["refused"], number)
            self.assertEqual((gate.broken, server.got), (False, []))
            self.assertEqual(self.ask(gate)[0], 200, "none of them kept a place")

    def test_large_requests_are_read_one_at_a_time_and_have_a_limit(self):
        """60 MB of brackets took 1.6 GB, and Runner could do nothing else for two seconds."""
        self.assertLessEqual(gates.MAX_REQUEST, 8 << 20)
        self.assertGreater(gates.MAX_REQUEST, 4 * 1024 * 1024, "a context of a million tokens still fits")
        inside, most, real = [], [], gates.facts

        def watched(asked):
            inside.append(1)
            most.append(len(inside))
            time.sleep(0.05)
            inside.pop()
            return real(asked)
        with mock.patch.object(gates, "facts", watched), self.way() as (gate, _server):
            clients = [threading.Thread(target=self.ask, args=(gate,)) for _ in range(6)]
            for client in clients:
                client.start()
            for client in clients:
                client.join(20)
            self.settled(gate, 6)
        self.assertEqual((len(most), max(most)), (6, 1))

    def test_no_text_is_kept_of_a_request(self):
        """Not even a short word in a field that is written down: nobody knows who put it there."""
        found = gates.facts({**ASKED, "temperature": 0.2, "top_p": "SECRET", "seed": 10**40, "user": "SECRET", "reasoning_effort": "SECRET", "tool_choice": {"x": "SECRET"},
                             "chat_template_kwargs": {"x": "SECRET"}, "SECRET": 1, "SECRET\nname": 1})
        self.assertNotIn("SECRET", json.dumps(found))
        self.assertEqual((found["settings"], found["other_fields"], found["unknown_fields"]), (
            {"temperature": 0.2, "top_p": gates.OTHER, "seed": gates.OTHER, "max_completion_tokens": 512, "stream": True, "store": False, "reasoning_effort": gates.OTHER, "tool_choice": gates.OTHER},
            ["chat_template_kwargs", "user"], 2))
        self.assertEqual(gates.facts({**ASKED, "reasoning_effort": "high", "tool_choice": "auto"})["settings"]["reasoning_effort"], "high")
        reading = gates.Reading("text/event-stream")
        reading.see(line({"choices": [{"finish_reason": "SECRET"}]}))
        self.assertEqual(reading.found()["finish_reason"], gates.OTHER)

    def test_what_a_client_says_of_itself_is_only_kept_as_a_version(self):
        with self.way() as (gate, _server):
            self.ask(gate, **{"User-Agent": "SECRET words", "X-Stainless-Runtime-Version": "SECRET"})
            self.assertEqual(self.settled(gate)["client"], [{"node": gates.OTHER, "program": gates.OTHER}])

    def test_nothing_passes_once_harbor_has_gone_on(self):
        """It is asked before each request and each part of a reply, so no poll has to come first."""
        over = []
        with self.way() as (gate, server):
            gate.over = lambda: bool(over)
            self.assertEqual(self.ask(gate)[0], 200)
            before = gate.last_reply_at
            over.append(1)
            self.assertEqual(self.ask(gate)[0], 503)
            found = self.settled(gate)
            self.assertEqual((found["answered"], found["refused_after_the_deadline"], found["closed_because"], len(server.got), gate.last_reply_at), (1, 1, "the_agent_ended", 1, before))
        over = []
        with self.way("lingers") as (gate, server):
            calls = []
            gate.over = lambda: calls.append(1) or len(calls) > 2  # the request and the first part pass, then the tests begin
            self.ask(gate)
            found = self.settled(gate)
            self.assertEqual((found["answered"], found["cut_at_the_deadline"], found["closed_because"]), (0, 1, "the_agent_ended"))
            server.writing.set()

    def test_words_that_were_kept_back_are_no_reply_to_the_agent(self):
        """The server had begun to answer when Harbor went on. The gate handed no word over, only signs of life before."""
        for passed, begun in ((0, 0), (1, 0), (2, 1)):  # nothing, an empty comment line, and half a line of the reply
            with self.subTest(passed=passed), self.way("in pieces") as (gate, _server):
                parts = []
                gate.over = lambda: len(parts) > passed
                real = gates.ModelGate.still_open

                def counted(gate, parts=parts):
                    if gate.entries or gate.underway:
                        parts.append(1)
                    return real(gate)
                with mock.patch.object(gates.ModelGate, "still_open", counted):
                    self.ask(gate)
                    found = self.settled(gate)
                self.assertEqual((found["cut_at_the_deadline"], found["replies_begun"], found["replies_not_finished"]), (1, begun, 1))

    def test_the_longest_reply_that_was_asked_for_is_known(self):
        for settings, others, longest in (({}, [], 0), ({"max_tokens": None}, [], 0), ({"max_tokens": 512}, [], 512), ({"max_tokens": 5, "max_completion_tokens": 60000}, [], 60000),
                                          ({"max_tokens": -1}, [], None), ({"max_tokens": 5.5}, [], None), ({"max_tokens": 512, "n": 1}, [], 512), ({"max_tokens": 512, "n": 2}, [], None), ({}, ["n_predict"], None)):
            with self.subTest(settings=settings, others=others):
                entries = [self.entry(settings={"max_tokens": 7}), self.entry(settings=settings, other_fields=others)]
                self.assertEqual(gates.summarize(entries)["largest_reply_limit_sent"], None if longest is None else max(7, longest))
        with self.way("endless") as (gate, server):  # also of a request that is still on its way
            client = self.connect(gate)
            client.sendall(self.request(json.dumps(dict(ASKED, max_completion_tokens=60000)).encode()))
            self.assertTrue(server.writing.wait(10))
            self.assertEqual((gate.summary()["reached_the_server"], gate.summary()["largest_reply_limit_sent"]), (0, 60000))

    def test_earlier_thinking_that_comes_back_is_counted_and_not_kept(self):
        history = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y", "reasoning_content": "SECRET"}, {"role": "assistant", "content": "z", "reasoning_content": ""}]
        found = gates.facts({**ASKED, "messages": history})
        self.assertEqual((found["earlier_replies"], found["earlier_replies_with_reasoning"]), (2, 1))
        self.assertNotIn("SECRET", json.dumps(found))

    def test_an_agent_that_hangs_up_after_the_end_mark_was_answered(self):
        with self.way("lingers") as (gate, server):
            client, raw = self.connect(gate), b""
            client.sendall(self.request())
            while b"[DONE]" not in raw:
                raw += client.recv(65536)
            client.close()
            found = self.settled(gate)
            self.assertEqual((found["answered"], found["output_tokens"], found["gate_fault"]), (1, 7, False))
            server.writing.set()

    def test_an_agent_that_hangs_up_after_an_error_was_not_answered(self):
        """The end mark comes after an error too."""
        with self.way("lingers") as (gate, server), mock.patch.dict(globals(), {"STREAM": [line({"error": {"code": 500}}), b"data: [DONE]\n\n"]}):
            client, raw = self.connect(gate), b""
            client.sendall(self.request())
            while b"[DONE]" not in raw:
                raw += client.recv(65536)
            client.close()
            found = self.settled(gate)
            self.assertEqual((found["answered"], found["left_by_the_agent"], found["replies_not_finished"]), (0, 1, 1))
            server.writing.set()

    def test_an_agent_that_is_killed_is_no_fault_of_the_gate(self):
        with self.way() as (gate, _server):
            client = self.connect(gate)
            client.sendall(b"POST /v1/chat")
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")
            client.close()
            time.sleep(0.2)
            self.assertFalse(gate.summary()["gate_fault"])


if __name__ == "__main__":
    unittest.main()
