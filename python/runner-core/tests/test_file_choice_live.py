"""Real driver for document-chat timing sessions (infergrade.file_choice_live).

No model and no real server. `record()` is given a fake `Popen`: constructing it starts a small threaded stdlib HTTP
fake of the llama-server endpoints the driver uses, on the loopback port named in the command line, and terminating
it stops that listener. So every turn really starts and stops a listener, and a server left running is visible.
The fake keeps one slot's prompt and reply, so the reuse it reports is the common prefix with what it holds. The
clock is injected and ticks a fixed step per reading: every timing here is a count of clock readings and means
nothing.
"""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import random
import shutil
import socket
import stat
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from infergrade import file_choice
from infergrade import file_choice_live as live
from infergrade import file_choice_recorder as fcr
from infergrade import workload_capacity_recorder as wave
from infergrade.speed_bench import read_gguf_bench_metadata

MARKER = "SECRET-ANSWER-TEXT-123"
NORMAL = {"memory_pressure_level": 1, "memory_free_percent": 60, "swap_used_mib": 0.0, "power_source": "ac"}
ORDERS = [["A", "B"], ["B", "A"], ["B", "A"], ["A", "B"]]
RUNTIME = "llama-server fake-1"


def gguf_bytes(context=4096, pad=b""):
    """A minimal GGUF header: architecture, file type, block count and trained context. Not a model."""
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    def number(key, value):
        return text(key) + struct.pack("<I", 4) + struct.pack("<I", value)

    fields = [text("general.architecture") + struct.pack("<I", 8) + text("llama"), number("general.file_type", 0),
              number("llama.block_count", 2), number("llama.context_length", context)]
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + b"".join(fields) + pad


def common_prefix(a, b):
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def option(command, flag):
    """The value that follows `flag` on a command line."""
    return command[command.index(flag) + 1]


def listening(port):
    try:
        socket.create_connection(("127.0.0.1", port), 2.0).close()
        return True
    except OSError:
        return False


class TickClock:
    """Injected monotonic clock: every reading is one fixed step later than the last."""

    def __init__(self, tick=0.01):
        self.now, self.tick = 0.0, tick

    def __call__(self):
        self.now += self.tick
        return self.now


class FakeLlama:
    """Stand-in for one llama-server with one slot, on a given loopback port. `act(n, body)` may change the n-th
    completion request it receives."""

    def __init__(self, port, model_path, context, act, slots=1, build="fake-1", trained=4096):
        self.model_path, self.context, self.slots, self.build, self.trained = model_path, context, slots, build, trained
        self.act = act
        self.lock = threading.Lock()
        self.held = []          # the one slot: the last prompt and its reply
        self.requests = []      # completion request bodies, in order
        self.reported = []      # the counts sent in each final chunk
        self.paths = []
        self.release = threading.Event()  # ends stalled requests when the server stops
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
                else:
                    fake.stream(self, body)

            def _json(self, payload, status=200):
                raw = json.dumps(payload).encode()
                self.send_response(status if payload is not None else 404)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def event(self, payload):
                self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
                self.wfile.flush()

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.httpd.daemon_threads = True
        self.httpd.handle_error = lambda request, address: None  # a client that hung up is not news
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.005}, daemon=True).start()

    def close(self):
        self.release.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path):
        if path == "/health":
            return {"status": "ok"}
        if path == "/props":
            return {"total_slots": self.slots, "model_path": self.model_path, "build_info": self.build,
                    "chat_template": MARKER}
        if path == "/slots":
            return [{"id": i, "n_ctx": self.context, "is_processing": False} for i in range(self.slots)]
        if path == "/v1/models":
            return {"data": [{"id": "model", "meta": {"n_ctx_train": self.trained}}]}
        return None

    def stream(self, handler, body):
        with self.lock:
            self.requests.append(body)
            n = len(self.requests)
        act = self.act(n, body)
        mode = act.get("mode", "ok")
        if mode == "status":  # refused before anything was processed: the slot keeps what it held
            handler._json({"error": {"code": 500, "message": MARKER}}, 500)
            return
        prompt = body["prompt"]
        with self.lock:
            reused = min(common_prefix(self.held, prompt), len(prompt) - 1) if body["cache_prompt"] else 0
            self.held = list(prompt) + [0] * body["n_predict"]
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.event({"content": " \n", "stop": False})
        if mode == "stall":
            self.release.wait(30)
            return
        if mode != "no_text":
            handler.event({"content": MARKER, "stop": False})
        if mode == "cut":
            return
        if mode == "error":
            handler.event({"error": {"code": 500, "message": MARKER, "type": "server_error"}})
            return
        timings = {"prompt_n": len(prompt) - reused, "cache_n": reused, "predicted_n": body["n_predict"]}
        timings.update(act.get("timings", {}))
        final = {"content": "", "stop": True, "timings": timings, "prompt": MARKER}
        if mode == "no_counts":
            del final["timings"]
        self.reported.append(timings)
        handler.event(final)


class FakeProcess:
    """What `subprocess.Popen` would return for one llama-server: the listener lives exactly as long as it does."""

    def __init__(self, farm, command, kwargs):
        self.farm, self.command, self.kwargs = farm, list(command), kwargs
        self.port = int(option(command, "--port"))
        self.path = option(command, "-m")
        self.model = os.path.basename(self.path)
        self.block = 1 + sum(p.model == self.model for p in farm.started)  # the n-th load of this model
        self.returncode = None
        self.terminated = self.killed = self.waits = 0
        self.server = None
        self.settings = settings = farm.setup(self)
        self.stubborn = settings.get("stubborn", False)       # ignores terminate; only kill stops it
        self.interrupt_wait = settings.get("interrupt_wait", False)
        if "exit" in settings:
            self.returncode = settings["exit"]
        elif not settings.get("silent"):
            self.server = FakeLlama(self.port, settings.get("model_path", self.path),
                                    settings.get("context", int(option(command, "-c"))),
                                    lambda n, body: farm.act(self, n, body), settings.get("slots", 1),
                                    settings.get("build", "fake-1"), settings.get("trained", 4096))
        self.listener = self.server  # kept for inspection after the server is stopped

    def _stop(self, code):
        if self.returncode is None:
            self.returncode = code
        if self.server is not None:
            self.server.close()
            self.server = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated += 1
        if not self.stubborn:
            self._stop(-15)

    def kill(self):
        self.killed += 1
        self._stop(-9)

    def wait(self, timeout=None):
        self.waits += 1
        if self.interrupt_wait:
            self.interrupt_wait = False
            raise KeyboardInterrupt
        if self.returncode is None:
            raise subprocess.TimeoutExpired(self.command, timeout)
        return self.returncode


class Farm:
    """The injected `popen`. `setup(process)` gives one server's settings; `act(process, n, body)` may change the
    n-th completion request that server receives (1 the first question, 2 the follow-up)."""

    def __init__(self):
        self.started = []
        self.refuse = None
        self.setup = lambda process: {}
        self.act = lambda process, n, body: {}

    def popen(self, command, **kwargs):
        if self.refuse is not None:
            raise self.refuse
        process = FakeProcess(self, command, kwargs)
        self.started.append(process)
        return process

    def turn(self, model, block):
        return next(p for p in self.started if (p.model, p.block) == (model, block))


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = os.path.realpath(self.tmp.name)
        self.a = os.path.join(self.dir, "alpha.gguf")
        self.b = os.path.join(self.dir, "beta.gguf")
        Path(self.a).write_bytes(gguf_bytes(pad=b"A" * 64))
        Path(self.b).write_bytes(gguf_bytes(pad=b"B" * 96))
        self.binary = os.path.join(self.dir, "llama-server")
        Path(self.binary).write_bytes(b"not a program; never executed\n")
        self.out = os.path.join(self.dir, "session.json")
        self.farm = Farm()
        self.clock = TickClock()
        self.samples = []
        self.pressure_at = self.interrupt_at = None
        self.raised = False
        self.foreign_ports = set()
        self.addCleanup(self._stop_everything)

    def _stop_everything(self):
        for process in self.farm.started:
            process._stop(-9)

    def sample(self, stage, where):
        here = dict(where, stage=stage)
        self.samples.append(here)
        if self.interrupt_at is not None and all(here.get(k) == v for k, v in self.interrupt_at.items()):
            raise KeyboardInterrupt
        if self.pressure_at is not None and all(here.get(k) == v for k, v in self.pressure_at.items()):
            self.raised = True
        return dict(NORMAL, memory_pressure_level=2 if self.raised else 1)

    def arguments(self, **over):
        args = dict(model_a=self.a, model_b=self.b, out=self.out, machine="test machine", backend="fake",
                    server_path=self.binary, clock=self.clock, sample=self.sample, popen=self.farm.popen,
                    sleep=lambda seconds: None)
        args.update(over)
        return args

    def record(self, **over):
        """Run the recorder as the command line does. Returns (exit status, summary, refusal)."""
        try:
            code, text = live.record(**self.arguments(**over))
            result = (code, text, "")
        except wave.Stop as stop:
            result = (stop.status, "", stop.reason)
        finally:
            self.nothing_left()
        self.nothing_private(result[1] + result[2])
        return result

    def nothing_left(self):
        """Every server this run started has stopped, was told to stop if it was running, and listens no more."""
        for process in self.farm.started:
            self.assertIsNotNone(process.returncode, "a server was left running")
            self.assertIsNone(process.server)
            if process.listener is not None:
                self.assertTrue(process.terminated or process.killed)
            if process.port not in self.foreign_ports:
                self.assertFalse(listening(process.port), "something still listens on the port")

    def nothing_private(self, text):
        """No path, no temporary directory, no prompt or answer text: in what is printed or in what is written."""
        written = Path(self.out).read_text() if os.path.exists(self.out) else ""
        for private in (self.dir, self.tmp.name, self.a, self.b, self.binary, MARKER, "chat_template"):
            self.assertNotIn(private, text)
            self.assertNotIn(private, written)
        self.assertNotIn("prompt", written)
        self.assertNotIn("content", written)

    def session(self):
        return json.loads(Path(self.out).read_text())

    def read(self):
        return file_choice.derive(file_choice.validate(file_choice.load(Path(self.out).read_bytes())))

    def files(self):
        return [(f["role"], f["status"], f.get("reason")) for f in self.session()["files"]]

    def waits(self):
        return {(b["block"], w["file"], w["step"]): w.get("first_visible_s", w.get("withheld"))
                for b in self.session()["blocks"] for w in b["waits"]}

    def refused(self, result, *words):
        """Exit 2, the reason given, nothing started and nothing written."""
        code, text, err = result
        self.assertEqual((code, text), (2, ""))
        for word in words:
            self.assertIn(word, err)
        self.assertTrue(err.startswith("Refused: "), err)
        self.assertNotIn("Refused: Refused", err)
        self.assertEqual(self.farm.started, [])
        return err


class HappyPath(Case):
    def test_a_measured_session_is_written_privately_and_read_by_the_reader(self):
        code, text, err = self.record()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(stat.S_IMODE(os.stat(self.out).st_mode), 0o600)
        session = self.session()
        self.assertIs(session["synthetic"], False)
        self.assertEqual(session["format"], file_choice.FORMAT)
        for entry, path, name in zip(session["files"], (self.a, self.b), ("alpha.gguf", "beta.gguf")):
            raw = Path(path).read_bytes()
            self.assertEqual((entry["label"], entry["sha256"], entry["size_bytes"], entry["status"]),
                             (name, hashlib.sha256(raw).hexdigest(), len(raw), "measured"))
            self.assertFalse(entry["label"].startswith("Synthetic"))
            self.assertEqual(entry["conditions"], {
                "machine": "test machine", "runtime": RUNTIME, "backend": "fake", "context_tokens": 4096,
                "workload": "synthetic document 1196 tokens of random word tokens",
                "generation": "fixed 32 tokens server default sampling",
                "template": "none (token ids on completion endpoint)"})
        self.assertEqual([b["order"] for b in session["blocks"]], ORDERS)
        self.assertEqual([b["block"] for b in session["blocks"]], [1, 2, 3, 4])
        self.assertEqual(len(self.farm.started), 8)
        self.assertEqual([p.model for p in self.farm.started],
                         ["alpha.gguf", "beta.gguf", "beta.gguf", "alpha.gguf", "beta.gguf", "alpha.gguf", "alpha.gguf",
                          "beta.gguf"])
        waits = self.waits()
        self.assertEqual(len(waits), 24)  # per block and model: load, first question, follow-up
        for key, value in waits.items():
            self.assertIs(type(value), float, key)
            self.assertGreater(value, 0, key)
        self.assertEqual({key[2] for key in waits}, {"load", "first_question", "follow_up"})
        for words in ("Measured locally with llama-server (%s)" % RUNTIME, "Servers started: 8.",
                      "file name, same file on disk, trained context", "were not verified",
                      "Blocks kept: 4 of 4, orders AB, BA, BA, AB.",
                      "Models: Model A (alpha.gguf) measured; Model B (beta.gguf) measured.", "Withheld waits: 0.",
                      "memory pressure normal at 25 of 25 checks", "Answer quality unknown",
                      "Read it with: python -m infergrade.file_choice"):
            self.assertIn(words, text)
        self.assertNotIn("Stopped", text)
        # The reader accepts the file as it is and prints a result.
        result = self.read()
        self.assertEqual(result["quality"], "unknown")
        self.assertTrue(result["statement"])
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(file_choice.main([self.out]), 0)
        self.assertIn("Result: ", out.getvalue())
        self.assertNotIn("SYNTHETIC FIXTURE", out.getvalue())

    def test_readiness_is_checked_before_hashing_every_load_and_every_request(self):
        self.assertEqual(self.record()[0], 0)
        self.assertEqual(self.samples[0], {"stage": "before_hashing"})
        per_turn = [s["stage"] for s in self.samples[1:4]]
        self.assertEqual(per_turn, ["before_model_load", "before_measurement", "before_measurement"])
        self.assertEqual(len(self.samples), 1 + 8 * 3)

    def test_the_exact_prompts_and_the_reuse_the_server_reports(self):
        self.assertEqual(self.record()[0], 0)
        pool = {10 + ord(c) % 40 for c in wave.WORDS}
        for process in self.farm.started:
            fake = process.listener
            first, follow = fake.requests
            for body in (first, follow):
                self.assertEqual((body["n_predict"], body["ignore_eos"], body["cache_prompt"], body["stream"]),
                                 (32, True, True, True))
                self.assertLessEqual(set(body["prompt"]), pool)
                self.assertTrue(all(type(token) is int for token in body["prompt"]))
            self.assertEqual((len(first["prompt"]), len(follow["prompt"])), (1200, 1240))
            self.assertEqual(first["prompt"][:1196], follow["prompt"][:1196])
            self.assertNotEqual(first["prompt"][1196], follow["prompt"][1196])
            # What the fake's one slot reported: nothing held for the first question, the document for the follow-up.
            self.assertEqual(fake.reported, [{"prompt_n": 1200, "cache_n": 0, "predicted_n": 32},
                                             {"prompt_n": 44, "cache_n": 1196, "predicted_n": 32}])
            self.assertEqual(fake.paths.count("/completion"), 2)

    def test_every_server_is_started_as_declared_with_a_clean_environment(self):
        noise = {"LLAMA_ARG_CTX_SIZE": "512", "LLAMA_ARG_N_PARALLEL": "4", "GGML_METAL_NDEBUG": "1",
                 "llama_lowercase": "1", "Ggml_Mixed": "1", "INFERGRADE_TEST_KEEP": "kept"}
        with mock.patch.dict(os.environ, noise):
            self.assertIn("PATH", os.environ)
            self.assertEqual(self.record(context_tokens=2048, gpu_layers=7)[0], 0)
        self.assertEqual(len(self.farm.started), 8)
        self.assertEqual(len({p.port for p in self.farm.started}), 1)
        for process in self.farm.started:
            command = process.command
            self.assertEqual(command[0], self.binary)
            self.assertIn(option(command, "-m"), (self.a, self.b))
            self.assertEqual((option(command, "--host"), option(command, "-np"), option(command, "-c"),
                              option(command, "--cache-ram"), option(command, "-ngl")),
                             ("127.0.0.1", "1", "2048", "0", "7"))
            self.assertIn("--slots", command)
            self.assertTrue(1 <= process.port <= 65535)
            env = process.kwargs["env"]
            self.assertFalse([key for key in env if key.upper().startswith(("LLAMA_", "GGML_"))])
            self.assertEqual(env["PATH"], os.environ["PATH"])
            self.assertEqual(env["INFERGRADE_TEST_KEEP"], "kept")
            for stream in ("stdin", "stdout", "stderr"):
                self.assertEqual(process.kwargs[stream], subprocess.DEVNULL)
            self.assertNotIn("shell", process.kwargs)
        self.assertEqual({f["conditions"]["context_tokens"] for f in self.session()["files"]}, {2048})

    def test_labels_are_display_names_only(self):
        code, text, _ = self.record(label_a="Qwen3 4B Q4_K_M", label_b="Qwen3 4B Q8_0")
        self.assertEqual(code, 0)
        self.assertEqual([f["label"] for f in self.session()["files"]], ["Qwen3 4B Q4_K_M", "Qwen3 4B Q8_0"])
        self.assertIn("Model A (Qwen3 4B Q4_K_M) measured; Model B (Qwen3 4B Q8_0) measured", text)
        self.assertNotIn("alpha", text + Path(self.out).read_text())

    def test_a_given_port_is_the_one_used(self):
        port = live.free_loopback_port()
        self.assertEqual(self.record(port=port)[0], 0)
        self.assertEqual({p.port for p in self.farm.started}, {port})

    def test_the_command_line_writes_the_same_session(self):
        real = live.record
        argv = ["--model-a", self.a, "--model-b", self.b, "--out", self.out, "--machine", "test machine",
                "--backend", "fake", "--server-path", self.binary, "--label-a", "First", "--label-b", "Second"]
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(live, "record", lambda *args: real(*args, sample=self.sample, popen=self.farm.popen)), \
                redirect_stdout(out), redirect_stderr(err):
            code = live.main(argv)
        self.nothing_left()
        self.nothing_private(out.getvalue() + err.getvalue())
        self.assertEqual((code, err.getvalue()), (0, ""))
        self.assertIn("Servers started: 8.", out.getvalue())
        file_choice.validate(file_choice.load(Path(self.out).read_bytes()))
        self.assertIs(self.session()["synthetic"], False)
        self.assertEqual([f["label"] for f in self.session()["files"]], ["First", "Second"])


class Refusals(Case):
    """Everything here is refused before a server is started, with exit 2 and no file."""

    def absent(self, result, *words):
        err = self.refused(result, *words)
        self.assertFalse(os.path.lexists(self.out))
        return err

    def test_the_output_file_exists(self):
        Path(self.out).write_text("mine")
        self.refused(self.record(), "already exists")
        self.assertEqual(Path(self.out).read_text(), "mine")
        os.unlink(self.out)
        os.symlink(os.path.join(self.dir, "nowhere"), self.out)  # a dangling link is still not a new file
        self.refused(self.record(), "already exists")
        self.assertTrue(os.path.islink(self.out))

    def test_the_output_directory_is_missing_or_not_a_directory(self):
        self.out = os.path.join(self.dir, "missing", "session.json")
        self.absent(self.record(), "directory does not exist", "Nothing was recorded or written.")
        self.assertFalse(os.path.exists(os.path.dirname(self.out)))
        self.out = os.path.join(self.a, "session.json")
        self.absent(self.record(), "not a directory")

    def test_a_model_that_is_not_gguf_or_cannot_be_read(self):
        other = os.path.join(self.dir, "notes.gguf")
        Path(other).write_bytes(b"not a model at all, only bytes that are long enough to read a header from")
        self.absent(self.record(model_a=other), "model A could not be read as a GGUF model file")
        self.absent(self.record(model_b=other), "model B could not be read as a GGUF model file")
        self.absent(self.record(model_b=os.path.join(self.dir, "absent.gguf")), "model B could not be read")
        self.absent(self.record(model_a=self.dir), "model A could not be read")

    def test_both_models_are_the_same_file(self):
        self.absent(self.record(model_b=self.a), "the same file")
        link = os.path.join(self.dir, "link.gguf")
        os.symlink(self.a, link)
        self.absent(self.record(model_b=link), "the same file")
        hard = os.path.join(self.dir, "hard.gguf")
        os.link(self.a, hard)
        self.absent(self.record(model_b=hard), "the same file")

    def test_both_models_have_the_same_content_under_different_names(self):
        copy = os.path.join(self.dir, "copy.gguf")
        shutil.copyfile(self.a, copy)
        self.absent(self.record(model_b=copy), "the same content")

    def test_a_label_that_claims_to_be_synthetic_or_is_not_a_plain_label(self):
        self.absent(self.record(label_a="Synthetic fake Q4"), "cannot start with 'Synthetic'")
        for label in ("Synthetic", "synthetic q8", "SYNTHETIC-Q8"):
            self.absent(self.record(label_b=label), "cannot start with 'Synthetic'")
        named = os.path.join(self.dir, "Synthetic-q4.gguf")
        Path(named).write_bytes(gguf_bytes(pad=b"S"))
        self.absent(self.record(model_b=named), "cannot start with 'Synthetic'")
        for label in ("", "a/b", "x" * 61, "<b>bold</b>", "line\nbreak"):
            self.absent(self.record(label_a=label), "a model label must be")
        for machine in ("", "a/b", "x" * 65):
            self.absent(self.record(machine=machine), "--machine must be")
        self.absent(self.record(backend="metal\n"), "--backend must be")

    def test_a_context_that_cannot_hold_the_follow_up_and_its_reply(self):
        self.assertEqual(fcr.PLAN["follow_up"]["tokens"] + live.OUTPUT_TOKENS, 1272)
        for context in (1271, 0, -4096, 4096.0, "4096", True, wave.wc.MAX_CONTEXT_TOKENS + 1):
            self.absent(self.record(context_tokens=context), "--context must be an integer from 1272")
        self.assertEqual(self.record(context_tokens=1272)[0], 0)

    def test_the_server_binary_is_not_found(self):
        self.absent(self.record(server_path=os.path.join(self.dir, "absent-server")), "cannot find llama-server")
        self.absent(self.record(server_path=self.dir), "cannot find llama-server")
        with mock.patch.object(live.shutil, "which", return_value=None) as which:
            self.absent(self.record(server_path=None), "cannot find llama-server", "--server-path")
        which.assert_called_once_with("llama-server")

    def test_a_port_outside_the_valid_range(self):
        for port in (0, -1, 65536, 70000, 8080.0, "8080", True):
            self.absent(self.record(port=port), "--port must be an integer from 1 to 65535")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = live.main(["--model-a", self.a, "--model-b", self.b, "--out", self.out, "--machine", "m",
                              "--backend", "b", "--server-path", self.binary, "--port", "70000"])
        self.assertEqual((code, out.getvalue()), (2, ""))
        self.assertIn("--port must be an integer from 1 to 65535", err.getvalue())
        self.assertFalse(os.path.lexists(self.out))

    def test_gpu_layers_must_be_a_plain_count(self):
        for layers in (-1, 1.5, "99", True):
            self.absent(self.record(gpu_layers=layers), "--gpu-layers")

    def test_nothing_is_hashed_for_a_refused_request(self):
        with mock.patch.object(live, "sha256_file", side_effect=AssertionError("hashed")) as hashed:
            self.absent(self.record(label_a="Synthetic x"), "Synthetic")
            self.absent(self.record(port=0), "--port")
            self.absent(self.record(model_b=self.a), "the same file")
        hashed.assert_not_called()
        self.assertEqual(self.samples, [])


class LoadFailures(Case):
    def first_load_fails(self, settings, *words):
        """Model A's first server is wrong: A failed, B never launched, a session with no blocks."""
        self.farm.setup = lambda process: settings
        code, text, err = self.record()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(self.farm.started), 1)
        self.assertEqual(self.files(), [("A", "failed", "load_failed"), ("B", "deferred", "interrupted")])
        self.assertEqual(self.session()["blocks"], [])
        self.assertIs(self.session()["synthetic"], False)
        self.assertIn("Stopped: Model A (alpha.gguf) failed to load in block 1 (", text)
        self.assertIn("Blocks kept: 0 of 4", text)
        for word in words:
            self.assertIn(word, text)
        self.assertEqual(self.farm.started[0].listener.requests if self.farm.started[0].listener else [], [])
        self.assertEqual(self.read()["next_action"], "Rerun Model A (alpha.gguf); it did not complete (load failed).")
        return text

    def test_the_server_process_exits_during_load(self):
        self.first_load_fails({"exit": 3}, "the server exited while loading (status 3)")

    def test_the_server_reports_two_slots(self):
        self.first_load_fails({"slots": 2}, "the server reports 2 slot(s) of 4096 tokens, not 1 of 4096")

    def test_the_server_reports_a_different_context(self):
        self.first_load_fails({"context": 2048}, "the server reports 1 slot(s) of 2048 tokens, not 1 of 4096")

    def test_the_server_reports_a_different_model_file_name(self):
        text = self.first_load_fails({"model_path": "/models/other.gguf"}, "a model file with a different name")
        self.assertNotIn("other.gguf", text)

    def test_the_server_reports_a_different_file_of_the_same_name(self):
        twin = os.path.join(self.dir, "elsewhere")
        os.mkdir(twin)
        Path(twin, "alpha.gguf").write_bytes(gguf_bytes(pad=b"T"))
        self.first_load_fails({"model_path": os.path.join(twin, "alpha.gguf")}, "a different file than")

    def test_the_server_reports_a_different_trained_context(self):
        self.first_load_fails({"trained": 8192}, "a different trained context")

    def test_the_server_never_answers(self):
        self.clock.tick = 100.0  # the load deadline passes after a few readings
        self.first_load_fails({"silent": True}, "the server did not answer within 600 s")

    def test_the_server_cannot_be_started(self):
        self.farm.refuse = PermissionError(13, "denied", self.binary)
        code, text, err = self.record()
        self.assertEqual((code, err, self.farm.started), (0, "", []))
        self.assertEqual(self.files(), [("A", "failed", "load_failed"), ("B", "deferred", "interrupted")])
        self.assertIn("the server could not be started (PermissionError)", text)
        self.assertIn("Servers started: 0.", text)

    def test_a_different_build_for_the_second_model_fails_its_load(self):
        self.farm.setup = lambda process: {"build": "fake-2"} if process.model == "beta.gguf" else {}
        code, text, err = self.record()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(self.farm.started), 2)
        self.assertEqual(self.files(), [("A", "measured", None), ("B", "failed", "load_failed")])
        session = self.session()
        self.assertEqual([b["order"] for b in session["blocks"]], [["A"]])
        self.assertEqual({w["file"] for w in session["blocks"][0]["waits"]}, {"A"})
        self.assertEqual({f["conditions"]["runtime"] for f in session["files"]}, {RUNTIME})
        self.assertIn("Stopped: Model B (beta.gguf) failed to load in block 1 (the server reports a different build "
                      "than the first load did). Nothing more was launched.", text)
        self.assertEqual(self.farm.started[1].listener.requests, [])
        self.assertIsNone(self.read().get("comparison"))

    def test_a_failed_load_after_both_models_had_results_writes_no_session(self):
        self.farm.setup = lambda process: ({"build": "fake-2"} if (process.model, process.block) == ("beta.gguf", 3)
                                           else {})
        code, text, err = self.record()
        self.assertEqual((code, err), (1, ""))
        self.assertFalse(os.path.lexists(self.out))
        self.assertEqual(len(self.farm.started), 5)  # two full blocks, then B first in block 3
        for words in ("Stopped: Model B (beta.gguf) failed to load in block 3 (the server reports a different build",
                      "No session written, no verdict: both models already had results after 2 of 4 blocks",
                      "Next: rerun the whole session after finding why Model B (beta.gguf) failed to load."):
            self.assertIn(words, text)
        self.assertNotIn("Read it with", text)

    def test_a_server_that_exits_in_a_later_block_writes_no_session(self):
        self.farm.setup = lambda process: {"exit": 9} if (process.model, process.block) == ("alpha.gguf", 4) else {}
        code, text, _ = self.record()
        self.assertEqual(code, 1)
        self.assertFalse(os.path.lexists(self.out))
        self.assertEqual(len(self.farm.started), 7)
        self.assertIn("failed to load in block 4 (the server exited while loading (status 9))", text)


class StaleListener(Case):
    """Something else already answers on the port."""

    def foreign(self, port=0, model_path="/models/other.gguf"):
        server = FakeLlama(port, model_path, 4096, lambda n, body: {})
        self.addCleanup(server.close)
        self.foreign_ports.add(server.port)
        return server

    def test_a_listener_already_on_the_port_is_never_measured(self):
        other = self.foreign()
        code, text, err = self.record(port=other.port)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.farm.started, [])  # nothing was started beside it
        self.assertEqual(self.files(), [("A", "failed", "load_failed"), ("B", "deferred", "interrupted")])
        self.assertIn("something else is already listening on the port", text)
        self.assertEqual(other.requests, [])
        self.assertNotIn("/completion", other.paths)
        self.assertTrue(listening(other.port))  # and it was not stopped: it is not this run's process

    def test_a_listener_of_the_same_model_already_on_the_port_is_not_measured_either(self):
        other = self.foreign(model_path=self.a)
        code, text, _ = self.record(port=other.port)
        self.assertEqual((code, self.farm.started, other.requests), (0, [], []))
        self.assertEqual(self.files()[0], ("A", "failed", "load_failed"))

    def driver(self, port):
        models = {"A": {"path": self.a, "gguf": read_gguf_bench_metadata(self.a)}}
        conditions = {"runtime": live.RUNTIME_UNKNOWN}
        return live.LiveDriver(self.binary, models, port, 4096, 99, conditions, self.clock, lambda s: None,
                               self.farm.popen)

    def test_the_verify_step_refuses_a_server_that_names_another_model(self):
        other = self.foreign()
        driver = self.driver(other.port)
        with self.assertRaises(wave.Stop) as caught:
            driver._verify("A")
        self.assertIn("a model file with a different name", caught.exception.reason)
        self.assertEqual(driver.prompts, {})
        self.assertNotIn("/tokenize", other.paths)

    def test_an_answer_after_the_started_process_exited_is_not_this_server(self):
        # The process this turn started is gone, yet the port answers and names the right model.
        def setup(process):
            self.foreign(process.port, model_path=self.a)
            return {"exit": 1}
        self.farm.setup = setup
        code, text, _ = self.record()
        self.assertEqual(code, 0)
        self.assertEqual(self.files()[0], ("A", "failed", "load_failed"))
        self.assertIn("the server exited while loading (status 1)", text)
        self.assertEqual(len(self.farm.started), 1)


class Pressure(Case):
    def test_before_hashing_nothing_is_hashed_started_or_written(self):
        self.pressure_at = {"stage": "before_hashing"}
        with mock.patch.object(live, "sha256_file", side_effect=AssertionError("hashed")) as hashed:
            code, text, err = self.record()
        self.assertEqual((code, err), (75, ""))
        hashed.assert_not_called()
        self.assertEqual(self.farm.started, [])
        self.assertFalse(os.path.lexists(self.out))
        self.assertEqual(text, "Deferred before hashing: memory pressure warning. Nothing was hashed, loaded or "
                               "written.")
        self.assertEqual(len(self.samples), 1)

    def test_before_the_second_models_first_load_the_first_model_stands(self):
        self.pressure_at = {"stage": "before_model_load", "block": 1, "file": "B"}
        code, text, err = self.record()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(self.farm.started), 1)
        self.assertEqual(self.files(), [("A", "measured", None), ("B", "deferred", "memory_pressure")])
        self.assertEqual([b["order"] for b in self.session()["blocks"]], [["A"]])
        self.assertEqual(len(self.waits()), 3)
        self.assertIn("Stopped: memory pressure warning before loading Model B (beta.gguf) in block 1. Nothing more "
                      "was launched.", text)
        self.assertEqual(self.read()["next_action"], "Retry Model B (beta.gguf) after memory pressure subsides.")

    def test_in_block_three_after_both_had_results_no_session_is_written(self):
        self.pressure_at = {"stage": "before_measurement", "block": 3, "file": "B", "step": "first_question"}
        code, text, err = self.record()
        self.assertEqual((code, err), (75, ""))
        self.assertFalse(os.path.lexists(self.out))
        self.assertEqual(len(self.farm.started), 5)
        last = self.farm.started[-1]
        self.assertEqual((last.model, last.listener.requests, last.terminated), ("beta.gguf", [], 1))
        for words in ("Stopped: memory pressure warning before the first question of Model B (beta.gguf) in block 3.",
                      "No session written, no verdict", "Next: rerun the whole session after memory pressure subsides."):
            self.assertIn(words, text)

    def test_nothing_is_launched_after_a_deferral_even_when_pressure_subsides(self):
        def sample(stage, where):
            self.samples.append(dict(where, stage=stage))
            level = 4 if (stage, where.get("block"), where.get("file")) == ("before_model_load", 2, "B") else 1
            return dict(NORMAL, memory_pressure_level=level)
        code, text, _ = self.record(sample=sample)
        self.assertEqual(code, 75)
        self.assertEqual(len(self.farm.started), 2)
        self.assertEqual(self.samples[-1], {"stage": "before_model_load", "block": 2, "file": "B"})
        self.assertIn("memory pressure critical before loading Model B", text)

    def test_unknown_or_unreadable_samples_do_not_stop_the_run(self):
        def sample(stage, where):
            if where.get("block") == 2:
                raise RuntimeError("no sample")
            return {} if where.get("block") == 3 else dict(NORMAL)
        code, text, _ = self.record(sample=sample)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.session()["blocks"]), 4)
        self.assertIn("memory pressure normal at 13 of 25 checks; 12 could not be read or are not monitored", text)


class Stopping(Case):
    """Every server that was started is stopped, whatever happens around it."""

    def test_each_turn_stops_its_server_before_the_next_is_started(self):
        alive = []

        def setup(process):
            alive.append([p for p in self.farm.started if p.returncode is None])
            return {}
        self.farm.setup = setup
        self.assertEqual(self.record()[0], 0)
        self.assertEqual(alive, [[]] * 8)
        self.assertEqual([(p.terminated, p.killed, p.returncode) for p in self.farm.started], [(1, 0, -15)] * 8)

    def test_an_interrupt_between_requests_stops_the_running_server(self):
        self.interrupt_at = {"stage": "before_measurement", "block": 2, "file": "A", "step": "follow_up"}
        with self.assertRaises(KeyboardInterrupt):
            live.record(**self.arguments())
        self.nothing_left()
        self.assertEqual(len(self.farm.started), 4)
        self.assertEqual(self.farm.started[-1].terminated, 1)
        self.assertFalse(os.path.lexists(self.out))

    def test_an_interrupt_while_a_request_is_being_read_stops_the_running_server(self):
        seen = []

        def act(process, n, body):
            if (process.model, process.block, n) == ("beta.gguf", 2, 1):
                seen.append(True)
            return {}
        self.farm.act = act
        ticks = self.clock

        def clock():
            if seen:
                raise KeyboardInterrupt
            return ticks()
        with self.assertRaises(KeyboardInterrupt):
            live.record(**self.arguments(clock=clock))
        self.nothing_left()
        self.assertEqual(len(self.farm.started), 3)
        self.assertEqual(self.farm.started[-1].terminated, 1)
        self.assertFalse(os.path.lexists(self.out))

    def test_an_interrupt_while_waiting_for_a_server_to_stop_does_not_leave_it_running(self):
        self.farm.setup = lambda process: ({"interrupt_wait": True, "stubborn": True}
                                           if (process.model, process.block) == ("beta.gguf", 1) else {})
        with self.assertRaises(KeyboardInterrupt):
            live.record(**self.arguments())
        self.nothing_left()
        stuck = self.farm.started[-1]
        self.assertEqual((len(self.farm.started), stuck.terminated, stuck.returncode), (2, 1, -9))
        self.assertGreaterEqual(stuck.killed, 1)
        self.assertFalse(os.path.lexists(self.out))

    def test_a_server_that_ignores_terminate_is_killed(self):
        self.farm.setup = lambda process: {"stubborn": True} if process.block == 2 else {}
        self.assertEqual(self.record()[0], 0)
        self.assertEqual([(p.terminated, p.killed) for p in self.farm.started if p.block == 2], [(1, 1)] * 2)
        self.assertEqual(len(self.session()["blocks"]), 4)

    def test_a_server_that_already_exited_is_not_signalled(self):
        self.farm.setup = lambda process: {"exit": 1}
        self.assertEqual(self.record()[0], 0)
        gone = self.farm.started[0]
        self.assertEqual((gone.terminated, gone.killed), (0, 0))

    def test_a_refusal_after_hashing_leaves_nothing_behind(self):
        copy = os.path.join(self.dir, "copy.gguf")
        shutil.copyfile(self.a, copy)
        self.assertEqual(self.record(model_b=copy)[0], 2)
        self.assertEqual(self.farm.started, [])

    def test_a_session_the_file_system_refuses_leaves_no_server_and_no_file(self):
        with mock.patch.object(wave, "_write_new", side_effect=OSError(28, "full")):
            code, text, err = self.record()
        self.assertEqual((code, text), (2, ""))
        self.assertIn("could not be created", err)
        self.assertEqual(len(self.farm.started), 8)
        self.assertFalse(os.path.lexists(self.out))


class AdverseStreams(Case):
    """A reply that cannot be trusted is withheld with a reason. It is never a number."""

    SCRIPT = {
        ("alpha.gguf", 1, 1): {"mode": "cut"},                                    # no final chunk
        ("beta.gguf", 1, 2): {"mode": "error"},                                   # an error event
        ("alpha.gguf", 2, 2): {"mode": "status"},                                 # a non-200 reply
        ("beta.gguf", 2, 1): {"timings": {"predicted_n": 31}},                    # not the reply length asked for
        ("alpha.gguf", 3, 2): {"timings": {"prompt_n": 1240, "cache_n": 0}},      # a follow-up that reused nothing
        ("beta.gguf", 3, 1): {"mode": "no_text"},                                 # only whitespace
        ("alpha.gguf", 4, 1): {"mode": "late"},                                   # nothing visible by the deadline
        ("beta.gguf", 4, 2): {"mode": "no_counts"},                               # a final chunk without counts
    }
    EXPECTED = {
        (1, "A", "first_question"): "failed", (1, "B", "follow_up"): "failed", (2, "A", "follow_up"): "failed",
        (2, "B", "first_question"): "count_mismatch", (3, "A", "follow_up"): "count_mismatch",
        (3, "B", "first_question"): "no_visible_text", (4, "A", "first_question"): "timeout",
        (4, "B", "follow_up"): "count_mismatch",
    }

    def act(self, process, n, body):
        act = self.SCRIPT.get((process.model, process.block, n), {})
        if act.get("mode") == "late":
            self.clock.now += fcr.REQUEST_DEADLINE_S + 10
        return act

    def test_each_adverse_reply_is_withheld_and_the_run_goes_on(self):
        self.farm.act = self.act
        code, text, err = self.record()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(self.farm.started), 8)
        self.assertEqual([b["order"] for b in self.session()["blocks"]], ORDERS)
        waits = self.waits()
        self.assertEqual(len(waits), 24)
        for key, value in waits.items():
            if key in self.EXPECTED:
                self.assertEqual(value, self.EXPECTED[key], key)
            else:
                self.assertIs(type(value), float, key)
        for block in self.session()["blocks"]:
            for wait in block["waits"]:
                self.assertEqual(("withheld" in wait, "first_visible_s" in wait),
                                 ((block["block"], wait["file"], wait["step"]) in self.EXPECTED,
                                  (block["block"], wait["file"], wait["step"]) not in self.EXPECTED))
        self.assertIn("Withheld waits: 8.", text)
        self.assertEqual(self.files(), [("A", "measured", None), ("B", "measured", None)])
        result = self.read()
        self.assertEqual({c["status"] for c in result["comparison"].values()}, {"incomplete"})

    def test_reuse_counts_that_do_not_fit_are_withheld(self):
        cases = {1: ({"prompt_n": 1190, "cache_n": 10}, "first_question"),    # a first question that reused
                 2: ({"prompt_n": 43, "cache_n": 1196}, "first_question"),    # counts that do not add up
                 3: ({"prompt_n": 40, "cache_n": 1200}, "follow_up"),         # more reuse than the document
                 4: ({"prompt_n": "44", "cache_n": 1196}, "follow_up")}       # not a count
        self.farm.act = lambda process, n, body: (
            {"timings": cases[process.block][0]}
            if process.model == "alpha.gguf" and fcr.REQUESTS[n - 1] == cases[process.block][1] else {})
        self.assertEqual(self.record()[0], 0)
        waits = self.waits()
        for block, (_, step) in cases.items():
            self.assertEqual(waits[(block, "A", step)], "count_mismatch", block)
        self.assertEqual(sum(isinstance(v, str) for v in waits.values()), 4)

    def driver_with_a_loaded_server(self):
        models = {"A": {"path": self.a, "gguf": read_gguf_bench_metadata(self.a)}}
        driver = live.LiveDriver(self.binary, models, live.free_loopback_port(), 4096, 99,
                                 {"runtime": live.RUNTIME_UNKNOWN}, self.clock, lambda s: None, self.farm.popen)
        self.addCleanup(driver.unload)
        self.assertEqual(list(driver.load("A", 1)), [("ready",)])
        return driver

    def test_a_socket_that_times_out_ends_the_stream_without_a_completion(self):
        self.farm.act = lambda process, n, body: {"mode": "stall"}
        driver = self.driver_with_a_loaded_server()
        connection = driver.server.connection
        driver.server.connection = lambda timeout: connection(0.2)
        events = list(driver.request("A", 1, "first_question"))
        self.assertEqual(events, [("content", " \n")])
        wait = fcr.time_request(self.clock, lambda: driver.request("A", 1, "first_question"), "first_question")
        self.assertEqual(wait, {"step": "first_question", "withheld": "failed"})
        driver.unload()
        self.nothing_left()

    def test_a_server_that_is_gone_ends_the_request_without_a_completion(self):
        driver = self.driver_with_a_loaded_server()
        self.farm.started[0].kill()
        self.assertEqual(list(driver.request("A", 1, "first_question")), [])
        wait = fcr.time_request(self.clock, lambda: driver.request("A", 1, "follow_up"), "follow_up")
        self.assertEqual(wait, {"step": "follow_up", "withheld": "failed"})

    def test_a_malformed_line_ends_the_stream_without_a_completion(self):
        driver = self.driver_with_a_loaded_server()
        with mock.patch.object(FakeLlama, "stream", lambda fake, handler, body: (
                handler.send_response(200), handler.end_headers(),
                handler.wfile.write(b"data: {\"content\": \"x\"}\n\ndata: not json\n\n"))):
            events = list(driver.request("A", 1, "first_question"))
        self.assertEqual(events, [("content", "x"), ("error",)])


class Privacy(Case):
    def test_what_is_printed_and_written_holds_no_path_prompt_or_answer(self):
        # Every `record` call in this file runs the same check; this one states it on its own, for each outcome.
        self.assertEqual(self.record()[0], 0)
        os.unlink(self.out)
        self.farm = Farm()
        self.farm.setup = lambda process: {"model_path": "/secret/place/other.gguf"}
        code, text, _ = self.record()
        self.assertEqual(code, 0)
        for private in ("/secret", "other.gguf", self.dir, MARKER):
            self.assertNotIn(private, text + Path(self.out).read_text())
        keys = set()

        def walk(node):
            if isinstance(node, dict):
                keys.update(node)
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
        walk(self.session())
        self.assertLessEqual(keys, {"format", "synthetic", "files", "blocks", "role", "label", "sha256", "size_bytes",
                                    "status", "reason", "conditions", "machine", "runtime", "backend",
                                    "context_tokens", "workload", "generation", "template", "block", "order", "waits",
                                    "file", "step", "first_visible_s", "withheld"})

    def test_a_failed_start_names_the_error_kind_only(self):
        self.farm.refuse = FileNotFoundError(2, "No such file", self.binary)
        code, text, _ = self.record()
        self.assertEqual(code, 0)
        self.assertIn("(FileNotFoundError)", text)
        self.assertNotIn("No such file", text)


class ScriptedRecorderUnchanged(Case):
    """The scripted recorder still cannot write a measured session, even when handed the real driver."""

    def test_the_plain_recorder_with_the_live_driver_still_writes_a_synthetic_session(self):
        conditions = {"machine": "m", "runtime": live.RUNTIME_UNKNOWN, "backend": "b", "context_tokens": 4096,
                      "workload": live.WORKLOAD, "generation": live.GENERATION, "template": live.TEMPLATE}
        models = {role: {"path": path, "gguf": read_gguf_bench_metadata(path)}
                  for role, path in (("A", self.a), ("B", self.b))}
        driver = live.LiveDriver(self.binary, models, live.free_loopback_port(), 4096, 99, conditions, self.clock,
                                 lambda s: None, self.farm.popen)
        files = {role: {"key": role, "label": "Real looking label " + role,
                        "sha256": hashlib.sha256(role.encode()).hexdigest(), "size_bytes": 1, "conditions": conditions}
                 for role in ("A", "B")}
        session = fcr.Recorder(driver, self.clock, self.sample).run(files)["session"]
        self.nothing_left()
        self.assertIs(session["synthetic"], True)
        self.assertEqual([f["label"] for f in session["files"]],
                         ["Synthetic Real looking label A", "Synthetic Real looking label B"])
        self.assertNotIn("synthetic", fcr.Recorder.__init__.__code__.co_varnames)

    def test_only_the_measured_subclass_states_otherwise(self):
        self.assertTrue(issubclass(live.MeasuredRecorder, fcr.Recorder))
        self.assertEqual(sorted(name for name in vars(live.MeasuredRecorder) if not name.startswith("__")),
                         ["_label", "run"])
        self.assertEqual(live.DOCUMENT_TOKENS, fcr.PLAN["follow_up"]["max_reuse"])


class Prompts(unittest.TestCase):
    def test_the_follow_up_leaves_the_document_at_its_first_token(self):
        for seed in range(50):
            pool = list(range(10, 18))
            prompts = live.build_prompts(pool, random.Random(seed))
            first, follow = prompts["first_question"], prompts["follow_up"]
            self.assertEqual((len(first), len(follow)), (1200, 1240))
            self.assertEqual(common_prefix(first, follow), 1196)
            self.assertLessEqual(set(first) | set(follow), set(pool))

    def test_the_environment_drops_only_llama_and_ggml_variables(self):
        with mock.patch.dict(os.environ, {"LLAMA_X": "1", "ggml_y": "2", "LLAMAFILE": "3", "MY_LLAMA_X": "4"}):
            env = live.tool_environment()
        self.assertNotIn("LLAMA_X", env)
        self.assertNotIn("ggml_y", env)
        self.assertEqual((env["LLAMAFILE"], env["MY_LLAMA_X"]), ("3", "4"))


if __name__ == "__main__":
    unittest.main()
