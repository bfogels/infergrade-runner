"""The retry rule for pinned files, against a server on this machine. No other network and no real pauses."""
import contextlib
import hashlib
import http.server
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

from infergrade import capability_index as index
from infergrade import pinned_download as pinned
from infergrade import public_harness as lane

ROOT = Path(__file__).resolve().parents[3]
URL = "https://example.invalid/pinned"
DATA = b"the pinned file" * 1000
SHA = hashlib.sha256(DATA).hexdigest()


class StandIn(http.server.BaseHTTPRequestHandler):
    """Gives the answers of `script` in turn, and the last one again and again: a status with headers, or `reset` or `short`."""
    script, asked = [], []

    def do_GET(self):
        answer = self.script[min(len(self.asked), len(self.script) - 1)]
        self.asked.append(dict(self.headers))
        if answer == "reset":
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # closing sends a reset
            self.connection.close()
            return
        status, headers, body = (200, {}, DATA) if answer in ("good", "short") else answer
        self.send_response(status)
        for name, value in {"Content-Length": str(len(body)), **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body[:100] if answer == "short" else body)

    def finish(self):
        with contextlib.suppress(OSError, ValueError):
            super().finish()

    def log_message(self, *_args):
        pass


class Case(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.target = self.folder / "file.bin"
        StandIn.script, StandIn.asked = ["good"], []
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
        server.handle_error = lambda *_args: None
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.address = "http://127.0.0.1:%d/" % server.server_address[1]
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        # Only https is fetched, so the pinned address is led to the stand-in here.
        self.pauses = []
        environment = {key: value for key, value in os.environ.items() if key != pinned.KEPT_IN}
        for patch in (mock.patch.object(pinned, "_open", lambda url, timeout: direct.open(self.address, timeout=timeout)),
                      mock.patch.object(pinned.time, "sleep", self.pauses.append), mock.patch.object(pinned, "_jitter", return_value=0),
                      mock.patch.dict(os.environ, environment, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)

    def fetch(self, *script, **options):
        StandIn.script, StandIn.asked = list(script), []
        self.pauses.clear()
        pinned.download(URL, self.target, options.pop("sha256", SHA), **(options or {"size": len(DATA)}))

    def nothing_left(self):
        return not list(self.folder.glob("*.partial"))


class RetryTests(Case):
    def test_a_busy_host_is_asked_again_and_the_wait_that_it_names_is_kept(self):
        for script, pauses in ((["good"], []),
                               ([(429, {"Retry-After": "7"}, b"busy"), "good"], [7]),
                               ([(429, {"Retry-After": "1"}, b"busy"), "good"], [4]),
                               ([(429, {}, b"busy"), "good"], [4]),
                               ([(500, {}, b"oops"), "good"], [4]),
                               ([(503, {}, b""), (502, {}, b""), "good"], [4, 8]),
                               (["reset", "good"], [4]),
                               (["short", "good"], [4])):
            with self.subTest(script=script):
                self.fetch(*script)
                self.assertEqual((self.target.read_bytes(), self.pauses, len(StandIn.asked)), (DATA, pauses, len(script)))
                self.assertTrue(self.nothing_left())
                self.target.unlink()

    def test_what_stays_so_is_asked_once(self):
        self.target.write_bytes(b"earlier")
        for status, headers in ((400, {}), (401, {}), (403, {}), (404, {}), (404, {"Retry-After": "1"}), (410, {}), (501, {}), (429, {"Retry-After": "3600"}), (429, {"Retry-After": "soon"})):
            with self.subTest(status=status, headers=headers), self.assertRaises(urllib.error.HTTPError) as refused:
                self.fetch((status, headers, b"no"), "good")
            self.assertEqual((refused.exception.code, len(StandIn.asked), self.pauses), (status, 1, []))
        self.assertEqual((self.target.read_bytes(), self.nothing_left()), (b"earlier", True))

    def test_the_tries_are_bounded(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.fetch((503, {}, b""))
        self.assertEqual((len(StandIn.asked), self.pauses), (5, [4, 8, 16, 32]))
        with self.assertRaises(ConnectionResetError):
            self.fetch("short")
        self.assertEqual((len(StandIn.asked), self.target.exists(), self.nothing_left()), (5, False, True))

    def test_another_file_is_refused_once_and_never_taken(self):
        other = DATA[:-1] + b"?"
        for body in (other, DATA + b"more", DATA[:-1], b""):
            with self.subTest(length=len(body)), self.assertRaises(pinned.NotThePinnedFile):
                self.fetch((200, {}, body), "good")
            self.assertEqual((len(StandIn.asked), self.pauses, self.target.exists(), self.nothing_left()), (1, [], False, True))
        with self.assertRaises(pinned.NotThePinnedFile):  # a busy host first, and then a wrong file: one retry, and the refusal stands
            self.fetch((503, {}, b""), (200, {}, other), "good")
        self.assertEqual(len(StandIn.asked), 2)
        with self.assertRaises(pinned.NotThePinnedFile):
            self.fetch("good", most=len(DATA) - 1)
        self.fetch("good", most=len(DATA))
        self.assertEqual(self.target.read_bytes(), DATA)
        with self.assertRaisesRegex(ValueError, "size or a bound"):
            pinned.download(URL, self.target, SHA)

    def test_pauses_spread_and_are_never_shorter_than_asked(self):
        busy = urllib.error.HTTPError(URL, 429, "busy", {"Retry-After": "20"}, io.BytesIO())
        mock.patch.stopall()
        waits = {pinned.wait_after(busy, 4) for _ in range(50)}
        self.assertGreater(len(waits), 1)
        self.assertTrue(all(20 <= wait <= 25 for wait in waits))
        self.assertIsNone(pinned.wait_after(urllib.error.HTTPError(URL, 429, "busy", {"Retry-After": "200"}, io.BytesIO()), 4))
        self.assertGreaterEqual(pinned.wait_after(urllib.error.HTTPError(URL, 429, "busy", {"Retry-After": "200"}, io.BytesIO()), 4, 300), 200)

    def test_only_https_without_a_login_also_after_a_redirect_and_no_token_is_sent(self):
        for url in ("http://example.invalid/x", "https://user:word@example.invalid/x", "file:///etc/hosts"):
            with self.subTest(url), self.assertRaisesRegex(ValueError, "https"):
                pinned.download(url, self.target, SHA, 1)
        handler, asked = pinned._HttpsOnly(), urllib.request.Request(URL)
        with self.assertRaisesRegex(ValueError, "https"):
            handler.redirect_request(asked, None, 302, "Found", {}, "http://example.invalid/x")
        self.assertEqual(handler.redirect_request(asked, None, 302, "Found", {}, "https://example.invalid/y").full_url, "https://example.invalid/y")
        mock.patch.stopall()
        sent = []

        class Opener:
            def open(self, request, timeout):
                sent.append(dict(request.header_items()))
                return io.BytesIO(DATA)

        with mock.patch.dict(os.environ, {"INFERGRADE_HUB_TOKEN": "secret", "HF_TOKEN": "secret"}), mock.patch.object(urllib.request, "build_opener", lambda *_handlers: Opener()):
            pinned.download(URL, self.target, SHA, len(DATA))
        self.assertEqual(sent, [{"User-agent": "infergrade-pinned-download/1"}])

    def test_the_command_line(self):
        said = io.StringIO()
        words = [URL, "--sha256", SHA, "--most-bytes", "20000", "--output", str(self.target)]
        self.assertEqual((pinned.main(words), self.target.read_bytes()), (0, DATA))
        with contextlib.redirect_stderr(said):
            self.assertEqual(pinned.main([*words[:2], "0" * 64, *words[3:]]), 1)
        self.assertIn("is not the pinned file", said.getvalue())


class KeptTests(Case):
    def setUp(self):
        super().setUp()
        self.kept = self.folder / "kept"
        os.environ[pinned.KEPT_IN] = str(self.kept)  # restored with the rest of the environment

    def test_a_kept_file_saves_the_fetch_and_is_checked_before_it_is_used(self):
        self.fetch("good")
        self.assertEqual([path.name for path in self.kept.iterdir()], [SHA])
        self.fetch((404, {}, b""))
        self.assertEqual((StandIn.asked, self.target.read_bytes()), ([], DATA))
        (self.kept / SHA).write_bytes(b"x" * len(DATA))  # same size, other bytes: passed over, fetched and mended
        self.fetch("good")
        self.assertEqual((len(StandIn.asked), self.target.read_bytes(), (self.kept / SHA).read_bytes()), (1, DATA, DATA))
        with self.assertRaises(pinned.NotThePinnedFile):  # the size of the pin holds for a kept file too
            self.fetch("good", size=len(DATA) - 1)

    def test_what_is_not_the_file_is_never_kept_and_neither_is_a_large_one(self):
        with self.assertRaises(pinned.NotThePinnedFile):
            self.fetch((200, {}, b"other"))
        with mock.patch.object(pinned, "LARGEST_KEPT", 10):
            self.fetch("good")
        self.assertFalse(self.kept.exists())
        self.kept.write_bytes(b"no folder")  # keeping fails, and the fetch does not
        self.fetch("good")
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_the_benchmark_lane_uses_the_same_folder(self):
        asked = []

        def urlopen(url, timeout):
            asked.append(url)
            return io.BytesIO(DATA)

        with mock.patch.object(lane.urllib.request, "urlopen", urlopen):
            self.assertEqual(lane._download(URL, SHA, len(DATA)), DATA)
            self.assertEqual(lane._download(URL, SHA, len(DATA)), DATA)
            self.assertEqual((len(asked), [path.name for path in self.kept.iterdir()]), (1, [SHA]))
            with self.assertRaisesRegex(lane.HarnessError, "not the pinned file"):
                lane._download(URL, "0" * 64, len(DATA))
            with self.assertRaisesRegex(lane.HarnessError, "not the pinned file"):
                lane._download(URL, SHA, len(DATA) - 1)
        self.assertEqual([path.name for path in self.kept.iterdir()], [SHA])


def script(name):
    folder = str(ROOT / "scripts")
    if folder not in sys.path:
        sys.path.append(folder)
    spec = importlib.util.spec_from_file_location("pinned_download_test_" + name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CallerTests(Case):
    """Each caller asks a busy host again and takes no other file."""

    def test_the_build_scripts(self):
        evaluators, archives, canary = script("prepare_native_ifeval_bundle"), script("verify_managed_runtime_archives"), script("verify_llama_cpp_model_canary")
        pin = {"url": URL, "sha256": SHA, "size_bytes": len(DATA)}
        model = {"repository": "a/b", "revision": "c", "filename": "d", **pin}
        self.assertIs(evaluators.pinned_download, pinned)
        ways = {"evaluators": (lambda: evaluators.fetch(pin, self.folder), self.folder / SHA), "archives": (lambda: archives.fetch(pin, self.folder), self.folder / SHA),
                "canary": (lambda: canary.download_model(self.target, model), self.target)}
        for name, (way, there) in ways.items():
            with self.subTest(name):
                StandIn.script, StandIn.asked = [(429, {"Retry-After": "9"}, b""), "reset", "good"], []
                self.pauses.clear()
                way()
                self.assertEqual((there.read_bytes(), len(StandIn.asked), self.pauses), (DATA, 3, [9, 8]))
                there.unlink()
                StandIn.script, StandIn.asked = [(200, {}, b"x" * len(DATA)), "good"], []
                with contextlib.nullcontext() if name == "archives" else self.assertRaises(ValueError):
                    way()
                self.assertEqual((there.exists(), len(StandIn.asked)), (False, 1))
        self.assertEqual(archives.check({"archive": pin}, self.folder / SHA), ["archive does not match its pinned SHA-256 and size"])

    def test_the_prompts_of_ifeval_are_read_from_the_repository(self):
        evaluators = script("prepare_native_ifeval_bundle")
        dataset = json.loads(evaluators.MANIFEST.read_text(encoding="utf-8"))["dataset"]
        StandIn.script = [(404, {}, b"")]
        there = evaluators.fetch(dataset, self.folder)
        self.assertEqual((there, StandIn.asked), (ROOT / "third_party/ifeval_prompts/input_data.jsonl", []))
        self.assertEqual(pinned.sha256_of(there), dataset["sha256"])
        damaged = self.folder / "damaged"
        damaged.write_bytes(b"x")
        with mock.patch.dict(evaluators.VENDORED, {dataset["sha256"]: damaged}), self.assertRaises(urllib.error.HTTPError):
            evaluators.fetch(dataset, self.folder)

    def test_the_index_asks_a_busy_host_again_and_one_without_the_file_once(self):
        def fetch(*answers):
            asked, answers = [], list(answers)

            def urlopen(request, timeout):
                asked.append(request)
                answer = answers.pop(0)
                if isinstance(answer, BaseException):
                    raise answer
                return answer

            self.pauses.clear()
            with mock.patch.object(index.urllib.request, "urlopen", urlopen):
                try:
                    index.fetch(URL, self.target, SHA, len(DATA), lambda line: None)
                except index.IndexError_ as error:
                    return str(error), len(asked), list(self.pauses)
            return None, len(asked), list(self.pauses)

        def refused(code, **headers):
            return urllib.error.HTTPError(URL, code, "no", {key.replace("_", "-"): value for key, value in headers.items()}, io.BytesIO())

        class Whole(io.BytesIO):
            status, headers = 200, {}

        for code in (401, 403, 404):
            words, asked, pauses = fetch(refused(code))
            self.assertIn("HTTP Error %d" % code, words)
            self.assertEqual((asked, pauses), (1, []))
        self.assertEqual(fetch(refused(429, Retry_After="600"))[1:], (1, []))
        self.assertEqual(fetch(refused(429, Retry_After="200"), refused(500), OSError("no route"), Whole(DATA)), (None, 4, [200, 10, 15]))
        self.assertEqual(self.target.read_bytes(), DATA)


class WorkflowTests(unittest.TestCase):
    """What CI keeps between runs. The workflows are read here and not run."""

    def jobs(self):
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            text = path.read_text(encoding="utf-8")
            body = text.partition("\njobs:\n")[2]
            for job in re.split(r"(?m)^(?=  [a-z0-9-]+:$)", body)[1:]:
                yield path.name, job

    def test_each_job_that_packages_the_scorers_restores_the_pinned_files_first(self):
        packages = re.compile(r"prepare_native_ifeval_bundle\.py|npm run build:|prepare-sidecar\.mjs|build_desktop_runner\.sh --with|package_headless_runner\.py|smoke_managed_native_runtime\.py --cli|public-benchmark prepare")
        found = set()
        for name, job in self.jobs():
            used = packages.search(job)
            if not used or name == "scicode-container.yml":  # nearly all of what SciCode fetches is one file above the size that is kept
                continue
            with self.subTest(workflow=name, job=job.split(":", 1)[0].strip()):
                self.assertIn("\n      INFERGRADE_PINNED_DOWNLOADS_DIR: ~/.cache/infergrade/pinned-downloads\n", job[:used.start()])
                self.assertIn("path: ~/.cache/infergrade/pinned-downloads", job[:used.start()])
                found.add(name)
        self.assertEqual(found, {"ci.yml", "desktop-platform-smoke.yml", "desktop-runner-release.yml", "managed-native-runtime-smoke.yml", "managed-vllm.yml", "public-harness.yml", "ubuntu22-managed-runtime.yml"})

    def test_a_cache_of_pinned_files_is_keyed_by_the_files_that_hold_the_pins_and_two_sets_never_share_a_key(self):
        contents = {}
        for _name, job in self.jobs():
            for step in re.split(r"(?m)^(?=      - )", job):
                if "path: ~/.cache/infergrade/pinned-downloads" not in step:
                    continue
                key = re.search(r"key: (pinned-[a-z0-9-]+)(?:\$\{\{ runner\.os \}\}-)?\$\{\{ hashFiles\((.+)\) \}\}$", step, re.M)
                self.assertIsNotNone(key, step)
                self.assertNotIn("restore-keys", step)  # an older set would be saved again with every new key
                for pattern in re.findall(r"'([^']+)'", key.group(2)):
                    self.assertTrue(list(ROOT.glob(pattern)), pattern)
                contents.setdefault(key.group(1), set()).add(key.group(2))
        self.assertIn("pinned-packaging-", contents)
        self.assertTrue(all(len(pins) == 1 for pins in contents.values()), contents)

    def test_the_job_that_runs_every_test_keeps_nothing(self):
        # The tests' stand-in files would be kept, and a later test would find them and ask its stand-in server for nothing.
        for name, job in self.jobs():
            if "scripts/test_all.sh" in job:
                self.assertNotIn("INFERGRADE_PINNED_DOWNLOADS_DIR", job, name)

    def test_the_module_needs_the_standard_library_alone(self):
        code = "import sys; sys.path.insert(0, sys.argv[1]); from infergrade import pinned_download; print(sorted(name for name in sys.modules if name.startswith('infergrade')))"
        done = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT / "python/runner-core/src")], capture_output=True, text=True, check=True)
        self.assertEqual(done.stdout.strip(), "['infergrade', 'infergrade.pinned_download', 'infergrade.tls']")


if __name__ == "__main__":
    unittest.main()
