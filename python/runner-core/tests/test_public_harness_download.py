"""Transient failures during prepare, with no network or real sleeps."""
import hashlib
import http.server
import io
import os
from pathlib import Path
import socket
import ssl
import subprocess
import tarfile
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zipfile

from infergrade import agent_tasks
from infergrade import capability_index as index
from infergrade import public_harness as lane
from infergrade import public_harness_scicode as scicode


def setUpModule():
    environment = mock.patch.dict(os.environ)
    environment.start()
    unittest.addModuleCleanup(environment.stop)
    os.environ.pop(lane.pinned_download.KEPT_IN, None)  # nothing that an earlier fetch kept, on whatever machine this runs


URL = "https://example.invalid/pinned"
PIN = hashlib.sha256(b"data").hexdigest()


def dns_error():
    return urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"))


class DownloadTests(unittest.TestCase):
    def setUp(self):
        connect = mock.patch.object(lane.urllib.request, "urlopen")
        pause = mock.patch.object(lane.time, "sleep")
        self.open, self.pause = connect.start(), pause.start()
        exact = mock.patch.object(lane.pinned_download, "_jitter", return_value=0)
        exact.start()
        self.addCleanup(connect.stop)
        self.addCleanup(pause.stop)
        self.addCleanup(exact.stop)

    def test_temporary_dns_failure_and_reset_then_success(self):
        self.open.side_effect = [dns_error(), ConnectionResetError(), io.BytesIO(b"data")]
        self.assertEqual(lane._download(URL, PIN, 4), b"data")
        self.assertEqual(self.open.call_args_list, [mock.call(URL, timeout=60)] * 3)
        self.assertEqual(self.pause.call_args_list, [mock.call(4), mock.call(8)])

    def test_a_repeated_failure_stops_with_the_last_reason(self):
        error = urllib.error.HTTPError(URL, 503, "busy", {}, io.BytesIO())
        self.open.side_effect = [error, urllib.error.URLError(TimeoutError()), ConnectionResetError(), dns_error(), dns_error()]
        with self.assertRaisesRegex(lane.HarnessError, "Temporary failure"):
            lane._download(URL, PIN, 4)
        self.assertTrue(error.closed)
        self.assertEqual((self.open.call_count, self.pause.call_args_list), (5, [mock.call(pause) for pause in (4, 8, 16, 32)]))

    def test_permanent_or_long_lived_failures_are_not_retried(self):
        for error in (urllib.error.HTTPError(URL, 404, "missing", {}, io.BytesIO()),
                      urllib.error.HTTPError(URL, 429, "busy", {"Retry-After": "120"}, io.BytesIO()),
                      urllib.error.URLError(socket.gaierror(socket.EAI_NONAME, "unknown host")),
                      urllib.error.URLError(ssl.SSLCertVerificationError("bad certificate"))):
            with self.subTest(error=error):
                self.open.reset_mock()
                self.open.side_effect = error
                with self.assertRaises(lane.HarnessError):
                    lane._download(URL, PIN, 4)
                self.open.assert_called_once()
                self.pause.assert_not_called()

    def test_a_read_timeout_closes_the_response_and_an_interrupt_stops_immediately(self):
        response = mock.MagicMock()
        response.__enter__.return_value.read.side_effect = TimeoutError()
        self.open.side_effect = [response, KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            lane._download(URL, PIN, 4)
        response.__enter__.return_value.read.assert_called_once_with(5)
        response.__exit__.assert_called_once()
        self.pause.assert_called_once_with(4)

    def test_retries_still_enforce_the_pin_and_size(self):
        for content in (b"edit", b"data!"):
            with self.subTest(content=content):
                self.open.reset_mock()
                self.open.side_effect = [dns_error(), io.BytesIO(content), io.BytesIO(b"data")]
                with self.assertRaisesRegex(lane.HarnessError, "not the pinned file"):
                    lane._download(URL, PIN, 4)
                self.assertEqual(self.open.call_count, 2)
        self.open.reset_mock()
        with self.assertRaisesRegex(lane.HarnessError, "https"):
            lane._download("http://example.invalid/", PIN, 4)
        self.open.assert_not_called()

    def test_a_short_wait_that_the_server_asks_for_is_kept_and_a_long_or_unreadable_one_ends_it(self):
        def busy(said):
            return urllib.error.HTTPError(URL, 503, "busy", {"Retry-After": said}, io.BytesIO())
        with mock.patch.object(lane.time, "time", return_value=1_700_000_000.0):  # 14 November 2023, 22:13:20 GMT
            for said, waited in (("7", 7), ("0", 4), ("60", 60), ("Tue, 14 Nov 2023 22:13:32 GMT", 12), ("Tue, 14 Nov 2023 22:13:00 GMT", 4)):
                with self.subTest(said):
                    self.pause.reset_mock()
                    self.open.side_effect = [busy(said), io.BytesIO(b"data")]
                    self.assertEqual(lane._download(URL, PIN, 4), b"data")
                    self.pause.assert_called_once_with(waited)
            for said in ("61", "-1", "soon", "", "1e9", "Tue, 14 Nov 2023 23:13:32 GMT"):
                with self.subTest(said):
                    self.pause.reset_mock()
                    self.open.reset_mock()
                    self.open.side_effect = busy(said)
                    with self.assertRaisesRegex(lane.HarnessError, "could not download"):
                        lane._download(URL, PIN, 4)
                    self.open.assert_called_once()
                    self.pause.assert_not_called()

    def test_a_real_server_that_is_busy_is_asked_at_most_five_times_and_the_waits_it_asks_for_are_kept(self):
        class Busy(http.server.BaseHTTPRequestHandler):
            asked, busy_for, status, wait = 0, 0, 503, "5"

            def do_GET(self):
                type(self).asked += 1
                ready = self.asked > self.busy_for
                self.send_response(200 if ready else self.status)
                if not ready and self.wait:
                    self.send_header("Retry-After", self.wait)
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"data" if ready else b"busy")

            def log_message(self, *_args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Busy)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        # The lane takes https only, so the pinned address is led to the stand-in here.
        self.open.side_effect = lambda url, timeout: direct.open("http://127.0.0.1:%d/" % server.server_address[1], timeout=timeout)
        Busy.busy_for = 2
        self.assertEqual(lane._download(URL, PIN, 4), b"data")
        self.assertEqual((Busy.asked, self.pause.call_args_list), (3, [mock.call(5), mock.call(8)]))
        Busy.asked, Busy.busy_for = 0, 9
        with self.assertRaisesRegex(lane.HarnessError, "could not download .*503"):
            lane._download(URL, PIN, 4)
        self.assertEqual(Busy.asked, 5)
        # As GitHub's file server answered: busy, and no word of how long. SciCode's data and the task archive go straight to disk, by the same rule.
        Busy.wait, pin = None, {"url": URL, "sha256": PIN, "size_bytes": 4}
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "data/test.h5"
            ways = {"_download": lambda: lane._download(URL, PIN, 4), "scicode": lambda: scicode._fetch(pin, target)}
            for name, way in ways.items():
                for status in (429, 502, 503, 504):
                    with self.subTest(way=name, status=status):
                        Busy.asked, Busy.busy_for, Busy.status = 0, 4, status
                        self.pause.reset_mock()
                        way()
                        self.assertEqual((Busy.asked, self.pause.call_args_list), (5, [mock.call(pause) for pause in (4, 8, 16, 32)]))
                        if name == "scicode":
                            self.assertEqual(target.read_bytes(), b"data")
                            target.unlink()
                with self.subTest(way=name, status="still busy"):
                    Busy.asked, Busy.busy_for = 0, 9
                    with self.assertRaisesRegex(lane.HarnessError, "could not download .*504"):
                        way()
                    self.assertEqual((Busy.asked, target.exists()), (5, False))
            with self.subTest("the task archive"):
                Busy.asked = 0
                with self.assertRaisesRegex(lane.HarnessError, "could not download .*504"):
                    agent_tasks._fetch_bundle(Path(folder) / "tasks", {"url": URL, "bytes": 4, "sha256": PIN})
                Busy.asked, Busy.busy_for = 0, 1
                with self.assertRaises(tarfile.TarError):  # fetched and checked at the second try: four bytes are no archive
                    agent_tasks._fetch_bundle(Path(folder) / "tasks", {"url": URL, "bytes": 4, "sha256": PIN})
                self.assertEqual(Busy.asked, 2)

    def test_the_pauses_end_when_nobody_waits_for_the_file_any_more(self):
        ended = threading.Event()
        ended.set()
        self.open.side_effect = urllib.error.HTTPError(URL, 503, "busy", {}, io.BytesIO())
        with self.assertRaisesRegex(lane.HarnessError, "could not download"):
            lane._download(URL, PIN, 4, ended)
        self.assertEqual((self.open.call_count, self.pause.call_count), (1, 0))

    def test_a_dataset_that_the_harnesss_own_library_fetches_is_tried_again_where_the_server_was_busy(self):
        def done(code, said=""):
            return subprocess.CompletedProcess([], code, "", said)
        busy = ("huggingface_hub.errors.HfHubHTTPError: 503 Server Error: Service Unavailable for url: x", "httpx.HTTPStatusError: Server error '502 Bad Gateway' for url 'x'",
                "429 Client Error: Too Many Requests for url: x")
        with mock.patch.object(lane, "_verify_dataset"), mock.patch.object(lane.subprocess, "run") as ran:
            ran.side_effect = [*(done(1, said) for said in busy), done(0)]
            lane._fetch_dataset(Path("/home"), "a/b", {"revision": "r", "splits": ["test"]}, {})
            self.assertEqual(self.pause.call_args_list, [mock.call(4), mock.call(8), mock.call(16)])
            # The locked packages, which pip or uv fetches, and Git's copy of the tasks go by the same rule.
            for said in ("error: HTTP status server error (503 Service Unavailable) for url (https://x/a.whl)", "ERROR: HTTP error 503 while getting https://x/a.whl",
                         "(Caused by ResponseError('too many 503 error responses'))", "fatal: unable to access 'https://x/': The requested URL returned error: 503"):
                with self.subTest(said):
                    ran.reset_mock()
                    ran.side_effect = [done(1, said), done(0)]
                    self.assertEqual((lane.run_patiently(["x"]).returncode, ran.call_count), (0, 2))
            for said, tries in (("404 Client Error: Not Found for url: x/503", 1), (busy[0], 5)):
                ran.reset_mock()
                ran.side_effect = lambda *_, **__: done(1, said)  # noqa: B023 - called here and now
                with self.assertRaisesRegex(lane.HarnessError, "could not fetch a/b"):
                    lane._fetch_dataset(Path("/home"), "a/b", {"revision": "r", "splits": ["test"]}, {})
                self.assertEqual(ran.call_count, tries)


class StandIn(http.server.BaseHTTPRequestHandler):
    """Every pinned file, each with its own path as its content. `busy` is how often it first answers 503 for a path that holds that word."""
    busy, asked = {}, []

    @staticmethod
    def content(path):
        if not path.endswith(".zip"):
            return path.encode()
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            archive.writestr(zipfile.ZipInfo(Path(path).stem + "/data.txt"), "words")
        return packed.getvalue()

    def do_GET(self):
        self.asked.append(self.path)
        ready = self.asked.count(self.path) > max([times for word, times in self.busy.items() if word in self.path], default=0)
        body = self.content(self.path) if ready else b"busy"
        self.send_response(200 if ready else 503)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


class PrepareTests(unittest.TestCase):
    """What a preparation fetches, with the real pins' addresses and a stand-in server that has them all."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name).resolve() / "cache"
        StandIn.busy, StandIn.asked, self.datasets, self.builds = {}, [], [], 0
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        pins, pinned = lane.load_pins(), lane.load_panel

        def digest(url):
            content = StandIn.content(url.split("https:/", 1)[1])
            return {"sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content), "max_bytes": len(content)}

        for scorer in pins["scorers"].values():
            scorer["files"] = {rel: digest(scorer["base_url"] + rel) for rel in scorer["files"]}
        for spec in pins["harnesses"].values():
            for item in (*spec.get("files", []), *spec.get("nltk_data", [])):
                item.update(digest(item["url"]))
            for pin in spec.get("datasets", {}).values():
                pin["files"] = {}

        def panel(name):
            found = pinned(name)
            own = found.get("dataset", {})
            if "sha256" in own:
                base = own.get("base_url") or pins["scorers"][found["benchmark"]]["base_url"]
                found["dataset"] = {**own, **digest(base + own["file"])}
            return found

        def built(cache, spec, *_):
            self.builds += 1
            slot = lane._package_root(cache, spec) / "install-x"
            (slot / "venv/bin").mkdir(parents=True, exist_ok=True)
            (slot / "venv/bin/python").touch(mode=0o700)
            lane.write_json_atomic(str(slot / "ready.json"), {"packages": slot.parent.name, "installed_python": lane._interpreter_identity(slot / "venv/bin/python")})
            return slot

        def dataset(home, repository, pin, env):
            self.datasets.append(repository)
            folder = home / "hf/datasets" / repository.replace("/", "___") / "default" / pin["revision"]
            folder.mkdir(parents=True)
            (folder / "test.arrow").touch()

        for target, name, value in (
                (lane, "load_pins", lambda: pins), (lane, "load_panel", panel), (lane, "_package_environment", built), (lane, "_verified_packages", lambda *_: []),
                (lane, "_python_for", lambda *_: "python3"), (lane, "_fetch_dataset", dataset), (lane, "_PAUSES", (0.001,) * 4),
                (lane.urllib.request, "urlopen", lambda url, timeout: direct.open(url.replace("https:/", "http://127.0.0.1:%d" % server.server_address[1]), timeout=timeout)),
                (index.scicode, "prepare", lambda *_: None), (index.sandbox, "kind", lambda: index.sandbox.MACOS)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def prepared(self, panels):
        """Problems, and which places were asked for files."""
        StandIn.asked.clear()
        said = []
        problems = index.prepare(panels, said.append, self.cache)
        words = {"gorilla": "BFCL", "IFBench": "IFBench", "nltk_data": "NLTK", "SuperGPQA": "SuperGPQA", "mrcr": "MRCR", "o200k": "tiktoken", "idavidrein": "GPQA",
                 "livecodebench": "LiveCodeBench"}
        places = {next((name for word, name in words.items() if word in path), path) for path in StandIn.asked}
        return problems, places

    def test_each_tier_fetches_what_it_asks_and_nothing_else(self):
        quick = {"GPQA", "IFBench", "NLTK", "LiveCodeBench"}
        for tier, places, datasets in (("quick", quick, ["TIGER-Lab/MMLU-Pro"]), ("standard", quick | {"MRCR", "tiktoken"}, ["TIGER-Lab/MMLU-Pro"]),
                                       ("full", quick | {"MRCR", "tiktoken"}, ["TIGER-Lab/MMLU-Pro", "BBEH/bbeh"])):
            with self.subTest(tier):
                self.cache, self.datasets = self.cache.with_name(tier), []
                self.assertEqual(self.prepared(index.TIERS[tier]), ({}, places))
                self.assertEqual(self.datasets, datasets)
                self.assertEqual(self.prepared(index.TIERS[tier]), ({}, set()))  # it is all there
        for component, places, datasets in (("tau2_retail", set(), []), ("gpqa_diamond", {"GPQA"}, []), ("mmlu_pro", set(), ["TIGER-Lab/MMLU-Pro"]),
                                            ("livecodebench", {"LiveCodeBench"}, [])):
            with self.subTest(component):
                self.cache, self.datasets = self.cache.with_name(component), []
                self.assertEqual((self.prepared({component: index.TIERS["standard"][component]}), self.datasets), (({}, places), datasets))

    def test_a_server_that_is_busy_twice_is_asked_again_and_one_that_stays_busy_costs_only_the_benchmark_that_needs_it(self):
        bfcl = {name: index.ON_REQUEST[name] for name in ("bfcl_single", "bfcl")}
        StandIn.busy = {"gorilla": 2, "dataset.zip": 2}
        self.assertEqual(self.prepared({**index.TIERS["quick"], **bfcl})[0], {})
        times = {StandIn.asked.count(path) for path in StandIn.asked if "gorilla" in path}
        self.assertEqual(times, {3, 4})  # a file that both kinds of BFCL read is fetched for each, the second time from a server that is ready
        self.cache = self.cache.with_name("stays-busy")
        StandIn.busy = {"gorilla": 10 ** 6}
        problems, places = self.prepared(index.TIERS["quick"])  # BFCL is not asked: nothing is noticed
        self.assertEqual((problems, "BFCL" in places), ({}, False))
        problems, _ = self.prepared({**index.TIERS["quick"], "bfcl": bfcl["bfcl"]})
        self.assertEqual(list(problems), ["bfcl"])
        self.assertRegex(problems["bfcl"], r"could not be prepared: could not download https://raw\.githubusercontent\.com/ShishirPatil/.*: HTTP Error 503: .* \(asked 5 times\)")

    def test_what_was_fetched_stays_when_another_file_cannot_be_had_and_the_tools_are_installed_once(self):
        StandIn.busy = {"multi_turn_miss_func": 10 ** 6}
        with self.assertRaisesRegex(lane.HarnessError, "miss_func.*asked 5 times"):
            lane.prepare(self.cache, name="inspect")
        spec = lane.harness_pins(lane.load_pins(), "inspect")
        home = lane.harness_home(spec, self.cache)
        lane.verify_prepared(home, spec, ("tau2_retail",))  # can be asked, and so can every benchmark whose data is there
        with self.assertRaisesRegex(lane.HarnessError, "a prepared file is missing: scorers/bfcl_multi_turn/.*; run prepare again"):
            lane.verify_prepared(home, spec, ("bfcl_multi_turn",))
        self.assertEqual(list(home.rglob("*.partial")), [])
        there = {path.relative_to(home / "scorers").as_posix() for path in (home / "scorers").rglob("*") if path.is_file()}
        StandIn.busy, StandIn.asked[:] = {}, []
        with lane.file_lock(self.cache / "benchmark.lock"):  # what is missing is added beside a run; nothing that a run may read is replaced
            self.assertEqual(lane.prepare(self.cache, name="inspect"), home)
        everything = {place for place, *_ in lane._data_files(spec, None)}
        self.assertEqual(len(StandIn.asked), len(everything) - len(there))  # only what was missing
        self.assertTrue([path for path in StandIn.asked if "multi_turn_miss_func" in path])
        self.assertEqual((self.builds, sorted(self.datasets)), (1, ["BBEH/bbeh", "TIGER-Lab/MMLU-Pro"]))
        lane.verify_prepared(home, spec)  # the lane's own `prepare` still fetches everything
        # A file that was changed afterwards is no missing one: the home is made again.
        (home / "scorers/bfcl_single_turn/data/BFCL_v4_multiple.json").write_text("other")
        with self.assertRaisesRegex(lane.HarnessError, "was modified"):
            lane.verify_prepared(home, spec, ("bfcl_single_turn",))
        lane.prepare(self.cache, name="inspect", benchmarks=("bfcl_single_turn",))
        lane.verify_prepared(home, spec, ("bfcl_single_turn",))
        self.assertEqual(self.builds, 2)

    def test_the_names_of_data_that_one_benchmark_reads_are_in_the_pins(self):
        pins = lane.load_pins()
        for harness, part in lane._ONLY_FOR:
            spec = pins["harnesses"][harness]
            self.assertIn(part, [*spec.get("datasets", {}), *(item["path"] for item in (*spec.get("nltk_data", []), *spec.get("files", [])))])


class TaskRepositoryTests(unittest.TestCase):
    def test_a_repository_that_could_not_be_fetched_is_not_taken_for_the_tasks_later(self):
        source = {"repository": "https://example.invalid/tasks", "commit": "c", "folder": "tasks"}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(lane.time, "sleep") as pause, mock.patch.object(lane.subprocess, "run") as ran:
            def git(command, **_options):
                if "init" in command:
                    (Path(folder) / "terminal-bench-2.1/.git").mkdir()
                return subprocess.CompletedProcess(command, int("fetch" in command), "", "fatal: The requested URL returned error: 503")
            ran.side_effect = git
            with self.assertRaisesRegex(lane.HarnessError, "could not be fetched"):
                agent_tasks.fetch_tasks(Path(folder), source)
            self.assertEqual((sum("fetch" in call.args[0] for call in ran.call_args_list), pause.call_count), (5, 4))
            self.assertFalse((Path(folder) / "terminal-bench-2.1/.git").exists())
