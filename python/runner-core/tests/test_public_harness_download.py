"""Transient failures during prepare, with no network or real sleeps."""
import hashlib
import http.server
import io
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

from infergrade import agent_tasks
from infergrade import public_harness as lane
from infergrade import public_harness_scicode as scicode


URL = "https://example.invalid/pinned"
PIN = hashlib.sha256(b"data").hexdigest()


def dns_error():
    return urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"))


class DownloadTests(unittest.TestCase):
    def setUp(self):
        connect = mock.patch.object(lane.urllib.request, "urlopen")
        pause = mock.patch.object(lane.time, "sleep")
        self.open, self.pause = connect.start(), pause.start()
        self.addCleanup(connect.stop)
        self.addCleanup(pause.stop)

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
            for said, tries in (("404 Client Error: Not Found for url: x/503", 1), (busy[0], 5)):
                ran.reset_mock()
                ran.side_effect = lambda *_, **__: done(1, said)  # noqa: B023 - called here and now
                with self.assertRaisesRegex(lane.HarnessError, "could not fetch a/b"):
                    lane._fetch_dataset(Path("/home"), "a/b", {"revision": "r", "splits": ["test"]}, {})
                self.assertEqual(ran.call_count, tries)
