"""Transient failures during prepare, with no network or real sleeps."""
import hashlib
import io
import socket
import ssl
import unittest
from unittest import mock
import urllib.error

from infergrade import public_harness as lane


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
        self.assertEqual(self.pause.call_args_list, [mock.call(1), mock.call(2)])

    def test_a_repeated_failure_stops_with_the_last_reason(self):
        error = urllib.error.HTTPError(URL, 503, "busy", {}, io.BytesIO())
        self.open.side_effect = [error, urllib.error.URLError(TimeoutError()), dns_error()]
        with self.assertRaisesRegex(lane.HarnessError, "Temporary failure"):
            lane._download(URL, PIN, 4)
        self.assertTrue(error.closed)
        self.assertEqual((self.open.call_count, self.pause.call_count), (3, 2))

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
        self.pause.assert_called_once_with(1)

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
