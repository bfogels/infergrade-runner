"""A Hub that takes a request and never answers must not stop a benchmark."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ast
import contextlib
import io
import socket
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock
from urllib.error import URLError

from infergrade import cli, doctor, request, transport
from infergrade.worker.failures import classify_worker_failure

SOURCE = Path(transport.__file__).parent


class SilentHubTest(unittest.TestCase):
    def setUp(self):
        self.server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(self.server.close)
        self.url = "http://127.0.0.1:%d" % self.server.getsockname()[1]
        folder = tempfile.TemporaryDirectory()  # no pairing of this machine takes part
        self.addCleanup(folder.cleanup)
        paired = mock.patch.dict("os.environ", {"INFERGRADE_CONFIG_DIR": folder.name})
        paired.start()
        self.addCleanup(paired.stop)

    def assert_ends(self, call, *kinds):
        raised = []

        def run():
            try:
                call()
            except Exception as error:
                raised.append(error)

        thread = threading.Thread(target=run, daemon=True)
        started = time.monotonic()
        thread.start()
        thread.join(10)
        self.assertFalse(thread.is_alive(), "the call is still waiting for Hub")
        self.assertLess(time.monotonic() - started, 5)
        self.assertIsInstance(raised[0], kinds)

    def test_heartbeats_and_registration_give_up(self):
        with mock.patch.object(transport, "HUB_TIMEOUT_SECONDS", 0.2):
            self.assert_ends(lambda: transport.heartbeat_run_job(self.url, "run-1", worker_id="w", stage="benchmark"), URLError)
            self.assert_ends(lambda: transport.heartbeat_runner(self.url, "runner-1"), transport.RunnerConnectionError)
            self.assert_ends(lambda: transport.register_runner(self.url, "runner-1", ["local_native"]), transport.RunnerConnectionError)

    def test_doctor_and_a_run_config_from_a_url_give_up_too(self):
        opened = urllib.request.urlopen

        def soon(*args, **options):
            return opened(*args, **{**options, "timeout": 0.2})

        with mock.patch("urllib.request.urlopen", soon):
            self.assertEqual(doctor._api_health_check(self.url)["status"], "error")
            self.assert_ends(lambda: request.request_from_url(self.url), URLError)

    def test_an_upload_waits_longer_than_a_heartbeat(self):
        for upload in (lambda: transport.upload_bundle("bundle", self.url),
                       lambda: transport.upload_run_bundle("bundle", self.url, "run-1")):
            with mock.patch.object(transport, "bundle_payload", return_value={}), \
                    mock.patch.object(transport, "_json_request", return_value=(200, {})) as sent:
                upload()
            self.assertEqual(sent.call_args.kwargs["timeout"], transport.UPLOAD_TIMEOUT_SECONDS)
        self.assertGreater(transport.UPLOAD_TIMEOUT_SECONDS, transport.HUB_TIMEOUT_SECONDS)

    def test_an_upload_that_times_out_says_that_hub_may_have_stored_it(self):
        stored = "may have stored the result anyway"
        with mock.patch.object(transport, "UPLOAD_TIMEOUT_SECONDS", 0.2), \
                mock.patch.object(transport, "bundle_payload", return_value={}):
            with self.assertRaises(URLError) as run_upload:
                transport.upload_run_bundle("bundle", self.url, "run-1")
            self.assertIn(stored, classify_worker_failure(run_upload.exception)["message"])
            with mock.patch("infergrade.cli.runner_api_credential_source", return_value="none"), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as command:
                cli.main(["--all", "upload-bundle", "bundle", "--api-url", self.url])
            self.assertIn(stored, str(command.exception))

    def test_an_upload_that_is_refused_a_connection_does_not_say_so(self):
        self.server.close()
        with mock.patch.object(transport, "bundle_payload", return_value={}), self.assertRaises(URLError) as refused:
            transport.upload_run_bundle("bundle", self.url, "run-1")
        self.assertNotIn("stored", str(refused.exception))

    def refuse_and_stall(self, status):
        """Answer the next request with a status and the start of a body, and then nothing more."""
        def answer():
            connection, _ = self.server.accept()
            self.addCleanup(connection.close)
            received = b""
            while b"\r\n\r\n" not in received:
                received += connection.recv(65536)
            connection.sendall(b"HTTP/1.1 %d Refused\r\nContent-Type: application/json\r\nContent-Length: 500\r\n\r\n"
                               b'{"error": {"code": "runner_token_revoked", "message": "half an answ' % status)

        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)

    def test_a_refusal_whose_body_stalls_keeps_its_status(self):
        with mock.patch.object(transport, "UPLOAD_TIMEOUT_SECONDS", 0.3), \
                mock.patch.object(transport, "bundle_payload", return_value={}):
            for status in (401, 403, 413, 500):
                with self.subTest(status=status, upload="run"):
                    self.refuse_and_stall(status)
                    with self.assertRaises(transport.RunBundleUploadError) as refused:
                        transport.upload_run_bundle("bundle", self.url, "run-1")
                    failure = classify_worker_failure(refused.exception)
                    self.assertEqual((failure["error_code"], failure["details"]), ("bundle_upload_failed", {"http_status": status}))
                    self.assertNotIn("stored", failure["message"])
                with self.subTest(status=status, upload="command"):
                    self.refuse_and_stall(status)
                    with mock.patch("infergrade.cli.runner_api_credential_source", return_value="none"), \
                            contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as command:
                        cli.main(["--all", "upload-bundle", "bundle", "--api-url", self.url])
                    self.assertIn("bundle upload failed (HTTP %d): no detail" % status, str(command.exception))
                    for words in ("stored", "revoked", "half an answ"):
                        self.assertNotIn(words, str(command.exception))

    def test_an_interruption_while_a_refusal_is_read_still_interrupts(self):
        for interruption in (KeyboardInterrupt, InterruptedError):
            with self.subTest(interruption), mock.patch.object(transport, "bundle_payload", return_value={}), \
                    mock.patch("urllib.error.HTTPError.read", side_effect=interruption, create=True):
                self.refuse_and_stall(403)
                with self.assertRaises(interruption):
                    transport.upload_run_bundle("bundle", self.url, "run-1")


class EveryCallHasALimitTest(unittest.TestCase):
    def test_urlopen_is_always_given_a_timeout(self):
        without = []
        for path in sorted(SOURCE.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "urlopen"
                        and len(node.args) < 3 and not any(word.arg == "timeout" for word in node.keywords)):
                    without.append("%s:%d" % (path.relative_to(SOURCE), node.lineno))
        self.assertEqual(without, [], "Pass timeout= to urlopen. Without it a silent server stops the Runner for good.")


if __name__ == "__main__":
    unittest.main()
