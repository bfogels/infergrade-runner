"""A Hub that takes a request and never answers must not stop a benchmark."""
import ast
import socket
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock
from urllib.error import URLError

from infergrade import doctor, request, transport

SOURCE = Path(transport.__file__).parent


class SilentHubTest(unittest.TestCase):
    def setUp(self):
        self.server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(self.server.close)
        self.url = "http://127.0.0.1:%d" % self.server.getsockname()[1]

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
