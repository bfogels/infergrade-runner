import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade import transport
from infergrade.transport import (
    InsecureApiUrlError,
    TokenOriginError,
    _json_request,
    _request_headers,
    _resolve_api_token,
    _resolve_run_token,
    api_origin,
    fetch_agent_work_plan,
    materialize_agent_work_candidate,
    require_secure_api_url,
    require_token_for,
)


class PairedTokenOriginTests(unittest.TestCase):
    """The token of the saved pairing goes to the origin it was paired with and nowhere else, on every way there is to send it."""

    TOKEN = "paired-token-that-stays-secret"

    def setUp(self):
        self.pair("https://hub.example")
        environ = mock.patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        for name in ("INFERGRADE_RUN_TOKEN", "INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN"):
            os.environ.pop(name, None)

    def pair(self, api_url):
        patch = mock.patch.object(transport, "load_runner_profile", return_value={"api_url": api_url, "access_token": self.TOKEN})
        patch.start()
        self.addCleanup(patch.stop)

    def sent(self, call, *args, **kwargs):
        """The requests that one call would put on the wire. Every opener of urllib ends here, and nothing is sent."""
        requests = []

        def opened(_opener, request, *_args, **_kwargs):
            requests.append(request)
            raise OSError("nothing is sent")
        with mock.patch("urllib.request.OpenerDirector.open", opened):
            try:
                call(*args, **kwargs)
            except TokenOriginError:
                self.assertEqual(requests, [])
                raise
            except (OSError, RuntimeError):
                pass
        return requests

    def test_equal_origins_are_equal_however_they_are_written(self):
        for paired, asked in (("https://hub.example", "https://HUB.Example:443/"), ("https://hub.example/", "HTTPS://hub.example./base"), ("https://hub.example:443", " https://hub.example "),
                              ("http://localhost", "http://LOCALHOST:80"), ("http://127.0.0.1:8000", "http://127.0.0.1:8000/x"), ("http://[::1]:8000", "http://[0:0:0:0:0:0:0:1]:8000"),
                              ("https://[2001:DB8::1]", "https://[2001:db8:0::1]:443"), ("https://b\u00fccher.example", "https://XN--BCHER-KVA.example")):
            with self.subTest(asked=asked):
                self.assertIsNotNone(api_origin(paired))
                self.assertEqual(api_origin(paired), api_origin(asked))
                self.pair(paired)
                self.assertTrue(require_token_for(asked))

    def test_another_scheme_host_or_port_is_refused_before_anything_is_sent(self):
        for paired, asked in (("https://hub.example", "https://different.example"), ("https://hub.example", "https://hub.example.evil.example"), ("https://hub.example", "https://sub.hub.example"),
                              ("https://hub.example", "https://hub.example:8443"), ("https://localhost", "http://localhost"), ("https://localhost:80", "http://localhost:80"),
                              ("http://127.0.0.1:8000", "http://127.0.0.1:8001"), ("http://localhost:8000", "http://localhost:9000"), ("http://localhost:8000", "http://127.0.0.1:8000"),
                              ("http://[::1]:8000", "http://127.0.0.1:8000"), ("https://hub.example", "https://hub.example@evil.example"), ("https://hub.example", "https://user:pw@hub.example"),
                              ("https://hub.example", "https://evil.example\\@hub.example"), ("https://hub.example", "https://hub.example:99999"), ("", "https://hub.example"),
                              (None, "https://hub.example")):
            with self.subTest(paired=paired, asked=asked):
                self.pair(paired)
                for token in (None, self.TOKEN):  # also where a caller read it from the profile and hands it over
                    with self.assertRaises(TokenOriginError) as caught:
                        self.sent(_json_request, asked, "/x", api_token=token)
                    self.assertNotIn(self.TOKEN, str(caught.exception))
                    self.assertNotIn("pw", str(caught.exception))

    def test_every_request_of_the_runner_and_its_worker_obeys_it(self):
        calls = {
            "fetch_run_config": ("rcfg",), "list_run_configs": (), "fetch_agent_work_plan": (), "claim_run_job": ("worker", "local_native"), "heartbeat_run_job": ("run", "worker"),
            "complete_run_job": ("run", "worker", "bundle"), "fail_run_job": ("run", "worker", "why"), "get_run_job": ("run",), "list_run_jobs": (), "register_runner": ("runner", ["local_native"]),
            "heartbeat_runner": ("runner",)}
        for name, args in calls.items():
            with self.subTest(name):
                call = getattr(transport, name)
                for request in self.sent(call, "https://hub.example", *args):
                    self.assertEqual((request.host, request.get_header("Authorization")), ("hub.example", "Bearer " + self.TOKEN))
                self.assertTrue(self.sent(call, "https://hub.example", *args))
                for token in ({}, {"api_token": self.TOKEN}):
                    with self.assertRaises(TokenOriginError):
                        self.sent(call, "https://different.example", *args, **token)
        with self.assertRaises(TokenOriginError):
            self.sent(transport.run_claim_held, "https://different.example", "run", "worker", message="x")
        with self.assertRaises(TokenOriginError):
            self.sent(materialize_agent_work_candidate, "https://different.example", candidate_id="c")
        with mock.patch.object(transport, "bundle_payload", return_value={}):
            for call, args in ((transport.upload_bundle, ()), (transport.upload_run_bundle, ("run",))):
                with self.assertRaises(TokenOriginError):
                    self.sent(call, "bundle", "https://different.example", *args)
        with self.assertRaises(TokenOriginError):
            self.sent(transport.publish_run_config, "https://different.example", {"spec_version": "0.1-draft", "run": {"model": "m", "backend": "llama.cpp", "tier": "canary"}}, name="n")

    def test_a_token_that_somebody_gave_for_a_destination_goes_there(self):
        for name in ("INFERGRADE_RUN_TOKEN", "INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN"):
            with self.subTest(name), mock.patch.dict(os.environ, {name: "for-the-other-hub"}):
                request, = self.sent(_json_request, "https://different.example", "/x")
                self.assertEqual((request.host, request.get_header("Authorization")), ("different.example", "Bearer for-the-other-hub"))
        request, = self.sent(_json_request, "https://different.example", "/x", api_token="for-the-other-hub")
        self.assertEqual(request.get_header("Authorization"), "Bearer for-the-other-hub")
        # The desktop app hands the worker a copy of the pairing's own token in the environment. A copy is still that token.
        with mock.patch.dict(os.environ, {"INFERGRADE_HUB_TOKEN": self.TOKEN}):
            self.assertEqual(len(self.sent(_json_request, "https://hub.example", "/x")), 1)
            with self.assertRaises(TokenOriginError):
                self.sent(_json_request, "https://different.example", "/x")

    def test_pairing_with_another_hub_sends_no_earlier_token(self):
        for call, args in ((transport.redeem_runner_pairing, ("code",)), (transport.authorize_runner_device, ({},))):
            request, = self.sent(call, "https://different.example", *args)
            self.assertIsNone(request.get_header("Authorization"))

    def test_a_headers_dictionary_without_a_destination_has_no_paired_token(self):
        with self.assertRaises(TokenOriginError):
            _request_headers()
        self.assertEqual(_request_headers(api_url="https://hub.example"), {"Authorization": "Bearer " + self.TOKEN})

    def test_a_redirect_never_gets_the_token(self):
        heard = []

        class Hub(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):  # noqa: N802
                heard.append((self.server.server_port, self.path, self.headers.get("Authorization")))
                there = self.path == "/there"
                self.send_response(200 if there else 302)
                if not there:
                    self.send_header("Location", "http://127.0.0.1:%d/there" % other.server_port)
                self.send_header("Content-Length", "2" if there else "0")
                self.end_headers()
                if there:
                    self.wfile.write(b"{}")
            do_POST = do_GET

        servers = [ThreadingHTTPServer(("127.0.0.1", 0), Hub) for _ in range(2)]
        paired, other = servers
        threads = [threading.Thread(target=server.serve_forever) for server in servers]
        for thread in threads:
            thread.start()
        try:
            url = "http://127.0.0.1:%d" % paired.server_port
            self.pair(url)
            with mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}):
                self.assertEqual(_json_request(url, "/followed"), (200, {}))
                self.assertEqual(_json_request(url, "/kept", method="POST", payload={}, follow_redirects=False)[0], 302)
        finally:
            for server, thread in zip(servers, threads):
                server.shutdown()
                server.server_close()
                thread.join()
        self.assertEqual(heard, [(paired.server_port, "/followed", "Bearer " + self.TOKEN), (other.server_port, "/there", None), (paired.server_port, "/kept", "Bearer " + self.TOKEN)])


class TransportTests(unittest.TestCase):
    def setUp(self):  # the pairing of the machine that runs the tests is not theirs
        patch = mock.patch.object(transport, "load_runner_profile", return_value=None)
        patch.start()
        self.addCleanup(patch.stop)

    def test_request_headers_include_bearer_token(self):
        headers = _request_headers(api_token="example-secret", content_type="application/json")
        self.assertEqual(headers["Authorization"], "Bearer example-secret")
        self.assertEqual(headers["Content-Type"], "application/json")

    def test_run_token_takes_precedence_over_api_token(self):
        headers = _request_headers(api_token="example-secret", run_token="run-secret")
        self.assertEqual(headers["Authorization"], "Bearer run-secret")

    def test_api_token_falls_back_to_environment(self):
        with mock.patch.dict(os.environ, {"INFERGRADE_API_TOKEN": "env-secret"}, clear=False):
            self.assertEqual(_resolve_api_token(), "env-secret")

    def test_run_token_falls_back_to_environment(self):
        with mock.patch.dict(os.environ, {"INFERGRADE_RUN_TOKEN": "run-env-secret"}, clear=False):
            self.assertEqual(_resolve_run_token(), "run-env-secret")

    def test_explicit_api_token_wins_over_environment(self):
        with mock.patch.dict(os.environ, {"INFERGRADE_API_TOKEN": "env-secret"}, clear=False):
            self.assertEqual(_resolve_api_token("direct-secret"), "direct-secret")

    def test_secure_api_url_allows_https_and_local_http(self):
        self.assertEqual(require_secure_api_url("https://hub.infergrade.dev"), "https://hub.infergrade.dev")
        self.assertEqual(require_secure_api_url("http://localhost:8000"), "http://localhost:8000")
        self.assertEqual(require_secure_api_url("http://127.0.0.1:8000"), "http://127.0.0.1:8000")
        self.assertEqual(require_secure_api_url("http://127.1.2.3:8000"), "http://127.1.2.3:8000")
        self.assertEqual(require_secure_api_url("http://[::1]:8000"), "http://[::1]:8000")

    def test_secure_api_url_refuses_remote_http(self):
        for api_url in ("http://hub.example.com", "http://192.168.1.25:8000", "http://localhost.example.com:8000"):
            with self.subTest(api_url=api_url):
                with self.assertRaises(InsecureApiUrlError) as caught:
                    require_secure_api_url(api_url)

                self.assertIn("https://", str(caught.exception))
                self.assertIn("localhost", str(caught.exception))

    def test_json_request_refuses_remote_http_before_urlopen(self):
        with mock.patch("infergrade.transport.urllib_request.urlopen") as urlopen_mock:
            with self.assertRaises(InsecureApiUrlError):
                _json_request("http://hub.example.com", "/run-configs", api_token="secret-token")

        urlopen_mock.assert_not_called()

    def test_fetch_agent_work_plan_requires_success(self):
        with mock.patch("infergrade.transport._json_request", return_value=(200, {"candidates": []})):
            self.assertEqual(fetch_agent_work_plan("https://infergrade.com", api_token="token"), {"candidates": []})
        with mock.patch(
            "infergrade.transport._json_request",
            return_value=(403, {"error": {"code": "work_grant_required", "message": "bounded grant required"}}),
        ):
            with self.assertRaisesRegex(RuntimeError, "bounded grant required"):
                fetch_agent_work_plan("https://infergrade.com", api_token="token")

    def test_materialize_agent_work_retries_busy_with_one_idempotency_key(self):
        responses = [
            (503, {"error": {"code": "work_materialization_busy", "message": "retry", "retryable": True}}),
            (200, {"created": True, "run": {"run_id": "run-1"}}),
        ]
        with mock.patch("infergrade.transport._json_request", side_effect=responses) as request_mock:
            with mock.patch("infergrade.transport.time.sleep") as sleep_mock:
                result = materialize_agent_work_candidate(
                    "https://infergrade.com",
                    candidate_id="candidate/1",
                    grant_id="grant-1",
                    api_token="token",
                )

        self.assertTrue(result["created"])
        self.assertEqual(request_mock.call_count, 2)
        first = request_mock.call_args_list[0].kwargs
        second = request_mock.call_args_list[1].kwargs
        self.assertEqual(first["idempotency_key"], second["idempotency_key"])
        self.assertIn("candidate%2F1", request_mock.call_args_list[0].args[1])
        sleep_mock.assert_called_once_with(0.25)

    def test_materialize_agent_work_does_not_retry_non_retryable_error(self):
        with mock.patch(
            "infergrade.transport._json_request",
            return_value=(409, {"error": {"code": "work_grant_budget_exhausted", "message": "exhausted"}}),
        ) as request_mock:
            with self.assertRaisesRegex(RuntimeError, "work_grant_budget_exhausted"):
                materialize_agent_work_candidate(
                    "https://infergrade.com", candidate_id="candidate-1", api_token="token"
                )
        request_mock.assert_called_once()
