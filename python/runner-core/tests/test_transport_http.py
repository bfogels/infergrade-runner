import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import unittest
from concurrent.futures import CancelledError
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from urllib import error as urllib_error

sys.path.insert(0, "python/runner-core/src")

from infergrade.transport import (
    RunnerConnectionError,
    RunnerTokenInvalidError,
    _json_request,
    _resolve_api_token,
    bundle_payload,
    complete_run_job,
    fetch_run_config,
    heartbeat_runner,
    heartbeat_run_job,
    list_run_configs,
    publish_run_config,
    register_runner,
    redeem_runner_pairing,
    upload_bundle,
    upload_run_bundle,
)


class _CaptureHandler(BaseHTTPRequestHandler):
    responses = {}
    response_statuses = {}
    requests = []

    def do_GET(self):  # noqa: N802
        self._record_request()
        key = (self.command, self.path)
        self._send_json(self.responses.get(key, {}), status=self.response_statuses.get(key, 200))

    def do_POST(self):  # noqa: N802
        payload = self._record_request()
        if self.path == "/bundles":
            self._send_json({"stored": True, "bundle_id": payload["manifest"]["bundle_id"]})
            return
        if self.path.startswith("/v1/runs/") and self.path.endswith("/bundle"):
            self._send_json({"stored": True, "bundle_id": payload["manifest"]["bundle_id"]})
            return
        if self.path == "/run-configs":
            self._send_json({"stored": True, "run_config_id": payload["run_config_id"]})
            return
        key = (self.command, self.path)
        self._send_json(self.responses.get(key, {}), status=self.response_statuses.get(key, 200))

    def log_message(self, format, *args):  # pragma: no cover
        return

    def _record_request(self):
        content_length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(content_length) if content_length else b""
        payload = json.loads(body.decode("utf-8")) if body else None
        self.requests.append(
            {
                "method": self.command,
                "path": self.path,
                "headers": dict(self.headers),
                "payload": payload,
            }
        )
        return payload

    def _send_json(self, payload, status=200):
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class _HttpHarness(object):
    def __init__(self):
        self.server = None
        self.thread = None
        self.base_url = None

    def __enter__(self):
        _CaptureHandler.responses = {}
        _CaptureHandler.response_statuses = {}
        _CaptureHandler.requests = []
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.server = ThreadingHTTPServer(("127.0.0.1", port), _CaptureHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = "http://127.0.0.1:%d" % port
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)


class TransportHttpTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="infergrade-transport-")
        profile = mock.patch("infergrade.transport.load_runner_profile", return_value=None)  # not that of whoever runs the tests
        profile.start()
        self.addCleanup(profile.stop)

    def tearDown(self):
        shutil.rmtree(self.tempdir)
        os.environ.pop("INFERGRADE_HUB_TOKEN", None)
        os.environ.pop("INFERGRADE_API_TOKEN", None)

    def _write_bundle(self, include_summary=True):
        bundle_dir = os.path.join(self.tempdir, "bundle")
        os.makedirs(os.path.join(bundle_dir, "results"))
        with open(os.path.join(bundle_dir, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({"bundle_id": "bundle-http", "files": {"results": ["results/interactive_chat_v1.json"]}}, handle)
        with open(os.path.join(bundle_dir, "results", "interactive_chat_v1.json"), "w", encoding="utf-8") as handle:
            json.dump({"result_id": "result-http", "bundle_id": "bundle-http"}, handle)
        with open(os.path.join(bundle_dir, "validation.json"), "w", encoding="utf-8") as handle:
            json.dump({"server": {"valid": True}}, handle)
        if include_summary:
            with open(os.path.join(bundle_dir, "summary.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "bundle_id": "bundle-http",
                        "result_count": 1,
                        "result_ids": ["result-http"],
                        "deployment_profiles": ["interactive_chat_v1"],
                    },
                    handle,
                )
        return bundle_dir

    def _attach_runtime_receipt(self, bundle_dir):
        files = [{
            "relative_path": "selected/0001",
            "kind": "regular",
            "mode": 493,
            "size_bytes": 3,
            "sha256": "a" * 64,
            "roles": ["cli", "server"],
        }]
        receipt = {
            "receipt_version": "infergrade_runtime_receipt_v1",
            "runtime_lock_id": "b" * 64,
            "runtime_build_id": "c" * 64,
            "runtime_family": "llama.cpp",
            "runtime_interface": "llama_cpp_cli_server_v1",
            "content_scope": "selected_binary_set",
            "origin": "operator_paths",
            "maturity": None,
            "provenance_strength": "local_fingerprint_only",
            "provenance_evidence": {"kind": "local_fingerprint"},
            "locked_roles": ["cli", "server"],
            "content_manifest_file_count": 1,
            "content_manifest_sha256": hashlib.sha256(
                json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "role_files": files,
            "files": files,
            "verification": {
                "prelaunch": "passed",
                "postrun": "passed",
                "silent_substitution_allowed": False,
            },
        }
        receipt_dir = os.path.join(bundle_dir, "artifacts", "receipts")
        os.makedirs(receipt_dir)
        with open(os.path.join(receipt_dir, "runtime_receipt.json"), "w", encoding="utf-8") as handle:
            json.dump(receipt, handle)
        manifest_path = os.path.join(bundle_dir, "manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        manifest["files"]["runtime_receipt"] = "artifacts/receipts/runtime_receipt.json"
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)
        result_path = os.path.join(bundle_dir, "results", "interactive_chat_v1.json")
        with open(result_path, "r", encoding="utf-8") as handle:
            result = json.load(handle)
        result["execution"] = {"runtime_receipt": {key: value for key, value in receipt.items() if key != "files"}}
        with open(result_path, "w", encoding="utf-8") as handle:
            json.dump(result, handle)
        return receipt

    def test_bundle_payload_reads_results_and_existing_summary(self):
        bundle_dir = self._write_bundle(include_summary=True)
        payload = bundle_payload(bundle_dir)
        self.assertEqual(payload["manifest"]["bundle_id"], "bundle-http")
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(payload["summary"]["result_count"], 1)

    def test_bundle_payload_uses_manifest_result_list(self):
        bundle_dir = self._write_bundle(include_summary=True)
        with open(os.path.join(bundle_dir, "results", "injected.json"), "w", encoding="utf-8") as handle:
            json.dump({"result_id": "injected", "bundle_id": "bundle-http"}, handle)

        payload = bundle_payload(bundle_dir)

        self.assertEqual([item["result_id"] for item in payload["results"]], ["result-http"])

    def test_bundle_payload_generated_summary_uses_manifest_result_list(self):
        bundle_dir = self._write_bundle(include_summary=False)
        with open(os.path.join(bundle_dir, "results", "injected.json"), "w", encoding="utf-8") as handle:
            json.dump({"result_id": "injected", "bundle_id": "bundle-http"}, handle)

        payload = bundle_payload(bundle_dir)

        self.assertEqual([item["result_id"] for item in payload["results"]], ["result-http"])
        self.assertEqual(payload["summary"]["result_count"], 1)
        self.assertEqual(payload["summary"]["result_ids"], ["result-http"])

    def test_bundle_payload_supports_legacy_summary_result_ids(self):
        bundle_dir = self._write_bundle(include_summary=True)
        with open(os.path.join(bundle_dir, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({"bundle_id": "bundle-http"}, handle)
        with open(os.path.join(bundle_dir, "results", "injected.json"), "w", encoding="utf-8") as handle:
            json.dump({"result_id": "injected", "bundle_id": "bundle-http"}, handle)

        payload = bundle_payload(bundle_dir)

        self.assertEqual([item["result_id"] for item in payload["results"]], ["result-http"])

    def test_bundle_payload_rejects_legacy_bundle_without_result_ids(self):
        bundle_dir = self._write_bundle(include_summary=False)
        with open(os.path.join(bundle_dir, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({"bundle_id": "bundle-http"}, handle)

        with self.assertRaises(ValueError):
            bundle_payload(bundle_dir)

    def test_bundle_payload_rejects_unsafe_manifest_result_path(self):
        bundle_dir = self._write_bundle(include_summary=True)
        with open(os.path.join(bundle_dir, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({"bundle_id": "bundle-http", "files": {"results": ["../secret.json"]}}, handle)

        with self.assertRaises(ValueError):
            bundle_payload(bundle_dir)

    def test_bundle_payload_uploads_one_declared_full_runtime_receipt(self):
        bundle_dir = self._write_bundle(include_summary=True)
        receipt = self._attach_runtime_receipt(bundle_dir)

        payload = bundle_payload(bundle_dir)

        self.assertEqual(payload["runtime_receipt_artifact"], receipt)

    def test_bundle_payload_rejects_mismatched_runtime_receipt_digest(self):
        bundle_dir = self._write_bundle(include_summary=True)
        receipt = self._attach_runtime_receipt(bundle_dir)
        receipt["content_manifest_sha256"] = "0" * 64
        with open(
            os.path.join(bundle_dir, "artifacts", "receipts", "runtime_receipt.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(receipt, handle)

        with self.assertRaisesRegex(ValueError, "manifest digest"):
            bundle_payload(bundle_dir)

    def test_bundle_payload_rejects_receipt_that_does_not_match_results(self):
        bundle_dir = self._write_bundle(include_summary=True)
        self._attach_runtime_receipt(bundle_dir)
        result_path = os.path.join(bundle_dir, "results", "interactive_chat_v1.json")
        with open(result_path, "r", encoding="utf-8") as handle:
            result = json.load(handle)
        result["execution"]["runtime_receipt"]["runtime_build_id"] = "d" * 64
        with open(result_path, "w", encoding="utf-8") as handle:
            json.dump(result, handle)

        with self.assertRaisesRegex(ValueError, "compact result receipt"):
            bundle_payload(bundle_dir)

    def test_transport_calls_use_expected_paths_and_auth_headers(self):
        bundle_dir = self._write_bundle(include_summary=True)
        with _HttpHarness() as server:
            _CaptureHandler.responses = {
                ("GET", "/run-configs"): {"run_configs": [{"run_config_id": "rcfg_listed"}]},
                ("GET", "/run-configs/rcfg_fetch"): {"run_config_id": "rcfg_fetch"},
            }

            published = publish_run_config(
                server.base_url,
                request_payload={
                    "spec_version": "0.1-draft",
                    "run": {"model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "backend": "llama.cpp", "tier": "canary"},
                },
                name="TinyLlama publish",
                api_token="example-secret",
            )
            uploaded = upload_bundle(bundle_dir, server.base_url, api_token="example-secret")
            run_uploaded = upload_run_bundle(bundle_dir, server.base_url, run_id="run-http", api_token="runner-secret")
            listed = list_run_configs(server.base_url, api_token="example-secret")
            fetched = fetch_run_config(server.base_url, "rcfg_fetch", api_token="example-secret")

        self.assertTrue(published["stored"])
        self.assertEqual(uploaded["bundle_id"], "bundle-http")
        self.assertEqual(run_uploaded["bundle_id"], "bundle-http")
        self.assertEqual(listed["run_configs"][0]["run_config_id"], "rcfg_listed")
        self.assertEqual(fetched["run_config_id"], "rcfg_fetch")

        paths = [item["path"] for item in _CaptureHandler.requests]
        self.assertIn("/run-configs", paths)
        self.assertIn("/bundles", paths)
        self.assertIn("/v1/runs/run-http/bundle", paths)
        self.assertIn("/run-configs/rcfg_fetch", paths)
        auth_by_path = {item["path"]: item["headers"].get("Authorization") for item in _CaptureHandler.requests}
        self.assertEqual(auth_by_path["/run-configs"], "Bearer example-secret")
        self.assertEqual(auth_by_path["/bundles"], "Bearer example-secret")
        self.assertEqual(auth_by_path["/run-configs/rcfg_fetch"], "Bearer example-secret")
        self.assertEqual(auth_by_path["/v1/runs/run-http/bundle"], "Bearer runner-secret")

    def test_hub_token_env_is_used_before_legacy_api_token(self):
        os.environ["INFERGRADE_API_TOKEN"] = "legacy-token"
        os.environ["INFERGRADE_HUB_TOKEN"] = "hub-token"
        self.assertEqual(_resolve_api_token(), "hub-token")

    def test_redeem_runner_pairing_surfaces_api_error_code_and_message(self):
        with _HttpHarness() as server:
            _CaptureHandler.responses = {
                ("POST", "/v1/runner-pairings/redeem"): {
                    "error": {
                        "code": "pair_code_expired",
                        "message": "runner pairing code has expired",
                    }
                }
            }
            _CaptureHandler.response_statuses = {
                ("POST", "/v1/runner-pairings/redeem"): 410,
            }

            with self.assertRaises(RuntimeError) as caught:
                redeem_runner_pairing(server.base_url, "igrp_expired")

        self.assertIn("pair_code_expired", str(caught.exception))
        self.assertIn("HTTP 410", str(caught.exception))
        self.assertIn("runner pairing code has expired", str(caught.exception))

    def test_runner_token_revoked_raises_non_retryable_error(self):
        with _HttpHarness() as server:
            _CaptureHandler.responses = {
                ("POST", "/v1/runners/runner-revoked/heartbeat"): {"error": "runner_token_revoked", "runner_id": "runner-revoked"}
            }
            _CaptureHandler.response_statuses = {
                ("POST", "/v1/runners/runner-revoked/heartbeat"): 401,
            }

            with self.assertRaises(RunnerTokenInvalidError) as caught:
                heartbeat_runner(server.base_url, "runner-revoked", api_token="qbhr_revoked")

        self.assertIn("re-pair", str(caught.exception))

    def test_register_runner_rejects_wrong_bound_identity_without_echoing_ids_or_tokens(self):
        with _HttpHarness() as server:
            _CaptureHandler.responses = {
                ("POST", "/v1/runners/register"): {
                    "error": {
                        "code": "runner_identity_mismatch",
                        "message": (
                            "runner token qbhr_secret is bound to another runner; pairing IGRP-8421; "
                            "Bearer arbitrary-secret; https://example.test/callback?token=query-secret&signature=sig-secret"
                        ),
                    }
                }
            }
            _CaptureHandler.response_statuses = {("POST", "/v1/runners/register"): 403}

            with self.assertRaises(RunnerConnectionError) as caught:
                register_runner(
                    server.base_url,
                    "wrong-local-label",
                    ["local_native"],
                    api_token="qbhr_secret",
                )

        message = str(caught.exception)
        self.assertIn("HTTP 403", message)
        self.assertIn("runner_identity_mismatch", message)
        self.assertIn("Omit --worker-id", message)
        self.assertNotIn("wrong-local-label", message)
        self.assertNotIn("qbhr_secret", message)
        self.assertNotIn("IGRP-8421", message)
        self.assertNotIn("arbitrary-secret", message)
        self.assertNotIn("query-secret", message)
        self.assertNotIn("sig-secret", message)

    def test_register_runner_treats_generic_unauthorized_response_as_connection_rejection(self):
        with _HttpHarness() as server:
            _CaptureHandler.responses = {
                ("POST", "/v1/runners/register"): {"detail": "authentication required"}
            }
            _CaptureHandler.response_statuses = {("POST", "/v1/runners/register"): 401}

            with self.assertRaises(RunnerConnectionError) as caught:
                register_runner(server.base_url, "runner-unauthorized", ["local_native"])

        self.assertIn("HTTP 401", str(caught.exception))
        self.assertIn("authentication required", str(caught.exception))

    def test_heartbeat_runner_rejects_missing_runner(self):
        with _HttpHarness() as server:
            path = "/v1/runners/runner-missing/heartbeat"
            _CaptureHandler.responses = {("POST", path): {"detail": "runner not found"}}
            _CaptureHandler.response_statuses = {("POST", path): 404}

            with self.assertRaises(RunnerConnectionError) as caught:
                heartbeat_runner(server.base_url, "runner-missing")

        self.assertIn("readiness heartbeat", str(caught.exception))
        self.assertIn("HTTP 404", str(caught.exception))
        self.assertIn("runner not found", str(caught.exception))

    def test_register_runner_rejects_success_without_exact_acknowledgement(self):
        with _HttpHarness() as server:
            _CaptureHandler.responses = {("POST", "/v1/runners/register"): {}}

            with self.assertRaises(RunnerConnectionError) as caught:
                register_runner(server.base_url, "runner-expected", ["local_native"])

        self.assertIn("did not include the acknowledged runner", str(caught.exception))

    def test_heartbeat_runner_rejects_mismatched_success_identity(self):
        with _HttpHarness() as server:
            path = "/v1/runners/runner-expected/heartbeat"
            _CaptureHandler.responses = {
                ("POST", path): {"runner": {"runner_id": "runner-different"}}
            }

            with self.assertRaises(RunnerConnectionError) as caught:
                heartbeat_runner(server.base_url, "runner-expected")

        self.assertIn("different runner identity", str(caught.exception))
        self.assertNotIn("runner-different", str(caught.exception))

    def test_register_runner_normalizes_network_failure(self):
        with mock.patch(
            "infergrade.transport.urllib_request.urlopen",
            side_effect=urllib_error.URLError("Bearer network-secret unavailable"),
        ):
            with self.assertRaises(RunnerConnectionError) as caught:
                register_runner("http://localhost:8000", "runner-offline", ["local_native"])

        self.assertIn("could not reach Hub", str(caught.exception))
        self.assertNotIn("network-secret", str(caught.exception))

    def test_register_runner_accepts_exact_acknowledgement(self):
        with _HttpHarness() as server:
            payload = {"runner": {"runner_id": "runner-exact", "status": "starting"}}
            _CaptureHandler.responses = {("POST", "/v1/runners/register"): payload}

            result = register_runner(server.base_url, "runner-exact", ["local_native"])

        self.assertEqual(result, payload)

    def test_run_job_updates_include_lifecycle_timing(self):
        timing = {
            "timing_version": "run_lifecycle_timing_v1",
            "current_phase": "upload",
            "phases": {"upload": {"status": "running", "elapsed_seconds": 1.5}},
        }
        with _HttpHarness() as server:
            heartbeat_run_job(
                server.base_url,
                "run-example",
                "worker-example",
                lifecycle_timing=timing,
            )
            expected = {"run": {"run_id": "run-example", "bundle_id": "bundle-example", "status": "completed"}}
            _CaptureHandler.responses = {("POST", "/v1/runs/run-example/complete"): expected}
            completed = complete_run_job(
                server.base_url,
                "run-example",
                "worker-example",
                "bundle-example",
                lifecycle_timing=timing,
            )

        self.assertEqual(completed, expected)
        self.assertEqual(_CaptureHandler.requests[-2]["payload"]["lifecycle_timing"], timing)
        self.assertEqual(_CaptureHandler.requests[-1]["payload"]["lifecycle_timing"], timing)


class CompletionHttpTests(unittest.TestCase):
    def setUp(self):
        # Only synthetic credentials may be sent to the loopback fixture.
        profile = mock.patch("infergrade.transport.load_runner_profile", return_value=None)
        profile.start()
        self.addCleanup(profile.stop)
        environ = mock.patch.dict(os.environ, {"INFERGRADE_HUB_TOKEN": "", "INFERGRADE_API_TOKEN": "",
                                               "INFERGRADE_RUN_TOKEN": "", "NO_PROXY": "127.0.0.1"})
        environ.start()
        self.addCleanup(environ.stop)

    def test_completion_reconciles_lost_response_without_repeating_the_write(self):
        path = "/v1/runs/run-example"
        completed = {"run_id": "run-example", "status": "completed", "bundle_id": "bundle-example"}

        def commit_then_disconnect(handler):
            payload = handler._record_request()
            _CaptureHandler.responses[("GET", path)] = {"run": dict(completed, bundle_id=payload["bundle_id"])}
            handler.close_connection = True

        with _HttpHarness() as server, mock.patch.object(_CaptureHandler, "do_POST", commit_then_disconnect):
            result = complete_run_job(
                server.base_url, "run-example", "worker-example", "bundle-example",
                api_token="other-scope", run_token="fixture-run",
            )

        self.assertEqual(result, {"run": completed})
        requests = _CaptureHandler.requests
        self.assertEqual([(r["method"], r["path"]) for r in requests],
                         [("POST", path + "/complete"), ("GET", path)])
        self.assertIsNone(requests[1]["payload"])
        self.assertEqual([r["headers"].get("Authorization") for r in requests], ["Bearer fixture-run"] * 2)

    def test_silent_completion_response_times_out_before_single_readback(self):
        path = "/v1/runs/example"
        run = {"run_id": "example", "bundle_id": "bundle", "status": "completed"}
        release = threading.Event()
        stalled = threading.Event()

        def silent_post(handler):
            handler._record_request()
            stalled.set()
            release.wait(5)
            stalled.clear()

        with _HttpHarness() as server, mock.patch.object(_CaptureHandler, "do_POST", silent_post), \
                mock.patch("infergrade.transport.COMPLETION_TIMEOUT_SECONDS", 0.5):
            _CaptureHandler.responses = {("GET", path): {"run": run}}
            try:
                result = complete_run_job(server.base_url, "example", "worker", "bundle", run_token="fixture")
                self.assertTrue(stalled.is_set(), "readback must not wait for the server to close")
                self.assertEqual(result, {"run": run})
                self.assertEqual([(r["method"], r["path"]) for r in _CaptureHandler.requests],
                                 [("POST", path + "/complete"), ("GET", path)])
            finally:
                release.set()

    def test_completion_reconciles_ambiguous_statuses_and_bad_acknowledgements(self):
        path = "/v1/runs/run-example"
        post, read = ("POST", path + "/complete"), ("GET", path)
        run = {"run_id": "run-example", "bundle_id": "bundle-example", "status": "completed"}
        cases = [
            (409, {"error": {"code": "run_not_completable"}}),
            (500, {"run": run}),
            (503, {}),
            (204, None),
            (200, []),
            (200, {"run": "invalid"}),
            (200, {"run": dict(run, status="running")}),
            (200, {"run": dict(run, run_id="another-run")}),
            (200, {"run": dict(run, bundle_id="another-bundle")}),
        ]
        with _HttpHarness() as server:
            for status, payload in cases:
                with self.subTest(status=status, payload=payload):
                    _CaptureHandler.requests = []
                    _CaptureHandler.responses = {post: payload, read: {"run": run, "result_id": "unconfirmed"}}
                    _CaptureHandler.response_statuses = {post: status}
                    with mock.patch("infergrade.transport._json_request", wraps=_json_request) as request:
                        result = complete_run_job(server.base_url, "run-example", "worker-example",
                                                  "bundle-example", api_token="fixture-api")
                    self.assertEqual(result, {"run": run})
                    self.assertEqual([(r["method"], r["path"]) for r in _CaptureHandler.requests], [post, read])
                    self.assertEqual(_CaptureHandler.requests[-1]["headers"]["Authorization"], "Bearer fixture-api")
                    post_timeout, read_timeout = [call.kwargs["timeout"] for call in request.call_args_list]
                    self.assertGreater(post_timeout, 0)
                    self.assertLessEqual(post_timeout, 120)
                    self.assertGreater(read_timeout, 0)
                    self.assertLessEqual(read_timeout, 15)

    def test_completion_requires_acknowledgement_of_the_uploaded_bundle(self):
        path = "/v1/runs/run-example"
        post, read = ("POST", path + "/complete"), ("GET", path)
        run = {"run_id": "run-example", "bundle_id": "bundle-example", "status": "completed"}
        cases = [
            (401, {"run": run}), (403, {"run": run}), (404, {"run": run}), (503, {"run": run}),
            (204, None), (200, []), (200, {}), (200, {"run": "invalid"}),
            (200, {"run": dict(run, status="cancelled")}),
            (200, {"run": run, "error": "run_cancelled"}),
            (200, {"run": dict(run, status="running")}),
            (200, {"run": dict(run, run_id="another-run")}),
            (200, {"run": dict(run, bundle_id="another-bundle")}),
        ]
        with _HttpHarness() as server:
            for status, payload in cases:
                with self.subTest(status=status, payload=payload):
                    _CaptureHandler.requests = []
                    _CaptureHandler.responses = {post: {"error": "private server detail"}, read: payload}
                    _CaptureHandler.response_statuses = {post: 409, read: status}
                    with self.assertRaisesRegex(RunnerConnectionError, "could not be confirmed") as caught:
                        complete_run_job(server.base_url, "run-example", "worker-example", "bundle-example")
                    self.assertNotIn("private server detail", str(caught.exception))
                    self.assertEqual([(r["method"], r["path"]) for r in _CaptureHandler.requests], [post, read])

    def test_completion_does_not_read_on_refusal_cancellation_or_direct_success(self):
        path = "/v1/runs/run-example"
        post, read = ("POST", path + "/complete"), ("GET", path)
        run = {"run_id": "run-example", "bundle_id": "bundle-example", "status": "completed"}
        success = {"run": run, "result_id": "result-example", "publication": {"published_result_ids": []}}
        with _HttpHarness() as server:
            for status, payload, error in [
                (200, success, None),
                (400, {}, RunnerConnectionError),
                (401, {}, RunnerConnectionError),
                (401, {"error": "runner_token_revoked"}, RunnerTokenInvalidError),
                (403, success, RunnerConnectionError),
                (404, {}, RunnerConnectionError),
                (429, {}, RunnerConnectionError),
                (200, {"run": dict(run, status="cancelled")}, RunnerConnectionError),
                (200, {"run": run, "error": "run_cancelled"}, RunnerConnectionError),
                (409, {"error": {"code": "run_cancelled"}}, RunnerConnectionError),
                (409, {"error": {"code": "run_not_completable",
                                 "message": "run cannot be completed from status cancelled"}}, RunnerConnectionError),
            ]:
                with self.subTest(status=status, payload=payload):
                    _CaptureHandler.requests = []
                    _CaptureHandler.responses = {post: payload, read: success}
                    _CaptureHandler.response_statuses = {post: status}
                    if error:
                        with self.assertRaises(error) as caught:
                            complete_run_job(server.base_url, "run-example", "worker-example", "bundle-example")
                        self.assertNotIn("HTTP ", str(caught.exception))  # Would classify as an artifact failure.
                    else:
                        self.assertEqual(complete_run_job(server.base_url, "run-example", "worker-example",
                                                          "bundle-example"), success)
                    self.assertEqual([(r["method"], r["path"]) for r in _CaptureHandler.requests], [post])

    def test_completion_truncated_refusal_stays_terminal_and_other_calls_still_raise(self):
        def refuse(handler):
            handler._record_request()
            handler.send_response(403)
            handler.send_header("Content-Length", "100")
            handler.end_headers()
            handler.wfile.write(b"truncated")

        with _HttpHarness() as server, mock.patch.object(_CaptureHandler, "do_POST", refuse):
            with self.assertRaisesRegex(RunnerConnectionError, "status 403"):
                complete_run_job(server.base_url, "run-example", "worker-example", "bundle-example")
            self.assertEqual(len(_CaptureHandler.requests), 1)
            with self.assertRaises(IncompleteRead):
                _json_request(server.base_url, "/generic", method="POST", payload={})

    def test_completion_read_does_not_follow_redirects_or_change_credentials(self):
        def redirect(handler):
            handler._record_request()
            handler.send_response(302)
            handler.send_header("Location", "/another-run")
            handler.end_headers()

        with _HttpHarness() as server, mock.patch.object(_CaptureHandler, "do_GET", redirect):
            with mock.patch("infergrade.transport.load_runner_profile", side_effect=[
                {"access_token": "fixture-old", "api_url": server.base_url}, {"access_token": "fixture-new", "api_url": server.base_url},
            ]):
                with self.assertRaises(RunnerConnectionError):
                    complete_run_job(server.base_url, "run-example", "worker-example", "bundle-example")
        self.assertEqual([r["path"] for r in _CaptureHandler.requests],
                         ["/v1/runs/run-example/complete", "/v1/runs/run-example"])
        self.assertEqual([r["headers"]["Authorization"] for r in _CaptureHandler.requests], ["Bearer fixture-old"] * 2)

    def test_completion_handles_lost_read_without_retrying_or_leaking_details(self):
        with mock.patch("infergrade.transport._json_request", side_effect=[
            IncompleteRead(b"private response"), urllib_error.URLError("private network detail"),
        ]) as request:
            with self.assertRaises(RunnerConnectionError) as caught:
                complete_run_job("http://127.0.0.1:8000", "run-example", "worker-example", "bundle-example")
        self.assertEqual(request.call_count, 2)
        self.assertNotIn("private", str(caught.exception))

    def test_completion_interruptions_propagate_immediately_on_either_request(self):
        for error, expected in [
            (KeyboardInterrupt(), KeyboardInterrupt), (InterruptedError(), InterruptedError),
            (CancelledError(), CancelledError), (urllib_error.URLError(InterruptedError()), InterruptedError),
        ]:
            for steps in ([error], [(503, {}), error]):
                with self.subTest(error=expected, steps=len(steps)), mock.patch(
                    "infergrade.transport._json_request", side_effect=steps
                ) as request:
                    with self.assertRaises(expected):
                        complete_run_job("http://127.0.0.1:8000", "run-example", "worker-example", "bundle-example")
                    self.assertEqual(request.call_count, len(steps))

    def test_completion_rejects_missing_identity_before_sending(self):
        with mock.patch("infergrade.transport._json_request") as request:
            for run, bundle in [("", "bundle-example"), ("run-example", None), ("run-example", " ")]:
                with self.assertRaises(RunnerConnectionError):
                    complete_run_job("http://127.0.0.1:8000", run, "worker-example", bundle)
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
