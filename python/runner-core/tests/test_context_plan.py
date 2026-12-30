import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import os
import tempfile
import unittest
from unittest import mock

from infergrade.adapters.llama_cpp import LlamaCppAdapter
from infergrade.capabilities import _plan_reasoning_cases
from infergrade.models import RunRequest


EXACT = "reasoning_exact_answer_v1"
MMLU = "mmlu_pro_reference_v1"


class ContextPlanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = temp.name
        self.adapter = LlamaCppAdapter()
        self.request = RunRequest(model="Qwen/Qwen3-4B", backend="llama.cpp", tier="gold",
                                  execution_mode="local_native", simulate=False)

    def plan(self, ids):
        return _plan_reasoning_cases(self.adapter, self.request, ids, self.root, None)

    @mock.patch("infergrade.adapters.llama_cpp._uses_native_chat_template_server", return_value=True)
    @mock.patch("infergrade.capabilities._load_suite_cases")
    def test_plan_before_short_first_item_and_reset_even_on_failure(self, load, chat):
        load.side_effect = [([{"prompt": "short"}], .1), ([{"prompt": "x" * 3000}], .2)]
        with self.assertRaisesRegex(RuntimeError, "stop"), self.adapter.capability_server_session():
            rows = self.plan([EXACT, MMLU])
            self.assertEqual(list(rows), [EXACT, MMLU])
            self.assertEqual(self.adapter._reasoning_context_floor, 6000)
            self.assertEqual(load.call_count, 2)
            raise RuntimeError("stop")
        self.assertEqual(self.adapter._reasoning_context_floor, 0)
        self.assertIsNone(self.adapter.reasoning_context_planner)

    @mock.patch("infergrade.capabilities._load_suite_cases")
    def test_preserve_preparation_error_without_retry(self, load):
        load.side_effect = RuntimeError("missing image")
        with self.adapter.capability_server_session():
            self.assertEqual(str(self.plan([MMLU])[MMLU][2]), "missing image")
        load.assert_called_once()

    def test_no_lookahead_for_other_suites_or_non_reuse(self):
        self.assertEqual(self.plan([MMLU]), {})
        with self.adapter.capability_server_session():
            for ids in ([EXACT], [MMLU, "evalplus_mbpp"]):
                self.assertEqual(self.plan(ids), {})
            self.request.execution_mode = "local_container"
            self.assertEqual(self.plan([MMLU]), {})

    @mock.patch("infergrade.adapters.llama_cpp._stop_process")
    @mock.patch("infergrade.adapters.llama_cpp._wait_for_native_server_ready", return_value=("http://127.0.0.1:8123", 1))
    @mock.patch("infergrade.adapters.llama_cpp.subprocess.Popen")
    @mock.patch.object(LlamaCppAdapter, "_native_server_path", return_value="/bin/llama-server")
    def test_floor_growth_and_exact_buckets(self, server, popen, wait, stop):
        popen.return_value.poll.return_value = None
        ensure = self.adapter._ensure_capability_server_session
        model = os.path.join(self.root, "model.gguf")
        with self.adapter.capability_server_session():
            self.adapter._reasoning_context_floor = 6000
            first = ensure(self.request, model, 4096)
            self.assertEqual(first["ctx_size"], 8192)
            self.assertIs(ensure(self.request, model, 6000), first)
            self.assertEqual(ensure(self.request, model, 9000)["ctx_size"], 16384)
            for size in (32768, 65536, 131072, 4096):
                session = ensure(self.request, model, size, exact=True)
                self.assertEqual(session["ctx_size"], size)
                self.assertEqual(session["runtime_placement"]["requested_context_tokens"], size)

    def test_local_server_ignores_system_proxies_and_refuses_redirects(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread
        from urllib.error import HTTPError
        from infergrade.adapters.llama_cpp import _open_server_request

        paths = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                paths.append(self.path)
                self.send_response(302 if self.path == "/health" else 200)
                self.send_header("Location", "/unexpected")
                self.end_headers()

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            try:
                with mock.patch("urllib.request.getproxies", side_effect=AssertionError("proxy discovery")):
                    with self.assertRaises(HTTPError) as failure:
                        _open_server_request("http://127.0.0.1:%d/health" % server.server_port, timeout=2)
                self.assertEqual(failure.exception.code, 302)
                failure.exception.close()
                self.assertEqual(paths, ["/health"])
            finally:
                server.shutdown()
                thread.join()
