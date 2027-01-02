import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import http.client
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
import unittest
from urllib import error as urllib_error
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade.cache_control import managed_status

from infergrade.artifacts import (
    _download_remote_artifact,
    _download_with_bounded_curl,
    _install_cache_file_without_overwrite,
    _huggingface_token,
    CredentialSafeRedirect,
    artifact_cache_status,
    artifact_to_download_url,
    canonicalize_hf_artifact_reference,
    compute_file_sha256,
    ensure_min_free_space,
    prune_partial_artifacts,
    resolve_quant_artifact,
)
from infergrade import artifacts, cli, doctor, models, progress, runner, transport
from infergrade.adapters.base import BaseAdapter, DeploymentExecution
from infergrade.artifact_address import download_address
from infergrade.models import RunRequest
from infergrade.request import request_from_dict
from infergrade.worker import job


class ArtifactResolutionTests(unittest.TestCase):
    def test_redirect_credentials_only_remain_on_exact_hf_https_origin(self):
        from urllib.request import Request
        policy = CredentialSafeRedirect()
        request = Request("https://huggingface.co/model/resolve/main/model.gguf", headers={"Authorization":"Bearer synthetic-private-value","Range":"bytes=0-0"})
        for target in ["https://cdn.example/model", "https://huggingface.co:8443/model", "https://huggingface.co.evil.test/model"]:
            redirected = policy.redirect_request(request,None,302,"Found",{},target)
            self.assertIsNone(redirected.get_header("Authorization"))
            self.assertEqual(redirected.get_header("Range"),"bytes=0-0")
        redirected = policy.redirect_request(request,None,302,"Found",{},"https://huggingface.co:443/next")
        self.assertEqual(redirected.get_header("Authorization"),"Bearer synthetic-private-value")
        with self.assertRaises(urllib_error.HTTPError):
            policy.redirect_request(request,None,302,"Found",{},"http://cdn.example/model")

    def test_hf_login_token_file_is_origin_scoped_and_env_takes_precedence(self):
        with tempfile.TemporaryDirectory() as root:
            token = "hf_" + "a" * 30
            path = os.path.join(root, "token")
            with open(path, "w") as handle:
                handle.write(token + "\n")
            with mock.patch.dict(os.environ, {"HF_HOME":root}, clear=True):
                self.assertEqual(_huggingface_token("https://huggingface.co/repo"),token)
                self.assertIsNone(_huggingface_token("https://api.infergrade.com"))
                self.assertIsNone(_huggingface_token("http://huggingface.co/repo"))
                self.assertIsNone(_huggingface_token("https://huggingface.co:8443/repo"))
                self.assertIsNone(_huggingface_token("https://user@huggingface.co/repo"))
                with mock.patch.dict(os.environ, {"HF_TOKEN":"environment-priority"}):
                    self.assertEqual(_huggingface_token("https://huggingface.co/repo"),"environment-priority")
                with open(path, "w") as handle:
                    handle.write("hf_" + "a" * 5000)
                self.assertIsNone(_huggingface_token("https://huggingface.co/repo"))

    def test_explicit_hf_token_path_and_nonregular_file_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root,"credential")
            token = "hf_" + "b" * 30
            with open(path,"w") as handle:
                handle.write(token)
            with mock.patch.dict(os.environ,{"HF_TOKEN_PATH":path,"HF_HOME":"/unavailable"},clear=True):
                self.assertEqual(_huggingface_token("https://huggingface.co/repo"),token)
            if hasattr(os,"mkfifo"):
                fifo=os.path.join(root,"fifo")
                os.mkfifo(fifo)
                with mock.patch.dict(os.environ,{"HF_TOKEN_PATH":fifo},clear=True):
                    self.assertIsNone(_huggingface_token("https://huggingface.co/repo"))

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="infergrade-artifacts-")
        # Mocked downloads must never consume the developer's active HF login.
        self.credential_env = mock.patch.dict(os.environ, {
            "HF_TOKEN_PATH": os.path.join(self.tempdir.name, "no-active-hf-token"),
        })
        self.credential_env.start()
        self.addCleanup(self.credential_env.stop)
        self.cache_dir = os.path.join(self.tempdir.name, "cache")
        self.local_model = os.path.join(self.tempdir.name, "model.gguf")
        with open(self.local_model, "wb") as handle:
            handle.write(b"gguf-test-payload")
        self.local_sha = hashlib.sha256(b"gguf-test-payload").hexdigest()

    def tearDown(self):
        self.tempdir.cleanup()

    def test_local_artifact_resolution_verifies_sha(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=self.local_model,
            quant_artifact_sha256=self.local_sha,
        )
        resolved = resolve_quant_artifact(request)
        self.assertEqual(resolved.resolved_path, os.path.abspath(self.local_model))
        self.assertEqual(resolved.sha256, self.local_sha)
        self.assertFalse(resolved.cache_hit)

    def test_local_artifact_resolution_rejects_sha_mismatch(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=self.local_model,
            quant_artifact_sha256="deadbeef",
        )
        with self.assertRaises(ValueError):
            resolve_quant_artifact(request)

    def test_local_artifact_resolution_enforces_authorized_size(self):
        matching = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=self.local_model,
            quant_artifact_download_size_bytes=os.path.getsize(self.local_model),
        )
        self.assertEqual(resolve_quant_artifact(matching).size_bytes, os.path.getsize(self.local_model))
        matching.quant_artifact_download_size_bytes += 1
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            resolve_quant_artifact(matching)

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_remote_artifact_enforces_authorized_size_and_reserves_disk(self, download_mock):
        payload = b"authorized-remote-gguf"

        def write_download(_url, path, expected_size_bytes=None):
            self.assertEqual(expected_size_bytes, len(payload))
            with open(path, "wb") as handle:
                handle.write(payload)

        download_mock.side_effect = write_download
        request = RunRequest(
            model="example/model",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://example/model-GGUF/model.gguf",
            quant_artifact_revision="pinned-commit",
            quant_artifact_sha256=hashlib.sha256(payload).hexdigest(),
            quant_artifact_download_size_bytes=len(payload),
            quant_artifact_cache_dir=self.cache_dir,
        )
        with mock.patch("infergrade.artifacts.min_artifact_cache_free_bytes", return_value=500):
            with mock.patch("infergrade.artifacts.ensure_min_free_space") as free_space_mock:
                resolved = resolve_quant_artifact(request)
        self.assertEqual(resolved.size_bytes, len(payload))
        self.assertEqual(
            free_space_mock.call_args.args[1],
            len(payload) + 500,
        )

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_remote_artifact_rejects_download_smaller_than_authorized_size(self, download_mock):
        def write_short(_url, path, expected_size_bytes=None):
            with open(path, "wb") as handle:
                handle.write(b"short")

        download_mock.side_effect = write_short
        request = RunRequest(
            model="example/model",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://example/model-GGUF/model.gguf",
            quant_artifact_revision="pinned-commit",
            quant_artifact_sha256=hashlib.sha256(b"short").hexdigest(),
            quant_artifact_download_size_bytes=100,
            quant_artifact_cache_dir=self.cache_dir,
        )
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            resolve_quant_artifact(request)
        self.assertFalse(any(name.endswith("model.gguf") for name in os.listdir(self.cache_dir)))

    @mock.patch("infergrade.artifacts.open_artifact_request")
    def test_remote_transport_rejects_oversize_content_length_before_copy(self, urlopen_mock):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.headers = {"Content-Length": "4"}
        urlopen_mock.return_value = response
        destination = os.path.join(self.tempdir.name, "bounded.tmp")
        with self.assertRaisesRegex(RuntimeError, "size header mismatch"):
            _download_remote_artifact(
                "https://example.test/model.gguf",
                destination,
                expected_size_bytes=3,
            )
        response.read.assert_not_called()

    @mock.patch("infergrade.artifacts.subprocess.Popen")
    def test_curl_fallback_stream_is_bounded_by_runner(self, popen_mock):
        process = mock.MagicMock()
        process.stdin = io.BytesIO()
        process.stdout = io.BytesIO(b"four")
        process.stderr = io.BytesIO(b"")
        process.poll.return_value = 0
        popen_mock.return_value = process
        destination = os.path.join(self.tempdir.name, "bounded-curl.tmp")
        with self.assertRaisesRegex(RuntimeError, "exceeded authorized size"):
            _download_with_bounded_curl(
                "https://example.test/model.gguf",
                destination,
                expected_size_bytes=3,
            )
        process.terminate.assert_called_once_with()

    def _with_stand_in_curl(self, body, call):
        """`call` with a program in curl's place: its arguments, what it read on its standard input, and the result or the error."""
        folder = tempfile.mkdtemp(dir=self.tempdir.name)
        program = os.path.join(folder, "curl")
        with open(program, "w", encoding="utf-8") as handle:
            handle.write("#!%s\nimport json, os, sys\nfolder = os.path.dirname(os.path.abspath(__file__))\n%s" % (sys.executable, body))
        os.chmod(program, 0o755)
        with mock.patch.dict(os.environ, {"PATH": folder, "HF_TOKEN": "hf_" + "s" * 24}), \
                mock.patch.object(artifacts, "open_artifact_request", side_effect=urllib_error.URLError("ssl")):
            try:
                result = call()
            except Exception as exc:
                result = exc
        seen = os.path.join(folder, "seen.json")
        if not os.path.exists(seen):
            return None, None, result
        with open(seen, encoding="utf-8") as handle:
            return (*json.load(handle), result)

    def test_curl_gets_address_and_token_on_its_standard_input_alone(self):
        key = "made-up-signature"
        signed = 'https://huggingface.co/m.gguf?a="b\\c&Signature=%s' % key
        token = "hf_" + "s" * 24
        record = "json.dump([sys.argv[1:], sys.stdin.read()], open(os.path.join(folder, 'seen.json'), 'w'))\n"
        take = "out = sys.argv[sys.argv.index('-o') + 1] if '-o' in sys.argv else None\n(open(out, 'w') if out else sys.stdout).write('GGUF')\n"
        fail = "sys.exit('curl: (22) refused %s with %s' % (" + repr(signed) + ", " + repr(token) + "))\n"
        target = os.path.join(self.tempdir.name, "out.tmp")
        calls = {
            "any size": lambda: _download_remote_artifact(signed, target),
            "known size": lambda: _download_remote_artifact(signed, target, expected_size_bytes=4),
            "names": lambda: artifacts._fetch_huggingface_siblings("org/model"),
        }
        for name, call in calls.items():
            for failing in (False, True):
                with self.subTest(name, failing=failing):
                    answer = "print('{\"siblings\": [{\"rfilename\": \"m.gguf\"}]}')\n" if name == "names" else take
                    arguments, read, result = self._with_stand_in_curl(record + (fail if failing else answer), call)
                    self.assertEqual(arguments[0], "--disable")
                    self.assertEqual(arguments[arguments.index("-K") + 1], "-")
                    for secret in (key, token, "https://"):
                        self.assertNotIn(secret, " ".join(arguments))
                    address = "https://huggingface.co/api/models/org/model" if name == "names" else signed.replace("\\", "\\\\").replace('"', '\\"')
                    self.assertEqual(read, 'header = "Authorization: Bearer %s"\nurl = "%s"\n' % (token, address))
                    if failing:
                        shown = "".join(traceback.format_exception(type(result), result, result.__traceback__))
                        self.assertIn("curl failed while", str(result))
                        self.assertNotIn(key, shown)
                        self.assertNotIn(token, shown)
                    elif name == "names":
                        self.assertEqual(result, ["m.gguf"])
                    else:
                        self.assertIsNone(result)
                        with open(target, encoding="utf-8") as handle:
                            self.assertEqual(handle.read(), "GGUF")

    def test_curl_that_ends_before_it_reads_the_address_still_says_why(self):
        address = "https://example.test/m.gguf?pad=" + "x" * 1000000  # more than a pipe holds, so the writing always meets the end
        target = os.path.join(self.tempdir.name, "out.tmp")
        for size in (None, 4):
            with self.subTest(size=size):
                _, _, result = self._with_stand_in_curl("sys.exit('curl: (2) no library')\n", lambda: _download_remote_artifact(address, target, expected_size_bytes=size))
                self.assertEqual(str(result), "curl failed while downloading https://example.test/m.gguf: curl: (2) no library")

    def test_line_break_cannot_give_curl_another_option(self):
        with self.assertRaisesRegex(ValueError, "control character") as raised:
            artifacts._curl_config('https://example.test/m.gguf?Signature=made-up\noutput = "elsewhere"')
        self.assertNotIn("made-up", str(raised.exception))

    @mock.patch("infergrade.artifacts._install_cache_file_without_overwrite")
    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_concurrent_cache_winner_must_match_authorized_size(self, download_mock, install_mock):
        expected = b"small"

        def write_download(_url, path, expected_size_bytes=None):
            with open(path, "wb") as handle:
                handle.write(expected)

        def publish_larger_winner(tmp_path, cache_path):
            with open(cache_path, "wb") as handle:
                handle.write(b"larger-race-winner")
            return False

        download_mock.side_effect = write_download
        install_mock.side_effect = publish_larger_winner
        request = RunRequest(
            model="example/model",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://example/model-GGUF/model.gguf",
            quant_artifact_revision="pinned-commit",
            quant_artifact_download_size_bytes=len(expected),
            quant_artifact_cache_dir=self.cache_dir,
        )
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            resolve_quant_artifact(request)

    @mock.patch("infergrade.artifacts.open_artifact_request")
    def test_remote_artifact_resolution_downloads_to_cache(self, urlopen_mock):
        payload = b"remote-gguf"
        response_handle = tempfile.NamedTemporaryFile(delete=False)
        response_handle.write(payload)
        response_handle.close()
        urlopen_mock.return_value = open(response_handle.name, "rb")
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://bartowski/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m.gguf",
            quant_artifact_cache_dir=self.cache_dir,
        )
        try:
            resolved = resolve_quant_artifact(request)
        finally:
            os.unlink(response_handle.name)
        self.assertFalse(resolved.cache_hit)
        self.assertTrue(os.path.isfile(resolved.resolved_path))
        self.assertEqual(resolved.sha256, compute_file_sha256(resolved.resolved_path))
        self.assertTrue(resolved.resolved_path.startswith(self.cache_dir))
        installed = managed_status(self.cache_dir)["artifacts"]
        self.assertEqual(len(installed), 1)
        self.assertTrue(installed[0]["managed"])
        self.assertFalse(installed[0]["keep"])

    @mock.patch("infergrade.artifacts.open_artifact_request")
    def test_remote_artifact_resolution_expands_user_cache_dir(self, urlopen_mock):
        payload = b"remote-gguf"
        response_handle = tempfile.NamedTemporaryFile(delete=False)
        response_handle.write(payload)
        response_handle.close()
        urlopen_mock.return_value = open(response_handle.name, "rb")
        home_dir = os.path.join(self.tempdir.name, "home")
        os.makedirs(home_dir, exist_ok=True)
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            quant_artifact_cache_dir="~/.cache/infergrade/artifacts",
        )
        try:
            with mock.patch.dict(os.environ, {"HOME": home_dir}, clear=False):
                resolved = resolve_quant_artifact(request)
        finally:
            os.unlink(response_handle.name)
        self.assertTrue(resolved.resolved_path.startswith(os.path.join(home_dir, ".cache", "infergrade", "artifacts")))

    @mock.patch("infergrade.artifacts.open_artifact_request")
    def test_remote_artifact_resolution_uses_huggingface_token_env(self, urlopen_mock):
        payload = b"gated-remote-gguf"
        response_handle = tempfile.NamedTemporaryFile(delete=False)
        response_handle.write(payload)
        response_handle.close()
        urlopen_mock.return_value = open(response_handle.name, "rb")
        request = RunRequest(
            model="google/gemma-3-1b-it",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://google/gemma-3-1b-it-qat-q4_0-gguf/gemma-3-1b-it-q4_0.gguf",
            quant_artifact_cache_dir=self.cache_dir,
        )
        try:
            with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}, clear=False):
                resolved = resolve_quant_artifact(request)
        finally:
            os.unlink(response_handle.name)

        self.assertTrue(os.path.isfile(resolved.resolved_path))
        request_arg = urlopen_mock.call_args.args[0]
        self.assertEqual(request_arg.get_header("Authorization"), "Bearer hf_test_token")

    def test_hf_artifact_urls_expand_to_huggingface_resolve_urls(self):
        self.assertEqual(
            artifact_to_download_url(
                "hf://bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
            ),
            "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        )

    @mock.patch("infergrade.artifacts._fetch_huggingface_siblings")
    def test_canonicalize_hf_artifact_reference_fixes_case_mismatch(self, siblings_mock):
        siblings_mock.return_value = [
            "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            "Qwen2.5-7B-Instruct-Q5_K_M.gguf",
        ]
        corrected = canonicalize_hf_artifact_reference(
            "hf://bartowski/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m.gguf"
        )
        self.assertEqual(
            corrected,
            "hf://bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        )

    @mock.patch("infergrade.artifacts.compute_file_sha256", return_value="a" * 64)
    @mock.patch("infergrade.artifacts._fetch_huggingface_siblings")
    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_remote_artifact_resolution_retries_with_canonical_hf_path_on_404(
        self,
        download_mock,
        siblings_mock,
        _sha_mock,
    ):
        siblings_mock.return_value = ["Qwen2.5-7B-Instruct-Q4_K_M.gguf"]

        def side_effect(download_url, destination_path):
            if "qwen2.5-7b-instruct-q4_k_m.gguf" in download_url:
                raise RuntimeError("curl failed while downloading %s: 404" % download_url)
            with open(destination_path, "wb") as handle:
                handle.write(b"canonical-download")

        download_mock.side_effect = side_effect
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://bartowski/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m.gguf",
            quant_artifact_cache_dir=self.cache_dir,
        )
        resolved = resolve_quant_artifact(request)
        self.assertEqual(
            resolved.original_uri,
            "hf://bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        )
        self.assertIn("Qwen2.5-7B-Instruct-Q4_K_M.gguf", resolved.download_url)

    @mock.patch("infergrade.artifacts.subprocess.run")
    @mock.patch("infergrade.artifacts.shutil.which", return_value="/usr/bin/curl")
    @mock.patch("infergrade.artifacts.open_artifact_request", side_effect=urllib_error.URLError("ssl"))
    def test_remote_artifact_resolution_falls_back_to_curl(self, _urlopen_mock, _which_mock, run_mock):
        def fake_run(command, capture_output, text, input=None):
            destination_path = command[command.index("-o") + 1]
            # Verify the hardened curl invocation pins protocols to https so
            # a 30x redirect cannot downgrade the transfer to cleartext.
            self.assertEqual(command[1], "--disable")
            self.assertEqual(command[command.index("--proto") + 1], "=https")
            self.assertEqual(command[command.index("--proto-redir") + 1], "=https")
            self.assertEqual(input, 'url = "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"\n')
            with open(destination_path, "wb") as handle:
                handle.write(b"curl-download")
            return mock.Mock(returncode=0, stdout="", stderr="")

        run_mock.side_effect = fake_run
        request = RunRequest(
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            quant_artifact_cache_dir=self.cache_dir,
        )
        resolved = resolve_quant_artifact(request)
        self.assertTrue(os.path.isfile(resolved.resolved_path))
        self.assertEqual(resolved.sha256, compute_file_sha256(resolved.resolved_path))

    @mock.patch("infergrade.artifacts.subprocess.run")
    @mock.patch("infergrade.artifacts.shutil.which", return_value="/usr/bin/curl")
    @mock.patch("infergrade.artifacts.open_artifact_request", side_effect=urllib_error.URLError("ssl"))
    def test_remote_artifact_curl_fallback_keeps_hf_token_out_of_argv(self, _urlopen_mock, _which_mock, run_mock):
        def fake_run(command, capture_output, text, input=None):
            joined = " ".join(command)
            self.assertNotIn("hf_secret_token", joined)
            self.assertIn("-K", command)
            self.assertEqual(command[command.index("-K") + 1], "-")
            self.assertIn("Authorization: Bearer hf_secret_token", input or "")
            destination_path = command[command.index("-o") + 1]
            with open(destination_path, "wb") as handle:
                handle.write(b"curl-download")
            return mock.Mock(returncode=0, stdout="", stderr="")

        run_mock.side_effect = fake_run
        request = RunRequest(
            model="google/gemma-3-1b-it",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://google/gemma-3-1b-it-qat-q4_0-gguf/gemma-3-1b-it-q4_0.gguf",
            quant_artifact_cache_dir=self.cache_dir,
        )

        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secret_token"}, clear=False):
            resolved = resolve_quant_artifact(request)

        self.assertTrue(os.path.isfile(resolved.resolved_path))

    def test_artifact_cache_status_counts_completed_and_partial_files(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        completed_path = os.path.join(self.cache_dir, "abc-model.gguf")
        partial_path = os.path.join(self.cache_dir, "infergrade-artifact-old.tmp")
        with open(completed_path, "wb") as handle:
            handle.write(b"complete")
        with open(partial_path, "wb") as handle:
            handle.write(b"partial-download")

        with mock.patch.dict(os.environ, {"INFERGRADE_MIN_ARTIFACT_CACHE_FREE_GB": "0"}, clear=False):
            status = artifact_cache_status(self.cache_dir)

        self.assertEqual(status["artifact_count"], 1)
        self.assertEqual(status["artifact_bytes"], len(b"complete"))
        self.assertEqual(status["partial_count"], 1)
        self.assertEqual(status["partial_bytes"], len(b"partial-download"))
        self.assertEqual(status["total_count"], 2)

    def test_prune_partial_artifacts_leaves_completed_artifacts(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        completed_path = os.path.join(self.cache_dir, "abc-model.gguf")
        partial_path = os.path.join(self.cache_dir, "infergrade-artifact-old.tmp")
        with open(completed_path, "wb") as handle:
            handle.write(b"complete")
        with open(partial_path, "wb") as handle:
            handle.write(b"partial")
        stale_time = 1000000000
        os.utime(partial_path, (stale_time, stale_time))

        dry_run = prune_partial_artifacts(self.cache_dir, dry_run=True)
        self.assertEqual(dry_run["removed_count"], 1)
        self.assertTrue(os.path.exists(partial_path))

        pruned = prune_partial_artifacts(self.cache_dir)
        self.assertEqual(pruned["removed_count"], 1)
        self.assertTrue(os.path.exists(completed_path))
        self.assertFalse(os.path.exists(partial_path))

    def test_prune_partial_artifacts_skips_fresh_partials_by_default(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        partial_path = os.path.join(self.cache_dir, "infergrade-artifact-active.tmp")
        with open(partial_path, "wb") as handle:
            handle.write(b"active")

        pruned = prune_partial_artifacts(self.cache_dir)

        self.assertEqual(pruned["removed_count"], 0)
        self.assertTrue(os.path.exists(partial_path))

    def test_prune_partial_artifacts_allows_explicit_zero_age(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        partial_path = os.path.join(self.cache_dir, "infergrade-artifact-active.tmp")
        with open(partial_path, "wb") as handle:
            handle.write(b"active")

        pruned = prune_partial_artifacts(self.cache_dir, min_age_seconds=0)

        self.assertEqual(pruned["removed_count"], 1)
        self.assertFalse(os.path.exists(partial_path))

    def test_ensure_min_free_space_raises_before_download(self):
        usage = mock.Mock(free=1024)
        with mock.patch("infergrade.artifacts.shutil.disk_usage", return_value=usage):
            with self.assertRaises(RuntimeError) as caught:
                ensure_min_free_space(self.cache_dir, 2048, "artifact cache")
        self.assertIn("insufficient free disk space", str(caught.exception))

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_remote_artifact_resolution_checks_free_space_before_download(self, download_mock):
        usage = mock.Mock(free=1024)
        request = RunRequest(
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            quant_artifact_cache_dir=self.cache_dir,
        )
        with mock.patch.dict(os.environ, {"INFERGRADE_MIN_ARTIFACT_CACHE_FREE_GB": "1"}, clear=False):
            with mock.patch("infergrade.artifacts.shutil.disk_usage", return_value=usage):
                with self.assertRaises(RuntimeError):
                    resolve_quant_artifact(request)
        download_mock.assert_not_called()

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_remote_artifact_cache_hit_does_not_require_free_space_floor(self, download_mock):
        artifact_uri = "hf://TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
        filename = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
        cached_path = os.path.join(self.cache_dir, "28274df44091d453-%s" % filename)
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(cached_path, "wb") as handle:
            handle.write(b"cached-gguf")
        request = RunRequest(
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=artifact_uri,
            quant_artifact_filename=filename,
            quant_artifact_cache_dir=self.cache_dir,
        )
        usage = mock.Mock(free=1024)
        with mock.patch.dict(os.environ, {"INFERGRADE_MIN_ARTIFACT_CACHE_FREE_GB": "1"}, clear=False):
            with mock.patch("infergrade.artifacts.shutil.disk_usage", return_value=usage):
                resolved = resolve_quant_artifact(request)
        self.assertTrue(resolved.cache_hit)
        self.assertEqual(resolved.resolved_path, cached_path)
        download_mock.assert_not_called()

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_known_sha_reuses_artifact_cached_before_sha_was_known(self, download_mock):
        artifact_uri = "hf://bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
        filename = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
        payload = b"already-cached-four-gigabyte-model"
        expected_sha = hashlib.sha256(payload).hexdigest()

        unpinned_request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=artifact_uri,
            quant_artifact_filename=filename,
            quant_artifact_cache_dir=self.cache_dir,
        )
        with mock.patch("infergrade.artifacts._download_remote_artifact") as initial_download:
            def write_cached(_url, destination_path):
                with open(destination_path, "wb") as handle:
                    handle.write(payload)

            initial_download.side_effect = write_cached
            unpinned = resolve_quant_artifact(unpinned_request)

        pinned_request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=artifact_uri,
            quant_artifact_filename=filename,
            quant_artifact_sha256=expected_sha,
            quant_artifact_revision="main",
            quant_artifact_cache_dir=self.cache_dir,
        )
        pinned = resolve_quant_artifact(pinned_request)

        self.assertTrue(pinned.cache_hit)
        self.assertEqual(pinned.resolved_path, unpinned.resolved_path)
        self.assertEqual(pinned.sha256, expected_sha)
        self.assertEqual(sorted(name for name in os.listdir(self.cache_dir) if os.path.isfile(os.path.join(self.cache_dir, name))), [os.path.basename(unpinned.resolved_path)])
        download_mock.assert_not_called()

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_unpinned_hf_revisions_use_distinct_cache_entries(self, download_mock):
        artifact_uri = "hf://example/model-GGUF/model.gguf"
        payloads = [b"revision-a", b"revision-b"]

        def download_next(_url, path):
            with open(path, "wb") as handle:
                handle.write(payloads.pop(0))

        download_mock.side_effect = download_next
        resolved = []
        for revision in ("revision-a", "revision-b"):
            resolved.append(
                resolve_quant_artifact(
                    RunRequest(
                        model="example/model",
                        backend="llama.cpp",
                        tier="canary",
                        quant_artifact=artifact_uri,
                        quant_artifact_revision=revision,
                        quant_artifact_cache_dir=self.cache_dir,
                    )
                )
            )

        self.assertNotEqual(resolved[0].resolved_path, resolved[1].resolved_path)
        self.assertEqual(download_mock.call_count, 2)
        self.assertIn("/resolve/revision-a/", download_mock.call_args_list[0].args[0])
        self.assertIn("/resolve/revision-b/", download_mock.call_args_list[1].args[0])

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_revision_a_cache_does_not_satisfy_pinned_revision_b(self, download_mock):
        artifact_uri = "hf://example/model-GGUF/model.gguf"
        payload_a = b"revision-a"
        payload_b = b"revision-b"

        def download_for_revision(url, path):
            payload = payload_a if "/revision-a/" in url else payload_b
            with open(path, "wb") as handle:
                handle.write(payload)

        download_mock.side_effect = download_for_revision
        resolved_a = resolve_quant_artifact(
            RunRequest(
                model="example/model",
                backend="llama.cpp",
                tier="canary",
                quant_artifact=artifact_uri,
                quant_artifact_revision="revision-a",
                quant_artifact_cache_dir=self.cache_dir,
            )
        )
        resolved_b = resolve_quant_artifact(
            RunRequest(
                model="example/model",
                backend="llama.cpp",
                tier="canary",
                quant_artifact=artifact_uri,
                quant_artifact_revision="revision-b",
                quant_artifact_sha256=hashlib.sha256(payload_b).hexdigest(),
                quant_artifact_cache_dir=self.cache_dir,
            )
        )

        self.assertNotEqual(resolved_a.resolved_path, resolved_b.resolved_path)
        self.assertFalse(resolved_b.cache_hit)
        self.assertEqual(resolved_b.sha256, hashlib.sha256(payload_b).hexdigest())
        self.assertEqual(download_mock.call_count, 2)

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_known_sha_rejects_mismatched_uri_cached_artifact_without_redownload(self, download_mock):
        artifact_uri = "https://example.test/model.gguf"
        filename = "model.gguf"
        payload = b"cached-but-wrong"
        request_without_sha = RunRequest(
            model="example/model",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=artifact_uri,
            quant_artifact_filename=filename,
            quant_artifact_cache_dir=self.cache_dir,
        )
        with mock.patch("infergrade.artifacts._download_remote_artifact") as initial_download:
            def write_cached(_url, path):
                with open(path, "wb") as handle:
                    handle.write(payload)

            initial_download.side_effect = write_cached
            resolve_quant_artifact(request_without_sha)

        pinned_request = RunRequest(
            model="example/model",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=artifact_uri,
            quant_artifact_filename=filename,
            quant_artifact_sha256=hashlib.sha256(b"expected-other-bytes").hexdigest(),
            quant_artifact_cache_dir=self.cache_dir,
        )
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            resolve_quant_artifact(pinned_request)
        download_mock.assert_not_called()

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_known_sha_reuses_checksum_keyed_cache_entry(self, download_mock):
        artifact_uri = "https://example.test/legacy-model.gguf"
        filename = "legacy-model.gguf"
        payload = b"legacy-pinned-cache-entry"
        expected_sha = hashlib.sha256(payload).hexdigest()
        legacy_path = os.path.join(self.cache_dir, "%s-%s" % (expected_sha[:16], filename))
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(legacy_path, "wb") as handle:
            handle.write(payload)

        request = RunRequest(
            model="example/model",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=artifact_uri,
            quant_artifact_filename=filename,
            quant_artifact_sha256=expected_sha,
            quant_artifact_cache_dir=self.cache_dir,
        )
        resolved = resolve_quant_artifact(request)

        self.assertTrue(resolved.cache_hit)
        self.assertEqual(resolved.resolved_path, legacy_path)
        self.assertEqual(resolved.sha256, expected_sha)
        download_mock.assert_not_called()

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_checksum_keyed_cache_entry_is_rehashed_before_reuse(self, download_mock):
        filename = "legacy-model.gguf"
        expected_sha = hashlib.sha256(b"expected-bytes").hexdigest()
        legacy_path = os.path.join(self.cache_dir, "%s-%s" % (expected_sha[:16], filename))
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(legacy_path, "wb") as handle:
            handle.write(b"tampered-bytes")

        request = RunRequest(
            model="example/model",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="https://example.test/legacy-model.gguf",
            quant_artifact_filename=filename,
            quant_artifact_sha256=expected_sha,
            quant_artifact_cache_dir=self.cache_dir,
        )
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            resolve_quant_artifact(request)
        download_mock.assert_not_called()

    @mock.patch("infergrade.artifacts._download_remote_artifact")
    def test_distinct_pinned_versions_of_same_uri_keep_distinct_cache_entries(self, download_mock):
        artifact_uri = "https://example.test/versioned-model.gguf"
        payloads = [b"revision-one", b"revision-two"]

        def download_next(_url, path):
            with open(path, "wb") as handle:
                handle.write(payloads.pop(0))

        download_mock.side_effect = download_next
        resolved_paths = []
        for payload in (b"revision-one", b"revision-two"):
            request = RunRequest(
                model="example/model",
                backend="llama.cpp",
                tier="canary",
                quant_artifact=artifact_uri,
                quant_artifact_filename="versioned-model.gguf",
                quant_artifact_sha256=hashlib.sha256(payload).hexdigest(),
                quant_artifact_cache_dir=self.cache_dir,
            )
            resolved_paths.append(resolve_quant_artifact(request).resolved_path)

        self.assertNotEqual(resolved_paths[0], resolved_paths[1])
        self.assertTrue(all(os.path.isfile(path) for path in resolved_paths))
        self.assertEqual(download_mock.call_count, 2)

    def test_concurrent_cache_publish_does_not_overwrite_first_completed_file(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_path = os.path.join(self.cache_dir, "stable-model.gguf")
        losing_tmp_path = os.path.join(self.cache_dir, "infergrade-artifact-loser.tmp")
        with open(cache_path, "wb") as handle:
            handle.write(b"race-winner")
        with open(losing_tmp_path, "wb") as handle:
            handle.write(b"later-download")

        installed = _install_cache_file_without_overwrite(losing_tmp_path, cache_path)

        self.assertFalse(installed)
        with open(cache_path, "rb") as handle:
            self.assertEqual(handle.read(), b"race-winner")
        self.assertFalse(os.path.exists(losing_tmp_path))


class ArtifactSecurityHardeningTests(unittest.TestCase):
    """Cover the security-review hardening around hub-controlled run configs."""

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="infergrade-artifacts-sec-")
        self.cache_dir = os.path.join(self.tempdir.name, "cache")

    def tearDown(self):
        self.tempdir.cleanup()

    @mock.patch("infergrade.artifacts.open_artifact_request")
    def test_traversal_filename_is_rejected(self, urlopen_mock):
        # If a malicious hub supplies ../../../etc/passwd as the filename,
        # the runner must not write downloaded bytes outside the cache dir.
        urlopen_mock.return_value = mock.MagicMock()  # should never be called
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://bartowski/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m.gguf",
            quant_artifact_cache_dir=self.cache_dir,
            quant_artifact_filename="../../../../../etc/passwd",
        )
        with self.assertRaises(ValueError) as caught:
            resolve_quant_artifact(request)
        self.assertIn("quant_artifact_filename", str(caught.exception))
        urlopen_mock.assert_not_called()

    @mock.patch("infergrade.artifacts.open_artifact_request")
    def test_windows_separator_filename_is_rejected(self, urlopen_mock):
        urlopen_mock.return_value = mock.MagicMock()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://bartowski/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m.gguf",
            quant_artifact_cache_dir=self.cache_dir,
            quant_artifact_filename="..\\..\\Windows\\System32\\drivers\\etc\\hosts",
        )
        with self.assertRaises(ValueError):
            resolve_quant_artifact(request)
        urlopen_mock.assert_not_called()

    def test_plain_filename_is_preserved(self):
        # Positive control: a clean filename still flows through to disk.
        with mock.patch("infergrade.artifacts.open_artifact_request") as urlopen_mock:
            payload = b"clean-gguf"
            handle = tempfile.NamedTemporaryFile(delete=False)
            handle.write(payload)
            handle.close()
            urlopen_mock.return_value = open(handle.name, "rb")
            request = RunRequest(
                model="Qwen/Qwen2.5-7B-Instruct",
                backend="llama.cpp",
                tier="canary",
                quant_artifact="hf://bartowski/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m.gguf",
                quant_artifact_cache_dir=self.cache_dir,
                quant_artifact_filename="qwen2.5-7b-instruct-q4_k_m.gguf",
            )
            try:
                resolved = resolve_quant_artifact(request)
            finally:
                os.unlink(handle.name)
            self.assertTrue(resolved.resolved_path.startswith(self.cache_dir))
            self.assertTrue(resolved.resolved_path.endswith("qwen2.5-7b-instruct-q4_k_m.gguf"))

    @mock.patch("infergrade.artifacts.open_artifact_request")
    def test_cleartext_http_artifact_without_sha_is_rejected(self, urlopen_mock):
        # MITM on unpinned http:// downloads is the exact scenario we close.
        urlopen_mock.return_value = mock.MagicMock()
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="http://example.com/model.gguf",
            quant_artifact_cache_dir=self.cache_dir,
        )
        with self.assertRaises(ValueError) as caught:
            resolve_quant_artifact(request)
        self.assertIn("http://", str(caught.exception))
        urlopen_mock.assert_not_called()

    @mock.patch("infergrade.artifacts.open_artifact_request")
    def test_cleartext_http_artifact_with_pinned_sha_is_allowed(self, urlopen_mock):
        # A pinned SHA256 is a sufficient integrity check even over cleartext.
        payload = b"pinned-gguf-bytes"
        expected_sha = hashlib.sha256(payload).hexdigest()
        handle = tempfile.NamedTemporaryFile(delete=False)
        handle.write(payload)
        handle.close()
        urlopen_mock.return_value = open(handle.name, "rb")
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="http://example.com/model.gguf",
            quant_artifact_sha256=expected_sha,
            quant_artifact_cache_dir=self.cache_dir,
        )
        try:
            resolved = resolve_quant_artifact(request)
        finally:
            os.unlink(handle.name)
        self.assertEqual(resolved.sha256, expected_sha)
        self.assertTrue(resolved.resolved_path.startswith(self.cache_dir))


class AddressStandIn(BaseAdapter):
    """Stands in for the engine: canned numbers, no model."""

    backend_name = "llama.cpp"

    def resolve_version(self, simulate=True, request=None):
        return "stand-in"

    def run_deployment_profile(self, request, profile_id, progress_callback=None):
        return DeploymentExecution(profile_id=profile_id, metrics=self._simulate_metrics(request, profile_id), status="completed", artifacts={})


class ArtifactAddressTests(unittest.TestCase):
    """An address of a model file can carry a key, in its query or as a password. It is for the download alone."""

    KEY = "MADE-UP-KEY"
    PAYLOAD = b"gguf-test-payload"
    SIGNED = "https://bucket.example.com/models/m.gguf?X-Amz-Signature=MADE-UP-KEY#MADE-UP-KEY"
    CLEAN = "https://bucket.example.com/models/m.gguf"
    PRIVATE = ("hf://org/model/m.gguf?token=MADE-UP-KEY", "hf://org/model/m.gguf#MADE-UP-KEY", "hf://name:MADE-UP-KEY@org/model/m.gguf")

    def setUp(self):
        held = tempfile.TemporaryDirectory(prefix="infergrade-address-")
        self.addCleanup(held.cleanup)
        self.root = os.path.realpath(held.name)
        away = mock.patch.dict(os.environ, {"HF_TOKEN_PATH": os.path.join(self.root, "none"), "INFERGRADE_MIN_ARTIFACT_CACHE_FREE_GB": "0", "INFERGRADE_CONFIG_DIR": os.path.join(self.root, "config")})
        away.start()
        self.addCleanup(away.stop)
        self.asked = []

    def opened(self, request, context=None, timeout=None):
        self.asked.append(request if isinstance(request, str) else request.full_url)
        answer = io.BytesIO(self.PAYLOAD)
        answer.headers, answer.status = {}, 200
        return answer

    def request(self, address, **more):
        given = dict({"model": "org/model", "backend": "llama.cpp", "execution_mode": "local_container"}, **more.pop("run", {}))
        weights = dict({"uri": address, "sha256": hashlib.sha256(self.PAYLOAD).hexdigest()}, **more.pop("weights", {}))
        return request_from_dict({"run": dict({"capability": "none", "deployment_profiles": ["interactive_chat_v1"], "output_dir": os.path.join(self.root, "run")}, **given),
                                  "artifacts": {"quantized_weights": weights}, "runtime": {"artifact_cache_dir": os.path.join(self.root, "cache"), "backend_image": "example/image:1"}}, simulate=False)

    def run_whole(self, address, opened=None, **more):
        """A whole run with stand-ins for the engine and the network. What it returned or raised, and what it said."""
        said = []
        with mock.patch.object(runner, "get_adapter", return_value=AddressStandIn()), mock.patch.object(runner, "resolve_runtime_lock", return_value=None), \
                mock.patch.object(artifacts, "open_artifact_request", opened or self.opened):
            try:
                result = runner.run_infergrade(self.request(address, **more), emit_progress=said.append)
            except Exception as error:
                result = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        return result, "\n".join(said)

    def holds(self, text):
        """Whether the key is in it, also in lower case or with other separators, as names and ids are made."""
        def plain(said):
            return re.sub(r"[^a-z0-9]", "", said.lower())
        return plain(self.KEY) in plain(text if isinstance(text, str) else json.dumps(text))

    def places_of_the_key(self):
        found = []
        for folder, _, names in os.walk(self.root):
            for name in names:
                with open(os.path.join(folder, name), "rb") as handle:
                    if self.holds(name) or self.holds(handle.read().decode("latin1")):
                        found.append(os.path.relpath(os.path.join(folder, name), self.root))
        return sorted(found)

    def test_a_key_in_the_address_is_used_for_the_download_and_kept_and_said_nowhere(self):
        result, said = self.run_whole(self.SIGNED)
        self.assertIsInstance(result, dict, result)
        self.assertEqual(self.asked, [self.SIGNED])  # the download itself has the whole address
        self.assertEqual((self.places_of_the_key(), self.KEY in json.dumps(result), self.KEY in said), ([], False, False))
        with open(os.path.join(self.root, "run", "summary.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["artifact_uri"], self.CLEAN)
        with open(os.path.join(self.root, "run", "artifacts", "receipts", "artifact_resolution.json"), encoding="utf-8") as handle:
            receipt = json.load(handle)
        self.assertEqual((receipt["original_uri"], receipt["download_url"]), (self.CLEAN, self.CLEAN))

    def test_a_bundle_of_an_earlier_version_is_sent_without_the_key(self):
        self.run_whole(self.SIGNED)
        self.assertNotIn(self.KEY, json.dumps(transport.bundle_payload(os.path.join(self.root, "run"))))
        for name in ("summary.json", "results/interactive_chat_v1.json"):  # as 0.4.3 wrote them
            path = os.path.join(self.root, "run", name)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn(self.CLEAN, text)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text.replace(self.CLEAN, self.SIGNED))
        sent = json.dumps(transport.bundle_payload(os.path.join(self.root, "run")))
        self.assertEqual((self.KEY in sent, sent.count(self.CLEAN)), (False, 2))

    def test_an_earlier_bundle_of_a_private_hf_reference_is_sent_without_the_key(self):
        for number, address in enumerate(self.PRIVATE):
            with self.subTest(address), contextlib.ExitStack() as earlier:
                # A run as 0.4.3 made it: nothing cut, nothing refused.
                for module, name, stand_in in ((models, "shown_address", lambda given: given), (artifacts, "shown_address", lambda given: given), (artifacts, "require_fetchable", lambda given: None)):
                    earlier.enter_context(mock.patch.object(module, name, stand_in))
                folder = os.path.join(self.root, "run-%d" % number)
                result, _ = self.run_whole(address, run={"output_dir": folder})
                self.assertIsInstance(result, dict, result)
                self.assertTrue([place for place in self.places_of_the_key() if place.startswith("run-%d" % number)])
            sent = transport.bundle_payload(folder)
            self.assertFalse(self.holds(sent), json.dumps(sent, indent=1))
            artifact = sent["results"][0]["ontology"]["artifact"]
            self.assertEqual((artifact["artifact_uri"], sent["summary"]["artifact_uri"]), ("hf://org/model/m.gguf",) * 2)
            self.assertEqual(sent["results"][0]["ontology"]["benchmark_subject"]["artifact_id"], artifact["artifact_id"])

    def test_a_private_hf_reference_is_refused_before_it_is_resolved(self):
        for number, address in enumerate((*self.PRIVATE, "hf:///name:%s@org/model/m.gguf" % self.KEY, "hf://name:a/%s@org/model/m.gguf" % self.KEY,
                                          "HF://org/model/m.gguf?token=%s" % self.KEY, "file:///models/m.gguf?token=%s" % self.KEY, "s3://bucket/m.gguf?sig=%s" % self.KEY)):
            with self.subTest(address):
                result, said = self.run_whole(address, run={"output_dir": os.path.join(self.root, "run-%d" % number)})
                self.assertIn("The model file's", str(result))
                self.assertEqual((self.asked, self.holds(result), self.holds(said), self.places_of_the_key()), ([], False, False, []), result)

    def test_a_plain_hf_reference_works_also_with_a_revision(self):
        for number, (reference, revision, asked) in enumerate((("hf://org/model/m.gguf", None, "org/model/resolve/main/m.gguf"), ("hf://org/model/q4/my m.gguf", "a" * 40, "org/model/resolve/%s/q4/my%%20m.gguf" % ("a" * 40)),
                                                               ("hf://org/model@v1/m.gguf", None, "org/model@v1/resolve/main/m.gguf"))):
            result, _ = self.run_whole(reference, run={"output_dir": os.path.join(self.root, "run-%d" % number)}, weights={"revision": revision, "sha256": None})
            self.assertIsInstance(result, dict, result)
            self.assertEqual(self.asked[-1], "https://huggingface.co/" + asked)
            with open(os.path.join(self.root, "run-%d" % number, "summary.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["artifact_uri"], reference)

    def test_a_model_that_is_named_by_an_address_is_kept_without_its_key(self):
        result, _ = self.run_whole("hf://org/model/m.gguf", run={"model": "https://huggingface.co/org/model?token=%s" % self.KEY})
        self.assertIsInstance(result, dict, result)
        self.assertEqual(self.places_of_the_key(), [])

    def test_a_failed_job_reports_no_part_of_an_address_or_a_token(self):
        away = "https://cdn.example.com/m.gguf?Signature=%s" % self.KEY
        tokens = {"api_token": "made-up-api-token", "run_token": "made-up-run-token"}
        hf = "hf_" + "m" * 24
        everything = "%s; the value %s; Bearer %s; %s; %s" % (away, self.KEY, hf, *tokens.values())
        failures = ((self.SIGNED, urllib_error.URLError("no route to %s" % away)), (self.SIGNED, urllib_error.HTTPError(away, 403, "Forbidden for %s" % everything, {}, None)),
                    (self.SIGNED, OSError("An error of another kind: " + everything)), (self.SIGNED, None), *((address, None) for address in self.PRIVATE), ("https://user:%s@example.com/m.gguf" % self.KEY, None))
        for number, (address, error) in enumerate(failures):
            for preflight in (True, False):
                with self.subTest(address=address, error=str(error), preflight=preflight):
                    sent, said = [], []
                    config = {"run_config_id": "rc", "request": {"run": {"model": "org/model", "backend": "llama.cpp", "tier": "canary", "execution_mode": "local_container", "capability": "none", "deployment_profiles": ["interactive_chat_v1"]},
                                                                "artifacts": {"quantized_weights": {"uri": address, "sha256": "1" * 64}}, "runtime": {"artifact_cache_dir": os.path.join(self.root, "cache"), "backend_image": "example/image:1"}}}

                    def hub(api_url, path, method="GET", payload=None, **more):
                        sent.append([path, payload])
                        return 200, config if path == "/run-configs/rc" else {"ok": True, "runner": {"runner_id": "worker", "status": "ready"}}

                    opened = mock.Mock(side_effect=error) if error else self.opened
                    passed = {"ok": True, "checks": []}

                    def checked(request, api_url):
                        found = doctor._artifact_reference_check(request)
                        return {"ok": found["status"] != "error", "checks": [found]} if preflight else passed
                    folder = "run-%d-%s" % (number, preflight)
                    with mock.patch.dict(os.environ, {"INFERGRADE_DESKTOP_EVENTS": "1", "HF_TOKEN": hf}), mock.patch.object(transport, "_json_request", hub), mock.patch.object(job, "run_doctor", checked), \
                            mock.patch.object(job, "resolve_worker_output_dir", return_value=os.path.join(self.root, folder)), mock.patch.object(artifacts.shutil, "which", return_value=None), \
                            mock.patch.object(runner, "get_adapter", return_value=AddressStandIn()), mock.patch.object(runner, "resolve_runtime_lock", return_value=None), \
                            mock.patch.object(artifacts, "open_artifact_request", opened), mock.patch.object(doctor, "open_artifact_request", opened):
                        result = job.execute_run_job("http://127.0.0.1:1", {"run_id": "run_x", "run_config_id": "rc"}, "worker", emit_progress=said.append, **tokens)
                    self.assertFalse(result["completed"])
                    failed = [payload for path, payload in sent if path.endswith("/fail")]
                    self.assertEqual(len(failed), 1, sent)
                    self.assertRegex(json.dumps(failed), "artifact_download_failed|The model file's|An error of another kind|no route to")
                    record = ""
                    if os.path.isfile(os.path.join(self.root, folder, "progress.json")):
                        with open(os.path.join(self.root, folder, "progress.json"), encoding="utf-8") as handle:
                            record = handle.read()
                    for held in (failed, result, said, [payload for _, payload in sent], self.places_of_the_key()):
                        self.assertFalse(self.holds(held), held)
                    for secret in (hf, *tokens.values()):
                        self.assertNotIn(secret, json.dumps([failed, result, said]) + (record if secret == hf else ""))

    def test_an_address_with_a_password_or_that_is_none_is_refused_and_not_repeated(self):
        for number, address in enumerate(("https://user:%s@example.com:443/m.gguf", "https://%s@example.com/m.gguf", "https://example.com:%s/m.gguf", "https://user:a/%s@example.com/m.gguf", "https://example.com/m.gguf?token=%s x")):
            with self.subTest(address):
                result, said = self.run_whole(address % self.KEY, run={"output_dir": os.path.join(self.root, "run-%d" % number)})
                self.assertIn("The model file's address", result)
                self.assertEqual((self.asked, self.KEY in result, self.KEY in said, self.places_of_the_key()), ([], False, False, []))

    def test_a_failed_download_quotes_no_address(self):
        away = "https://cdn.example.com/m.gguf?Signature=%s" % self.KEY  # where a server sends the download on to
        errors = (http.client.InvalidURL("nonnumeric port: '%s@example.com'" % self.KEY), urllib_error.URLError("no route to %s" % away),
                  urllib_error.HTTPError(away, 302, "Found - Redirection to url '%s' is not allowed" % away, {}, None))
        for number, error in enumerate(errors):
            for curl in (None, "curl"):
                for size in (None, len(self.PAYLOAD)):
                    with self.subTest(error=str(error), curl=curl, size=size):
                        done = subprocess.CompletedProcess([], 22, "", "curl: (22) no answer from %s" % away)
                        process = mock.Mock(stdout=io.BytesIO(b""), stderr=io.BytesIO(done.stderr.encode()), **{"wait.return_value": 22, "poll.return_value": 22})
                        folder = os.path.join(self.root, "run-%d-%s-%s" % (number, curl, size))
                        with mock.patch.object(artifacts.shutil, "which", return_value=curl), mock.patch.object(artifacts, "subprocess", mock.Mock(PIPE=-1, DEVNULL=-3, **{"run.return_value": done, "Popen.return_value": process})):
                            result, said = self.run_whole(self.SIGNED, mock.Mock(side_effect=error), run={"output_dir": folder}, weights={"download_size_bytes": size})
                        self.assertIsInstance(result, str)
                        self.assertEqual((self.KEY in result, self.KEY in said, self.places_of_the_key()), (False, False, []), result)

    def test_doctor_asks_the_whole_address_and_shows_none_of_the_key(self):
        for answer in (self.opened, mock.Mock(side_effect=urllib_error.URLError("no route to %s" % self.SIGNED)), mock.Mock(side_effect=urllib_error.HTTPError(self.SIGNED, 302, "to url '%s'" % self.SIGNED, {}, None))):
            with mock.patch.object(doctor, "open_artifact_request", answer):
                self.assertNotIn(self.KEY, json.dumps(doctor._artifact_reference_check(self.request(self.SIGNED))))
        self.assertEqual(self.asked, [self.SIGNED])
        self.assertNotIn(self.KEY, json.dumps(doctor._artifact_reference_check(self.request("https://user:%s@example.com/m.gguf" % self.KEY))))

    BARE = "MADE-UP-KEY-that-is-long"  # as a signature is

    def errors_that_quote_the_value_alone(self):
        signed = "https://bucket.example.com/models/m.gguf?X-Amz-Signature=%s" % self.BARE
        return signed, (urllib_error.URLError("the signature %s was refused" % self.BARE), urllib_error.URLError(OSError(22, "refused %s" % self.BARE)), OSError("the signature %s was refused" % self.BARE),
                        PermissionError(13, "refused %s" % self.BARE, "/%s" % self.BARE), urllib_error.HTTPError(signed, 403, "%s was refused" % self.BARE, {}, None), ConnectionResetError(54, signed))

    def test_doctor_shows_no_part_of_an_address_that_an_error_quotes_alone(self):
        signed, errors = self.errors_that_quote_the_value_alone()
        request = self.request(signed)
        for error in errors:
            with self.subTest(repr(error)), mock.patch.object(doctor, "open_artifact_request", side_effect=error):
                found = doctor._artifact_reference_check(request)
                self.assertEqual((found["status"], self.holds(found)), ("error", False), found)
                self.assertRegex(found["details"]["error"], "withheld|%s$" % re.escape(self.CLEAN))  # what is left still says what happened
                out = io.StringIO()
                with mock.patch.object(cli, "_request_for_doctor", return_value=request), mock.patch.object(doctor, "_execution_mode_guidance_checks", return_value=[]), contextlib.redirect_stdout(out):
                    self.assertEqual(cli.main(["doctor", "--json"]), 1)  # as a person asks for it
                self.assertIn("quant_artifact", out.getvalue())
                self.assertFalse(self.holds(out.getvalue()))

    def test_a_run_raises_the_same_error_without_what_it_quotes(self):
        signed, errors = self.errors_that_quote_the_value_alone()
        for number, error in enumerate(errors):
            for curl in (None, "curl"):
                with self.subTest(repr(error), curl=curl):
                    kind, codes, folder = type(error), (getattr(error, "errno", None), getattr(error, "code", None)), os.path.join(self.root, "run-%d-%s" % (number, curl))
                    asked, done = [], subprocess.CompletedProcess([], 22, "", "curl: (22) refused %s" % self.BARE)
                    with mock.patch.object(runner, "get_adapter", return_value=AddressStandIn()), mock.patch.object(runner, "resolve_runtime_lock", return_value=None), \
                            mock.patch.object(artifacts, "open_artifact_request", side_effect=error), mock.patch.object(artifacts.shutil, "which", return_value=curl), \
                            mock.patch.object(artifacts.subprocess, "run", side_effect=lambda command, **more: asked.append(more.get("input")) or self.assertNotIn(self.KEY, " ".join(command)) or done), self.assertRaises(Exception) as raised:
                        runner.run_infergrade(self.request(signed, run={"output_dir": folder}), emit_progress=asked.append)
                    found = raised.exception
                    if curl and isinstance(error, urllib_error.URLError):
                        self.assertIn('url = "%s"\n' % signed, asked)  # curl had the whole address, and only its own words are cleaned
                        self.assertIn("curl failed while downloading %s: curl: (22) refused [withheld]" % self.CLEAN, str(found))
                    else:
                        self.assertIs(found, error)
                        self.assertEqual((type(found), (getattr(found, "errno", None), getattr(found, "code", None))), (kind, codes))
                    self.assertFalse(self.holds("".join(traceback.format_exception(type(found), found, found.__traceback__)) + repr(found) + str(vars(found))), repr(found))
                    self.assertEqual(self.places_of_the_key(), [])

    def test_two_files_that_differ_only_behind_the_question_mark_are_two_files(self):
        for name in ("a", "b", "a"):
            with mock.patch.object(artifacts, "open_artifact_request", self.opened):
                artifacts.resolve_quant_artifact(self.request("https://example.com/download?file=%s" % name, weights={"sha256": None}))
        self.assertEqual(self.asked, ["https://example.com/download?file=a", "https://example.com/download?file=b"])
        one, other = (progress.request_fingerprint(self.request("https://example.com/download?file=%s" % name)) for name in "ab")
        self.assertNotEqual(one, other)

    def test_any_other_reference_stays_as_it_is(self):
        for reference in ("hf://org/repo/m.gguf", "/models/a#1?.gguf", "file:///models/m.gguf", "hf://org/model@v1/m.gguf", "https://huggingface.co/org/repo/resolve/main/m@1.gguf", None):
            request = RunRequest(model="org/model", backend="llama.cpp", tier="canary", quant_artifact=reference)
            self.assertEqual((request.quant_artifact, download_address(request)), (reference, reference))
        request.quant_artifact = "/models/m.gguf"  # set later
        self.assertEqual(download_address(request), "/models/m.gguf")

    def test_a_published_run_config_has_no_key(self):
        said, sent = io.StringIO(), mock.Mock(return_value={})
        with mock.patch.object(cli, "publish_run_config", sent), contextlib.redirect_stderr(said), contextlib.redirect_stdout(said):
            cli.main(["publish-run-config", "--api-url", "https://hub.example.com", "--name", "n", "--model", "org/model", "--backend", "llama.cpp", "--tier", "canary", "--quant-artifact", self.SIGNED])
        self.assertIn(self.CLEAN, str(sent.call_args))
        self.assertNotIn(self.KEY, str(sent.call_args) + said.getvalue())
        self.assertIn("Only the scheme, host and path", said.getvalue())


if __name__ == "__main__":
    unittest.main()
