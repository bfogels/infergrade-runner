import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import os
import sys
import tempfile
import unittest
from unittest import mock
from urllib import error as urllib_error
from urllib import request as urllib_request

sys.path.insert(0, "python/runner-core/src")

from infergrade import __version__
from infergrade.doctor import collect_runner_diagnostics, run_doctor
from infergrade.models import RunRequest
from with_linux_servers import setUpModule, tearDownModule  # noqa: E402,F401


class DoctorTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="infergrade-doctor-")
        self.env_patch = mock.patch.dict(os.environ, {"INFERGRADE_RUNTIME_CACHE_DIR": self.tempdir.name, "HF_TOKEN_PATH":os.path.join(self.tempdir.name,"no-hf-token")})
        self.env_patch.start()
        # Readiness transport is mocked here; redirect policy has separate tests.
        self.artifact_transport = mock.patch("infergrade.doctor.open_artifact_request", side_effect=lambda *args, **kwargs: urllib_request.urlopen(*args, **kwargs))
        self.artifact_transport.start()
        self.addCleanup(self.artifact_transport.stop)

    def tearDown(self):
        self.env_patch.stop()
        self.tempdir.cleanup()

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_zero_config_doctor_checks_native_runtime_on_apple_silicon(self, which_mock, capture_environment_mock):
        capture_environment_mock.return_value = {
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
            "accelerator_model": "Apple M1 Pro",
        }
        which_mock.return_value = None

        report = run_doctor()

        checks = {item["id"]: item for item in report["checks"]}
        self.assertFalse(report["ok"])
        self.assertEqual(checks["llama_cli_native"]["status"], "error")
        self.assertEqual(checks["llama_server_native"]["status"], "error")
        self.assertEqual(checks["apple_silicon_native_runtime"]["status"], "ok")

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.subprocess.run")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_zero_config_doctor_requires_native_runtime_with_docker_optional(self, which_mock, run_mock, capture_environment_mock):
        capture_environment_mock.return_value = {"hardware_class": "nvidia_gpu", "accelerator_api": "cuda"}
        which_mock.side_effect = lambda name: "/usr/bin/docker" if name == "docker" else None
        report = run_doctor()
        checks = {item["id"]: item for item in report["checks"]}
        self.assertFalse(report["ok"])
        self.assertEqual(checks["llama_cli_native"]["status"], "error")
        self.assertEqual(checks["optional_container_runtime"]["status"], "info")
        self.assertNotIn("docker_daemon", checks)
        run_mock.assert_not_called()

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.urllib_request.urlopen")
    @mock.patch("infergrade.doctor.shutil.which")
    @mock.patch("infergrade.doctor.subprocess.run")
    def test_doctor_reports_ready_remote_run(self, run_mock, which_mock, urlopen_mock, capture_environment_mock):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "accelerator_type": "unknown",
            "accelerator_count": 0,
            "hardware_id": "hw_test",
        }
        which_mock.side_effect = lambda name: "/usr/bin/%s" % name if name in ("docker", "curl") else None

        def fake_run(command, capture_output, text):
            if command[:2] == ["docker", "info"]:
                return mock.Mock(returncode=0, stdout="Server Version: 26.0.0", stderr="")
            if command[:3] == ["docker", "image", "inspect"]:
                return mock.Mock(returncode=0, stdout="[]", stderr="")
            raise AssertionError("Unexpected command: %r" % (command,))

        run_mock.side_effect = fake_run
        response = mock.MagicMock()
        response.read.return_value = b'{"ok": true}'
        response.status = 206
        response.headers = {"Content-Range": "bytes 0-0/1024"}
        urlopen_mock.return_value.__enter__.return_value = response

        request = RunRequest(
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            quant_artifact_cache_dir=os.path.join(self.tempdir.name, "cache"),
            quant_artifact_download_size_bytes=1024,
            backend_image="infergrade-llama-cpp:local",
            output_dir=os.path.join(self.tempdir.name, "runs", "tiny"),
            execution_mode="local_container",
            run_config_id="rcfg_test",
        )
        report = run_doctor(request=request, api_url="http://localhost:8000")
        self.assertTrue(report["ok"])
        self.assertEqual(report["error_count"], 0)
        statuses = {item["id"]: item["status"] for item in report["checks"]}
        self.assertEqual(statuses["api_health"], "ok")
        self.assertEqual(statuses["docker_daemon"], "ok")
        self.assertEqual(statuses["backend_image"], "ok")
        self.assertEqual(statuses["quant_artifact"], "ok")
        self.assertEqual(statuses["artifact_cache_dir"], "ok")
        self.assertEqual(statuses["output_dir"], "ok")
        checks = {item["id"]: item for item in report["checks"]}
        self.assertIn("free_bytes", checks["artifact_cache_dir"]["details"])
        self.assertIn("total_bytes", checks["artifact_cache_dir"]["details"])
        self.assertIn("min_required_free_bytes", checks["output_dir"]["details"])
        self.assertEqual(checks["quant_artifact"]["message"], "Remote quant artifact is reachable.")
        self.assertEqual(checks["quant_artifact"]["details"]["declared_size_bytes"], 1024)
        self.assertNotIn("download_url", checks["quant_artifact"]["details"])

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.urllib_request.urlopen")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_fails_before_download_when_remote_artifact_is_missing(
        self,
        which_mock,
        urlopen_mock,
        capture_environment_mock,
    ):
        capture_environment_mock.return_value = {
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
        }
        which_mock.side_effect = lambda name: "/opt/homebrew/bin/%s" % name if name in ("llama-cli", "llama-server", "curl") else None
        urlopen_mock.side_effect = urllib_error.HTTPError(
            "https://huggingface.co/model.gguf",
            404,
            "Not Found",
            {},
            None,
        )
        request = RunRequest(
            model="google/gemma-4-12b-it",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://publisher/gemma-4-12b-it-GGUF/gemma-4-12b-it-Q4_K_M.gguf",
            quant_artifact_cache_dir=os.path.join(self.tempdir.name, "cache"),
            output_dir=os.path.join(self.tempdir.name, "runs", "gemma"),
            execution_mode="local_native",
            simulate=False,
        )

        report = run_doctor(request=request)

        check = {item["id"]: item for item in report["checks"]}["quant_artifact"]
        self.assertFalse(report["ok"])
        self.assertEqual(check["status"], "error")
        self.assertEqual(check["details"]["http_status"], 404)
        self.assertNotIn("?", check["details"]["probe_url"])

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.urllib_request.urlopen")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_rejects_remote_artifact_size_drift(
        self,
        which_mock,
        urlopen_mock,
        capture_environment_mock,
    ):
        capture_environment_mock.return_value = {
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
        }
        which_mock.side_effect = lambda name: "/opt/homebrew/bin/%s" % name if name in ("llama-cli", "llama-server", "curl") else None
        response = mock.MagicMock()
        response.status = 206
        response.headers = {"Content-Range": "bytes 0-0/2048"}
        urlopen_mock.return_value.__enter__.return_value = response
        request = RunRequest(
            model="Qwen/Qwen3.5-4B",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://publisher/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf",
            quant_artifact_download_size_bytes=1024,
            quant_artifact_cache_dir=os.path.join(self.tempdir.name, "cache"),
            output_dir=os.path.join(self.tempdir.name, "runs", "qwen"),
            execution_mode="local_native",
            simulate=False,
        )

        report = run_doctor(request=request)

        check = {item["id"]: item for item in report["checks"]}["quant_artifact"]
        self.assertFalse(report["ok"])
        self.assertEqual(check["message"], "Remote quant artifact size does not match the reviewed catalog.")
        self.assertEqual(check["details"]["expected_size_bytes"], 1024)
        self.assertEqual(check["details"]["declared_size_bytes"], 2048)

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.urllib_request.urlopen")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_uses_exact_sized_cached_artifact_offline(
        self,
        which_mock,
        urlopen_mock,
        capture_environment_mock,
    ):
        capture_environment_mock.return_value = {
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
        }
        which_mock.side_effect = lambda name: "/opt/homebrew/bin/%s" % name if name in ("llama-cli", "llama-server", "curl") else None
        cache_dir = os.path.join(self.tempdir.name, "cache")
        os.makedirs(cache_dir)
        filename = "Qwen3.5-4B-Q4_K_M.gguf"
        with open(os.path.join(cache_dir, "digest-%s" % filename), "wb") as handle:
            handle.write(b"cached")
        request = RunRequest(
            model="Qwen/Qwen3.5-4B",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://publisher/Qwen3.5-4B-GGUF/%s" % filename,
            quant_artifact_filename=filename,
            quant_artifact_download_size_bytes=6,
            quant_artifact_cache_dir=cache_dir,
            output_dir=os.path.join(self.tempdir.name, "runs", "qwen"),
            execution_mode="local_native",
            simulate=False,
        )

        report = run_doctor(request=request)

        check = {item["id"]: item for item in report["checks"]}["quant_artifact"]
        self.assertTrue(report["ok"])
        self.assertTrue(check["details"]["cache_hit"])
        urlopen_mock.assert_not_called()

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_fails_when_local_artifact_missing_and_docker_absent(self, which_mock, capture_environment_mock):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "accelerator_type": "unknown",
            "accelerator_count": 0,
            "hardware_id": "hw_test",
        }
        which_mock.side_effect = lambda name: None
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=os.path.join(self.tempdir.name, "missing.gguf"),
            backend_image="infergrade-llama-cpp:local",
            execution_mode="local_container",
        )
        report = run_doctor(request=request)
        self.assertFalse(report["ok"])
        statuses = {item["id"]: item["status"] for item in report["checks"]}
        self.assertEqual(statuses["docker_cli"], "error")
        self.assertEqual(statuses["quant_artifact"], "error")

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_flags_apple_silicon_container_real_run_as_cpu_fallback(self, which_mock, capture_environment_mock):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
            "accelerator_type": "gpu",
            "accelerator_count": 1,
            "hardware_id": "hw_test",
        }
        which_mock.side_effect = lambda name: None
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            execution_mode="local_container",
            simulate=False,
        )
        report = run_doctor(request=request)
        statuses = {item["id"]: item["status"] for item in report["checks"]}
        self.assertEqual(statuses["apple_silicon_local_container"], "error")

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_checks_native_llama_binaries_for_local_native(self, which_mock, capture_environment_mock):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
            "accelerator_type": "gpu",
            "accelerator_count": 1,
            "hardware_id": "hw_test",
        }
        which_mock.side_effect = lambda name: "/opt/homebrew/bin/%s" % name if name in ("llama-cli", "llama-server") else None
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=os.path.join(self.tempdir.name, "missing.gguf"),
            execution_mode="local_native",
            simulate=False,
        )
        report = run_doctor(request=request)
        statuses = {item["id"]: item["status"] for item in report["checks"]}
        self.assertEqual(statuses["llama_cli_native"], "ok")
        self.assertEqual(statuses["llama_server_native"], "ok")
        checks = {item["id"]: item for item in report["checks"]}
        self.assertIn(checks["llama_cli_native"]["details"]["version_status"], ("detected", "unknown"))

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.selected_llama_cpp_runtime")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_does_not_hide_stale_saved_runtime_behind_path_binary(
        self,
        which_mock,
        selected_runtime_mock,
        capture_environment_mock,
    ):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
            "accelerator_type": "gpu",
            "accelerator_count": 1,
            "hardware_id": "hw_test",
        }
        selected_runtime_mock.return_value = {
            "runtime_id": "llama-cpp-saved-runtime",
            "source": "managed_download",
            "binaries": {
                "cli": "/missing/llama-cli",
                "server": "/missing/llama-server",
            },
        }
        which_mock.side_effect = lambda name: (
            "/opt/homebrew/bin/%s" % name if name in ("llama-cli", "llama-server") else None
        )
        request = RunRequest(
            model="Qwen/Qwen3.5-4B",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=os.path.join(self.tempdir.name, "missing.gguf"),
            execution_mode="local_native",
            simulate=False,
        )

        report = run_doctor(request=request)

        checks = {item["id"]: item for item in report["checks"]}
        self.assertEqual(checks["llama_cli_native"]["status"], "error")
        self.assertEqual(checks["llama_cli_native"]["details"]["source"], "managed_runtime")
        self.assertEqual(checks["llama_cli_native"]["details"]["requested"], "/missing/llama-cli")
        self.assertEqual(checks["llama_server_native"]["status"], "error")
        self.assertNotIn("/opt/homebrew/bin", str(checks["llama_cli_native"]))

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.selected_llama_cpp_runtime")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_reports_custom_native_llama_paths(
        self,
        which_mock,
        selected_runtime_mock,
        capture_environment_mock,
    ):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
            "accelerator_type": "gpu",
            "accelerator_count": 1,
            "hardware_id": "hw_test",
        }
        selected_runtime_mock.return_value = {
            "runtime_id": "llama-cpp-older-managed-runtime",
            "version_label": "older managed runtime",
        }
        which_mock.side_effect = lambda name: name if name in ("/custom/llama-cli", "/custom/llama-server") else None
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=os.path.join(self.tempdir.name, "missing.gguf"),
            execution_mode="local_native",
            llama_cpp_cli_path="/custom/llama-cli",
            llama_cpp_server_path="/custom/llama-server",
            simulate=False,
        )
        report = run_doctor(request=request)
        checks = {item["id"]: item for item in report["checks"]}
        self.assertEqual(checks["llama_cli_native"]["details"]["source"], "custom_path")
        self.assertEqual(checks["llama_cli_native"]["details"]["requested"], "/custom/llama-cli")
        self.assertEqual(checks["llama_server_native"]["details"]["source"], "custom_path")
        self.assertNotIn("managed_runtime", checks["llama_cli_native"]["details"])
        self.assertNotIn("managed_runtime", checks["llama_server_native"]["details"])
        selected_runtime_mock.assert_not_called()

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.capability_images_for_request")
    @mock.patch("infergrade.doctor.shutil.which")
    @mock.patch("infergrade.doctor.subprocess.run")
    def test_local_native_doctor_requires_docker_for_container_capability_benchmark(
        self,
        run_mock,
        which_mock,
        capability_images_mock,
        capture_environment_mock,
    ):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
            "accelerator_type": "gpu",
            "accelerator_count": 1,
            "hardware_id": "hw_test",
        }
        capability_images_mock.return_value = [
            {
                "benchmark_id": "ifeval",
                "display_name": "IFEval",
                "image": "ghcr.io/bfogels/infergrade-ifeval:0.3.57",
            }
        ]
        which_mock.side_effect = lambda name: (
            name
            if name in ("docker", "/custom/llama-cli", "/custom/llama-server")
            else None
        )
        run_mock.return_value = mock.Mock(
            returncode=1,
            stdout="",
            stderr="Cannot connect to the Docker daemon",
        )
        artifact = os.path.join(self.tempdir.name, "model.gguf")
        with open(artifact, "wb") as handle:
            handle.write(b"gguf")
        request = RunRequest(
            model="openbmb/MiniCPM5-1B",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["ifeval"],
            quant_artifact=artifact,
            execution_mode="local_native",
            llama_cpp_cli_path="/custom/llama-cli",
            llama_cpp_server_path="/custom/llama-server",
            simulate=False,
        )

        report = run_doctor(request=request)

        checks = {item["id"]: item for item in report["checks"]}
        self.assertFalse(report["ok"])
        self.assertEqual(checks["docker_cli"]["status"], "ok")
        self.assertEqual(checks["docker_daemon"]["status"], "error")
        self.assertEqual(
            checks["docker_daemon"]["message"],
            "Docker is not running, but the selected benchmark requires it.",
        )
        self.assertEqual(
            checks["docker_daemon"]["details"]["required_by_benchmark_ids"],
            ["ifeval"],
        )
        self.assertNotIn("capability_image_ifeval", checks)
        run_mock.assert_called_once_with(
            ["docker", "info"],
            capture_output=True,
            text=True,
        )

    @mock.patch("infergrade.doctor.windows_cuda_preflight")
    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_runs_cuda_preflight_for_cuda_runtime_selector(
        self,
        which_mock,
        capture_environment_mock,
        windows_cuda_preflight_mock,
    ):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "hardware_class": "nvidia_gpu",
            "accelerator_api": "cuda",
            "accelerator_type": "gpu",
            "accelerator_count": 1,
            "hardware_id": "hw_test",
        }
        which_mock.side_effect = lambda name: None
        windows_cuda_preflight_mock.return_value = {
            "selector": {
                "compatibility": {
                    "status": "blocked",
                    "reason_codes": ["full_loop_not_proven"],
                    "probes": [],
                },
                "fallback": {"allowed": False},
            },
            "gpu_count": 1,
            "hardware_blocked": True,
            "next_action": "Validate on hardware.",
            "proof_gate": {
                "status": "blocked",
                "reason_code": "full_loop_not_proven",
                "required_steps": [{"id": "select_runtime"}],
            },
        }
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=os.path.join(self.tempdir.name, "missing.gguf"),
            execution_mode="local_native",
            llama_cpp_cli_path="C:\\llama.cpp\\llama-cli.exe",
            runtime_selector={
                "accelerator": {"vendor": "nvidia", "api": "cuda"},
                "driver": {"cuda_major": "12"},
                "delivery": {"binary_set": "llama_cpp_windows_cuda_x86_64"},
            },
            simulate=False,
        )

        report = run_doctor(request=request)

        checks = {item["id"]: item for item in report["checks"]}
        self.assertEqual(checks["windows_cuda_preflight"]["status"], "error")
        self.assertTrue(checks["windows_cuda_preflight"]["details"]["hardware_blocked"])
        self.assertEqual(checks["windows_cuda_preflight"]["details"]["proof_gate"]["reason_code"], "full_loop_not_proven")
        self.assertFalse(checks["windows_cuda_preflight"]["details"]["runtime_selector"]["fallback"]["allowed"])
        windows_cuda_preflight_mock.assert_called_once_with(
            runtime_binary_path="C:\\llama.cpp\\llama-cli.exe",
            cuda_major="12",
        )

    @mock.patch("infergrade.doctor.load_contract_manifest")
    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    @mock.patch("infergrade.images.subprocess.run", side_effect=FileNotFoundError("docker"))
    def test_collect_runner_diagnostics_does_not_crash_when_docker_is_missing_for_native_mode(
        self,
        _image_run_mock,
        which_mock,
        capture_environment_mock,
        load_contract_manifest_mock,
    ):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
            "accelerator_type": "gpu",
            "accelerator_count": 1,
            "hardware_id": "hw_test",
        }
        load_contract_manifest_mock.return_value = {"publisher": "infergrade-runner", "contract_version": "0.1.0"}
        which_mock.side_effect = lambda name: "/usr/local/bin/%s" % name if name in ("llama-cli", "llama-server") else None

        diagnostics = collect_runner_diagnostics(["local_native"])

        checks = {item["id"]: item for item in diagnostics["diagnostics"]["checks"]}
        self.assertEqual(checks["local_image_ifeval"]["status"], "warning")
        self.assertIn("not present locally", checks["local_image_ifeval"]["message"])
        self.assertEqual(checks["local_image_ifeval"]["details"]["image"], "ghcr.io/bfogels/infergrade-ifeval:%s" % __version__)

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    def test_doctor_rejects_gemma4_on_stable_container(self, which_mock, capture_environment_mock):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "hardware_class": "nvidia_gpu",
            "accelerator_api": "cuda",
            "accelerator_type": "gpu",
            "accelerator_count": 1,
            "hardware_id": "hw_test",
        }
        which_mock.side_effect = lambda name: None
        request = RunRequest(
            model="google/gemma-4-27b-it",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://example/gemma4.gguf",
            execution_mode="local_container",
            ontology_hints={"architecture": "gemma4"},
            simulate=False,
        )
        report = run_doctor(request=request)
        checks = {item["id"]: item for item in report["checks"]}
        self.assertEqual(checks["llama_cpp_model_compatibility"]["status"], "error")
        self.assertIn("stable container runtime", checks["llama_cpp_model_compatibility"]["message"])

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    @mock.patch("infergrade.doctor.shutil.disk_usage")
    def test_doctor_fails_when_artifact_cache_is_below_free_space_floor(
        self,
        disk_usage_mock,
        which_mock,
        capture_environment_mock,
    ):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "accelerator_type": "unknown",
            "accelerator_count": 0,
            "hardware_id": "hw_test",
        }
        which_mock.side_effect = lambda name: None
        disk_usage_mock.return_value = mock.Mock(free=1024)
        request = RunRequest(
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            quant_artifact_cache_dir=os.path.join(self.tempdir.name, "cache"),
            output_dir=os.path.join(self.tempdir.name, "runs", "tiny"),
            execution_mode="local_native",
            simulate=False,
        )
        with mock.patch.dict(os.environ, {"INFERGRADE_MIN_ARTIFACT_CACHE_FREE_GB": "1", "INFERGRADE_MIN_OUTPUT_FREE_GB": "0"}, clear=False):
            report = run_doctor(request=request)
        checks = {item["id"]: item for item in report["checks"]}
        self.assertEqual(checks["artifact_cache_dir"]["status"], "error")
        self.assertEqual(checks["artifact_cache_dir"]["message"], "Insufficient free disk space.")
        self.assertEqual(checks["artifact_cache_dir"]["details"]["min_required_free_bytes"], 1024 ** 3)

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.urllib_request.urlopen")
    @mock.patch("infergrade.doctor.shutil.which")
    @mock.patch("infergrade.doctor.shutil.disk_usage")
    def test_doctor_reserves_catalog_download_size_in_disk_preflight(
        self,
        disk_usage_mock,
        which_mock,
        urlopen_mock,
        capture_environment_mock,
    ):
        capture_environment_mock.return_value = {
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
        }
        which_mock.side_effect = lambda name: "/opt/homebrew/bin/%s" % name if name in ("llama-cli", "llama-server", "curl") else None
        disk_usage_mock.return_value = mock.Mock(free=6 * 1024 ** 3)
        response = mock.MagicMock()
        response.status = 206
        response.headers = {"Content-Range": "bytes 0-0/%d" % (2 * 1024 ** 3)}
        urlopen_mock.return_value.__enter__.return_value = response
        request = RunRequest(
            model="Qwen/Qwen3.5-4B",
            backend="llama.cpp",
            tier="canary",
            quant_artifact="hf://publisher/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf",
            quant_artifact_filename="Qwen3.5-4B-Q4_K_M.gguf",
            quant_artifact_download_size_bytes=2 * 1024 ** 3,
            quant_artifact_cache_dir=os.path.join(self.tempdir.name, "cache"),
            output_dir=os.path.join(self.tempdir.name, "runs", "qwen"),
            execution_mode="local_native",
            simulate=False,
        )
        with mock.patch.dict(
            os.environ,
            {
                "INFERGRADE_MIN_ARTIFACT_CACHE_FREE_GB": "5",
                "INFERGRADE_MIN_OUTPUT_FREE_GB": "0",
            },
            clear=False,
        ):
            report = run_doctor(request=request)

        check = {item["id"]: item for item in report["checks"]}["artifact_cache_dir"]
        self.assertFalse(report["ok"])
        self.assertEqual(check["status"], "error")
        self.assertEqual(check["details"]["min_required_free_bytes"], 7 * 1024 ** 3)

    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    @mock.patch("infergrade.doctor.shutil.disk_usage")
    def test_doctor_fails_when_output_dir_is_below_free_space_floor(
        self,
        disk_usage_mock,
        which_mock,
        capture_environment_mock,
    ):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "accelerator_type": "unknown",
            "accelerator_count": 0,
            "hardware_id": "hw_test",
        }
        which_mock.side_effect = lambda name: None
        disk_usage_mock.return_value = mock.Mock(free=1024)
        request = RunRequest(
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            backend="llama.cpp",
            tier="canary",
            quant_artifact=os.path.join(self.tempdir.name, "model.gguf"),
            output_dir=os.path.join(self.tempdir.name, "runs", "tiny"),
            execution_mode="local_native",
            simulate=False,
        )
        with open(request.quant_artifact, "wb") as handle:
            handle.write(b"gguf")
        with mock.patch.dict(os.environ, {"INFERGRADE_MIN_OUTPUT_FREE_GB": "1"}, clear=False):
            report = run_doctor(request=request)
        checks = {item["id"]: item for item in report["checks"]}
        self.assertEqual(checks["output_dir"]["status"], "error")
        self.assertEqual(checks["output_dir"]["message"], "Insufficient free disk space.")
        self.assertEqual(checks["output_dir"]["details"]["min_required_free_bytes"], 1024 ** 3)

    @mock.patch("infergrade.doctor.load_contract_manifest")
    @mock.patch("infergrade.doctor.capture_environment")
    @mock.patch("infergrade.doctor.shutil.which")
    @mock.patch("infergrade.doctor.docker_image_exists")
    @mock.patch("infergrade.doctor.subprocess.run")
    def test_collect_runner_diagnostics_reports_blockers_and_warnings(
        self,
        run_mock,
        docker_image_exists_mock,
        which_mock,
        capture_environment_mock,
        load_contract_manifest_mock,
    ):
        capture_environment_mock.return_value = {
            "environment_class": "local_workstation",
            "hardware_class": "apple_silicon",
            "accelerator_api": "metal",
            "accelerator_type": "gpu",
            "accelerator_count": 1,
            "hardware_id": "hw_test",
        }
        load_contract_manifest_mock.return_value = {"publisher": "infergrade-runner", "contract_version": "0.1.0"}
        which_mock.side_effect = lambda name: "/usr/bin/docker" if name == "docker" else None
        docker_image_exists_mock.return_value = False
        run_mock.return_value = mock.Mock(returncode=0, stdout="Server Version: 26.0.0", stderr="")

        diagnostics = collect_runner_diagnostics(["local_container"])

        self.assertEqual(diagnostics["contract"]["contract_version"], "0.1.0")
        self.assertEqual(diagnostics["diagnostics"]["status"], "warning")
        check_statuses = {item["id"]: item["status"] for item in diagnostics["diagnostics"]["checks"]}
        self.assertEqual(check_statuses["docker_cli"], "ok")
        self.assertEqual(check_statuses["docker_daemon"], "ok")
        self.assertEqual(check_statuses["apple_silicon_local_container_warning"], "warning")
        self.assertEqual(check_statuses["local_image_llama_cpp"], "warning")


if __name__ == "__main__":
    unittest.main()
