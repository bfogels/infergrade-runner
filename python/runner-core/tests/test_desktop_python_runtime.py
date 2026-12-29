import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import importlib.util
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError

from infergrade import native_ifeval


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = ROOT / "scripts" / "prepare_desktop_python_runtime.py"
SPEC = importlib.util.spec_from_file_location("prepare_desktop_python_runtime", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
sys.modules["prepare_desktop_python_runtime"] = MODULE
FINALIZER_PATH = ROOT / "scripts" / "finalize_desktop_linux_appimage.py"
FINALIZER_SPEC = importlib.util.spec_from_file_location("finalize_desktop_linux_appimage", FINALIZER_PATH)
FINALIZER = importlib.util.module_from_spec(FINALIZER_SPEC)
FINALIZER_SPEC.loader.exec_module(FINALIZER)
SIGNER_PATH = ROOT / "scripts" / "sign_desktop_macos_runtime.py"
SIGNER_SPEC = importlib.util.spec_from_file_location("sign_desktop_macos_runtime", SIGNER_PATH)
SIGNER = importlib.util.module_from_spec(SIGNER_SPEC)
SIGNER_SPEC.loader.exec_module(SIGNER)

# Two public certificates as certifi published them. The first is on the list of distrusted roots, the second is not.
EMSIGN_ECC_G3 = """-----BEGIN CERTIFICATE-----
MIICTjCCAdOgAwIBAgIKPPYHqWhwDtqLhDAKBggqhkjOPQQDAzBrMQswCQYDVQQG
EwJJTjETMBEGA1UECxMKZW1TaWduIFBLSTElMCMGA1UEChMcZU11ZGhyYSBUZWNo
bm9sb2dpZXMgTGltaXRlZDEgMB4GA1UEAxMXZW1TaWduIEVDQyBSb290IENBIC0g
RzMwHhcNMTgwMjE4MTgzMDAwWhcNNDMwMjE4MTgzMDAwWjBrMQswCQYDVQQGEwJJ
TjETMBEGA1UECxMKZW1TaWduIFBLSTElMCMGA1UEChMcZU11ZGhyYSBUZWNobm9s
b2dpZXMgTGltaXRlZDEgMB4GA1UEAxMXZW1TaWduIEVDQyBSb290IENBIC0gRzMw
djAQBgcqhkjOPQIBBgUrgQQAIgNiAAQjpQy4LRL1KPOxst3iAhKAnjlfSU2fySU0
WXTsuwYc58Byr+iuL+FBVIcUqEqy6HyC5ltqtdyzdc6LBtCGI79G1Y4PPwT01xyS
fvalY8L1X44uT6EYGQIrMgqCZH0Wk9GjQjBAMB0GA1UdDgQWBBR8XQKEE9TMipuB
zhccLikenEhjQjAOBgNVHQ8BAf8EBAMCAQYwDwYDVR0TAQH/BAUwAwEB/zAKBggq
hkjOPQQDAwNpADBmAjEAvvNhzwIQHWSVB7gYboiFBS+DCBeQyh+KTOgNG3qxrdWB
CUfvO6wIBHxcmbHtRwfSAjEAnbpV/KlK6O3t5nYBQnvI+GDZjVGLVTv7jHvrZQnD
+JbNR6iC8hZVdyR+EhCVBCyj
-----END CERTIFICATE-----
"""
EMSIGN_G1 = """-----BEGIN CERTIFICATE-----
MIIDlDCCAnygAwIBAgIKMfXkYgxsWO3W2DANBgkqhkiG9w0BAQsFADBnMQswCQYD
VQQGEwJJTjETMBEGA1UECxMKZW1TaWduIFBLSTElMCMGA1UEChMcZU11ZGhyYSBU
ZWNobm9sb2dpZXMgTGltaXRlZDEcMBoGA1UEAxMTZW1TaWduIFJvb3QgQ0EgLSBH
MTAeFw0xODAyMTgxODMwMDBaFw00MzAyMTgxODMwMDBaMGcxCzAJBgNVBAYTAklO
MRMwEQYDVQQLEwplbVNpZ24gUEtJMSUwIwYDVQQKExxlTXVkaHJhIFRlY2hub2xv
Z2llcyBMaW1pdGVkMRwwGgYDVQQDExNlbVNpZ24gUm9vdCBDQSAtIEcxMIIBIjAN
BgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAk0u76WaK7p1b1TST0Bsew+eeuGQz
f2N4aLTNLnF115sgxk0pvLZoYIr3IZpWNVrzdr3YzZr/k1ZLpVkGoZM0Kd0WNHVO
8oG0x5ZOrRkVUkr+PHB1cM2vK6sVmjM8qrOLqs1D/fXqcP/tzxE7lM5OMhbTI0Aq
d7OvPAEsbO2ZLIvZTmmYsvePQbAyeGHWDV/D+qJAkh1cF+ZwPjXnorfCYuKrpDhM
tTk1b+oDafo6VGiFbdbyL0NVHpENDtjVaqSW0RM8LHhQ6DqS0hdW5TUaQBw+jSzt
Od9C4INBdN+jzcKGYEho42kLVACL5HZpIQ15TjQIXhTCzLG3rdd8cIrHhQIDAQAB
o0IwQDAdBgNVHQ4EFgQU++8Nhp6w492pufEhF38+/PB3KxowDgYDVR0PAQH/BAQD
AgEGMA8GA1UdEwEB/wQFMAMBAf8wDQYJKoZIhvcNAQELBQADggEBAFn/8oz1h31x
PaOfG1vR2vjTnGs2vZupYeveFix0PZ7mddrXuqe8QhfnPZHr5X3dPpzxz5KsbEjM
wiI/aTvFthUvozXGaCocV685743QNcMYDHsAVhzNixl03r4PEuDQqqE/AjSxcM6d
GNYIAwlG7mDgfrbESQRRfXBgvKqy/3lyeqYdPV8q+Mri/Tm3R7nrft8EI6/6nAYH
6ftjk4BAtcZsCjEozgyfz7MjNYBBjWzEN3uBL4ChQEKF6dk4jeihU80Bv2noWgby
RQuQ+q7hv53yrlc8pa6yVvSLZUDp/TGBLPQ5Cdjua6e0ph0VpZj3AYHYhX3zUVxx
iN66zB+Afko=
-----END CERTIFICATE-----
"""


class DesktopPythonRuntimeTests(unittest.TestCase):
    def test_download_retries_transient_http_failure_and_replaces_atomically(self):
        payload = b"reviewed runtime"
        transient = HTTPError("https://example.test/runtime.tar.gz", 503, "unavailable", {}, None)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "runtime.tar.gz"
            output.write_bytes(b"old")
            sleeps = []
            with mock.patch.object(MODULE, "urlopen", side_effect=[transient, io.BytesIO(payload)]):
                MODULE._download(
                    "https://example.test/runtime.tar.gz",
                    output,
                    len(payload),
                    sleep=sleeps.append,
                )

            self.assertEqual(output.read_bytes(), payload)
            self.assertEqual(sleeps, [1])
            self.assertFalse(Path(str(output) + ".partial").exists())

    def test_download_does_not_retry_non_transient_http_failure(self):
        missing = HTTPError("https://example.test/runtime.tar.gz", 404, "missing", {}, None)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "runtime.tar.gz"
            sleeps = []
            with mock.patch.object(MODULE, "urlopen", side_effect=missing) as opener:
                with self.assertRaises(HTTPError):
                    MODULE._download(
                        "https://example.test/runtime.tar.gz",
                        output,
                        10,
                        sleep=sleeps.append,
                    )

            self.assertEqual(opener.call_count, 1)
            self.assertEqual(sleeps, [])
            self.assertFalse(Path(str(output) + ".partial").exists())

    def test_manifest_pins_supported_desktop_targets(self):
        manifest, digest = MODULE._load_manifest(ROOT / "runtime" / "desktop_python_runtime.json")
        self.assertRegex(manifest["python_version"], r"^3\.12\.[0-9]+$")
        self.assertEqual(len(digest), 64)
        self.assertEqual(
            set(manifest["targets"]),
            {
                "aarch64-apple-darwin",
                "x86_64-pc-windows-msvc",
                "x86_64-unknown-linux-gnu",
            },
        )
        for triple, target in manifest["targets"].items():
            self.assertEqual(target["archive"], "cpython-%s+%s-%s-%s.tar.gz" % (
                manifest["python_version"], manifest["release"], triple, manifest["archive_flavor"]))
            self.assertEqual(target["url"], "https://github.com/%s/releases/download/%s/%s" % (
                manifest["distribution"], manifest["release"], target["archive"].replace("+", "%2B")))
            self.assertGreater(target["size_bytes"], 1_000_000)
            self.assertRegex(target["sha256"], r"^[a-f0-9]{64}$")
            self.assertTrue(target["executable"])
            self.assertTrue(target["ca_bundle"].endswith("cacert.pem"))
            self.assertTrue(target["license"].endswith("LICENSE.txt"))
        linux = manifest["targets"]["x86_64-unknown-linux-gnu"]
        self.assertIn("lib/python3.12/lib-dynload/_tkinter.cpython-312-x86_64-linux-gnu.so", linux["prune_paths"])

    def test_evaluator_names_the_python_that_the_desktop_pin_unpacks(self):
        desktop, _ = MODULE._load_manifest(ROOT / "runtime/desktop_python_runtime.json")
        evaluator = ROOT / "runtime/native_ifeval_bundle.json"
        self.assertEqual(json.loads(evaluator.read_text(encoding="utf-8"))["python_version"], desktop["python_version"])
        self.assertEqual(native_ifeval.PYTHON_VERSION, desktop["python_version"])
        self.assertEqual(native_ifeval.MANIFEST_SHA256, MODULE._sha256(evaluator))

    def test_distrusted_roots_name_the_roots_that_certifi_removed(self):
        self.assertLessEqual({
            "86a1ecba089c4a8d3bbe2734c612ba341d813e043cf9e8a862cd5c57a36bbe6b": "emSign ECC Root CA - G3",
            "125609aa301da0a249b97a8239cb6a34216f44dcac9f3954b14292f2e8c8608f": "emSign Root CA - C1",
            "bc4d809b15189d78db3e1d8cf4f9726a795da1643ca5f1358e1ddb0edc0d7eb3": "emSign ECC Root CA - C3",
        }.items(), MODULE._distrusted_roots().items())

    def test_both_packaged_trust_files_must_match_the_reviewed_list(self):
        manifest, _ = MODULE._load_manifest(MODULE.DEFAULT_MANIFEST)
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "Extracted app"
            target = "aarch64-apple-darwin"
            rel = Path("python-runtime") / manifest["targets"][target]["ca_bundle"]
            primary = package / "Contents/Resources" / rel
            secondary = package / "Contents/Resources/native-ifeval" / rel
            for path in (primary, secondary):
                path.parent.mkdir(parents=True)
                path.write_text(EMSIGN_G1, encoding="ascii")
            manifest["ca_bundle_sha256"] = MODULE._sha256(primary)
            MODULE.check_packaged_ca(package, manifest, target)
            for path in (primary, secondary):
                for changed in (EMSIGN_ECC_G3, EMSIGN_G1 + EMSIGN_G1):
                    path.write_text(changed, encoding="ascii")
                    with self.assertRaises(ValueError):
                        MODULE.check_packaged_ca(package, manifest, target)
                path.unlink()
                with self.assertRaises(ValueError):
                    MODULE.check_packaged_ca(package, manifest, target)
                path.write_text(EMSIGN_G1, encoding="ascii")

    def test_ca_bundle_with_a_distrusted_root_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "cacert.pem"
            bundle.write_text("# Label: another name\n" + EMSIGN_G1 + EMSIGN_ECC_G3, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "emSign ECC Root CA - G3"):
                MODULE.check_ca_bundle(bundle)
            with contextlib.redirect_stderr(io.StringIO()) as said, self.assertRaises(SystemExit):
                MODULE.main(["--check-ca-bundle", str(bundle)])
            self.assertIn("emSign ECC Root CA - G3", said.getvalue())

            bundle.write_text(EMSIGN_G1, encoding="utf-8")
            self.assertEqual(MODULE.check_ca_bundle(bundle), 1)
            with contextlib.redirect_stdout(io.StringIO()) as said:
                self.assertEqual(MODULE.main(["--check-ca-bundle", str(bundle)]), 0)
            self.assertIn("ca_bundle_status=clean certificates=1", said.getvalue())

            for unreadable in ("", "certificate", EMSIGN_G1 + EMSIGN_ECC_G3.replace("BEGIN CERTIFICATE", "BEGIN TRUSTED CERTIFICATE")):
                bundle.write_text(unreadable, encoding="utf-8")
                with self.subTest(unreadable[:20]), self.assertRaisesRegex(ValueError, "cannot read"):
                    MODULE.check_ca_bundle(bundle)

    def _prepare_stand_in(self, root, certificates):
        """Prepare a small stand-in archive. Its program is never started."""
        archive = root / "python.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            for name, text in (("bin/python3.12", "program"), ("certs/cacert.pem", certificates), ("LICENSE.txt", "license")):
                member = tarfile.TarInfo("python/" + name)
                member.size = len(text.encode())
                bundle.addfile(member, io.BytesIO(text.encode()))
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": "infergrade.desktop_python_runtime.v1", "distribution": "stand-in", "release": "20260101",
            "python_version": "3.12.0", "targets": {"stand-in": {
                "archive": archive.name, "url": "https://example.invalid/python.tar.gz", "size_bytes": archive.stat().st_size,
                "sha256": MODULE._sha256(archive), "executable": "bin/python3.12", "ca_bundle": "certs/cacert.pem", "license": "LICENSE.txt"}},
        }), encoding="utf-8")
        answer = SimpleNamespace(stdout=json.dumps({"version": "3.12.0", "ssl": "stand-in"}))
        with mock.patch.object(MODULE.subprocess, "run", return_value=answer) as run, contextlib.redirect_stdout(io.StringIO()):
            try:
                MODULE.prepare_runtime(manifest, "stand-in", root / "output", root / "cache", archive_override=archive)
            finally:
                self.started = run.call_count
        return root / "output"

    def test_preparing_refuses_an_archive_with_a_distrusted_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "emSign ECC Root CA - G3"):
                self._prepare_stand_in(Path(temporary), EMSIGN_G1 + EMSIGN_ECC_G3)
            self.assertEqual(self.started, 0)
            self.assertFalse((Path(temporary) / "output").exists())

    def test_prepared_runtime_is_checked_again_when_the_list_has_grown(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertTrue((self._prepare_stand_in(root, EMSIGN_G1) / "certs/cacert.pem").is_file())
            self._prepare_stand_in(root, EMSIGN_G1)
            self.assertEqual(self.started, 0)  # it was current
            grown = {"40f6af0346a99aa1cd1d555a4e9cce62c7f9634603ee406615833dc8c8d00367": "emSign Root CA - G1"}
            with mock.patch.object(MODULE, "_distrusted_roots", return_value=grown), self.assertRaisesRegex(ValueError, "emSign Root CA - G1"):
                self._prepare_stand_in(root, EMSIGN_G1)

    def test_archive_guard_rejects_traversal_and_external_links(self):
        MODULE._safe_member(tarfile.TarInfo("python/bin/python3"))
        with self.assertRaises(ValueError):
            MODULE._safe_member(tarfile.TarInfo("../python/bin/python3"))
        external_link = tarfile.TarInfo("python/bin/python3")
        external_link.type = tarfile.SYMTYPE
        external_link.linkname = "../../outside"
        with self.assertRaises(ValueError):
            MODULE._safe_member(external_link)
        with self.assertRaises(ValueError):
            MODULE._safe_member(tarfile.TarInfo("python\\..\\outside"))
        external_hard_link = tarfile.TarInfo("python/deep/runtime")
        external_hard_link.type = tarfile.LNKTYPE
        external_hard_link.linkname = "../../outside"
        with self.assertRaises(ValueError):
            MODULE._safe_member(external_hard_link)

    def test_windows_headless_policy_removes_gui_payload_and_preserves_runner_dependencies(self):
        manifest, manifest_sha = MODULE._load_manifest(ROOT / "runtime/desktop_python_runtime.json")
        target = manifest["targets"]["x86_64-pc-windows-msvc"]
        pruned_paths = target["prune_paths"]
        self.assertEqual(set(pruned_paths), {
            "DLLs/tcl86t.dll", "DLLs/tk86t.dll", "DLLs/_tkinter.pyd", "Lib/tkinter",
            "Lib/idlelib", "Lib/turtledemo", "Lib/turtle.py", "libs/_tkinter.lib", "tcl",
        })
        required_paths = [
            target["executable"], "python312.dll", "DLLs/_ssl.pyd", "DLLs/_sqlite3.pyd",
            "DLLs/libssl-3-x64.dll", "DLLs/sqlite3.dll", target["ca_bundle"], target["license"],
        ]
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            for name in pruned_paths + required_paths:
                path = runtime / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if name in {"Lib/tkinter", "Lib/idlelib", "Lib/turtledemo", "tcl"}:
                    path.mkdir()
                    (path / "payload.dll").write_bytes(b"unused GUI payload")
                else:
                    path.write_bytes(b"runtime payload")
            self.assertEqual(MODULE._prune_runtime(runtime, pruned_paths), pruned_paths)
            self.assertTrue(all(not (runtime / name).exists() for name in pruned_paths))
            self.assertTrue(all((runtime / name).is_file() for name in required_paths))
            receipt = {
                "schema_version": "infergrade.desktop_python_runtime_receipt.v1",
                "target": "x86_64-pc-windows-msvc", "archive_sha256": target["sha256"],
                "manifest_sha256": manifest_sha, "pruned_paths": pruned_paths,
                "executable": target["executable"], "ca_bundle": target["ca_bundle"],
                "license_path": target["license"],
                "executable_sha256": MODULE._sha256(runtime / target["executable"]),
                "ca_bundle_sha256": MODULE._sha256(runtime / target["ca_bundle"]),
                "license_sha256": MODULE._sha256(runtime / target["license"]),
            }
            (runtime / MODULE.RECEIPT_NAME).write_text(json.dumps(receipt))
            args = [runtime, receipt["target"], target["sha256"], manifest_sha, target["executable"]]
            self.assertTrue(MODULE._runtime_is_current(*args, pruned_paths))
            self.assertFalse(MODULE._runtime_is_current(*args, []))
            args[3] = "0" * 64
            self.assertFalse(MODULE._runtime_is_current(*args, pruned_paths))

            executable = runtime / target["executable"]
            unsigned_sha = MODULE._sha256(executable)
            executable.write_bytes(b"runtime payload with Authenticode signature")
            refreshed = MODULE.refresh_runtime_receipt(runtime, "windows_authenticode")
            self.assertEqual(refreshed["source_executable_sha256"], unsigned_sha)
            self.assertEqual(refreshed["executable_sha256"], MODULE._sha256(executable))
            self.assertEqual(refreshed["pruned_paths"], pruned_paths)
            self.assertIn("windows_authenticode", refreshed["packaging_transforms"])
            args[3] = manifest_sha
            self.assertTrue(MODULE._runtime_is_current(*args, pruned_paths))

    def test_windows_release_signs_interpreter_and_reseals_before_packaging(self):
        workflow = (ROOT / ".github/workflows/desktop-runner-release.yml").read_text()
        prepare = workflow.index("node scripts/prepare-sidecar.mjs")
        sign = workflow.index("sign_desktop_windows.ps1 -Path src-tauri/desktop-python/python.exe")
        reseal = workflow.index("--output src-tauri/desktop-python --refresh-receipt windows_authenticode")
        package = workflow.index("tauri build --bundles 'nsis,msi'")
        self.assertLess(prepare, sign)
        self.assertLess(sign, reseal)
        self.assertLess(reseal, package)
        self.assertIn("Signed Python receipt resealing failed.", workflow)

    def test_current_runtime_requires_all_integrity_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = root / "bin" / "python3"
            executable.parent.mkdir()
            executable.write_bytes(b"runtime")
            ca_bundle = root / "certs" / "cacert.pem"
            ca_bundle.parent.mkdir()
            ca_bundle.write_bytes(b"certificate")
            license_file = root / "LICENSE.txt"
            license_file.write_bytes(b"license")
            receipt = {
                "schema_version": "infergrade.desktop_python_runtime_receipt.v1",
                "target": "test-target",
                "archive_sha256": "a" * 64,
                "manifest_sha256": "b" * 64,
                "executable": "bin/python3",
                "executable_sha256": MODULE._sha256(executable),
                "ca_bundle": "certs/cacert.pem",
                "ca_bundle_sha256": MODULE._sha256(ca_bundle),
                "license_path": "LICENSE.txt",
                "license_sha256": MODULE._sha256(license_file),
                "pruned_paths": ["lib/python3.12/tkinter"],
            }
            (root / MODULE.RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")
            self.assertTrue(
                MODULE._runtime_is_current(
                    root,
                    "test-target",
                    "a" * 64,
                    "b" * 64,
                    "bin/python3",
                    ["lib/python3.12/tkinter"],
                )
            )
            del receipt["license_sha256"]
            (root / MODULE.RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")
            self.assertFalse(
                MODULE._runtime_is_current(
                    root,
                    "test-target",
                    "a" * 64,
                    "b" * 64,
                    "bin/python3",
                    ["lib/python3.12/tkinter"],
                )
            )
            receipt["license_sha256"] = MODULE._sha256(license_file)
            executable.write_bytes(b"tampered")
            (root / MODULE.RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")
            self.assertFalse(
                MODULE._runtime_is_current(
                    root,
                    "test-target",
                    "a" * 64,
                    "b" * 64,
                    "bin/python3",
                    ["lib/python3.12/tkinter"],
                )
            )

    def test_runtime_pruning_is_explicit_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            optional_module = runtime / "lib" / "python3.12" / "tkinter"
            optional_module.mkdir(parents=True)
            (optional_module / "__init__.py").write_text("", encoding="utf-8")

            self.assertEqual(
                ["lib/python3.12/tkinter"],
                MODULE._prune_runtime(runtime, ["lib/python3.12/tkinter"]),
            )
            self.assertFalse(optional_module.exists())
            with self.assertRaises(ValueError):
                MODULE._prune_runtime(runtime, ["lib/python3.12/tkinter"])
            with self.assertRaises(ValueError):
                MODULE._prune_runtime(runtime, ["../outside"])

    def test_receipt_refresh_preserves_source_identity_and_hashes_transformed_executable(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            executable = runtime / "bin" / "python3"
            executable.parent.mkdir()
            executable.write_bytes(b"upstream executable")
            ca_bundle = runtime / "certs" / "cacert.pem"
            ca_bundle.parent.mkdir()
            ca_bundle.write_bytes(b"certificate")
            license_file = runtime / "LICENSE.txt"
            license_file.write_bytes(b"license")
            source_digest = MODULE._sha256(executable)
            receipt = {
                "schema_version": "infergrade.desktop_python_runtime_receipt.v1",
                "executable": "bin/python3",
                "executable_sha256": source_digest,
                "ca_bundle": "certs/cacert.pem",
                "ca_bundle_sha256": MODULE._sha256(ca_bundle),
                "license_path": "LICENSE.txt",
                "license_sha256": MODULE._sha256(license_file),
            }
            (runtime / MODULE.RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")
            executable.write_bytes(b"linuxdeploy transformed executable")

            refreshed = MODULE.refresh_runtime_receipt(runtime, "linuxdeploy_appimage_v1")
            self.assertEqual(refreshed["source_executable_sha256"], source_digest)
            self.assertEqual(refreshed["executable_sha256"], MODULE._sha256(executable))
            self.assertEqual(refreshed["packaging_transforms"], ["linuxdeploy_appimage_v1"])

            repeated = MODULE.refresh_runtime_receipt(runtime, "linuxdeploy_appimage_v1")
            self.assertEqual(repeated["source_executable_sha256"], source_digest)
            self.assertEqual(repeated["packaging_transforms"], ["linuxdeploy_appimage_v1"])

    def test_appimage_finalizer_rebuilds_from_resealed_appdir(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            app_dir = bundle / "InferGrade Runner.AppDir"
            runtime = app_dir / "usr" / "lib" / "InferGrade Runner" / "python-runtime"
            executable = runtime / "bin" / "python3"
            executable.parent.mkdir(parents=True)
            executable.write_bytes(b"transformed")
            ca_bundle = runtime / "certs" / "cacert.pem"
            ca_bundle.parent.mkdir()
            ca_bundle.write_bytes(b"certificate")
            license_file = runtime / "LICENSE.txt"
            license_file.write_bytes(b"license")
            (runtime / MODULE.RECEIPT_NAME).write_text(
                json.dumps(
                    {
                        "schema_version": "infergrade.desktop_python_runtime_receipt.v1",
                        "executable": "bin/python3",
                        "executable_sha256": "a" * 64,
                        "ca_bundle": "certs/cacert.pem",
                        "ca_bundle_sha256": MODULE._sha256(ca_bundle),
                        "license_path": "LICENSE.txt",
                        "license_sha256": MODULE._sha256(license_file),
                    }
                ),
                encoding="utf-8",
            )
            appimage = bundle / "InferGrade Runner_0.3.49_amd64.AppImage"
            appimage.write_bytes(b"unsealed")
            plugin = bundle / "tools" / "linuxdeploy-plugin-appimage.AppImage"
            plugin.parent.mkdir()
            plugin.write_bytes(b"plugin")
            calls = []

            def fake_runner(command, check, env):
                calls.append((command, check, env))
                Path(env["LDAI_OUTPUT"]).write_bytes(b"resealed")

            result = FINALIZER.finalize_appimage(bundle, plugin, runner=fake_runner)
            self.assertEqual(result, appimage)
            self.assertEqual(appimage.read_bytes(), b"resealed")
            self.assertEqual(calls[0][0][-2:], ["--appdir", str(app_dir)])
            self.assertEqual(calls[0][2]["APPIMAGE_EXTRACT_AND_RUN"], "1")
            refreshed = json.loads((runtime / MODULE.RECEIPT_NAME).read_text(encoding="utf-8"))
            self.assertEqual(refreshed["executable_sha256"], MODULE._sha256(executable))
            self.assertEqual(refreshed["packaging_transforms"], [FINALIZER.TRANSFORM])

    def test_desktop_short_chat_resources_follow_harness_pins(self):
        tauri = ROOT / "apps/desktop-runner/src-tauri"
        resources = json.loads((tauri / "tauri.conf.json").read_text())["bundle"]["resources"]
        root = "runtime/public_harness/"
        pins = json.loads((ROOT / root / "harnesses.json").read_text())["harnesses"]
        panel = "panels/ifbench-30-v1.json"
        source = json.loads((ROOT / root / panel).read_text())["harness"]
        files = ["harnesses.json", panel, "workloads/request_tokens.json"]
        files.extend(pins[name]["lock_file"] for name in ("aiperf", source))
        for name in files:
            with self.subTest(name=name):
                path = root + name
                self.assertTrue((ROOT / path).is_file())
                self.assertEqual(resources.get("../../../" + path), path)

    def test_desktop_packages_prepare_and_require_the_bundled_runtime(self):
        tauri = json.loads((ROOT / "apps/desktop-runner/src-tauri/tauri.conf.json").read_text(encoding="utf-8"))
        self.assertEqual(tauri["bundle"]["resources"]["desktop-python"], "python-runtime")
        self.assertTrue((ROOT / "apps/desktop-runner/src-tauri/desktop-python/.gitkeep").is_file())
        preparer = (ROOT / "apps/desktop-runner/scripts/prepare-sidecar.mjs").read_text(encoding="utf-8")
        self.assertIn("prepare_desktop_python_runtime.py", preparer)
        windows_smoke = (ROOT / "scripts/smoke_desktop_windows_packages.ps1").read_text(encoding="utf-8")
        linux_smoke = (ROOT / "scripts/smoke_desktop_linux_packages.sh").read_text(encoding="utf-8")
        self.assertIn("bundled_self_contained", windows_smoke)
        self.assertIn("Use-PythonFreePath", windows_smoke)
        self.assertIn("bundled_self_contained", linux_smoke)
        self.assertIn("INFERGRADE_PYTHON_FALLBACK_MARKER", linux_smoke)
        package = json.loads((ROOT / "apps/desktop-runner/package.json").read_text(encoding="utf-8"))
        self.assertIn("finalize_desktop_linux_appimage.py", package["scripts"]["build:linux"])

    def test_macos_signer_signs_unique_macho_files_and_reseals_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            executable = runtime / "bin" / "python3.12"
            executable.parent.mkdir()
            executable.write_bytes(b"mach-o executable")
            executable_alias = runtime / "bin" / "python"
            os.link(executable, executable_alias)
            extension = runtime / "lib" / "python3.12" / "lib-dynload" / "_ssl.so"
            extension.parent.mkdir(parents=True)
            extension.write_bytes(b"mach-o extension")
            ca_bundle = runtime / "certs" / "cacert.pem"
            ca_bundle.parent.mkdir()
            ca_bundle.write_bytes(b"certificate")
            license_file = runtime / "LICENSE.txt"
            license_file.write_bytes(b"license")
            source_digest = MODULE._sha256(executable)
            (runtime / MODULE.RECEIPT_NAME).write_text(
                json.dumps(
                    {
                        "schema_version": "infergrade.desktop_python_runtime_receipt.v1",
                        "executable": "bin/python3.12",
                        "executable_sha256": source_digest,
                        "ca_bundle": "certs/cacert.pem",
                        "ca_bundle_sha256": MODULE._sha256(ca_bundle),
                        "license_path": "LICENSE.txt",
                        "license_sha256": MODULE._sha256(license_file),
                    }
                ),
                encoding="utf-8",
            )
            calls = []

            def fake_runner(command, check, capture_output=False, text=False):
                calls.append(command)
                if command[0] == "/usr/bin/file":
                    target = Path(command[-1])
                    kind = (
                        "Mach-O 64-bit"
                        if target.name in {"python", "python3.12", "_ssl.so"}
                        else "ASCII text"
                    )
                    return SimpleNamespace(returncode=0, stdout=kind)
                if command[1] == "--force":
                    Path(command[-1]).write_bytes(Path(command[-1]).read_bytes() + b" signed")
                return SimpleNamespace(returncode=0, stdout="")

            signed = SIGNER.sign_runtime(
                runtime,
                "Developer ID Application: InferGrade",
                keychain=Path("/tmp/release.keychain-db"),
                runner=fake_runner,
            )

            self.assertEqual(len(signed), 2)
            self.assertIn(extension.resolve(), signed)
            self.assertEqual(len([path for path in signed if path.parent == executable.parent.resolve()]), 1)
            sign_calls = [call for call in calls if call[0] == "/usr/bin/codesign" and "--force" in call]
            verify_calls = [call for call in calls if call[0] == "/usr/bin/codesign" and "--verify" in call]
            self.assertEqual(len(sign_calls), 2)
            self.assertEqual(len(verify_calls), 2)
            self.assertTrue(all("--timestamp" in call and "runtime" in call for call in sign_calls))
            self.assertTrue(all("/tmp/release.keychain-db" in call for call in sign_calls))
            refreshed = json.loads((runtime / MODULE.RECEIPT_NAME).read_text(encoding="utf-8"))
            self.assertEqual(refreshed["source_executable_sha256"], source_digest)
            self.assertEqual(refreshed["executable_sha256"], MODULE._sha256(executable))
            self.assertEqual(refreshed["packaging_transforms"], [SIGNER.TRANSFORM])

    def test_macos_signer_rejects_adhoc_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Developer ID"):
                SIGNER.sign_runtime(Path(temporary), "-")


if __name__ == "__main__":
    unittest.main()
