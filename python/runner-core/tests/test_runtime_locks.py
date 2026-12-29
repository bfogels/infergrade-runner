import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade.runtime_locks import (
    _build_identity,
    _build_identity_for_platform,
    _assert_records_bounded,
    _canonical_sha256,
    _normalized_platform_arch,
    _package_records,
    _resolve_file,
    finalize_runtime_receipt,
    mark_runtime_lock_failed,
    resolve_runtime_lock,
)
from infergrade import runtime_locks
from infergrade.runtimes import selected_llama_cpp_runtime_path


class RuntimeLockTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="infergrade-runtime-lock-")
        self.cache = Path(self.tempdir.name) / "cache"
        self.runtime_a = Path(self.tempdir.name) / "runtime-a"
        self.runtime_b = Path(self.tempdir.name) / "runtime-b"
        self.runtime_a.mkdir()
        self.runtime_b.mkdir()
        self.env_patch = mock.patch.dict(
            os.environ,
            {"INFERGRADE_RUNTIME_CACHE_DIR": str(self.cache)},
            clear=False,
        )
        self.env_patch.start()
        for name in ("INFERGRADE_LLAMA_CPP_CLI", "INFERGRADE_LLAMA_CPP_SERVER", "INFERGRADE_LLAMA_CPP_PERPLEXITY"):
            os.environ.pop(name, None)
        self._write_runtime(self.runtime_a, "a")
        self._write_runtime(self.runtime_b, "b")

    def tearDown(self):
        self.env_patch.stop()
        self.tempdir.cleanup()

    def _write_runtime(self, root: Path, marker: str) -> None:
        for name in ("llama-cli", "llama-server", "llama-perplexity"):
            path = root / name
            path.write_text("#!/bin/sh\necho %s-%s\n" % (name, marker), encoding="utf-8")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        (root / "libggml-test.dylib").write_bytes(("library-" + marker).encode("utf-8"))

    def _request(self, root: Path = None):
        root = root or self.runtime_a
        return SimpleNamespace(
            simulate=False,
            backend="llama.cpp",
            execution_mode="local_native",
            llama_cpp_cli_path=str(root / "llama-cli"),
            llama_cpp_server_path=str(root / "llama-server"),
            llama_cpp_perplexity_path=str(root / "llama-perplexity"),
        )

    def _write_managed_selection(self, source_root: Path, catalog_assertion: bool = False) -> Path:
        staging_root = self.cache / "managed-staging"
        shutil.copytree(source_root, staging_root)
        role_paths = {
            "cli": (staging_root / "llama-cli").resolve(),
            "server": (staging_root / "llama-server").resolve(),
            "perplexity": (staging_root / "llama-perplexity").resolve(),
        }
        identity = _build_identity(_package_records(staging_root.resolve(), role_paths), "managed_package")
        runtime_build_id = _canonical_sha256(identity)
        root = self.cache / "llama.cpp" / "builds" / runtime_build_id
        root.parent.mkdir(parents=True, exist_ok=True)
        staging_root.rename(root)
        role_paths = {role: root / path.name for role, path in role_paths.items()}
        manifest_path = self.cache / "llama.cpp" / "build-metadata" / (runtime_build_id + ".json")
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "registry_version": "infergrade_runtime_build_registry_v1",
                    "runtime_build_id": runtime_build_id,
                    "identity": identity,
                }
            ),
            encoding="utf-8",
        )
        assertion = {
            "assertion_version": "infergrade_runtime_source_assertion_v1",
            "runtime_build_id": runtime_build_id,
            "runtime_id": "managed-a",
            "origin": "managed_download",
            "maturity": "reviewed_candidate",
            "provenance": "test managed package",
            "archive": {
                "sha256": "a" * 64,
                "checksum_verified": True,
                "independent_signature_verified": False,
            },
        }
        if catalog_assertion:
            assertion["catalog_assertion"] = {
                "spec_version": "infergrade_runtime_catalog_v1",
                "targets_version": 3,
                "targets_sha256": "b" * 64,
                "target_name": "infergrade/llama-cpp/test.tar.gz",
                "publisher": "infergrade",
            }
        source_assertion_id = _canonical_sha256(assertion)
        source_assertion_path = (
            self.cache
            / "llama.cpp"
            / "source-assertions"
            / runtime_build_id
            / (source_assertion_id + ".json")
        )
        source_assertion_path.parent.mkdir(parents=True, exist_ok=True)
        source_assertion_path.write_text(json.dumps(assertion), encoding="utf-8")
        path = selected_llama_cpp_runtime_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "runtime_id": "managed-a",
                    "source": "managed_download",
                    "channel": "reviewed_candidate",
                    "provenance": "test managed package",
                    "archive": {
                        "sha256": "a" * 64,
                        "checksum_verified": True,
                        "independent_signature_verified": False,
                    },
                    "runtime_build": {
                        "package_root": str(root),
                        "runtime_build_id": runtime_build_id,
                        "identity_version": "infergrade_runtime_build_v1",
                        "content_scope": "managed_package",
                        "manifest_path": str(manifest_path),
                        "source_assertion_id": source_assertion_id,
                        "source_assertion_path": str(source_assertion_path),
                    },
                    "binaries": {
                        "cli": str(root / "llama-cli"),
                        "server": str(root / "llama-server"),
                        "perplexity": str(root / "llama-perplexity"),
                    },
                }
            ),
            encoding="utf-8",
        )
        return root

    def _write_active_catalog(self, build_id: str, assertions=None) -> None:
        generation = "3-active"
        targets_path = self.cache / "llama.cpp" / "catalog" / "generations" / generation / "targets.json"
        targets_path.parent.mkdir(parents=True, exist_ok=True)
        targets_bytes = json.dumps(
            {
                "signed": {
                    "version": 3,
                    "targets": {
                        "infergrade/llama-cpp/test.tar.gz": {
                            "custom": {
                                "runtime_build_id": build_id,
                                "system": "macos" if sys.platform == "darwin" else sys.platform,
                                "arch": "aarch64" if os.uname().machine in {"arm64", "aarch64"} else os.uname().machine,
                                "maturity": "reviewed_candidate",
                                "validation_assertions": list(assertions or []),
                            }
                        }
                    },
                },
                "signatures": [],
            }
        ).encode("utf-8")
        targets_path.write_bytes(targets_bytes)
        active_path = self.cache / "llama.cpp" / "catalog" / "active.json"
        active_path.write_text(
            json.dumps(
                {
                    "generation": generation,
                    "targets_sha256": hashlib.sha256(targets_bytes).hexdigest(),
                }
            ),
            encoding="utf-8",
        )

    def test_managed_cuda_intent_survives_bound_paths_and_selection_change_on_resume(self):
        from infergrade.adapters.llama_cpp import native_cuda_required, _require_native_cuda_offload
        self._write_managed_selection(self.runtime_a)
        selection_path = selected_llama_cpp_runtime_path()
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selection["accelerator"] = "cuda"
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        request = self._request()
        for field in ("llama_cpp_cli_path", "llama_cpp_server_path", "llama_cpp_perplexity_path"):
            setattr(request, field, None)
        request.runtime_selector = {"accelerator": {"api": "unknown"}}
        lock, summary = resolve_runtime_lock(request, "bundle-cuda-resume")
        self.assertEqual(lock["accelerator"], "cuda")
        self.assertTrue(native_cuda_required(request))
        self.assertIsNotNone(request.llama_cpp_cli_path)
        selection["accelerator"] = "cpu"
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        resumed = self._request()
        resumed.runtime_selector = {"accelerator": {"api": "unknown"}}
        resumed_lock, _ = resolve_runtime_lock(resumed, "bundle-cuda-resume", summary)
        self.assertEqual(resumed_lock["runtime_build_id"], lock["runtime_build_id"])
        self.assertTrue(native_cuda_required(resumed))
        with self.assertRaisesRegex(RuntimeError, "CPU fallback"):
            _require_native_cuda_offload(resumed, "using device CPU\noffloaded 0/5 layers to GPU")
        resumed.runtime_selector["accelerator"]["api"] = "cpu"
        self.assertFalse(native_cuda_required(resumed))

    def test_managed_package_lock_fingerprints_full_package_without_public_paths(self):
        managed_root = self._write_managed_selection(self.runtime_a)
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None

        lock, summary = resolve_runtime_lock(request, "bundle-a")
        receipt = finalize_runtime_receipt(lock)
        artifact_schema = json.loads(
            Path("schemas/json/runtime_receipt_artifact.schema.json").read_text(encoding="utf-8")
        )

        self.assertEqual(summary["content_scope"], "managed_package")
        self.assertEqual(summary["origin"], "managed_download")
        self.assertEqual(receipt["content_manifest_file_count"], 4)
        self.assertIn("libggml-test.dylib", [item["relative_path"] for item in receipt["files"]])
        rendered = json.dumps(receipt, sort_keys=True)
        self.assertNotIn(self.tempdir.name, rendered)
        self.assertEqual(receipt["verification"]["silent_substitution_allowed"], False)
        self.assertTrue(set(artifact_schema["required"]).issubset(receipt))
        self.assertTrue(set(receipt).issubset(artifact_schema["properties"]))
        self.assertLessEqual(
            len(receipt["files"]), artifact_schema["properties"]["files"]["maxItems"]
        )
        lock_path = self.cache / "llama.cpp" / "locks" / (lock["runtime_lock_id"] + ".json")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(lock_path.stat().st_mode), 0o600)
        self.assertEqual(request.llama_cpp_cli_path, str((managed_root / "llama-cli").resolve()))

    def test_signed_catalog_assertion_preserves_full_managed_package_receipt(self):
        self._write_managed_selection(self.runtime_a, catalog_assertion=True)
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None

        lock, summary = resolve_runtime_lock(request, "bundle-catalog-managed")
        receipt = finalize_runtime_receipt(lock)

        self.assertEqual(summary["content_scope"], "managed_package")
        self.assertEqual(receipt["origin"], "managed_download")
        self.assertEqual(receipt["content_manifest_file_count"], 4)
        self.assertEqual(receipt["provenance_strength"], "checksum_verified")

    def test_specialized_architecture_rejects_managed_runtime_without_exact_assertion(self):
        self._write_managed_selection(self.runtime_a, catalog_assertion=True)
        selection = json.loads(selected_llama_cpp_runtime_path().read_text(encoding="utf-8"))
        build_id = selection["runtime_build"]["runtime_build_id"]
        self._write_active_catalog(build_id)
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None
        request.ontology_hints = {"architecture": "dspark"}
        request.quant_artifact_sha256 = "d" * 64

        with self.assertRaisesRegex(RuntimeError, "no valid exact-artifact compatibility assertion"):
            resolve_runtime_lock(request, "bundle-dspark-unproved")

        self.assertFalse((self.cache / "llama.cpp" / "locks").exists())

    def test_specialized_architecture_accepts_matching_signed_exact_assertion(self):
        self._write_managed_selection(self.runtime_a, catalog_assertion=True)
        selection = json.loads(selected_llama_cpp_runtime_path().read_text(encoding="utf-8"))
        build_id = selection["runtime_build"]["runtime_build_id"]
        artifact_sha256 = "d" * 64
        self._write_active_catalog(
            build_id,
            assertions=[
                {
                    "model_artifact_sha256": artifact_sha256,
                    "result_status": "valid_comparable",
                }
            ],
        )
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None
        request.ontology_hints = {"architecture": "dspark"}
        request.quant_artifact_sha256 = artifact_sha256

        lock, summary = resolve_runtime_lock(request, "bundle-dspark-proved")

        self.assertEqual(summary["content_scope"], "managed_package")
        self.assertEqual(lock["runtime_id"], "managed-a")

    def test_exact_artifact_match_uses_installed_catalog_runtime_without_mutating_preference(self):
        self._write_managed_selection(self.runtime_a, catalog_assertion=True)
        selection_path = selected_llama_cpp_runtime_path()
        exact_selection = json.loads(selection_path.read_text(encoding="utf-8"))
        build_id = exact_selection["runtime_build"]["runtime_build_id"]
        artifact_sha256 = "e" * 64
        self._write_active_catalog(
            build_id,
            assertions=[
                {
                    "model_artifact_sha256": artifact_sha256,
                    "result_status": "valid_comparable",
                }
            ],
        )
        history_path = self.cache / "llama.cpp" / "selection-history" / (build_id + ".json")
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(exact_selection), encoding="utf-8")
        global_preference = {
            "runtime_id": "unrelated-global-preference",
            "source": "selected_preference",
            "binaries": {
                "cli": str(self.runtime_b / "llama-cli"),
                "server": str(self.runtime_b / "llama-server"),
                "perplexity": str(self.runtime_b / "llama-perplexity"),
            },
        }
        selection_path.write_text(json.dumps(global_preference), encoding="utf-8")
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None
        request.ontology_hints = {"architecture": "qwen35"}
        request.quant_artifact_sha256 = artifact_sha256

        lock, _summary = resolve_runtime_lock(request, "bundle-exact-auto-selection")

        self.assertEqual(lock["runtime_id"], "managed-a")
        self.assertEqual(
            json.loads(selection_path.read_text(encoding="utf-8"))["runtime_id"],
            "unrelated-global-preference",
        )

    def test_exact_artifact_match_names_install_target_and_consent_build_when_missing(self):
        self._write_managed_selection(self.runtime_a, catalog_assertion=False)
        required_build_id = "f" * 64
        artifact_sha256 = "e" * 64
        self._write_active_catalog(
            required_build_id,
            assertions=[
                {
                    "model_artifact_sha256": artifact_sha256,
                    "result_status": "valid_comparable",
                }
            ],
        )
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None
        request.quant_artifact_sha256 = artifact_sha256

        with self.assertRaises(RuntimeError) as raised:
            resolve_runtime_lock(request, "bundle-exact-install-needed")

        message = str(raised.exception)
        self.assertIn("infergrade/llama-cpp/test.tar.gz", message)
        self.assertIn(required_build_id, message)

    def test_specialized_architecture_allows_explicit_candidate_runtime_for_preflight(self):
        request = self._request(self.runtime_a)
        request.ontology_hints = {"architecture": "dspark"}
        request.quant_artifact_sha256 = "d" * 64

        lock, summary = resolve_runtime_lock(request, "bundle-dspark-operator")

        self.assertEqual(summary["content_scope"], "selected_binary_set")
        self.assertEqual(lock["origin"], "operator_paths")

    def test_signed_catalog_revocation_blocks_new_lock_without_mutating_existing_bytes(self):
        managed_root = self._write_managed_selection(self.runtime_a, catalog_assertion=True)
        selection = json.loads(selected_llama_cpp_runtime_path().read_text(encoding="utf-8"))
        build_id = selection["runtime_build"]["runtime_build_id"]
        generation = "4-revoked"
        targets_path = self.cache / "llama.cpp" / "catalog" / "generations" / generation / "targets.json"
        targets_path.parent.mkdir(parents=True, exist_ok=True)
        targets_bytes = json.dumps({
            "signed": {
                "version": 4,
                "targets": {
                    "infergrade/llama-cpp/test.tar.gz": {
                        "custom": {"runtime_build_id": build_id, "revoked": True}
                    }
                },
            },
            "signatures": [],
        }).encode("utf-8")
        targets_path.write_bytes(targets_bytes)
        active_path = self.cache / "llama.cpp" / "catalog" / "active.json"
        active_path.write_text(json.dumps({
            "generation": generation,
            "targets_sha256": hashlib.sha256(targets_bytes).hexdigest(),
        }), encoding="utf-8")
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None

        with self.assertRaisesRegex(RuntimeError, "revoked build"):
            resolve_runtime_lock(request, "bundle-revoked")

        self.assertTrue(managed_root.is_dir())
        self.assertFalse((self.cache / "llama.cpp" / "locks").exists())

    def test_untrusted_managed_selection_is_downgraded_to_local_fingerprint(self):
        path = selected_llama_cpp_runtime_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "runtime_id": "self-asserted",
                    "source": "managed_download",
                    "archive": {"sha256": "not-a-digest", "checksum_verified": True},
                    "binaries": {
                        "cli": str(self.runtime_a / "llama-cli"),
                        "server": str(self.runtime_a / "llama-server"),
                    },
                }
            ),
            encoding="utf-8",
        )
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None

        lock, summary = resolve_runtime_lock(request, "bundle-untrusted-managed")

        self.assertEqual(summary["content_scope"], "selected_binary_set")
        self.assertEqual(summary["origin"], "managed_download_unverified")
        self.assertEqual(lock["provenance_strength"], "local_fingerprint_only")
        self.assertTrue(all(item["relative_path"].startswith("selected/") for item in lock["files"]))
        receipt = finalize_runtime_receipt(lock)
        self.assertNotIn("llama-cli", json.dumps(receipt))

    def test_non_object_registry_metadata_downgrades_without_crashing(self):
        self._write_managed_selection(self.runtime_a)
        selection = json.loads(selected_llama_cpp_runtime_path().read_text(encoding="utf-8"))
        Path(selection["runtime_build"]["manifest_path"]).write_text("[]\n", encoding="utf-8")
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None

        lock, summary = resolve_runtime_lock(request, "bundle-bad-registry-json")

        self.assertEqual(summary["content_scope"], "selected_binary_set")
        self.assertEqual(lock["provenance_strength"], "local_fingerprint_only")

    def test_non_boolean_signature_assertion_cannot_elevate_provenance(self):
        self._write_managed_selection(self.runtime_a)
        selection_path = selected_llama_cpp_runtime_path()
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        assertion_path = Path(selection["runtime_build"]["source_assertion_path"])
        assertion = json.loads(assertion_path.read_text(encoding="utf-8"))
        assertion["archive"]["independent_signature_verified"] = "false"
        source_assertion_id = _canonical_sha256(assertion)
        malformed_path = assertion_path.parent / (source_assertion_id + ".json")
        malformed_path.write_text(json.dumps(assertion), encoding="utf-8")
        selection["runtime_build"]["source_assertion_id"] = source_assertion_id
        selection["runtime_build"]["source_assertion_path"] = str(malformed_path)
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None

        lock, summary = resolve_runtime_lock(request, "bundle-string-signature")

        self.assertEqual(summary["content_scope"], "selected_binary_set")
        self.assertEqual(lock["provenance_strength"], "local_fingerprint_only")

    def test_resume_restores_original_lock_after_preference_changes(self):
        request = self._request(self.runtime_a)
        lock, summary = resolve_runtime_lock(request, "bundle-resume")
        resumed_request = self._request(self.runtime_b)

        resumed_lock, resumed_summary = resolve_runtime_lock(
            resumed_request,
            "bundle-resume",
            existing_summary=summary,
        )

        self.assertEqual(resumed_summary["runtime_build_id"], summary["runtime_build_id"])
        self.assertEqual(resumed_request.llama_cpp_cli_path, str((self.runtime_a / "llama-cli").resolve()))
        self.assertEqual(resumed_lock["runtime_lock_id"], lock["runtime_lock_id"])
        persisted = json.loads(
            (self.cache / "llama.cpp" / "locks" / (lock["runtime_lock_id"] + ".json")).read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(persisted["status"], "active")

    def test_mutated_binary_is_rejected_instead_of_silently_relocked(self):
        request = self._request(self.runtime_a)
        lock, _summary = resolve_runtime_lock(request, "bundle-mutation")
        (self.runtime_a / "llama-server").write_text("mutated", encoding="utf-8")

        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            finalize_runtime_receipt(lock)

    def _postrun_case(self, bundle_id):
        lock, summary = resolve_runtime_lock(self._request(self.runtime_a), bundle_id)
        server = self.runtime_a / "llama-server"
        lock_path = self.cache / "llama.cpp" / "locks" / (lock["runtime_lock_id"] + ".json")
        return lock, summary, server, server.read_bytes(), lock_path

    def _resume(self, bundle_id, summary):
        return resolve_runtime_lock(self._request(self.runtime_a), bundle_id, existing_summary=summary)

    def test_failed_postrun_verification_cannot_be_resumed_after_restoring_the_file(self):
        lock, summary, server, original, lock_path = self._postrun_case("bundle-postrun")
        server.write_text("mutated", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            finalize_runtime_receipt(lock)
        mark_runtime_lock_failed(lock)  # what run_infergrade's handler does next
        server.write_bytes(original)  # swap-and-restore: the files verify again
        persisted = lock_path.read_text(encoding="utf-8")
        self.assertEqual(json.loads(persisted)["postrun_verification"], "failed")
        with self.assertRaisesRegex(RuntimeError, "post-run runtime verification failed"):
            self._resume("bundle-postrun", summary)
        # A fresh start with the same bundle id and identical binding must not clear the marker either.
        with self.assertRaisesRegex(RuntimeError, "did not pass post-run verification"):
            resolve_runtime_lock(self._request(self.runtime_a), "bundle-postrun")
        self.assertEqual(lock_path.read_text(encoding="utf-8"), persisted)

    def test_failed_marker_write_loss_still_refuses_through_the_pending_marker(self):
        lock, summary, server, original, lock_path = self._postrun_case("bundle-pending")
        server.write_text("mutated", encoding="utf-8")
        real_write = runtime_locks._atomic_write_json
        writes = []

        def first_write_only(path, payload):
            writes.append(payload.get("postrun_verification"))
            if len(writes) > 1:
                raise OSError("synthetic disk failure")
            return real_write(path, payload)

        with mock.patch.object(runtime_locks, "_atomic_write_json", side_effect=first_write_only):
            with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
                finalize_runtime_receipt(lock)
            with self.assertRaises(OSError):
                mark_runtime_lock_failed(lock)
        self.assertEqual(writes, ["pending", "failed", "failed"])
        server.write_bytes(original)
        self.assertEqual(json.loads(lock_path.read_text(encoding="utf-8"))["postrun_verification"], "pending")
        with self.assertRaisesRegex(RuntimeError, "did not finish"):
            self._resume("bundle-pending", summary)

    def test_loss_of_every_write_checks_nothing_and_leaves_the_lock_as_it_was(self):
        # Documented limit: with no durable write possible, no verdict is recorded or produced.
        lock, summary, server, original, lock_path = self._postrun_case("bundle-no-storage")
        before = lock_path.read_text(encoding="utf-8")
        server.write_text("mutated", encoding="utf-8")
        with mock.patch.object(runtime_locks, "_atomic_write_json", side_effect=OSError("synthetic disk failure")), \
                mock.patch.object(runtime_locks, "_verify_lock") as verify:
            with self.assertRaises(OSError):
                finalize_runtime_receipt(lock)
            verify.assert_not_called()
        self.assertEqual(lock_path.read_text(encoding="utf-8"), before)
        server.write_bytes(original)
        self._resume("bundle-no-storage", summary)

    def test_interrupted_postrun_check_and_ordinary_later_failure_stay_resumable(self):
        lock, summary, _, _, lock_path = self._postrun_case("bundle-interrupt")
        with mock.patch.object(runtime_locks, "_verify_lock", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                finalize_runtime_receipt(lock)
        self.assertIsNone(json.loads(lock_path.read_text(encoding="utf-8")).get("postrun_verification"))
        resumed, _ = self._resume("bundle-interrupt", summary)
        finalize_runtime_receipt(resumed)
        mark_runtime_lock_failed(resumed)  # e.g. a later artifact write failed
        self.assertEqual(json.loads(lock_path.read_text(encoding="utf-8"))["postrun_verification"], "passed")
        again, _ = self._resume("bundle-interrupt", summary)
        self.assertEqual(again["status"], "active")

    def test_only_an_observed_mismatch_is_a_verification_mismatch(self):
        lock, _summary = resolve_runtime_lock(self._request(self.runtime_a), "bundle-mismatch-kind")
        server = self.runtime_a / "llama-server"
        original = server.read_bytes()
        server.write_text("mutated", encoding="utf-8")
        with self.assertRaises(runtime_locks.RuntimeVerificationMismatch):
            runtime_locks._verify_lock(lock)
        server.unlink()
        with self.assertRaisesRegex(RuntimeError, "missing") as missing:
            runtime_locks._verify_lock(lock)
        self.assertNotIsInstance(missing.exception, runtime_locks.RuntimeVerificationMismatch)
        server.write_bytes(original)
        runtime_locks._verify_lock(lock)

    def test_failed_resume_releases_active_lock_for_explicit_cleanup(self):
        request = self._request(self.runtime_a)
        lock, summary = resolve_runtime_lock(request, "bundle-failed-resume")
        (self.runtime_a / "llama-server").write_text("mutated", encoding="utf-8")

        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            resolve_runtime_lock(
                self._request(self.runtime_a),
                "bundle-failed-resume",
                existing_summary=summary,
            )

        lock_path = self.cache / "llama.cpp" / "locks" / (lock["runtime_lock_id"] + ".json")
        persisted = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["status"], "failed")

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_managed_package_rejects_file_symlink_outside_immutable_root(self):
        outside = Path(self.tempdir.name) / "outside-library.dylib"
        outside.write_bytes(b"outside")
        os.symlink(outside, self.runtime_a / "escaped-library.dylib")
        role_paths = {
            "cli": (self.runtime_a / "llama-cli").resolve(),
            "server": (self.runtime_a / "llama-server").resolve(),
        }

        with self.assertRaisesRegex(RuntimeError, "outside its immutable root"):
            _package_records(self.runtime_a.resolve(), role_paths)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_managed_package_rejects_directory_symlink(self):
        target = self.runtime_a / "libraries"
        target.mkdir()
        os.symlink(target, self.runtime_a / "library-alias")
        role_paths = {
            "cli": (self.runtime_a / "llama-cli").resolve(),
            "server": (self.runtime_a / "llama-server").resolve(),
        }

        with self.assertRaisesRegex(RuntimeError, "directory symlinks"):
            _package_records(self.runtime_a.resolve(), role_paths)

    def test_simulated_and_container_runs_do_not_create_native_lock(self):
        request = self._request()
        request.simulate = True
        self.assertIsNone(resolve_runtime_lock(request, "bundle-simulated"))
        request.simulate = False
        request.execution_mode = "local_container"
        self.assertIsNone(resolve_runtime_lock(request, "bundle-container"))

    def test_runtime_build_identity_matches_shared_rust_fixture(self):
        fixture_path = Path("crates/runner-engine/tests/fixtures/runtime_build_identity.json")
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        root = Path(self.tempdir.name) / "fixture-tree"
        role_paths = {}
        for item in fixture["tree"]:
            path = root / item["relative_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(item["content"], encoding="utf-8")
            path.chmod(0o755)
            for role in item["roles"]:
                role_paths[role] = path.resolve()
        records = _package_records(root.resolve(), role_paths)
        identity = _build_identity_for_platform(
            records,
            "managed_package",
            system=fixture["identity"]["platform"]["system"],
            arch=fixture["identity"]["platform"]["arch"],
        )

        self.assertEqual(identity, fixture["identity"])
        self.assertEqual(_canonical_sha256(identity), fixture["runtime_build_id"])

    def test_platform_arch_matches_rust_names(self):
        with mock.patch("infergrade.runtime_locks._detect_cpu_architecture", return_value="arm64"):
            self.assertEqual(_normalized_platform_arch(), "aarch64")
        with mock.patch("infergrade.runtime_locks._detect_cpu_architecture", return_value="AMD64"):
            self.assertEqual(_normalized_platform_arch(), "x86_64")

    def test_managed_runtime_identity_uses_host_architecture_under_rosetta(self):
        with mock.patch("infergrade.runtime_locks._detect_cpu_architecture", return_value="arm64"):
            managed_root = self._write_managed_selection(self.runtime_a)
        request = self._request()
        request.llama_cpp_cli_path = None
        request.llama_cpp_server_path = None
        request.llama_cpp_perplexity_path = None

        with mock.patch("infergrade.runtime_locks.platform.machine", return_value="x86_64"):
            with mock.patch("infergrade.runtime_locks._detect_cpu_architecture", return_value="arm64"):
                lock, summary = resolve_runtime_lock(request, "bundle-rosetta-host")

        self.assertEqual(summary["runtime_build_id"], managed_root.name)
        self.assertEqual(summary["content_scope"], "managed_package")
        self.assertEqual(lock["origin"], "managed_download")

    def test_runtime_build_identity_excludes_role_assertions(self):
        role_paths = {
            "cli": (self.runtime_a / "llama-cli").resolve(),
            "server": (self.runtime_a / "llama-server").resolve(),
        }
        records = _package_records(self.runtime_a.resolve(), role_paths)
        first = _canonical_sha256(_build_identity(records, "managed_package"))
        for record in records:
            record["roles"] = ["generation"] if record["roles"] else []
        second = _canonical_sha256(_build_identity(records, "managed_package"))

        self.assertEqual(first, second)

    def test_runtime_receipt_generation_enforces_contract_bounds(self):
        record = {
            "relative_path": "selected/0001",
            "kind": "regular",
            "mode": 0,
            "size_bytes": 1,
            "sha256": "a" * 64,
            "roles": ["cli"],
        }
        with self.assertRaisesRegex(RuntimeError, "4096"):
            _assert_records_bounded([record] * 4097)
        too_long = dict(record, relative_path="x" * 513)
        with self.assertRaisesRegex(RuntimeError, "512"):
            _assert_records_bounded([too_long])

    def test_one_physical_binary_can_cover_multiple_locked_roles(self):
        shared_root = Path(self.tempdir.name) / "shared-runtime"
        shared_root.mkdir()
        shared = shared_root / "llama-cli"
        shared.write_text("#!/bin/sh\necho shared\n", encoding="utf-8")
        shared.chmod(0o755)
        request = self._request(shared_root)
        request.llama_cpp_cli_path = str(shared)
        request.llama_cpp_server_path = str(shared)
        request.llama_cpp_perplexity_path = None

        with mock.patch(
            "infergrade.runtime_locks._resolve_file",
            side_effect=lambda candidate: _resolve_file(candidate) if candidate == str(shared) else None,
        ):
            lock, _summary = resolve_runtime_lock(request, "bundle-shared-role-file")
        receipt = finalize_runtime_receipt(lock)

        self.assertEqual(receipt["locked_roles"], ["cli", "server"])
        self.assertEqual(len(receipt["role_files"]), 1)
        self.assertEqual(receipt["role_files"][0]["roles"], ["cli", "server"])


class RuntimeLockRoleBindingTests(unittest.TestCase):
    """Each locked role is bound to its file in new lock ids; resume checks ownership and binding."""

    setUp = RuntimeLockTests.setUp
    tearDown = RuntimeLockTests.tearDown
    _write_runtime = RuntimeLockTests._write_runtime
    _request = RuntimeLockTests._request
    _write_managed_selection = RuntimeLockTests._write_managed_selection

    def _swapped_request(self, root: Path = None):
        request = self._request(root)
        request.llama_cpp_cli_path, request.llama_cpp_server_path = (
            request.llama_cpp_server_path, request.llama_cpp_cli_path)
        return request

    def _lock_file(self, lock_id: str) -> Path:
        return self.cache / "llama.cpp" / "locks" / (lock_id + ".json")

    def test_swapped_roles_get_a_different_lock_id_and_the_same_build_identity(self):
        original, original_summary = resolve_runtime_lock(self._request(), "bundle-roles")
        swapped, _ = resolve_runtime_lock(self._swapped_request(), "bundle-roles")
        self.assertEqual(original["runtime_build_id"], swapped["runtime_build_id"])
        self.assertNotEqual(original["runtime_lock_id"], swapped["runtime_lock_id"])
        stored = json.loads(self._lock_file(original["runtime_lock_id"]).read_text(encoding="utf-8"))
        self.assertEqual(stored["resolved_paths"]["server"], str((self.runtime_a / "llama-server").resolve()))
        resumed_request = self._swapped_request()
        resolve_runtime_lock(resumed_request, "bundle-roles", existing_summary=original_summary)
        self.assertEqual(resumed_request.llama_cpp_server_path, str((self.runtime_a / "llama-server").resolve()))

    def test_bindings_are_path_free_and_public_outputs_are_unchanged(self):
        lock, summary = resolve_runtime_lock(self._request(), "bundle-public")
        self.assertEqual({tuple(b[:1]) for b in lock["role_bindings"]}, {("cli",), ("perplexity",), ("server",)})
        self.assertNotIn(self.tempdir.name, json.dumps(lock["role_bindings"]))
        self.assertNotIn("role_bindings", summary)
        receipt = finalize_runtime_receipt(lock)
        self.assertNotIn("role_bindings", receipt)
        self.assertNotIn(self.tempdir.name, json.dumps(receipt))

    def test_existing_different_lock_with_the_same_id_is_not_overwritten(self):
        lock, _ = resolve_runtime_lock(self._request(), "bundle-copy")
        before = self._lock_file(lock["runtime_lock_id"]).read_text(encoding="utf-8")
        copy_root = Path(self.tempdir.name) / "runtime-copy"
        shutil.copytree(self.runtime_a, copy_root)  # identical bytes elsewhere: same build id and bindings
        with self.assertRaisesRegex(RuntimeError, "different lock already uses this id"):
            resolve_runtime_lock(self._request(copy_root), "bundle-copy")
        self.assertEqual(self._lock_file(lock["runtime_lock_id"]).read_text(encoding="utf-8"), before)
        again, _ = resolve_runtime_lock(self._request(), "bundle-copy")  # same lock: rewritten in place
        self.assertEqual(again["runtime_lock_id"], lock["runtime_lock_id"])

    def test_new_lock_is_published_inside_the_collision_guard(self):
        from infergrade import runtime_locks
        from infergrade.process_locks import file_lock

        write = runtime_locks._atomic_write_json

        def check_guard(path, payload):
            with self.assertRaisesRegex(RuntimeError, "busy"):
                with file_lock(path.parent / ".create.lock", blocking=False):
                    self.fail("a second creator could bypass the collision check")
            write(path, payload)

        with mock.patch.object(runtime_locks, "_atomic_write_json", side_effect=check_guard) as publish:
            resolve_runtime_lock(self._request(), "bundle-concurrent")
        publish.assert_called_once()

    def test_resume_rejects_an_explicitly_empty_role_list(self):
        _, summary = resolve_runtime_lock(self._request(), "bundle-missing-roles")
        with self.assertRaisesRegex(RuntimeError, "roles differ"):
            resolve_runtime_lock(self._request(), "bundle-missing-roles", existing_summary=dict(summary, locked_roles=[]))

    def test_resume_requires_the_owning_bundle(self):
        lock, summary = resolve_runtime_lock(self._request(), "bundle-owner")
        before = self._lock_file(lock["runtime_lock_id"]).read_text(encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "different bundle"):
            resolve_runtime_lock(self._request(), "bundle-other", existing_summary=summary)
        self.assertEqual(self._lock_file(lock["runtime_lock_id"]).read_text(encoding="utf-8"), before)

    def test_resume_refuses_a_stored_lock_with_a_changed_role_mapping(self):
        lock, summary = resolve_runtime_lock(self._request(), "bundle-tamper")
        path = self._lock_file(lock["runtime_lock_id"])
        stored = json.loads(path.read_text(encoding="utf-8"))
        paths = stored["resolved_paths"]
        paths["cli"], paths["server"] = paths["server"], paths["cli"]
        path.write_text(json.dumps(stored), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "does not bind role"):
            resolve_runtime_lock(self._request(), "bundle-tamper", existing_summary=summary)
        for item in stored["files"]:  # roles swapped consistently in the records too
            item["roles"] = [{"cli": "server", "server": "cli"}.get(r, r) for r in item["roles"]]
        stored["status"] = "active"
        path.write_text(json.dumps(stored), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "role binding does not match its id"):
            resolve_runtime_lock(self._request(), "bundle-tamper", existing_summary=summary)

    def test_legacy_lock_resumes_when_verifiable(self):
        lock, summary = resolve_runtime_lock(self._request(), "bundle-legacy")
        stored = json.loads(self._lock_file(lock["runtime_lock_id"]).read_text(encoding="utf-8"))
        stored.pop("role_bindings")
        legacy_id = _canonical_sha256({"lock_version": stored["lock_version"], "bundle_id": "bundle-legacy",
                                       "runtime_build_id": stored["runtime_build_id"],
                                       "resolved_roles": sorted(stored["resolved_paths"])})
        stored["runtime_lock_id"] = legacy_id
        self._lock_file(legacy_id).write_text(json.dumps(stored), encoding="utf-8")
        legacy_summary = dict(summary, runtime_lock_id=legacy_id)
        request = self._swapped_request()
        resumed, _ = resolve_runtime_lock(request, "bundle-legacy", existing_summary=legacy_summary)
        self.assertEqual(resumed["runtime_lock_id"], legacy_id)
        self.assertEqual(request.llama_cpp_server_path, str((self.runtime_a / "llama-server").resolve()))
        stored["runtime_lock_id"] = "0" * 64  # an id that does not recompute is refused
        self._lock_file("0" * 64).write_text(json.dumps(stored), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "does not match progress|does not recompute"):
            resolve_runtime_lock(self._request(), "bundle-legacy",
                                 existing_summary=dict(summary, runtime_lock_id="0" * 64))

    def test_managed_roles_are_bound_and_resume(self):
        managed_root = self._write_managed_selection(self.runtime_a)
        request = self._request()
        for field in ("llama_cpp_cli_path", "llama_cpp_server_path", "llama_cpp_perplexity_path"):
            setattr(request, field, None)
        lock, summary = resolve_runtime_lock(request, "bundle-managed-roles")
        self.assertIn(["server", "llama-server", hashlib.sha256((self.runtime_a / "llama-server").read_bytes())
                       .hexdigest()], lock["role_bindings"])
        resumed = self._request(self.runtime_b)
        resolve_runtime_lock(resumed, "bundle-managed-roles", existing_summary=summary)
        self.assertEqual(resumed.llama_cpp_server_path, str((managed_root / "llama-server").resolve()))

    def test_shared_role_file_binds_both_roles_and_resumes(self):
        shared = self.runtime_a / "llama-cli"
        request = self._request()
        request.llama_cpp_server_path = str(shared)
        request.llama_cpp_perplexity_path = None
        with mock.patch("infergrade.runtime_locks._resolve_file",
                        side_effect=lambda candidate: _resolve_file(candidate) if candidate == str(shared) else None):
            lock, summary = resolve_runtime_lock(request, "bundle-shared-binding")
            resolve_runtime_lock(self._request(), "bundle-shared-binding", existing_summary=summary)
        self.assertEqual([b[0] for b in lock["role_bindings"]], ["cli", "server"])
        self.assertEqual(lock["role_bindings"][0][1:], lock["role_bindings"][1][1:])


if __name__ == "__main__":
    unittest.main()
