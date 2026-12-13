import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade import runtime_locks  # noqa: E402
from infergrade import speed_bench_runtime as sbr  # noqa: E402


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FakeRuntimeCache:
    """A miniature Runner runtime cache with real registry and source-assertion identities."""

    def __init__(self, root):
        self.root = Path(root)
        self.llama = self.root / "llama.cpp"
        self.keys = sbr._platform_keys()

    def add_build(self, release, binaries=("llama-cli", "llama-server", "llama-perplexity", "llama-batched-bench")):
        staging = self.root / ("staging-" + release)
        folder = staging / ("llama-" + release)
        folder.mkdir(parents=True)
        for name in binaries:
            (folder / name).write_bytes(("#!/bin/sh\necho %s %s\n" % (name, release)).encode())
            os.chmod(folder / name, 0o755)
        (folder / "libggml.0.1.dylib").write_bytes(b"lib-" + release.encode())
        os.symlink("libggml.0.1.dylib", folder / "libggml.dylib")
        files = []
        for path in sorted(staging.rglob("*"), key=lambda p: p.as_posix()):
            if not path.is_file():
                continue
            resolved = path.resolve()
            files.append({
                "relative_path": path.relative_to(staging).as_posix(),
                "kind": "regular",
                "mode": resolved.stat().st_mode & 0o777,
                "size_bytes": resolved.stat().st_size,
                "sha256": _sha(resolved),
            })
        identity = {
            "identity_version": "infergrade_runtime_build_v1",
            "runtime_family": "llama.cpp",
            "runtime_interface": "llama_cpp_cli_server_v1",
            "platform": {"system": self.keys["system"], "arch": sorted(self.keys["arches"])[0]},
            "content_scope": "managed_package",
            "files": files,
        }
        build_id = runtime_locks._canonical_sha256(identity)
        package_root = self.llama / "builds" / build_id
        package_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(package_root))
        registry_path = self.llama / "build-metadata" / (build_id + ".json")
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        registry_path.write_text(json.dumps({
            "registry_version": "infergrade_runtime_build_registry_v1",
            "runtime_build_id": build_id,
            "identity": identity,
        }))
        archive_sha = hashlib.sha256(("archive-" + release).encode()).hexdigest()
        assertion = {
            "assertion_version": "infergrade_runtime_source_assertion_v1",
            "runtime_build_id": build_id,
            "runtime_id": "llama-cpp-%s-test" % release,
            "origin": "managed_download",
            "maturity": "reviewed_candidate",
            "provenance": "fixture",
            "archive": {"sha256": archive_sha, "checksum_verified": True, "independent_signature_verified": False},
        }
        assertion_id = runtime_locks._canonical_sha256(assertion)
        assertion_path = self.llama / "source-assertions" / build_id / (assertion_id + ".json")
        assertion_path.parent.mkdir(parents=True, exist_ok=True)
        assertion_path.write_text(json.dumps(assertion))
        folder = package_root / ("llama-" + release)
        record = {
            "binaries": {"cli": str(folder / "llama-cli"), "server": str(folder / "llama-server"),
                         "perplexity": str(folder / "llama-perplexity")},
            "archive": dict(assertion["archive"]),
            "runtime_build": {
                "content_scope": "managed_package",
                "identity_version": "infergrade_runtime_build_v1",
                "manifest_path": str(registry_path),
                "package_root": str(package_root),
                "runtime_build_id": build_id,
                "source_assertion_id": assertion_id,
                "source_assertion_path": str(assertion_path),
            },
            "runtime_id": assertion["runtime_id"],
            "upstream": {"release": release},
        }
        history = self.llama / "selection-history" / (build_id + ".json")
        history.parent.mkdir(parents=True, exist_ok=True)
        history.write_text(json.dumps(record))
        return build_id, folder, record

    def write_catalog(self, targets, corrupt_digest=False):
        payload = json.dumps({"signed": {"version": 3, "expires_unix": 0, "targets": targets}}).encode()
        generation = self.llama / "catalog" / "generations" / "3-test"
        generation.mkdir(parents=True, exist_ok=True)
        (generation / "targets.json").write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        (self.llama / "catalog" / "active.json").write_text(json.dumps({
            "generation": "3-test", "targets_sha256": "0" * 64 if corrupt_digest else digest,
        }))

    def target(self, build_id, release, family="llama.cpp", maturity="reviewed_candidate", rollback=None):
        return {"custom": {
            "runtime_family": family, "system": self.keys["system"], "arch": sorted(self.keys["arches"])[0],
            "runtime_build_id": build_id, "runtime_id": "llama-cpp-%s-test" % release, "maturity": maturity,
            "upstream": {"release": release}, "rollback_runtime_build_id": rollback,
        }}


class PinnedBenchRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="ig-bench-runtime-")
        self.cache = FakeRuntimeCache(self.tempdir)
        self.env = mock.patch.dict(os.environ, {"INFERGRADE_RUNTIME_CACHE_DIR": self.tempdir})
        self.env.start()
        self.pinned, self.pinned_dir, self.pinned_record = self.cache.add_build("b20000")
        self.rollback, _, _ = self.cache.add_build("b19000")
        fork, _, _ = self.cache.add_build("fork1")
        self.cache.write_catalog({
            "infergrade/llama-cpp/b20000/test.tar.gz": self.cache.target(self.pinned, "b20000", rollback=self.rollback),
            "infergrade/fork/fork1/test.tar.gz": self.cache.target(fork, "fork1", family="llama.cpp-fork", maturity="stable"),
        })

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tempdir)

    def test_resolves_and_verifies_the_catalog_pin(self):
        resolved = sbr.resolve_managed_bench_binary()
        identity = resolved["identity"]
        self.assertEqual(identity["runtime_build_id"], self.pinned)
        self.assertEqual(identity["build"], "b20000")
        self.assertEqual(identity["selection_basis"], "active_signed_catalog")
        self.assertTrue(identity["pinned"])
        self.assertEqual(identity["runtime_id"], "llama-cpp-b20000-test")
        self.assertIn("registry files matched", identity["package_verification"])
        self.assertIn("not re-verified", identity["catalog"]["signature_check"])
        self.assertEqual(identity["bench_tool"]["sha256"], _sha(self.pinned_dir / "llama-batched-bench"))
        self.assertEqual(Path(resolved["binary_path"]).name, "llama-batched-bench")
        self.assertIsNone(identity["selected_runtime_build_id"])
        self.assertIsNone(identity["differs_from_selected_runtime"])
        self.assertNotIn(self.tempdir, json.dumps(identity))

    def test_installed_label_cannot_override_a_conflicting_catalog_pin(self):
        self.cache.write_catalog({"x": self.cache.target(self.pinned, "b10069")})
        with self.assertRaisesRegex(sbr.PinnedRuntimeError, "conflicts with the active catalog"):
            sbr.resolve_managed_bench_binary()

    def test_rollback_and_unpinned_builds_are_labelled(self):
        rollback = sbr.resolve_managed_bench_binary(runtime_build_id=self.rollback)
        self.assertEqual(rollback["identity"]["selection_basis"], "catalog_rollback")
        self.assertFalse(rollback["identity"]["pinned"])
        self.assertEqual(rollback["identity"]["build"], "b19000")
        other, _, _ = self.cache.add_build("b18000")
        unpinned = sbr.resolve_managed_bench_binary(runtime_build_id=other)
        self.assertEqual(unpinned["identity"]["selection_basis"], "explicit_managed_build_unpinned")
        self.assertFalse(unpinned["identity"]["pinned"])

    def test_selected_runtime_equal_requires_a_full_build_id(self):
        path = self.cache.llama / "selected_runtime.json"
        path.write_text(json.dumps(self.pinned_record))
        identity = sbr.resolve_managed_bench_binary()["identity"]
        self.assertEqual(identity["selected_runtime_build_id"], self.pinned)
        self.assertIs(identity["differs_from_selected_runtime"], False)
        for bad in ([], "invalid", {"runtime_build": "invalid"},
                    {"runtime_build": {"runtime_build_id": self.pinned[:12]}}):
            with self.subTest(bad=bad):
                path.write_text(json.dumps(bad))
                identity = sbr.resolve_managed_bench_binary()["identity"]
                self.assertIsNone(identity["selected_runtime_build_id"])
                self.assertIsNone(identity["differs_from_selected_runtime"])

    def test_selected_runtime_difference_is_reported(self):
        _, _, record = self.cache.add_build("b9000")
        (self.cache.llama / "selected_runtime.json").write_text(json.dumps(record))
        identity = sbr.resolve_managed_bench_binary()["identity"]
        self.assertTrue(identity["differs_from_selected_runtime"])
        self.assertEqual(identity["selected_runtime_build_id"], record["runtime_build"]["runtime_build_id"])
        self.assertEqual(identity["selected_runtime_id"], "llama-cpp-b9000-test")

    def test_tampered_runtime_file_is_refused(self):
        (self.pinned_dir / "libggml.0.1.dylib").write_bytes(b"tampered")
        with self.assertRaisesRegex(sbr.PinnedRuntimeError, "changed since installation"):
            sbr.resolve_managed_bench_binary()

    def test_tampered_bench_tool_is_refused(self):
        (self.pinned_dir / "llama-batched-bench").write_bytes(b"#!/bin/sh\necho swapped\n")
        with self.assertRaisesRegex(sbr.PinnedRuntimeError, "changed since installation"):
            sbr.resolve_managed_bench_binary()

    def test_catalog_digest_mismatch_is_refused(self):
        self.cache.write_catalog({"x": self.cache.target(self.pinned, "b20000")}, corrupt_digest=True)
        with self.assertRaisesRegex(sbr.PinnedRuntimeError, "do not match"):
            sbr.resolve_managed_bench_binary()

    def test_missing_build_is_not_downloaded(self):
        with self.assertRaisesRegex(sbr.PinnedRuntimeError, "does not download"):
            sbr.resolve_managed_bench_binary(runtime_build_id="f" * 64)

    def test_pinned_build_without_the_bench_tool_is_refused_without_fallback(self):
        build, _, _ = self.cache.add_build("b21000", binaries=("llama-cli", "llama-server", "llama-perplexity"))
        self.cache.write_catalog({"infergrade/llama-cpp/b21000/test.tar.gz": self.cache.target(build, "b21000")})
        # A same-named tool elsewhere (for example on PATH) must never be used.
        path_dir = Path(self.tempdir) / "path-bin"
        path_dir.mkdir()
        (path_dir / "llama-batched-bench").write_bytes(b"#!/bin/sh\n")
        os.chmod(path_dir / "llama-batched-bench", 0o755)
        with mock.patch.dict(os.environ, {"PATH": str(path_dir)}), \
                mock.patch("shutil.which", side_effect=AssertionError("PATH must not be searched")):
            with self.assertRaisesRegex(sbr.PinnedRuntimeError, "does not include llama-batched-bench"):
                sbr.resolve_managed_bench_binary()

    def test_no_catalog_means_no_runtime(self):
        shutil.rmtree(self.cache.llama / "catalog")
        with self.assertRaisesRegex(sbr.PinnedRuntimeError, "does not download"):
            sbr.resolve_managed_bench_binary()

    def test_only_the_batched_bench_tool_is_supported(self):
        with self.assertRaisesRegex(sbr.PinnedRuntimeError, "Unsupported"):
            sbr.resolve_managed_bench_binary(binary_name="llama-bench")


if __name__ == "__main__":
    unittest.main()
