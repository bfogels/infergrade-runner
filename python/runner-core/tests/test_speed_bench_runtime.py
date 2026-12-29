import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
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
from own_harness_cache import use_own_harness_cache  # noqa: E402


def setUpModule():
    use_own_harness_cache()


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

    def _refused_bench(self, *extra):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        from infergrade import cli
        from test_speed_bench import write_synthetic_gguf

        model = Path(self.tempdir) / "private-model.gguf"
        write_synthetic_gguf(model)
        out, err = StringIO(), StringIO()
        with mock.patch("subprocess.Popen", side_effect=AssertionError("no process may start")), \
                mock.patch("shutil.which", return_value=None), redirect_stdout(out), redirect_stderr(err):
            code = cli.main(["bench", str(model), "--json", *extra])
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        message = err.getvalue()
        self.assertIn("Nothing was measured", message)
        self.assertNotIn(self.tempdir, message)
        self.assertNotIn(model.name, message)
        return message

    def test_bench_recovery_for_missing_and_invalid_catalog(self):
        shutil.rmtree(self.cache.llama / "catalog")
        message = self._refused_bench()
        self.assertIn("infergrade-runner runtime catalog-refresh", message)
        self.assertIn("Advanced", message)
        self.assertIn("If refresh reports expired metadata", message)
        self.assertNotIn("runtime install", message)
        self.cache.write_catalog({}, corrupt_digest=True)
        message = self._refused_bench()
        self.assertIn("catalog-refresh", message)
        self.assertIn("If refresh reports expired metadata", message)
        self.assertNotIn("catalog-use", message)

    def test_malformed_target_does_not_recommend_a_catalog_install(self):
        for target in ("invalid", {"custom": ["invalid"]}):
            with self.subTest(target=target):
                self.cache.write_catalog({"broken": target})
                message = self._refused_bench()
                self.assertIn("catalog-refresh", message)
                self.assertNotIn("catalog-use", message)

    def test_bench_recovery_distinguishes_catalog_pin_from_explicit_build(self):
        target = "infergrade/llama-cpp/b22222/test.tar.gz"
        missing = "d" * 64
        spec = self.cache.target(missing, "b22222", rollback=self.rollback)
        spec["custom"]["rollback_runtime_id"] = "managed-previous"
        self.cache.write_catalog({target: spec})
        history = self.cache.llama / "selection-history" / (self.rollback + ".json")
        record = json.loads(history.read_text())
        record["source"] = "managed_download"
        history.write_text(json.dumps(record))
        message = self._refused_bench()
        self.assertIn("catalog-use --target %s --consent-build %s" % (target, missing), message)
        self.assertIn("selected runtime", message)
        self.cache.write_catalog({"unsafe target; echo injected": spec})
        message = self._refused_bench()
        self.assertNotIn("injected", message)
        self.assertNotIn("catalog-use --target", message)
        self.cache.write_catalog({target: spec})
        explicit = self._refused_bench("--runtime-build-id", "e" * 64)
        self.assertNotIn("catalog-use", explicit)
        self.assertNotIn(missing, explicit)

    # Optional hint for the selected managed build when the default pin is missing.

    def _pin_missing_with_selection(self, release="b9000", binaries=None):
        self.missing_pin = "d" * 64
        self.missing_target = "infergrade/llama-cpp/b22222/test.tar.gz"
        self.cache.write_catalog({self.missing_target: self.cache.target(self.missing_pin, "b22222",
                                                                         rollback=self.rollback)})
        args = {"binaries": binaries} if binaries is not None else {}
        build_id, folder, record = self.cache.add_build(release, **args)
        record["source"] = "managed_download"  # as the native writer records a managed selection
        (self.cache.llama / "selection-history" / (build_id + ".json")).write_text(json.dumps(record))
        (self.cache.llama / "selected_runtime.json").write_text(json.dumps(record))
        return build_id, folder, record

    def _pin_missing_error(self, runtime_build_id=None):
        with mock.patch("subprocess.Popen", side_effect=AssertionError("no process may start")):
            with self.assertRaises(sbr.PinnedRuntimeError) as ctx:
                sbr.resolve_managed_bench_binary(runtime_build_id)
        return ctx.exception

    def assertNoHint(self, message):
        self.assertNotIn("--runtime-build-id", message)
        self.assertNotIn("Optional:", message)

    def test_missing_pin_offers_the_verified_selected_build(self):
        selected, folder, _ = self._pin_missing_with_selection()
        message = self._refused_bench()
        self.assertIn("`--runtime-build-id %s`" % selected, message)
        self.assertIn("not the catalog pin", message)
        self.assertIn("only to this machine and that exact build", message)
        self.assertIn("version and workload checks", message)
        self.assertIn("without changing any selection", message)
        self.assertNotIn(str(folder), message)
        hint = "\n".join(sbr._selected_alternative_hint(self._pin_missing_error()))
        self.assertNotIn(self.missing_target, hint)
        self.assertNotIn("catalog-use", hint)
        self.assertNotIn(self.tempdir, hint)
        # The suggested id resolves as an explicit unpinned build without changing the selection.
        before = (self.cache.llama / "selected_runtime.json").read_bytes()
        identity = sbr.resolve_managed_bench_binary(selected)["identity"]
        self.assertEqual(identity["selection_basis"], "explicit_managed_build_unpinned")
        self.assertEqual((self.cache.llama / "selected_runtime.json").read_bytes(), before)

    def test_no_hint_without_a_usable_selection(self):
        self._pin_missing_with_selection()
        path = self.cache.llama / "selected_runtime.json"
        for bad in (None, [], "invalid", {"runtime_build": "invalid"},
                    {"runtime_build": {"runtime_build_id": "f" * 12}},
                    {"runtime_build": {"runtime_build_id": "f" * 64}}):
            with self.subTest(bad=bad):
                if bad is None:
                    path.unlink()
                else:
                    path.write_text(json.dumps(bad))
                self.assertIsNone(self._pin_missing_error().selected_alternative)
                self.assertNoHint(self._refused_bench())

    def test_no_hint_when_the_selected_build_lacks_the_bench_tool(self):
        self._pin_missing_with_selection(binaries=("llama-cli", "llama-server", "llama-perplexity"))
        self.assertIsNone(self._pin_missing_error().selected_alternative)
        self.assertNoHint(self._refused_bench())

    def test_no_hint_when_a_selected_file_changed(self):
        _, folder, _ = self._pin_missing_with_selection()
        (folder / "llama-batched-bench").write_bytes(b"tampered")
        self.assertIsNone(self._pin_missing_error().selected_alternative)
        self.assertNoHint(self._refused_bench())

    def test_no_hint_for_an_unnumbered_release(self):
        self._pin_missing_with_selection(release="custom7")
        self.assertIsNone(self._pin_missing_error().selected_alternative)
        self.assertNoHint(self._refused_bench())

    def test_no_hint_for_explicit_requests(self):
        selected, _, _ = self._pin_missing_with_selection()
        for requested in (self.missing_pin, "e" * 64):
            with self.subTest(requested=requested[:4]):
                self.assertIsNone(self._pin_missing_error(requested).selected_alternative)
                self.assertNoHint(self._refused_bench("--runtime-build-id", requested).replace(
                    "Omit --runtime-build-id", ""))
                self.assertNotIn(selected, self._refused_bench("--runtime-build-id", requested))

    def test_no_hint_when_the_selection_changes_while_checking(self):
        _, _, record = self._pin_missing_with_selection()
        changed = json.loads(json.dumps(record))
        changed["runtime_id"] = "changed"
        real = sbr._verify_bench_package

        def moving(*args, **kwargs):
            result = real(*args, **kwargs)
            (self.cache.llama / "selected_runtime.json").write_text(json.dumps(changed))
            return result

        with mock.patch.object(sbr, "_verify_bench_package", side_effect=moving):
            self.assertIsNone(self._pin_missing_error().selected_alternative)

    def test_no_hint_when_the_catalog_changes_while_checking(self):
        self._pin_missing_with_selection()
        real = sbr.read_active_catalog
        calls = []

        def moving(root=None):
            calls.append(1)
            catalog = dict(real(root))
            if len(calls) > 1:
                catalog["generation"] = "4-moved"
            return catalog

        with mock.patch.object(sbr, "read_active_catalog", side_effect=moving):
            self.assertIsNone(self._pin_missing_error().selected_alternative)
        self.assertEqual(len(calls), 2)  # one resolve read and one change check; no second resolver pass

    def test_no_hint_for_other_failures(self):
        selected, _, _ = self._pin_missing_with_selection()
        shutil.rmtree(self.cache.llama / "catalog")
        self.assertNotIn(selected, self._refused_bench())
        self.cache.write_catalog({}, corrupt_digest=True)
        self.assertNotIn(selected, self._refused_bench())
        # A present pin without the bench tool is a different failure and gets no alternative.
        pin, _, _ = self.cache.add_build("b23000", binaries=("llama-cli", "llama-server"))
        self.cache.write_catalog({self.missing_target: self.cache.target(pin, "b23000", rollback=self.rollback)})
        self.assertNotIn(selected, self._refused_bench())

    def test_only_boolean_true_verifies_the_selection_checksum(self):
        selected, _, record = self._pin_missing_with_selection()
        history = self.cache.llama / "selection-history" / (selected + ".json")
        for value in ("false", "true", "no", "0", 1, [0], {"checked": False}, False, None, 0, ""):
            with self.subTest(value=value):
                record["archive"]["checksum_verified"] = value
                self._write_selection(record)
                history.write_text(json.dumps(record))
                self.assertIsNone(self._pin_missing_error().selected_alternative)
                self.assertNotIn(selected, self._refused_bench())
                with self.assertRaises(sbr.PinnedRuntimeError):
                    sbr.resolve_managed_bench_binary(selected)

    def test_genuinely_checked_receipt_still_verifies(self):
        selected, _, _ = self._pin_missing_with_selection()
        self.assertEqual(self._pin_missing_error().selected_alternative, selected)
        self.assertEqual(sbr.resolve_managed_bench_binary(selected)["identity"]["runtime_build_id"], selected)

    def test_unchecked_source_assertion_is_not_verified(self):
        selected, _, record = self._pin_missing_with_selection()
        assertion_path = Path(record["runtime_build"]["source_assertion_path"])
        assertion = json.loads(assertion_path.read_text())
        for value in (False, "true", 1):
            with self.subTest(value=value):
                assertion["archive"]["checksum_verified"] = value
                assertion_path.write_text(json.dumps(assertion))
                self.assertIsNone(self._pin_missing_error().selected_alternative)
                with self.assertRaises(sbr.PinnedRuntimeError):
                    sbr.resolve_managed_bench_binary(selected)

    # Contradictory selections and unreadable pin history.

    def _write_selection(self, record):
        (self.cache.llama / "selected_runtime.json").write_text(json.dumps(record))

    def test_no_hint_for_a_non_managed_selection_source(self):
        selected, _, record = self._pin_missing_with_selection()
        for source in ("manual", "local_binary", None, ["managed_download"]):
            with self.subTest(source=source):
                if source is None:
                    record.pop("source", None)
                else:
                    record["source"] = source
                self._write_selection(record)
                self.assertIsNone(self._pin_missing_error().selected_alternative)
                self.assertNotIn(selected, self._refused_bench())

    def test_no_hint_when_the_selection_names_another_runtime(self):
        selected, _, record = self._pin_missing_with_selection()
        for runtime_id in ("different-runtime", None, "llama-cpp-b9000-test "):
            with self.subTest(runtime_id=runtime_id):
                record["runtime_id"] = runtime_id
                self._write_selection(record)
                self.assertIsNone(self._pin_missing_error().selected_alternative)
                self.assertNotIn(selected, self._refused_bench())

    def test_no_hint_without_the_registered_cli(self):
        selected, folder, record = self._pin_missing_with_selection()
        outside = Path(self.tempdir) / "llama-cli"
        outside.write_bytes(b"#!/bin/sh\n")
        for cli in (str(folder / "absent"), str(folder / "llama-server"), str(outside)):
            with self.subTest(cli=Path(cli).name):
                record["binaries"]["cli"] = cli
                self._write_selection(record)
                self.assertIsNone(self._pin_missing_error().selected_alternative)
                self.assertNotIn(selected, self._refused_bench())

    def test_unreadable_pin_history_is_not_missing(self):
        selected, _, _ = self._pin_missing_with_selection()
        history = self.cache.llama / "selection-history" / (self.missing_pin + ".json")
        for content in (b"{", b"\xff\xfe", b""):
            with self.subTest(content=content):
                history.write_bytes(content)
                error = self._pin_missing_error()
                self.assertEqual(error.kind, "build_unverified")
                self.assertIsNone(error.selected_alternative)
                message = self._refused_bench()
                self.assertNotIn(selected, message)
                self.assertNotIn("catalog-use", message)
                self.assertNotIn("Install selected build", message)
        history.unlink()
        self.assertEqual(self._pin_missing_error().kind, "build_missing")
        history.mkdir()
        self.assertEqual(self._pin_missing_error().kind, "build_unverified")

    def test_valid_selected_rollback_and_explicit_lookups_still_work(self):
        selected, _, _ = self._pin_missing_with_selection()
        self.assertEqual(self._pin_missing_error().selected_alternative, selected)
        # Explicit lookups keep their behaviour; the stricter hint checks apply to the hint only.
        _, _, legacy = self.cache.add_build("b8000")
        identity = sbr.resolve_managed_bench_binary(legacy["runtime_build"]["runtime_build_id"])["identity"]
        self.assertEqual(identity["selection_basis"], "explicit_managed_build_unpinned")
        rollback = sbr.resolve_managed_bench_binary(self.rollback)["identity"]
        self.assertEqual(rollback["selection_basis"], "catalog_rollback")
        missing = self._pin_missing_error("e" * 64)
        self.assertEqual(missing.kind, "build_missing")
        self.assertIsNone(missing.selected_alternative)

    def test_bench_never_guesses_how_to_install_a_missing_rollback(self):
        spec = self.cache.target("d" * 64, "b22222", rollback=self.rollback)
        spec["custom"]["rollback_runtime_id"] = "managed-previous"
        self.cache.write_catalog({"safe-target": spec})
        history = self.cache.llama / "selection-history" / (self.rollback + ".json")
        record = json.loads(history.read_text())
        record["source"] = "managed_download"
        history.write_text(json.dumps(record))
        shutil.rmtree(self.cache.llama / "builds" / self.rollback)
        for state in ("directory removed", "malformed", "missing"):
            with self.subTest(state=state):
                if state == "malformed":
                    history.write_text(json.dumps({"runtime_build": "malformed"}))
                elif state == "missing":
                    history.unlink()
                message = self._refused_bench()
                self.assertIn(self.rollback, message)
                self.assertIn("full build ID", message)
                self.assertNotIn("catalog-use --target", message)
                self.assertNotIn("runtime install", message)
                self.assertNotIn("--execute", message)

    def test_bench_recovery_distinguishes_changed_bytes_from_missing_tool(self):
        (self.pinned_dir / "llama-batched-bench").write_bytes(b"changed")
        message = self._refused_bench()
        self.assertIn("changed since installation", message)
        self.assertNotIn("Reinstall", message)
        self.assertNotIn("catalog-use", message)
        build, _, _ = self.cache.add_build("b22222", binaries=("llama-cli", "llama-server"))
        self.cache.write_catalog({"upstream": self.cache.target(build, "b22222")})
        message = self._refused_bench()
        self.assertIn("does not include llama-batched-bench", message)
        self.assertNotIn("catalog-use", message)

    def _make_rollback(self, binaries=("llama-cli", "llama-server", "llama-perplexity"), source="managed_download"):
        build_id, folder, record = self.cache.add_build("b21000", binaries=binaries)
        history = self.cache.llama / "selection-history" / (build_id + ".json")
        if source is not None:
            record["source"] = source
        history.write_text(json.dumps(record))
        self.cache.write_catalog({"test/target": self.cache.target("d" * 64, "b22222", rollback=build_id)})
        return build_id, folder, record, history

    def assert_no_install_advice(self, message, build_id):
        self.assertIn("could not confirm the required rollback build %s" % build_id[:12], message)
        for text in ("catalog-use --target", "Install selected build", "runtime install", "--execute"):
            self.assertNotIn(text, message)

    def test_verified_rollback_gets_catalog_advice(self):
        build_id, _, _, _ = self._make_rollback()
        message = self._refused_bench()
        self.assertIn("verified the installed managed package for rollback build %s" % build_id[:12], message)
        self.assertIn("catalog-use --target %s --consent-build %s" % ("test/target", "d" * 64), message)
        self.assertIn("changes the selected runtime", message)

    def test_rollback_need_not_contain_the_bench_tool(self):
        self._make_rollback(binaries=("llama-cli", "llama-server"))
        self.assertIn("catalog-use --target", self._refused_bench())

    def test_stale_empty_directory_gets_no_advice(self):
        build_id, _, _, _ = self._make_rollback()
        package = self.cache.llama / "builds" / build_id
        shutil.rmtree(package)
        package.mkdir()
        self.assert_no_install_advice(self._refused_bench(), build_id)

    def test_stub_record_gets_no_advice(self):
        build_id, _, _, history = self._make_rollback()
        history.write_text(json.dumps({"source": "managed_download", "runtime_build": {"runtime_build_id": build_id}}))
        self.assert_no_install_advice(self._refused_bench(), build_id)

    def test_record_without_server_gets_no_advice(self):
        build_id, _, record, history = self._make_rollback()
        record["binaries"].pop("server")
        history.write_text(json.dumps(record))
        self.assert_no_install_advice(self._refused_bench(), build_id)

    def test_missing_server_file_gets_no_advice(self):
        build_id, folder, _, _ = self._make_rollback()
        (folder / "llama-server").unlink()
        self.assert_no_install_advice(self._refused_bench(), build_id)

    def test_changed_package_file_gets_no_advice(self):
        build_id, folder, _, _ = self._make_rollback()
        (folder / "llama-cli").write_bytes(b"changed\n")
        self.assert_no_install_advice(self._refused_bench(), build_id)

    def test_invalid_rollback_evidence_gets_no_install_advice(self):
        build_id, _, record, history = self._make_rollback()
        for item in (1, dict(record, source="manual"), dict(record, runtime_build={"runtime_build_id": "a" * 64}),
                     dict(record, binaries=dict(record["binaries"], server="broken\0path")),
                     dict(record, archive=dict(record["archive"], checksum_verified="false"))):
            with self.subTest(item=item):
                history.write_text(json.dumps(item))
                self.assert_no_install_advice(self._refused_bench(), build_id)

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
