"""Bundle evidence writers use the atomic helper: injected failures at real call sites never leave damaged JSON,
completed results stay byte-identical on resume, and no completed profile runs again."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import dataclasses
import errno
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from infergrade import atomic_json, runner
from infergrade import runtime_locks as rl
from infergrade.adapters.base import BaseAdapter
from infergrade.models import RunRequest

PROFILES = ["interactive_chat_v1", "batch_generation_v1", "long_context_v1"]


class CountingAdapter(BaseAdapter):
    """Simulated metrics; with native=True it reports a real (non-simulated) run so a runtime lock is used."""

    def __init__(self, native=False):
        super().__init__()
        self.calls, self.native = [], native

    def resolve_version(self, simulate=True, request=None, **kwargs):
        return "llama.cpp-test"

    def run_deployment_profile(self, request, profile_id, progress_callback=None):
        self.calls.append(profile_id)
        if self.native:
            request = dataclasses.replace(request, simulate=True)
        return super().run_deployment_profile(request, profile_id, progress_callback=progress_callback)


class Faults:
    """Fails one write of the real helper: 'partial' (bytes reach the temporary file, then ENOSPC),
    'replace' (os.replace fails) or 'dirsync' (directory sync fails after a successful replace)."""

    def __init__(self, kind, name, occurrence=1, when=None):
        self.kind, self.name, self.occurrence, self.when = kind, name, occurrence, when
        self.seen, self.target, self.payload, self.fired = 0, None, None, False
        self.real_dumps, self.real_mkstemp = atomic_json.dumps_like_write_json, atomic_json.tempfile.mkstemp
        self.real_fdopen, self.real_replace = os.fdopen, os.replace
        self.real_sync = atomic_json._sync_directory

    def _armed(self):
        return not self.fired and self.target == self.name

    def dumps(self, payload):
        self.payload = payload
        return self.real_dumps(payload)

    def mkstemp(self, *args, **kwargs):
        self.target = kwargs["prefix"][1:-1]
        if self.target == self.name and (self.when is None or self.when(self.payload)):
            self.seen += 1
        return self.real_mkstemp(*args, **kwargs)

    def _hit(self):
        return self._armed() and self.seen == self.occurrence and (self.when is None or self.when(self.payload))

    def fdopen(self, fd, *args, **kwargs):
        handle = self.real_fdopen(fd, *args, **kwargs)
        if self.kind != "partial" or not self._hit():
            return handle
        self.fired = True
        real_write = handle.write

        def write(text):
            real_write(text[: len(text) // 2])
            handle.flush()
            raise OSError(errno.ENOSPC, "synthetic disk full")

        handle.write = write
        return handle

    def replace(self, source, target):
        if self.kind == "replace" and self._hit():
            self.fired = True
            raise OSError(errno.EIO, "synthetic replace failure")
        result = self.real_replace(source, target)
        if self.kind == "dirsync" and self._hit():
            self.fired = "after_replace"
        return result

    def sync(self, directory):
        if self.fired == "after_replace":
            self.fired = True
            raise OSError(errno.EIO, "synthetic directory sync failure")
        return self.real_sync(directory)

    def patches(self):
        return [mock.patch.object(atomic_json, "dumps_like_write_json", side_effect=self.dumps),
                mock.patch.object(atomic_json.tempfile, "mkstemp", side_effect=self.mkstemp),
                mock.patch.object(atomic_json.os, "fdopen", side_effect=self.fdopen),
                mock.patch.object(atomic_json.os, "replace", side_effect=self.replace),
                mock.patch.object(atomic_json, "_sync_directory", side_effect=self.sync)]


class AtomicBundleWriteTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="infergrade-atomic-bundle-")

    def tearDown(self):
        shutil.rmtree(self.tempdir)

    def _request(self, root, resume=False):
        return RunRequest(model="fixture/atomic", backend="llama.cpp", tier="standard", simulate=True,
                          capability="none", deployment_profiles=list(PROFILES), output_dir=str(root), resume=resume)

    def assert_no_damaged_json(self, root):
        for path in Path(root).rglob("*.json"):
            with self.subTest(path=str(path.relative_to(root))):
                json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual([p.name for p in Path(root).rglob("*.tmp")], [])

    def _results(self, root):
        return {p: (Path(root) / "results" / ("%s.json" % p)).read_bytes()
                for p in PROFILES if (Path(root) / "results" / ("%s.json" % p)).exists()}

    def _fail_then_resume(self, faults, request=None, resume_request=None, adapter=None, context=None):
        root = Path(self.tempdir) / ("%s-%s-%d" % (faults.kind, faults.name, faults.occurrence))
        adapter = adapter or CountingAdapter()
        request = request(root) if request else self._request(root)
        with mock.patch.object(runner, "get_adapter", return_value=adapter), (context or mock.MagicMock()):
            patches = faults.patches()
            for item in patches:
                item.start()
            try:
                with self.assertRaises(OSError):
                    runner.run_infergrade(request)
            finally:
                for item in reversed(patches):
                    item.stop()
            self.assertIs(faults.fired, True)
            self.assert_no_damaged_json(root)
            progress = json.loads((root / "progress.json").read_text(encoding="utf-8"))
            before = self._results(root)
            calls_before = list(adapter.calls)
            resumed = runner.run_infergrade(resume_request(root) if resume_request else self._request(root, True))
        self.assert_no_damaged_json(root)
        self.assertTrue(resumed["validation"]["valid"])
        return root, adapter, progress, before, calls_before

    def _check_finalization_failure(self, kind, name, occurrence=1, when=None):
        root, adapter, progress, before, _ = self._fail_then_resume(Faults(kind, name, occurrence, when))
        self.assertEqual({p: progress["deployment_profiles"][p]["status"] for p in PROFILES},
                         dict.fromkeys(PROFILES, "completed"))
        self.assertEqual(adapter.calls, PROFILES)  # no extra calls on resume
        self.assertEqual(self._results(root), before)  # completed results byte-identical
        return root

    def test_deployment_metrics_partial_replace_and_dirsync_failures(self):
        for kind in ("partial", "replace", "dirsync"):
            with self.subTest(kind=kind):
                root = self._check_finalization_failure(kind, "deployment_metrics.json")
                self.assertEqual(set(json.loads((root / "artifacts" / "deployment_metrics.json").read_text())),
                                 set(PROFILES))

    def test_manifest_validation_and_summary_failures(self):
        for kind, name, occurrence in (("partial", "manifest.json", 1), ("replace", "validation.json", 2),
                                       ("partial", "summary.json", 1), ("dirsync", "manifest.json", 2)):
            with self.subTest(kind=kind, name=name, occurrence=occurrence):
                self._check_finalization_failure(kind, name, occurrence)

    def test_progress_save_failure_keeps_the_previous_complete_document(self):
        def entering_finalization(payload):
            stages = (payload or {}).get("stages", {})
            return stages.get("finalization", {}).get("status") == "running"

        self._check_finalization_failure("partial", "progress.json", 1, when=entering_finalization)

    def test_unsaved_profile_result_is_absent_and_only_that_profile_reruns(self):
        root, adapter, progress, before, calls_before = self._fail_then_resume(
            Faults("partial", "long_context_v1.json"))
        self.assertEqual(progress["deployment_profiles"]["long_context_v1"]["status"], "failed")
        self.assertNotIn("long_context_v1", before)  # nothing partial; unsaved details are not recovered
        self.assertEqual(calls_before, PROFILES)
        self.assertEqual(adapter.calls, PROFILES + ["long_context_v1"])
        after = self._results(root)
        self.assertEqual({p: after[p] for p in before}, before)

    def test_profile_result_dirsync_failure_is_not_recorded_as_completed(self):
        root, adapter, progress, before, _ = self._fail_then_resume(Faults("dirsync", "long_context_v1.json"))
        self.assertEqual(progress["deployment_profiles"]["long_context_v1"]["status"], "failed")
        self.assertIn("long_context_v1", before)  # complete on disk, but not reported durable
        self.assertEqual(adapter.calls, PROFILES + ["long_context_v1"])

    def test_receipt_rewrite_failure_keeps_the_completed_result(self):
        cache = Path(self.tempdir) / "cache"
        binaries = Path(self.tempdir) / "bin"
        binaries.mkdir()
        # Cache leases use the artifact cache under the user's home separately
        # from the runtime cache. Exercise the intended write fault in isolation.
        env = {"INFERGRADE_RUNTIME_CACHE_DIR": str(cache), "HOME": self.tempdir, "USERPROFILE": self.tempdir}
        for role, name in (("CLI", "llama-cli"), ("SERVER", "llama-server"), ("PERPLEXITY", "llama-perplexity")):
            path = binaries / name
            path.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8")  # never executed
            path.chmod(0o755)
            env["INFERGRADE_LLAMA_CPP_%s" % role] = str(path)

        def native(root, resume=False):
            return dataclasses.replace(
                self._request(root, resume), simulate=False, execution_mode="local_native",
                quant_artifact_sha256="a" * 64,
            )

        context = mock.patch.multiple(runner, capture_environment=lambda *a, **k: {"accelerator_type": "gpu"})
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(rl, "selected_llama_cpp_runtime", return_value=None), \
                mock.patch.object(rl, "_installed_exact_artifact_runtime", return_value=None):
            root, adapter, progress, before, _ = self._fail_then_resume(
                Faults("partial", "interactive_chat_v1.json", occurrence=2), request=native,
                resume_request=lambda root: native(root, True), adapter=CountingAdapter(native=True), context=context)
        self.assertEqual(progress["current_stage"], "finalization")
        self.assertNotIn("runtime_receipt", json.loads(before["interactive_chat_v1"])["execution"])
        self.assertEqual(adapter.calls, PROFILES)
        for profile in PROFILES:
            record = json.loads((root / "results" / ("%s.json" % profile)).read_text(encoding="utf-8"))
            self.assertIn("runtime_receipt", record["execution"])

    def test_malformed_existing_evidence_is_refused_not_ignored(self):
        root = Path(self.tempdir) / "malformed"
        adapter = CountingAdapter()
        faults = Faults("replace", "summary.json")  # leaves an unfinished bundle with every profile completed
        with mock.patch.object(runner, "get_adapter", return_value=adapter):
            patches = faults.patches()
            for item in patches:
                item.start()
            try:
                with self.assertRaises(OSError):
                    runner.run_infergrade(self._request(root))
            finally:
                for item in reversed(patches):
                    item.stop()
            for relative in ("results/batch_generation_v1.json", "artifacts/deployment_metrics.json"):
                with self.subTest(relative=relative):
                    target = root / relative
                    good = target.read_bytes()
                    target.write_bytes(good[: len(good) // 2])  # e.g. left by an older, non-atomic writer
                    with self.assertRaises(ValueError):
                        runner.run_infergrade(self._request(root, resume=True))
                    self.assertEqual(target.read_bytes(), good[: len(good) // 2])  # not overwritten or "repaired"
                    target.write_bytes(good)
        self.assertEqual(adapter.calls, PROFILES)

if __name__ == "__main__":
    unittest.main()
