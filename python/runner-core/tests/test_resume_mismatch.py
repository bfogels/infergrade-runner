"""An observed runtime file mismatch at resume invalidates saved results that were never verified post-run."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from infergrade import runner
from infergrade import runtime_locks as rl
from infergrade.adapters.base import BaseAdapter
from infergrade.models import RunRequest

PROFILES = ["interactive_chat_v1", "batch_generation_v1", "long_context_v1"]


class NativeFixtureAdapter(BaseAdapter):
    """Reports a real (non-simulated) run so a runtime lock over fixture files is used; metrics are simulated."""

    def __init__(self, during_last=None):
        super().__init__()
        self.calls, self.during_last = [], during_last

    def resolve_version(self, simulate=True, request=None, **kwargs):
        return "llama.cpp-test"

    def run_deployment_profile(self, request, profile_id, progress_callback=None):
        self.calls.append(profile_id)
        if profile_id == PROFILES[-1] and self.during_last:
            self.during_last()
        return super().run_deployment_profile(dataclasses.replace(request, simulate=True), profile_id,
                                              progress_callback=progress_callback)


class ResumeMismatchTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="infergrade-resume-mismatch-")
        self.bin = Path(self.tempdir) / "bin"
        self.bin.mkdir()
        env = {"INFERGRADE_RUNTIME_CACHE_DIR": str(Path(self.tempdir) / "cache")}
        for role, name in (("CLI", "llama-cli"), ("SERVER", "llama-server"), ("PERPLEXITY", "llama-perplexity")):
            path = self.bin / name
            path.write_text("#!/bin/sh\n# fixture, never executed\nexit 97\n", encoding="utf-8")
            path.chmod(0o755)
            env["INFERGRADE_LLAMA_CPP_%s" % role] = str(path)
        self.server = self.bin / "llama-server"
        self.original = self.server.read_bytes()
        for patcher in (mock.patch.dict(os.environ, env),
                        mock.patch.object(rl, "selected_llama_cpp_runtime", return_value=None),
                        mock.patch.object(rl, "_installed_exact_artifact_runtime", return_value=None),
                        mock.patch.object(runner, "capture_environment", return_value={"accelerator_type": "gpu"})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.root = Path(self.tempdir) / "bundle"

    def tearDown(self):
        shutil.rmtree(self.tempdir)

    def _request(self, resume=False):
        return RunRequest(model="fixture/mismatch", backend="llama.cpp", tier="standard", simulate=False,
                          execution_mode="local_native", capability="none", deployment_profiles=list(PROFILES),
                          output_dir=str(self.root), resume=resume, quant_artifact_sha256="a" * 64)

    def _change(self):
        self.server.write_bytes(b"changed fixture bytes")

    def _restore(self):
        self.server.write_bytes(self.original)

    def _lock(self):
        progress = json.loads((self.root / "progress.json").read_text(encoding="utf-8"))
        return json.loads(rl._lock_path(progress["runtime_lock"]["runtime_lock_id"]).read_text(encoding="utf-8"))

    def _interrupt_postrun(self):
        verify = rl._verify_lock

        def interrupted(lock):
            if lock.get("postrun_verification") == "pending":
                raise KeyboardInterrupt
            return verify(lock)

        return mock.patch.object(rl, "_verify_lock", side_effect=interrupted)

    def test_mismatch_seen_at_resume_invalidates_unverified_results_after_restore(self):
        adapter = NativeFixtureAdapter(during_last=self._change)
        with mock.patch.object(runner, "get_adapter", return_value=adapter):
            with self._interrupt_postrun(), self.assertRaises(KeyboardInterrupt):
                runner.run_infergrade(self._request())
            self.assertNotIn(self._lock().get("postrun_verification"), ("failed", "passed"))
            with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
                runner.run_infergrade(self._request(resume=True))
            self.assertEqual(self._lock()["postrun_verification"], "failed")
            self._restore()
            with self.assertRaisesRegex(RuntimeError, "post-run runtime verification failed"):
                runner.run_infergrade(self._request(resume=True))
        self.assertEqual(adapter.calls, PROFILES)  # the saved results were never reused or rerun

    def test_clean_interrupt_without_change_still_resumes(self):
        adapter = NativeFixtureAdapter()
        with mock.patch.object(runner, "get_adapter", return_value=adapter):
            with self._interrupt_postrun(), self.assertRaises(KeyboardInterrupt):
                runner.run_infergrade(self._request())
            resumed = runner.run_infergrade(self._request(resume=True))
        self.assertTrue(resumed["validation"]["valid"])
        self.assertEqual(adapter.calls, PROFILES)

    def test_verified_results_stay_resumable_after_a_later_mismatch_is_restored(self):
        adapter = NativeFixtureAdapter()
        write = runner.write_json_atomic

        def fail_summary(path, *args, **kwargs):
            if Path(path).name == "summary.json" and Path(path).parent == self.root:
                raise OSError("synthetic summary write failure")
            return write(path, *args, **kwargs)

        with mock.patch.object(runner, "get_adapter", return_value=adapter):
            with mock.patch.object(runner, "write_json_atomic", side_effect=fail_summary), self.assertRaises(OSError):
                runner.run_infergrade(self._request())
            self.assertEqual(self._lock()["postrun_verification"], "passed")
            self._change()
            with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
                runner.run_infergrade(self._request(resume=True))
            self.assertEqual(self._lock()["postrun_verification"], "passed")
            self._restore()
            resumed = runner.run_infergrade(self._request(resume=True))
        self.assertTrue(resumed["validation"]["valid"])
        self.assertEqual(adapter.calls, PROFILES)

    def test_missing_file_or_read_error_at_resume_is_not_persisted(self):
        adapter = NativeFixtureAdapter()
        with mock.patch.object(runner, "get_adapter", return_value=adapter):
            with self._interrupt_postrun(), self.assertRaises(KeyboardInterrupt):
                runner.run_infergrade(self._request())
            self.server.rename(self.server.with_name("moved"))
            with self.assertRaisesRegex(RuntimeError, "missing"):
                runner.run_infergrade(self._request(resume=True))
            self.server.with_name("moved").rename(self.server)
            with mock.patch.object(rl, "_sha256_file", side_effect=PermissionError("synthetic read error")):
                with self.assertRaises(PermissionError):
                    runner.run_infergrade(self._request(resume=True))
            lock = self._lock()
            self.assertEqual(lock["status"], "failed")
            self.assertNotIn(lock.get("postrun_verification"), ("failed", "pending"))
            resumed = runner.run_infergrade(self._request(resume=True))
        self.assertTrue(resumed["validation"]["valid"])
        self.assertEqual(adapter.calls, PROFILES)


if __name__ == "__main__":
    unittest.main()
