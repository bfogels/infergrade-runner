"""A failure after every profile is recorded must not demote the last profile or cause it to run again on resume."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from infergrade import progress as progress_module
from infergrade import runner
from infergrade.adapters.base import BaseAdapter
from infergrade.models import RunRequest

PROFILES = ["interactive_chat_v1", "batch_generation_v1", "long_context_v1"]


class CountingAdapter(BaseAdapter):
    def __init__(self, fail_profile_once=None):
        super().__init__()
        self.calls, self.fail_profile_once = [], fail_profile_once

    def run_deployment_profile(self, request, profile_id, progress_callback=None):
        self.calls.append(profile_id)
        if profile_id == self.fail_profile_once and self.calls.count(profile_id) == 1:
            raise RuntimeError("synthetic failure during the profile")
        return super().run_deployment_profile(request, profile_id, progress_callback=progress_callback)


class FinalWriteResumeTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="infergrade-final-write-")

    def tearDown(self):
        shutil.rmtree(self.tempdir)

    def _request(self, root, resume=False):
        return RunRequest(model="fixture/final-write", backend="llama.cpp", tier="standard", simulate=True,
                          capability="none", deployment_profiles=list(PROFILES), output_dir=str(root), resume=resume)

    def _progress(self, root):
        return json.loads((Path(root) / "progress.json").read_text(encoding="utf-8"))

    def _results(self, root):
        return {profile: json.loads((Path(root) / "results" / ("%s.json" % profile)).read_text(encoding="utf-8"))
                for profile in PROFILES}

    def _fail_then_resume(self, failing_name):
        root = Path(self.tempdir) / failing_name
        adapter = CountingAdapter()
        write = runner.write_json_atomic  # the writer these evidence files actually use

        def fault(path, *args, **kwargs):
            if Path(path).name == failing_name:
                raise OSError("synthetic failure writing %s" % failing_name)
            return write(path, *args, **kwargs)

        with mock.patch.object(runner, "get_adapter", return_value=adapter):
            with mock.patch.object(runner, "write_json_atomic", side_effect=fault):
                with self.assertRaisesRegex(OSError, "synthetic failure"):
                    runner.run_infergrade(self._request(root))
            progress = self._progress(root)
            before = self._results(root)
            resumed = runner.run_infergrade(self._request(root, resume=True))
        return root, adapter, progress, before, resumed

    def test_final_metrics_write_failure_keeps_every_profile_and_resume_runs_none(self):
        root, adapter, progress, before, resumed = self._fail_then_resume("deployment_metrics.json")
        self.assertEqual(progress["status"], "failed")
        self.assertEqual(progress["current_stage"], "finalization")
        self.assertEqual({p: progress["deployment_profiles"][p]["status"] for p in PROFILES},
                         dict.fromkeys(PROFILES, "completed"))
        self.assertEqual(adapter.calls, PROFILES)  # not run again on resume
        self.assertEqual(self._results(root), before)  # completed results unchanged
        self.assertTrue(resumed["validation"]["valid"])
        self.assertEqual(self._progress(root)["status"], "completed")

    def test_later_summary_write_failure_also_resumes_without_rerunning(self):
        root, adapter, progress, before, resumed = self._fail_then_resume("summary.json")
        self.assertEqual(progress["current_stage"], "finalization")
        self.assertEqual(adapter.calls, PROFILES)
        self.assertEqual(self._results(root), before)
        self.assertTrue(resumed["validation"]["valid"])

    def test_genuine_mid_profile_failure_stays_retryable(self):
        root = Path(self.tempdir) / "mid-profile"
        adapter = CountingAdapter(fail_profile_once="long_context_v1")
        with mock.patch.object(runner, "get_adapter", return_value=adapter):
            with self.assertRaisesRegex(RuntimeError, "during the profile"):
                runner.run_infergrade(self._request(root))
            progress = self._progress(root)
            self.assertEqual((progress["current_stage"], progress["current_detail"]), ("deployment", "long_context_v1"))
            self.assertEqual(progress["deployment_profiles"]["long_context_v1"]["status"], "failed")
            resumed = runner.run_infergrade(self._request(root, resume=True))
        self.assertEqual(adapter.calls, PROFILES + ["long_context_v1"])
        self.assertTrue(resumed["validation"]["valid"])

    def test_mark_failed_never_demotes_a_completed_profile(self):
        root = Path(self.tempdir) / "progress"
        os.makedirs(root)
        progress = progress_module.initialize_progress("bundle", self._request(root), "2026-12-13T00:00:00Z")
        progress_module.mark_profile_started(str(root), progress, "interactive_chat_v1")
        progress_module.mark_profile_completed(str(root), progress, "interactive_chat_v1", "results/a.json", "r1")
        progress_module.mark_profile_started(str(root), progress, "long_context_v1")
        progress_module.mark_failed(str(root), progress, "deployment", "interactive_chat_v1", "late failure")
        self.assertEqual(progress["deployment_profiles"]["interactive_chat_v1"]["status"], "completed")
        progress_module.mark_failed(str(root), progress, "deployment", "long_context_v1", "real failure")
        self.assertEqual(progress["deployment_profiles"]["long_context_v1"]["status"], "failed")
        self.assertEqual([e["detail"] for e in progress["errors"]], ["interactive_chat_v1", "long_context_v1"])


if __name__ == "__main__":
    unittest.main()
