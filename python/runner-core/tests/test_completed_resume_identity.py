import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from infergrade import runner as runner_module
from infergrade.adapters.base import BaseAdapter
from infergrade.request import RunRequest
from infergrade.runner import run_infergrade

PROFILES = ["interactive_chat_v1", "batch_generation_v1"]


class CompletedResumeIdentityTests(unittest.TestCase):
    """A completed resume reuses a bundle only when stored identities agree; refusals change nothing."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.dict(os.environ, {"HOME": self.tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        for target, value in (("get_adapter", BaseAdapter()), ("capture_environment", {})):
            patcher = mock.patch.object(runner_module, target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.out = os.path.join(self.tmp.name, "bundle")
        self.first = run_infergrade(self.request(), emit_progress=lambda _m: None)
        self.assertTrue(self.first["validation"]["valid"])

    def request(self, resume=False):
        return RunRequest(model="test/model", backend="llama.cpp", tier="canary", simulate=True,
                          execution_mode="local_container", output_dir=self.out, capability="none",
                          deployment_profiles=list(PROFILES), resume=resume)

    def path(self, *parts):
        return Path(self.out, *parts)

    def read(self, *parts):
        return json.loads(self.path(*parts).read_text())

    def write(self, value, *parts):
        self.path(*parts).write_text(json.dumps(value))

    def snapshot(self):
        return {str(p.relative_to(self.out)): (p.stat().st_size, p.stat().st_mtime_ns)
                for p in Path(self.out).rglob("*")}

    def resume(self):
        messages = self.messages = []
        # Any runtime stage after the readback decision would capture the environment first.
        with mock.patch.object(runner_module, "capture_environment", side_effect=AssertionError("runtime executed")):
            result = run_infergrade(self.request(resume=True), emit_progress=messages.append)
        return result, messages

    def assert_refused(self, fragment):
        before = self.snapshot()
        with self.assertRaises(ValueError) as caught:
            self.resume()
        self.assertFalse(any("Reused completed bundle" in m for m in self.messages))
        self.assertIn("inconsistent", str(caught.exception))
        self.assertIn(fragment, str(caught.exception))
        self.assertEqual(self.snapshot(), before, "a refused readback must not create or modify files")

    def test_valid_multi_profile_bundle_is_reused_without_runtime_or_writes(self):
        self.assertEqual(len(self.read("summary.json")["result_ids"]), 2)
        before = self.snapshot()
        result, messages = self.resume()
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(set(result), set(self.first))
        self.assertEqual(result["bundle_id"], self.first["bundle_id"])
        self.assertEqual(result["validation"], self.first["validation"])
        self.assertTrue(any("Reused completed bundle" in m for m in messages))

    def test_legacy_manifest_without_result_list_falls_back_to_summary(self):
        manifest = self.read("manifest.json")
        manifest["files"].pop("results")
        self.write(manifest, "manifest.json")
        result, _ = self.resume()
        self.assertEqual(result["bundle_id"], self.first["bundle_id"])

    def test_missing_summary_is_refused(self):
        self.path("summary.json").unlink()
        self.assert_refused("missing summary.json")

    def test_missing_validation_is_refused(self):
        self.path("validation.json").unlink()
        self.assert_refused("missing validation.json")

    def test_missing_manifest_is_refused(self):
        self.path("manifest.json").unlink()
        self.assert_refused("missing manifest.json")

    def test_missing_result_file_is_refused(self):
        first = self.read("manifest.json")["files"]["results"][0]
        self.path(first).unlink()
        self.assert_refused("missing " + first)

    def test_changed_result_identity_is_refused(self):
        first = self.read("manifest.json")["files"]["results"][0]
        record = self.read(first)
        record["result_id"] = "res_changed"
        self.write(record, first)
        self.assert_refused("summary result_ids differ")

    def test_progress_profile_identity_mismatch_is_refused(self):
        progress = self.read("progress.json")
        profile = sorted(progress["deployment_profiles"])[0]
        progress["deployment_profiles"][profile]["result_id"] = "res_elsewhere"
        self.write(progress, "progress.json")
        self.assert_refused("progress result_id for %s" % profile)

    def test_progress_profile_count_mismatch_is_refused(self):
        progress = self.read("progress.json")
        progress["deployment_profiles"].pop(sorted(progress["deployment_profiles"])[0])
        self.write(progress, "progress.json")
        self.assert_refused("completed profile count")

    def test_manifest_bundle_identity_mismatch_is_refused(self):
        manifest = self.read("manifest.json")
        manifest["bundle_id"] = "qb_other"
        self.write(manifest, "manifest.json")
        self.assert_refused("manifest bundle_id differs")

    def test_summary_count_and_profile_mismatches_are_refused(self):
        summary = self.read("summary.json")
        summary["result_count"] = 3
        summary["deployment_profiles"] = ["interactive_chat_v1", "interactive_chat_v1"]
        self.write(summary, "summary.json")
        self.assert_refused("summary result_count differs")

    def test_unsafe_manifest_path_is_refused(self):
        manifest = self.read("manifest.json")
        manifest["files"]["results"] = ["../outside.json"]
        self.write(manifest, "manifest.json")
        self.assert_refused("escapes bundle directory")

    def test_result_from_another_bundle_is_refused(self):
        second = self.read("manifest.json")["files"]["results"][1]
        record = self.read(second)
        record["bundle_id"] = "qb_unrelated"
        self.write(record, second)
        self.assert_refused("bundle_id")

    def test_exchanged_deployment_profiles_are_refused(self):
        paths = self.read("manifest.json")["files"]["results"]
        for path, profile in zip(paths, reversed(PROFILES)):
            record = self.read(path)
            record["deployment"]["deployment_profile_id"] = profile
            self.write(record, path)
        self.assert_refused("profile")

    def test_all_profiles_missing_from_progress_is_refused(self):
        progress = self.read("progress.json")
        progress["deployment_profiles"] = {}
        self.write(progress, "progress.json")
        self.assert_refused("completed profile count")

    def test_invalid_summary_ids_are_not_treated_as_legacy(self):
        summary = self.read("summary.json")
        summary["result_ids"] = "not a list"
        self.write(summary, "summary.json")
        self.assert_refused("summary result_ids")

    def test_swapped_progress_paths_and_ids_are_refused(self):
        progress = self.read("progress.json")
        profiles = progress["deployment_profiles"]
        a, b = PROFILES
        profiles[a], profiles[b] = profiles[b], profiles[a]
        self.write(progress, "progress.json")
        self.assert_refused("profile")

    def test_interrupted_resume_still_continues(self):
        progress = self.read("progress.json")
        progress["status"] = "running"
        self.write(progress, "progress.json")
        result = run_infergrade(self.request(resume=True), emit_progress=lambda _m: None)
        self.assertTrue(result["validation"]["valid"])
        self.assertEqual(result["bundle_id"], self.first["bundle_id"])


if __name__ == "__main__":
    unittest.main()
