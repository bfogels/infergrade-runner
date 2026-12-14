"""A run withheld or rejected anywhere in a scan is never scored through another copy.

Bundles come from the real writer via calibration_bundle_fixture (case preparation and container
evaluation mocked). A failed retry leaves the earlier scored capability_run.json beside a failed summary.
"""
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_capability_calibration_sources as base  # noqa: E402
from infergrade import capability_calibration as cal  # noqa: E402
from infergrade.benchmark_readiness import audit_benchmark_readiness  # noqa: E402

harness = base.harness
KEY = base.KEY
SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "audit_capability_calibration.py"


class UnadmittedCopyTests(unittest.TestCase):
    setUp = base.CalibrationSourceTests.setUp
    bundle = base.CalibrationSourceTests.bundle
    run_dir = base.CalibrationSourceTests.run_dir
    _edit_summary = base.CalibrationSourceTests._edit_summary

    def copy_out(self, bundle, name, mutate=None):
        target = self.work / name
        target.mkdir()
        payload = json.loads((self.run_dir(bundle) / "capability_run.json").read_text())
        if mutate:
            mutate(payload)
        (target / "capability_run.json").write_text(json.dumps(payload))
        return target

    def classify(self, *paths):
        rejected, withheld = [], []
        observations = cal.extract_calibration_observations(
            cal.load_json_documents([str(p) for p in paths]),
            rejected_capability_runs=rejected, withheld_capability_runs=withheld)
        admitted = [o for o in observations if o.get("admission_status") not in ("rejected", "withheld")]
        return observations, admitted, rejected, withheld

    def stale(self, name="stale"):
        return self.bundle(name, policy=harness.V3, retry=harness.FAIL)

    def test_withheld_bundle_and_copy_leave_no_score_in_any_order(self):
        bundle = self.stale()
        before, after = self.copy_out(bundle, "a_copy"), self.copy_out(bundle, "z_copy")
        for paths in ((bundle, after), (after, bundle), (before, bundle), (bundle, before, after)):
            with self.subTest(paths=[p.name for p in paths]):
                observations, admitted, rejected, withheld = self.classify(*paths)
                self.assertEqual((admitted, rejected), ([], []))
                self.assertEqual([w["withheld_reason"] for w in withheld], ["bundle_summary_failed"])
                self.assertEqual(withheld[0]["suppressed_copy_count"], len(paths) - 1)
                self.assertFalse(any(key.startswith("_") for w in withheld for key in w))
                self.assertFalse(any(o.get("score") is not None for o in observations))

    def test_repeated_paths_never_score(self):
        bundle = self.stale()
        copy = self.copy_out(bundle, "copy")
        _, admitted, rejected, withheld = self.classify(bundle, bundle, copy, copy)
        self.assertEqual((admitted, rejected), ([], []))
        # Existing cardinality: one withheld record per loaded bundle file (a repeated path loads twice).
        self.assertEqual([w["withheld_reason"] for w in withheld], ["bundle_summary_failed"] * 2)
        self.assertEqual(sum(w.get("suppressed_copy_count", 0) for w in withheld), 2)

    def test_write_time_alone_is_the_same_outcome(self):
        bundle = self.stale()
        copy = self.copy_out(bundle, "copy", lambda p: p.update(created_at="2026-01-01T00:00:00Z"))
        _, admitted, rejected, withheld = self.classify(bundle, copy)
        self.assertEqual((admitted, rejected, len(withheld)), ([], [], 1))

    def test_unrelated_records_are_untouched(self):
        stale = self.stale()
        other = self.bundle("other", policy=harness.V3)
        other_copy = self.copy_out(other, "other_copy")
        _, admitted, rejected, withheld = self.classify(stale, self.copy_out(stale, "copy"), other, other_copy)
        self.assertEqual(rejected, [])
        self.assertEqual(len(withheld), 1)
        self.assertEqual([a["score"] for a in admitted], [0.5])  # the other run, its two copies merged
        self.assertNotEqual(admitted[0]["observation_id"], withheld[0]["capability_run_id"])

    def test_conflicting_outcome_fails_closed(self):
        bundle = self.stale()
        conflict = self.copy_out(bundle, "copy", lambda p: p["subject"]["model"].update(model="other/model"))
        for paths in ((bundle, conflict), (conflict, bundle)):
            with self.subTest(paths=[p.name for p in paths]):
                _, admitted, rejected, withheld = self.classify(*paths)
                self.assertEqual(admitted, [])
                self.assertEqual(len(withheld), 1)
                self.assertEqual([r["admission_errors"] for r in rejected], [[cal.RUN_COPY_CONFLICT_ERROR]])
        report = audit_benchmark_readiness(cal.load_json_documents([str(bundle), str(conflict)]))
        self.assertEqual(report["rejected_capability_run_count"], 1)
        self.assertEqual(report["withheld_capability_run_reasons"], {"bundle_summary_failed": 1})

    def test_one_matching_withheld_record_cannot_hide_a_conflict(self):
        bundle = self.stale()
        copy = self.copy_out(bundle, "copy")
        other = self.work / "different"
        shutil.copytree(bundle, other)
        path = self.run_dir(other) / "capability_run.json"
        payload = json.loads(path.read_text())
        payload["subject"]["model"]["model"] = "other/model"
        path.write_text(json.dumps(payload))
        for paths in ((bundle, other, copy), (copy, other, bundle)):
            _, admitted, rejected, withheld = self.classify(*paths)
            self.assertEqual((admitted, len(withheld)), ([], 2))
            self.assertEqual([r["admission_errors"] for r in rejected], [[cal.RUN_COPY_CONFLICT_ERROR]])

    def test_rejected_bundle_and_copy_leave_no_score(self):
        bundle = self.bundle("contradictory", policy=harness.V3)
        self._edit_summary(bundle, lambda s: s["primary_metric"].update(value=1.0))
        _, admitted, rejected, withheld = self.classify(bundle, self.copy_out(bundle, "copy"))
        self.assertEqual((admitted, withheld, len(rejected)), ([], [], 1))
        self.assertIn("bundle summary score differs", rejected[0]["admission_errors"])
        self.assertEqual(rejected[0]["suppressed_copy_count"], 1)

    def test_readiness_counts_one_withheld_run_and_no_score(self):
        bundle = self.stale()
        report = audit_benchmark_readiness(cal.load_json_documents([str(bundle), str(self.copy_out(bundle, "copy"))]))
        self.assertEqual(report["rejected_capability_run_count"], 0)
        self.assertEqual(report["withheld_capability_run_reasons"], {"bundle_summary_failed": 1})

    def test_matching_requires_run_id_benchmark_and_a_run_observation(self):
        withheld = {"admission_status": "withheld", "observation_id": "withheld_x", "benchmark_id": "evalplus_mbpp",
                    "withheld_reason": "bundle_summary_failed", "_run_id": "caprun_same", "_outcome_sha256": "a" * 64}
        other_benchmark = {"admission_status": "current_verified", "observation_id": "caprun_same", "score": 0.5,
                           "benchmark_id": KEY, "_outcome_sha256": "a" * 64}
        summary_view = {"admission_status": "current_verified", "observation_id": "caprun_same", "score": 0.5,
                        "benchmark_id": "evalplus_mbpp"}  # not a capability_run copy: no outcome digest
        no_id = dict(withheld, _run_id=None, observation_id="withheld_y")
        same_run = dict(other_benchmark, benchmark_id="evalplus_mbpp")
        kept = cal._reconcile_unadmitted_copies([dict(withheld), dict(other_benchmark), dict(summary_view)])
        self.assertEqual(sum(1 for o in kept if o["admission_status"] == "current_verified"), 2)
        kept = cal._reconcile_unadmitted_copies([dict(no_id), dict(same_run)])
        self.assertEqual(sum(1 for o in kept if o["admission_status"] == "current_verified"), 1)
        kept = cal._reconcile_unadmitted_copies([dict(withheld), dict(same_run)])
        self.assertEqual([o["admission_status"] for o in kept], ["withheld"])

    def test_cli_does_not_select_a_version_from_a_withheld_run(self):
        stale = self.stale()
        valid_v2 = self.bundle("v2", policy=harness.V2)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.work), "TMPDIR": str(self.work),
               "PYTHONPATH": str(SCRIPT.parents[1] / "python" / "runner-core" / "src")}
        done = subprocess.run([sys.executable, "-B", str(SCRIPT), str(stale), str(self.copy_out(stale, "copy")),
                               str(valid_v2), "--benchmark-id", KEY], cwd=str(SCRIPT.parents[1]), env=env,
                              capture_output=True, text=True, timeout=120)
        report = json.loads(done.stdout)
        self.assertEqual(done.returncode, 0, done.stderr)  # before: exit 3, v3 copy made two versions eligible
        self.assertFalse(report["score_version"].endswith(harness.V3), report["score_version"])
        self.assertEqual(report["metrics"]["observation_count"], 1)


if __name__ == "__main__":
    unittest.main()
