"""valid strict runs beside explicit failed/partial/degraded summaries are withheld, not rejected.

Synthetic bundles from the mocked EvalPlus harness only; no real evidence or inference.
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_capability_calibration_sources as base  # noqa: E402
from infergrade import benchmark_readiness, capability_calibration as cal  # noqa: E402

KEY = base.KEY


class WithheldSiblingTests(unittest.TestCase):
    # Reuse the bundle fixture helpers without re-running their tests.
    setUp = base.CalibrationSourceTests.setUp
    bundle = base.CalibrationSourceTests.bundle
    run_dir = base.CalibrationSourceTests.run_dir
    _edit_summary = base.CalibrationSourceTests._edit_summary

    def classify(self, *paths):
        rejected, withheld = [], []
        documents = cal.load_json_documents([str(p) for p in paths])
        observations = cal.extract_calibration_observations(
            documents, rejected_capability_runs=rejected, withheld_capability_runs=withheld)
        admitted = [o for o in observations if o.get("admission_status") == "current_verified"]
        return documents, observations, admitted, rejected, withheld

    def test_three_explicit_states_are_withheld_and_counted_by_reason(self):
        bundles = []
        for status in ("failed", "partial", "degraded"):
            bundle = self.bundle("w-" + status)
            self._edit_summary(bundle, lambda s, status=status: s.update(status=status))
            bundles.append(bundle)
        _, observations, admitted, rejected, withheld = self.classify(*bundles)
        self.assertEqual((admitted, rejected), ([], []))
        self.assertEqual(sorted(w["withheld_reason"] for w in withheld),
                         ["bundle_summary_degraded", "bundle_summary_failed", "bundle_summary_partial"])
        for item in withheld:
            self.assertNotIn("score", item)
            self.assertNotIn(str(self.work), json.dumps(item))  # source only as a fingerprint
        version = withheld[0]["score_version"]
        audit = cal.audit_capability_observations(observations, version)
        self.assertEqual(audit["metrics"]["withheld_capability_run_count"], 3)
        self.assertEqual(audit["metrics"]["withheld_capability_run_reasons"],
                         {"bundle_summary_degraded": 1, "bundle_summary_failed": 1, "bundle_summary_partial": 1})
        self.assertEqual(audit["metrics"]["rejected_capability_run_count"], 0)
        self.assertNotIn("capability_run_admission_rejected", audit["blockers"])
        report = benchmark_readiness.audit_benchmark_readiness(cal.load_json_documents([str(b) for b in bundles]))
        self.assertEqual(report["withheld_capability_run_count"], 3)
        self.assertEqual(report["rejected_capability_run_count"], 0)
        self.assertEqual(report["calibration_observation_count"], 0)
        self.assertEqual(sum(report["withheld_capability_run_reasons"].values()), 3)

    def test_quarantine_with_generation_failures_respects_writer_precedence(self):
        from infergrade.capabilities import _capability_artifact_state

        for severity in ("partial", "dominant", "all_failed"):
            with self.subTest(severity=severity):
                bundle = self.bundle(severity)
                directory = self.run_dir(bundle)
                path = directory / "capability_run.json"
                run = json.loads(path.read_text())
                state = _capability_artifact_state("not_comparable", None, severity)
                run["summary"].update(state=state, score=None)
                path.write_text(json.dumps(run))
                sibling = directory / "summary.json"
                summary = json.loads(sibling.read_text())
                summary.update(status="not_comparable", generation_failure_severity=severity,
                               output_shape_gate={"status": "blocked"})
                summary["primary_metric"]["value"] = None
                sibling.write_text(json.dumps(summary))
                _, _, accepted, rejected, withheld = self.classify(bundle)
                self.assertEqual((accepted, rejected), ([], []))
                self.assertEqual([row["withheld_reason"] for row in withheld], ["bundle_summary_not_comparable"])
                summary["output_shape_gate"]["status"] = "passed"
                sibling.write_text(json.dumps(summary))
                _, _, accepted, rejected, withheld = self.classify(bundle)
                self.assertEqual((accepted, withheld, len(rejected)), ([], [], 1))

    def test_other_cases_stay_fail_closed(self):
        def unlink_summary(bundle):
            (self.run_dir(bundle) / "summary.json").unlink()

        def edit(**changes):
            return lambda bundle: self._edit_summary(bundle, lambda s: s.update(changes))

        def forge_artifact(bundle):
            path = self.run_dir(bundle) / "capability_run.json"
            payload = json.loads(path.read_text())
            payload["_source"] = "/forged"
            path.write_text(json.dumps(payload))
            self._edit_summary(bundle, lambda s: s.update(status="failed"))

        cases = {
            "missing sibling": unlink_summary,
            "unknown status": edit(status="weird"),
            "not_comparable status": edit(status="not_comparable"),
            "status missing": lambda b: self._edit_summary(b, lambda s: s.pop("status")),
            "failed for another benchmark": edit(status="failed", benchmark_id="evalplus_mbpp"),
            "contradictory completed": edit(scoring_policy=base.harness.V2),
            "malformed strict artifact beside failed": forge_artifact,
        }
        for label, mutate in cases.items():
            with self.subTest(label):
                bundle = self.bundle("fc-" + "".join(ch for ch in label if ch.isalnum()))
                mutate(bundle)
                _, _, admitted, rejected, withheld = self.classify(bundle)
                self.assertEqual((admitted, withheld), ([], []))
                self.assertEqual(len(rejected), 1)

    def test_direct_in_memory_callers_are_unaffected(self):
        bundle = self.bundle("direct")
        self._edit_summary(bundle, lambda s: s.update(status="failed"))
        payload = json.loads((self.run_dir(bundle) / "capability_run.json").read_text())
        rejected, withheld = [], []
        observations = cal.extract_calibration_observations(
            [payload], rejected_capability_runs=rejected, withheld_capability_runs=withheld)
        # A plain dict carries no loader state, so no sibling is consulted: admitted as a standalone run.
        self.assertEqual(([o["admission_status"] for o in observations], rejected, withheld),
                         (["current_verified"], [], []))
        legacy = cal.extract_calibration_observations([payload])  # old call signature still works
        self.assertEqual(len(legacy), 1)


if __name__ == "__main__":
    unittest.main()
