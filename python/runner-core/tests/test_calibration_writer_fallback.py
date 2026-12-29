"""Reader handling of EvalPlus scorer labels: guarded writer refusals and archived pre-guard v2 fallbacks. Test-only."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration_bundle_fixture as fixture  # noqa: E402

KEY = fixture.KEY


class WriterFallbackTests(fixture.BundleCase):

    def test_actual_v2_writer_path_is_admitted(self):
        _, admitted, rejected = self.extract(self.bundle("v2", policy=fixture.V2))
        self.assertEqual((len(admitted), rejected), (1, []))
        self.assertFalse(admitted[0]["score_version"].endswith(fixture.V3))

    def test_refused_missing_policy_never_reaches_calibration(self):
        # Writer-side refusal (failed summary, no artifact) is asserted in test_capabilities_evalplus_policy.
        # Here: what the reader sees. A fresh refused run adds nothing, scored or blocking.
        fresh = self.bundle("refused", policy=fixture.MISSING)
        self.assertFalse((self.run_dir(fresh) / "capability_run.json").exists())
        loaded = self.load(fresh)
        self.assertEqual((loaded.admitted, loaded.rejected, loaded.withheld), ([], [], []))
        # A refused retry over an earlier v2 run leaves that stale artifact beside the failed summary:
        # it is withheld, never scored and never relabelled.
        retry = self.bundle("retry", policy=fixture.V2, retry=fixture.MISSING)
        stale = json.loads((self.run_dir(retry) / "capability_run.json").read_text())
        self.assertEqual(stale["protocol"]["scoring_policy"], fixture.V2)
        loaded = self.load(retry)
        self.assertEqual((loaded.admitted, loaded.rejected), ([], []))
        self.assertEqual([w["withheld_reason"] for w in loaded.withheld], ["bundle_summary_failed"])

    def test_archived_fallback_shape_is_rejected_in_bundle_and_counted_v2_standalone(self):
        # Records written before the evaluator guard: the writer labelled a policy-less summary as v2.
        # Rebuilt from a real v2 bundle by removing the summary's policy (the archived c5e01457 shape).
        bundle = self.bundle("archived", policy=fixture.V2)
        self._edit_summary(bundle, lambda summary: summary.pop("scoring_policy"))
        _, admitted, rejected = self.extract(bundle)
        self.assertEqual(admitted, [])
        self.assertIn("bundle summary scorer policy differs", rejected[0]["admission_errors"])
        # Limit retained: copied out of its bundle, nothing contradicts the archived v2 label.
        standalone = self.work / "standalone"
        standalone.mkdir()
        shutil.copy(self.run_dir(bundle) / "capability_run.json", standalone / "capability_run.json")
        _, admitted, rejected = self.extract(standalone)
        self.assertEqual((len(admitted), rejected), (1, []))
        self.assertFalse(admitted[0]["score_version"].endswith(fixture.V3))

    def test_synthetic_v3_summary_is_labelled_v3_not_v2(self):
        bundle = self.bundle("v3", policy=fixture.V3)  # synthetic v3 evaluator output
        artifact = json.loads((self.run_dir(bundle) / "capability_run.json").read_text())
        self.assertEqual(artifact["protocol"]["scoring_policy"], fixture.V3)
        _, admitted, _ = self.extract(bundle)
        self.assertTrue(admitted[0]["score_version"].endswith(fixture.V3))


if __name__ == "__main__":
    unittest.main()
