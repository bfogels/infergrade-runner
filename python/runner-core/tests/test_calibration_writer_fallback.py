"""How the reader treats the c5e01457 writer's v2 fallback (summary without scoring_policy). Test-only."""
import json
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration_bundle_fixture as fixture  # noqa: E402
import test_capability_calibration_sources as base  # noqa: E402

KEY = base.KEY


class WriterFallbackTests(unittest.TestCase):
    setUp = base.CalibrationSourceTests.setUp
    bundle = base.CalibrationSourceTests.bundle
    run_dir = base.CalibrationSourceTests.run_dir
    extract = base.CalibrationSourceTests.extract

    def test_actual_v2_writer_path_is_admitted(self):
        _, admitted, rejected = self.extract(self.bundle("v2", policy=fixture.V2))
        self.assertEqual((len(admitted), rejected), (1, []))
        self.assertFalse(admitted[0]["score_version"].endswith(fixture.V3))

    def test_missing_policy_is_labelled_v2_by_writer_but_withheld_in_a_bundle(self):
        bundle = self.bundle("fallback", policy=fixture.MISSING)
        path = self.run_dir(bundle) / "capability_run.json"
        if not path.exists():
            self.skipTest("this writer refuses a missing scorer policy (evaluator guard present)")
        artifact = json.loads(path.read_text())
        summary = json.loads((self.run_dir(bundle) / "summary.json").read_text())
        self.assertEqual(artifact["protocol"]["scoring_policy"], fixture.V2)  # the writer's fallback label
        self.assertNotIn("scoring_policy", summary)  # the evaluator never named a scorer
        _, admitted, rejected = self.extract(bundle)
        self.assertEqual(admitted, [])
        self.assertIn("bundle summary scorer policy differs", rejected[0]["admission_errors"])
        # Limit: the same artifact copied out of its bundle has no sibling to contradict the fallback.
        standalone = self.work / "standalone"
        standalone.mkdir()
        shutil.copy(self.run_dir(bundle) / "capability_run.json", standalone / "capability_run.json")
        _, admitted, rejected = self.extract(standalone)
        self.assertEqual((len(admitted), rejected), (1, []))
        self.assertFalse(admitted[0]["score_version"].endswith(fixture.V3))  # counted as v2

    def test_synthetic_v3_summary_is_labelled_v3_not_v2(self):
        bundle = self.bundle("v3", policy=fixture.V3)  # synthetic v3 evaluator output
        artifact = json.loads((self.run_dir(bundle) / "capability_run.json").read_text())
        self.assertEqual(artifact["protocol"]["scoring_policy"], fixture.V3)
        _, admitted, _ = self.extract(bundle)
        self.assertTrue(admitted[0]["score_version"].endswith(fixture.V3))


if __name__ == "__main__":
    unittest.main()
