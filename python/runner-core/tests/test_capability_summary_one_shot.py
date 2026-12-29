"""Distinguish variation across tasks from repeatability of the same task."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration_bundle_fixture as fixture  # noqa: E402
from infergrade import capability_summary as cs  # noqa: E402

DERIVED = ("capability_pass_rate_median", "capability_pass_rate_variance", "score_variance")


def tasks(scores, latencies=None, states=None):
    latencies = latencies or [1000.0] * len(scores)
    states = states or ["scored"] * len(scores)
    return [{"state": st, "score": sc, "latency_ms": la} for sc, la, st in zip(scores, latencies, states)]


def stats(scores, repetitions=1, **kwargs):
    rows = tasks(scores, **kwargs)
    failures = sum(1 for row in rows if row["state"] == "failed")
    return cs._repeatability_summary(summary={"score": 0.5}, tasks=rows, repetition_count=repetitions,
                                     failure_count=failures, partial_count=0)


class OneShotRepeatabilityTests(unittest.TestCase):
    def test_mixed_one_shot_outcomes_derive_nothing_and_are_not_unstable(self):
        for scores in ([1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0] * 10 + [0.0] * 10, [0.5, 0.5, 0.5]):
            with self.subTest(scores=scores[:4]):
                result = stats(scores)
                self.assertEqual([result[key] for key in DERIVED], [None, None, None])
                self.assertNotIn("capability_pass_rate_variance_high", result["instability_reasons"])
                self.assertFalse(result["unstable"])

    def test_timing_measurements_and_failure_warning_survive(self):
        varied = stats([1.0, 1.0, 1.0], latencies=[400.0, 900.0, 2500.0])
        self.assertFalse(varied["unstable"])
        self.assertGreater(varied["latency_variance"], 0)
        self.assertEqual(varied["latency_median_ms"], 900.0)
        failed = stats([1.0, None, None], states=["scored", "failed", "failed"])
        self.assertIn("failure_rate_high", failed["instability_reasons"])
        self.assertEqual((failed["sample_count"], failed["repetition_count"]), (3, 1))

    def test_timing_spread_requires_repetition_to_signal_instability(self):
        rows = [
            {"state": "scored", "score": 1.0, "latency_ms": 100, "time_to_first_token_ms": 10, "tokens_per_second": 40},
            {"state": "scored", "score": 1.0, "latency_ms": 900, "time_to_first_token_ms": 80, "tokens_per_second": 5},
        ]
        once = cs._repeatability_summary({}, rows, 1, 0, 0)
        repeated = cs._repeatability_summary({}, rows, 2, 0, 0)
        self.assertFalse(once["unstable"])
        self.assertEqual(once["instability_reasons"], [])
        for metric in ("latency", "ttft", "tokens_per_second"):
            self.assertIn(metric + "_variance_high", repeated["instability_reasons"])
            self.assertGreater(once[metric + "_variance"], 0)
            self.assertEqual(once[metric + "_variance"], repeated[metric + "_variance"])

    def test_no_task_rows_do_not_turn_summary_statistics_into_repeats(self):
        summary = {"score": 0.5, "latency_p50_ms": 100, "latency_p95_ms": 900}
        result = cs._repeatability_summary(summary, [], 1, 0, 0)
        self.assertFalse(result["unstable"])
        self.assertEqual([result[key] for key in DERIVED], [None, None, None])

    def test_declared_repeats_keep_existing_statistics(self):
        repeated = stats([1.0, 0.0, 0.0], repetitions=3)
        self.assertEqual(repeated["capability_pass_rate_median"], 0.0)
        self.assertEqual(repeated["capability_pass_rate_variance"], 0.222222)
        self.assertIn("capability_pass_rate_variance_high", repeated["instability_reasons"])

    def test_surface_rollup_of_one_shot_artifacts_does_not_reintroduce_dispersion(self):
        artifacts = [{"repetition_count": 1, "repeatability": stats(s)} for s in ([1.0, 0.0, 0.0], [1.0, 1.0, 0.0])]
        surface = cs._surface_repeatability_summary(artifacts)
        self.assertEqual(surface["repetition_count"], 2)
        self.assertEqual([surface[key] for key in DERIVED], [None, None, None])
        self.assertFalse(surface["unstable"])
        self.assertEqual(surface["instability_reasons"], [])


class WriterPathTests(fixture.BundleCase):
    def test_real_one_shot_evalplus_artifact_in_capability_summary(self):
        bundle = self.bundle("one-shot", policy=fixture.V2)
        artifact = json.loads((self.run_dir(bundle) / "capability_run.json").read_text())
        self.assertEqual(artifact["protocol"]["repetitions"], 1)
        summary = json.loads(next(bundle.rglob("capability_summary.json")).read_text())
        entry = next(item for item in summary["capability_artifacts"] if item["benchmark_id"] == fixture.KEY)
        self.assertEqual([entry["repeatability"][key] for key in DERIVED], [None, None, None])
        self.assertNotIn("capability_pass_rate_variance_high", entry["repeatability"]["instability_reasons"])
        self.assertEqual(entry["score"], 0.5)
        self.assertIn("score_uncertainty", entry)
        rolled = [surface["repeatability"] for surface in summary["surfaces"] if "repeatability" in surface]
        self.assertTrue(rolled)
        for repeatability in rolled:
            self.assertNotIn("capability_pass_rate_variance_high", repeatability["instability_reasons"])
            self.assertIsNone(repeatability["capability_pass_rate_median"])


if __name__ == "__main__":
    unittest.main()
