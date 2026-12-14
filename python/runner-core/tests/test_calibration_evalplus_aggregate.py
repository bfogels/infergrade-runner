"""EvalPlus artifact aggregate bound to its counts and scored tasks, standalone and in bundles."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration_bundle_fixture as fixture  # noqa: E402
import test_calibration_evalplus_artifact_rules as rules  # noqa: E402

# Writer output from the synthetic fixture: 2 tasks, task 0 passes, task 1 fails plus; score 0.5,
# passed_count 1, failed_count 1, pass_at_1_base 1.0, pass_at_1_plus 0.5.


def unscored(index):
    def mutate(payload):
        payload["tasks"][index].update(state="failed", score=None, scoring_policy=None,
                                       error_class="generation_failed", test_failure_class=None)
    return mutate


def summary(**fields):
    return lambda payload: payload["summary"].update(fields)


def chain(*steps):
    def mutate(payload):
        for step in steps:
            step(payload)
    return mutate


class EvalPlusAggregateTests(rules.EvalPlusArtifactRuleTests.__bases__[0]):
    setUp = rules.EvalPlusArtifactRuleTests.setUp
    bundle = rules.EvalPlusArtifactRuleTests.bundle
    run_dir = rules.EvalPlusArtifactRuleTests.run_dir
    extract = rules.EvalPlusArtifactRuleTests.extract
    standalone = rules.EvalPlusArtifactRuleTests.standalone

    def outcome(self, name, mutate=None, policy=fixture.V2):
        _, admitted, rejected = self.extract(self.standalone(name, mutate, policy=policy))
        return [a["score"] for a in admitted], [r["admission_errors"] for r in rejected]

    def test_writer_output_admitted_for_both_policies(self):
        self.assertEqual(self.outcome("v2"), ([0.5], []))
        self.assertEqual(self.outcome("v3", policy=fixture.V3), ([0.5], []))

    def test_single_field_tampering_is_rejected(self):
        def pass_task_1(payload):
            payload["tasks"][1].update(base_passed=True, plus_passed=True, score=1.0,
                                       error_class=None, test_failure_class=None)

        cases = {
            "score only": (summary(score=1.0), "artifact summary score differs from its pass@1 metrics"),
            "passed_count only": (summary(passed_count=0), "artifact summary counts differ from task membership"),
            "counts moved together": (summary(passed_count=0, failed_count=2),
                                      "artifact summary counts differ from scored tasks"),
            "task 2 valid pass, summary kept": (pass_task_1, "artifact summary counts differ from scored tasks"),
            "boolean count": (summary(passed_count=True), "$.summary.passed_count has an invalid JSON type"),
            "non-fraction score": (summary(score=0.3, pass_at_1_plus=0.3),
                                   "artifact summary pass rates are not per-task fractions"),
        }
        for label, (mutate, reason) in cases.items():
            with self.subTest(label):
                admitted, rejected = self.outcome("t" + "".join(c for c in label if c.isalnum()), mutate)
                self.assertEqual(admitted, [])
                self.assertIn(reason, rejected[0])

    def test_v3_score_must_equal_passed_fraction(self):
        admitted, rejected = self.outcome("v3score", summary(score=1.0, pass_at_1_plus=1.0), policy=fixture.V3)
        self.assertEqual(admitted, [])
        self.assertIn("artifact summary score differs from passed_count", rejected[0])

    def test_v3_base_rate_must_agree_with_scored_flags(self):
        admitted, rejected = self.outcome("v3base", summary(pass_at_1_base=0.5), policy=fixture.V3)
        self.assertEqual(admitted, [])
        self.assertIn("artifact summary base rate differs from task outcomes", rejected[0])

    def test_v2_conventions_preserved(self):
        # Upstream plus metric absent: the producer reports plus 0.0 and falls back to base for the score.
        self.assertEqual(self.outcome("fallback", summary(score=1.0, pass_at_1_plus=0.0)), ([1.0], []))
        # v2 score is the upstream aggregate, not recomputed from rows: any per-task fraction equal to
        # pass_at_1_plus is accepted (documented limit; v3 binds it to passed_count).
        self.assertEqual(self.outcome("v2agg", summary(score=0.0, pass_at_1_plus=0.0, pass_at_1_base=0.0)),
                         ([0.0], []))

    def test_unscored_rows_widen_but_never_fill_the_counts(self):
        # Task 1 unscored: the container still counted it, either way; neither choice is inferred.
        self.assertEqual(self.outcome("u-fail", unscored(1)), ([0.5], []))
        self.assertEqual(self.outcome("u-pass", chain(unscored(1), summary(passed_count=2, failed_count=0))),
                         ([0.5], []))
        # The scored pass (task 0) must still be counted.
        admitted, rejected = self.outcome("u-drop", chain(unscored(1), summary(passed_count=0, failed_count=2)))
        self.assertEqual(admitted, [])
        self.assertIn("artifact summary counts differ from scored tasks", rejected[0])

    def test_bundle_sibling_metrics_must_match_artifact(self):
        bundle = self.bundle("sib", policy=fixture.V2)
        path = self.run_dir(bundle) / "capability_run.json"
        payload = json.loads(path.read_text())
        payload["summary"]["pass_at_1_base"] = 0.5  # self-consistent alone, but not what the producer wrote
        path.write_text(json.dumps(payload))
        _, admitted, rejected = self.extract(bundle)
        self.assertEqual(admitted, [])
        self.assertIn("bundle summary pass_at_1_base differs from artifact", rejected[0]["admission_errors"])
        self.assertEqual(self.outcome("sib-alone", summary(pass_at_1_base=0.5)), ([0.5], []))

    def test_duplicate_paths_keep_the_valid_copy(self):
        valid = self.standalone("dup-ok")
        forged = self.standalone("dup-forged", summary(score=1.0))
        for order in ((valid, forged), (forged, valid)):
            with self.subTest(order=[p.name for p in order]):
                _, admitted, rejected = self.extract(*order)
                self.assertEqual([a["score"] for a in admitted], [0.5])
                self.assertEqual(len(rejected), 1)


if __name__ == "__main__":
    unittest.main()
