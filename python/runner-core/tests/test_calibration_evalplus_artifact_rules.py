"""EvalPlus artifact rules enforced without a sibling summary (standalone and duplicate paths)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration_bundle_fixture as fixture  # noqa: E402
import test_capability_calibration_sources as base  # noqa: E402
from infergrade import capability_calibration as cal  # noqa: E402


class EvalPlusArtifactRuleTests(unittest.TestCase):
    setUp = base.CalibrationSourceTests.setUp
    bundle = base.CalibrationSourceTests.bundle
    run_dir = base.CalibrationSourceTests.run_dir
    extract = base.CalibrationSourceTests.extract

    def standalone(self, name, mutate=None, policy=fixture.V2):
        """A plain copy of one writer-produced artifact, optionally edited, with no sibling summary."""
        source = self.run_dir(self.bundle("src-" + name, policy=policy)) / "capability_run.json"
        target = self.work / name
        target.mkdir()
        payload = json.loads(source.read_text())
        if mutate:
            mutate(payload)
        (target / "capability_run.json").write_text(json.dumps(payload))
        return target

    @staticmethod
    def plus_only_pass(payload):
        """Second task: base fails, plus passes, scored 1 - valid under v2 (plus decides), invalid under v3."""
        task = payload["tasks"][1]
        task.update(base_passed=False, plus_passed=True, score=1.0, error_class=None, test_failure_class=None)
        payload["summary"].update(passed_count=2, failed_count=0)  # the container counts it as passed

    @staticmethod
    def relabel(policy, tasks=True):
        def mutate(payload):
            payload["protocol"]["scoring_policy"] = policy
            if tasks:
                for task in payload["tasks"]:
                    if task.get("state") == "scored":
                        task["scoring_policy"] = policy
        return mutate

    def test_valid_v2_and_v3_standalone_are_admitted(self):
        for policy in (fixture.V2, fixture.V3):
            with self.subTest(policy):
                _, admitted, rejected = self.extract(self.standalone("ok-" + policy[-2:], policy=policy))
                self.assertEqual((len(admitted), rejected), (1, []))

    def test_v2_plus_only_pass_is_admitted(self):
        _, admitted, rejected = self.extract(self.standalone("v2plus", self.plus_only_pass))
        self.assertEqual((len(admitted), rejected), (1, []))

    def test_relabelled_or_unknown_policies_are_rejected_without_a_sibling(self):
        cases = {
            "protocol only -> v3": (lambda p: (self.plus_only_pass(p), self.relabel(fixture.V3, tasks=False)(p)),
                                    "artifact task scorer policy differs from protocol"),
            "protocol and tasks -> v3": (lambda p: (self.plus_only_pass(p), self.relabel(fixture.V3)(p)),
                                         "artifact task flags are inconsistent"),
            "unknown label": (self.relabel("evalplus_custom_v9"),
                              "artifact scorer policy is not a supported EvalPlus policy"),
            "one task relabelled": (lambda p: p["tasks"][0].update(scoring_policy=fixture.V3),
                                    "artifact task scorer policy differs from protocol"),
        }
        for label, (mutate, reason) in cases.items():
            with self.subTest(label):
                _, admitted, rejected = self.extract(self.standalone("bad-" + "".join(c for c in label if c.isalnum()), mutate))
                self.assertEqual(admitted, [])
                self.assertIn(reason, rejected[0]["admission_errors"])

    def test_strict_flag_types_and_v2_nulls(self):
        def int_flag(payload):
            payload["tasks"][0]["base_passed"] = 1

        def v2_null_plus(payload):
            payload["tasks"][0].update(plus_passed=None)  # base True decides under v2

        def v3_null(payload):
            payload["tasks"][0].update(plus_passed=None)

        _, admitted, rejected = self.extract(self.standalone("intflag", int_flag))
        self.assertIn("artifact task flags are malformed", rejected[0]["admission_errors"])
        _, admitted, rejected = self.extract(self.standalone("v2null", v2_null_plus))
        self.assertEqual((len(admitted), rejected), (1, []))
        _, admitted, rejected = self.extract(self.standalone("v3null", v3_null, policy=fixture.V3))
        self.assertIn("artifact task flags are malformed", rejected[0]["admission_errors"])

    def test_unscored_rows_are_never_evidence_or_checked(self):
        def unscored_garbage(payload):
            payload["tasks"][1].update(state="failed", score=None, scoring_policy=None, base_passed="x",
                                       plus_passed=7, error_class="generation_failed", test_failure_class=None)

        _, admitted, rejected = self.extract(self.standalone("unscored", unscored_garbage))
        self.assertEqual(rejected, [])
        self.assertEqual(len(admitted), 1)

    def test_duplicate_paths_keep_valid_v2_and_reject_invalid_v3(self):
        valid = self.standalone("dup-valid", self.plus_only_pass)
        invalid = self.standalone("dup-invalid", lambda p: (self.plus_only_pass(p), self.relabel(fixture.V3)(p)))
        for order in ((valid, invalid), (invalid, valid)):
            with self.subTest(order=[p.name for p in order]):
                _, admitted, rejected = self.extract(*order)
                self.assertEqual(len(admitted), 1)
                self.assertFalse(admitted[0]["score_version"].endswith(fixture.V3))
                self.assertEqual(len(rejected), 1)
                self.assertIn("artifact task flags are inconsistent", rejected[0]["admission_errors"])

    def test_other_families_and_score_versions_untouched(self):
        self.assertEqual(cal._evalplus_artifact_errors({"protocol": {"task_version": "mmlu_pro_reference_v1",
                                                                      "scoring_policy": "anything"}}), [])
        _, admitted, _ = self.extract(self.standalone("sv", policy=fixture.V3))
        self.assertTrue(admitted[0]["score_version"].endswith(":" + fixture.V3))


if __name__ == "__main__":
    unittest.main()
