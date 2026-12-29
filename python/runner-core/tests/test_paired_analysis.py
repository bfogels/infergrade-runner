"""Synthetic tests for infergrade.paired_analysis (no archives, no inference, no real data)."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import itertools
import json
import math
import sys
import unittest
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade import paired_analysis as pa

FP = "protocol-synthetic-1"
SCORER = "scorer-synthetic-1"


def obs(item_id, correct=True, selected="A", status="scored", **extra):
    if status in ("invalid_output", "missing"):
        selected = None
    if status == "missing":
        correct = None
    if status in ("invalid_output", "unavailable_option"):
        correct = False
    record = {"item_id": item_id, "status": status, "selected_option": selected, "correct": correct}
    record.update(extra)
    return record


_RUN_IDS = itertools.count(1)


def arm(rows, **kwargs):
    # Every arm is a separate synthetic run unless a test names the run.
    kwargs.setdefault("run_id", "synthetic-run-%d" % next(_RUN_IDS))
    kwargs.setdefault("protocol_fingerprint", FP)
    kwargs.setdefault("scorer_version", SCORER)
    return pa.build_arm(rows, **kwargs)


def panel(both_right=0, both_wrong_same=0, wrong_to_other_wrong=0, gains=0, losses=0):
    """Reference and candidate arms built from cell counts (key option is A)."""
    left, right = [], []
    cells = (
        [("A", "A")] * both_right
        + [("B", "B")] * both_wrong_same
        + [("B", "C")] * wrong_to_other_wrong
        + [("B", "A")] * gains
        + [("A", "B")] * losses
    )
    for index, (ref_opt, cand_opt) in enumerate(cells):
        item_id = "q%04d" % index
        left.append(obs(item_id, ref_opt == "A", ref_opt, expected_option="A"))
        right.append(obs(item_id, cand_opt == "A", cand_opt, expected_option="A"))
    return arm(left, label="reference"), arm(right, label="candidate")


def compare(ref, cand, **kwargs):
    kwargs.setdefault("bootstrap", 400)
    return pa.compare_paired(ref, cand, **kwargs)


class McNemarTests(unittest.TestCase):
    def brute(self, b, c):
        n = b + c
        if n == 0:
            return 1.0
        return min(1.0, 2 * sum(math.comb(n, i) * 0.5**n for i in range(min(b, c) + 1)))

    def test_known_values_and_zero_discordance(self):
        self.assertEqual(pa.mcnemar_exact_p(0, 0), 1.0)
        self.assertAlmostEqual(pa.mcnemar_exact_p(0, 5), 0.0625)
        self.assertAlmostEqual(pa.mcnemar_exact_p(1, 9), 22 / 1024)
        self.assertEqual(pa.mcnemar_exact_p(3, 3), 1.0)

    def test_symmetric_and_matches_binomial(self):
        for b in range(20):
            for c in range(20):
                p = pa.mcnemar_exact_p(b, c)
                self.assertAlmostEqual(p, pa.mcnemar_exact_p(c, b))
                self.assertAlmostEqual(p, self.brute(b, c), places=12)
                self.assertTrue(0.0 < p <= 1.0)

    def test_large_counts_and_negative_refused(self):
        self.assertLess(pa.mcnemar_exact_p(900, 1100), 1e-5)
        with self.assertRaises(ValueError):
            pa.mcnemar_exact_p(-1, 2)


class IntervalTests(unittest.TestCase):
    def test_quantile(self):
        self.assertEqual(pa.quantile([1, 2, 3, 4], 0.5), 2.5)
        self.assertEqual(pa.quantile([1, 2, 3, 4], 1.0), 4)
        with self.assertRaises(ValueError):
            pa.quantile([], 0.5)

    def test_bootstrap_is_seeded_and_deterministic(self):
        diffs = [1, 0, 0, -1, 1, 1, 0, 0, 0, -1] * 10
        first = pa.paired_bootstrap_interval(diffs, bootstrap=500, seed=7)
        self.assertEqual(first, pa.paired_bootstrap_interval(diffs, bootstrap=500, seed=7))
        self.assertNotEqual(first, pa.paired_bootstrap_interval(diffs, bootstrap=500, seed=8))
        self.assertLessEqual(first[0], 10.0)
        self.assertGreaterEqual(first[1], 10.0)
        with self.assertRaises(ValueError):
            pa.paired_bootstrap_interval(diffs, bootstrap=0)

    def test_zero_discordance_never_gives_zero_width(self):
        diffs = [0] * 200
        self.assertEqual(pa.paired_bootstrap_interval(diffs, bootstrap=200), (0.0, 0.0))
        wald = pa.adjusted_wald_interval(0, 0, 200)
        self.assertLess(wald[0], 0.0)
        self.assertGreater(wald[1], 0.0)
        combined = pa.combined_interval(diffs, bootstrap=200)
        low, high = combined["interval_points"]
        self.assertAlmostEqual(low, -1.5)  # 3 / 200 in points
        self.assertAlmostEqual(high, 1.5)
        self.assertTrue(combined["low_discordance_widened"])

    def test_combined_interval_is_envelope(self):
        diffs = [1] * 30 + [-1] * 10 + [0] * 160
        combined = pa.combined_interval(diffs, bootstrap=500, seed=3)
        low, high = combined["interval_points"]
        self.assertLessEqual(low, min(combined["bootstrap_points"][0], combined["adjusted_wald_points"][0]))
        self.assertGreaterEqual(high, max(combined["bootstrap_points"][1], combined["adjusted_wald_points"][1]))
        self.assertFalse(combined["low_discordance_widened"])
        self.assertTrue(low < 10.0 < high)

    def test_holm(self):
        self.assertEqual(pa.holm_adjusted_p([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(pa.holm_adjusted_p([]), [])


class ObservationTests(unittest.TestCase):
    def test_refusals(self):
        bad = [
            {"item_id": "x", "status": "scored", "selected_option": "A"},
            dict(obs("x"), typo=1),
            obs("", True),
            dict(obs("x"), status="runtime_failure"),
            dict(obs("x"), correct=None),
            dict(obs("x", status="invalid_output"), selected_option="A"),
            dict(obs("x", status="invalid_output"), correct=True),
            dict(obs("x", status="unavailable_option"), selected_option=None),
            dict(obs("x", status="missing"), correct=False),
            obs("x", True, "Z", available_options=["A", "B"]),
            obs("x", True, "B", expected_option="A"),
            obs("x", available_options="AB"),
            obs("x", available_options=3),
            obs("x", status="unavailable_option", selected="B", available_options=["A", "B"]),
        ]
        for raw in bad:
            with self.assertRaises(pa.PairedInputError, msg=repr(raw)):
                pa.normalize_observation(raw)

    def test_out_of_range_option_is_reclassified(self):
        record = pa.normalize_observation(obs("x", False, "I", available_options=["A", "B", "C", "D"]))
        self.assertEqual(record["status"], "unavailable_option")
        self.assertFalse(record["correct"])


class ArmTests(unittest.TestCase):
    def test_duplicate_items_refused(self):
        with self.assertRaises(pa.PairedInputError) as caught:
            arm([obs("a"), obs("a")])
        self.assertEqual(caught.exception.reason, "duplicate_item")
        with self.assertRaises(pa.PairedInputError):
            arm([obs("a")], panel_item_ids=["a", "a"])

    def test_identity_fields_required(self):
        with self.assertRaises(pa.PairedInputError):
            arm([obs("a")], protocol_fingerprint="")
        with self.assertRaises(pa.PairedInputError):
            arm([obs("a")], scorer_version=None)
        with self.assertRaises(pa.PairedInputError):
            arm([])

    def test_declared_panel_marks_missing_and_refuses_extra(self):
        built = arm([obs("a")], panel_item_ids=["a", "b"])
        self.assertFalse(built.complete)
        self.assertEqual(built.absolute()["missing"], 1)
        self.assertIsNone(built.absolute()["accuracy"])
        with self.assertRaises(pa.PairedInputError) as caught:
            arm([obs("a"), obs("c")], panel_item_ids=["a", "b"])
        self.assertEqual(caught.exception.reason, "item_mismatch")

    def test_invalid_and_unavailable_stay_in_denominator(self):
        rows = [
            obs("a", True),
            obs("b", False, "B"),
            obs("c", status="invalid_output"),
            obs("d", status="unavailable_option", selected="I"),
        ]
        absolute = arm(rows).absolute()
        self.assertEqual(absolute["denominator"], 4)
        self.assertEqual(absolute["correct"], 1)
        self.assertEqual(absolute["incorrect_scored"], 1)
        self.assertEqual(absolute["invalid_output"], 1)
        # Two scored answers carry no available_options, so the panel count is not assessed.
        self.assertIsNone(absolute["unavailable_option"])
        self.assertEqual(absolute["unavailable_option_known"], 1)
        self.assertEqual(absolute["unavailable_option_unassessed_items"], 2)
        self.assertEqual(absolute["accuracy"], 0.25)
        self.assertEqual(absolute["selected_options"], {"A": 1, "B": 1, "I": 1})


class CompatibilityTests(unittest.TestCase):
    def test_refusals(self):
        base = [obs("a"), obs("b", False, "B")]
        reference = arm(base)
        keyed = arm([obs("a", False, "A", expected_option="B"), obs("b", False, "B")])
        cases = [
            ("protocol_mismatch", reference, arm(base, protocol_fingerprint="other")),
            ("scorer_mismatch", reference, arm(base, scorer_version="other")),
            ("item_mismatch", reference, arm([obs("a"), obs("c")])),
            ("answer_key_mismatch", keyed, arm([obs("a", expected_option="A"), obs("b", False, "B")])),
            ("grade_mismatch", reference, arm([obs("a", False, "A"), obs("b", False, "B")])),
        ]
        for reason, ref, candidate in cases:
            with self.assertRaises(pa.PairedInputError, msg=reason) as caught:
                compare(ref, candidate)
            self.assertEqual(caught.exception.reason, reason)

    def test_same_run_refused(self):
        ref, _ = panel(both_right=300)
        with self.assertRaises(pa.PairedInputError) as caught:
            compare(ref, ref, margin_points=2.0, margin_source="synthetic test margin")
        self.assertEqual(caught.exception.reason, "same_run")
        rows = [obs("q%04d" % i) for i in range(120)]
        with self.assertRaises(pa.PairedInputError) as caught:
            compare(arm(rows, run_id="run-1"), arm(rows, run_id="run-1"))
        self.assertEqual(caught.exception.reason, "same_run")
        result = compare(arm(rows, run_id="run-1"), arm(rows, run_id="run-2"))
        self.assertEqual(result["run_ids"], {"reference": "run-1", "candidate": "run-2"})
        with self.assertRaises(pa.PairedInputError):
            arm(rows, run_id="")

    def test_one_sided_answer_key_refused(self):
        keyed = arm([obs("a", expected_option="A"), obs("b", False, "B")])
        unkeyed = arm([obs("a"), obs("b", False, "B")])
        for ref, cand in ((keyed, unkeyed), (unkeyed, keyed)):
            with self.assertRaises(pa.PairedInputError) as caught:
                compare(ref, cand)
            self.assertEqual(caught.exception.reason, "answer_key_mismatch")
        offered = arm([obs("a", available_options=["A", "B"]), obs("b", False, "B")])
        with self.assertRaises(pa.PairedInputError) as caught:
            compare(offered, unkeyed)
        self.assertEqual(caught.exception.reason, "answer_key_mismatch")

    def test_argument_validation(self):
        ref, cand = panel(both_right=100)
        for kwargs in (
            {"margin_points": 1.0},
            {"margin_points": 0, "margin_source": "s"},
            {"margin_points": -1, "margin_source": "s"},
            {"margin_points": float("nan"), "margin_source": "s"},
            {"margin_source": "s"},
            {"comparisons": 0},
            {"alpha": 0.6},
            {"lineage": "probably"},
        ):
            with self.assertRaises(ValueError, msg=repr(kwargs)):
                compare(ref, cand, **kwargs)


class SeparateMeasuresTests(unittest.TestCase):
    def test_churn_and_correctness_are_separate(self):
        ref, cand = panel(both_right=60, both_wrong_same=20, wrong_to_other_wrong=10, gains=6, losses=4)
        result = compare(ref, cand)
        churn = result["answer_churn"]
        self.assertEqual(churn["items_compared"], 100)
        self.assertEqual(churn["same_option"], 80)
        self.assertEqual(churn["option_changes"], 20)
        self.assertEqual(churn["wrong_to_different_wrong"], 10)
        self.assertAlmostEqual(churn["option_change_rate"], 0.2)
        self.assertEqual(
            result["correctness_changes"],
            {"both_correct": 60, "both_wrong": 30, "gains": 6, "losses": 4, "net": 2,
             "discordant": 10, "items_compared": 100, "partial": False},
        )
        self.assertFalse(churn["partial"])
        self.assertEqual(result["absolute"]["reference"]["correct"], 64)
        self.assertEqual(result["absolute"]["candidate"]["correct"], 66)
        self.assertAlmostEqual(result["delta_points"], 2.0)
        self.assertEqual(result["direction"], "candidate_minus_reference")

    def test_churn_alone_never_moves_the_label(self):
        ref, cand = panel(both_right=100, wrong_to_other_wrong=200)
        result = compare(ref, cand, margin_points=2.0, margin_source="synthetic test margin")
        self.assertEqual(result["answer_churn"]["wrong_to_different_wrong"], 200)
        self.assertEqual(result["correctness_changes"]["discordant"], 0)
        self.assertEqual(result["outcome"], "equivalent_within_margin")

    def test_invalid_transitions_and_focus_option(self):
        left = [obs("a", True, "A"), obs("b", False, "B"), obs("c", status="invalid_output"),
                obs("d", status="invalid_output"), obs("e", False, "B")]
        right = [obs("a", status="invalid_output"), obs("b", True, "A"), obs("c", True, "A"),
                 obs("d", status="invalid_output"), obs("e", status="unavailable_option", selected="I")]
        result = compare(arm(left), arm(right), focus_option="A")
        churn = result["answer_churn"]
        self.assertEqual(churn["valid_to_invalid"], 1)
        self.assertEqual(churn["invalid_to_valid"], 1)
        self.assertEqual(churn["both_invalid"], 1)
        self.assertEqual(churn["option_changes"], 4)
        self.assertEqual(churn["wrong_to_different_wrong"], 1)
        self.assertEqual(churn["focus_option"], {"option": "A", "gain": 1, "loss": 0, "wrong_to_different_wrong": 0})
        self.assertEqual(
            result["correctness_changes"],
            {"both_correct": 0, "both_wrong": 2, "gains": 2, "losses": 1, "net": 1,
             "discordant": 3, "items_compared": 5, "partial": False},
        )
        # The known unavailable answer is preserved; the panel count is not
        # assessed because scored answers carry no available_options.
        self.assertEqual(result["absolute"]["candidate"]["unavailable_option_known"], 1)
        self.assertIsNone(result["absolute"]["candidate"]["unavailable_option"])
        self.assertEqual(result["absolute"]["candidate"]["denominator"], 5)

    def test_focus_option_skips_invalid_transitions(self):
        # Both items are discordant and involve the invalid state, so neither
        # counts toward the focus breakdown (it covers option-to-option changes).
        left = [obs("a", True, "A"), obs("b", status="invalid_output")]
        right = [obs("a", status="invalid_output"), obs("b", True, "A")]
        result = compare(arm(left), arm(right), focus_option="A")
        self.assertEqual(result["answer_churn"]["option_changes"], 2)
        self.assertEqual(
            result["answer_churn"]["focus_option"],
            {"option": "A", "gain": 0, "loss": 0, "wrong_to_different_wrong": 0},
        )


class DescriptiveTests(unittest.TestCase):
    def test_sparse_panel_has_no_inference_or_item_records(self):
        ref, cand = panel(both_right=296, gains=4)
        with mock.patch.object(pa, "combined_interval", side_effect=AssertionError), \
                mock.patch.object(pa, "mcnemar_exact_p", side_effect=AssertionError), \
                mock.patch.object(pa, "classify", side_effect=AssertionError):
            result = pa.describe_paired(ref, cand)
        self.assertEqual(set(result), {
            "record_type", "experimental", "direction", "panel", "protocol_fingerprint", "scorer_version",
            "lineage", "run_ids", "complete", "absolute", "answer_churn", "correctness_changes", "delta_points",
        })
        self.assertEqual(result["record_type"], "infergrade.experimental.paired_counts.v0")
        self.assertNotIn("q0000", json.dumps(result))
        self.assertEqual(result["run_ids"], {"reference": ref.run_id, "candidate": cand.run_id})
        self.assertAlmostEqual(result["delta_points"], 400 / 300)

    def test_joint_counts_reverse_and_match_the_research_path(self):
        ref, cand = panel(both_right=89, both_wrong_same=106, wrong_to_other_wrong=66, gains=22, losses=17)
        result = pa.describe_paired(ref, cand, focus_option="A")
        inverse = pa.describe_paired(cand, ref)
        research = compare(ref, cand, focus_option="A")
        for key in set(result) - {"record_type", "absolute"}:
            self.assertEqual(result[key], research[key], key)
        for side, counts in result["absolute"].items():
            expected = {k: v for k, v in research["absolute"][side].items() if k not in ("label", "selected_options")}
            self.assertEqual(counts, expected)
        for report, gains, losses in ((result, 22, 17), (inverse, 17, 22)):
            counts = report["correctness_changes"]
            self.assertEqual((counts["both_correct"], counts["both_wrong"]), (89, 172))
            self.assertEqual((counts["gains"], counts["losses"]), (gains, losses))
            self.assertEqual(report["answer_churn"]["wrong_to_different_wrong"], 66)
            self.assertEqual(report["answer_churn"]["option_changes"], 105)
        self.assertEqual(inverse["delta_points"], -result["delta_points"])

    def test_descriptive_counts_do_not_echo_private_text_from_either_arm(self):
        def private_arm(value):
            row = obs("private-item", False, value, expected_option="private-key",
                      available_options=["private-reference", "private-candidate", "private-key"])
            return arm([row], label="private-label")

        ref = private_arm("private-reference")
        cand = private_arm("private-candidate")
        for left, right in ((ref, cand), (cand, ref)):
            result = pa.describe_paired(left, right, focus_option="A")
            self.assertNotIn("private-", json.dumps(result))
            self.assertEqual(result["answer_churn"]["wrong_to_different_wrong"], 1)
            self.assertEqual(result["correctness_changes"]["both_wrong"], 1)
            for counts in result["absolute"].values():
                self.assertNotIn("selected_options", counts)
                self.assertNotIn("label", counts)
        self.assertEqual(ref.absolute()["selected_options"], {"private-reference": 1})
        self.assertEqual(compare(ref, cand)["absolute"]["candidate"], cand.absolute())

    def test_descriptive_focus_is_an_explicit_public_choice_code(self):
        ref, cand = panel(gains=1)
        result = pa.describe_paired(ref, cand, focus_option="A")
        self.assertEqual(result["answer_churn"]["focus_option"]["gain"], 1)
        for choice in ("private-answer", "A\n", "", ["A"]):
            with self.subTest(choice=choice), self.assertRaises(ValueError) as error:
                pa.describe_paired(ref, cand, focus_option=choice)
            self.assertNotIn("private-answer", str(error.exception))

    def test_partial_and_invalid_are_different(self):
        ref = arm([obs("a", status="invalid_output"), obs("b", False, "B"), obs("c")])
        cand = arm([obs("a", status="invalid_output"), obs("b", status="invalid_output")],
                   panel_item_ids=ref.item_ids)
        result = pa.describe_paired(ref, cand)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["delta_points"])
        self.assertIsNone(result["absolute"]["candidate"]["accuracy"])
        self.assertEqual(result["absolute"]["candidate"]["denominator"], 3)
        self.assertTrue(result["correctness_changes"]["partial"])
        self.assertEqual(result["correctness_changes"]["items_compared"], 2)
        self.assertEqual(result["correctness_changes"]["both_wrong"], 2)
        self.assertEqual(result["answer_churn"]["both_invalid"], 1)
        self.assertEqual(result["answer_churn"]["valid_to_invalid"], 1)
        self.assertEqual(result["answer_churn"]["wrong_to_different_wrong"], 0)

    def test_nonoverlapping_observations_cannot_supply_a_rate(self):
        ref = arm([obs("a")], panel_item_ids=["a", "b"])
        cand = arm([obs("b")], panel_item_ids=["a", "b"])
        report = pa.describe_paired(ref, cand)
        self.assertIsNone(report["delta_points"])
        self.assertIsNone(report["answer_churn"]["option_change_rate"])
        counts = report["correctness_changes"]
        self.assertTrue(counts["partial"])
        self.assertEqual(counts["items_compared"], 0)
        self.assertEqual(counts["both_correct"] + counts["both_wrong"], 0)

    def test_counts_still_require_independent_matched_runs(self):
        ref = arm([obs("a")])
        for other in (ref, arm([obs("a")], scorer_version="other"), arm([obs("b")])):
            with self.assertRaises(pa.PairedInputError):
                pa.describe_paired(ref, other)


class OutcomeTests(unittest.TestCase):
    def test_missing_observation_withholds_without_imputing(self):
        ref, _ = panel(both_right=150)
        rows = [obs("q%04d" % i, True, "A", expected_option="A") for i in range(149)]
        cand = arm(rows, panel_item_ids=ref.item_ids)
        result = compare(ref, cand, margin_points=5.0, margin_source="synthetic test margin")
        self.assertEqual(result["outcome"], "withheld_incomplete")
        self.assertIsNone(result["interval"])
        self.assertIsNone(result["mcnemar_exact_p"])
        self.assertIsNone(result["delta_points"])
        self.assertIsNone(result["absolute"]["candidate"]["accuracy"])
        self.assertEqual(result["answer_churn"]["abstained_missing"], 1)
        self.assertEqual(result["answer_churn"]["items_compared"], 149)
        self.assertTrue(result["answer_churn"]["partial"])
        self.assertTrue(result["correctness_changes"]["partial"])
        self.assertEqual(result["correctness_changes"]["items_compared"], 149)
        self.assertTrue(any("partial" in note for note in result["notes"]))

    def test_tiny_samples_are_insufficient_even_with_zero_discordance(self):
        ref, cand = panel(both_right=40, both_wrong_same=10)
        result = compare(ref, cand, margin_points=50.0, margin_source="synthetic test margin")
        self.assertEqual(result["outcome"], "insufficient_data")
        self.assertEqual(result["mcnemar_exact_p"], 1.0)

    def test_margin_needs_three_over_margin_items(self):
        ref, cand = panel(both_right=250)
        tight = compare(ref, cand, margin_points=1.0, margin_source="synthetic test margin")
        self.assertEqual(tight["outcome"], "insufficient_data")
        loose = compare(ref, cand, margin_points=2.0, margin_source="synthetic test margin")
        self.assertEqual(loose["outcome"], "equivalent_within_margin")

    def test_zero_discordance_without_margin_is_unresolved_with_bound(self):
        ref, cand = panel(both_right=150, both_wrong_same=50)
        result = compare(ref, cand)
        self.assertEqual(result["outcome"], "unresolved")
        self.assertAlmostEqual(result["unresolved_bound_points"], 1.5)
        self.assertTrue(result["interval"]["low_discordance_widened"])

    def test_zero_discordance_interval_must_fit_inside_margin(self):
        ref, cand = panel(both_right=300)
        # +/- 3/300 = +/- 1 point: not strictly inside a 1-point margin.
        result = compare(ref, cand, margin_points=1.0, margin_source="synthetic test margin")
        self.assertEqual(result["outcome"], "unresolved")

    def test_detected_difference_with_and_without_margin(self):
        ref, cand = panel(both_right=150, both_wrong_same=30, gains=40, losses=5)
        plain = compare(ref, cand)
        self.assertEqual(plain["outcome"], "different_size_unresolved")
        self.assertLess(plain["mcnemar_exact_p"], 0.05)
        meaningful = compare(ref, cand, margin_points=3.0, margin_source="synthetic test margin")
        self.assertEqual(meaningful["outcome"], "different_meaningful")
        # Interval about [10, 21] points straddles a 15-point margin.
        straddle = compare(ref, cand, margin_points=15.0, margin_source="synthetic test margin")
        self.assertEqual(straddle["outcome"], "different_size_unresolved")
        wide = compare(ref, cand, margin_points=30.0, margin_source="synthetic test margin")
        self.assertEqual(wide["outcome"], "equivalent_within_margin")
        self.assertTrue(any("small difference" in note for note in wide["notes"]))

    def test_meaningful_difference_in_loss_direction(self):
        ref, cand = panel(both_right=150, both_wrong_same=30, losses=40)
        result = compare(ref, cand, margin_points=3.0, margin_source="synthetic test margin")
        self.assertEqual(result["outcome"], "different_meaningful")
        self.assertLess(result["interval"]["interval_points"][1], -3.0)
        self.assertLess(result["delta_points"], 0.0)

    def test_min_items_boundary(self):
        ref, cand = panel(both_right=99)
        self.assertEqual(compare(ref, cand)["outcome"], "insufficient_data")
        ref, cand = panel(both_right=100)
        self.assertEqual(compare(ref, cand)["outcome"], "unresolved")

    def test_small_difference_inside_margin_is_noted(self):
        ref, cand = panel(both_right=1800, gains=60, losses=20)
        result = compare(ref, cand, margin_points=5.0, margin_source="synthetic test margin")
        self.assertEqual(result["outcome"], "equivalent_within_margin")
        self.assertTrue(any("small difference" in note for note in result["notes"]))

    def test_balanced_discordance_is_unresolved(self):
        ref, cand = panel(both_right=150, gains=10, losses=10)
        result = compare(ref, cand)
        self.assertEqual(result["outcome"], "unresolved")
        self.assertEqual(result["mcnemar_exact_p"], 1.0)
        self.assertGreater(result["unresolved_bound_points"], 0.0)

    def test_comparisons_tighten_detection(self):
        ref, cand = panel(both_right=170, gains=14, losses=4)
        single = compare(ref, cand)
        self.assertLess(single["mcnemar_exact_p"], 0.05)
        many = compare(ref, cand, comparisons=10)
        self.assertAlmostEqual(many["detection_alpha"], 0.005)
        self.assertEqual(many["outcome"], "unresolved")

    def test_comparisons_can_still_detect(self):
        ref, cand = panel(both_right=150, both_wrong_same=30, gains=40, losses=5)
        result = compare(ref, cand, comparisons=5)
        self.assertAlmostEqual(result["detection_alpha"], 0.01)
        self.assertLess(result["mcnemar_exact_p"], 0.01)
        self.assertEqual(result["outcome"], "different_size_unresolved")

    def test_lineage_notes(self):
        ref, cand = panel(both_right=150, gains=12, losses=7)
        for lineage in ("claimed", "unknown"):
            result = compare(ref, cand, lineage=lineage)
            self.assertTrue(any("between these two files" in note for note in result["notes"]), lineage)
        verified = compare(ref, cand, lineage="verified")
        self.assertFalse(any("between these two files" in note for note in verified["notes"]))
        self.assertEqual(verified["outcome"], compare(ref, cand, lineage="unknown")["outcome"])

    def test_result_is_deterministic_and_records_policy(self):
        ref, cand = panel(both_right=150, gains=12, losses=7)
        first = compare(ref, cand, seed=11)
        self.assertEqual(first, compare(ref, cand, seed=11))
        self.assertEqual(first["policy"]["seed"], 11)
        self.assertEqual(first["policy"]["min_items"], pa.MIN_ITEMS)
        self.assertEqual(first["lineage"], "unknown")
        self.assertTrue(first["experimental"])
        self.assertEqual(len(first["panel"]["panel_fingerprint"]), 64)
        self.assertIn(first["outcome"], pa.OUTCOMES)


class RunIdentityTests(unittest.TestCase):
    """Every arm names its run; content never decides whether two arms are one run."""

    def rows(self, n=120):
        return [obs("q%04d" % i) for i in range(n)]

    def test_missing_or_blank_run_id_refused_with_stable_reason(self):
        for value in (None, "", "   ", "\t\n", 7):
            with self.assertRaises(pa.PairedInputError, msg=repr(value)) as caught:
                pa.build_arm(self.rows(), protocol_fingerprint=FP, scorer_version=SCORER, run_id=value)
            self.assertEqual(caught.exception.reason, "missing_run_id")
        with self.assertRaises(pa.PairedInputError) as caught:
            pa.build_arm(self.rows(), protocol_fingerprint=FP, scorer_version=SCORER)
        self.assertEqual(caught.exception.reason, "missing_run_id")

    def test_directly_constructed_arm_without_run_id_refused(self):
        built = arm(self.rows())
        bare = pa.PairedArm(dict(built.observations), protocol_fingerprint=FP, scorer_version=SCORER, label=None)
        for ref, cand in ((built, bare), (bare, built)):
            with self.assertRaises(pa.PairedInputError) as caught:
                compare(ref, cand)
            self.assertEqual(caught.exception.reason, "missing_run_id")

    def test_separately_built_arms_of_one_run_refused(self):
        with self.assertRaises(pa.PairedInputError) as caught:
            compare(arm(self.rows(), run_id="run-7"), arm(self.rows(), run_id="run-7"),
                    margin_points=3.0, margin_source="synthetic test margin")
        self.assertEqual(caught.exception.reason, "same_run")

    def test_padded_id_cannot_disguise_a_self_pair(self):
        ref = arm(self.rows(), run_id="run-a")
        padded = arm(self.rows(), run_id=" run-a\t")
        self.assertEqual(padded.run_id, ref.run_id)
        with self.assertRaises(pa.PairedInputError) as caught:
            compare(ref, padded)
        self.assertEqual(caught.exception.reason, "same_run")

    def test_identical_answers_from_distinct_runs_stay_analysable(self):
        ref = arm(self.rows(300), run_id="run-a")
        cand = arm(self.rows(300), run_id="run-b")
        result = compare(ref, cand, margin_points=3.0, margin_source="synthetic test margin")
        self.assertEqual(result["outcome"], "equivalent_within_margin")
        self.assertEqual(result["answer_churn"]["option_changes"], 0)
        self.assertEqual(result["run_ids"], {"reference": "run-a", "candidate": "run-b"})


class OptionMetadataTests(unittest.TestCase):
    """Unavailable-option counts are only reported where they could be assessed."""

    def test_no_option_metadata_reports_not_assessed(self):
        ref, cand = panel(both_right=120)
        result = compare(ref, cand)
        for side in ("reference", "candidate"):
            self.assertIsNone(result["absolute"][side]["unavailable_option"])
            self.assertEqual(result["absolute"][side]["unavailable_option_known"], 0)
            self.assertEqual(result["absolute"][side]["unavailable_option_unassessed_items"], 120)

    def test_full_option_metadata_reports_a_real_zero(self):
        rows = [obs("q%04d" % i, available_options=["A", "B", "C", "D"]) for i in range(120)]
        result = compare(arm(rows), arm(rows))
        self.assertEqual(result["absolute"]["reference"]["unavailable_option"], 0)
        self.assertEqual(result["absolute"]["reference"]["unavailable_option_unassessed_items"], 0)

    def test_partial_option_metadata_is_not_assessed_but_known_failures_stay(self):
        options = ["A", "B", "C", "D"]
        rows = [obs("q%04d" % i, available_options=options) for i in range(100)]
        rows += [obs("q%04d" % i) for i in range(100, 110)]
        rows.append(obs("q0110", False, "I", available_options=options))  # detected outside the options
        rows.append(obs("q0111", status="unavailable_option", selected="J"))  # reported by the caller
        absolute = arm(rows).absolute()
        self.assertIsNone(absolute["unavailable_option"])
        self.assertEqual(absolute["unavailable_option_known"], 2)
        self.assertEqual(absolute["unavailable_option_unassessed_items"], 10)
        self.assertEqual(absolute["correct"], 110)
        self.assertEqual(absolute["denominator"], 112)

    def test_invalid_outputs_and_missing_items_need_no_option_check(self):
        options = ["A", "B"]
        rows = [obs("a", available_options=options), obs("b", status="invalid_output"), obs("c", status="missing")]
        absolute = arm(rows).absolute()
        self.assertEqual(absolute["unavailable_option"], 0)
        self.assertEqual(absolute["unavailable_option_unassessed_items"], 0)

    def test_option_metadata_must_match_item_by_item(self):
        rows = [obs("q%04d" % i, available_options=["A", "B", "C", "D"]) for i in range(120)]
        cases = {
            "reordered": [obs("q%04d" % i, available_options=["D", "C", "B", "A"]) for i in range(120)],
            "fewer": [obs("q%04d" % i, available_options=["A", "B", "C"]) for i in range(120)],
            "absent": [obs("q%04d" % i) for i in range(120)],
            "one_item": rows[:-1] + [obs("q0119", available_options=["A", "B"])],
            "expected": [obs("q%04d" % i, available_options=["A", "B", "C", "D"], expected_option="A") for i in range(120)],
        }
        for name, other in cases.items():
            with self.assertRaises(pa.PairedInputError, msg=name) as caught:
                compare(arm(rows), arm(other))
            self.assertEqual(caught.exception.reason, "answer_key_mismatch", name)


class PairedEvidenceRegressionTests(unittest.TestCase):
    def test_same_choice_cannot_change_availability_or_grade(self):
        unavailable = arm([obs(str(i), status="unavailable_option") for i in range(100)])
        for correct in (True, False):
            scored = arm([obs(str(i), correct) for i in range(100)])
            for left, right in ((scored, unavailable), (unavailable, scored)):
                with self.assertRaises(pa.PairedInputError) as caught:
                    compare(left, right)
                self.assertEqual(caught.exception.reason, "grade_mismatch")
        consistent = arm([obs(str(i), status="unavailable_option") for i in range(100)])
        self.assertEqual(compare(unavailable, consistent)["delta_points"], 0.0)

    def test_impossible_keys_and_malformed_observations(self):
        cases = [
            obs("a", False, expected_option="Z", available_options=["A", "B"]),
            obs("a", status="unavailable_option", expected_option="A"),
            obs("a", available_options=[]),
            obs("a", available_options=["A", "A"]),
            obs("a", available_options=["A", " "]),
            obs("a", selected=" "),
            obs(" "),
            {**obs("a"), 1: False},
            dict(obs("a", status="unavailable_option"), correct=0),
            dict(obs("a", status="invalid_output"), correct=0),
        ]
        for row in cases:
            with self.subTest(row=row), self.assertRaises(pa.PairedInputError):
                arm([row])

    def test_identity_and_panel_metadata(self):
        for kwargs in ({"protocol_fingerprint": " "}, {"scorer_version": "\t"},
                       {"run_id": "r\u200b"}, {"panel_item_ids": "01"},
                       {"panel_item_ids": [["0"]]}, {"panel_item_ids": ["0", " "]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(pa.PairedInputError):
                arm([obs("0")], **kwargs)

    def test_reversing_arms_reflects_strict_endpoints(self):
        for gains, endpoint in ((45, 56.025), (88, 80.975)):
            ref, cand = panel(both_right=100 - gains, gains=gains)
            for margin in (math.nextafter(endpoint, 0.0), endpoint, math.nextafter(endpoint, math.inf)):
                kwargs = dict(margin_points=margin, margin_source="synthetic boundary")
                forward, reverse = compare(ref, cand, **kwargs), compare(cand, ref, **kwargs)
                self.assertEqual(forward["outcome"], reverse["outcome"])
                for key in ("bootstrap_points", "interval_points"):
                    self.assertEqual(forward["interval"][key], [-v for v in reversed(reverse["interval"][key])])
                if margin == endpoint:
                    self.assertEqual(forward["outcome"], "different_size_unresolved")

    def test_equivalence_note_respects_adjusted_detection_threshold(self):
        ref, cand = panel(both_right=90, gains=10)
        for count in (1, 100):
            result = compare(ref, cand, comparisons=count, margin_points=30, margin_source="synthetic")
            self.assertEqual(result["outcome"], "equivalent_within_margin")
            self.assertEqual(any("small difference" in note for note in result["notes"]), count == 1)


class MarginBoundaryTests(unittest.TestCase):
    def outcome(self, interval, p=0.001, margin=3.0, alpha=0.05):
        return pa.classify(complete=True, n=300, interval_points=interval, mcnemar_p=p,
                           margin_points=margin, detection_alpha=alpha)[0]

    def test_interval_touching_margin_is_not_meaningful(self):
        self.assertEqual(self.outcome((3.0, 9.0)), "different_size_unresolved")
        self.assertEqual(self.outcome((-9.0, -3.0)), "different_size_unresolved")

    def test_interval_strictly_beyond_margin_is_meaningful(self):
        self.assertEqual(self.outcome((3.0000001, 9.0)), "different_meaningful")
        self.assertEqual(self.outcome((-9.0, -3.0000001)), "different_meaningful")

    def test_beyond_margin_without_detection_is_unresolved(self):
        self.assertEqual(self.outcome((3.5, 9.0), p=0.2), "unresolved")

    def test_equivalence_needs_strictly_inside(self):
        self.assertEqual(self.outcome((-3.0, 2.0), p=1.0), "unresolved")
        self.assertEqual(self.outcome((-2.0, 3.0), p=1.0), "unresolved")
        self.assertEqual(self.outcome((-2.9999, 2.9999), p=1.0), "equivalent_within_margin")


class MultiplicityScopeTests(unittest.TestCase):
    def test_bonferroni_applies_to_detection_claims_only(self):
        ref, cand = panel(both_right=150, both_wrong_same=30, gains=40, losses=5)
        single = compare(ref, cand, margin_points=3.0, margin_source="synthetic test margin")
        self.assertEqual(single["outcome"], "different_meaningful")
        self.assertEqual(single["detection_adjustment"]["method"], "none")
        # Same pair reported as one of a very large family: detection fails, so no meaningful claim.
        many = compare(ref, cand, margin_points=3.0, margin_source="synthetic test margin", comparisons=10 ** 12)
        self.assertEqual(many["outcome"], "unresolved")
        self.assertEqual(many["interval"], single["interval"])
        scope = many["detection_adjustment"]
        self.assertEqual(scope["method"], "bonferroni_per_pair")
        self.assertEqual(scope["applies_to"], ["different_size_unresolved", "different_meaningful"])
        self.assertIn("equivalent_within_margin", scope["not_applied_to"])

    def test_equivalence_is_not_adjusted_for_comparisons(self):
        ref, cand = panel(both_right=1800, gains=60, losses=20)
        one = compare(ref, cand, margin_points=5.0, margin_source="synthetic test margin")
        many = compare(ref, cand, margin_points=5.0, margin_source="synthetic test margin", comparisons=20)
        self.assertEqual(one["outcome"], "equivalent_within_margin")
        self.assertEqual(many["outcome"], "equivalent_within_margin")
        self.assertEqual(one["interval"], many["interval"])


class PanelAndMissingTests(unittest.TestCase):
    def test_mismatched_panel_refused(self):
        left = [obs("q%04d" % i) for i in range(120)]
        cases = {
            "renamed_item": left[:-1] + [obs("other")],
            "extra_item": left + [obs("q0120")],
            "dropped_item": left[:-1],
        }
        for name, right in cases.items():
            with self.assertRaises(pa.PairedInputError, msg=name) as caught:
                compare(arm(left), arm(right))
            self.assertEqual(caught.exception.reason, "item_mismatch", name)

    def test_missing_items_never_claim_equivalence(self):
        ids = ["q%04d" % i for i in range(400)]
        full = [obs(item_id) for item_id in ids]
        holed = arm(full[:-1], panel_item_ids=ids)
        result = compare(arm(full), holed, margin_points=50.0, margin_source="synthetic test margin")
        self.assertEqual(result["outcome"], "withheld_incomplete")
        self.assertIsNone(result["interval"])
        self.assertIsNone(result["mcnemar_exact_p"])
        self.assertFalse(result["complete"])
        self.assertTrue(result["correctness_changes"]["partial"])
        missing_both = compare(arm(full[1:], panel_item_ids=ids), arm(full[1:], panel_item_ids=ids),
                               margin_points=50.0, margin_source="synthetic test margin")
        self.assertEqual(missing_both["outcome"], "withheld_incomplete")


class RefusalReasonTests(unittest.TestCase):
    """Each stable refusal code is produced by a concrete input and is registered."""

    def raised(self, fn):
        with self.assertRaises(pa.PairedInputError) as caught:
            fn()
        return caught.exception.reason

    def test_every_reason_is_reachable_and_stable(self):
        rows = [obs("a"), obs("b", False, "B")]
        keyed = [obs("a", False, "A", expected_option="B"), obs("b", False, "B")]
        produced = {
            "invalid_observation": self.raised(lambda: pa.normalize_observation({"item_id": "x"})),
            "grade_mismatch": self.raised(lambda: pa.normalize_observation(obs("x", True, "B", expected_option="A"))),
            "invalid_arm": self.raised(lambda: arm(rows, protocol_fingerprint="")),
            "missing_run_id": self.raised(lambda: arm(rows, run_id=" ")),
            "duplicate_item": self.raised(lambda: arm([obs("a"), obs("a")])),
            "item_mismatch": self.raised(lambda: compare(arm(rows), arm([obs("a"), obs("c")]))),
            "empty_panel": self.raised(lambda: arm([])),
            "same_run": self.raised(lambda: compare(arm(rows, run_id="r"), arm(rows, run_id="r"))),
            "protocol_mismatch": self.raised(lambda: compare(arm(rows), arm(rows, protocol_fingerprint="other"))),
            "scorer_mismatch": self.raised(lambda: compare(arm(rows), arm(rows, scorer_version="other"))),
            "answer_key_mismatch": self.raised(
                lambda: compare(arm(keyed), arm([obs("a", expected_option="A"), obs("b", False, "B")]))
            ),
        }
        for expected, actual in produced.items():
            self.assertEqual(actual, expected)
        self.assertEqual(set(produced), set(pa.REFUSAL_REASONS))

    def test_unregistered_reason_cannot_be_raised(self):
        with self.assertRaises(ValueError):
            pa.PairedInputError("made_up_reason", "x")


if __name__ == "__main__":
    unittest.main()
