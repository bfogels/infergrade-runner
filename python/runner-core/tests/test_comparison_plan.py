import copy
import functools
import math
import unittest
from unittest import mock

from infergrade import comparison_plan as plans
from infergrade import exact_margin, unit_margin


def plan(names=("a", "b"), claim=plans.NO_DAMAGE, margin=.05, alpha=.05, spread=.1, **questions):
    count = questions.get("count", 100)
    asked = {"drawn": "random_sample", "unit": "question", "grades": "right_or_wrong", "from": "an invented pool", "pool_size": None, "count": count,
             "units": count, "largest_unit": 1, **questions}
    return {"plan_version": plans.PLAN_VERSION, "comparator": "q8", "candidates": list(names), "claim": claim, "margin": margin, "alpha": alpha, "expected_spread": spread, "questions": asked}


def changes(won, lost, count):
    values = [1] * won + [-1] * lost + [0] * (count - won - lost)
    return {"q%d" % place: [value] for place, value in enumerate(values)}


def chances(count, gain, loss):
    """All results of `count` questions drawn at random, with their exact chances."""
    return {(won, lost): math.comb(count, won) * math.comb(count - won, lost) * gain ** won * loss ** lost * (1 - gain - loss) ** (count - won - lost)
            for won in range(count + 1) for lost in range(count + 1 - won)}


class ComparisonPlanTests(unittest.TestCase):
    def test_how_the_questions_were_chosen_decides_the_test_and_what_the_answer_is_about(self):
        for questions, method, about in (
                ({}, "exact_margin", "the pool"),
                ({"pool_size": 1000}, "exact_margin", "the pool"),
                ({"pool_size": 999}, "unit_margin", "the pool"),  # nearly a tenth of the pool, and at the limit it would be a fixed set
                ({"grades": "fractions"}, "unit_margin", "the pool"),
                ({"unit": "group", "units": 50, "largest_unit": 2}, "unit_margin", "the pool"),
                ({"drawn": "stratified_sample", "pool_size": 10_000}, "unit_margin", "the pools these questions were drawn from, each weighted"),
                ({"drawn": "fixed_set", "pool_size": 100}, "unit_margin", "exactly these questions, and no others")):
            with self.subTest(questions):
                one = plan(("a",), **questions)
                rows = {"d%d" % n: [0, 0] for n in range(50)} if questions.get("unit") == "group" else changes(0, 0, 100)
                found = plans.decide(one, {"a": rows})
                self.assertEqual((found["method"], plans.method(one)), (method, method))
                self.assertTrue(found["answer_is_about"].startswith(about), found["answer_is_about"])
                self.assertIn("groups are independent" if questions.get("unit") == "group" else "questions are independent", found["answer_is_about"])

    def test_the_p_values_are_those_of_the_method(self):
        found = plans.decide(plan(("a",), count=350), {"a": changes(6, 5, 350)})["candidates"]["a"]
        self.assertEqual(found["p_values"][plans.NO_DAMAGE], exact_margin.p_above(6, 5, 350, -.05))
        self.assertEqual((found["answer"], found["p_values"][plans.DAMAGE]), (plans.NO_DAMAGE, 1.0))
        fixed = plan(("a",), claim=plans.EQUIVALENT, count=350, drawn="fixed_set", pool_size=350)
        found = plans.decide(fixed, {"a": changes(6, 5, 350)})["candidates"]["a"]
        direct = unit_margin.p_values([(1, 1)] * 6 + [(-1, 1)] * 5 + [(0, 1)] * 339, .05, .1)
        self.assertEqual(found["p_values"], {plans.EQUIVALENT: max(direct[plans.NO_DAMAGE], direct["no_gain_beyond_margin"]), plans.DAMAGE: direct[plans.DAMAGE]})
        self.assertEqual(found["answer"], plans.EQUIVALENT)
        lost = plans.decide(fixed, {"a": changes(0, 60, 350)})["candidates"]["a"]
        self.assertEqual(lost["answer"], plans.DAMAGE)

    def test_a_result_that_is_missing_still_counts_and_a_long_list_asks_for_more(self):
        good = changes(6, 9, 350)
        alone = plans.decide(plan(("a",), count=350), {"a": good})["candidates"]["a"]
        self.assertEqual(alone["answer"], plans.NO_DAMAGE)
        self.assertGreater(alone["p_values"][plans.NO_DAMAGE], .025 / 100)
        names = ["a", *("other %d" % n for n in range(99))]
        found = plans.decide(plan(names, count=350), {name: good if name == "a" else None for name in names})["candidates"]
        self.assertEqual((found["a"]["answer"], found["a"]["if_it_were_the_only_setup"], found["a"]["has_result"]), (plans.UNRESOLVED, plans.NO_DAMAGE, True))
        self.assertAlmostEqual(found["a"]["p_values_with_holm"][plans.NO_DAMAGE], 100 * found["a"]["p_values"][plans.NO_DAMAGE])
        self.assertEqual((found["other 1"]["answer"], found["other 1"]["has_result"]), (plans.UNRESOLVED, False))

    def test_holm_step_by_step(self):
        """Hand-made p-values: 0.004 times 3 passes, then 0.012 times 2 passes, then 0.03 fails at 0.025. Without the steps the second would fail."""
        given = {"a": .012, "b": .03, "c": .004}
        with mock.patch.object(plans, "_p_values", side_effect=[{plans.NO_DAMAGE: p, plans.DAMAGE: 1.0} for p in given.values()]):
            found = plans.decide(plan(tuple(given)), {name: changes(0, 0, 100) for name in given})["candidates"]
        self.assertEqual({name: answer["answer"] for name, answer in found.items()}, {"a": plans.NO_DAMAGE, "b": plans.UNRESOLVED, "c": plans.NO_DAMAGE})
        for name, corrected in (("a", .024), ("b", .03), ("c", .012)):
            self.assertAlmostEqual(found[name]["p_values_with_holm"][plans.NO_DAMAGE], corrected)

    def test_the_whole_list_is_wrong_at_most_as_often_as_promised(self):
        """Every pair of results of two independent setups with the exact chances, through the function itself. Each single answer at its own level breaks the promise."""
        count, wrong = 14, {"list": 0.0, "single": 0.0}
        two, cached = plan(margin=.2, alpha=.2, count=count), functools.lru_cache(None)(exact_margin.checked_verdict)
        at_margin = chances(count, .2, .4)
        with mock.patch.object(exact_margin, "checked_verdict", cached):
            for one, chance in at_margin.items():
                for other, also in at_margin.items():
                    if chance * also < 1e-9:
                        wrong["list"] += chance * also  # counted as wrong
                        continue
                    found = plans.decide(two, {"a": changes(*one, count), "b": changes(*other, count)})["candidates"].values()
                    wrong["list"] += chance * also * any(answer["answer"] == plans.NO_DAMAGE for answer in found)
                    wrong["single"] += chance * also * any(answer["if_it_were_the_only_setup"] == plans.NO_DAMAGE for answer in found)
        self.assertLessEqual(wrong["list"], .1)
        self.assertGreater(wrong["single"], .1)

    def test_the_plan_is_part_of_the_answer(self):
        one = plan(("a",))
        found = plans.decide(one, {"a": changes(0, 0, 100)})
        self.assertEqual((found["plan"], found["plan_sha256"], found["experimental"]), (one, plans.digest(one), True))
        self.assertEqual(found["wrong_at_most"], {"any_answer_in_the_list": .05, "any_wrong_claim": .025, "any_wrong_damage": .025})
        for change in ({"margin": .06}, {"candidates": ["b"]}, {"expected_spread": .2}, {"claim": plans.EQUIVALENT}):
            self.assertNotEqual(plans.digest({**one, **change}), plans.digest(one))
        self.assertEqual(plans.digest(dict(reversed(list(one.items())))), plans.digest(one))

    def test_results_that_do_not_fit_the_plan(self):
        two, good = plan(), changes(1, 2, 100)
        for results, why in (
                ({"a": good}, "for each planned candidate"),
                ({"a": good, "b": good, "c": good}, "for no other"),
                ({"a": good, "b": changes(0, 0, 101)}, "not what was planned"),  # a panel that was extended
                ({"a": good, "b": {**changes(1, 2, 99), "another question": [0]}}, "not all asked the same"),
                ({"a": good, "b": {**good, "q5": [.5]}}, "right or wrong answers cannot give"),
                ({"a": good, "b": {**good, "q5": [True]}}, "not a number"),
                ({"a": good, "b": {**good, "q5": [math.nan]}}, "not a number"),
                ({"a": good, "b": {**good, "q5": [2]}}, "not a number"),
                ({"a": good, "b": {**good, "q5": []}}, "not what was planned"),
                ({"a": good, "b": {**changes(1, 2, 99), "q5": [0, 0]}}, "not what was planned"),
                ({"a": good, "b": {}}, "not what was planned")):
            with self.subTest(why), self.assertRaisesRegex(plans.PlanError, why):
                plans.decide(two, results)

    def test_plans_that_are_not_complete(self):
        fine = plan()
        plans.check_plan(fine)
        for path, value in ((("plan_version",), "v0"), (("candidates",), []), (("candidates",), ["a", "a"]), (("candidates",), ["a", "q8"]), (("candidates",), ["a", " b"]), (("candidates",), "ab"),
                            (("comparator",), ""), (("claim",), plans.DAMAGE), (("margin",), 0), (("margin",), .3), (("margin",), math.nan), (("margin",), True), (("alpha",), .3),
                            (("expected_spread",), 0), (("expected_spread",), 1.5), (("questions",), {}), (("questions", "drawn"), "some"), (("questions", "unit"), "document"),
                            (("questions", "grades"), "stars"), (("questions", "from"), ""), (("questions", "count"), 0), (("questions", "count"), 100.0), (("questions", "units"), 99),
                            (("questions", "units"), 101), (("questions", "largest_unit"), 2), (("questions", "pool_size"), 99), (("questions", "pool_size"), True), (("questions", "pool_size"), "many")):
            broken = copy.deepcopy(fine)
            (broken if len(path) == 1 else broken[path[0]])[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(plans.PlanError):
                plans.check_plan(broken)
        for broken in (None, [], {**fine, "note": "x"}, {name: fine[name] for name in list(fine)[1:]}, plan(drawn="fixed_set"), plan(drawn="fixed_set", pool_size=200),
                       plan(unit="group", units=50, largest_unit=1), plan(unit="group", units=50, largest_unit=60),
                       plan([str(n) for n in range(100)], alpha=.02)):
            with self.subTest(broken), self.assertRaises(plans.PlanError):
                plans.digest(broken)
        plans.check_plan(plan([str(n) for n in range(100)], alpha=.02, drawn="fixed_set", pool_size=100))


if __name__ == "__main__":
    unittest.main()
