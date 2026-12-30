import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import functools
import math
import unittest
from unittest import mock

from infergrade import comparison_plan as plans
from infergrade import pool_margin, unit_margin


def plan(names=("a", "b"), claim=plans.NO_DAMAGE, margin=.05, alpha=.05, spread=.1, **questions):
    count = questions.get("count", 100)
    asked = {"drawn": "random_sample", "unit": "question", "grades": "right_or_wrong", "from": "an invented pool", "pool_size": count if questions.get("drawn") == "fixed_set" else 12_000,
             "count": count, "units": count, "largest_unit": 1, **questions}
    asked.setdefault("units_sha256", plans.units_digest({"q%d" % n: asked["largest_unit"] for n in range(asked["units"])} if type(asked["units"]) is int else {}))
    return {"plan_version": plans.PLAN_VERSION, "comparator": "q8", "candidates": list(names), "claim": claim, "margin": margin, "alpha": alpha, "expected_spread": spread, "questions": asked}


def changes(won, lost, count):
    values = [1] * won + [-1] * lost + [0] * (count - won - lost)
    return {"q%d" % place: [value] for place, value in enumerate(values)}


class ComparisonPlanTests(unittest.TestCase):
    def test_how_the_questions_were_chosen_decides_the_test_and_what_the_answer_is_about(self):
        for questions, method, about in (
                ({}, "pool_margin", "what these runs would have shown on the whole pool: an invented pool"),
                ({"pool_size": 100}, "pool_margin", "what these runs would have shown on the whole pool"),  # the panel is the pool
                ({"grades": "fractions"}, "unit_margin", "what these runs would have shown on the whole pool"),
                ({"unit": "group", "units": 50, "largest_unit": 2}, "unit_margin", "what these runs would have shown on the whole pool"),
                ({"drawn": "stratified_sample"}, "unit_margin", "what these runs would have shown on the whole pool, each weighted"),
                ({"drawn": "fixed_set", "unit": "group", "units": 50, "largest_unit": 2}, "unit_margin", "exactly these questions, and no others"),
                ({"drawn": "fixed_set"}, "unit_margin", "exactly these questions, and no others")):
            with self.subTest(questions):
                one, grouped = plan(("a",), **questions), questions.get("unit") == "group"
                found = plans.decide(one, {"a": {"q%d" % n: [0, 0] for n in range(50)} if grouped else changes(0, 0, 100)})
                self.assertEqual((found["method"], plans.method(one)), (method, method))
                self.assertTrue(found["answer_is_about"].startswith(about), found["answer_is_about"])
                needs = "groups are independent" if grouped else "questions are independent"
                self.assertIn(needs if questions.get("drawn") == "fixed_set" else "the draw had nothing to do with the answers", found["answer_is_about"])

    def test_the_p_values_are_those_of_the_method(self):
        found = plans.decide(plan(("a",), count=350), {"a": changes(6, 5, 350)})["candidates"]["a"]
        direct = pool_margin.p_values(6, 5, 350, 12_000, .05)
        self.assertEqual(found["p_values"], {name: direct[name] for name in (plans.NO_DAMAGE, plans.DAMAGE, plans.GAIN)})
        self.assertEqual((found["answer"], found["p_values"][plans.DAMAGE]), (plans.NO_DAMAGE, 1.0))
        fixed = plan(("a",), claim=plans.EQUIVALENT, count=350, drawn="fixed_set")
        found = plans.decide(fixed, {"a": changes(6, 5, 350)})["candidates"]["a"]
        direct = unit_margin.p_values([(1, 1)] * 6 + [(-1, 1)] * 5 + [(0, 1)] * 339, .05, .1)
        self.assertEqual(found["p_values"], {plans.EQUIVALENT: max(direct[plans.NO_DAMAGE], direct["no_gain_beyond_margin"]), plans.DAMAGE: direct[plans.DAMAGE], plans.GAIN: direct[plans.GAIN]})
        self.assertEqual(found["answer"], plans.EQUIVALENT)

    def test_a_gain_is_treated_like_a_loss(self):
        for drawn in ("fixed_set", "random_sample"):
            for claim in (plans.NO_DAMAGE, plans.EQUIVALENT):
                two = plan(claim=claim, count=350, drawn=drawn)
                for size in (30, 36, 45, 60):
                    lost, won = (plans.decide(two, {"a": changes(*sides, 350), "b": changes(4, 4, 350)})["candidates"] for sides in ((0, size), (size, 0)))
                    self.assertEqual((lost["a"]["p_values_with_holm"][plans.DAMAGE], lost["a"]["p_values_with_holm"][plans.GAIN]), (won["a"]["p_values_with_holm"][plans.GAIN], won["a"]["p_values_with_holm"][plans.DAMAGE]))
                    self.assertEqual(lost["a"]["answer"] == plans.DAMAGE, won["a"]["answer"] == plans.GAIN)
                self.assertEqual((lost["a"]["answer"], won["a"]["answer"]), (plans.DAMAGE, plans.GAIN))
        for size in range(28, 46):  # with one setup, the answer "without the correction" is the answer
            alone = plans.decide(plan(("a",), count=350), {"a": changes(1, size, 350)})["candidates"]["a"]
            self.assertEqual(alone["answer"], alone["if_it_were_the_only_setup"], size)
        # Two setups with two statements each make a family of four.
        p = won["a"]["p_values"][plans.GAIN]
        self.assertAlmostEqual(won["a"]["p_values_with_holm"][plans.GAIN], 4 * p)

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
        with mock.patch.object(plans, "_p_values", side_effect=[{plans.NO_DAMAGE: p, plans.DAMAGE: 1.0, plans.GAIN: 1.0} for p in given.values()]):
            found = plans.decide(plan(tuple(given)), {name: changes(0, 0, 100) for name in given})["candidates"]
        self.assertEqual({name: answer["answer"] for name, answer in found.items()}, {"a": plans.NO_DAMAGE, "b": plans.UNRESOLVED, "c": plans.NO_DAMAGE})
        for name, corrected in (("a", .024), ("b", .03), ("c", .012)):
            self.assertAlmostEqual(found[name]["p_values_with_holm"][plans.NO_DAMAGE], corrected)

    def test_the_whole_list_is_wrong_at_most_as_often_as_promised(self):
        """Every pair of results of two independent setups with the exact chances, through the function itself. Each single answer at its own level breaks the promise."""
        count, pool = 14, 40
        for truth, wrongly in (((8, 16), (plans.NO_DAMAGE, plans.GAIN)), ((16, 8), (plans.GAIN, plans.DAMAGE))):  # a loss, and a gain, of exactly the margin over the whole pool
            wrong, two, cached = {"list": 0.0, "single": 0.0}, plan(margin=.2, alpha=.2, count=count, pool_size=pool), functools.lru_cache(None)(pool_margin.p_values)
            drawn = {(won, lost): math.comb(truth[0], won) * math.comb(truth[1], lost) * math.comb(pool - sum(truth), count - won - lost) / math.comb(pool, count)
                     for won in range(min(count, truth[0]) + 1) for lost in range(min(count - won, truth[1]) + 1)}
            self.assertAlmostEqual(sum(drawn.values()), 1)
            with mock.patch.object(pool_margin, "p_values", cached):
                for one, chance in drawn.items():
                    for other, also in drawn.items():
                        if chance * also < 1e-9:
                            wrong["list"] += chance * also  # counted as wrong
                            continue
                        found = plans.decide(two, {"a": changes(*one, count), "b": changes(*other, count)})["candidates"].values()
                        wrong["list"] += chance * also * any(answer["answer"] in wrongly for answer in found)
                        wrong["single"] += chance * also * any(min(answer["p_values"][name] for name in wrongly if name in answer["p_values"]) <= .1 for answer in found)
            self.assertLessEqual(wrong["list"], .1)
            self.assertGreater(wrong["single"], .1, truth)

    def test_the_plan_is_part_of_the_answer(self):
        one = plan(("a",))
        found = plans.decide(one, {"a": changes(0, 0, 100)})
        self.assertEqual((found["plan"], found["plan_sha256"], found["experimental"]), (one, plans.digest(one), True))
        self.assertEqual(found["wrong_at_most"], {"any_answer_in_the_list": .05, "any_wrong_claim": .025, "any_wrong_damage_or_gain": .025})
        for change in ({"margin": .06}, {"candidates": ["b"]}, {"expected_spread": .2}, {"claim": plans.EQUIVALENT}):
            self.assertNotEqual(plans.digest({**one, **change}), plans.digest(one))
        self.assertEqual(plans.digest(dict(reversed(list(one.items())))), plans.digest(one))

    def test_results_that_do_not_fit_the_plan(self):
        two, good = plan(), changes(1, 2, 100)
        for results, why in (
                ({"a": good}, "for each planned candidate"),
                ({"a": good, "b": good, "c": good}, "for no other"),
                ({"a": good, "b": changes(0, 0, 101)}, "not what was planned"),  # a panel that was extended
                ({"a": good, "b": {**changes(1, 2, 99), "another question": [0]}}, "b was asked other questions than planned"),
                ({"a": {"p%d" % n: [0] for n in range(100)}, "b": None}, "a was asked other questions than planned"),  # as many, but others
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
                            (("questions", "units"), 101), (("questions", "largest_unit"), 2), (("questions", "pool_size"), 99), (("questions", "pool_size"), None), (("questions", "pool_size"), True), (("questions", "units_sha256"), "f" * 63), (("questions", "units_sha256"), None), (("questions", "pool_size"), "many")):
            broken = copy.deepcopy(fine)
            (broken if len(path) == 1 else broken[path[0]])[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(plans.PlanError):
                plans.check_plan(broken)
        for broken in (None, [], {**fine, "note": "x"}, {name: fine[name] for name in list(fine)[1:]}, plan(drawn="fixed_set", pool_size=200),
                       plan(unit="group", units=50, largest_unit=1), plan(unit="group", units=50, largest_unit=60), plan(unit="group", units=60, largest_unit=2),
                       plan([str(n) for n in range(100)], alpha=.02)):
            with self.subTest(broken), self.assertRaises(plans.PlanError):
                plans.digest(broken)
        plans.check_plan(plan([str(n) for n in range(100)], alpha=.02, drawn="fixed_set"))
        plans.check_plan(plan([str(n) for n in range(49)], alpha=.02))  # damage and gain of 49 setups are 98 statements, and 98 times 0.0001 is below 0.01
        with self.assertRaisesRegex(plans.PlanError, "none could ever show damage or a gain"):
            plans.check_plan(plan([str(n) for n in range(50)], alpha=.02))
        self.assertNotEqual(plans.units_digest({"a": 1, "b": 2}), plans.units_digest({"a": 2, "b": 1}))
        self.assertEqual(plans.units_digest({"a": 1, "b": 2}), plans.units_digest({"b": 2, "a": 1}))
        plans.check_plan(plan(unit="group", units=60, largest_unit=2, drawn="fixed_set"))


if __name__ == "__main__":
    unittest.main()
