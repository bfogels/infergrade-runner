import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import test_public_harness_compare as fixtures
import test_public_harness_documents as documents
from infergrade import comparison_plan as plans
from infergrade import planned_runs as planned
from infergrade import public_harness as lane

_SPEC = importlib.util.spec_from_file_location("planned_comparison", Path(__file__).resolve().parents[3] / "scripts/planned_comparison.py")
command = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(command)
PANEL, MADE = "mmlu-pro-compare-350-v1", 1_000
CUT = {"finish_reason": "max_tokens", "hit_token_cap": True}
SEEDED = dict(temperature=1.0, identity={"protocol": "reference_v1"}, items=[{"reasoning_characters": 9}], thinking={"requested": "on"})


class PlannedRunsTests(unittest.TestCase):
    """Invented runs. Every question is right in the comparator, so a wrong one in a candidate is a loss."""
    made, seal = fixtures.CompareTests.made, fixtures.CompareTests.seal

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work, self.started = Path(temporary.name), 2_000

    def run_of(self, name, wrong=(), started=None, **more):
        self.started += 1_000
        return self.made(name, wrong, attempts=[{"started_unix": started or self.started, "wall_seconds": 600.0}], **more)

    def draft(self, *names, panel=PANEL, metric="correct", margin=.05, spread=.05, **more):
        return planned.draft(panel, metric, "a", names, margin, spread, made_unix=MADE, **more)

    def test_a_list_of_setups_with_a_missing_run_and_a_withheld_one(self):
        base = self.run_of("base", range(300, 350))
        sides = {"same": self.run_of("same", range(300, 350), model="b"), "worse": self.run_of("worse", range(250, 350), model="c"), "absent": None,
                 "cut": self.run_of("cut", range(300, 350), model="d", items=[CUT] * 60)}
        found = planned.decide(self.draft(*sides), base, sides)
        self.assertEqual({name: answer["answer"] for name, answer in found["candidates"].items()},
                         {"same": plans.NO_DAMAGE, "worse": plans.DAMAGE, "absent": plans.UNRESOLVED, "cut": plans.UNRESOLVED})
        self.assertEqual((found["method"], found["publishable"], found["plan"]["questions"]["pool_size"]), ("exact_margin", False, 12_004))
        self.assertIn("the pool these questions were drawn from: the questions of MMLU-Pro without the 28", found["answer_is_about"])
        self.assertEqual(found["candidates"]["absent"]["withheld_because"], ["there is no finished run"])
        self.assertTrue(any("cut" in reason or "limit" in reason for reason in found["candidates"]["cut"]["withheld_because"]), found["candidates"]["cut"])
        self.assertEqual(found["candidates"]["worse"]["compared_alone_today"]["verdict"], plans.DAMAGE)
        # Four planned setups: the correction is by four in the first step, although only two have a result.
        same = found["candidates"]["same"]
        self.assertAlmostEqual(same["p_values_with_holm"][plans.NO_DAMAGE], 4 * same["p_values"][plans.NO_DAMAGE])

    def test_an_answer_that_depends_on_cut_off_replies_shows_it(self):
        base = self.run_of("base", range(100, 350))
        other = self.run_of("other", range(100, 350), model="b", items=[CUT] * 12)
        answer = planned.decide(self.draft("b"), base, {"b": other})["candidates"]["b"]
        self.assertEqual(answer["withheld_because"], [])
        self.assertEqual(answer["with_cut_off_replies"], {"as_graded": plans.NO_DAMAGE, "cut_off_counted_as_lost": plans.UNRESOLVED, "cut_off_counted_as_won": plans.NO_DAMAGE})

    def test_a_document_reply_that_could_not_be_read_is_treated_like_one_that_was_cut_off(self):
        self.run_at = lambda name, items=(), **more: documents.LoadCheckTests.run_at(self, name, 1, items=list(items), attempts=[{"started_unix": self.started + len(name), "wall_seconds": 600.0}], **more)
        base, other = self.run_at("base"), self.run_at("other", [{"answer_read": False}] * 4, model="b")
        made = self.draft("b", panel="longbench-v2-docs-88-v1", metric="accuracy", margin=.1, pool=False)
        answer = planned.decide(made, base, {"b": other})["candidates"]["b"]
        self.assertEqual(answer["withheld_because"], [])
        self.assertEqual(answer["with_cut_off_replies"], {"as_graded": plans.NO_DAMAGE, "cut_off_counted_as_lost": plans.UNRESOLVED, "cut_off_counted_as_won": plans.NO_DAMAGE})

    def test_one_run_cannot_stand_for_two_setups_and_cache_types_may_differ(self):
        base, other = self.run_of("base"), self.run_of("other", model="b")
        shutil.copytree(other, self.work / "copy")
        with self.assertRaisesRegex(plans.PlanError, "one run was given for two candidates"):
            planned.decide(self.draft("b", "c"), base, {"b": other, "c": self.work / "copy"})
        with mock.patch.object(planned.pairs, "compare", wraps=planned.pairs.compare) as compared:
            planned.decide(self.draft("b", margin=.04, alpha=.1), base, {"b": other})
        self.assertEqual((compared.call_args.args[2:], compared.call_args.kwargs), ((.04, .1), {"cache_types": True}))

    def test_what_each_panel_can_speak_for(self):
        for panel, metric, seeds, expected in (
                (PANEL, "correct", 1, ("random_sample", "question", "right_or_wrong", 12_004, 350, 350, 1, "exact_margin")),
                (PANEL, "correct", 3, ("random_sample", "group", "right_or_wrong", 36_012, 1_050, 350, 3, "unit_margin")),
                ("ifbench-30-v1", "prompt_level_strict", 1, ("random_sample", "question", "right_or_wrong", 300, 30, 30, 1, "exact_margin")),
                ("bbeh-mini-46-v1", "correct", 1, ("stratified_sample", "question", "right_or_wrong", 460, 46, 46, 1, "unit_margin")),
                ("super-gpqa-26-v1", "accuracy", 1, ("stratified_sample", "question", "right_or_wrong", 26_529, 26, 26, 1, "unit_margin"))):
            made = self.draft("b", panel=panel, metric=metric, seeds=seeds)
            questions = made["plan"]["questions"]
            self.assertEqual((*(questions[field] for field in ("drawn", "unit", "grades", "pool_size", "count", "units", "largest_unit")), plans.method(made["plan"])), expected, panel)
        for panel, metric in (("longbench-v2-docs-88-v1", "accuracy"), ("scicode-59-v1", "subproblems"), ("bfcl-multi-turn-40-v1", "correct"), ("mrcr-2needle-12-v1", "mrcr_score")):
            with self.subTest(panel), self.assertRaisesRegex(plans.PlanError, "only speak for its own questions"):
                self.draft("b", panel=panel, metric=metric)
            own = self.draft("b", panel=panel, metric=metric, pool=False)["plan"]
            self.assertEqual((own["questions"]["drawn"], plans.method(own)), ("fixed_set", "unit_margin"))
        steps = self.draft("b", panel="scicode-59-v1", metric="subproblems", pool=False)["plan"]["questions"]
        self.assertEqual((steps["unit"], steps["units"], steps["largest_unit"], steps["count"]), ("group", 59, 15, sum(lane.load_panel("scicode-59-v1")["steps"])))
        self.assertEqual(self.draft("b", panel="mrcr-2needle-12-v1", metric="mrcr_score", pool=False)["plan"]["questions"]["grades"], "fractions")

    def test_every_pool_is_the_one_its_panel_pins(self):
        """The sizes and the kind of draw are read from the pinned rule, and this ties the table to its words."""
        for panel, (how, left_out, _name) in planned.POOLS.items():
            rule = lane.load_panel(panel)["selection_rule"]
            self.assertIn("smallest" if left_out == 0 else "Without the 28 items of mmlu-pro-28-v1, the first 1,000 by sha256", rule)
            self.assertEqual(rule.startswith("In each of the "), how == "stratified_sample", panel)

    def test_three_seeds_count_as_one_question(self):
        base = [self.run_of("base%d" % seed, range(100, 350), seed=seed, **SEEDED) for seed in (1, 2, 3)]
        other = [self.run_of("other%d" % seed, range(98, 350), model="b", seed=seed, **SEEDED) for seed in (1, 2, 3)]
        found = planned.decide(self.draft("b", seeds=3), base, {"b": other})
        alone = planned.decide(self.draft("b", pool=False), base[0], {"b": other[0]})
        # The same two questions lost in all three seeds say as much as in one, not three times as much.
        for name in (plans.NO_DAMAGE, plans.DAMAGE):
            self.assertAlmostEqual(found["candidates"]["b"]["p_values"][name], alone["candidates"]["b"]["p_values"][name], places=12)

    def test_what_it_refuses(self):
        base, other, third = self.run_of("base"), self.run_of("other", model="b"), self.run_of("third", model="c")
        early, small = self.run_of("early", model="d", started=MADE), self.run_of("small", model="e", panel="mmlu-pro-28-v1")
        made = self.draft("b", "c")
        self.assertEqual(planned.decide(made, base, {"b": other, "c": third})["candidates"]["b"]["answer"], plans.NO_DAMAGE)
        for sides, why in (({"b": other}, "for each planned candidate"), ({"b": other, "c": third, "d": early}, "for no other"), ({"b": other, "c": early}, "before the plan was made"),
                           ({"b": other, "c": small}, "another panel"), ({"b": other, "c": other}, "compared with itself"), ({"b": other, "c": [third, early]}, "1 runs for each setup")):
            with self.subTest(why), self.assertRaisesRegex((plans.PlanError, lane.HarnessError), why):
                planned.decide(made, base, sides)
        with self.assertRaisesRegex(plans.PlanError, "before the plan was made"):
            planned.decide(self.draft("b"), self.run_of("old base", started=5), {"b": other})
        questions = made["plan"]["questions"]
        for change in ({"drawn": "stratified_sample"}, {"pool_size": 1_000_000}, {"count": 351, "units": 351}, {"from": "all questions there are"}):
            with self.subTest(change), self.assertRaisesRegex(plans.PlanError, "other questions than the pinned panel"):
                planned.check({**made, "plan": {**made["plan"], "questions": {**questions, **change}}})
        for change in ({"file_version": "v0"}, {"made_unix": True}, {"made_unix": 1.5}, {"metric": "speed"}, {"seeds": 0}, {"panel_id": None}):
            with self.subTest(change), self.assertRaises(plans.PlanError):
                planned.check({**made, **change})

    def test_the_command(self):
        def say(*words):
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as errors:
                code = command.main([str(word) for word in words])
            return code, out.getvalue(), errors.getvalue()
        plan, answer = self.work / "plan.json", self.work / "answer.json"
        words = ("plan", "--panel", PANEL, "--metric", "correct", "--comparator", "a", "--candidate", "b", "--candidate", "c", "--margin", ".05", "--expected-spread", ".08", "--these-questions-only", "--output", plan)
        code, out, _ = say(*words)
        self.assertEqual(code, 0)
        self.assertIn("exactly these questions, and no others", out)
        self.assertRegex(out, r"with a chance of at least \d+%")
        self.assertEqual(say(*words)[0], 2)  # never overwritten
        started = json.loads(plan.read_text())["made_unix"]
        base, other = self.run_of("base", started=started + 10), self.run_of("other", range(3), model="b", started=started + 1000)
        code, out, errors = say("decide", "--plan", plan, "--comparator", base, "--candidate", "b=%s" % other, "--candidate", "c=", "--output", answer)
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("c: unresolved  (there is no finished run)", out)
        self.assertEqual(json.loads(answer.read_text())["candidates"]["b"]["answer"], plans.NO_DAMAGE)
        code, _, errors = say("decide", "--plan", plan, "--comparator", base, "--candidate", "b=%s" % other, "--output", self.work / "no.json")
        self.assertEqual((code, (self.work / "no.json").exists()), (2, False))
        self.assertIn("Refused: give the runs, or none, for each planned candidate", errors)


if __name__ == "__main__":
    unittest.main()
