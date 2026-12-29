import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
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
import test_public_harness_kv_cache as cache_tests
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

    def setup_from(self, folder):
        """The setup of a run. In real use it comes from the request, before the run. test_a_request_gives_the_setup_of_its_run ties the two."""
        return planned._setup(lane._load((folder[0] if isinstance(folder, list) else folder) / "report.json")["identity"])

    def draft(self, base, sides, panel=PANEL, metric="correct", margin=.05, spread=.05, **more):
        return planned.draft(panel, metric, "a", {"a": self.setup_from(base), **{name: self.setup_from(folder) for name, folder in sides.items()}}, margin, spread, made_unix=MADE, **more)

    def invented(self, panel, metric, **more):
        """A plan for any panel. No run is needed for it."""
        base = self.run_of("for a plan")
        setup = {**self.setup_from(base), "panel_id": panel, "panel_sha256": lane._digest(lane.load_panel(panel))}
        if more.get("seeds"):
            setup = {**setup, "protocol": "reference_v1", "sampler": {"settings": {"temperature": 1.0}}}
        return planned.draft(panel, metric, "a", {"a": setup, "b": {**setup, "model": {"label": "b", "sha256": "b" * 64}}}, .05, .05, made_unix=MADE, **more)

    def test_a_list_of_setups_with_a_missing_run_and_a_withheld_one(self):
        base = self.run_of("base", range(300, 350))
        sides = {"same": self.run_of("same", range(300, 350), model="b"), "worse": self.run_of("worse", range(250, 350), model="c"), "absent": None,
                 "cut": self.run_of("cut", range(300, 350), model="d", items=[CUT] * 60)}
        made = self.draft(base, {**sides, "absent": self.run_of("planned only", model="e")})
        found = planned.decide(made, base, sides)
        self.assertEqual({name: answer["answer"] for name, answer in found["candidates"].items()},
                         {"same": plans.NO_DAMAGE, "worse": plans.DAMAGE, "absent": plans.UNRESOLVED, "cut": plans.UNRESOLVED})
        self.assertEqual((found["method"], found["publishable"], found["file"]["plan"]["questions"]["pool_size"]), ("pool_margin", False, 12_004))
        self.assertEqual((found["file_sha256"], "plan_sha256" in found, found["plan_came_first"][:9]), (planned.digest(made), False, "not shown"))
        self.assertIn("the whole pool: the questions of MMLU-Pro without the 28", found["answer_is_about"])
        self.assertEqual(found["candidates"]["absent"]["withheld_because"], ["there is no finished run"])
        self.assertTrue(any("cut" in reason or "limit" in reason for reason in found["candidates"]["cut"]["withheld_because"]), found["candidates"]["cut"])
        self.assertEqual(found["candidates"]["worse"]["compared_alone_today"]["verdict"], plans.DAMAGE)
        # Four planned setups: the correction is by four in the first step, although only two have a result.
        same = found["candidates"]["same"]
        self.assertAlmostEqual(same["p_values_with_holm"][plans.NO_DAMAGE], 4 * same["p_values"][plans.NO_DAMAGE])

    def test_an_answer_that_depends_on_cut_off_replies_shows_it(self):
        base = self.run_of("base", range(100, 350))
        other = self.run_of("other", range(100, 350), model="b", items=[CUT] * 12)
        answer = planned.decide(self.draft(base, {"b": other}), base, {"b": other})["candidates"]["b"]
        self.assertEqual(answer["withheld_because"], [])
        self.assertEqual(answer["with_cut_off_replies"], {"as_graded": plans.NO_DAMAGE, "cut_off_counted_as_lost": plans.UNRESOLVED, "cut_off_counted_as_won": plans.NO_DAMAGE})

    def test_a_document_reply_that_could_not_be_read_is_treated_like_one_that_was_cut_off(self):
        self.run_at = lambda name, items=(), **more: documents.LoadCheckTests.run_at(self, name, 1, items=list(items), attempts=[{"started_unix": self.started + len(name), "wall_seconds": 600.0}], **more)
        base, other = self.run_at("base"), self.run_at("other", [{"answer_read": False}] * 4, model="b")
        made = self.draft(base, {"b": other}, panel="longbench-v2-docs-88-v1", metric="accuracy", margin=.1, pool=False)
        answer = planned.decide(made, base, {"b": other})["candidates"]["b"]
        self.assertEqual(answer["withheld_because"], [])
        self.assertEqual(answer["with_cut_off_replies"], {"as_graded": plans.NO_DAMAGE, "cut_off_counted_as_lost": plans.UNRESOLVED, "cut_off_counted_as_won": plans.NO_DAMAGE})

    def test_a_name_is_tied_to_its_setup(self):
        """WD-244: with names alone, exchanging two folders exchanged the answers under one plan digest."""
        base, good, bad = self.run_of("base", range(300, 350)), self.run_of("good", range(300, 350), model="b"), self.run_of("bad", range(100, 350), model="c")
        made = self.draft(base, {"q4": good, "q3": bad})
        found = planned.decide(made, base, {"q4": good, "q3": bad})["candidates"]
        self.assertEqual((found["q4"]["answer"], found["q3"]["answer"]), (plans.NO_DAMAGE, plans.DAMAGE))
        for comparator, sides, why in ((base, {"q4": bad, "q3": good}, "given as q4 is not the setup planned .* differs in: model"), (good, {"q4": base, "q3": bad}, "given as a is not the setup planned"),
                                       (base, {"q4": good, "q3": None, "q5": bad}, "for no other")):
            with self.subTest(why), self.assertRaisesRegex(plans.PlanError, why):
                planned.decide(made, comparator, sides)
        # The same file under other settings, limits, code or label is another setup.
        for change, where in (({"limit": 2048}, "generation, limits"), ({"identity": {"runner": {"v": 2}}}, "runner"), ({"identity": {"server": {"context_tokens": 4096}}, "server": {"context_tokens_per_slot": 4096}}, "server"),
                              ({"identity": {"harness": {"lock_sha256": "x"}}}, "harness"), ({"identity": {"model": {"label": "other", "sha256": "b" * 64}}}, "model")):
            with self.subTest(where), self.assertRaisesRegex(plans.PlanError, "differs in: %s$" % where):
                planned.decide(made, base, {"q4": self.run_of("changed", range(300, 350), model="b", **change), "q3": bad})
        # The port is chosen when the server starts.
        moved = self.run_of("moved", range(300, 350), model="b", identity={"port": 9})
        self.assertEqual(planned.decide(made, base, {"q4": moved, "q3": bad})["candidates"]["q4"]["answer"], plans.NO_DAMAGE)

    def test_one_setup_cannot_have_two_names(self):
        base, other, third = self.run_of("base"), self.run_of("other", model="b"), self.run_of("third", model="c")
        renamed = self.run_of("renamed", identity={"model": {"label": "new name", "sha256": "b" * 64}})
        for sides, why in (({"b": other, "c": renamed}, "b and c are the same setup"), ({"b": base}, "a and b are the same setup")):
            with self.subTest(why), self.assertRaisesRegex(plans.PlanError, why):
                self.draft(base, sides)
        shutil.copytree(other, self.work / "copy")
        with self.assertRaisesRegex(plans.PlanError, "given as c is not the setup planned"):
            planned.decide(self.draft(base, {"b": other, "c": third}), base, {"b": other, "c": self.work / "copy"})
        # A plan for setups that differ in more than the model file is refused before anybody runs it.
        with self.assertRaisesRegex(plans.PlanError, "b cannot be compared with a: the runs also differ in: server"):
            self.draft(base, {"b": self.run_of("small", model="b", identity={"server": {"context_tokens": 4096}})})

    def test_the_digest_covers_the_whole_file(self):
        """WD-244: the digest that was shown covered neither the metric nor the time."""
        strict, loose = (self.invented("ifbench-30-v1", metric) for metric in ("prompt_level_strict", "prompt_level_loose"))
        self.assertEqual(plans.digest(strict["plan"]), plans.digest(loose["plan"]))
        self.assertNotEqual(planned.digest(strict), planned.digest(loose))
        base, other = self.run_of("base", model="a"), self.run_of("other", model="b")
        made = self.draft(base, {"b": other})
        renamed = json.loads(json.dumps(made).replace('"label": "b"', '"label": "c"'))
        for change in ({**made, "made_unix": MADE + 1}, renamed, self.draft(base, {"b": other}, margin=.06), self.draft(base, {"b": other}, pool=False)):
            self.assertNotEqual(planned.digest(change), planned.digest(made))
        recorded = planned.digest(json.loads(json.dumps(made)))
        self.assertEqual(planned.decide(made, base, {"b": other}, recorded)["plan_came_first"], "the recorded digest matches this file")
        with self.assertRaisesRegex(plans.PlanError, "not the plan file whose digest was recorded"):
            planned.decide({**made, "made_unix": MADE + 1}, base, {"b": other}, recorded)

    def test_kv_cache_types_may_be_what_differs(self):
        kinds = {name: {"mode": "managed", "kv_cache": {"k": name, "v": name}} for name in ("f16", "q8_0", "q4_0")}
        base = self.setup_from(self.run_of("base", identity={"server": kinds["f16"]}))
        setups = {"a": base, **{name: {**base, "server": kinds[name]} for name in ("q8_0", "q4_0")}}
        planned.draft(PANEL, "correct", "a", setups, .05, .05, made_unix=MADE)
        with self.assertRaisesRegex(plans.PlanError, "also differ in: limits"):
            planned.draft(PANEL, "correct", "a", {**setups, "q4_0": {**setups["q4_0"], "limits": {"x": 2}}}, .05, .05, made_unix=MADE)
        first, second = self.run_of("one"), self.run_of("two", model="b")
        with mock.patch.object(planned.pairs, "compare", wraps=planned.pairs.compare) as compared:
            planned.decide(self.draft(first, {"b": second}, margin=.04, alpha=.1), first, {"b": second})
        self.assertEqual((compared.call_args.args[2:], compared.call_args.kwargs), ((.04, .1), {"cache_types": True}))

    def test_what_each_panel_can_speak_for(self):
        for panel, metric, seeds, expected in (
                (PANEL, "correct", 1, ("random_sample", "question", "right_or_wrong", 12_004, 350, 350, 1, "pool_margin")),
                (PANEL, "correct", 3, ("random_sample", "group", "right_or_wrong", 36_012, 1_050, 350, 3, "unit_margin")),
                ("ifbench-30-v1", "prompt_level_strict", 1, ("random_sample", "question", "right_or_wrong", 300, 30, 30, 1, "pool_margin")),
                ("bbeh-mini-46-v1", "correct", 1, ("stratified_sample", "question", "right_or_wrong", 460, 46, 46, 1, "unit_margin")),
                ("super-gpqa-26-v1", "accuracy", 1, ("stratified_sample", "question", "right_or_wrong", 26_529, 26, 26, 1, "unit_margin"))):
            made = self.invented(panel, metric, **({"seeds": range(1, seeds + 1)} if seeds > 1 else {}))
            questions = made["plan"]["questions"]
            self.assertEqual((*(questions[field] for field in ("drawn", "unit", "grades", "pool_size", "count", "units", "largest_unit")), plans.method(made["plan"])), expected, panel)
        for panel, metric in (("longbench-v2-docs-88-v1", "accuracy"), ("scicode-59-v1", "subproblems"), ("bfcl-multi-turn-40-v1", "correct"), ("mrcr-2needle-12-v1", "mrcr_score")):
            with self.subTest(panel), self.assertRaisesRegex(plans.PlanError, "only speak for its own questions"):
                self.invented(panel, metric)
            own = self.invented(panel, metric, pool=False)["plan"]
            self.assertEqual((own["questions"]["drawn"], plans.method(own)), ("fixed_set", "unit_margin"))
        steps = self.invented("scicode-59-v1", "subproblems", pool=False)["plan"]["questions"]
        self.assertEqual((steps["unit"], steps["units"], steps["largest_unit"], steps["count"]), ("group", 59, 15, sum(lane.load_panel("scicode-59-v1")["steps"])))
        self.assertEqual(self.invented("mrcr-2needle-12-v1", "mrcr_score", pool=False)["plan"]["questions"]["grades"], "fractions")

    def test_every_pool_is_the_one_its_panel_pins(self):
        """The sizes and the kind of draw are read from the pinned rule, and this ties the table to its words."""
        for panel, (how, left_out, _name) in planned.POOLS.items():
            rule = lane.load_panel(panel)["selection_rule"]
            self.assertIn("smallest" if left_out == 0 else "Without the 28 items of mmlu-pro-28-v1, the first 1,000 by sha256", rule)
            self.assertEqual(rule.startswith("In each of the "), how == "stratified_sample", panel)

    def test_three_seeds_count_as_one_question(self):
        base = [self.run_of("base%d" % seed, range(100, 350), seed=seed, **SEEDED) for seed in (1, 2, 3)]
        other = [self.run_of("other%d" % seed, range(98, 350), model="b", seed=seed, **SEEDED) for seed in (1, 2, 3)]
        made = self.draft(base, {"b": other}, seeds=(1, 2, 3))
        found = planned.decide(made, base, {"b": other})
        alone = planned.decide(self.draft(base, {"b": other}, pool=False), base[0], {"b": other[0]})
        with self.assertRaisesRegex(plans.PlanError, r"b was planned with the seeds \[1, 2, 3\], and the runs have \[1, 2\]"):
            planned.decide(made, base, {"b": other[:2]})
        fourth = [self.run_of("%s4" % name, model=model, seed=4, **SEEDED) for name, model in (("base", "a"), ("other", "b"))]
        with self.assertRaisesRegex(plans.PlanError, r"and the runs have \[1, 2, 4\]"):  # as many as planned, but one draw was exchanged on both sides
            planned.decide(made, [*base[:2], fourth[0]], {"b": [*other[:2], fourth[1]]})
        with self.assertRaisesRegex(plans.PlanError, "every one once"):
            self.draft(base, {"b": other}, seeds=(3, 3))
        # The same two questions lost in all three seeds say as much as in one, not three times as much.
        for name in (plans.NO_DAMAGE, plans.DAMAGE):
            self.assertAlmostEqual(found["candidates"]["b"]["p_values"][name], alone["candidates"]["b"]["p_values"][name], places=12)

    def test_what_it_refuses(self):
        base, other, third = self.run_of("base"), self.run_of("other", model="b"), self.run_of("third", model="c")
        made = self.draft(base, {"b": other, "c": third})
        self.assertEqual(planned.decide(made, base, {"b": other, "c": third})["candidates"]["b"]["answer"], plans.NO_DAMAGE)
        early = self.run_of("early", model="c", started=MADE)
        for sides, why in (({"b": other}, "for each planned candidate"), ({"b": other, "c": third, "d": early}, "for no other"), ({"b": other, "c": early}, "a run of c began before the plan was made"),
                           ({"b": other, "c": other}, "compared with itself"), ({"b": other, "c": [third, self.run_of("again", model="c")]}, "planned with the seeds")):
            with self.subTest(why), self.assertRaisesRegex((plans.PlanError, lane.HarnessError), why):
                planned.decide(made, base, sides)
        with self.assertRaisesRegex(plans.PlanError, "a run of a began before the plan was made"):
            planned.decide(made, self.run_of("old base", started=5), {"b": other, "c": third})
        questions, setups = made["plan"]["questions"], made["setups"]
        for change in ({"drawn": "stratified_sample"}, {"pool_size": 900_000}, {"count": 351, "units": 351}, {"from": "all questions there are"}, {"units_sha256": "0" * 64}):
            with self.subTest(change), self.assertRaisesRegex(plans.PlanError, "other questions than the pinned panel"):
                planned.check({**made, "plan": {**made["plan"], "questions": {**questions, **change}}})
        for change in ({"file_version": "v0"}, {"made_unix": True}, {"made_unix": 1.5}, {"metric": "speed"}, {"panel_id": None}, {"panel_sha256": "0" * 64}, {"seeds": 1}, {"seeds": []}, {"seeds": [1, 1]}, {"seeds": [0]},
                       {"seeds": [True]}, {"seeds": [2]}, {"seeds": [1, 2]}, {"setups": {}}, {"setups": {"a": setups["a"], "b": setups["b"]}}, {"setups": {**setups, "c": None}}, {"setups": {**setups, "c": {**setups["c"], "port": 1}}},
                       {"setups": {**setups, "c": {**setups["c"], "server": {"mode": "attach"}}}}, {"setups": {**setups, "c": {**setups["c"], "model": {"label": "c"}}}}, {"setups": {**setups, "c": {**setups["c"], "panel_id": "mmlu-pro-28-v1"}}}):
            with self.subTest(change), self.assertRaises(plans.PlanError):
                planned.check({**made, **change})
        # The same fault in every setup, so that no setup differs from another in it.
        for change, why in (({"server": {"mode": "attach"}}, "not a setup that a run request gives"), ({"panel_id": "mmlu-pro-28-v1"}, "another panel than the plan"), ({"panel_sha256": "0" * 64}, "another panel than the plan")):
            with self.subTest(why), self.assertRaisesRegex(plans.PlanError, why):
                planned.check({**made, "setups": {name: {**setup, **change} for name, setup in setups.items()}})
        with self.assertRaisesRegex(plans.PlanError, "is not the panel that was planned"):
            planned.check({**made, "panel_sha256": "0" * 64, "setups": {name: {**setup, "panel_sha256": "0" * 64} for name, setup in setups.items()}})

    def test_a_document_request_is_checked_and_its_load_is_part_of_the_setup(self):
        request = {"request_version": lane.REQUEST_VERSION, "panel": "longbench-v2-docs-88-v1", "protocol": "paired_v1", "model": {"label": "m", "path": "/none/m.gguf", "sha256": "a" * 64},
                   "server": {"mode": "managed", "binary": str(self.work / "llama-server"), "binary_sha256": "b" * 64, "context_tokens": 131_072, "gpu_layers": 99},
                   "limits": {name: low for name, (low, _high) in lane.LIMITS.items()}}
        with mock.patch.object(lane, "_verified", return_value={"name": "inspect"}):
            setup = planned.setup_of(request, self.work)
            self.assertEqual((setup["concurrency"], setup["prompt_cache"], setup["panel_id"], "port" in setup), (1, False, request["panel"], False))
            self.assertNotEqual(planned.setup_of({**request, "concurrency": 4}, self.work), setup)
            with self.assertRaisesRegex(plans.PlanError, "needs server.context_tokens of at least"):
                planned.setup_of({**request, "server": {**request["server"], "context_tokens": 4096}}, self.work)

    def test_the_command(self):
        def say(*words):
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as errors:
                code = command.main([str(word) for word in words])
            return code, out.getvalue(), errors.getvalue()
        plan, answer = self.work / "plan.json", self.work / "answer.json"
        setups = {name: self.setup_from(self.run_of("setup of " + name, model=name)) for name in "abc"}
        for name in setups:
            (self.work / (name + ".json")).write_text(json.dumps({"asked": name}))
        one = lambda name: "%s=%s" % (name, self.work / (name + ".json"))  # noqa: E731
        words = ("plan", "--panel", PANEL, "--metric", "correct", "--comparator", one("a"), "--candidate", one("b"), "--candidate", one("c"), "--margin", ".05", "--expected-spread", ".08", "--these-questions-only", "--output", plan)
        patched = mock.patch.object(planned, "setup_of", side_effect=lambda request, cache: setups[request["asked"]])
        patched.start()
        self.addCleanup(patched.stop)
        code, out, errors = say(*words)
        self.assertEqual((code, errors), (0, ""))
        recorded = planned.digest(json.loads(plan.read_text()))
        self.assertIn("Digest of this file: %s\n" % recorded, out)
        self.assertIn("exactly these questions, and no others", out)
        self.assertRegex(out, r"An example, not a promise: .* in about \d+% of cases .* down to never")
        self.assertNotIn("at least", out)
        # The example knows neither partial grades nor groups, so nothing is said about their chance.
        for panel, metric in (("mrcr-2needle-12-v1", "mrcr_score"), ("scicode-59-v1", "subproblems")):
            there = {name: {**setup, "panel_id": panel, "panel_sha256": lane._digest(lane.load_panel(panel))} for name, setup in setups.items()}
            with mock.patch.object(planned, "setup_of", side_effect=lambda request, cache, there=there: there[request["asked"]]):
                code, out, errors = say("plan", "--panel", panel, "--metric", metric, *words[5:-1], self.work / (panel + ".json"))
            self.assertEqual((code, errors), (0, ""))
            self.assertIn("Method: unit_margin", out)
            self.assertNotIn("%", out)
        self.assertEqual(say(*words)[0], 2)  # never overwritten
        started = json.loads(plan.read_text())["made_unix"]
        base, other = self.run_of("base", started=started + 10), self.run_of("other", range(3), model="b", started=started + 1000)
        code, out, errors = say("decide", "--plan", plan, "--comparator", base, "--candidate", "b=%s" % other, "--candidate", "c=", "--recorded-sha256", recorded, "--output", answer)
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("c: unresolved  (there is no finished run)", out)
        self.assertIn("That it came first: the recorded digest matches", out)
        self.assertEqual(json.loads(answer.read_text())["candidates"]["b"]["answer"], plans.NO_DAMAGE)
        code, _, errors = say("decide", "--plan", plan, "--comparator", base, "--candidate", "b=%s" % other, "--output", self.work / "no.json")
        self.assertEqual((code, (self.work / "no.json").exists()), (2, False))
        self.assertIn("Refused: give the runs, or none, for each planned candidate", errors)
        self.assertIn("a name of its own", say(*[one("b") if word == one("c") else word for word in words[:-1]], self.work / "twice.json")[2])


class RequestTests(cache_tests.Lane, unittest.TestCase):
    def test_a_request_gives_the_setup_of_its_run(self):
        """Through the lane itself with its stand-in server and harness: planned before, run after."""
        request = self.request("q8_0", "q4_0")
        before = json.loads(json.dumps(planned.setup_of(request, self.work / "cache")))
        report = self.run_lane("out", request)
        self.assertEqual((report["state"], planned._setup(report["identity"])), ("complete", before))
        self.assertNotIn(str(self.work), json.dumps(before))
        self.assertNotEqual(planned.setup_of(self.request("q8_0"), self.work / "cache"), before)
        self.assertNotEqual(planned.setup_of(self.request("q8_0", "q4_0", model="other"), self.work / "cache"), before)
        attached = {**request, "server": {"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}, "model": {"label": "m"}}
        with self.assertRaisesRegex(plans.PlanError, "servers that Runner starts"):
            planned.setup_of(attached, self.work / "cache")
        container = {**request, "server": {"mode": "managed_vllm", "cards": [0], "format": "bfloat16", "context_tokens": 4096, "max_sessions": 2, "memory_share": 0.9, "prefix_caching": False},
                     "model": {"label": "m", "repository": "org/m", "revision": "a" * 40, "folder": str(self.work), "files": {"config.json": "0" * 64, "model.safetensors": "1" * 64}}}
        with self.assertRaisesRegex(plans.PlanError, "vLLM container cannot be planned yet"):
            planned.setup_of(container, self.work / "cache")


if __name__ == "__main__":
    unittest.main()
