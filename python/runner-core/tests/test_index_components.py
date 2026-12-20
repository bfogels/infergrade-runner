"""The draft index rules: thin evidence stays insufficient, nothing missing becomes zero, and no composite slips out."""
import contextlib
import copy
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

from infergrade import cli
from infergrade import index_components as index
from infergrade import index_confirmation as confirm
from infergrade import public_harness as lane

ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = importlib.util.spec_from_file_location("simulate_index_gates", ROOT / "scripts/simulate_index_gates.py")
simulation = importlib.util.module_from_spec(_SCRIPT)
_SCRIPT.loader.exec_module(simulation)
MODE = "reference_v1"
SHA = {letter: letter * 64 for letter in "abcdef"}


def sealed(spec, **changes):
    spec = {**copy.deepcopy(spec), **changes}
    spec["spec_sha256"] = index.spec_digest(spec)
    return spec


def part_of(spec, name):
    return next(part for part in spec["components"] if part["id"] == name)


def bits(count, right):
    assert right <= count
    return (1 << right) - 1


def made_run(model, benchmark="ifbench", panel="panel-ifbench", right=150, count=300, limit=16384, **more):
    """A run of an invented model. Models 0 to 3 are strong; every family has two models."""
    return index.Run(**{**dict(setup="m%d" % model, family="f%d" % (model // 2), checkpoint="c%d" % model, strong=model < 4, benchmark=benchmark, panel=panel,
                               items=tuple("%s:%d" % (panel, n) for n in range(count)), mode=MODE, limit=limit, passed=bits(count, right), started=(next(made_run.clock),)), **more})


made_run.clock = iter(range(1, 10 ** 9))


def field_of(spec, runs, pairs, refused=()):
    names = {run.setup: {"checkpoint": run.checkpoint, "family": run.family} for run in runs}
    return index.Field(spec, runs, index.check_decisions([["m%d" % one, "m%d" % two] for one, two in pairs], names), refused)


class SpecificationTests(unittest.TestCase):
    def setUp(self):
        self.spec = index.load_spec()

    def test_the_shipped_rules_are_a_draft_that_nobody_calls_frozen(self):
        self.assertEqual((self.spec["state"], self.spec["review"], self.spec["publishable"]), ("draft", None, False))
        self.assertTrue(all(question["recommendation"] and question["decision"] is None for question in self.spec["open_questions"]))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["index-components", "rules"]), 0)
        shown = json.loads(out.getvalue())
        self.assertEqual((shown["state"], shown["frozen"], shown["spec_sha256"]), ("draft", False, self.spec["spec_sha256"]))

    def test_planned_weights_and_diagnostics(self):
        weights = {part["id"]: part["weight_percent"] for part in self.spec["components"]}
        self.assertEqual({name for name, weight in weights.items() if not weight}, {"bfcl_multi_turn", "super_gpqa", "ifstruct"})
        self.assertEqual({weight for weight in weights.values() if weight}, {12.5})
        self.assertEqual(index.uncovered(self.spec), ["tool_use"])  # shown as a gap, not spread over the others

    def test_an_edit_needs_a_new_digest_and_a_number_needs_a_reason(self):
        changed = copy.deepcopy(self.spec)
        changed["rules"]["ranking_safety"]["wrong_share"]["value"] = 0.5
        with self.assertRaisesRegex(index.RuleError, "digest"):
            index.check_spec(changed)
        for edit in (lambda spec: spec["rules"]["margins"]["cross_model"].update(reason=""), lambda spec: part_of(spec, "super_gpqa").update(weight_percent=5),
                     lambda spec: part_of(spec, "ifbench").update(weight_percent=20), lambda spec: spec["rules"].pop("added_value")):
            changed = copy.deepcopy(self.spec)
            edit(changed)
            with self.assertRaises(index.RuleError):
                index.check_spec(sealed(changed))

    def test_calling_a_draft_reviewed_is_not_enough(self):
        with self.assertRaisesRegex(index.RuleError, "open points: one_number, tool_use_gap"):
            index.check_spec(sealed(self.spec, state="reviewed", review={"by": "owner"}))
        index.check_spec(simulation.reviewed_spec())

    def test_pinned_panels_are_the_named_benchmark_versions(self):
        for part in self.spec["components"]:
            for name in {*part["panels_seen_in_pilot"], *filter(None, [part["planned_panel"]["panel_id"]])}:
                panel = lane.load_panel(name)
                source = panel["dataset"].get("published_as") or "%s@%s" % (panel["dataset"]["repository"], panel["dataset"]["revision"])
                self.assertEqual((panel["benchmark"], source), (part["benchmark"], part["benchmark_version"]))
            if part["planned_panel"]["panel_id"]:
                self.assertEqual(len(lane.load_panel(part["planned_panel"]["panel_id"])["item_ids"]), part["planned_panel"]["items"])


class StatisticsTests(unittest.TestCase):
    def test_the_wrong_call_bound_is_exact(self):
        self.assertGreater(index.rate_bound(0, 28), 0.10)
        self.assertLess(index.rate_bound(0, 29), 0.10)  # the number the plan names
        self.assertEqual(index.rate_bound(3, 3), 1.0)
        for judged in (4, 29, 60):
            bounds = [index.rate_bound(wrong, judged) for wrong in range(judged + 1)]
            for rate in (0.02, 0.1, 0.3, 0.7):
                missed = sum(math.comb(judged, k) * rate ** k * (1 - rate) ** (judged - k) for k in range(judged + 1) if bounds[k] < rate)
                self.assertLessEqual(missed, 0.05)

    def test_the_added_interval_covers_as_often_as_it_says(self):
        """Three panels with different sizes, weights and flip rates. Expected misses: 5% of 1,500."""
        rng, missed = random.Random(7), [0, 0]
        panels = ((300, 0.06, 0.10, 1.0), (460, 0.02, 0.02, 0.5), (1000, 0.05, 0.03, 0.5))
        truth = sum(weight * (gain - loss) for _, gain, loss, weight in panels) / sum(panel[3] for panel in panels)
        counts = {panel: [] for panel in panels}
        for panel in panels:
            size, gain, loss, _ = panel
            for _ in range(1500):
                gains = _binomial(rng, size, gain)
                counts[panel].append((gains, _binomial(rng, size - gains, loss / (1 - gain))))
        known = {}
        for n in range(1500):
            parts = []
            for panel in panels:
                key = (*counts[panel][n], panel[0])
                known[key] = known.get(key) or index.paired.compare(*key, 0.03)
                parts.append((panel[3], known[key]))
            _, low, high = index.combined(parts)
            missed[0] += truth < low
            missed[1] += truth > high
        self.assertTrue(all(20 <= side <= 58 for side in missed), missed)  # 37.5 a side, within about 3 standard errors

    def test_one_part_without_an_interval_leaves_no_sum(self):
        self.assertIsNone(index.combined([(1, {"difference": 0.1, "interval": None})]))
        self.assertIsNone(index.combined([]))

    def test_shared_models_do_not_count_twice(self):
        pairs = [(a, b) for a in range(8) for b in range(a)]
        self.assertEqual((len(pairs), len(index.independent(pairs))), (28, 4))


def _binomial(rng, count, rate):
    """Skips from success to success, which is fast for small rates."""
    found, place = 0, 0
    while True:
        place += int(math.log(1 - rng.random()) / math.log(1 - rate)) + 1
        if place > count:
            return found
        found += 1


class GateTests(unittest.TestCase):
    def setUp(self):
        self.spec = simulation.reviewed_spec()
        self.part = part_of(self.spec, "ifbench")

    def eight(self, right=lambda model: 60 + 20 * model, **more):
        return [made_run(model, right=right(model), **more) for model in range(8)]

    def test_a_small_field_is_insufficient_whatever_it_shows(self):
        for runs in ([], self.eight()[:3], [run for run in self.eight() if not run.strong]):
            for name, gate in index.gates(field_of(self.spec, runs, []), self.part, MODE).items():
                self.assertEqual(gate["result"], index.OPEN, name)
                self.assertTrue(gate["because"])

    def test_a_screen_never_stands_in_for_the_planned_panel(self):
        runs = self.eight(panel="a-screen")
        found = index.headroom_and_separation(field_of(self.spec, runs + [made_run(0, right=60, panel="a-screen")], [(0, 2)]), self.part, MODE)
        self.assertEqual(found["result"], index.OPEN)
        self.assertIn("no run of the planned panel at the planned reply limit", found["because"])

    def test_headroom(self):
        def result(right, again=None, pairs=((0, 6), (1, 7))):
            runs = self.eight(right)
            return index.headroom_and_separation(field_of(self.spec, runs + ([made_run(0, right=again)] if again is not None else []), pairs), self.part, MODE)
        self.assertEqual(result(lambda model: 60 + 20 * model, 60)["result"], index.PASS)
        self.assertEqual(result(lambda model: 60 + 20 * model)["because"], ["no identical repeat, so the run-to-run noise is unknown"])
        self.assertIn("above 90%", result(lambda model: 100 if model < 6 else 280, 100)["because"][0])
        self.assertIn("within 5 points of chance", result(lambda model: 10 if model < 4 else 100, 10)["because"][0])
        self.assertIn("0 of 2", result(lambda model: 100, 100)["because"][0])
        self.assertEqual(result(lambda model: 60 + 20 * model, 220)["result"], index.FAIL)  # the repeat moves more than the models differ

    def test_one_cut_off_setup_means_every_setup_is_asked_again(self):
        def result(*wider):
            runs = self.eight()
            runs[7] = made_run(7, right=200, cut_off=20)
            return index.response_budget(field_of(self.spec, runs + list(wider), []), self.part, MODE)

        def more(model, right, **extra):
            return made_run(model, right=right, limit=32768, **extra)
        self.assertEqual(result()["result"], index.OPEN)
        self.assertEqual(result(more(7, 200))["result"], index.OPEN)  # only the one that ran out of room
        same = [more(model, 60 + 20 * model) for model in range(7)]
        self.assertEqual(result(*same, more(7, 204))["result"], index.PASS)
        self.assertIn("moved the score by 3.3 points", result(*same, more(7, 210))["because"][0])
        runs = self.eight(lambda model: 200 - 2 * model)
        runs[7] = made_run(7, right=186, cut_off=20)
        wider = [more(model, 200 - 2 * model) for model in range(7)] + [more(7, 189)]
        self.assertIn("changed the order of m6 and m7", index.response_budget(field_of(self.spec, runs + wider, []), self.part, MODE)["because"][0])
        runs[7] = made_run(7, right=186, cut_off=33, weak=("33 of 300 replies were cut off",))
        self.assertEqual(index.response_budget(field_of(self.spec, runs + wider[:-1] + [more(7, 186)], []), self.part, MODE)["result"], index.FAIL)  # over 10% is never enough

    def test_ranking_safety_needs_29_independent_right_calls(self):
        def result(models, wrong=0, unchecked=0):
            runs = []
            for model in range(models):
                low, flipped = model % 4 < 2, model // 4 < wrong
                runs.append(made_run(model, right=60 if low else 200))
                if model // 4 >= unchecked:
                    runs.append(made_run(model, "outside_context_and_instructions", "outside", right=100 if low != flipped else 400, count=541))
            pairs = [(start + one, start + one + 2) for start in range(0, models, 4) for one in (0, 1)]
            return index.ranking_safety(field_of(self.spec, runs, pairs), self.part, MODE)
        for models, expected in ((8, index.OPEN), (56, index.OPEN), (60, index.PASS)):
            self.assertEqual(result(models)["result"], expected, models)
        self.assertEqual((result(60, wrong=1)["result"], result(60, wrong=1)["wrong"]), (index.OPEN, 2))
        self.assertEqual(result(60, wrong=8)["result"], index.FAIL)
        unchecked = result(64, unchecked=1)
        self.assertEqual((unchecked["right"], unchecked["independent"]), (30, 30))  # a call that nothing can check is not a right one

    def test_many_pairs_of_few_models_are_not_safe(self):
        runs = [run for model in range(8) for run in (made_run(model, right=20 + 35 * model), made_run(model, "outside_context_and_instructions", "outside", right=40 + 65 * model, count=541))]
        found = index.ranking_safety(field_of(self.spec, runs, [(a, b) for b in range(8) for a in range(b)]), self.part, MODE)
        self.assertEqual((found["result"], found["right"], found["independent"]), (index.OPEN, 28, 4))

    def test_useless_components_are_not_let_in(self):
        for scenario in ("noise", "ceiling", "copy", "unrelated"):
            with self.subTest(scenario):
                found = simulation.simulate(scenario, 8, range(12))
                self.assertNotIn("passes_every_gate", found["component"])
        self.assertEqual(simulation.simulate("noise", 8, range(12))["headroom_and_separation"].get("pass", 0), 0)
        self.assertEqual(simulation.simulate("ceiling", 8, range(12))["headroom_and_separation"], {"fail": 1})

    def test_more_of_the_same_questions_cannot_expose_an_irrelevant_benchmark(self):
        outside, own = (simulation.simulate("unrelated", 8, range(12), own_questions=own)["ranking_safety"].get("fail", 0) for own in (False, True))
        self.assertGreater(outside, own)
        self.assertEqual(own, 0)


class CompositeTests(unittest.TestCase):
    """The composite appears only if every rule holds. These runs are invented and perfect."""

    def field(self, spec, without=()):
        runs = [made_run(model, part["benchmark"], part["planned_panel"]["panel_id"] or "panel-" + part["id"], right=40 + 5 * n, count=100)
                for n, part in enumerate(index.headline(spec)) for model in range(8) if (model, part["id"]) not in without]
        return field_of(spec, runs, [(0, 2)])

    @contextlib.contextmanager
    def everything_passes(self):
        with mock.patch.object(index, "gates", return_value={name: {"result": index.PASS} for name in index.GATES}), mock.patch.object(
                index, "_index_trial", return_value={"beats_every_component_alone": True, "ranking_safety": {"result": index.PASS}}):
            yield

    def test_a_draft_never_gives_a_number(self):
        with self.everything_passes():
            found = index.composite(self.field(index.load_spec()), confirmed=True)
        self.assertIsNone(found["score"])
        self.assertIn("the specification is a draft", found["withheld_because"])

    def test_it_needs_confirmation_every_gate_and_every_component(self):
        spec = simulation.reviewed_spec()
        with self.everything_passes():
            self.assertIsNone(index.composite(self.field(spec))["score"])
            whole = index.composite(self.field(spec), confirmed=True)
            holes = index.composite(self.field(spec, without={(3, "mmlu_pro")}), confirmed=True)
        self.assertEqual(whole["withheld_because"], [])
        self.assertAlmostEqual(whole["score"]["m0"], sum(40 + 5 * n for n in range(6)) / 6)
        self.assertEqual(whole["not_covered"], ["tool_use"])
        self.assertEqual(set(whole["labels"]), {part["id"] for part in index.headline(spec)})
        self.assertIsNone(holes["score"])  # not a mean of the other five, and not zero
        self.assertEqual(holes["withheld_because"], ["m3 has no usable run of: mmlu_pro"])
        self.assertIsNone(index.composite(self.field(spec), confirmed=True)["score"])

    def test_the_trial_counts_decisions_and_prints_no_score(self):
        field = simulation.make_field(1, "good", 24)
        found = index.composite(field, confirmed=True)
        trial = found["trial"]
        self.assertEqual((found["score"], trial["without_planned_runs"], trial["decisions"], set(trial["against_one_component"])), (None, [], 12, {part["id"] for part in index.headline(field.spec)}))
        self.assertFalse(trial["beats_every_component_alone"])  # twelve decisions cannot show that
        self.assertEqual(trial["ranking_safety"]["result"], index.OPEN)
        short = index.Field(field.spec, [run for run in field.runs if run.benchmark != "scicode"], field.decisions)
        self.assertEqual(index.composite(short, confirmed=True)["trial"]["without_planned_runs"], ["scicode"])

    def test_leaving_a_component_out_keeps_the_category_weight(self):
        spec = simulation.reviewed_spec()
        names = [part["id"] for part in index.headline(spec)]
        self.assertEqual(set(index._weights(spec, names).values()), {12.5})
        self.assertEqual(index._weights(spec, [name for name in names if name != "ifbench"])["mrcr"], 25)


class FileTests(unittest.TestCase):
    """Reports as the public benchmark lane writes them."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work, self.clock = Path(temporary.name), iter(range(100, 10 ** 6))
        self.spec = index.load_spec()
        self.registry = {"registry_version": confirm.REGISTRY_VERSION, "families": [
            {"family": name, "use": use, "checkpoints": [{"checkpoint": name + "-4B", "strong": False}, {"checkpoint": name + "-30B", "strong": True}]}
            for name, use in (("Ash", "pilot"), ("Beech", "pilot"), ("Cedar", "confirmation"), ("Doum", "confirmation"), ("Elm", "confirmation"), ("Fir", "confirmation"))]}

    def setup_of(self, name, family, letter, quant="Q4", size="-4B"):
        return {"setup": name, "family": family, "checkpoint": family + size, "quant": quant, "strong": size == "-30B", "gpus": 1, "model_sha256": SHA[letter]}

    def folder(self, letter, wrong=(), panel="mmlu-pro-28-v1", protocol="paired_v1", limit=4096, items=(), server=(), seal=True, authors=None, **identity):
        pinned, start = lane.load_panel(panel), next(self.clock)
        metrics = lane.METRICS[pinned["benchmark"]]
        rows = [lane._item(item, "%s-%d-%s" % (letter, n, n in wrong), "stop", 100, 50, 1.5, None, dict.fromkeys(metrics, float(n not in wrong)), metrics, limit)
                for n, item in enumerate(pinned["item_ids"])]
        for row, change in zip(rows, items):
            row.update(change)
        known = {"panel_id": panel, "panel_sha256": lane._digest(pinned), "protocol": protocol, "limits": {"output_tokens_per_item": limit}, "model": {"label": letter, "sha256": SHA[letter]}, "port": start,
                 "runner": {"lane_sha256": "1"}, "harness": {"name": "h"}, "server": {"mode": "managed"}, "generation": {"max_tokens": limit, "seed": 1, "temperature": 0.0}, **identity}
        report = {"report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": known, "identity_sha256": lane._digest(known), "items": rows,
                  "summary": lane.summarize(rows, metrics), "thinking": {"requested": "on" if lane.PROTOCOLS[protocol]["thinking"] else "off"},
                  "attempts": [{"started_unix": start, "wall_seconds": 60.0, "server_logged": {"generations": len(rows)}}],
                  "reported_server": {"build": "b1", "chat_template_sha256": "template of " + letter, "context_tokens_per_slot": 8192, "slots": 1, "gpu_layers_offloaded": ord(letter), "gpu_layers_total": ord(letter), **dict(server)}}
        folder = self.work / ("run-%d" % start)
        folder.mkdir()
        (folder / "report.json").write_text(json.dumps(report))
        total = {name: sum(row["scores"][name] for row in rows) for name in metrics}
        (folder / "rescore.json").write_text(json.dumps({
            "identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report) if seal else "another", "items": len(rows), "harness_regrade_identical": True, "authors_scorer_identical": authors,
            "metrics": {name: {"run": total[name], "harness_regrade_mismatches": []} for name in metrics}}))
        return folder.name

    def evaluate(self, setups, runs, decisions, spec=None, **more):
        evidence = {"evidence_version": index.EVIDENCE_VERSION, "purpose": "pilot", "setups": setups, "runs": runs, "decisions": decisions}
        return confirm.evaluate(spec or self.spec, self.registry, evidence, self.work, **more)

    def test_a_thin_pilot_gets_insufficient_evidence_everywhere(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        runs = [self.folder("a"), self.folder("b", wrong=range(20)), self.folder("a")]
        found = self.evaluate(setups, runs, [["ash", "beech"]])
        part = found["components"]["mmlu_pro"]["modes"]["paired_v1"]
        self.assertEqual({gate["result"] for gate in part["gates"].values()}, {index.OPEN})
        self.assertEqual((part["standing"], part["decisions"][0]["call"], part["decisions"][0]["checked"]), (index.OPEN, "reference", None))
        self.assertEqual(part["how_often_it_changes_a_decision"]["cross_model"]["changed_cannot_tell"], 1)
        self.assertIsNone(found["composite"]["score"])
        self.assertEqual((found["publishable"], found["specification"]["frozen"], found["claims"]), (False, False, []))
        text = "\n".join(index.overview(found))
        self.assertIn("Nothing here is public", text)
        self.assertIn("composite: withheld", text)
        self.assertIn("thinking off, greedy, replies of at most 4,096 tokens", text)

    def test_a_larger_panel_of_other_questions_tells_whether_the_screen_was_right(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        screen, large = {"a": (), "b": range(14)}, "mmlu-pro-compare-350-v1"
        spec = sealed(self.spec)
        part_of(spec, "mmlu_pro")["planned_panel"] = {"panel_id": "mmlu-pro-28-v1", "items": 28}
        for wrong, expected in (({"a": (), "b": range(90)}, "right"), ({"a": range(90), "b": ()}, "wrong"), ({"a": (), "b": ()}, "not_settled")):
            runs = [self.folder(letter, screen[letter]) for letter in "ab"] + [self.folder(letter, wrong[letter], large) for letter in "ab"]
            row = self.evaluate(setups, runs, [["ash", "beech"]], sealed(spec))["components"]["mmlu_pro"]["modes"]["paired_v1"]["decisions"][0]
            self.assertEqual((row["items"], row["call"], row["checked"], row["checked_on"]["items"]), (28, "reference", expected, 350))

    def test_two_models_keep_their_templates_and_two_files_of_one_model_may_not(self):
        both = [self.folder("a"), self.folder("b", wrong=range(20))]
        for family, withheld in (("Beech", False), ("Ash", True)):
            setups = [self.setup_of("one", "Ash", "a"), self.setup_of("two", family, "b", "Q8")]
            row = self.evaluate(setups, both, [["one", "two"]])["components"]["mmlu_pro"]["modes"]["paired_v1"]["decisions"][0]
            self.assertEqual((bool(row["withheld_because"]), row["call"]), (withheld, None if withheld else "reference"))
            if withheld:
                self.assertIn("chat_template", row["withheld_because"])

    def test_other_settings_are_never_compared(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        for change in (dict(limit=8192), dict(protocol="reference_v1")):
            found = self.evaluate(setups, [self.folder("a"), self.folder("b", range(20), **change)], [["ash", "beech"]])
            self.assertTrue(all(not mode["decisions"] for mode in found["components"]["mmlu_pro"]["modes"].values()), change)
        for change in (dict(runner={"lane_sha256": "2"}), dict(server=[("build", "b2")])):
            row = self.evaluate(setups, [self.folder("a"), self.folder("b", range(20), **change)], [["ash", "beech"]])["components"]["mmlu_pro"]["modes"]["paired_v1"]["decisions"][0]
            self.assertIsNone(row["call"])
            self.assertIn("also differ in", row["withheld_because"])

    def test_a_weak_run_makes_no_call_and_does_not_count(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        leaks = [{"inline_think_tag": True}] * 3
        part = self.evaluate(setups, [self.folder("a"), self.folder("b", range(20), items=leaks)], [["ash", "beech"]])["components"]["mmlu_pro"]["modes"]["paired_v1"]
        self.assertIsNone(part["decisions"][0]["call"])
        self.assertIn("1 of 8 checkpoints", part["missing_for_every_gate"])
        self.assertEqual(list(part["gates"]["headroom_and_separation"]["scores"]), ["Ash-4B"])

    def test_refused_runs_are_named_and_copies_stop_everything(self):
        setups = [self.setup_of("ash", "Ash", "a")]
        runs = [self.folder("a"), self.folder("a", seal=False), self.folder("b"), "nothing-here"]
        found = self.evaluate(setups, runs, [])
        self.assertEqual([entry["run"] for entry in found["refused_runs"]], runs[1:])
        self.assertIn("belongs to no listed setup", found["refused_runs"][1]["because"])
        self.assertEqual(len(found["components"]["mmlu_pro"]["modes"]["paired_v1"]["gates"]["integrity"]["warnings"]), 3)
        with self.assertRaisesRegex(index.RuleError, "copies"):
            self.evaluate(setups, [runs[0], runs[0]], [])

    def test_a_call_that_hangs_on_cut_off_replies_is_none(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        large, ran_out = "mmlu-pro-compare-1000-v1", [{"hit_token_cap": True, "finish_reason": "max_tokens", "output_tokens": 4096}]
        for cut, expected in ((0, "reference"), (60, None)):
            runs = [self.folder("a", range(100), large), self.folder("b", range(140), large, items=ran_out * cut)]
            row = self.evaluate(setups, runs, [["ash", "beech"]])["components"]["mmlu_pro"]["modes"]["paired_v1"]["decisions"][0]
            self.assertEqual((row["change_detected"], row["call"], "budget-specific" in row["budget_label"]), ("loss", expected, bool(cut)))

    def test_replies_asked_for_again_are_refused(self):
        folder = self.folder("a")
        path = self.work / folder / "report.json"
        report = json.loads(path.read_text())
        report["attempts"][0]["server_logged"]["generations"] += 1
        path.write_text(json.dumps(report))
        again = json.loads((self.work / folder / "rescore.json").read_text())
        (self.work / folder / "rescore.json").write_text(json.dumps({**again, "report_sha256": lane._digest(report)}))
        self.assertIn("29 replies for 28 questions", self.evaluate([self.setup_of("ash", "Ash", "a")], [folder], [])["refused_runs"][0]["because"])

    def test_a_missing_time_stays_missing(self):
        setups = [self.setup_of("ash", "Ash", "a")]
        for items, seconds in (((), 42.0), ([{"seconds": None}], None)):
            part = self.evaluate(setups, [self.folder("a", items=items)], [])["components"]["mmlu_pro"]["modes"]["paired_v1"]
            self.assertEqual((part["cost"]["answer_seconds"], part["cost"]["gpu_hours_per_right_change"]), (seconds, None))
            self.assertAlmostEqual(part["cost"]["gpu_hours"], 1 / 60)

    def test_the_authors_scorer_has_to_agree_where_there_is_one(self):
        spec = simulation.reviewed_spec()
        part = part_of(spec, "ifbench")
        runs = [made_run(model, authors=None if model == 3 else True) for model in range(8)]
        self.assertIn("no regrade by the authors' own scorer", index.integrity(field_of(spec, runs, []), part, MODE)["because"])
        self.assertEqual(index.integrity(field_of(spec, [made_run(model) for model in range(8)], []), part, MODE)["result"], index.PASS)

    def test_the_command(self):
        for name, value in (("evidence", {"evidence_version": index.EVIDENCE_VERSION, "purpose": "pilot", "setups": [self.setup_of("ash", "Ash", "a")], "runs": [self.folder("a")], "decisions": []}), ("registry", self.registry)):
            (self.work / (name + ".json")).write_text(json.dumps(value))
        arguments = ["index-components", "report", "--evidence", str(self.work / "evidence.json"), "--registry", str(self.work / "registry.json"), "--output", str(self.work / "out.json")]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(arguments), 0)
        self.assertIn("DRAFT", out.getvalue())
        self.assertIsNone(json.loads((self.work / "out.json").read_text())["composite"]["score"])
        (self.work / "registry.json").write_text("{}")
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(arguments), 2)
        self.assertIn("registry is missing", error.getvalue())


if __name__ == "__main__":
    unittest.main()
