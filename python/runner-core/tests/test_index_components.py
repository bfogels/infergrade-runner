"""The draft index rules: thin evidence stays insufficient, nothing missing goes unnamed, and no combined number exists."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
from functools import partial
import importlib.util
import io
import json
from pathlib import Path
import shutil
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
MODE = "paired_v1"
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


def made_run(model, benchmark="ifbench", panel="panel-ifbench", right=150, count=300, limit=4096, **more):
    """A run of an invented model. Models 0 to 3 are strong; every family has two models."""
    return index.Run(**{**dict(folder="run", setup="m%d" % model, family="f%d" % (model // 2), checkpoint="c%d" % model, strong=model < 4, benchmark=benchmark, panel=panel,
                               items=tuple("%s:%d" % (panel, n) for n in range(count)), mode=MODE, limit=limit, passed=bits(count, right), started=(next(made_run.clock),)), **more})


made_run.clock = iter(range(1, 10 ** 9))


def field_of(spec, runs, pairs, refused=(), **more):
    names = {run.setup: {"checkpoint": run.checkpoint, "family": run.family} for run in runs}
    return index.Field(spec, runs, index.check_decisions([["m%d" % one, "m%d" % two] for one, two in pairs], names), refused, **more)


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
        self.assertEqual({part["id"] for part in self.spec["components"] if part["status"] == "candidate"}, {"scicode", "mrcr"})
        self.assertEqual({weight for weight in weights.values() if weight}, {12.5})
        self.assertEqual(index.uncovered(self.spec), ["tool_use"])  # shown as a gap, not spread over the others

    def test_an_edit_needs_a_new_digest_and_a_number_needs_a_reason(self):
        changed = copy.deepcopy(self.spec)
        changed["rules"]["response_budget"]["score_shift"]["value"] = 0.5
        with self.assertRaisesRegex(index.RuleError, "digest"):
            index.check_spec(changed)
        for edit in (lambda spec: spec["rules"]["margins"]["cross_model"].update(reason=""), lambda spec: part_of(spec, "super_gpqa").update(weight_percent=5),
                     lambda spec: part_of(spec, "ifbench").update(weight_percent=20), lambda spec: spec["rules"].pop("evidence"),
                     lambda spec: part_of(spec, "bfcl_multi_turn").update(status="candidate", weight_percent=25)):
            changed = copy.deepcopy(self.spec)
            edit(changed)
            with self.assertRaises(index.RuleError):
                index.check_spec(sealed(changed))

    def test_the_rules_cover_thinking_on_and_off_and_refuse_a_mode_without_a_switch(self):
        """The lane can also run a model without any thinking switch. No rule here says how many seeds that needs, so it is refused by name."""
        self.assertEqual((index.MODES, set(lane.PROTOCOLS) - set(index.MODES)), (("paired_v1", "reference_v1"), {"default_v1"}))
        self.assertEqual([index.seeds_needed(self.spec, mode) for mode in index.MODES], [1, 3])
        with self.assertRaisesRegex(index.RuleError, "no rules for the default_v1 protocol"):
            index.seeds_needed(self.spec, "default_v1")
        for change in ({"confirmation_mode": "default_v1"}, {"modes": {**self.spec["modes"], "default_v1": {"label": "no thinking switch", "answers": "?"}}},
                       {"modes": {"paired_v1": self.spec["modes"]["paired_v1"]}}):  # the confirmation mode is not one of the modes
            with self.subTest(change), self.assertRaisesRegex(index.RuleError, "these protocols only: paired_v1, reference_v1"):
                index.check_spec(sealed(self.spec, **change))

    def test_calling_a_draft_reviewed_is_not_enough(self):
        with self.assertRaisesRegex(index.RuleError, "open points: mode, seeds"):
            index.check_spec(sealed(self.spec, state="reviewed", review={"by": "owner"}))
        reviewed = simulation.reviewed_spec()
        index.check_spec(reviewed)
        next(question for question in reviewed["open_questions"] if question["id"] == "seeds")["decision"] = 5
        with self.assertRaisesRegex(index.RuleError, "the decision on seeds is 5, but the rules say 3"):  # a decision that nothing carries out
            index.check_spec(sealed(reviewed))

    def test_pinned_panels_are_the_named_benchmark_versions(self):
        for part in self.spec["components"]:
            for name in {*part["panels_seen_in_pilot"], *filter(None, [part["planned_panel"]["panel_id"]])}:
                panel = lane.load_panel(name)
                source = panel["dataset"].get("published_as") or "%s@%s" % (panel["dataset"]["repository"], panel["dataset"]["revision"])
                self.assertEqual((panel["benchmark"], source), (part["benchmark"], part["benchmark_version"]))
            if part["planned_panel"]["panel_id"]:
                self.assertEqual(len(lane.load_panel(part["planned_panel"]["panel_id"])["item_ids"]), part["planned_panel"]["items"])


class GateTests(unittest.TestCase):
    def setUp(self):
        self.spec = simulation.reviewed_spec()
        self.part = part_of(self.spec, "ifbench")

    def eight(self, right=lambda model: 60 + 20 * model, **more):
        return [made_run(model, right=right(model), **more) for model in range(8)]

    def test_a_small_field_is_insufficient_whatever_it_shows(self):
        for runs in (self.eight()[:3], [run for run in self.eight() if not run.strong]):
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
        self.assertEqual(result(lambda model: 60 + 20 * model)["because"], ["no repeat of any setup on this panel at this reply limit, so the run-to-run noise is unknown"])
        # The plan flags a ceiling or a floor for a person. It does not fail the benchmark for it.
        high, low = (result(lambda model: strong if model < 4 else other, strong, ((0, 6), (1, 7))) for strong, other in ((280, 100), (10, 100)))
        self.assertEqual((high["result"], low["result"]), (index.PASS, index.PASS))
        self.assertIn("both strongest models are above 90%", high["flags"][0])
        self.assertIn("4 of 8 checkpoints sit within 5 points of chance", low["flags"][0])
        self.assertEqual(result(lambda model: 100 if model < 4 else 290, 100)["flags"], [])  # two high scores, but not of the strongest models
        self.assertEqual(index.standing({"headroom_and_separation": high}), "meets_the_draft_rules, flagged")
        self.assertIn("0 of 2", result(lambda model: 100, 100)["because"][0])
        self.assertEqual(result(lambda model: 60 + 20 * model, 220)["result"], index.FAIL)  # the repeat moves more than the models differ

    def test_one_cut_off_setup_means_every_setup_is_asked_again(self):
        def result(*wider):
            runs = self.eight()
            runs[7] = made_run(7, right=200, cut_off=20)
            return index.response_budget(field_of(self.spec, runs + list(wider), []), self.part, MODE)

        def more(model, right, **extra):
            return made_run(model, right=right, limit=8192, **extra)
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

    def test_the_questions_asked_again_are_named_beforehand_and_not_too_few(self):
        runs = [made_run(model, right=60 + 20 * model, cut_off=20) for model in range(8)]
        def result(panel, count, named=None):
            part = {**self.part, "rerun_panel": named}
            items = runs[0].items[:count]
            return index.response_budget(field_of(self.spec, runs + [made_run(model, right=min(count, 60 + 20 * model), count=count, panel=panel, items=items, limit=8192) for model in range(8)], []), part, MODE)
        self.assertIn("there is no run of panel-ifbench with 2x the room", result("picked-later", 200)["because"][0])
        self.assertIn("fewer than 100 questions", result("subset", 50, "subset")["because"][0])
        self.assertEqual(result("subset", 200, "subset")["result"], index.PASS)
        self.assertEqual(result("panel-ifbench", 300)["result"], index.PASS)

    def test_the_two_point_budget_boundary_is_inclusive(self):
        # 206/300 - 200/300 rounds just above 0.02 in binary floating point.
        for right, expected in ((194, index.PASS), (206, index.PASS), (193, index.FAIL), (207, index.FAIL)):
            runs = self.eight(cut_off=20) + self.eight(limit=8192)[:-1] + [made_run(7, right=right, limit=8192)]
            with self.subTest(right=right):
                self.assertEqual(index.response_budget(field_of(self.spec, runs, []), self.part, MODE)["result"], expected)

    def test_more_room_must_match_the_planned_factor_and_quality(self):
        main = self.eight(cut_off=20)
        rest = self.eight(limit=8192)[:-1]
        plan = [{"benchmark": "ifbench", "setup": run.setup, "seeds": [1], "repeats": 0} for run in main]
        wrong = made_run(7, right=200, limit=16384, folder="extra")
        shifted = made_run(7, right=220, limit=8192)
        for confirmation in (None, plan):
            def result(*more):
                field = field_of(self.spec, main + rest + list(more), [], plan=confirmation)
                return index.response_budget(field, self.part, MODE)["result"]
            for change, expected in (({}, index.PASS), ({"cut_off": 31, "weak": ("31 of 300 replies were cut off",)}, index.FAIL), ({"weak": ("unverified mode",)}, index.OPEN),
                                     ({"authors": False}, index.OPEN)):
                with self.subTest(confirmation=bool(confirmation), change=change):
                    self.assertEqual(result(made_run(7, right=200, limit=8192, **change)), expected)
            with self.subTest(confirmation=bool(confirmation), limit="4x"):
                self.assertEqual(result(wrong), index.OPEN)
            with self.subTest(confirmation=bool(confirmation), limit="2x and 4x"):
                self.assertEqual(result(shifted, wrong), index.FAIL)
        self.assertEqual(field_of(self.spec, main + rest + [wrong], [], plan=plan).unplanned, ["extra"])

    def test_a_missing_setup_keeps_every_gate_open(self):
        """Four of twelve planned models have no run. The other eight would satisfy every gate."""
        runs = self.eight() + [made_run(0, right=60)]
        whole = index.gates(field_of(self.spec, runs, [(0, 6)]), self.part, MODE)
        self.assertEqual({gate["result"] for gate in whole.values()}, {index.PASS})
        for more in ({"setups": ["m%d" % n for n in range(12)]}, {"plan": [{"benchmark": "ifbench", "setup": "m%d" % n, "seeds": [1], "repeats": int(n == 0)} for n in range(12)]}):
            found = index.gates(field_of(self.spec, runs, [(0, 6)], **more), self.part, MODE)
            self.assertEqual({gate["result"] for gate in found.values()}, {index.OPEN})
            self.assertEqual(sum("m11" in reason for reason in found["integrity"]["because"]), 1)

    def test_the_earliest_planned_run_counts_and_others_are_named(self):
        plan = [{"benchmark": "ifbench", "setup": "m0", "seeds": [1], "repeats": 0}]
        early, late, seed = made_run(0, right=100, folder="early"), made_run(0, right=200, folder="late"), made_run(0, right=250, seed=2, folder="seed")
        field = field_of(self.spec, [late, seed, early], [], plan=plan)
        self.assertEqual(([run.folder for run in field.runs], sorted(field.unplanned)), (["early"], ["late", "seed"]))

    def test_thinking_on_needs_three_seeds(self):
        spec = sealed({**self.spec, "confirmation_mode": "reference_v1"})
        for seeds, missing in ((1, True), (2, True), (3, False)):
            runs = [made_run(model, mode="reference_v1", seed=seed + 1) for model in range(8) for seed in range(seeds)]
            found = field_of(spec, runs, []).short_of_field(self.part, "reference_v1")
            self.assertEqual(any("fewer than 3 seeds" in reason for reason in found), missing)
            self.assertEqual(any("0 of 8 checkpoints" in reason for reason in found), missing)

    def test_what_stage_one_can_and_cannot_see(self):
        self.assertEqual(simulation.simulate("noise", 8, range(8)).get("meets_the_draft_rules", 0), 0)
        self.assertEqual(simulation.simulate("ceiling", 8, range(8))["flagged"], 1)
        self.assertEqual(simulation.simulate("good", 4, range(4)), {"insufficient_evidence": 1, "flagged": 0})
        self.assertEqual(simulation.simulate("unrelated", 8, range(4))["meets_the_draft_rules"], 1)  # known and documented: it takes an outside benchmark


class FileTests(unittest.TestCase):
    """Reports as the public benchmark lane writes them."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work, self.clock, self.sets = Path(temporary.name), iter(range(100, 10 ** 6)), iter(range(10 ** 6))
        self.spec = index.load_spec()
        self.registry = {"registry_version": confirm.REGISTRY_VERSION, "families": [
            {"family": name, "use": use, "checkpoints": [{"checkpoint": name + "-4B", "strong": False}, {"checkpoint": name + "-30B", "strong": True}]}
            for name, use in (("Ash", "pilot"), ("Beech", "pilot"), ("Cedar", "confirmation"), ("Doum", "confirmation"), ("Elm", "confirmation"), ("Fir", "confirmation"))]}

    def setup_of(self, name, family, letter, quant="Q4", size="-4B"):
        return {"setup": name, "family": family, "checkpoint": family + size, "quant": quant, "strong": size == "-30B", "gpus": 1, "model_sha256": SHA[letter]}

    @staticmethod
    def reference_sampler(temperature=1.0):
        return {"settings": {"temperature": temperature}, "source": "https://huggingface.co/org/model/blob/" + "a" * 40 + "/README.md"}

    def folder(self, letter, wrong=(), panel="mmlu-pro-28-v1", protocol="paired_v1", limit=4096, seed=1, items=(), server=(), seal=True, authors=None, **identity):
        pinned, start = lane.load_panel(panel), next(self.clock)
        metrics = lane.METRICS[pinned["benchmark"]]
        def content(n):
            answer = "%s-%d-%s-%d" % (letter, n, n in wrong, seed)
            return [{"type": "reasoning", "reasoning": "x"}, {"type": "text", "text": answer}] if protocol == "reference_v1" else answer
        rows = [lane._item(item, content(n), "stop", 100, 50, 1.5, None, dict.fromkeys(metrics, float(n not in wrong)), metrics, limit)
                for n, item in enumerate(pinned["item_ids"])]
        for row, change in zip(rows, items):
            row.update(change)
        known = {"panel_id": panel, "panel_sha256": lane._digest(pinned), "protocol": protocol, "limits": {"output_tokens_per_item": limit, "request_timeout_seconds": 120}, "model": {"label": letter, "sha256": SHA[letter]}, "port": start,
                 "runner": {"lane_sha256": "1"}, "harness": {"name": "h"}, "server": {"mode": "managed"}, "sampler": None if protocol == "paired_v1" else self.reference_sampler(), **identity}
        known["generation"] = lane.generation_config({**known, "seed": seed})
        report = {"report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": known, "identity_sha256": lane._digest(known), "items": rows,
                  "summary": lane.summarize(rows, metrics), "thinking": {"requested": {"paired_v1": "off", "reference_v1": "on", "default_v1": "no_switch_sent"}[protocol]},
                  "attempts": [{"started_unix": start, "wall_seconds": 60.0, "server_logged": {"generations": len(rows)}}],
                  "reported_server": {"build": "b1", "chat_template_sha256": "template of " + letter, "context_tokens_per_slot": 8192, "slots": 1, "gpu_layers_offloaded": ord(letter), "gpu_layers_total": ord(letter), **dict(server)}}
        folder = self.work / "store" / ("run-%d" % start)
        folder.mkdir(parents=True)
        (folder / "report.json").write_text(json.dumps(report))
        sums = {name: sum(row["scores"][name] for row in rows) for name in metrics}
        total = {name: value / len(rows) if name in lane._CONTINUOUS else int(value) for name, value in sums.items()}
        (folder / "rescore.json").write_text(json.dumps({
            "rescore_version": lane.RESCORE_VERSION, "model_server_used": False, "authors_scorer_commit": None,
            "identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report) if seal else "another", "items": len(rows), "harness_regrade_identical": True, "authors_scorer_identical": authors,
            "metrics": {name: {"run": total[name], "harness_regrade_mismatches": []} for name in metrics}}))
        return folder.name

    def gather(self, runs):
        """A new folder that holds exactly these runs."""
        place = self.work / ("set-%d" % next(self.sets))
        place.mkdir()
        for name in runs:
            shutil.copytree(self.work / "store" / name, place / name)
        return place.name

    def evaluate(self, setups, runs, decisions, spec=None):
        evidence = {"evidence_version": index.EVIDENCE_VERSION, "purpose": "pilot", "setups": setups, "runs_under": self.gather(runs), "decisions": decisions}
        return confirm.evaluate(spec or self.spec, self.registry, evidence, self.work)

    def test_a_thin_pilot_gets_insufficient_evidence_everywhere(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        runs = [self.folder("a"), self.folder("b", wrong=range(20)), self.folder("a")]
        found = self.evaluate(setups, runs, [["ash", "beech"]])
        part = found["components"]["mmlu_pro"]["modes"]["paired_v1"]
        self.assertEqual({gate["result"] for gate in part["gates"].values()}, {index.OPEN})
        self.assertEqual((part["standing"], part["decisions"][0]["call"], part["decisions"][0]["checked"]), (index.OPEN, "reference", None))
        self.assertEqual(part["how_often_it_changes_a_decision"]["cross_model"]["changed_cannot_tell"], 1)
        self.assertEqual((found["publishable"], found["specification"]["frozen"], found["claims"], found["combined_number"], found["automatic_winner"]), (False, False, [], None, None))
        self.assertEqual(part["setups"]["ash"]["interval"][1], 1.0)
        text = "\n".join(index.overview(found))
        self.assertIn("Nothing here is public", text)
        self.assertIn("no combined number and no automatic winner", text)
        self.assertIn("before automation", text)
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

    def test_a_larger_panel_must_check_the_same_setups(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        spec = sealed(self.spec)
        part_of(spec, "mmlu_pro")["planned_panel"] = {"panel_id": "mmlu-pro-28-v1", "items": 28}
        cases = [("paired_v1", change) for change in (
            {"limit": 8192}, {"runner": {"lane_sha256": "other"}}, {"server": {"build": "b2"}},
            {"server": {"context_tokens_per_slot": 4096}}, {"server": {"chat_template_sha256": "changed"}})]
        cases += [("reference_v1", {"seed": 2}), ("reference_v1", {"sampler": self.reference_sampler(1.2)})]
        for mode, change in cases:
            with self.subTest(mode=mode, change=change):
                runs = [self.folder(letter, range(n), protocol=mode) for letter, n in (("a", 0), ("b", 14))]
                runs += [self.folder(letter, range(n), "mmlu-pro-compare-350-v1", protocol=mode, **change)
                         for letter, n in (("a", 0), ("b", 90))]
                part = self.evaluate(setups, runs, [["ash", "beech"]], sealed(spec))["components"]["mmlu_pro"]["modes"][mode]
                row = part["decisions"][0]
                self.assertEqual((row["call"], row["checked"], row["checked_on"]), ("reference", None, None))
                self.assertEqual(part["how_often_it_changes_a_decision"]["cross_model"]["changed_cannot_tell"], 1)
                self.assertIsNone(part["cost"]["gpu_hours_per_right_change"])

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

    def test_a_run_without_a_thinking_switch_is_named_and_never_judged(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        unswitched = self.folder("b", range(20), protocol="default_v1", server=[("prompt_without_switch", "same_as_on")])
        index.pair.load(self.work / "store" / unswitched)  # a sound run of the benchmark lane. Only the index has no rules for it
        found = self.evaluate(setups, [self.folder("a"), unswitched], [["ash", "beech"]])
        self.assertEqual([(entry["run"], entry["setup"], entry["because"]) for entry in found["not_counted"]],
                         [(unswitched, "beech", "the index has no rules for the default_v1 protocol; keep such runs in another folder")])
        self.assertEqual(set(found["components"]["mmlu_pro"]["modes"]), {"paired_v1", "reference_v1"})
        self.assertTrue(all("beech" not in mode["setups"] and not mode["decisions"] for mode in found["components"]["mmlu_pro"]["modes"].values()))
        self.assertIn("not counted: " + unswitched, "\n".join(index.overview(found)))

    def test_a_weak_run_makes_no_call_and_does_not_count(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        leaks = [{"inline_think_tag": True}] * 3
        part = self.evaluate(setups, [self.folder("a"), self.folder("b", range(20), items=leaks)], [["ash", "beech"]])["components"]["mmlu_pro"]["modes"]["paired_v1"]
        self.assertIsNone(part["decisions"][0]["call"])
        self.assertIn("1 of 8 checkpoints", "; ".join(part["missing_for_every_gate"]))
        self.assertEqual(list(part["gates"]["headroom_and_separation"]["scores"]), ["Ash-4B"])

    def test_every_run_in_the_folder_is_used_or_named(self):
        setups = [self.setup_of("ash", "Ash", "a")]
        runs = [self.folder("a"), self.folder("a", seal=False), self.folder("b"), self.folder("a", panel="mmlu-pro-compare-350-v1"), self.folder("a")]
        unfinished = self.work / "store" / runs[4]
        (unfinished / "report.json").rename(unfinished / "run.json")
        broken = self.work / "store" / "broken"
        broken.mkdir()
        (broken / "report.json").write_text("{")
        other = self.work / "store" / "timing"
        other.mkdir()
        (other / "report.json").write_text(json.dumps({"report_version": "infergrade.endpoint_performance_report.experimental_v1"}))
        found = self.evaluate(setups, [*runs, "broken", "timing"], [])
        self.assertEqual({entry["run"] for entry in found["not_counted"]}, {runs[1], runs[2], runs[4], "broken"})
        self.assertIn("belongs to no listed setup", next(entry["because"] for entry in found["not_counted"] if entry["run"] == runs[2]))
        self.assertEqual(len(found["components"]["mmlu_pro"]["modes"]["paired_v1"]["gates"]["integrity"]["warnings"]), 4)
        for name in (runs[1], runs[2], runs[4], "broken"):
            self.assertIn("not counted: " + name, "\n".join(index.overview(found)))

    def timed_folder(self, letter, attempts, limit=60, **options):
        """Reseal a synthetic report whose last attempt produced all its replies."""
        folder = self.folder(letter, **options)
        path = self.work / "store" / folder
        report, again = (lane._load(path / name) for name in ("report.json", "rescore.json"))
        report["identity"]["limits"]["wall_seconds"] = limit
        report["identity_sha256"] = lane._digest(report["identity"])
        report["attempts"] = []
        for i, (start, seconds) in enumerate(attempts):
            last = i == len(attempts) - 1
            attempt = {"started_unix": start, "outcome": "finished" if last else "killed",
                       "server_logged": {"generations": len(report["items"]) if last else 0}}
            if seconds is not ...:
                attempt["wall_seconds"] = seconds
            report["attempts"].append(attempt)
        again.update(identity_sha256=report["identity_sha256"], report_sha256=lane._digest(report))
        (path / "report.json").write_text(json.dumps(report))
        (path / "rescore.json").write_text(json.dumps(again))
        return folder

    def test_same_second_retries_are_one_run_but_other_folders_cannot_share_any_attempt(self):
        setup = self.setup_of("ash", "Ash", "a")
        first = self.timed_folder("a", [(101, 0.25), (101, 59.75)])
        result = self.evaluate([setup], [first], [])
        self.assertEqual(result["not_counted"], [])
        self.assertAlmostEqual(result["components"]["mmlu_pro"]["modes"][MODE]["cost"]["machine_hours"], 1 / 60)
        second = self.timed_folder("a", [(101, 0), (102, 55)])
        third = self.timed_folder("a", [(102, 50)])
        refused = self.evaluate([setup], [first, second, third], [])["not_counted"]
        self.assertEqual({entry["run"] for entry in refused if "copies" in entry["because"]}, {first, second, third})

    def test_index_checks_supplied_attempt_times_even_when_cost_is_unknown(self):
        setup = self.setup_of("ash", "Ash", "a")
        for times in ((...,), (0, 50), (..., 50)):
            folder = self.timed_folder("a", list(enumerate(times, 100)))
            result = self.evaluate([setup], [folder], [])
            self.assertEqual(result["not_counted"], [])
            cost = result["components"]["mmlu_pro"]["modes"][MODE]["cost"]
            self.assertIsNone(cost["machine_hours"])
            self.assertIsNone(cost["gpu_hours"])
        for times in ((True,), (-1, 60), (None,), ("50",), (10**400,), (float("inf"),), (float("nan"),),
                      (1, 0), (60.001,), (0.1, 60), (0.1, ..., 60), (..., False), (-1, ...)):
            with self.subTest(times=times):
                folder = self.timed_folder("a", list(enumerate(times, 100)))
                refused = self.evaluate([setup], [folder], [])["not_counted"]
                self.assertEqual(len(refused), 1)
                self.assertIn("wall", refused[0]["because"])
        for limit in (False, 60.0, "60", 9, 10**400):
            with self.subTest(limit=limit):
                folder = self.timed_folder("a", [(101, 1)], limit)
                self.assertEqual(len(self.evaluate([setup], [folder], [])["not_counted"]), 1)

    def test_copies_of_one_run_are_both_named(self):
        run = self.folder("a")
        shutil.copytree(self.work / "store" / run, self.work / "store" / "copy")
        found = self.evaluate([self.setup_of("ash", "Ash", "a")], [run, "copy"], [])
        self.assertEqual([("copies" in entry["because"], entry["run"]) for entry in found["not_counted"]], [(True, "copy"), (True, run)])

    def test_kept_back_questions_do_not_stop_the_pilot_report(self):
        spec = sealed(self.spec)
        part_of(spec, "mmlu_pro")["panels_seen_in_pilot"] = ["mmlu-pro-28-v1"]
        runs = [self.folder("a"), self.folder("a", panel="mmlu-pro-compare-350-v1")]
        found = self.evaluate([self.setup_of("ash", "Ash", "a")], runs, [], sealed(spec))
        self.assertEqual([entry["run"] for entry in found["not_counted"]], runs[1:])
        self.assertIn("kept back", found["not_counted"][0]["because"])
        part = found["components"]["mmlu_pro"]["modes"]["paired_v1"]
        self.assertEqual((part["setups"]["ash"]["items"], part["gates"]["integrity"]["warnings"]), (28, []))

    def test_all_seeds_count_and_the_sides_need_the_same_ones(self):
        folder = partial(self.folder, protocol="reference_v1")
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        panel = "mmlu-pro-compare-350-v1"
        def row(*more):
            part = self.evaluate(setups, [folder("a", range(60), panel), folder("b", range(95), panel), *more], [["ash", "beech"]])["components"]["mmlu_pro"]["modes"]["reference_v1"]
            return part["decisions"][0], part["setups"]
        self.assertEqual(row()[0]["call"], "reference")
        lopsided, _ = row(folder("a", range(95), panel, seed=2))
        self.assertIn("the reference used seeds [1, 2] and the candidate [1]", lopsided["withheld_because"])
        both, shown = row(folder("a", range(95), panel, seed=2), folder("b", range(60), panel, seed=2))
        self.assertEqual((both["call"], both["difference"], shown["ash"]["seeds"]), (None, 0, [1, 2]))

    def test_paired_seeds_and_repeats_must_still_measure_one_setup(self):
        folder = partial(self.folder, protocol="reference_v1")
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        # Both sides change together. Checking only within each seed misses the drift.
        for seed, change in ((2, {"runner": {"lane_sha256": "other"}}), (2, {"server": {"build": "b2"}}),
                             (2, {"sampler": self.reference_sampler(1.2)}),
                             (1, {"server": {"context_tokens_per_slot": 4096}})):
            with self.subTest(seed=seed, change=change):
                runs = [folder(letter, range(missed), seed=draw, **settings)
                        for letter, missed in (("a", 0), ("b", 22)) for draw, settings in ((1, {}), (seed, change))]
                row = self.evaluate(setups, runs, [["ash", "beech"]])["components"]["mmlu_pro"]["modes"]["reference_v1"]
                decision = row["decisions"][0]
                self.assertIsNone(decision["call"])
                self.assertIn("not one setup", decision["withheld_because"])
                self.assertTrue(all(v["weak_spots"] for v in row["setups"].values()))

    def test_more_room_cannot_change_the_runtime(self):
        panel = "mmlu-pro-compare-350-v1"
        part = {**part_of(self.spec, "mmlu_pro"), "planned_panel": {"panel_id": panel, "items": 350}, "reply_limit_tokens": 4096}
        setup = self.setup_of("ash", "Ash", "a")
        cut = [{"finish_reason": "max_tokens", "hit_token_cap": True, "output_tokens": 4096}] * 20
        main = self.folder("a", panel=panel, items=cut)
        for change in ({}, {"runner": {"lane_sha256": "other"}}, {"server": {"build": "b2"}}):
            with self.subTest(change=change):
                extra = self.folder("a", panel=panel, limit=8192, **change)
                runs, refused = index.read_runs(self.work / self.gather([main, extra]), {"ash": setup})
                self.assertFalse(refused)
                budget = index.response_budget(index.Field(self.spec, runs, []), part, MODE)
                self.assertEqual("ash" in budget["with_more_room"], not change)

    def test_a_call_that_hangs_on_cut_off_replies_is_none(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        large, ran_out = "mmlu-pro-compare-1000-v1", [{"hit_token_cap": True, "finish_reason": "max_tokens", "output_tokens": 4096}]
        for cut, expected in ((0, "reference"), (60, None)):
            runs = [self.folder("a", range(100), large), self.folder("b", range(140), large, items=ran_out * cut)]
            row = self.evaluate(setups, runs, [["ash", "beech"]])["components"]["mmlu_pro"]["modes"]["paired_v1"]["decisions"][0]
            self.assertEqual((row["change_detected"], row["call"], "budget-specific" in row["budget_label"]), ("loss", expected, bool(cut)))

    def test_every_attempt_needs_a_count_and_every_reply_needs_a_generation(self):
        for counts, reason in [([29], "29 replies for 28 questions"), ([27], "only 27"), ([0], "only 0"),
                               ([], "no attempts"), ([None, 28], "generation count"), ([True, 27], "generation count"),
                               ([-1, 29], "generation count"), ([28.0], "generation count"),
                               ([10, 18], None), ([11, 18], None), ([12, 18], "30 replies for 28 questions")]:
            with self.subTest(counts=counts):
                folder = self.folder("a")
                path = self.work / "store" / folder / "report.json"
                report = json.loads(path.read_text())
                report["attempts"] = [
                    {"started_unix": 100 + n, "wall_seconds": 60.0, "server_logged": None if count is None else {"generations": count}}
                    for n, count in enumerate(counts)]
                path.write_text(json.dumps(report))
                again = path.with_name("rescore.json")
                again.write_text(json.dumps({**json.loads(again.read_text()), "report_sha256": lane._digest(report)}))
                refused = self.evaluate([self.setup_of("ash", "Ash", "a")], [folder], [])["not_counted"]
                if reason is None:
                    self.assertEqual(refused, [])
                else:
                    self.assertEqual(len(refused), 1)
                    self.assertIn(reason, refused[0]["because"])

    def test_authors_parity_comes_from_the_checked_regrade(self):
        folder = self.work / "store" / self.folder("a")
        load = lane._load

        def replace_after_read(path):
            value = load(path)
            if path == folder / "rescore.json":
                path.write_text(json.dumps({**value, "authors_scorer_identical": True}))
            return value

        with mock.patch.object(lane, "_load", side_effect=replace_after_read):
            run = index._read_run(folder, folder.name, {SHA["a"]: self.setup_of("ash", "Ash", "a")})
        self.assertIsNone(run.authors)

    def test_step_counts_are_not_whole_problem_passes(self):
        for scores in ([3, 2, 1], [1, 0]):
            with self.assertRaisesRegex(index.RuleError, "subproblems"):
                index._binary_passes("subproblems", scores)
        self.assertEqual(index._binary_passes("correct", [1, 0, 1]), 5)

    def test_generation_coverage_counts_the_replies_in_each_conversation(self):
        items = [{"reply_tokens": [30, 40]}, {"reply_tokens": [60]}]
        attempts = [{"server_logged": {"generations": 3}}]
        index.check_generations(attempts, items, many_replies=True)
        for count in (2, 4):
            with self.assertRaises(index.RuleError):
                index.check_generations([{"server_logged": {"generations": count}}], items, many_replies=True)
        for bad in ({}, {"reply_tokens": []}, {"reply_tokens": "123"}):
            with self.assertRaises(index.RuleError):
                index.check_generations(attempts, [bad], many_replies=True)

    def test_an_item_that_was_stopped_can_have_left_as_many_generations_as_the_settings_allow_an_item(self):
        items = [{"reply_tokens": [30, 40]}, {"reply_tokens": [60]}]
        for generations, most, fits in ((5, None, True), (6, None, False), (53, 50, True), (54, 50, False)):
            attempts = [{"server_logged": {"generations": generations - 1}}, {"server_logged": {"generations": 1}}]
            with contextlib.nullcontext() if fits else self.assertRaisesRegex(index.RuleError, "asked again"):
                index.check_generations(attempts, items, many_replies=True, most_replies_per_item=most)
        # A run hands over what its own settings name: AutomationBench's do, others' do not.
        for harness, most in (({"name": "h", "turns": 50}, 50), ({"name": "h"}, None)):
            folder = self.work / "store" / self.folder("a", harness=harness)
            with mock.patch.object(index, "check_generations") as check:
                index._read_run(folder, folder.name, {SHA["a"]: self.setup_of("ash", "Ash", "a")})
            self.assertEqual(check.call_args.kwargs["most_replies_per_item"], most)

    def test_a_time_or_count_that_cannot_be_true_is_refused(self):
        setups = [self.setup_of("ash", "Ash", "a")]
        for change in ({"input_tokens": 10 ** 400}, {"seconds": 1e308}, {"seconds": float("inf")}):
            found = self.evaluate(setups, [self.folder("a", items=[change])], [])
            self.assertIn("cannot be true", found["not_counted"][0]["because"], change)
            self.assertEqual(found["components"]["mmlu_pro"]["modes"]["paired_v1"]["setups"], {})

    def test_runs_of_another_panel_or_limit_are_named(self):
        setups = [self.setup_of("ash", "Ash", "a"), self.setup_of("beech", "Beech", "b")]
        runs = [self.folder("a"), self.folder("a"), self.folder("b"), self.folder("b", limit=8192), self.folder("a", panel="mmlu-pro-compare-350-v1")]
        found = self.evaluate(setups, runs, [])
        part = found["components"]["mmlu_pro"]["modes"]["paired_v1"]
        self.assertEqual((part["label"].split(",")[0], sorted(part["not_shown"])), ("mmlu-pro-28-v1", sorted(runs[3:])))
        self.assertNotIn("no repeat", "; ".join(part["gates"]["headroom_and_separation"]["because"]))  # ash was run twice here
        text = "\n".join(index.overview(found))
        for name in runs[3:]:
            self.assertIn("not shown: another panel or reply limit: " + name, text)
        alone = self.evaluate(setups, [self.folder("a"), self.folder("b", limit=8192)], [])["components"]["mmlu_pro"]["modes"]["paired_v1"]
        self.assertIn('missing: ash has no run of mmlu-pro-28-v1 at 8,192 tokens (its other runs are under "not shown")', alone["missing_for_every_gate"])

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
        for name, value in (("evidence", {"evidence_version": index.EVIDENCE_VERSION, "purpose": "pilot", "setups": [self.setup_of("ash", "Ash", "a")], "runs_under": self.gather([self.folder("a")]), "decisions": []}), ("registry", self.registry)):
            (self.work / (name + ".json")).write_text(json.dumps(value))
        arguments = ["index-components", "report", "--evidence", str(self.work / "evidence.json"), "--registry", str(self.work / "registry.json"), "--output", str(self.work / "out.json")]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(arguments), 0)
        self.assertIn("DRAFT", out.getvalue())
        self.assertIsNone(json.loads((self.work / "out.json").read_text())["combined_number"])
        (self.work / "registry.json").write_text("{}")
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(arguments), 2)
        self.assertIn("registry is missing", error.getvalue())


if __name__ == "__main__":
    unittest.main()
