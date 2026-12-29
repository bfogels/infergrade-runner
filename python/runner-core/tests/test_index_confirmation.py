"""Evidence that was kept back may be used only after the reviewed rules and claims are written down."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import io
import json
import os
import unittest
from unittest import mock

import test_index_components as shared
from infergrade import cli
from infergrade import index_components as index
from infergrade import index_confirmation as confirm
from infergrade import public_harness as lane


PANEL = "mmlu-pro-compare-1000-v1"


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.files = shared.FileTests()  # only its builders
        self.addCleanup(self.files.doCleanups)
        self.files.setUp()
        self.work, self.registry = self.files.work, self.files.registry
        self.spec = shared.simulation.reviewed_spec()
        for part in self.spec["components"]:
            if part["id"] == "mmlu_pro":
                part["planned_panel"], part["reply_limit_tokens"] = {"panel_id": "mmlu-pro-compare-1000-v1", "items": 1000}, 4096
        next(question for question in self.spec["open_questions"] if question["id"] == "mmlu_pro_panel")["decision"] = "mmlu-pro-compare-1000-v1"
        self.spec = shared.sealed(self.spec)
        families = ("Cedar", "Doum", "Elm", "Fir")
        setups = [self.files.setup_of("%s%s" % (family.lower(), size), family, letter, size=size) for size, letters in (("-4B", "abcd"), ("-30B", "ef")) for family, letter in zip(families, letters)]
        setups += [{**setups[0], "setup": "cedar-4B-q8", "quant": "Q8", "model_sha256": "1" * 64}, {**setups[0], "setup": "elm-30B", "family": "Elm", "checkpoint": "Elm-30B", "strong": True, "model_sha256": "2" * 64},
                   {**setups[0], "setup": "cedar-4B-q2", "quant": "Q2", "model_sha256": "4" * 64}, {**setups[0], "setup": "fir-30B", "family": "Fir", "checkpoint": "Fir-30B", "strong": True, "model_sha256": "3" * 64}]
        self.plan = {"plan_version": confirm.PLAN_VERSION, "setups": setups, "runs": [self.planned(setup["setup"]) for setup in setups], "decisions": [["cedar-4B", "doum-4B"], ["elm-4B", "fir-4B"], ["cedar-4B-q8", "cedar-4B"], ["cedar-4B-q8", "cedar-4B-q2"]],
                     "claims": [{"component": "mmlu_pro", "reference": "cedar-4B", "candidate": "doum-4B", "says": "detects_difference"},
                                {"component": "mmlu_pro", "reference": "elm-4B", "candidate": "fir-4B", "says": "detects_difference"},
                                {"component": "mmlu_pro", "reference": "cedar-4B-q8", "candidate": "cedar-4B", "says": "no_loss_beyond_margin", "control": "cedar-4B-q2"}]}
        environment = mock.patch.dict(os.environ, {"INFERGRADE_RUNNER_OUTPUT_ROOT": str(self.work / "state")})
        environment.start()
        self.addCleanup(environment.stop)

    @staticmethod
    def planned(setup, seeds=(1,), repeats=0):
        return {"component": "mmlu_pro", "setup": setup, "seeds": list(seeds), "repeats": repeats}

    def record(self, spec=None, registry=None, plan=None, now=10):
        return confirm.record(spec or self.spec, registry or self.registry, plan or self.plan, now)

    def open(self, kind="family", name="Cedar", now=20, why="the plan is recorded", **other):
        return confirm.open_evidence(other.get("spec", self.spec), other.get("registry", self.registry), other.get("plan", self.plan), kind, name, why, now)

    def evaluate(self, runs, **other):
        evidence = {"evidence_version": index.EVIDENCE_VERSION, "purpose": "confirmation", "runs_under": self.files.gather(runs)}
        return confirm.evaluate(other.get("spec", self.spec), other.get("registry", self.registry), evidence, self.work, other.get("plan", self.plan))

    def test_a_draft_cannot_be_recorded_and_nothing_opens_before_a_record(self):
        with self.assertRaisesRegex(index.RuleError, "is a draft. Nothing can be frozen"):
            self.record(index.load_spec())
        self.assertFalse(confirm.log_path().exists())
        with self.assertRaisesRegex(index.RuleError, "no digest of the specification is recorded"):
            self.open()
        with self.assertRaisesRegex(index.RuleError, "no digest of the specification is recorded"):
            self.evaluate([self.files.folder("a")])

    def test_the_shipped_draft_is_refused_on_the_command_line(self):
        for name, value in (("registry", self.registry), ("plan", self.plan)):
            (self.work / (name + ".json")).write_text(json.dumps(value))
        common = ["--registry", str(self.work / "registry.json"), "--plan", str(self.work / "plan.json")]
        for action, expected in ((["record"], "is a draft"), (["open", "--kind", "family", "--name", "Cedar", "--why", "x"], "no digest")):
            with contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(cli.main(["index-components", *action, *common]), 2)
            self.assertIn(expected, error.getvalue())

    def test_the_record_holds_for_exactly_these_files(self):
        written = self.record()
        self.assertEqual((written["spec_sha256"], written["claims"]), (self.spec["spec_sha256"], 3))
        self.assertAlmostEqual(written["alpha_per_claim"], 0.05 / 3)  # one budget for every claim together
        looser = shared.sealed(self.spec)
        looser["rules"]["margins"]["same_checkpoint"]["value"] = 0.2
        fewer = {**self.plan, "claims": self.plan["claims"][:1]}
        other = copy.deepcopy(self.registry)
        other["families"][0]["use"] = "confirmation"
        for change, word in (({"spec": shared.sealed(looser)}, "specification"), ({"plan": fewer}, "plan"), ({"registry": other}, "registry")):
            with self.assertRaisesRegex(index.RuleError, "the %s changed after it was recorded" % word):
                self.open(**change)

    def test_opening_and_judgment_bind_the_resolved_panels(self):
        spec = copy.deepcopy(self.spec)
        shared.part_of(spec, "mmlu_pro")["rerun_panel"] = "mmlu-pro-compare-350-v1"
        spec = shared.sealed(spec)
        self.record(spec=spec)
        self.open(spec=spec)
        original = lane.load_panel
        for changed in (PANEL, "mmlu-pro-28-v1", "mmlu-pro-compare-350-v1"):
            def load(name):
                panel = original(name)
                if name == changed:
                    panel["dataset"]["revision"] = "0" * 40
                return panel

            with self.subTest(panel=changed), mock.patch.object(lane, "load_panel", side_effect=load), mock.patch.object(confirm, "_append"):
                with self.assertRaisesRegex(index.RuleError, "panel"):
                    self.open(name="Doum", spec=spec)
                with self.assertRaisesRegex(index.RuleError, "panel"):
                    self.evaluate([], spec=spec)
        self.open(name="Doum", spec=spec)

    def test_only_the_rerun_panel_needs_fresh_questions(self):
        spec = copy.deepcopy(self.spec)
        part = shared.part_of(spec, "mmlu_pro")
        part.update(panels_seen_in_pilot=[PANEL], rerun_panel="mmlu-pro-28-v1")
        spec = shared.sealed(spec)
        written = self.record(spec=spec)
        self.assertEqual(set(written["panel_digests"]), {PANEL, part["rerun_panel"]})
        self.open("questions", "mmlu_pro", spec=spec)
        with self.assertRaisesRegex(index.RuleError, "ALREADY SEEN"):
            self.record(spec=spec)

    def test_a_record_without_panel_digests_cannot_open_evidence(self):
        written = self.record()
        written.pop("panel_digests")
        confirm.log_path().write_text(json.dumps(written) + "\n")
        with self.assertRaisesRegex(index.RuleError, "recorded panel definitions"):
            self.open()

    def test_record_refuses_the_wrong_panel_or_question_count(self):
        original = lane.load_panel
        for change in ({"benchmark": "ifbench"}, {"item_ids": ["one"]}):
            with self.subTest(change=change), mock.patch.object(lane, "load_panel", side_effect=lambda name: {**original(name), **change}):
                with self.assertRaisesRegex(index.RuleError, "panel"):
                    self.record()
        self.assertFalse(confirm.log_path().exists())

    def test_openings_are_logged_once_and_a_changed_log_is_noticed(self):
        self.record()
        self.open()
        self.open(name="Doum", now=21)
        self.assertEqual([line.get("name") for line in confirm.read_log(confirm.log_path())], [None, "Cedar", "Doum"])
        for kind, name, problem in (("family", "Cedar", "already open"), ("family", "Ash", "does not need"), ("questions", "ifbench", "does not need"), ("questions", "mmlu_pro", "does not need")):
            with self.assertRaisesRegex(index.RuleError, problem):
                self.open(kind, name, 22)
        path = confirm.log_path()
        lines = path.read_text().splitlines()
        for changed in (lines[1:], [lines[0], lines[2]], [lines[0].replace("10", "5", 1), *lines[1:]]):
            path.write_text("\n".join(changed) + "\n")
            with self.assertRaisesRegex(index.RuleError, "was changed"):
                confirm.read_log(path)

    def test_a_second_record_does_not_make_seen_evidence_fresh(self):
        self.record()
        self.record(now=11)  # nothing was opened yet
        self.open()
        for plan in (self.plan, {**self.plan, "claims": self.plan["claims"][:1]}):
            with self.assertRaisesRegex(index.RuleError, "ALREADY SEEN, NOT FRESH: Cedar was opened under an earlier record"):
                self.record(plan=plan, now=30)

    def test_a_new_family_name_does_not_make_its_models_fresh(self):
        self.record()
        self.open()
        renamed = {**self.plan, "setups": [{**setup, "family": "Cedar-v2"} if setup["family"] == "Cedar" else setup for setup in self.plan["setups"]]}
        registry = {**self.registry, "families": [{**entry, "family": "Cedar-v2"} if entry["family"] == "Cedar" else entry for entry in self.registry["families"]]}
        with self.assertRaisesRegex(index.RuleError, "ALREADY SEEN, NOT FRESH: Cedar was opened"):
            self.record(plan=renamed, registry=registry, now=30)
        opened = confirm.read_log(confirm.log_path())[-1]
        self.assertEqual((opened["checkpoints"], len(opened["model_sha256"])), (["cedar-30b", "cedar-4b"], 4))

    def test_openings_cannot_predate_the_record(self):
        self.record(now=150)
        for value in (20, float("nan"), float("inf"), 10 ** 400):
            with self.subTest(value=value), self.assertRaisesRegex(index.RuleError, "time"):
                self.open(now=value)
        self.assertEqual(len(confirm.read_log(confirm.log_path())), 1)
        self.open(now=151)
        path = confirm.log_path()
        lines = path.read_text().splitlines()
        last = json.loads(lines[-1])
        for value in (20, float("nan"), None):
            path.write_text(lines[0] + "\n" + json.dumps({**last, "unix": value}) + "\n")
            with self.subTest(value=value), self.assertRaisesRegex(index.RuleError, "time"):
                confirm.read_log(path)

    def test_invalid_attempt_time_never_enters_confirmation(self):
        self.record()
        self.open()
        self.open(name="Doum")
        a = self.files.folder("a", panel=PANEL)
        for value in (None, float("nan"), float("inf"), True, -1, "101", 10 ** 400, "backwards"):
            b = self.files.folder("b", range(300), panel=PANEL)
            folder = self.work / "store" / b
            report, again = lane._load(folder / "report.json"), lane._load(folder / "rescore.json")
            if value == "backwards":
                report["attempts"].append({"started_unix": 50, "wall_seconds": 10, "server_logged": {"generations": 1}})
            else:
                report["attempts"][0]["started_unix"] = value
            again["report_sha256"] = lane._digest(report)
            (folder / "report.json").write_text(json.dumps(report))
            (folder / "rescore.json").write_text(json.dumps(again))
            with self.subTest(value=value):
                found = self.evaluate([a, b])
                self.assertEqual(found["claims"][0]["result"], "not_run")
                self.assertIn("time", found["not_counted"][0]["because"])

    def test_confirmation_rejects_invalid_attempt_charges_without_losing_retry_history(self):
        self.record()
        self.open()
        self.open(name="Doum")
        a = self.files.timed_folder("a", [(100, 55)], panel=PANEL)
        for attempts, result in (([(101, 0), (101, 60)], "holds_as_loss"), ([(101, ...)], "holds_as_loss"),
                                 ([(101, True)], "not_run"), ([(101, 10**400)], "not_run"),
                                 ([(101, 1), (102, 60)], "not_run"), ([(100, 0), (101, 55)], "not_run"),
                                 ([(15, 0), (101, 55)], "not_run")):
            with self.subTest(attempts=attempts):
                b = self.files.timed_folder("b", attempts, panel=PANEL, wrong=range(300))
                found = self.evaluate([a, b])
                self.assertEqual(found["claims"][0]["result"], result)
                self.assertEqual(bool(found["not_counted"]), result == "not_run")

    def test_a_run_counts_only_after_its_family_was_opened(self):
        self.record(now=10)
        runs = [self.files.folder("a", panel=PANEL), self.files.folder("b", range(300), panel=PANEL)]  # they start at 100 and 101
        self.open(now=20)
        self.open(name="Doum", now=101.5)
        found = self.evaluate(runs)
        self.assertEqual([(entry["run"], "before Doum was opened" in entry["because"]) for entry in found["not_counted"]], [(runs[1], True)])
        self.assertEqual([claim["result"] for claim in found["claims"]], ["not_run"] * 3)
        found = self.evaluate([runs[0], self.files.folder("b", range(300), panel=PANEL)])  # starts at 102
        self.assertEqual([claim["result"] for claim in found["claims"]], ["holds_as_loss", "not_run", "not_run"])
        self.assertAlmostEqual(found["claims"][0]["alpha"], 0.05 / 3)
        self.assertEqual((found["specification"]["frozen"], found["combined_number"]), (True, None))

    def reference_spec(self):
        thinking = shared.sealed(self.spec, confirmation_mode="reference_v1")
        next(question for question in thinking["open_questions"] if question["id"] == "mode")["decision"] = "reference_v1"
        return shared.sealed(thinking)

    def test_planned_seeds_must_be_possible_for_the_protocol(self):
        for seeds in ((2,), (1, 2), (0, 1, 2), (1, 2, lane.MAX_SEED + 1)):
            spec = self.spec if len(seeds) < 3 else self.reference_spec()
            plan = {**self.plan, "runs": [self.planned(setup["setup"], seeds) for setup in self.plan["setups"]]}
            with self.subTest(seeds=seeds), self.assertRaisesRegex(index.RuleError, "seeds allowed"):
                self.record(spec=spec, plan=plan)

    def test_a_planned_seed_that_is_missing_keeps_the_claim_open(self):
        self.spec = self.reference_spec()
        plan = {**self.plan, "runs": [self.planned(setup["setup"], (1, 2, 3)) for setup in self.plan["setups"]]}
        self.record(plan=plan)
        self.open(plan=plan)
        self.open(name="Doum", plan=plan)
        def draw(seed, a, b):
            return [self.files.folder(letter, range(missed), panel=PANEL, protocol="reference_v1", seed=seed)
                    for letter, missed in (("a", a), ("b", b))]
        first = draw(1, 0, 300)
        both = self.evaluate(first + draw(2, 300, 0) + draw(3, 150, 150), plan=plan)["claims"][0]
        self.assertEqual((both["result"], both["because"]), ("unresolved", []))  # the seeds disagree
        one = self.evaluate(first, plan=plan)["claims"][0]
        self.assertEqual((one["as_graded"], one["result"]), ("holds_as_loss", "unresolved"))
        self.assertIn("cedar-4B, seed 2: 0 of 1 planned runs", one["because"])

    def test_planned_models_that_are_missing_are_named_and_nothing_passes(self):
        self.record()
        self.open()
        found = self.evaluate([self.files.folder("a", panel=PANEL)])
        part = found["components"]["mmlu_pro"]["modes"]["paired_v1"]
        self.assertEqual({gate["result"] for gate in part["gates"].values()}, {index.OPEN})
        self.assertEqual(sum(reason.startswith("missing: ") for reason in part["missing_for_every_gate"]), len(self.plan["setups"]) - 1)

    def files_claim(self, cut=0, control=range(330), candidate=range(250), control_items=(), says=None, extra=(), refused=False):
        """Q8 against Q4 of one kept-back model on the 1,000 questions, with a low-bit control. Returns that claim."""
        shared.SHA.update({digit: digit * 64 for digit in "14"})
        plan = {**self.plan, "runs": [self.planned(setup["setup"], repeats=len(extra) if setup["setup"] == "cedar-4B-q8" else 0) for setup in self.plan["setups"]]}
        if says:
            plan["claims"] = [{"component": "mmlu_pro", "reference": "cedar-4B-q8", "candidate": "cedar-4B", "says": says}]
        self.record(plan=plan)
        self.open(plan=plan)
        same = dict(panel="mmlu-pro-compare-1000-v1", server={"chat_template_sha256": "same", "gpu_layers_offloaded": 32, "gpu_layers_total": 32})
        ran_out = {"hit_token_cap": True, "finish_reason": "max_tokens", "output_tokens": 4096}
        runs = [self.files.folder("1", range(250), **same), self.files.folder("a", candidate, items=[ran_out] * cut, **same)]
        runs += [] if control is None else [self.files.folder("4", control, items=[ran_out] * len(control_items), **same)]
        runs += [self.files.folder("1", wrong, **same) for wrong in extra]
        runs += [self.files.folder("a", candidate, seal=False, **same)] if refused else []
        found = self.evaluate(runs, plan=plan)
        self.assertEqual(found["claims"][-1]["component_standing"], index.OPEN)  # a claim about two files admits no component
        return found["claims"][-1], "\n".join(index.overview(found))

    def test_a_refused_run_keeps_the_claim_open(self):
        """The candidate has a clean run and one that cannot be counted. Leaving the second one unsaid would hide it."""
        claim, text = self.files_claim(refused=True)
        self.assertEqual((claim["as_graded"], claim["result"]), ("holds", "unresolved"))
        self.assertIn("was not counted: the report is not the one that was regraded", claim["because"][0])
        self.assertIn("not counted: run-", text)

    def test_no_loss_holds_only_with_a_control_that_shows_one(self):
        for control, result, word in ((range(330), "holds", None), (None, "unresolved", "has not run"), (range(252), "unresolved", "may be too blunt")):
            with self.subTest(word):
                self.setUp()
                claim, text = self.files_claim(control=control)
                self.assertEqual((claim["as_graded"], claim["result"]), ("holds", result))
                self.assertIn(word or "holds", "; ".join(claim["because"]) if word else text)

    def test_a_claim_that_hangs_on_cut_off_replies_does_not_hold(self):
        """50 of 1,000 cut-off replies look harmless at 0.57 points, but counted as lost they are a loss."""
        claim, text = self.files_claim(cut=50)
        self.assertEqual((claim["as_graded"], claim["result"]), ("holds", "depends_on_the_reply_limit"))
        self.assertEqual(claim["cut_off_check"]["cut_off_in_either"], 50)
        self.assertEqual(claim["cut_off_check"]["cut_off_counted_as_lost"]["verdict"], "damage_beyond_margin")
        self.assertIn("budget-specific", claim["budget_label"])
        self.assertIn("depends on the reply limit", text)

    def test_a_control_that_hangs_on_cut_off_replies_is_none(self):
        claim, _ = self.files_claim(control_items=range(90), control=range(300))
        self.assertEqual((claim["result"], claim["because"]), ("unresolved", ["the control cedar-4B-q2 shows a loss only at this reply limit"]))

    def test_new_models_and_new_questions_are_counted_apart(self):
        claim, text = self.files_claim()
        self.assertEqual((claim["new_model_family"], claim["questions"], claim["changed_in_repeat"]), (True, {"asked": 1000, "kept_back": 0}, None))
        self.assertIn("new model family | kept-back questions: 0 of 1000", text)
        self.setUp()
        claim, _ = self.files_claim(extra=[range(240)])
        self.assertEqual(claim["changed_in_repeat"], {"setup": "cedar-4B-q8", "share": 0.01})

    def test_an_improvement_is_not_claimed_on_questions_the_pilot_saw(self):
        claim, _ = self.files_claim(candidate=range(150), says="detects_difference")
        self.assertEqual((claim["as_graded"], claim["result"]), ("holds_as_gain", "unresolved"))
        self.assertIn("only 0 of 1000 were", claim["because"][0])

    def test_a_claim_of_no_loss_names_its_control_beforehand(self):
        claim = self.plan["claims"][-1]
        bare = {name: value for name, value in claim.items() if name != "control"}
        for changed, problem in ((bare, "missing: control"), ({**claim, "control": "doum-4B"}, "third file of the reference's model"), ({**claim, "control": "cedar-4B"}, "third file")):
            with self.assertRaisesRegex(lane.HarnessError, problem):
                self.record(plan={**self.plan, "claims": [changed]})

    def test_questions_that_are_kept_back_need_their_own_opening(self):
        self.assertEqual(confirm.questions_kept_back(self.spec, "mmlu_pro", lane.load_panel("mmlu-pro-28-v1")["item_ids"]), 0)
        self.assertEqual(confirm.questions_kept_back(self.spec, "mmlu_pro", ["new"]), 1)
        self.assertEqual(confirm.questions_kept_back(self.spec, "not-in-the-rules", ["new"]), 1)
        fresh = shared.made_run(0, "mmlu_pro", "new-questions", family="Cedar", started=(50,))
        opened = {("family", "Cedar"): 20}
        self.assertIn("before mmlu_pro was opened", confirm.too_early(self.spec, opened, [fresh])["run"])
        self.assertEqual(confirm.too_early(self.spec, {**opened, ("questions", "mmlu_pro"): 40}, [fresh]), {})
        self.assertIn("kept back", confirm.set_aside(self.spec, [fresh])["run"])
        spec = shared.sealed(self.spec)
        shared.part_of(spec, "mmlu_pro")["panels_seen_in_pilot"] = []
        spec = shared.sealed(spec)
        self.record(spec=spec)
        self.open("questions", "mmlu_pro", spec=spec)

    def test_pilot_and_confirmation_never_mix(self):
        pilot = [self.files.setup_of("ash", "Ash", "a")]
        kept = [self.files.setup_of("cedar", "Cedar", "a")]
        self.files.evaluate(pilot, [self.files.folder("a")], [])
        with self.assertRaisesRegex(index.RuleError, "Cedar-4B is kept for confirmation and cannot be used in the pilot"):
            self.files.evaluate(kept, [self.files.folder("a")], [])
        with self.assertRaisesRegex(index.RuleError, "Ash-4B is a pilot model and cannot serve as confirmation"):
            self.record(plan={**self.plan, "setups": [{**pilot[0], "model_sha256": "9" * 64}, *self.plan["setups"]]})
        with self.assertRaisesRegex(index.RuleError, "cannot also serve as confirmation"):
            confirm.check_registry({**self.registry, "families": self.registry["families"] + [{**self.registry["families"][0], "use": "confirmation"}]})
        with self.assertRaisesRegex(index.RuleError, "not in the registry as listed"):
            self.files.evaluate([self.files.setup_of("oak", "Oak", "a")], [], [])
    def test_a_plan_is_big_enough_and_every_claim_can_succeed(self):
        with self.assertRaisesRegex(index.RuleError, "too few for its gates: 6 of 8 checkpoints, 0 of 2 strong"):
            small = [setup for setup in self.plan["setups"] if not setup["strong"]] + [{**self.plan["setups"][1], "setup": "x%d" % n, "checkpoint": "Doum-%d" % n, "model_sha256": str(n) * 64} for n in (5, 6)]
            families = [entry if entry["family"] != "Doum" else {**entry, "checkpoints": entry["checkpoints"] + [{"checkpoint": "Doum-%d" % n, "strong": False} for n in (5, 6)]} for entry in self.registry["families"]]
            self.record(plan={**self.plan, "setups": small, "runs": [self.planned(setup["setup"]) for setup in small]}, registry={**self.registry, "families": families})
        with self.assertRaisesRegex(index.RuleError, "at least 3 different seeds"):
            self.record(spec=self.reference_spec())
        with self.assertRaisesRegex(index.RuleError, "no run of mmlu_pro"):
            self.record(plan={**self.plan, "runs": self.plan["runs"][1:]})
        claims = [{"component": name, "reference": "cedar-4B-q8", "candidate": "cedar-4B", "says": "no_loss_beyond_margin", "control": "cedar-4B-q2"} for name in ("ifbench", "mmlu_pro")]
        names = [setup["setup"] for setup in self.plan["setups"]]
        pairs = [[one, two] for place, one in enumerate(names) for two in names[place + 1:] if one[:8] != two[:8]][:22]
        every = [{**self.planned(setup), "component": name} for setup in names for name in ("mmlu_pro", "ifbench")]
        many = {**self.plan, "runs": every, "decisions": [["cedar-4B-q8", "cedar-4B"], ["cedar-4B-q8", "cedar-4B-q2"], *pairs], "claims": claims + [{"component": "mmlu_pro", "reference": one, "candidate": two, "says": "detects_difference"} for one, two in pairs]}
        self.assertEqual(len(many["claims"]), 24)
        with self.assertRaisesRegex(index.RuleError, "with 24 claims, ifbench cannot rule out a loss of 3 points even if nothing changes: it has 300 questions and needs 307"):
            self.record(plan=many)
        with self.assertRaisesRegex(index.RuleError, "may appear once"):
            self.record(plan={**self.plan, "claims": self.plan["claims"][:1] * 2})
        with self.assertRaisesRegex(index.RuleError, "at least one claim"):
            self.record(plan={**self.plan, "claims": []})


if __name__ == "__main__":
    unittest.main()
