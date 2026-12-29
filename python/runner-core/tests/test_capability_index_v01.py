"""The draft capability-index-v0.1, chosen by name, and `migrate`: two definitions side by side and a saved run under another one.

No model, server or harness runs here. Run folders are made up in the lane's shape, as in test_capability_index.py.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
import capability_index_definition as definition  # noqa: E402
from infergrade import capability_index_batches as batches  # noqa: E402
from infergrade import capability_index_job as index_job  # noqa: E402
from infergrade import capability_index_migrate as migrate  # noqa: E402
from infergrade import cli  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_scicode as scicode  # noqa: E402
from infergrade import public_harness_scoring as scoring  # noqa: E402
from infergrade import public_harness_tau2 as tau2  # noqa: E402
from candidate_16_is_current import setUpModule, tearDownModule  # noqa: E402, F401 - these tests are of that index
import test_capability_index as made  # noqa: E402 - its made-up machine and run folders

CANDIDATE_16 = "capability-index-v1.0-candidate.16"
V01 = definition.DRAFT
FIRST = ["gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench"]
SHORT, LONG = [8192, 32768], [8192, 32768, 65536]
RUNTIME = index.RUNTIMES["cuda"]  # a run of today: `migrate` compares its build with the pinned one
HARNESSES = lane._load(ROOT / "runtime/public_harness/harnesses.json")["harnesses"]


def counted(found, tier):
    return {name: panel for name, panel in found["tiers"][tier]["panels"].items() if found["components"][name]["role"] == "counted"}


class TheDraft(unittest.TestCase):
    def setUp(self):
        self.old, self.new = definition.load(CANDIDATE_16), definition.load(V01)

    def test_nothing_uses_it_by_itself_and_the_definition_it_goes_on_from_is_unchanged(self):
        self.assertEqual((definition.CURRENT, index.INDEX, list(index_job.runnable())), (CANDIDATE_16, CANDIDATE_16, [CANDIDATE_16]))
        self.assertEqual(self.old["sha256"], "fd498df6e31e565ad6250a588e3582af77cb88ebe3ca98d32b9d87fe4c4cba22")
        self.assertEqual((self.new["index"], self.new["state"], list(self.new["tiers"])), (V01, "draft", ["standard", "complete"]))

    def test_its_tiers_count_what_quick_and_standard_count_with_the_same_limits_and_weights(self):
        for tier, before in (("standard", "quick"), ("complete", "standard")):
            self.assertEqual(counted(self.new, tier), counted(self.old, before))
            self.assertEqual(migrate.weights(self.new, tier), migrate.weights(self.old, before))
            self.assertEqual(self.new["reply_limits"]["by_tier"][tier], self.old["reply_limits"]["by_tier"][before])
            for name, panel in counted(self.new, tier).items():
                ids = [migrate.measurement_id(migrate.settings(one, name, panel, part)) for one, part in ((self.new, tier), (self.old, before))]
                self.assertEqual(ids[0], ids[1], name)
        self.assertEqual(self.new["tiers"]["complete"]["panels"], counted(self.new, "complete"))  # nothing that is only shown costs time in a tier
        self.assertNotEqual(migrate.measurement_id(migrate.settings(self.new, "gpqa_diamond", "gpqa-diamond-50-v1", "standard")),
                            migrate.measurement_id(migrate.settings(self.new, "gpqa_diamond", "gpqa-diamond-50-v1", "complete")))  # another last limit

    def test_every_extra_runs_on_request_and_says_what_it_answers(self):
        chosen = [one["component"] for one in self.new["extras"]["choose"]]
        self.assertEqual(chosen, ["mrcr", "bbeh_mini", "scicode", "bfcl_single", "automation_bench", "terminal_bench", "terminal_bench_4"])
        self.assertTrue(all(self.new["components"][name]["role"] != "counted" for name in chosen))
        # What the full tier showed is among them, so nothing that could be asked is lost.
        self.assertLessEqual(set(self.old["tiers"]["full"]["panels"]) - set(self.new["tiers"]["complete"]["panels"]), set(chosen))
        broken = json.loads(json.dumps(self.new))
        broken["extras"]["choose"][0]["component"] = "ifbench"
        self.assertIn("the extra ifbench has to run on request", definition.problem_in(broken, V01))

    def test_its_script_writes_the_committed_file_byte_for_byte(self):
        """The file is made by the script, so a change goes into the script and not into the file."""
        with tempfile.TemporaryDirectory() as folder:
            made = Path(folder) / "made.json"
            done = subprocess.run([sys.executable, str(ROOT / "scripts/make_capability_index_draft.py"), "--output", str(made)], cwd=folder, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(made.read_bytes(), (ROOT / "runtime/capability_index" / (V01 + ".json")).read_bytes())

    def test_it_records_what_this_lane_does(self):
        """When this fails, the lane asks or grades a benchmark in another way than the draft says. While it is a draft, write the new values
        into it. Once a version is published its file stays as it is, and the change is a new version."""
        self.assertEqual(self.new["components"]["tau2_retail"]["asked_with"]["reasoning_history"], tau2.RESOLVES_TO)
        self.assertEqual(self.new["components"]["scicode"]["asked_with"]["reasoning_history"], scicode.HISTORY["sent"])
        for name, one in self.new["components"].items():
            self.assertEqual(one["asked_with"]["harness_lock_sha256"], HARNESSES[one["harness"]]["lock_sha256"], name)
            for panel in {tier["panels"].get(name) for tier in self.new["tiers"].values()} - {None}:
                self.assertEqual(one["asked_with"]["scoring_version"], scoring.version(lane.load_panel(panel)["benchmark"]), name)

    def test_a_tier_is_found_by_what_it_asks_and_not_by_its_name(self):
        self.assertEqual([definition.same_tier(self.old, tier, self.new) for tier in ("quick", "standard", "full")], ["standard", "complete", None])
        self.assertEqual([definition.same_tier(self.new, tier, self.old) for tier in ("standard", "complete")], ["quick", "standard"])
        self.assertEqual(definition.same_tier(definition.load("capability-index-v1.0-candidate.5"), "quick", self.new), None)  # it asked no MMLU-Pro
        self.assertEqual(definition.same_tier(definition.load("capability-index-v1.0-candidate.15"), "full", self.old), "full")


def as_one_definition(folder, other, tier=None):
    """This run's record as if it had been asked under the definition of the other, in the tier that asks the same there."""
    saved = json.loads((folder / "index-run.json").read_text())
    saved["setup"]["definition"] = json.loads((other / "index-run.json").read_text())["setup"]["definition"]
    saved["setup"]["tier"] = tier or saved["setup"]["tier"]
    (folder / "index-run.json").write_text(json.dumps(saved))


class Runs(made.MadeUpRuns):
    """Made-up runs with the settings that the lane records, so that `pool` and `migrate` have what they have for a real one."""

    def report(self, component, panel, limits, share=0.5, **identity):
        found = made.report_of(component, panel, share, limit=limits[0])
        spec = definition.load()["components"][component]
        held = found["identity"]
        held.update(protocol="reference_v1", harness={**held.get("harness", {}), "name": spec["harness"], "lock_sha256": HARNESSES[spec["harness"]]["lock_sha256"]},
                    runner={"scoring_version": scoring.version(lane.load_panel(panel)["benchmark"]), "lane_sha256": "a" * 64},
                    server={"context_tokens": spec.get("context_tokens") or limits[0] + 8192})
        held["limits"] = {**held.get("limits", {}), "output_tokens_per_item": limits[0]}
        if len(limits) > 1:
            held["escalation"] = {"escalates": True, "limits": limits, "ceiling_tokens": limits[-1]}
        if component == "tau2_retail":
            found["reasoning_history"] = {"sent": "harness_default", "resolves_to": "all", "because": None}
        for key, value in identity.items():
            held[key] = value
        return found

    def run_of(self, name, asked, tier, limits=SHORT, components=None, change=None, **more):
        """A finished run of a tier of an index, asked with these reply limits. `change` alters one benchmark's report."""
        with index.working_by(asked):
            panels = {one: panel for one, panel in index.TIERS[tier].items() if components is None or one in components}
            spec = index.DEFINITION["components"]  # an index that asks once names its one limit, and what is many replies keeps its own
            reports = {one: self.report(one, panel, limits if spec[one].get("reply_limit_escalates_to") else [spec[one]["reply_limit_tokens"]]) for one, panel in panels.items()}
            for one, alter in (change or {}).items():
                alter(reports[one])
            return self.made(name, tier, components=components, reports=reports, runtime=RUNTIME, **more)[0]

    def told(self, *words):
        words = words if "--to" in words else (*words, "--to", "v0.1")
        code, said = self.said("migrate", *words, "--json", self.root / "found.json")
        self.assertEqual(code, 0, said)
        return said, json.loads((self.root / "found.json").read_text())


class ChosenByName(Runs):
    def test_describe_and_plan_go_by_the_index_that_the_line_names_and_the_current_one_is_back_after(self):
        code, said = self.said("describe", "--index", V01)
        self.assertEqual((code, said.splitlines()[0]), (0, V01 + " (draft)"))
        for words in ("Tier standard: ", "Tier complete: ", "Extras: ", "  mrcr               Can it find", "the complete tier asks 2 of them", "  OpenAI MRCR        batches of 24, asked by no tier"):
            self.assertIn(words, said)
        self.assertEqual(self.said("describe")[1].splitlines()[0], CANDIDATE_16 + " (candidate)")
        with mock.patch.object(index, "accelerator", lambda: "metal"):
            code, said = self.said("plan", "--index", V01, "--model", "spark-x2.6-4b", "--extras", "mrcr=48,scicode,bfcl_single")
            self.assertEqual((code, "tier standard" in said), (0, True), said)
            for panel in ("gpqa-diamond-50-v1", "livecodebench-v6-30-v1", "mrcr-8needle-32k-48-v1", "scicode-6-v1", "bfcl-single-turn-40-v1"):
                self.assertIn(" %s " % panel, said)
            code, said = self.said("plan", "--index=" + V01, "--model", "spark-x2.6-4b", "--tier", "complete")
            self.assertEqual((code, "tau2-retail-36-v1" in said, "mrcr-8needle" in said), (0, True, False), said)
            code, said = self.said("plan", "--model", "spark-x2.6-4b")
            self.assertEqual((code, "tier quick" in said), (0, True), said)
            for words, sentence in ((("--extras", "ifbench"), "unknown extra: ifbench. There are: mrcr, "), (("--extras", "mrcr=7"), "the extra mrcr takes one of: 24, 48, 98"),
                                    (("--extras", "bfcl_single=3"), "has one size"), (("--batch", "2", "--tier", "complete"), "--batch goes with --tier standard")):
                code, said = self.said("plan", "--index", V01, "--model", "spark-x2.6-4b", *words)
                self.assertEqual((code, sentence in said), (2, True), said)
        self.assertEqual(index.INDEX, CANDIDATE_16)
        code, said = self.said("describe", "--index", "capability-index-v9")
        self.assertEqual((code, "there is no definition of capability-index-v9" in said), (2, True), said)

    def test_the_installed_command_takes_the_same_words(self):
        with mock.patch.object(index, "accelerator", lambda: "cpu"):
            import contextlib
            import io
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.main(["capability-index", "plan", "--index", V01, "--tier", "complete", "--model", "spark-x2.6-4b"])
        self.assertEqual((code, "tier complete" in out.getvalue(), index.INDEX), (0, True, CANDIDATE_16))

    def test_an_agents_extra_is_the_extension(self):
        with index.working_by(V01):
            args = index.argparse.Namespace(extras="terminal_bench, terminal_bench_4=sample_12,automation_bench", extension=None)
            index.add_extras(args)
        self.assertEqual((args.extension, args.automation_bench), (["terminal-bench-2.1:sample_12", "terminal-bench-4.1:sample_12"], "12"))

    def test_batches_begin_with_its_first_tier(self):
        with index.working_by(V01):
            self.assertEqual(index.batch_folder(index.argparse.Namespace(tier="standard"), {"label": "m"}), "index-runs/m-v0.1-standard")
            panels, gone = batches.asked(index.TIERS, 2, None, index.DEFINITION["batches"])
            said = batches.described(index.TIERS, 2, panels, index.DEFINITION["batches"])["words"]
        self.assertEqual((sorted(panels), panels["gpqa_diamond"], gone), (sorted(FIRST), "gpqa-diamond-batch-2-v1", {}))
        self.assertIn("Batch 1 is the standard tier's panel.", said)

    def test_a_run_under_it_records_it_and_its_folder_is_not_continued_as_the_other_standard(self):
        model = self.root / "model.gguf"
        model.write_bytes(b"gguf")
        asked = []

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            component = next(name for name, panel in index.TIERS["standard"].items() if panel == request["panel"])
            asked.append(component)
            folder.mkdir(parents=True)
            report = self.report(component, request["panel"], request["escalation"]["limits"], model={"sha256": "2" * 64})
            (folder / "run.json").write_text(json.dumps({"state": "complete", "identity": {}, "attempts": [{"asked": True}]}))
            made.left_by_the_lane(folder, report, regrade=None)
            return report

        for target, name, value in (
                (index, "accelerator", lambda: "metal"), (index, "prepare", lambda panels, say, cache=None, python=None: {}), (index, "harness_python_problem", lambda *_: None),
                (index, "server_files", lambda *_: {"server": "/s", "server_sha256": "1" * 64, "runtime": RUNTIME}), (index, "model_file", lambda *_: (str(model), "2" * 64)),
                (index, "machine", lambda kind: {"gpus": [], "chip": "test", "system": "Darwin"}), (index, "wait_until_free", lambda say, shared=False: None),
                (lane, "run", lane_run), (lane, "rescore", lambda folder, cache, model_code_on_this_machine=None: made.regraded(folder))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

        def run(*words):
            return self.said("run", "--model", model, "--sampler", "temperature=0.6,top_p=0.95", "--sampler-source", made.CandidateFiveRunTests.SOURCE,
                             "--output", self.root / "run", "--files", self.root / "files", *words)

        code, said = run("--index", V01)
        record, report = (json.loads((self.root / "run" / name).read_text()) for name in ("index-run.json", "index-report.json"))
        self.assertEqual((code, asked, record["setup"]["tier"], record["setup"]["definition"]["index"], report["index"]["index"], report["setup"]["tier"]), (0, FIRST, "standard", V01, V01, "standard"), said)
        for words in (("--tier", "standard"), ("--tier", "standard", "--components", "tau2_retail"), ("--tier", "quick"), ("--index", V01, "--tier", "complete")):
            code, said = run(*words)
            self.assertEqual((code, "holds a run with another setup" in said, asked), (2, True, FIRST), said)
        self.assertEqual((run("--index", V01)[0], asked), (0, FIRST))


class SavedRunsOfBoth(Runs):
    def test_one_word_for_two_tiers_is_read_by_what_was_asked(self):
        draft, older = self.run_of("draft", V01, "standard"), self.run_of("older", CANDIDATE_16, "standard", LONG)
        self.assertEqual((index.read_run(draft)["setup"]["tier"], index.read_run(older)["setup"]["tier"]), ("quick", "standard"))
        with index.working_by(V01):
            seen = index.read_run(draft), index.read_run(older)
        self.assertEqual([one["setup"]["tier"] for one in seen], ["standard", "complete"])
        self.assertEqual([one["index"]["estimated"] for one in seen], [True, False])
        # A report of the draft's own run is the draft's, without naming it. Beside another index's run the current one reads both.
        code, said = self.said("report", "--output", draft)
        self.assertEqual((code, "(%s)" % V01 in said.splitlines()[0], "tier standard" in said, "is read here with" in said), (0, True, True, False), said)
        code, said = self.said("report", "--output", draft, "--index", CANDIDATE_16)
        self.assertEqual((code, "tier quick" in said, "This run was asked under %s and is read here with %s" % (V01, CANDIDATE_16) in said), (0, True, True), said)

    def test_a_quick_run_and_a_standard_run_of_the_draft_are_compared_whole_and_never_one_pool(self):
        first = self.run_of("first", CANDIDATE_16, "quick", label="m")
        again = self.run_of("again", V01, "standard", label="m", seed=2)
        self.said("pool", first, again, "--json", self.root / "pool.json")
        found = json.loads((self.root / "pool.json").read_text())
        self.assertEqual((found["index"], {tuple(part.split(" (")[0] for part in one["differs_in"]) for one in found["separated"]}), (None, {("definition",)}))  # one measurement, asked under two
        self.said("compare", first, again, "--json", self.root / "compare.json")
        self.assertEqual(json.loads((self.root / "compare.json").read_text())["components_used"], FIRST)


class TwoDefinitions(Runs):
    def rows(self, found):
        return {row["component"]: row for row in found["benchmarks"]}

    def test_from_candidate_16_only_names_and_places_change(self):
        said, found = self.told("--from", "candidate.16")
        self.assertEqual((found["tiers"], found["tiers_without_a_counterpart"]), ({"standard": "quick", "complete": "standard"}, ["full"]))
        self.assertEqual([one["same_number"] for one in found["indexes"]], [True, True])
        rows = self.rows(found)
        self.assertEqual({row["status"] for row in rows.values()}, {"same"})
        self.assertEqual(rows["mrcr"]["where"], {"from": ["standard", "full"], "to": ["on request"]})
        self.assertEqual([(part["tier"], part["status"]) for part in rows["mrcr"]["tiers"]], [("complete", "removed")])
        self.assertIn("  standard   is candidate.16's quick. Its index is the same number\n", said)

    def test_a_setting_that_a_file_holds_in_words_alone_is_never_called_the_same(self):
        # candidate.15 changed what tau2 retail sends of the model's own reasoning. The files say so in prose and nowhere else.
        said, found = self.told("--from", "candidate.14", "--to", "candidate.15")
        self.assertEqual({one["tier"]: (one["same_number"], one["only_in_words"]) for one in found["indexes"]},
                         {"quick": (True, []), "standard": (None, ["tau2 retail"]), "full": (None, ["tau2 retail"])})
        self.assertIn("candidate.15: tau2 retail is asked with the benchmark tool's own default for earlier reasoning again", said)
        # candidate.16 changed how runs are matched, and nothing of what is asked.
        said, found = self.told("--from", "candidate.15", "--to", "candidate.16")
        self.assertEqual([one["same_number"] for one in found["indexes"]], [True] * 3)
        self.assertIn("candidate.16: Two runs are matched on a benchmark by every reply limit", said)

    def test_changes_are_said_exactly(self):
        said, found = self.told("--from", "candidate.6", "--to", "candidate.8")
        gpqa = self.rows(found)["gpqa_diamond"]
        self.assertEqual((gpqa["status"], [change["what"] for change in gpqa["tiers"][0]["changed"]]), ("changed", ["reply limits", "asked once with the last limit where the cards hold it"]))
        self.assertIn("standard: reply limits: 8,192 then 16,384 then 32,768 then 65,536, now 8,192 then 32,768 then 65,536", said)
        # Counted where it was only shown, and the weights that follow from it.
        said, found = self.told("--from", "candidate.5", "--to", "candidate.6")
        self.assertEqual([(change["what"], change["from"], change["to"]) for change in self.rows(found)["mmlu_pro"]["changed"] if change["what"] == "role"], [("role", "diagnostic", "counted")])
        standard = next(one for one in found["indexes"] if one["tier"] == "standard")
        self.assertIn("MMLU-Pro: weight 0% before, 12% now", standard["why"])
        # Added, removed, and something that a definition did not know until now: that is a change, never nothing.
        old, new = definition.load(CANDIDATE_16), definition.load(CANDIDATE_16)
        new["components"]["new_one"] = dict(new["components"]["ifbench"], name="New one")
        new["components"]["ifbench"]["examples_shown"] = 5
        new["components"]["tau2_retail"]["asked_with"], old["components"]["tau2_retail"]["asked_with"] = {"reasoning_history": "all"}, {"reasoning_history": "none"}
        rows = self.rows(migrate.diff(old, new))
        self.assertEqual((rows["new_one"]["status"], rows["ifbench"]["status"], rows["ifbench"]["changed"]), ("added", "changed", [{"what": "examples_shown", "from": None, "to": 5}]))
        self.assertEqual((rows["tau2_retail"]["status"], rows["tau2_retail"]["changed"]), ("changed", [{"what": "reasoning_history", "from": "none", "to": "all"}]))
        self.assertEqual({row["status"] for row in migrate.diff(new, old)["benchmarks"] if row["component"] == "new_one"}, {"removed"})
        self.assertEqual([one["same_number"] for one in migrate.diff(old, new)["indexes"]], [False, False, False])


class OneRun(Runs):
    def test_a_quick_run_is_a_whole_standard_run_and_no_part_of_a_complete_one(self):
        folder = self.run_of("quick", CANDIDATE_16, "quick")
        before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
        said, found = self.told(folder)
        run = found["run"]
        self.assertEqual((run["tier"], [one["state"] for one in run["benchmarks"]], run["top_up"]["components"], run["then"]["estimated"]), ("standard", ["carries over"] * 4, [], True))
        self.assertEqual((run["index"]["value"], run["index"]["estimated"]), (index.read_run(folder)["index"]["value"], True))
        self.assertIn("Nothing has to be run again.", said)
        # Complete goes on to 65,536 tokens: every benchmark is another measurement, its score is kept and shown, and the time is a lower bound.
        said, run = self.told(folder, "--tier", "complete")[0], json.loads((self.root / "found.json").read_text())["run"]
        self.assertEqual([one["state"] for one in run["benchmarks"]], ["another measurement"] * 4 + ["not asked in this run"])
        self.assertTrue(all(one["score"] is not None for one in run["benchmarks"][:4]))
        self.assertEqual((run["top_up"]["questions"], run["top_up"]["at_least"], run["top_up"]["without_a_time"]), (100 + 100 + 90 + 90 + 36, True, ["tau2 retail"]))
        self.assertEqual(run["top_up"]["seconds"], sum(round(index.read_run(folder)["components"][at]["wall_seconds"] / part * whole) for at, (part, whole) in enumerate(((50, 100), (50, 100), (30, 90), (30, 90)))))
        self.assertIn("reply limits: 8,192 then 32,768, now 8,192 then 32,768 then 65,536", said)
        self.assertEqual({path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}, before, "it only reads")

    def test_only_what_changed_or_is_missing_has_to_be_asked_and_what_is_beside_is_kept(self):
        def without_reasoning(report):
            report["reasoning_history"] = {"sent": "none", "because": None}

        folder = self.run_of("older", CANDIDATE_16, "standard", LONG, change={"tau2_retail": without_reasoning})
        said, found = self.told(folder)
        run = found["run"]
        self.assertEqual((run["tier"], run["top_up"]["components"], run["top_up"]["questions"], run["then"]), ("complete", ["tau2_retail"], 36, {"estimated": False, "not_measured": []}))
        self.assertEqual([one["component"] for one in run["beside"]], ["mrcr"])
        self.assertIn("another measurement: the model's own earlier reasoning: none, now all", said)
        top_up = "infergrade capability-index run --index %s --model MODEL --tier complete --components tau2_retail --output TOP-UP" % V01
        self.assertEqual((run["top_up"]["commands"], run["top_up"]["one_definition"]), ([top_up], False))
        self.assertIn("`pool` does not put these runs together into one index, because this one was asked under candidate.16. For an index of v0.1 ask every benchmark under it. `compare` sets the runs side by side.", said)
        self.assertNotIn("Its index is then", said)
        # Within one definition that is enough: the new run and the older one together are a whole index, with the new conversations in it and the older ones named apart.
        new = self.run_of("new", V01, "complete", components=("tau2_retail",), label="older")
        as_one_definition(folder, new, "complete")
        self.assertEqual(self.told(folder)[1]["run"]["top_up"]["commands"], [top_up, "infergrade capability-index pool TOP-UP %s" % folder.resolve()])
        self.said("pool", new, folder, "--json", self.root / "pool.json")
        pooled = json.loads((self.root / "pool.json").read_text())
        self.assertEqual((pooled["index"]["estimated"], sorted(pooled["index"]["components_counted"])), (False, sorted([*FIRST, "tau2_retail"])))

    def test_missing_questions_of_the_same_measurement_are_asked_as_batches(self):
        # Where Complete asked with Standard's limits, a Standard run would be the first part of a Complete one.
        folder = self.run_of("quick", CANDIDATE_16, "quick")
        found = definition.load(V01)
        found["reply_limits"]["by_tier"]["complete"] = found["reply_limits"]["by_tier"]["standard"]
        self.addCleanup(index.use, definition.load())
        index.use(found)
        run = migrate.worth(index, folder, "complete")
        self.assertEqual([(one["state"], one["to_ask"]) for one in run["benchmarks"]],
                         [("carries over, 50 of 100 questions", 50)] * 2 + [("carries over, 30 of 90 questions", 60)] * 2 + [("not asked in this run", 36)])
        self.assertEqual([line.split(" --model MODEL ")[-1] for line in run["top_up"]["commands"][:3]],
                         ["--tier complete --components tau2_retail --output TOP-UP", "--tier standard --batch 2 --components gpqa_diamond,mmlu_pro,ifbench,livecodebench --output TOP-UP-2",
                          "--tier standard --batch 3 --components ifbench,livecodebench --output TOP-UP-3"])

    def test_a_result_carries_over_exactly_where_pool_takes_the_two_together(self):
        now = self.run_of("now", V01, "standard", components=("gpqa_diamond",), label="m")
        changes = {"nothing": lambda report: None, "scoring": lambda report: report["identity"]["runner"].update(scoring_version=7),
                   "harness": lambda report: report["identity"]["harness"].update(lock_sha256="b" * 64), "limits": lambda report: report["identity"]["escalation"].update(limits=[8192, 16384, 32768]),
                   "no scoring version": lambda report: report["identity"]["runner"].pop("scoring_version")}
        for name, change in changes.items():
            older = self.run_of(name, CANDIDATE_16, "quick", components=("gpqa_diamond",), label="m", seed=2, change={"gpqa_diamond": change})
            state = self.told(older)[1]["run"]["benchmarks"][0]["state"]
            as_one_definition(older, now, "standard")  # `pool` takes no two definitions together, and what else it goes by is what carries over
            self.said("pool", now, older, "--json", self.root / "pool.json")
            together = len(json.loads((self.root / "pool.json").read_text())["components"][0]["runs"]) == 2
            self.assertEqual((state == "carries over", together), (name == "nothing",) * 2, name)

    def test_what_it_refuses(self):
        folder = self.run_of("quick", CANDIDATE_16, "quick")
        for words, sentence in (((folder, "--to", "v0.1", "--tier", "full"), "has no tier full. It has: standard, complete"), (("--tier", "standard"), "--tier goes with a run folder"),
                                (("--to", "v7"), "there is no definition of capability-index-v7"), ((self.root / "nothing",), "there is no index run in")):
            code, said = self.said("migrate", *words)
            self.assertEqual((code, sentence in said, index.INDEX), (2, True, CANDIDATE_16), said)


if __name__ == "__main__":
    unittest.main()
