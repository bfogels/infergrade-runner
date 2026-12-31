"""The second draft of index v0.1: the tiers keep the ids that are stored and sent, and have names that a person reads.

What can go wrong with it is one thing above all: `standard` is the name of the short tier and the id of the long one. So `--tier` takes
ids, `--tier-name` takes names, and the word that is both is refused by `--tier`. No model runs here.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import io
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
import capability_index_batch as batch  # noqa: E402
import capability_index_definition as definition  # noqa: E402
from infergrade import capability_index_deliver as deliver  # noqa: E402
from infergrade import capability_index_job as index_job  # noqa: E402
from infergrade import capability_index_migrate as migrate  # noqa: E402
from infergrade import cli  # noqa: E402
from infergrade import experimental_jobs as jobs  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from candidate_16_is_current import setUpModule, tearDownModule  # noqa: E402, F401 - these tests are of that index
import test_capability_index as made  # noqa: E402
import test_capability_index_v01 as v01  # noqa: E402 - its made-up runs with the settings that the lane records

CANDIDATE_16, V01, STABLE = v01.CANDIDATE_16, definition.DRAFT, definition.DRAFT_STABLE_IDS
SHORT_TIER, LONG_TIER = "gpqa-diamond-50-v1", "gpqa-diamond-100-v1"  # what tells the two workloads apart in any output


def parsed(*words):
    """A command line as `infergrade capability-index` reads it: its namespace, and what it said."""
    said = io.StringIO()
    with contextlib.redirect_stderr(said), contextlib.redirect_stdout(said):
        try:
            parser = index.argparse.ArgumentParser()
            named = index.named_index(words)
            with index.working_by(named):
                index.add_arguments(parser, bool(named))
            return parser.parse_args(list(words)), said.getvalue()
        except SystemExit:
            return None, said.getvalue()


class TwoDrafts(unittest.TestCase):
    def setUp(self):
        self.old, self.first, self.second = (definition.load(name) for name in (CANDIDATE_16, V01, STABLE))

    def test_they_ask_the_same_questions_under_the_same_limits_tier_for_tier(self):
        self.assertEqual([(tier, one["name"]) for tier, one in self.second["tiers"].items()], [("quick", "Standard"), ("standard", "Complete")])
        for theirs, mine in (("standard", "quick"), ("complete", "standard")):
            self.assertEqual(self.first["tiers"][theirs]["panels"], self.second["tiers"][mine]["panels"])
            self.assertEqual(self.first["reply_limits"]["by_tier"][theirs], self.second["reply_limits"]["by_tier"][mine])
            self.assertEqual(migrate.weights(self.first, theirs), migrate.weights(self.second, mine))
            for name, panel in self.second["tiers"][mine]["panels"].items():
                self.assertEqual(migrate.settings(self.first, name, panel, theirs), migrate.settings(self.second, name, panel, mine), name)
        same = set(self.first) - {"index", "changes", "tiers", "batches", "reply_limits", "sha256"}
        self.assertEqual({key: self.first[key] for key in same}, {key: self.second[key] for key in same})  # every benchmark, extra and rule, word for word
        self.assertEqual((self.first["succeeds"], self.second["succeeds"]), (CANDIDATE_16, CANDIDATE_16))

    def test_the_stored_ids_mean_what_they_meant(self):
        for tier in self.second["tiers"]:
            self.assertEqual(definition.same_tier(self.old, tier, self.second), tier)
            self.assertEqual(definition.same_tier(self.second, tier, self.old), tier)
        self.assertEqual((definition.first_tier(self.second), definition.larger_tier(self.second)), ("quick", "standard"))
        self.assertIsNone(definition.same_tier(self.old, "full", self.second))

    def test_the_script_writes_both_files_byte_for_byte_and_no_candidate_was_touched(self):
        with tempfile.TemporaryDirectory() as folder:
            for words, name in (((), V01), (("--stable-ids",), STABLE)):
                done = subprocess.run([sys.executable, str(ROOT / "scripts/make_capability_index_draft.py"), *words, "--output", folder + "/made.json"], cwd=folder, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual((Path(folder) / "made.json").read_bytes(), (definition.FOLDER / (name + ".json")).read_bytes(), name)
        self.assertEqual((definition.CURRENT, self.old["sha256"]), (CANDIDATE_16, "fd498df6e31e565ad6250a588e3582af77cb88ebe3ca98d32b9d87fe4c4cba22"))

    def test_names_are_all_there_and_all_different_or_none_is(self):
        for change in (lambda tiers: tiers["quick"].pop("name"), lambda tiers: tiers["quick"].update(name="complete"), lambda tiers: tiers["quick"].update(name="A tier")):
            broken = json.loads(json.dumps(self.second))
            change(broken["tiers"])
            self.assertIn("either no tier has a name, or each has one of its own", definition.problem_in(broken, STABLE))


class WhatAPersonTypes(v01.Runs):
    def plan(self, *words):
        with mock.patch.object(index, "accelerator", lambda: "metal"):
            return self.said("plan", "--model", "spark-x2.6-4b", *words)

    def test_standard_is_the_short_tier_under_either_draft_and_complete_the_long_one(self):
        def panels(said):
            return [word for word in said.split() if word.endswith("-v1")]

        for word, there, not_there in (("standard", SHORT_TIER, LONG_TIER), ("complete", LONG_TIER, SHORT_TIER)):
            both = [self.plan("--index", name, option, word) for name, option in ((V01, "--tier"), (STABLE, "--tier-name"))]
            self.assertEqual([code for code, _ in both], [0, 0], both)
            self.assertEqual(panels(both[0][1]), panels(both[1][1]))
            for _, said in both:
                self.assertEqual((" %s " % there in said, " %s " % not_there in said), (True, False), said)
            self.assertIn("tier %s, on metal" % word.capitalize(), both[1][1])
        # Without a tier: the short one, under every index. And candidate.16 is as it was.
        self.assertTrue(all(" %s " % SHORT_TIER in self.plan(*words)[1] for words in ((), ("--index", V01), ("--index", STABLE))))
        code, said = self.plan("--tier", "standard")
        self.assertEqual((code, " %s " % LONG_TIER in said, "tier standard, on metal" in said), (0, True, True), said)

    def test_no_word_selects_another_workload_than_the_one_it_says(self):
        def tier(*words):
            args, said = parsed("plan", "--index", STABLE, "--model", "m", *words)
            return args and args.tier, said

        for word, meant in (("standard", "quick"), ("complete", "standard")):
            for typed in (word, word.upper(), word.capitalize(), word[0] + word[1:].upper()):
                self.assertEqual((tier("--tier-name", typed), tier("--tier-name=" + typed)), ((meant, ""),) * 2, typed)
        self.assertEqual(tier("--tier", "quick"), ("quick", "quick is the tier shown as Standard.\n"))  # an id that is no other tier's name
        for typed in ("standard", "Standard", "STANDARD"):  # an id and a name of two tiers: both ways to say it, with what each asks
            found, said = tier("--tier", typed)
            self.assertIsNone(found)
            self.assertIn("%s says two tiers of %s: the one shown as Standard asks 160 questions that count, and the one stored as standard, shown as Complete, asks 416. "
                          "Write --tier-name standard or --tier-name complete" % (typed, STABLE), said)
        found, said = tier("--tier", "complete")  # a name is no id, also where it could mean one tier alone
        self.assertEqual((found, "--tier takes a stored id" in said, "Write --tier-name complete" in said), (None, True, True), said)
        for words in (("--tier", "full"), ("--tier", "QUICK"), ("--tier", ""), ("--tier", "standard "), ("--tier-name", "quick"), ("--tier-name", "stand"), ("--tier-name", "full"), ("--tie", "quick"),
                      ("--tier", "quick", "--tier-name", "standard"), ("--tier-name", "complete", "--tier", "quick")):  # nothing is guessed, and only one of the two is taken
            self.assertIsNone(tier(*words)[0], words)
        self.assertEqual(tier(), ("quick", ""))

    def test_which_words_are_refused_follows_from_the_definition(self):
        found = definition.load(STABLE)
        found["tiers"]["quick"]["name"], found["tiers"]["standard"]["name"] = "Short", "Quick"
        self.assertEqual(definition.tier_by_id(found, "standard"), ("standard", "standard is the tier shown as Quick."))
        with self.assertRaisesRegex(definition.DefinitionError, "quick says two tiers of .* Write --tier-name quick or --tier-name short"):
            definition.tier_by_id(found, "quick")
        found["tiers"]["standard"]["name"], found["tiers"]["quick"]["name"] = "Standard", "Quick"  # each id its own tier's name: nothing to confuse
        self.assertEqual([definition.tier_by_id(found, word) for word in ("quick", "standard")], [("quick", "quick is the tier shown as Quick."), ("standard", "standard is the tier shown as Standard.")])

    def test_a_candidate_has_no_tier_names_and_reads_its_ids_as_ever(self):
        for name in (CANDIDATE_16, V01):
            args, said = parsed("plan", "--index", name, "--model", "m", "--tier-name", "standard")
            self.assertEqual((args, "--tier-name" in said), (None, True), said)
        # Under a candidate a word is an id, as it always was, in lower case alone.
        self.assertEqual([getattr(parsed("plan", "--model", "m", "--tier", word)[0], "tier", None) for word in ("quick", "standard", "full", "Standard", "complete")], ["quick", "standard", "full", None, None])

    def test_an_index_that_was_named_in_another_way_is_refused_and_not_read_by_another_ones_words(self):
        for words in (("--ind", STABLE), ("--inde=" + STABLE,), ("--index", CANDIDATE_16, "--index", STABLE), ("--index", STABLE, "--index=" + V01)):
            code, said = self.plan(*words)
            self.assertEqual((code, "once and in full" in said, "-v1 " in said), (2, True, False), (words, said))

    def test_the_installed_command_and_the_batch_command_take_the_names_too(self):
        out = io.StringIO()
        with mock.patch.object(index, "accelerator", lambda: "cpu"), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["capability-index", "plan", "--index", STABLE, "--tier-name", "Complete", "--model", "spark-x2.6-4b"]), 0)
        self.assertIn(" %s " % LONG_TIER, out.getvalue())
        with index.working_by(STABLE):  # as it will be once such an index is the current one
            args = index.argparse.Namespace(tier="standard", folder="/runs", components=None, slots=None, terminal_bench=None, tool_use_diagnostic=False, python=None, reply_limit=None)
            words = batch.command({"given": "m", "label": "m"}, args, None, False, Path("/runs/m"))
        self.assertEqual((words[words.index("--tier-name") + 1], words[words.index("--index") + 1], "--tier" in words), ("complete", STABLE, False))

    def test_a_job_holds_the_id_and_asks_that_tier(self):
        # A job from a Hub names the tier by its id. Its command line is read as a person's is, where that very word means the other tier.
        job = {"tier": "standard", "sampler": {}, "limits": {"component_wall_seconds": 3600}}
        for name in (CANDIDATE_16, STABLE):
            for tier in ("quick", "standard"):
                with index.working_by(name), mock.patch.object(index_job, "index_run", lambda: index):
                    words, _ = index_job.arguments({**job, "tier": tier}, {"model": {}}, Path("/jobs/one"), None)
                args, said = parsed(*words)
                self.assertEqual((args.tier, args.index, said), (tier, None if name == CANDIDATE_16 else name, ""), (name, words))
        asked = {"index": STABLE, "tier": "quick", "protocol": index_job.PROTOCOL, "setup": "s", "batch": 2, "sampler": index.MODELS["spark-x2.6-4b"]["sampler"]}
        self.assertIsNone(index_job.job_problem(asked))  # a batch goes with the id quick, as it does in every candidate
        self.assertEqual(index_job.job_problem({**asked, "tier": "standard"}), "a batch goes with the Standard tier only")


class AScriptOfToday(v01.Runs):
    """A script that says `--tier standard` and no index was written when candidate.16 was the default. It asks 416 questions that count.

    It keeps that workload, or it is refused before anything is asked. It never runs another one in silence."""

    def said(self, *words):  # a line that the parser refuses ends the program, as in a script
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = index.main([str(word) for word in words])
            except SystemExit as ended:
                code = ended.code
        return code, out.getvalue()

    def by_default(self, name):
        """This Runner once an index of this name is its current one."""
        patch = mock.patch.object(definition, "CURRENT", name)
        patch.start()
        self.addCleanup(patch.stop)
        index.use(definition.load(name))
        self.addCleanup(lambda: index.use(definition.load(CANDIDATE_16)))

    def asks(self, *words):
        with mock.patch.object(index, "accelerator", lambda: "metal"):
            target = self.root / "plan.json"
            target.unlink(missing_ok=True)
            code, said = self.said("plan", "--model", "spark-x2.6-4b", "--json", target, *words)
        return code, json.loads(target.read_text())["counted_questions"] if target.is_file() else None, said

    def test_it_is_what_it_was_while_candidate_16_is_the_default(self):
        self.assertEqual([self.asks("--tier", tier)[:2] for tier in ("quick", "standard", "full")], [(0, 160), (0, 416), (0, 980)])

    def test_without_an_index_it_is_refused_once_a_draft_is_the_default_and_told_what_to_say(self):
        for name in (STABLE, V01):  # the guard goes by what a definition succeeds, so it holds for either way to name the tiers
            self.by_default(name)
            told = {V01: ("asks 160 questions in %s, and asked 416 in %s, which was the default before" % (V01, CANDIDATE_16), "leave --tier out for the 160", "--tier complete for what asks the 416"),
                    STABLE: ("the one shown as Standard asks 160 questions that count", "asks 416", "Write --tier-name standard or --tier-name complete")}[name]
            for typed in ("standard", "Standard", "STANDARD"):
                code, asked, said = self.asks("--tier", typed)
                self.assertEqual((code, asked), (2, None), said)
                for words in told:
                    self.assertIn(words, said)
            self.assertEqual([self.asks(*words)[:2] for words in ((), ("--tier", "complete") if name == V01 else ("--tier-name", "complete"))], [(0, 160), (0, 416)])  # as the refusal says
            self.assertEqual(self.asks("--tier", "full")[:2], (2, None))
        self.by_default(STABLE)
        self.assertEqual(self.asks("--tier", "quick")[:2], (0, 160))  # the old word that still means what it did

    def test_the_rehearsals_line_of_before_is_refused_with_what_to_type_and_its_line_of_now_asks_as_many(self):
        """capability-index-rehearsal.yml plans the longer tier and names no index. Its workload may change only where somebody reads it."""
        now = re.search(r"scripts/capability_index\.py (plan --model \S+ --tier-name complete)\n", (ROOT / ".github/workflows/capability-index-rehearsal.yml").read_text()).group(1)
        line = now.replace("--tier-name complete", "--tier standard")  # as it was while candidate.16 was the default
        with mock.patch.object(index, "accelerator", lambda: "cpu"):
            code, said = self.said(*shlex.split(line))
            self.assertEqual((code, "tau2 retail 36: 416 questions that count" in said), (0, True), said)
            self.by_default(STABLE)
            code, said = self.said(*shlex.split(line))
            self.assertEqual((code, "Write --tier-name standard or --tier-name complete" in said, "Asks " in said), (2, True, False), said)
            self.by_default(definition.V02)
            code, said = self.said(*shlex.split(now))
        self.assertEqual((code, "tau2 retail 36: 416 questions that count" in said), (0, True), said)

    def test_with_an_index_it_asks_that_indexs_own_standard_or_is_refused(self):
        for default in (CANDIDATE_16, STABLE, V01):
            self.by_default(default)
            self.assertEqual([self.asks("--index", name, "--tier", "standard")[:2] for name in (CANDIDATE_16, STABLE, V01)], [(0, 416), (2, None), (0, 160)], default)

    def test_the_installed_command_and_several_models_in_one_go_are_held_to_it_too(self):
        self.by_default(STABLE)
        said = io.StringIO()
        with contextlib.redirect_stderr(said), self.assertRaises(SystemExit):
            cli.main(["capability-index", "run", "--model", "spark-x2.6-4b", "--tier", "standard"])
        with contextlib.redirect_stderr(said), self.assertRaises(SystemExit):
            batch.main(["--models", "spark-x2.6-4b", "--tier", "standard", "--folder", str(self.root / "several")])
        self.assertEqual((said.getvalue().count("Write --tier-name standard or --tier-name complete"), (self.root / "several").exists()), (2, False))

    def test_a_job_of_the_worker_names_its_index_and_is_never_refused_for_its_word(self):
        self.by_default(STABLE)
        job = {"sampler": {}, "limits": {"component_wall_seconds": 3600}}
        for tier in ("quick", "standard"):
            words, _ = index_job.arguments({**job, "tier": tier}, {"model": {}}, Path("/jobs/one"), None)
            self.assertEqual(parsed(*words)[0].tier, tier)

    def test_a_saved_folder_of_the_other_index_is_not_filled_with_another_workload(self):
        run, asked = WhatIsStoredAndShown.run_with_stand_ins(self)
        self.assertEqual(run("older", "--tier", "standard", "--components", "gpqa_diamond")[0], 0)  # candidate.16's, begun and not whole
        self.assertEqual(run("newer", "--index", STABLE, "--tier-name", "standard", "--components", "gpqa_diamond")[0], 0)
        self.assertEqual(asked, [LONG_TIER, SHORT_TIER])
        # While candidate.16 is the default: its own folder goes on, and the draft's is refused.
        self.assertEqual((run("newer", "--tier", "standard")[0], asked), (2, [LONG_TIER, SHORT_TIER]))
        self.by_default(STABLE)
        for output in ("older", "newer"):  # the word alone is refused before the folder is looked at
            code, said = run(output, "--tier", "standard")
            self.assertEqual((code, asked), (2, [LONG_TIER, SHORT_TIER]), said)
        code, said = run("older", "--index", STABLE, "--tier-name", "standard")
        self.assertEqual((code, "holds a run with another setup" in said, asked), (2, True, [LONG_TIER, SHORT_TIER]), said)
        # Said clearly, each folder goes on with what it began with, and stays a run of its own index.
        self.assertEqual(run("older", "--index", CANDIDATE_16, "--tier", "standard", "--components", "mmlu_pro")[0], 0)
        self.assertEqual(run("newer", "--components", "mmlu_pro")[0], 0)
        self.assertEqual(asked[2:], ["mmlu-pro-compare-batches-1-2-v1", "mmlu-pro-compare-batch-1-v1"])
        self.assertEqual([json.loads((self.root / name / "index-run.json").read_text())["setup"]["definition"]["index"] for name in ("older", "newer")], [CANDIDATE_16, STABLE])
        # A folder from before a run recorded its index is a candidate's, whatever the default is now.
        self.assertEqual(index.tier_here({"tier": "standard"}), "standard")
        index.use(definition.load(V01))
        self.assertEqual(index.tier_here({"tier": "standard"}), "complete")


class WhatWasSelected(v01.Runs):
    """The first lines of `plan` and `run`, and `plan --json`: which index, which tier and how many questions."""

    def plan(self, *words):
        with mock.patch.object(index, "accelerator", lambda: "metal"):
            return self.said("plan", "--model", "spark-x2.6-4b", *words)

    def test_plan_says_it_in_its_first_lines_and_as_data(self):
        for name, state, word, line, asks, total in (
                (CANDIDATE_16, "candidate", "standard", "standard, stored as standard", "GPQA Diamond 100, MMLU-Pro 100, IFBench 90, LiveCodeBench v6 90, tau2 retail 36: 416 questions that count. Beside the index: OpenAI MRCR 48", 416),
                (V01, "draft", "standard", "standard, stored as standard", "GPQA Diamond 50, MMLU-Pro 50, IFBench 30, LiveCodeBench v6 30: 160 questions that count", 160),
                (STABLE, "draft", "Standard", "Standard, stored as quick", "GPQA Diamond 50, MMLU-Pro 50, IFBench 30, LiveCodeBench v6 30: 160 questions that count", 160),
                (STABLE, "draft", "Complete", "Complete, stored as standard", "GPQA Diamond 100, MMLU-Pro 100, IFBench 90, LiveCodeBench v6 90, tau2 retail 36: 416 questions that count", 416)):
            code, said = self.plan("--index", name, "--tier-name" if name == STABLE else "--tier", word, "--json", self.root / "plan.json")
            found, digest = json.loads((self.root / "plan.json").read_text()), definition.load(name)["sha256"]
            self.assertEqual((code, said.splitlines()[1:4]), (0, ["Index     %s (%s), sha256 %s..." % (name, state, digest[:16]), "Tier      " + line, "Asks      " + asks]))
            self.assertEqual((found["index"], found["definition_sha256"], "%s, stored as %s" % (found["tier"]["name"], found["tier"]["id"]), found["counted_questions"]), (name, digest, line, total))
            self.assertEqual({row["component"]: (row["panel"], row["questions"]) for row in found["benchmarks"]},
                             {part: (panel, len(lane.load_panel(panel)["item_ids"])) for part, panel in definition.load(name)["tiers"][found["tier"]["id"]]["panels"].items()})
            self.assertEqual(next(row["reply_limits"] for row in found["benchmarks"] if row["component"] == "gpqa_diamond"), v01.LONG if total == 416 else v01.SHORT)

    def test_a_saved_plan_handed_back_selects_the_same_tier_or_is_refused(self):
        def asked(*words):
            code, said = self.plan(*words, "--json", self.root / "again.json")
            return (json.loads((self.root / "again.json").read_text()) if code == 0 else None), said

        def saved(*words):
            found, said = asked(*words)
            self.assertIn("\nTo select this tier again: %s\n" % " ".join(found["tier"]["arguments"]), said)
            return found

        complete, standard = (saved("--index", STABLE, "--tier-name", word) for word in ("complete", "standard"))
        self.assertEqual([(one["tier"], one["counted_questions"]) for one in (complete, standard)],
                         [({"id": "standard", "name": "Complete", "arguments": ["--index", STABLE, "--tier-name", "complete"]}, 416),
                          ({"id": "quick", "name": "Standard", "arguments": ["--index", STABLE, "--tier-name", "standard"]}, 160)])
        for one in (complete, standard):  # through the field that is made for it: the same plan, to the last value
            self.assertEqual(asked(*one["tier"]["arguments"])[0], one)
        self.assertEqual(asked("--index", STABLE, "--tier", standard["tier"]["id"])[0], standard)  # an id that means one tier alone
        with mock.patch.object(lane, "run", side_effect=AssertionError("nothing may be asked")), mock.patch.object(index, "prepare", side_effect=AssertionError("nor prepared")):
            for command in ("plan", "run"):
                args, said = parsed(command, "--index", STABLE, "--model", "m", "--tier", complete["tier"]["id"])
                self.assertEqual((args, "Write --tier-name standard or --tier-name complete" in said), (None, True), said)
        # And for the other indexes, whose ids are all there is. The index stands in the arguments, so they hold under any default.
        for name, tier, total in ((CANDIDATE_16, "standard", 416), (V01, "standard", 160)):
            one = saved("--index", name, "--tier", tier)
            with mock.patch.object(definition, "CURRENT", STABLE), index.working_by(STABLE):
                self.assertEqual((asked(*one["tier"]["arguments"])[0], one["counted_questions"]), (one, total))

    def test_run_says_it_before_anything_is_prepared_or_asked(self):
        run, _ = WhatIsStoredAndShown.run_with_stand_ins(self)
        with mock.patch.object(index, "prepare", lambda panels, say, cache=None, python=None: say("preparing") or {}):
            said = run("run", "--index", STABLE, "--tier-name", "standard")[1]
        self.assertEqual([line.split()[0] for line in said.splitlines()[:7]], ["capability", "Index", "Tier", "Asks", "To", "By", "preparing"])
        self.assertIn("Tier      Standard, stored as quick\nAsks      GPQA Diamond 50, MMLU-Pro 50, IFBench 30, LiveCodeBench v6 30: 160 questions that count\n", said)


class WhatIsStoredAndShown(v01.Runs):
    def run_with_stand_ins(self):
        """`run` with the lane, the downloads and the machine replaced. Returns the command and the list of what it asked."""
        model, asked = self.root / "model.gguf", []
        model.write_bytes(b"gguf")

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            benchmark = lane.load_panel(request["panel"])["benchmark"]  # also for a batch, whose panel is in no tier
            component = next(name for panels in index.TIERS.values() for name, panel in panels.items() if lane.load_panel(panel)["benchmark"] == benchmark)
            asked.append(request["panel"])
            if go:  # not where the stand-in for one queue asks
                go.spend(request.get("concurrency", 1), request["server"]["context_tokens"])
            folder.mkdir(parents=True)
            report = self.report(component, request["panel"], (request.get("escalation") or {}).get("limits") or [request["limits"]["output_tokens_per_item"]], model={"sha256": "2" * 64},
                                 server={"context_tokens": request["server"]["context_tokens"]}, concurrency=request.get("concurrency", 1))
            for item in report["items"]:
                item["seconds"] = 12.0
            (folder / "run.json").write_text(json.dumps({"state": "complete", "identity": {}, "attempts": made.served(folder)}))
            made.left_by_the_lane(folder, report, regrade=None)
            return report

        for target, name, value in (
                (index, "accelerator", lambda: "metal"), (index, "prepare", lambda panels, say, cache=None, python=None: {}), (index, "harness_python_problem", lambda *_: None),
                (index, "server_files", lambda files, kind, *_: {"server": "/s", "server_sha256": "1" * 64, "runtime": index.RUNTIMES[kind]}), (index, "model_file", lambda model_, *_: (str(model), ("2" if "path" in model_ else "3") * 64)),
                (index, "machine", lambda kind: {"gpus": [], "chip": "test", "system": "Darwin"}), (index, "wait_until_free", lambda say, shared=False: None),
                (index, "MEASURED_ON", ()), (index.escalate, "memory_of", lambda request, cache, say, go=None: None), (index.escalate, "mac_memory", lambda enough=None: None),  # no server is started to see what a model takes or how fast it is
                (lane, "run", lane_run), (lane, "rescore", lambda folder, cache, model_code_on_this_machine=None: made.regraded(folder))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

        def run(output, *words):
            return self.said("run", "--model", model, "--sampler", "temperature=0.6,top_p=0.95", "--sampler-source", made.CandidateFiveRunTests.SOURCE,
                             "--output", self.root / output, "--files", self.root / "files", *words)
        return run, asked

    def test_a_run_stores_the_id_and_every_page_shows_the_name(self):
        run, asked = self.run_with_stand_ins()
        code, said = run("run", "--index", STABLE, "--tier-name", "Standard")
        folder = self.root / "run"
        record, report = (json.loads((folder / name).read_text()) for name in ("index-run.json", "index-report.json"))
        self.assertEqual((code, asked[0], record["setup"]["tier"], report["setup"]["tier"], record["setup"]["definition"]["index"]), (0, SHORT_TIER, "quick", "quick", STABLE), said)
        text, page = (folder / "index-report.txt").read_text(), (folder / "index-report.html").read_text()
        for shown in ("tier Standard · ", "Not measured: Tool use (not part of the Standard tier)", "would need about: Standard "):
            self.assertIn(shown, text)
        self.assertIn(" · Standard tier", page)
        for other in ("quick tier", "tier quick", "quick 0", "Quick"):
            self.assertNotIn(other, text + page + said)
        with index.working_by(STABLE):
            self.assertEqual(deliver.described(index.read_run(folder), index)["tier"], "quick")  # what is sent is the id
            self.assertEqual([index.batch_folder(index.argparse.Namespace(tier=tier), {"label": "m"}) for tier in ("quick", "standard")],
                             ["index-runs/m-v0.1-stable-ids-standard", "index-runs/m-v0.1-stable-ids-complete"])

    def test_a_folder_is_never_continued_as_another_workload(self):
        run, asked = self.run_with_stand_ins()
        self.assertEqual(run("short", "--tier", "quick")[0], 0)  # candidate.16's
        self.assertEqual(run("first-draft", "--index", V01, "--tier", "standard")[0], 0)
        before = list(asked)
        # The same questions under the same id: the folder goes on as it does between two candidates, and stays a run of the index it began under.
        code, said = run("short", "--index", STABLE, "--tier-name", "standard")
        self.assertEqual((code, asked, json.loads((self.root / "short/index-run.json").read_text())["setup"]["definition"]["index"]), (0, before, CANDIDATE_16), said)
        for output, words in (("short", ("--index", STABLE, "--tier-name", "complete")), ("short", ("--tier", "standard")), ("first-draft", ("--index", STABLE, "--tier-name", "complete")),
                              ("first-draft", ("--index", STABLE, "--tier-name", "complete", "--components", "tau2_retail")), ("first-draft", ("--index", STABLE, "--tier-name", "standard"))):
            code, said = run(output, *words)
            self.assertEqual((code, "holds a run with another setup" in said, asked), (2, True, before), (output, words, said))

    def test_where_versions_are_mixed_the_tier_stands_with_its_index(self):
        older = self.run_of("older", CANDIDATE_16, "standard", v01.LONG, label="m")
        quick = self.run_of("quick", CANDIDATE_16, "quick", label="m", seed=3)
        new = self.run_of("new", STABLE, "quick", label="m", seed=2)
        first = self.run_of("first", V01, "standard", label="m", seed=4)
        code, said = self.said("compare", quick, new, "--html", self.root / "page.html")
        self.assertEqual((code, said.splitlines()[0].split(". Scores")[0]), (0, "Capability index, tiers Standard (v0.1-stable-ids) and quick (candidate.16)"))
        self.assertIn("Standard (v0.1-stable-ids) and quick (candidate.16)", (self.root / "page.html").read_text())
        # One word for two workloads, side by side: each with its index.
        said = self.said("compare", older, first)[1]
        self.assertIn("tiers standard (candidate.16) and standard (v0.1)", said)
        # One index, or two candidates: as before, without an index beside the tier.
        self.assertTrue(self.said("compare", new, self.run_of("again", STABLE, "quick", label="m", seed=5))[1].startswith("Capability index, tier Standard. "))
        self.assertTrue(self.said("compare", quick, older)[1].startswith("Capability index, tiers quick and standard. "))
        code, said = self.said("pool", quick, new, first, "--json", self.root / "pool.json")
        found = json.loads((self.root / "pool.json").read_text())
        self.assertEqual((code, found["index"], len(found["separated"])), (2, None, 8))  # the same measurement under three names, and never one index
        self.assertEqual(found["tiers"], {"quick": "quick (candidate.16)", "new": "Standard (v0.1-stable-ids)", "first": "standard (v0.1)"})
        self.assertIn("definition (index: capability-index-v1.0-candidate.16 and %s; " % STABLE, said)
        self.assertNotIn("tiers", self.pooled(quick, older))

    def pooled(self, *folders):
        self.said("pool", *folders, "--json", self.root / "other.json")
        return json.loads((self.root / "other.json").read_text())


class NoStoredIdWhereAPersonReads(v01.Runs):
    """Under this draft every sentence names a tier as Standard or Complete. An id stands only where it is said to be one, or where a sentence
    names the candidate that it is a tier of."""
    OF, SHORT, LONG = STABLE, v01.SHORT, v01.LONG  # the index that is looked at, and the reply limits of its two tiers
    TOGETHER = [(4, 8), (4, 4)]  # Standard in a queue, with the measured number and with one by hand. Complete asks again, so not in one
    APART = "not in one queue: GPQA Diamond, MMLU-Pro, IFBench, LiveCodeBench v6, because the Complete tier asks again what ran out, with a larger limit"
    ID = re.compile(r"\b(quick|standard|full)\b")
    # `standard` as a name after --tier-name is what a person types, and "in full" and "standard errors" are no tiers.
    MEANT = re.compile(r"--tier-name standard|stored as (quick|standard)|\(`standard` below, the id that Complete is stored under\)|\bin full\b|standard errors?\b")

    def ids_in(self, text):
        sentences = re.split(r"(?<=[.;:]) |\n|(?<=\.)<", re.sub(r"<style>.*?</style>|<[^>]*>", "\n", text, flags=re.DOTALL))
        return [one for one in sentences if self.ID.search(self.MEANT.sub("", one)) and "candidate." not in one]

    def words_of(self, value):
        """Every text of a report's data that is a sentence: ids, panels and other names for programs have no space in them."""
        if isinstance(value, dict):
            return [text for one in value.values() for text in self.words_of(one)]
        return [text for one in value for text in self.words_of(one)] if isinstance(value, list) else [value] if isinstance(value, str) and " " in value else []

    def test_the_guard_itself_sees_an_id_and_lets_pass_what_is_meant(self):
        self.assertEqual(self.ids_in("whole quick runs wrote 2 times it. The Standard tier, stored as quick. Say --tier-name standard. A quick run of candidate.8"), ["whole quick runs wrote 2 times it."])

    def test_in_everything_that_is_printed_and_written(self):
        run, _ = WhatIsStoredAndShown.run_with_stand_ins(self)
        said = [self.said("describe", "--index", self.OF)[1]]
        with mock.patch.object(index, "accelerator", lambda: "metal"):
            for words in ((), ("--tier-name", "complete"), ("--batch", "2"), ("--components", "ifbench"), ("--extras", "mrcr,scicode")):
                code, text = self.said("plan", "--index", self.OF, "--model", "spark-x2.6-4b", *words)
                self.assertEqual(code, 0, text)
                said.append(text)
            said.append(self.said("plan", "--index", self.OF, "--model", "spark-x2.6-4b", "--tier-name", "complete", "--batch", "2")[1])
        with mock.patch.object(index, "accelerator", lambda: "cuda"):
            said.append(self.said("plan", "--index", self.OF, "--model", "spark-x2.6-4b")[1])
        for name, words in (("standard", ()), ("complete", ()), ("standard", ("--batch", "2")), ("standard", ("--components", "ifbench")), ("standard", ("--reply-limit", "gpqa_diamond=4096", "--reply-limit", "mmlu_pro=4096"))):
            place = "%s%d" % ("a", len(said))
            said.append(run(place, "--index", self.OF, "--tier-name", name, *words)[1])
            folder = self.root / place
            self.assertTrue((folder / "index-report.json").is_file(), said[-1])
            said += [(folder / "index-report.txt").read_text(), (folder / "index-report.html").read_text(), *self.words_of(json.loads((folder / "index-report.json").read_text()))]
        both = [self.run_of(name, self.OF, tier, limits, label="m", seed=seed) for name, tier, limits, seed in (("one", "quick", self.SHORT, 1), ("two", "quick", self.SHORT, 2), ("three", "standard", self.LONG, 3))]
        said += [self.said("compare", *both, "--html", self.root / "page.html")[1], (self.root / "page.html").read_text(), self.said("pool", *both)[1]]
        said += [self.told(both[0], "--from", migrate.short(self.OF), "--to", migrate.short(self.OF), *words)[0] for words in ((), ("--tier-name", "complete"))]
        # And what the worker prints of a job, and sends as its reason.
        job = {"job_version": 1, "type": "capability-index", "setup": "s", "index": self.OF, "tier": "standard", "protocol": index_job.PROTOCOL, "sampler": index.MODELS["spark-x2.6-4b"]["sampler"],
               "limits": {"component_wall_seconds": 3600}}
        said += [jobs.asked_for(job), index_job.job_problem({**job, "batch": 2})]
        self.assertIn("tier Complete", said[-2])
        for line in ("By hand   reply limit of GPQA Diamond 4,096 tokens, MMLU-Pro 4,096 tokens; ", "MMLU-Pro, GPQA Diamond, LiveCodeBench v6 not asked", "Context   ", "TIME PER TASK"):
            self.assertTrue(any(line in text for text in said) or line.startswith("MMLU") and any("LiveCodeBench v6 not asked" in text for text in said), line)
        self.assertGreater(sum("Standard" in text for text in said), 15)
        self.assertEqual([line for text in said for line in self.ids_in(text)], [])

    def with_a_queue(self):
        """`run` with a stand-in for one queue too, and a memory that holds nine at once, of which eight are fastest. Returns the command, what was
        asked together with how many at once, and a place to say that the machine is busy."""
        run, _ = WhatIsStoredAndShown.run_with_stand_ins(self)
        measured, escalate, plain, together = index.at_once_measured, index.escalate, lane.run, []
        seen = {"cache_mib_per_token": 0.03, "other_mib": 3000.0, "working_set_mib": 27648.0, "processor_mib": 0.0, "settled_mib": 15200.0, "settled_lowest": 14000.0, "settled_middle": 15200.0,
                "settled_highest": 15300.0, "settled_seconds": 45.0, "others_mib": 9000.0, "decided_by": "after_the_load", "looks_before": [9000], "looks_after": [15200]}

        def queued(asked, folder, cache, *, say, beside_others=False, go=None):
            go.spend(asked[0][1].get("concurrency", 1), asked[0][1]["server"]["context_tokens"])  # as the queue does where it starts the server
            together.append((len(asked), asked[0][1]["concurrency"]))
            ended = {}
            for name, request, place in asked:
                ended[name] = report = plain(request, place, cache)
                report["identity"].update(one_queue=True, concurrency=request["concurrency"])
                report["one_queue"] = {"replies": 1, "output_tokens": 1}
                made.left_by_the_lane(place, report, regrade=None)
            part = {"seconds": 60.0, "output_tokens": 1200, "tokens_per_second": 20.0}
            folder.mkdir()
            (folder / index.queue.SPEED).write_text(json.dumps({"places": 8, "whole": part, "full": part, "draining": part}))
            return ended

        not_now = {"found": None}
        for target, name, value in ((index, "MEASURED_ON", ("metal",)), (escalate, "memory_of", lambda request, cache, say, go=None: seen), (escalate, "free_mac_mib", lambda _seen: 15200.0), (escalate, "mac_memory", lambda enough=None: {"mib": 15200.0, "stands": False}),
                                    (measured, "burst", lambda _base, _request, count, *_: 100.0 * min(count, 8) - count), (measured, "busy", lambda *_, **__: not_now["found"]), (measured.lane, "_free_port", lambda: 18080), (measured.lane, "leashed", lambda *_: contextlib.nullcontext()),
                                    (measured.lane, "_wait_ready", lambda *_: None), (measured.lane, "default_cache", lambda: self.root / "cache"), (index.queue, "run", queued),
                                    (lane, "run", lambda *given, settle=None, by_this_macs_memory=False, **named: plain(*given, **named))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        return run, together, not_now

    def test_in_what_one_queue_and_the_measured_number_print_and_write(self):
        run, together, not_now = self.with_a_queue()
        escalate, said = index.escalate, []
        words = ("--index", self.OF, "--tier-name")
        for place, more in (("a", ("standard", "--one-queue")), ("b", ("standard",)), ("c", ("complete", "--one-queue")), ("d", ("standard", "--slots", "4")), ("e", ("standard", "--slots", "4", "--one-queue"))):
            code, text = run(place, *words, *more)
            self.assertTrue((self.root / place / "index-report.txt").is_file(), text)
            said += [text, (self.root / place / "index-report.txt").read_text(), (self.root / place / "index-report.html").read_text(), *self.words_of(json.loads((self.root / place / "index-report.json").read_text()))]
        self.assertEqual(together, self.TOGETHER)
        self.assertIn(self.APART, "\n".join(said))
        not_now["found"] = "another local model server or benchmark is running"
        said.append(run("f", *words, "standard", "--measure-again")[1])
        for more in ((), ("--ceiling", "16"), ("--ceiling", "9")):
            not_now["found"] = None
            said.append(self.said("measure-at-once", "--model", self.root / "model.gguf", "--sampler", "temperature=0.6", "--sampler-source", made.CandidateFiveRunTests.SOURCE, "--files", self.root / "files", *more)[1])
        with mock.patch.object(index, "accelerator", lambda: "metal"), mock.patch.object(escalate, "mac_look", lambda: {"free": 5000.0, "others": 20000.0}):
            said += [self.said("plan", "--index", self.OF, "--tier-name", tier, "--model", "spark-x2.6-4b")[1] for tier in ("standard", "complete")]
        for sentence in ("With them closed about 16 would fit", "GB can be used now, and other programs hold", "slower than 8 with every place busy, so 8", "How many at once was measured on this machine", "Asked in one queue", "The speed measurement failed twice, because the machine was busy; using 1. How long one reply takes here is not known (another local", "How many at once was given for this run", "does not fit in memory now"):
            self.assertTrue(any(sentence in text for text in said), sentence)
        self.assertEqual([line for text in said for line in self.ids_in(text)], [])

    def test_one_queue_selects_a_tier_by_the_same_words_as_without_it(self):
        run, asked = WhatIsStoredAndShown.run_with_stand_ins(self)
        for tier in (("--tier-name", "standard"), ("--tier", "quick")):
            found = [parsed("run", "--index", STABLE, "--model", "m", *tier, *more)[0] for more in ((), ("--one-queue",))]
            self.assertEqual([(one.tier, one.one_queue) for one in found], [("quick", False), ("quick", True)])
        for typed in ("standard", "Standard"):
            refused = [parsed("run", "--index", STABLE, "--model", "m", "--tier", typed, *more) for more in ((), ("--one-queue",))]
            self.assertEqual((refused[0], refused[0][0], "says two tiers of" in refused[0][1]), (refused[1], None, True))
        # What `plan --json` hands back selects the same tier for a run in one queue.
        with mock.patch.object(index, "accelerator", lambda: "metal"):
            self.assertEqual(self.said("plan", "--index", STABLE, "--tier-name", "standard", "--model", "spark-x2.6-4b", "--json", self.root / "plan.json")[0], 0)
        handed = json.loads((self.root / "plan.json").read_text())["tier"]
        code, said = run("queue", *handed["arguments"], "--one-queue")  # nothing is known of the memory here, so the queue steps aside and the same questions are asked
        self.assertEqual((code, asked[0], handed["id"]), (0, SHORT_TIER, json.loads((self.root / "queue/index-run.json").read_text())["setup"]["tier"]), said)

    def test_a_kept_measurement_serves_both_indexes_where_the_server_is_the_same(self):
        run, _ = WhatIsStoredAndShown.run_with_stand_ins(self)
        keys = {}
        for name in (CANDIDATE_16, V01, STABLE):
            with index.working_by(name):
                for tier in index.TIERS:
                    for component in ("gpqa_diamond", "livecodebench"):
                        limits = definition.ladder(index.DEFINITION, component, tier)
                        for limit in {limits[0], limits[-1]}:
                            request = index.request_for(component, index.TIERS[tier][component], {"label": "any", "sampler": index.MODELS["lfm3-1.7b"]["sampler"]},
                                                        {"model": str(self.root / "m"), "model_sha256": "a" * 64, "server": str(self.root / "s"), "server_sha256": "b" * 64}, "metal", 1, 1, limit, 1.0)
                            keys[name, tier, component, limit] = index.at_once_measured.key_of(request, {}, index.at_once_measured.SETTINGS)
        for (name, tier, component, limit), key in keys.items():  # nothing of an index, a tier or a benchmark is in a key: the context alone tells two of them apart
            for (*_, other_component, other_limit), other in keys.items():
                self.assertEqual(key == other, key["context_tokens"] == other["context_tokens"], (name, tier, component, limit, other_component, other_limit))
        short = {name: keys[name, tier, "gpqa_diamond", 32768] for name, tier in ((CANDIDATE_16, "quick"), (V01, "standard"), (STABLE, "quick"))}
        self.assertEqual(len({json.dumps(key, sort_keys=True) for key in short.values()}), 1)

    def test_the_guess_of_tokens_names_this_indexs_tiers_and_whose_runs_it_rests_on(self):
        with mock.patch.object(index, "accelerator", lambda: "metal"):
            told = {name: next(line for line in self.said("plan", "--index", name, "--model", "spark-x2.6-4b")[1].splitlines() if line.startswith("About ")).split("a rough guess: ")[1] for name in (CANDIDATE_16, V01, STABLE)}
        self.assertEqual(told[CANDIDATE_16], "whole quick runs of thinking models wrote 0.3 to 2.1 times it, and a standard run of a 30B model 2.8 times.")
        self.assertEqual(told[STABLE], "whole Standard runs of thinking models wrote 0.3 to 2.1 times it, and a Complete run of a 30B model 2.8 times, measured on runs of earlier candidates.")
        self.assertEqual(told[V01], told[STABLE].replace("Standard", "standard").replace("Complete", "complete"))


class StateOfTheIndex(v01.Runs):
    def test_every_report_says_the_state_that_the_definition_has(self):
        for name, tier, state in ((STABLE, "quick", "draft"), (V01, "standard", "draft"), (CANDIDATE_16, "quick", "candidate")):
            folder = self.run_of(state + name[-4:], name, tier)
            code, text = self.said("report", "--output", folder)
            page, other = (folder / "index-report.html").read_text(), "candidate" if state == "draft" else "draft"
            self.assertEqual((code, text.splitlines()[0]), (0, "InferGrade capability index, experimental %s (%s): measured on this model file, on this machine" % (state, name)))
            self.assertIn("\nA %s. An interval covers" % state, text)
            self.assertIn(" of the index's 4 categories", text)
            self.assertIn('<p class="eyebrow">InferGrade capability index · experimental %s</p>' % state, page)
            self.assertNotIn(other, re.sub(r"capability-index-\S+", "", text + re.sub(r"<style>.*?</style>", "", page, flags=re.DOTALL)).lower())
            self.assertEqual(self.said("describe", "--index", name)[1].splitlines()[0], "%s (%s)" % (name, state))
            second = self.run_of(state + name[-4:] + "-2", name, tier)
            self.said("compare", folder, second, "--html", self.root / "page.html")
            self.assertIn("InferGrade capability index · experimental %s · comparison" % state, (self.root / "page.html").read_text())
            self.assertIn("of one setup (experimental%s, %s)" % (" draft" if state == "draft" else "", name), self.said("pool", folder, second)[1])
        self.assertEqual(index.capability_index_html.STATE, "experimental candidate")  # and the released words are back


class NamesOfRuns(v01.Runs):
    """Runs of one model side by side: each name carries what tells them apart, and every line that speaks of one run says which."""

    def job(self, number, asked, tier, limits=v01.SHORT, **more):
        """A run as the worker leaves it: every job's folder is called `index`."""
        return self.run_of("xjob-%d/index" % number, asked, tier, limits, label="m", **more)

    def test_a_name_carries_the_index_first_and_no_more_than_it_takes(self):
        gpus = {"gpus": [{"name": "RTX 5090"}], "system": "Linux"}
        for makes, names in ((((STABLE, "quick"), (CANDIDATE_16, "quick")), ["m (v0.1-stable-ids)", "m (candidate.16)"]),
                             (((CANDIDATE_16, "quick"), (CANDIDATE_16, "standard")), ["m (quick)", "m (standard)"]),
                             (((STABLE, "quick"), (STABLE, "standard")), ["m (Standard)", "m (Complete)"]),
                             (((STABLE, "quick"), (STABLE, "standard"), (CANDIDATE_16, "quick")), ["m (v0.1-stable-ids, Standard)", "m (v0.1-stable-ids, Complete)", "m (candidate.16, quick)"]),
                             (((CANDIDATE_16, "quick"), (CANDIDATE_16, "quick", {"batch": 1})), ["m (no batch)", "m (batch 1)"]),
                             (((CANDIDATE_16, "quick"), (CANDIDATE_16, "quick", {"machine": gpus})), ["m (RTX 4090)", "m (RTX 5090)"]),
                             (((CANDIDATE_16, "quick"), (CANDIDATE_16, "quick")), ["m (xjob-0/index)", "m (xjob-1/index)"])):
            with self.subTest(names=names):
                folders = [self.job(number, name, tier, v01.SHORT if tier == "quick" else v01.LONG, **(more[0] if more else {})) for number, (name, tier, *more) in enumerate(makes)]
                found = [index.read_run(folder) for folder in folders]
                self.assertEqual(index.run_names(folders, found), names)
                self.assertEqual(index.run_names(folders[:1], found[:1]), ["m"])  # alone, or beside other models, a model's name is enough
                for folder in folders:
                    shutil.rmtree(folder.parent)
        one = self.job(9, STABLE, "quick")
        self.assertEqual(index.run_names([one, one], [index.read_run(one)] * 2), ["m (run 1)", "m (run 2)"])

    def test_every_line_of_a_comparison_that_speaks_of_one_run_names_it(self):
        new, old = self.job(1, STABLE, "quick"), self.job(2, CANDIDATE_16, "quick")
        code, said = self.said("compare", new, old, "--html", self.root / "page.html", "--json", self.root / "found.json")
        page, found = (self.root / "page.html").read_text(), json.loads((self.root / "found.json").read_text())
        names = ["m (v0.1-stable-ids)", "m (candidate.16)"]
        self.assertEqual(code, 0, said)
        self.assertEqual([line.split("  ")[0] for line in said.splitlines() if line.startswith("m (")][:2], names)  # the table, uncut
        self.assertIn("\n  %s  vs  %s:  index " % tuple(names), said)
        note = "%s: This run was asked under %s and is read here with %s. It is no run of that one." % (names[0], STABLE, CANDIDATE_16)
        self.assertIn("\n%s\n" % note, said)
        self.assertNotIn("\nindex: ", said)
        for words in (*names, "%s − %s" % tuple(names), note):
            self.assertIn(words, page)
        self.assertNotIn("Run 1", page)
        self.assertEqual(([run["name"] for run in found["runs"]], [run["label"] for run in found["runs"]], [found["pairs"][0][side] for side in ("first", "second")]), (names, ["m", "m"], names))
        # Beside another model only the two that share a name carry more, and a long name is never cut where it tells them apart.
        other = self.run_of("other", CANDIDATE_16, "quick", label="another-model-with-a-long-name-q4_k_m")
        code, said = self.said("compare", new, other, old)
        self.assertEqual([line[:30].rstrip() for line in said.splitlines()[3:6]], [names[0], "another-model-with-a-long-name", names[1]], said)

    def test_a_pool_of_the_workers_folders_tells_its_runs_apart(self):
        new, old = self.job(1, STABLE, "quick"), self.job(2, CANDIDATE_16, "quick")
        said = self.said("pool", new, old)[1]
        self.assertIn("another setup than m (v0.1-stable-ids): definition (index: %s and %s; " % (STABLE, CANDIDATE_16), said)
        again = self.job(3, CANDIDATE_16, "quick")
        record = json.loads((again / "index-run.json").read_text())
        record["setup"]["seed"] = 2  # another run, and no copy
        (again / "index-run.json").write_text(json.dumps(record))
        self.assertIn("Runs      m (xjob-2/index), m (xjob-3/index)\n", self.said("pool", old, again)[1])


class Migrating(v01.Runs):
    def test_from_candidate_16_the_tiers_are_renamed_for_the_reader_alone(self):
        said, found = self.told("--from", "candidate.16", "--to", "v0.1-stable-ids")
        self.assertEqual(found["tiers"], {"quick": "quick", "standard": "standard"})
        self.assertEqual([(one["name"], one["from_name"], one["same_number"], one["no_longer_shown"]) for one in found["indexes"]],
                         [("Standard", "quick", True, []), ("Complete", "standard", True, ["OpenAI MRCR"])])
        self.assertEqual({row["status"] for row in found["benchmarks"]}, {"same"})
        self.assertIn("  Standard   is candidate.16's quick, renamed for the reader and still stored as quick. Its index is the same number\n", said)
        self.assertEqual([one["same_number"] for one in self.told("--from", "v0.1", "--to", "v0.1-stable-ids")[1]["indexes"]], [True, True])

    def test_the_commands_it_prints_ask_what_it_says(self):
        def without_reasoning(report):
            report["reasoning_history"] = {"sent": "none", "because": None}

        older = self.run_of("older", CANDIDATE_16, "standard", v01.LONG, change={"tau2_retail": without_reasoning})
        quick = self.run_of("quick", CANDIDATE_16, "quick")
        for folder, words, tier in ((older, (), "standard"), (quick, ("--tier-name", "complete"), "standard"), (quick, ("--tier-name", "standard"), "quick"), (quick, ("--tier", "quick"), "quick")):
            run = self.told(folder, "--to", "v0.1-stable-ids", *words)[1]["run"]
            self.assertEqual((run["tier"], run["tier_name"]), (tier, {"quick": "Standard", "standard": "Complete"}[tier]))
            for line in run["top_up"]["commands"]:
                if " run " in line:
                    args, said = parsed(*shlex.split(line)[2:])
                    self.assertEqual((args.tier, said), (tier, ""), line)
        for words, sentence in ((("--tier", "full"), "has no tier full. It has: quick (--tier-name standard), standard (--tier-name complete)"), (("--tier", "standard"), "Write --tier-name standard or --tier-name complete")):
            code, said = self.said("migrate", quick, "--to", "v0.1-stable-ids", *words)
            self.assertEqual((code, sentence in said), (2, True), said)
        code, said = self.said("migrate", quick, "--to", "v0.1", "--tier-name", "complete")
        self.assertEqual((code, "gives its tiers no names. Say --tier with one of: standard, complete" in said), (2, True), said)


if __name__ == "__main__":
    unittest.main()
