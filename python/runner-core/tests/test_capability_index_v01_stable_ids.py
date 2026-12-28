"""The second draft of index v0.1: the tiers keep the ids that are stored and sent, and a person types and reads their names.

What can go wrong with it is one thing above all: `standard` is the name of the short tier and the id of the long one. No model runs here.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shlex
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
from infergrade import public_harness as lane  # noqa: E402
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
            with index.working_by(index.named_index(words)):
                index.add_arguments(parser)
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
            both = [self.plan("--index", name, "--tier", word) for name in (V01, STABLE)]
            self.assertEqual([code for code, _ in both], [0, 0], both)
            self.assertEqual(panels(both[0][1]), panels(both[1][1]))
            for _, said in both:
                self.assertEqual((" %s " % there in said, " %s " % not_there in said), (True, False), said)
            self.assertIn("tier %s, on metal" % word.capitalize(), both[1][1])
        # Without a tier: the short one, under every index. And candidate.16 is as it was.
        self.assertTrue(all(" %s " % SHORT_TIER in self.plan(*words)[1] for words in ((), ("--index", V01), ("--index", STABLE))))
        code, said = self.plan("--tier", "standard")
        self.assertEqual((code, " %s " % LONG_TIER in said, "tier standard, on metal" in said), (0, True, True), said)

    def test_no_word_selects_another_workload_than_its_name(self):
        ids = {"standard": "quick", "complete": "standard", "quick": "quick"}
        for word, meant in ids.items():
            for typed in (word, word.upper(), word.capitalize(), word[0] + word[1:].upper()):
                for words in (("--tier", typed), ("--tier=" + typed,), ("--tie", typed)):
                    for command in ("plan", "run"):
                        args, said = parsed(command, "--index", STABLE, "--model", "m", *words)
                        self.assertEqual((args.tier, said), (meant, "quick is the old name of Standard, which asks the same questions.\n" if word == "quick" else ""), (command, words))
        for word in ("full", "stand", "standard ", "", "first", "compl", "quick-standard"):  # nothing is guessed
            args, said = parsed("plan", "--index", STABLE, "--model", "m", "--tier", word)
            self.assertEqual((args, "It has: Standard, Complete" in said), (None, True), (word, said))
        self.assertEqual(parsed("plan", "--index", STABLE, "--model", "m"), (mock.ANY, ""))  # the default is no old name
        # Under a candidate a word is an id, as it always was, in lower case alone.
        self.assertEqual([getattr(parsed("plan", "--model", "m", "--tier", word)[0], "tier", None) for word in ("quick", "standard", "full", "Standard", "complete")], ["quick", "standard", "full", None, None])

    def test_an_index_that_was_named_in_another_way_is_refused_and_not_read_by_another_ones_words(self):
        for words in (("--ind", STABLE), ("--inde=" + STABLE,), ("--index", CANDIDATE_16, "--index", STABLE), ("--index", STABLE, "--index=" + V01)):
            code, said = self.plan(*words, "--tier", "standard")
            self.assertEqual((code, "once and in full" in said, "-v1 " in said), (2, True, False), (words, said))

    def test_the_installed_command_and_the_batch_command_take_the_names_too(self):
        out = io.StringIO()
        with mock.patch.object(index, "accelerator", lambda: "cpu"), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["capability-index", "plan", "--index", STABLE, "--tier", "Complete", "--model", "spark-x2.6-4b"]), 0)
        self.assertIn(" %s " % LONG_TIER, out.getvalue())
        with index.working_by(STABLE):  # as it will be once such an index is the current one
            args = index.argparse.Namespace(tier="standard", folder="/runs", components=None, slots=None, terminal_bench=None, tool_use_diagnostic=False, python=None, reply_limit=None)
            words = batch.command({"given": "m", "label": "m"}, args, None, False, Path("/runs/m"))
        self.assertEqual(words[words.index("--tier") + 1], "Complete")

    def test_a_job_holds_the_id_and_asks_that_tier(self):
        # A job from a Hub names the tier by its id. Its command line is read as a person's is, where that very word means the other tier.
        job = {"tier": "standard", "sampler": {}, "limits": {"component_wall_seconds": 3600}}
        for name in (CANDIDATE_16, STABLE):
            for tier in ("quick", "standard"):
                with index.working_by(name), mock.patch.object(index_job, "index_run", lambda: index):
                    words, _ = index_job.arguments({**job, "tier": tier}, {"model": {}}, Path("/jobs/one"), None)
                args, _ = parsed(words[0], "--index", name, *words[1:])
                self.assertEqual(args.tier, tier, (name, words))
        asked = {"index": STABLE, "tier": "quick", "protocol": index_job.PROTOCOL, "setup": "s", "batch": 2, "sampler": index.MODELS["spark-x2.6-4b"]["sampler"]}
        self.assertIsNone(index_job.job_problem(asked))  # a batch goes with the id quick, as it does in every candidate
        self.assertEqual(index_job.job_problem({**asked, "tier": "standard"}), "a batch goes with the quick tier only")


class WhatIsStoredAndShown(v01.Runs):
    def run_with_stand_ins(self):
        """`run` with the lane, the downloads and the machine replaced. Returns the command and the list of what it asked."""
        model, asked = self.root / "model.gguf", []
        model.write_bytes(b"gguf")

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False):
            component = next(name for panels in index.TIERS.values() for name, panel in panels.items() if panel == request["panel"])
            asked.append(request["panel"])
            folder.mkdir(parents=True)
            report = self.report(component, request["panel"], (request.get("escalation") or {}).get("limits") or [8192], model={"sha256": "2" * 64})
            (folder / "run.json").write_text(json.dumps({"state": "complete", "identity": {}, "attempts": [{"asked": True}]}))
            made.left_by_the_lane(folder, report, regrade=None)
            return report

        for target, name, value in (
                (index, "accelerator", lambda: "metal"), (index, "prepare", lambda panels, say, cache=None, python=None: {}), (index, "harness_python_problem", lambda *_: None),
                (index, "server_files", lambda *_: {"server": "/s", "server_sha256": "1" * 64, "runtime": v01.RUNTIME}), (index, "model_file", lambda model_, *_: (str(model), ("2" if "path" in model_ else "3") * 64)),
                (index, "machine", lambda kind: {"gpus": [], "chip": "test", "system": "Darwin"}), (index, "wait_until_free", lambda say, shared=False: None),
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
        code, said = run("run", "--index", STABLE, "--tier", "Standard")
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
        code, said = run("short", "--index", STABLE, "--tier", "standard")
        self.assertEqual((code, asked, json.loads((self.root / "short/index-run.json").read_text())["setup"]["definition"]["index"]), (0, before, CANDIDATE_16), said)
        for output, words in (("short", ("--index", STABLE, "--tier", "complete")), ("short", ("--tier", "standard")), ("first-draft", ("--index", STABLE, "--tier", "complete")),
                              ("first-draft", ("--index", STABLE, "--tier", "complete", "--components", "tau2_retail")), ("first-draft", ("--index", STABLE, "--tier", "standard"))):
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
        self.assertIn("Tiers     quick: quick (candidate.16); new: Standard (v0.1-stable-ids); first: standard (v0.1)\n", said)
        self.assertEqual(([len(one["runs"]) for one in found["components"]], found["separated"]), ([3] * 4, []))  # the same measurement under three names
        self.assertNotIn("tiers", self.pooled(quick, older))

    def pooled(self, *folders):
        self.said("pool", *folders, "--json", self.root / "other.json")
        return json.loads((self.root / "other.json").read_text())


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
        for folder, words, tier in ((older, (), "standard"), (quick, ("--tier", "complete"), "standard"), (quick, ("--tier", "standard"), "quick"), (quick, ("--tier", "Quick"), "quick")):
            run = self.told(folder, "--to", "v0.1-stable-ids", *words)[1]["run"]
            self.assertEqual((run["tier"], run["tier_name"]), (tier, {"quick": "Standard", "standard": "Complete"}[tier]))
            for line in run["top_up"]["commands"]:
                if " run " in line:
                    args, said = parsed(*shlex.split(line)[2:])
                    self.assertEqual((args.tier, said), (tier, ""), line)
        code, said = self.said("migrate", quick, "--to", "v0.1-stable-ids", "--tier", "full")
        self.assertEqual((code, "has no tier full. It has: Standard, Complete" in said), (2, True), said)


if __name__ == "__main__":
    unittest.main()
