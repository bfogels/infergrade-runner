"""A prototype: batches of the capability index, and one report pooled over several runs of one setup.

No model, server or harness runs here. Run folders are made up in the lane's shape, as in test_capability_index.py.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
import capability_index_panels as panel_files  # noqa: E402
from infergrade import capability_index_batches as batches  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
import test_capability_index as made  # noqa: E402 - its made-up machine and run folders

GPQA = ["gpqa-diamond-50-v1", "gpqa-diamond-batch-2-v1", "gpqa-diamond-batch-3-v1", "gpqa-diamond-batch-4-v1"]


class BatchPlanTests(made.WithCandidateFive, unittest.TestCase):
    def test_what_is_left_after_the_last_whole_batch_is_a_batch_of_its_own_from_half_a_batch_on(self):
        self.assertEqual([end - start for start, end in batches.bounds(198, 50)], [50, 50, 50, 48])
        self.assertEqual([end - start for start, end in batches.bounds(98, 24)], [24, 24, 24, 26])
        self.assertEqual([end - start for start, end in batches.bounds(114, 12)], [12] * 9 + [6])
        self.assertEqual((batches.bounds(20, 50), batches.bounds(100, 50), batches.bounds(60, 50)), ([(0, 20)], [(0, 50), (50, 100)], [(0, 60)]))

    def test_the_batches_of_a_benchmark_hold_each_of_its_questions_once_and_batch_one_is_the_quick_panel(self):
        found = batches.plan(index.TIERS)
        self.assertEqual({name: [len(items) for items in one["batches"]] for name, one in found.items()},
                         {"gpqa_diamond": [50, 50, 50, 48], "ifbench": [30] * 10, "livecodebench": [30] * 5 + [18], "tau2_retail": [12] * 9 + [6]})
        for name, one in found.items():
            whole = lane.load_panel(one["whole"])["item_ids"]
            every = [item for items in one["batches"] for item in items]
            self.assertEqual((sorted(map(str, every)), len(set(every))), (sorted(map(str, whole)), len(whole)), name)
            self.assertEqual(one["batches"][0], lane.load_panel(index.TIERS["quick"][name])["item_ids"], name)
            self.assertEqual(batches.covers(one, one["first"]), [1], name)
            self.assertEqual(batches.covers(one, one["whole"]), list(range(1, len(one["batches"]) + 1)), name)
        # Where the quick panel is the start of the complete one, the batches follow the complete panel's own order.
        self.assertEqual([item for items in found["gpqa_diamond"]["batches"] for item in items], lane.load_panel("gpqa-diamond-198-v1")["item_ids"])
        # IFBench's 30 are a draw of their own. They come first, and the other 270 follow by a hash, not in the order of the data file.
        rest = [item for items in found["ifbench"]["batches"][1:] for item in items]
        self.assertNotEqual(rest, sorted(rest, key=int))
        # A standard run holds whole batches of every benchmark but IFBench, whose 100 cut across them.
        self.assertEqual({name: batches.covers(found[name], index.TIERS["standard"][name]) for name in found},
                         {"gpqa_diamond": [1, 2], "ifbench": None, "livecodebench": [1, 2, 3], "tau2_retail": [1, 2, 3]})
        self.assertNotIn("mrcr", found)  # the quick tier does not ask it, so it has no first batch

    def test_the_batch_panels_are_what_the_rule_makes_and_parts_of_the_complete_panel(self):
        planned = panel_files.batch_panels()
        self.assertEqual(sorted(planned), GPQA[1:])
        whole = lane.load_panel("gpqa-diamond-198-v1")
        start = 50
        for name, panel in planned.items():
            self.assertEqual((ROOT / "runtime/public_harness/panels" / (name + ".json")).read_text(encoding="utf-8"), json.dumps(panel, indent=1, ensure_ascii=False) + "\n")
            loaded, count = lane.load_panel(name), len(panel["item_ids"])
            for key in ("item_ids", "strata", "item_sha256", "sent_sha256"):
                self.assertEqual(loaded[key], whole[key][start:start + count], (name, key))
            self.assertEqual((loaded["benchmark"], loaded["task_args"], loaded["dataset"], loaded["floor"], loaded["first_item"]),
                             (whole["benchmark"], whole["task_args"], whole["dataset"], 0.25, start + 1))
            self.assertEqual((index.floor_of("gpqa_diamond", name), index.size_of("gpqa_diamond", name)), (0.25, count))
            start += count

    def test_a_batch_asks_what_has_a_panel_and_says_why_the_rest_is_left_out(self):
        self.assertEqual(batches.asked(index.TIERS, 1), (dict(index.TIERS["quick"]), {}))
        panels, gone = batches.asked(index.TIERS, 2)
        self.assertEqual((panels, sorted(gone)), ({"gpqa_diamond": GPQA[1]}, ["ifbench", "livecodebench", "tau2_retail"]))
        self.assertTrue(all(why == batches.NOT_MADE % 2 for why in gone.values()))
        panels, gone = batches.asked(index.TIERS, 7)
        self.assertEqual((panels, gone["gpqa_diamond"], gone["livecodebench"]), ({}, "all 198 of its questions are in batches 1 to 4", "all 168 of its questions are in batches 1 to 6"))
        panels, gone = batches.asked(index.TIERS, 2, {"gpqa_diamond": {2: "earlier"}})
        self.assertEqual((panels, gone["gpqa_diamond"]), ({}, "earlier holds batch 2 of it for this setup"))


class BatchRunTests(made.CandidateFiveRunTests):
    """`run --batch` from start to report, with the lane, the downloads and the machine replaced as for the run's own tests."""

    def setUp(self):
        super().setUp()

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False):
            plan = batches.plan(index.TIERS)
            component = next((name for name, one in plan.items() if request["panel"] in [batches.panel_of(one, number) for number in range(1, len(one["batches"]) + 1)]), None) \
                or next(name for name in index.COMPONENTS if any(panels.get(name) == request["panel"] for panels in index.TIERS.values()))
            self.asked.append((component, request["panel"]))
            folder.mkdir(parents=True, exist_ok=True)
            ending = self.breaks.get(component, "finished")
            report = made.report_of(component, request["panel"], self.SHARES.get(component, 0.5), limit=request["limits"]["output_tokens_per_item"],
                                    state="complete" if ending == "finished" else "incomplete", outcome=ending, where=request.get("model_code"))
            (folder / "run.json").write_text(json.dumps({"state": report["state"], "identity": {}, "attempts": [{"asked": True}]}))
            made.left_by_the_lane(folder, report, regrade=None)
            return report

        patch = mock.patch.object(lane, "run", lane_run)
        patch.start()
        self.addCleanup(patch.stop)

    def batch(self, word, output, *extra, tier="quick"):
        return self.run_tier(tier, "--batch", word, *extra, output="runs/" + output)

    def read(self, output, name="index-report.json"):
        return json.loads((self.root / "runs" / output / name).read_text())

    def test_a_run_without_a_batch_records_none_and_keeps_the_runs_own_format_name(self):
        code, said = self.run_tier("quick", output="runs/plain")
        report, record = self.read("plain"), self.read("plain", "index-run.json")
        self.assertEqual((code, report["version"], record["version"], "batch" in report, "batch" in record["setup"], "Batch" in said), (0, index.VERSION, index.VERSION, False, False, False))
        self.assertTrue(all("batch" not in one for one in report["components"]))

    def test_batch_two_asks_the_next_questions_and_the_run_says_which_they_are(self):
        code, said = self.batch("2", "second")
        self.assertEqual((code, self.asked), (0, [("gpqa_diamond", GPQA[1])]))
        for name in ("IFBench", "LiveCodeBench v6", "tau2 retail"):
            self.assertIn("%s is not asked in batch 2: %s" % (name, batches.NOT_MADE % 2), said)
        report, record = self.read("second"), self.read("second", "index-run.json")
        self.assertEqual((report["version"], record["version"], record["setup"]["batch"], record["setup"]["panels"], record["setup"]["tier"]),
                         (batches.VERSION, batches.VERSION, 2, {"gpqa_diamond": GPQA[1]}, "quick"))
        part = {"batch": 2, "of": 4, "first_question": 51, "last_question": 100, "of_questions": 198, "whole": "gpqa-diamond-198-v1"}
        self.assertEqual((report["batch"]["number"], report["batch"]["components"], report["components"][0]["batch"], report["components"][0]["questions"]),
                         (2, {"gpqa_diamond": part}, part, 50))
        self.assertIn("Batch     2: GPQA Diamond questions 51 to 100 of 198. Batch 2 of each benchmark: questions that the batches before it did not ask.", said)
        # Its index is an estimate, and each benchmark that the batch could not ask is named with the reason.
        self.assertEqual((report["index"]["value"], report["index"]["estimated"], report["index"]["complete"]), (60.0, True, True))
        self.assertIn("Context and instructions (%s)" % (batches.NOT_MADE % 2), report["index"]["not_measured"])
        # One folder holds one batch.
        code, said = self.batch("3", "second")
        self.assertEqual((code, "another setup (batch, panel of gpqa_diamond)" in said), (2, True), said)
        self.assertEqual(self.batch("2", "second")[0], 0)

    def test_what_a_batch_goes_with(self):
        for words, sentence in ((("--batch", "2", "--tier", "standard"), "--batch goes with --tier quick"), (("--batch", "0"), "--batch takes a number from 1 on, or next"),
                                (("--batch", "soon"), "--batch takes a number from 1 on, or next"), (("--batch", "7"), "batch 7 asks nothing here: GPQA Diamond: all 198 of its questions are in batches 1 to 4")):
            code, said = self.said("run", "--model", self.file, "--sampler", "temperature=0.6", "--sampler-source", self.SOURCE, "--output", self.root / "runs/x", "--files", self.root / "files", *words)
            self.assertEqual((code, sentence in said, self.asked), (2, True, []), said)
        args = index.argparse.Namespace(tier="quick", batch=3)
        self.assertEqual((index.batch_folder(args, {"label": "m"}), index.batch_folder(index.argparse.Namespace(tier="quick"), {"label": "m"})), ("index-runs/m-quick-batch-3", "index-runs/m-quick"))
        code, said = self.said("plan", "--model", self.file, "--sampler", "temperature=0.6", "--sampler-source", self.SOURCE, "--batch", "4")
        self.assertEqual((code, "GPQA Diamond     gpqa-diamond-batch-4-v1           48" in said), (0, True), said)

    def test_next_takes_the_lowest_batch_that_the_finished_runs_of_this_setup_beside_it_lack(self):
        code, said = self.batch("next", "a")
        self.assertEqual((code, [name for name, _ in self.asked], self.read("a", "index-run.json")["setup"]["batch"]), (0, ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"], 1))
        self.assertIn("batch 1 is the next for this setup", said)
        for number, folder in ((2, "b"), (3, "c"), (4, "d")):
            del self.asked[:]
            code, said = self.batch("next", folder)
            self.assertEqual((code, self.asked, self.read(folder, "index-run.json")["setup"]["batch"]), (0, [("gpqa_diamond", GPQA[number - 1])], number), said)
        code, said = self.batch("next", "e")
        self.assertEqual((code, "every batch that can be asked here is in a finished run of this setup" in said, (self.root / "runs/e").exists()), (2, True, False), said)
        # Another reply limit is another setup, and begins at batch 1.
        del self.asked[:]
        code, said = self.batch("next", "other", "--reply-limit", "gpqa_diamond=32768")
        self.assertEqual((code, self.read("other", "index-run.json")["setup"]["batch"], len(self.asked)), (0, 1, 4))

    def test_next_does_not_ask_again_what_a_standard_run_of_the_setup_holds(self):
        self.assertEqual(self.run_tier("standard", output="runs/standard")[0], 0)
        del self.asked[:]
        code, said = self.batch("next", "a")  # the standard run holds batches 1 and 2 of GPQA Diamond and 1 to 3 of two others, and no whole batch of IFBench
        self.assertEqual((code, self.asked, self.read("a", "index-run.json")["setup"]["batch"]), (0, [("ifbench", "ifbench-30-v1")], 1), said)
        self.assertIn("GPQA Diamond is not asked in batch 1: standard holds batch 1 of it for this setup", said)
        del self.asked[:]
        code, said = self.batch("next", "b")
        self.assertEqual((code, self.asked, self.read("b", "index-run.json")["setup"]["batch"]), (0, [("gpqa_diamond", GPQA[2])], 3), said)

    def test_next_continues_a_run_of_its_batch_that_did_not_finish(self):
        self.breaks = {"ifbench": "harness_failed"}
        self.assertEqual(self.batch("next", "a")[0], 2)
        self.breaks = {}
        code, said = self.batch("next", "a")
        self.assertEqual((code, self.read("a", "index-run.json")["setup"]["batch"], [one["component"] for one in self.read("a")["components"] if one["score"] is not None]),
                         (0, 1, ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"]), said)
        self.assertNotIn("is not asked in batch", said)


for name in dir(made.CandidateFiveRunTests):  # only this class's own tests: the run's are in their own module
    if name.startswith("test_") and name not in vars(BatchRunTests):
        setattr(BatchRunTests, name, None)


class PoolTests(made.WithCandidateFive, made.MadeUpRuns):
    def batch(self, name, number, share=0.5, **more):
        return self.made(name, "quick", components=("gpqa_diamond",), shares={"gpqa_diamond": share}, panels={"gpqa_diamond": GPQA[number - 1]}, batch=number, label=more.pop("label", "m"), **more)[0]

    def pool(self, *folders):
        code, said = self.said("pool", *folders, "--json", self.root / "pool.json")
        return code, said, json.loads((self.root / "pool.json").read_text())

    def test_two_batches_of_one_setup_are_one_larger_sample_and_the_interval_narrows(self):
        first = self.made("first", "quick", label="m")[0]  # every benchmark of the quick tier: 30 of GPQA Diamond's first 50 right
        second = self.batch("second", 2, 0.5)
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        code, said, found = self.pool(first, second)
        self.assertEqual((code, found["version"], found["experimental"], found["publishable"], found["pooled_runs"], found["separated"]), (0, batches.POOL_VERSION, True, False, ["first", "second"], []))
        gpqa = found["components"][0]
        self.assertEqual((gpqa["component"], gpqa["questions"], gpqa["batches"], gpqa["of_batches"], gpqa["of_questions"], gpqa["asked_more_than_once"]), ("gpqa_diamond", 100, [1, 2], 4, 198, 0))
        self.assertEqual((gpqa["score"], gpqa["interval"], gpqa["interval_from"]), (0.55, index.wilson(55, 100), "Wilson's, over all the questions pooled"))
        self.assertLess(gpqa["interval"][1] - gpqa["interval"][0], index.wilson(30, 50)[1] - index.wilson(30, 50)[0])
        self.assertEqual([(one["run"], one["batches"], one["questions"], one["score"], one["far_from_the_others"]) for one in gpqa["runs"]],
                         [("first", [1], 50, 0.6, False), ("second", [2], 50, 0.5, False)])
        # The other benchmarks are the first run's alone. The index is over everything pooled, and an estimate without MRCR.
        self.assertEqual(([one["questions"] for one in found["components"]], found["index"]["value"], found["index"]["estimated"], found["index"]["not_measured"]),
                         ([100, 30, 30, 12], round((55 + 50 + 40 + 50) / 4, 1), True, ["MRCR"]))
        for words in ("pooled over 2 runs of one setup", "Runs      first, second", "INDEX     48.8*", "GPQA Diamond           100    198 1, 2         55.0%   45.2 to  64.4  first 60.0% of 50 · second 50.0% of 50",
                      "IFBench                 30    300 1            50.0%"):
            self.assertIn(words, said)
        self.assertNotIn("Left out of the pool", said)
        self.assertEqual({path: path.read_bytes() for path in self.root.rglob("*") if path.is_file() and path.name != "pool.json"}, before, "nothing is written into the folders")

    def test_a_standard_run_counts_as_the_batches_it_holds(self):
        standard = self.made("standard", "standard", components=("gpqa_diamond",), label="m")[0]
        code, said, found = self.pool(standard, self.batch("third", 3))
        gpqa = found["components"][0]
        self.assertEqual((code, gpqa["questions"], gpqa["batches"], [one["batches"] for one in gpqa["runs"]], gpqa["score"]), (0, 150, [1, 2, 3], [[1, 2], [3]], (60 + 25) / 150))

    def test_a_question_that_two_runs_asked_counts_once(self):
        code, said, found = self.pool(self.batch("one", 1, 0.6), self.batch("again", 1, 0.4))
        gpqa = found["components"][0]  # the first 20 right both times, the next 10 once, the other 20 never
        self.assertEqual((code, gpqa["questions"], gpqa["replies"], gpqa["asked_more_than_once"], gpqa["score"], gpqa["batches"]), (0, 50, 50, 50, 0.5, [1]))
        self.assertEqual(gpqa["interval_from"], "the spread of the questions, with Student's t")
        self.assertIn("GPQA Diamond: 50 of its 50 questions were asked by more than one run. Each counts once, with the mean of its grades", said)

    def test_a_run_with_another_setup_is_left_out_and_the_reason_names_what_differs(self):
        first = self.batch("first", 1, 0.6)
        longer = self.made("longer", "quick", components=("gpqa_diamond",), label="m", panels={"gpqa_diamond": GPQA[1]}, batch=2,
                           reports={"gpqa_diamond": made.report_of("gpqa_diamond", GPQA[1], 0.7, limit=32768)})[0]
        other_file = self.batch("other-file", 3, model={"label": "m", "sha256": "9" * 64})
        other_server = self.batch("other-server", 4, runtime="llama-cpp-b14000-linux-x86_64-cuda")
        unfinished = self.made("unfinished", "quick", components=("gpqa_diamond",), label="m", panels={"gpqa_diamond": GPQA[1]}, batch=2,
                               reports={"gpqa_diamond": made.report_of("gpqa_diamond", GPQA[1], state="incomplete", outcome="wall_time_limit")})[0]
        code, said, found = self.pool(first, longer, other_file, other_server, unfinished)
        self.assertEqual((code, found["pooled_runs"], found["components"][0]["questions"], [one["run"] for one in found["separated"]]),
                         (0, ["first"], 50, ["longer", "other-file", "other-server", "unfinished"]))
        for words in ("  longer, GPQA Diamond: another setup than first: reply limit (16,384 and 32,768)", "  other-file, GPQA Diamond: another setup than first: model file (" + "2" * 16 + "... and " + "9" * 16 + "...)",
                      "  other-server, GPQA Diamond: another setup than first: server build (llama and b14000)", "  unfinished, GPQA Diamond: it has no counted score there: "):
            self.assertIn(words, said)
        # Another machine, another seed and another number at once are no other setup: they are named, and pooled.
        elsewhere = self.batch("elsewhere", 2, seed=7, slots=1, machine={"gpus": [{"name": "RTX 3090"}], "system": "Linux"}, runtime="llama-cpp-b1-macos")
        same_build = self.batch("first-again", 1, 0.6, runtime="llama-cpp-b1-linux")
        code, said, found = self.pool(same_build, elsewhere)
        self.assertEqual((code, found["separated"], found["components"][0]["questions"], found["pooled_all_the_same"]),
                         (0, [], 100, {"machine": ["RTX 4090", "RTX 3090"], "seed": [1, 7], "at once": [4, 1]}))
        self.assertIn("These runs differ in machine (RTX 4090; RTX 3090), seed (1; 7), at once (4; 1), and are pooled all the same", said)
        self.assertEqual(self.said("pool", unfinished)[0], 2)

    def test_a_batch_far_from_the_others_is_said(self):
        code, said, found = self.pool(self.batch("a", 1, 0.6), self.batch("b", 2, 0.6), self.batch("c", 3, 0.1))
        self.assertEqual(([(one["run"], one["component"]) for one in found["far_from_the_others"]], found["components"][0]["questions"]), ([("c", "gpqa_diamond")], 150))
        self.assertIn("GPQA Diamond     c lies ", said)
        self.assertIn("check that nothing changed between the runs that their records do not hold", said)
        self.assertEqual(self.pool(self.batch("d", 1, 0.6), self.batch("e", 2, 0.5), self.batch("f", 3, 0.44))[2]["far_from_the_others"], [])

    def test_two_models_are_compared_on_a_batch_that_both_asked_and_not_across_batches(self):
        ours, theirs = self.batch("ours", 2, 0.7, label="ours"), self.batch("theirs", 2, 0.5, label="theirs")
        code, said = self.said("compare", ours, theirs, "--json", self.root / "compare.json")
        pair = json.loads((self.root / "compare.json").read_text())["pairs"][0]
        self.assertEqual((code, pair["questions"], pair["components"]["gpqa_diamond"]["difference"]), (0, 50, 20.0), said)
        code, said = self.said("compare", ours, self.batch("first", 1, 0.5, label="first"))
        self.assertEqual((code, "asked panels that share no question (gpqa-diamond-batch-2-v1 and gpqa-diamond-50-v1)" in said), (2, True), said)


if __name__ == "__main__":
    unittest.main()
