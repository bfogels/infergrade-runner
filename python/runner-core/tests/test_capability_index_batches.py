"""Batches of the capability index, and one report pooled over several runs of one setup.

No model, server or harness runs here. Run folders are made up in the lane's shape, as in test_capability_index.py.
These tests go by the current definition, whose tiers are numbers of batches; one class keeps to candidate.5, whose
batches are read off its quick and full tiers, as the prototype did.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
import capability_index_definition as definition  # noqa: E402
import capability_index_panels as panel_files  # noqa: E402
from infergrade import capability_index_batches as batches  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_card_sampling as card_sampling  # noqa: E402
from infergrade import public_harness_escalate as escalate  # noqa: E402
import test_capability_index as made  # noqa: E402 - its made-up machine and run folders

# Sampler settings as they are sent: one that the card follows like the processor, and LFM3 1.7B's.
PLAIN = {"temperature": 1.0, "top_k": 0, "top_p": 0.95, "repeat_penalty": 1.0}
NOT_PLAIN = {"temperature": 0.1, "top_k": 50, "top_p": 1.0, "repeat_penalty": 1.1}
GPQA = ["gpqa-diamond-50-v1", "gpqa-diamond-batch-2-v1", "gpqa-diamond-batch-3-v1", "gpqa-diamond-batch-4-v1"]
QUICK = ["gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench"]  # what a batch run asks, in the run's order
SECOND = {"gpqa_diamond": GPQA[1], "mmlu_pro": "mmlu-pro-compare-batch-2-v1", "ifbench": "ifbench-batch-2-v1", "livecodebench": "livecodebench-v6-batch-2-v1"}


def declared():
    return index.DEFINITION.get("batches")


class BatchPlanTests(unittest.TestCase):
    def test_what_is_left_after_the_last_whole_batch_is_a_batch_of_its_own_from_half_a_batch_on(self):
        self.assertEqual([end - start for start, end in batches.bounds(198, 50)], [50, 50, 50, 48])
        self.assertEqual([end - start for start, end in batches.bounds(98, 24)], [24, 24, 24, 26])
        self.assertEqual([end - start for start, end in batches.bounds(114, 12)], [12] * 9 + [6])
        self.assertEqual((batches.bounds(20, 50), batches.bounds(100, 50), batches.bounds(60, 50)), ([(0, 20)], [(0, 50), (50, 100)], [(0, 60)]))

    def test_the_batches_of_a_benchmark_hold_each_of_its_questions_once_and_batch_one_is_its_first_panel(self):
        found = batches.plan(index.TIERS, declared())
        self.assertEqual(list(found), ["gpqa_diamond", "mmlu_pro", "ifbench", "mrcr", "livecodebench", "tau2_retail"])
        for name, one in found.items():
            whole = lane.load_panel(one["whole"])["item_ids"]
            every = [item for items in one["batches"] for item in items]
            self.assertEqual((sorted(map(str, every)), len(set(every))), (sorted(map(str, whole)), len(whole)), name)
            self.assertEqual(one["batches"][0], lane.load_panel(one["first"])["item_ids"], name)
            self.assertEqual(batches.covers(one, one["first"]), [1], name)
            self.assertEqual(batches.covers(one, one["whole"]), list(range(1, len(one["batches"]) + 1)), name)
            if name in index.TIERS["quick"]:
                self.assertEqual(one["first"], index.TIERS["quick"][name], name)
        # A panel in a hash order is cut as it stands.
        for name in ("gpqa_diamond", "mrcr", "livecodebench", "tau2_retail"):
            self.assertEqual([item for items in found[name]["batches"] for item in items], lane.load_panel(found[name]["whole"])["item_ids"], name)
        # IFBench's 30 are a draw of their own. They come first, and the other 270 follow by a hash, not in the order of the data file.
        rest = [item for items in found["ifbench"]["batches"][1:] for item in items]
        self.assertNotEqual(rest, sorted(rest, key=int))
        # Its 100 cut across batches, which is why the standard tier asks 90 of it since candidate.6.
        self.assertEqual((batches.covers(found["ifbench"], "ifbench-100-v1"), batches.covers(found["ifbench"], index.TIERS["standard"]["ifbench"])), (None, [1, 2, 3]))

    def test_a_batch_drawn_within_categories_holds_each_by_its_share_where_blocks_would_not(self):
        items = ["a%d" % number for number in range(40)] + ["b%d" % number for number in range(20)] + ["c%d" % number for number in range(4)]
        strata = [item[0] for item in items]  # a panel in blocks: cut as it stands, the first batch of 16 would be all of one category
        ranked = batches.within_strata(items, strata, "made-up")
        self.assertEqual(sorted(ranked), sorted(items))
        for start in range(0, 64, 16):
            part = ranked[start:start + 16]
            self.assertEqual([sum(item[0] == letter for item in part) for letter in "abc"], [10, 5, 1])
        self.assertEqual(ranked, batches.within_strata(list(reversed(items)), list(reversed(strata)), "made-up"))  # the order of the file decides nothing

    def test_the_batch_panels_are_what_the_rule_makes_and_parts_of_the_complete_panel(self):
        # Without a benchmark's pinned data only GPQA Diamond's can be made anew here: a panel that was made says so and is not checked.
        with mock.patch.object(lane, "default_cache", lambda: ROOT / "there-is-no-such-cache"), mock.patch("builtins.print"):
            planned = panel_files.batch_panels()
        self.assertEqual(sorted(planned), GPQA[1:])
        for name, panel in planned.items():
            self.assertEqual((ROOT / "runtime/public_harness/panels" / (name + ".json")).read_text(encoding="utf-8"), json.dumps(panel, indent=1, ensure_ascii=False) + "\n")
        # Every batch's file is a part of its complete panel: the same benchmark and data, and for each item what the complete panel lists of it.
        for component, one in batches.plan(index.TIERS, declared()).items():
            whole, start = lane.load_panel(one["whole"]), 0
            place = {item: number for number, item in enumerate(whole["item_ids"])}
            for number, items in enumerate(one["batches"], 1):
                name = batches.panel_of(one, number)
                loaded = lane.load_panel(name)
                self.assertEqual(loaded["item_ids"], items, name)
                for key in ("strata", "item_sha256", "sent_sha256", "prompt_tokens", "tests", "contest_dates"):
                    if key in whole:
                        self.assertEqual(loaded[key], [whole[key][place[item]] for item in items], (name, key))
                self.assertEqual((loaded["benchmark"], loaded["dataset"], index.size_of(component, name)), (whole["benchmark"], whole["dataset"], len(items)))
                if number > 1:
                    self.assertEqual((loaded["batch"], loaded["batches"], loaded["first_item"], loaded["part_of"]), (number, len(one["batches"]), start + 1, one["whole"]), name)
                index.floor_of(component, name)  # a floor can be read for it
                start += len(items)
        # What a part cannot take from the complete panel's lists is its own figure: tau2 retail's tasks that pass when nothing is done add up to the panel's seven.
        tasks = batches.plan(index.TIERS, declared())["tau2_retail"]
        self.assertEqual([lane.load_panel(batches.panel_of(tasks, number))["passes_when_nothing_is_done"] for number in range(1, 11)], [0, 1, 2, 1, 2, 1, 0, 0, 0, 0])
        self.assertEqual(index.floor_of("tau2_retail", "tau2-retail-batch-3-v1"), 2 / 12)
        self.assertEqual(index.floor_of("gpqa_diamond", GPQA[2]), 0.25)
        self.assertEqual(len({lane.load_panel(batches.panel_of(one, number))["rows_sha256"] for one in batches.plan(index.TIERS, declared()).values()
                              for number in range(1, len(one["batches"]) + 1) if "rows_sha256" in lane.load_panel(one["whole"])}), 10 + 4 + 6)

    def test_a_batch_asks_what_has_a_panel_and_says_why_the_rest_is_left_out(self):
        self.assertEqual(batches.asked(index.TIERS, 1, None, declared()), (dict(index.TIERS["quick"]), {}))
        self.assertEqual(batches.asked(index.TIERS, 2, None, declared()), (SECOND, {}))
        panels, gone = batches.asked(index.TIERS, 7, None, declared())
        self.assertEqual((panels, gone["gpqa_diamond"], gone["livecodebench"]), ({"ifbench": "ifbench-batch-7-v1"},
                                                                               "all 198 of its questions are in batches 1 to 4", "all 168 of its questions are in batches 1 to 6"))
        panels, gone = batches.asked(index.TIERS, 2, {"gpqa_diamond": {2: "earlier"}}, declared())
        self.assertEqual(("gpqa_diamond" in panels, gone["gpqa_diamond"]), (False, "earlier holds batch 2 of it for this setup"))
        # MRCR has batches and is not in the quick tier: a batch run asks it only when it is named.
        self.assertEqual(batches.asked(index.TIERS, 2, None, declared(), also=["mrcr", "ifbench"])[0], {**SECOND, "mrcr": "mrcr-8needle-32k-batch-2-v1"})
        with mock.patch.object(batches, "is_made", lambda panel: "ifbench" not in panel):
            self.assertEqual(batches.asked(index.TIERS, 2, None, declared())[1], {"ifbench": batches.NOT_MADE % 2})


class EarlierDefinitionTests(made.WithCandidateFive, unittest.TestCase):
    def test_a_definition_without_batches_of_its_own_has_them_read_off_its_tiers(self):
        found = batches.plan(index.TIERS)
        self.assertEqual({name: [len(items) for items in one["batches"]] for name, one in found.items()},
                         {"gpqa_diamond": [50, 50, 50, 48], "ifbench": [30] * 10, "livecodebench": [30] * 5 + [18], "tau2_retail": [12] * 9 + [6]})
        self.assertNotIn("mrcr", found)  # its quick tier does not ask it, so it has no first batch
        self.assertEqual({name: batches.covers(found[name], index.TIERS["standard"][name]) for name in found},
                         {"gpqa_diamond": [1, 2], "ifbench": None, "livecodebench": [1, 2, 3], "tau2_retail": [1, 2, 3]})
        # Its batches are the same questions as the current definition's, so the panels made since serve it too.
        today = batches.plan(index.TIERS, definition.load()["batches"])
        self.assertEqual({name: one["batches"] for name, one in found.items()}, {name: today[name]["batches"] for name in found})


class BatchRunTests(made.CandidateFiveRunTests):
    """`run --batch` for the current definition from start to report, with the lane, the downloads and the machine replaced as for the run's own tests."""

    DEFINITION = definition.CURRENT
    SHARES = {**made.MadeUpRuns.SHARES, "mmlu_pro": 0.5}

    def setUp(self):
        super().setUp()

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False):
            plan = batches.plan(index.TIERS, declared())
            component = next((name for name, one in plan.items() if request["panel"] in [batches.panel_of(one, number) for number in range(1, len(one["batches"]) + 1)]), None) \
                or next(name for name in index.COMPONENTS if any(panels.get(name) == request["panel"] for panels in index.TIERS.values()))
            self.asked.append((component, request["panel"]))
            self.requests.append(request)
            folder.mkdir(parents=True, exist_ok=True)
            if component in self.no_room and request.get("concurrency", 1) > 1 and request["limits"]["output_tokens_per_item"] > 8192:
                # As the lane leaves a folder whose server ended while it loaded: a record, and no question asked.
                (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": {}, "attempts": [{"outcome": "refused: " + index.NO_ROOM}]}))
                raise lane.HarnessError(index.NO_ROOM + "; see private/server.log")
            ending = self.breaks.get(component, "finished")
            report = made.report_of(component, request["panel"], self.SHARES.get(component, 0.5), limit=request["limits"]["output_tokens_per_item"],
                                    state="complete" if ending == "finished" else "incomplete", outcome=ending, where=request.get("model_code"))
            if "escalation" in request:  # as the lane writes it for a run whose limits escalate and none of whose replies ran out
                report["identity"]["escalation"] = escalate.named(request, lane.load_panel(request["panel"]))
                report["escalation"] = {"escalates": True, "limits": report["identity"]["escalation"]["limits"], "re_asks": "none", "re_asks_expected": escalate.expected(request)[0],
                                        "re_asks_checked": {"replies_asked_again": 0, "began_with_the_earlier_reply": 0}, "not_ended_at_the_ceiling": 0, "rungs": []}
            (folder / "run.json").write_text(json.dumps({"state": report["state"], "identity": {}, "attempts": [{"asked": True}]}))
            made.sampled(report, request)
            made.left_by_the_lane(folder, report, regrade=None)
            return report

        self.no_room = set()  # the benchmarks for which the cards do not hold several contexts of a larger limit
        patch = mock.patch.object(lane, "run", lane_run)
        patch.start()
        self.addCleanup(patch.stop)

    def batch(self, word, output, *extra, tier="quick"):
        return self.run_tier(tier, "--batch", word, *extra, output="runs/" + output)

    def read(self, output, name="index-report.json"):
        return json.loads((self.root / "runs" / output / name).read_text())

    def test_a_quick_run_of_today_asks_batch_one_without_tau2_retail_and_records_no_batch(self):
        code, said = self.run_tier("quick", output="runs/plain")
        report, record = self.read("plain"), self.read("plain", "index-run.json")
        self.assertEqual((code, [name for name, _ in self.asked], report["version"], record["version"], "batch" in report, "batch" in record["setup"], "Batch" in said),
                         (0, QUICK, index.VERSION, index.VERSION, False, False, False))
        self.assertTrue(all("batch" not in one for one in report["components"]))
        self.assertEqual((report["index"]["components_counted"], report["index"]["complete"], report["index"]["estimated"]), (QUICK[:4], True, True))
        # The definition's limits escalate, and the lane does that: each such request names the last limit, the setup records it, and no score has a fixed limit to explain.
        self.assertEqual((record["setup"]["reply_ceilings"], record["setup"]["escalation"], [request.get("escalation") for request in self.requests]),
                         ({name: 32768 for name in QUICK[:4]}, {"factor": 2, "by_the_lane": True, "one_limit_where_it_fits": True},
                          [{"ceiling_tokens": 32768, "limits": [8192, 32768]}] * 4))
        self.assertEqual(record["setup"]["reply_ladders"], {name: [8192, 32768] for name in QUICK[:4]})
        self.assertNotIn("does not escalate reply limits yet", said)
        rows = {one["component"]: one for one in report["components"]}
        self.assertEqual({name: (one["reply_limit"], one.get("reply_ceiling"), [caveat["caveat"] for caveat in one["caveats"] if caveat["caveat"] == "reply_limit_not_escalated"]) for name, one in rows.items()},
                         {name: (8192, 32768, []) for name in QUICK})
        # --reply-limit names one fixed limit for one benchmark: no escalation for it, and the row says that this is another measurement.
        del self.requests[:]
        self.assertEqual(self.run_tier("quick", "--reply-limit", "ifbench=16384", output="runs/fixed")[0], 0)
        self.assertEqual([request.get("escalation") for request in self.requests], [{"ceiling_tokens": 32768, "limits": [8192, 32768]}] * 2 + [None, {"ceiling_tokens": 32768, "limits": [8192, 32768]}])
        self.assertEqual(self.read("fixed", "index-run.json")["setup"]["reply_ceilings"], {"gpqa_diamond": 32768, "mmlu_pro": 32768, "livecodebench": 32768})
        self.assertEqual([caveat["caveat"] for one in self.read("fixed")["components"] if one["component"] == "ifbench" for caveat in one["caveats"]], ["reply_limit_not_escalated"])
        # A lane that cannot escalate, put in by hand: every request has the first limit alone, the run and each score say so, and a folder is not continued across that difference.
        with mock.patch.object(index, "lane_escalates", lambda: False):
            del self.requests[:]
            code, said = self.run_tier("quick", output="runs/fallback")
            report, record = self.read("fallback"), self.read("fallback", "index-run.json")
            self.assertEqual((code, record["setup"]["escalation"], ["escalation" in request for request in self.requests]), (0, {"factor": 2, "by_the_lane": False}, [False] * 4))
            self.assertIn("this copy of Runner's benchmark lane does not escalate reply limits yet: GPQA Diamond, MMLU-Pro, IFBench, LiveCodeBench v6 are asked with the first limit alone", said)
            self.assertEqual({one["component"]: [caveat["caveat"] for caveat in one["caveats"] if caveat["caveat"] == "reply_limit_not_escalated"] for one in report["components"]},
                             {name: ["reply_limit_not_escalated"] for name in QUICK})
            code, said = self.run_tier("quick", output="runs/plain")
            self.assertEqual((code, "another setup (escalating reply limits)" in said), (2, True), said)

    def test_batch_two_asks_the_next_questions_of_every_benchmark_and_the_run_says_which_they_are(self):
        code, said = self.batch("2", "second")
        self.assertEqual((code, self.asked), (0, [(name, SECOND[name]) for name in QUICK]))
        report, record = self.read("second"), self.read("second", "index-run.json")
        self.assertEqual((report["version"], record["version"], record["setup"]["batch"], record["setup"]["panels"], record["setup"]["tier"], "round" in record["setup"]),
                         (index.VERSION, index.VERSION, 2, SECOND, "quick", False))
        part = {"batch": 2, "of": 4, "first_question": 51, "last_question": 100, "of_questions": 198, "whole": "gpqa-diamond-198-v1"}
        self.assertEqual((report["batch"]["number"], report["batch"]["round"], report["batch"]["components"]["gpqa_diamond"], report["components"][0]["batch"], report["components"][0]["questions"]),
                         (2, 1, part, part, 50))
        self.assertEqual({name: (one["first_question"], one["last_question"], one["of_questions"]) for name, one in report["batch"]["components"].items()},
                         {"gpqa_diamond": (51, 100, 198), "mmlu_pro": (51, 100, 200), "ifbench": (31, 60, 300), "livecodebench": (31, 60, 168)})
        self.assertIn("Batch     2: GPQA Diamond questions 51 to 100 of 198; MMLU-Pro questions 51 to 100 of 200; IFBench questions 31 to 60 of 300; LiveCodeBench v6 questions 31 to 60 of 168. "
                      "Batch 2 of each benchmark: questions that the batches before it did not ask.", said)
        # As in the quick tier itself: the index of one batch has no tool use.
        self.assertEqual((report["index"]["components_counted"], report["index"]["complete"], [one["counted"] for one in report["components"]]), (QUICK[:4], True, [True] * 4))
        # One folder holds one batch.
        code, said = self.batch("3", "second")
        self.assertEqual((code, "another setup (batch, panel of gpqa_diamond" in said), (2, True), said)
        self.assertEqual(self.batch("2", "second")[0], 0)
        # A later batch is shorter: the benchmarks whose questions are all asked are named, and MRCR is asked when it is named.
        del self.asked[:]
        code, said = self.batch("7", "seventh")
        self.assertEqual((code, self.asked), (0, [("ifbench", "ifbench-batch-7-v1")]), said)
        self.assertIn("GPQA Diamond is not asked in batch 7: all 198 of its questions are in batches 1 to 4", said)
        del self.asked[:]
        code, said = self.batch("2", "recall", "--components", "mrcr")
        self.assertEqual((code, self.asked, self.read("recall")["components"][0]["diagnostic"]), (0, [("mrcr", "mrcr-8needle-32k-batch-2-v1")], True), said)
        del self.asked[:]
        code, said = self.batch("2", "talks", "--components", "tau2_retail")  # and so is tau2 retail
        self.assertEqual(self.asked, [("tau2_retail", "tau2-retail-batch-2-v1")], said)

    def test_what_a_batch_goes_with(self):
        for words, sentence in ((("--batch", "2", "--tier", "standard"), "--batch goes with --tier quick"), (("--batch", "0"), "--batch takes a number from 1 on, or next"),
                                (("--batch", "soon"), "--batch takes a number from 1 on, or next"), (("--batch", "11"), "batch 11 asks nothing here: GPQA Diamond: all 198 of its questions are in batches 1 to 4")):
            code, said = self.said("run", "--model", self.file, "--sampler", "temperature=0.6", "--sampler-source", self.SOURCE, "--output", self.root / "runs/x", "--files", self.root / "files", *words)
            self.assertEqual((code, sentence in said, self.asked), (2, True, []), said)
        args = index.argparse.Namespace(tier="quick", batch=3)
        self.assertEqual((index.batch_folder(args, {"label": "m"}), index.batch_folder(index.argparse.Namespace(tier="quick"), {"label": "m"}),
                          index.batch_folder(index.argparse.Namespace(tier="quick", batch=1, batch_round=2), {"label": "m"})),
                         ("index-runs/m-quick-batch-3", "index-runs/m-quick", "index-runs/m-quick-batch-1-round-2"))
        code, said = self.said("plan", "--model", self.file, "--sampler", "temperature=0.6", "--sampler-source", self.SOURCE, "--batch", "4")
        self.assertEqual((code, "%-18s %-31s %9d" % ("GPQA Diamond", "gpqa-diamond-batch-4-v1", 48) in said, "This is batch 4. `pool` reports the batches of one setup together" in said), (0, True, True), said)

    def test_next_takes_the_lowest_batch_that_this_setup_lacks_and_after_the_last_begins_again_with_another_seed(self):
        code, said = self.batch("next", "a")
        self.assertEqual((code, [name for name, _ in self.asked], self.read("a", "index-run.json")["setup"]["batch"]), (0, QUICK, 1))
        self.assertIn("batch 1 is the next for this setup", said)
        asked = {}
        for number in range(2, 11):
            del self.asked[:]
            code, said = self.batch("next", "batch-%d" % number)
            self.assertEqual((code, self.read("batch-%d" % number, "index-run.json")["setup"]["batch"]), (0, number), said)
            asked[number] = [name for name, _ in self.asked]
        self.assertEqual((asked[2], asked[4], asked[5], asked[6], asked[7], asked[10]), (QUICK, QUICK, QUICK[2:], QUICK[2:], ["ifbench"], ["ifbench"]))
        # Every batch is held. The next run asks batch 1 again, with the next seed, in a folder of its own, and says so.
        del self.asked[:]
        code, said = self.run_tier("quick", "--batch", "next", output="runs/again")
        record = self.read("again", "index-run.json")["setup"]
        self.assertEqual((code, self.asked, record["batch"], record["round"], record["seed"]), (0, [(name, index.TIERS["quick"][name]) for name in QUICK], 1, 2, 2), said)
        self.assertIn("so this begins again: batch 1, asking 2, with seed 2", said)
        self.assertIn("This is asking 2 of these batches, with another seed: the same questions, answered anew.", self.read("again")["batch"]["words"])
        del self.asked[:]
        self.assertEqual((self.batch("next", "again-2")[0], self.read("again-2", "index-run.json")["setup"]["batch"], self.read("again-2", "index-run.json")["setup"]["round"]), (0, 2, 2))
        # Another reply limit is another setup, and begins at batch 1.
        del self.asked[:]
        code, said = self.batch("next", "other", "--reply-limit", "gpqa_diamond=16384")
        self.assertEqual((code, self.read("other", "index-run.json")["setup"]["batch"], "round" in self.read("other", "index-run.json")["setup"], len(self.asked)), (0, 1, False, 4))

    def test_a_copy_stays_a_copy_whatever_a_later_run_writes_into_the_folder(self):
        """`run` on a finished folder asks nothing and records the version that was called last. The answers are the ones that the copy has."""
        def pooled(*names):
            code, said = self.said("pool", *(self.root / "runs" / name for name in names), "--json", self.root / "pool.json")
            return code, json.loads((self.root / "pool.json").read_text()), said
        parts = ("--components", "mmlu_pro,ifbench", "--slots", "1")
        for name in (definition.CURRENT, "capability-index-v1.0-candidate.15"):
            index.use(definition.load(name))
            try:
                run, copy, again = ("%s-%s" % (what, name[-2:]) for what in ("run", "copy", "again"))
                with mock.patch.object(index, "commit", lambda: "v0.4.3"):
                    self.assertEqual(self.run_tier("quick", *parts, output="runs/" + run)[0], 0)
                shutil.copytree(self.root / "runs" / run, self.root / "runs" / copy)
                del self.asked[:]
                with mock.patch.object(index, "commit", lambda: "v0.4.4"):
                    self.assertEqual(self.run_tier("quick", *parts, output="runs/" + run)[0], 0)
                self.assertEqual((self.asked, self.read(run, "index-run.json") == self.read(copy, "index-run.json")), ([], False))
                for order in ((run, copy), (copy, run)):
                    code, found, said = pooled(*order)
                    self.assertEqual((code, found["index"], "it is a copy of %s: the same saved replies" % copy in said), (2, None, True), said)
                # Asked again, with the same seed and to the same score: two runs, each question once.
                self.assertEqual(self.run_tier("quick", *parts, output="runs/" + again)[0], 0)
                self.assertEqual([one["score"] for one in self.read(again)["components"]], [one["score"] for one in self.read(run)["components"]])
                for order in ((run, again), (again, run)):
                    code, found, said = pooled(*order)
                    self.assertEqual((code, found["pooled_runs"], found["separated"], [one["asked_more_than_once"] for one in found["components"]]), (0, list(order), [], [50, 30]), said)
                # The folder goes on with another benchmark, and the copy does not: still one run, and the one that holds more stands for both.
                self.assertEqual(self.run_tier("quick", "--components", "gpqa_diamond", "--slots", "1", output="runs/" + run)[0], 0)
                for order in ((run, copy), (copy, run)):
                    code, found, said = pooled(*order)
                    self.assertEqual((code, found["index"], found["pooled_runs"], "it is a copy of %s: the same saved replies" % run in said), (2, None, [run], True), said)
            finally:
                index.use(definition.load())

    def test_a_run_on_another_server_is_no_batch_of_this_setup(self):
        self.assertEqual(self.batch("next", "a")[0], 0)
        given = self.root / "llama-server"
        given.write_bytes(b"another server")
        served = {"server": str(given), "server_sha256": index.sha256_of(given), "runtime": batches.CUSTOM_SERVER}
        with mock.patch.object(index, "server_files", lambda files, kind, binary, say: served):
            for output, number in (("mine", 1), ("mine-2", 2)):  # its own batch 1, and then the one after it
                code, said = self.batch("next", output, "--server-binary", str(given))
                self.assertEqual((code, self.read(output, "index-run.json")["setup"]["batch"]), (0, number), said)
        self.assertEqual(self.batch("next", "b")[0], 0)
        self.assertEqual(self.read("b", "index-run.json")["setup"]["batch"], 2)  # and the pinned server goes on after its own batch 1
        setup = self.read("mine", "index-run.json")["setup"]
        self.assertFalse(batches.same_run_setup(setup, {**setup, "server_sha256": "9" * 64}))
        self.assertTrue(batches.same_run_setup(setup, {**setup, "server_sha256": None}))  # what is not named is no difference

    def test_runs_that_asked_other_benchmarks_with_other_options_are_no_pool(self):
        """From the command line to the pool: `run --components` twice, the second time with another option."""
        rest = ",".join(QUICK[1:])
        self.assertEqual([self.run_tier("quick", "--components", names, output="runs/" + name)[0] for name, names in (("gpqa", QUICK[0]), ("rest", rest))], [0, 0])
        self.assertEqual(self.said("pool", self.root / "runs/gpqa", self.root / "runs/rest")[0], 0)
        for name, words, why in (("sampler", ("--sampler", "temperature=1.0,top_p=0.95"), "sampler (temperature: 0.6 and 1.0)"),
                                 ("limit", ("--reply-limit", "mmlu_pro=2048"), "reply limits by hand (mmlu_pro: none and [2048])"),
                                 ("first-limit", ("--reply-limit", "mmlu_pro=8192"), "reply limits by hand (mmlu_pro: none and [8192])")):  # the index's first limit, and never the next
            self.assertEqual(self.run_tier("quick", "--components", rest, *words, output="runs/" + name)[0], 0)
            for order in (("gpqa", name), (name, "gpqa")):
                code, said = self.said("pool", *(self.root / "runs" / one for one in order), "--json", self.root / "pool.json")
                self.assertEqual((code, json.loads((self.root / "pool.json").read_text())["index"], "INDEX" in said), (2, None, False), said)
                self.assertIn(why if order[0] == "gpqa" else why.split(" (")[0] + " (", said)

    def test_next_does_not_ask_again_what_a_standard_run_of_the_setup_holds(self):
        # Where the standard tier asks with the limits of the quick tier, as every tier did up to candidate.6, its run is of the same setup
        # as a batch: it holds batches 1 and 2 of two benchmarks and 1 to 3 of three.
        with mock.patch.object(index, "reply_ladders", lambda args: {name: [8192, 32768] for name in ("gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench", "mrcr")}):
            self.assertEqual(self.run_tier("standard", output="runs/standard")[0], 0)
            del self.asked[:]
            code, said = self.batch("next", "a")
        self.assertEqual((code, self.asked, self.read("a", "index-run.json")["setup"]["batch"]),
                         (0, [("gpqa_diamond", GPQA[2]), ("mmlu_pro", "mmlu-pro-compare-batch-3-v1")], 3), said)
        self.assertIn("IFBench is not asked in batch 3: standard holds batch 3 of it for this setup", said)

    def test_a_standard_run_of_today_asks_with_other_limits_and_is_no_batch_of_the_quick_tiers_setup(self):
        self.assertEqual(self.run_tier("standard", output="runs/standard")[0], 0)
        self.assertEqual(self.read("standard", "index-run.json")["setup"]["reply_ladders"],
                         {**{name: [8192, 32768, 65536] for name in ("gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench")}, "mrcr": [8192, 32768]})
        del self.asked[:]
        code, said = self.batch("next", "a")  # another last limit is another measurement, so nothing of the standard run counts as held
        self.assertEqual((code, self.asked, self.read("a", "index-run.json")["setup"]["batch"]), (0, [(name, index.TIERS["quick"][name]) for name in QUICK], 1), said)

    def test_runs_that_reach_the_same_last_limit_in_other_ways_are_neither_pooled_nor_compared(self):
        self.assertEqual(self.run_tier("quick", output="runs/short")[0], 0)
        with mock.patch.object(index, "reply_ladders", lambda args: {name: [8192, 16384, 32768] for name in QUICK[:4]}):  # the same first and last limit, and one between
            self.assertEqual(self.run_tier("quick", "--seed", "2", output="runs/every")[0], 0)
        rows = {name: {one["component"]: one for one in self.read(name)["components"]} for name in ("short", "every")}
        self.assertEqual([(rows[name]["gpqa_diamond"]["reply_limits_asked"], rows[name]["gpqa_diamond"]["reply_limit"], rows[name]["gpqa_diamond"]["reply_ceiling"]) for name in rows],
                         [([8192, 32768], 8192, 32768), ([8192, 16384, 32768], 8192, 32768)])
        code, said = self.said("compare", self.root / "runs/short", self.root / "runs/every", "--json", self.root / "compare.json")
        found = json.loads((self.root / "compare.json").read_text())
        self.assertEqual((code, [(note["what"], note["done"], note["values"]) for note in found["notes"]], found["components_left_out"], found["pairs"], len(found["runs"])),
                         (0, [("reply_limit", "left_out", [[8192, 32768], [8192, 16384, 32768]])] * 4, QUICK, [], 2), said)
        self.assertEqual(said.count("GPQA Diamond, MMLU-Pro, IFBench, LiveCodeBench v6 are left out of the differences: short and every had other reply limits (8,192 then 32,768; 8,192 then 16,384 then 32,768 tokens)"), 1, said)
        code, said = self.said("pool", self.root / "runs/short", self.root / "runs/every", "--json", self.root / "pool.json")
        pooled = json.loads((self.root / "pool.json").read_text())
        self.assertEqual((pooled["pooled_runs"], [(one["run"], one["component"]) for one in pooled["separated"]]), (["every"], [("short", name) for name in QUICK]))
        self.assertIn("  short, GPQA Diamond, MMLU-Pro, IFBench, LiveCodeBench v6: another setup than every: reply limits (8,192 then 16,384 then 32,768; 8,192 then 32,768 tokens)", said)
        self.assertFalse(batches.same_run_setup(*(self.read(name, "index-run.json")["setup"] for name in ("short", "every"))))
        # And a folder keeps the limits it began with: the same folder is not continued with others.
        with mock.patch.object(index, "reply_ladders", lambda args: {name: [8192, 16384, 32768] for name in QUICK[:4]}):
            code, said = self.run_tier("quick", output="runs/short")
        self.assertEqual(code, 2)
        self.assertIn("reply limits of gpqa_diamond between its first and its last", said)

    def test_on_cards_a_quick_run_asks_once_with_the_last_limit_where_that_loads_and_with_both_limits_where_not(self):
        self.no_room = {"mmlu_pro"}
        with mock.patch.object(index, "accelerator", lambda: "cuda"):
            code, said = self.run_tier("quick", "--slots", "4", output="runs/cards")
        self.assertEqual(code, 0, said)
        asked = [(name, request["limits"]["output_tokens_per_item"], request.get("concurrency", 1), request.get("escalation"), request["server"]["context_tokens"])
                 for (name, _), request in zip(self.asked, self.requests)]
        both = {"ceiling_tokens": 32768, "limits": [8192, 32768]}
        self.assertEqual(asked, [
            ("gpqa_diamond", 32768, 4, None, 40960),  # once, four at once, each with the context of the last limit
            ("mmlu_pro", 32768, 4, None, 40960), ("mmlu_pro", 8192, 4, both, 16384),  # the cards did not hold that: the first limit, and what runs out again
            ("ifbench", 32768, 4, None, 40960),
            ("livecodebench", 32768, 4, None, 34816)])  # its programs are tested after the last reply, so it is asked like the others
        self.assertIn("the server could not load the model for 4 questions at once with 32,768 tokens each; asking with 8,192 and then 32,768 instead", said)
        rows = {one["component"]: one for one in self.read("cards")["components"]}
        self.assertEqual({name: (one["reply_limits_asked"], one["reply_limit"], one["reply_ceiling"]) for name, one in rows.items()}, {
            "gpqa_diamond": ([32768], 32768, None), "mmlu_pro": ([8192, 32768], 8192, 32768), "ifbench": ([32768], 32768, None),
            "livecodebench": ([32768], 32768, None)})
        # Asked once with the tier's last limit is the definition's own way, so no caveat calls it another measurement than the definition's.
        self.assertNotIn("reply_limit_not_escalated", [caveat["caveat"] for one in rows.values() for caveat in one.get("caveats") or []])
        setup = self.read("cards", "index-run.json")["setup"]
        self.assertEqual((setup["reply_limits"]["gpqa_diamond"], setup["reply_ceilings"]["gpqa_diamond"], setup["reply_ladders"]["gpqa_diamond"], setup["escalation"]["one_limit_where_it_fits"]),
                         (8192, 32768, [8192, 32768], True))
        # The same command again asks nothing again, and a folder that has asked keeps what it began with.
        del self.asked[:]
        with mock.patch.object(index, "accelerator", lambda: "cuda"):
            self.assertEqual(self.run_tier("quick", "--slots", "4", output="runs/cards")[0], 0)
        # A run that asked with both limits and one that asked once are two measurements, on the benchmarks where they did. MMLU-Pro was asked with both in
        # each run, so the pair keeps it.
        self.assertEqual(self.run_tier("quick", "--seed", "2", output="runs/both")[0], 0)
        code, said = self.said("compare", self.root / "runs/cards", self.root / "runs/both", "--json", self.root / "compare.json")
        found = json.loads((self.root / "compare.json").read_text())
        apart = ["gpqa_diamond", "ifbench", "livecodebench"]
        self.assertEqual([(note["component"], note["what"], note["values"], note["done"]) for note in found["notes"] if note["what"].startswith("reply")],
                         [(name, "reply_limit", [[32768], [8192, 32768]], "left_out") for name in apart])
        self.assertEqual((code, found["components_left_out"], [list(pair["components"]) for pair in found["pairs"]], [list(run["scores"]) for run in found["runs"]]),
                         (0, apart, [["mmlu_pro"]], [sorted(QUICK)] * 2), said)
        code, said = self.said("pool", self.root / "runs/cards", self.root / "runs/both", "--json", self.root / "pool.json")
        pooled = json.loads((self.root / "pool.json").read_text())
        self.assertEqual((code, [(one["run"], one["component"], one["differs_in"]) for one in pooled["separated"]], {one["component"]: [each["run"] for each in one["runs"]] for one in pooled["components"]}),
                         (0, [("cards", name, ["reply limits (8,192 then 32,768; 32,768 tokens)"]) for name in apart], {name: ["cards", "both"] if name == "mmlu_pro" else ["both"] for name in QUICK}), said)
        self.assertEqual([one["setup"]["reply limits"] for one in pooled["components"]], [[8192, 32768]] * 4)
        # As the lane records the two: the context of the first limit, to which it adds the difference for the last.
        once, climbed = {"limits": {"output_tokens_per_item": 32768}, "server": {"context_tokens": 40960}}, {
            "limits": {"output_tokens_per_item": 8192}, "server": {"context_tokens": 16384}, "escalation": {"escalates": True, "limits": [8192, 32768], "ceiling_tokens": 32768}}
        self.assertEqual(batches.differs_in(batches.setup_of(once, {}, {}), batches.setup_of(climbed, {}, {})), ["reply limits (32,768; 8,192 then 32,768 tokens)"])
        self.assertEqual(batches.setup_of(climbed, {}, {})["context"], 40960)
        self.assertNotEqual(batches.setup_of(once, {}, {}), batches.setup_of({**climbed, "escalation": {"escalates": False}}, {}, {}))
        self.assertTrue(batches.same_run_setup(*(self.read(name, "index-run.json")["setup"] for name in ("cards", "both"))))
        # A --reply-limit of some other size is still another measurement than the definition's, and says so.
        code, said = self.run_tier("quick", "--reply-limit", "gpqa_diamond=16384", "--components", "gpqa_diamond", output="runs/fixed")
        self.assertIn("reply_limit_not_escalated", [caveat["caveat"] for caveat in self.read("fixed")["components"][0]["caveats"]])
        # So is the quick tier's last limit in a tier that goes further, and a tier's own last limit is not.
        for tier, fixed, said_there in (("quick", 32768, False), ("standard", 32768, True), ("standard", 65536, False)):
            name = "fixed-%s-%d" % (tier, fixed)
            self.run_tier(tier, "--reply-limit", "gpqa_diamond=%d" % fixed, "--components", "gpqa_diamond", output="runs/" + name)
            self.assertEqual("reply_limit_not_escalated" in [caveat["caveat"] for caveat in self.read(name)["components"][0]["caveats"]], said_there, name)

    def test_runs_without_one_benchmark_asked_with_the_same_limits_are_both_shown_and_have_no_winner(self):
        with mock.patch.object(index, "accelerator", lambda: "cuda"):
            self.assertEqual(self.run_tier("quick", "--slots", "4", output="runs/once")[0], 0)
            self.assertEqual(self.run_tier("quick", "--slots", "4", "--seed", "2", output="runs/once-too")[0], 0)
            self.no_room = set(QUICK)
            self.assertEqual(self.run_tier("quick", "--slots", "4", output="runs/climbed")[0], 0)
        folders = [self.root / "runs" / name for name in ("once", "climbed", "once-too")]
        code, said = self.said("compare", *folders[:2], "--json", self.root / "two.json")
        found = json.loads((self.root / "two.json").read_text())
        self.assertEqual((code, found["pairs"], found["components_left_out"], [(run["run"], list(run["scores"]), run["index"]["value"] is not None) for run in found["runs"]]),
                         (0, [], QUICK, [("once", sorted(QUICK), True), ("climbed", sorted(QUICK), True)]), said)
        self.assertIn("once and climbed had other reply limits (32,768; 8,192 then 32,768 tokens), which is another measurement", said)
        self.assertIn(index.NOT_MATCHED, said)
        self.assertNotIn("Differences on the same questions", said)
        # Two that asked in the same way have their difference and are pooled, also beside one that did not.
        code, said = self.said("compare", *folders, "--json", self.root / "three.json")
        found = json.loads((self.root / "three.json").read_text())
        self.assertEqual((code, [sorted(pair["components"]) for pair in found["pairs"]], len(found["pairs_not_compared"]), len(found["runs"])), (0, [sorted(QUICK)], 2, 3), said)
        self.assertIn("not compared between runs with other reply limits, which is another measurement (32,768: once, once-too; 8,192 then 32,768: climbed)", said)
        code, said = self.said("pool", *folders, "--json", self.root / "pool.json")
        pooled = json.loads((self.root / "pool.json").read_text())
        self.assertEqual((code, pooled["pooled_runs"], [one["run"] for one in pooled["separated"]]), (0, ["once", "once-too"], ["climbed"] * 4), said)

    def lose_limits(self, name, components=QUICK, limits=None, ceiling=True):
        """The lane records of a run that asked again what ran out, without the limits it asked with (or with these). Its flag and ceiling stay."""
        for component in components:
            path = self.root / "runs" / name / "runs" / component / "report.json"
            report = json.loads(path.read_text())
            self.assertTrue(report["identity"]["escalation"]["escalates"], component)
            if limits is None:
                del report["identity"]["escalation"]["limits"]
            else:
                report["identity"]["escalation"]["limits"] = limits
            if not ceiling:
                del report["identity"]["escalation"]["ceiling_tokens"]
            report["identity_sha256"] = lane._digest(report["identity"])
            path.write_text(json.dumps(report))
            made.regraded(path.parent)
        self.said("report", "--output", self.root / "runs" / name)

    def test_a_run_that_asked_again_and_does_not_say_with_which_limits_is_matched_with_nothing(self):
        with mock.patch.object(index, "accelerator", lambda: "cuda"):
            self.assertEqual(self.run_tier("quick", "--slots", "4", output="runs/once")[0], 0)  # a fixed control: one limit, known
            self.assertEqual(self.run_tier("quick", "--slots", "4", "--seed", "2", output="runs/once-too")[0], 0)
            self.no_room = set(QUICK)
            for name, seed in (("known", "3"), ("lost", "4"), ("lost-too", "5"), ("partly", "6"), ("odd", "7"), ("bare", "8"), ("bare-too", "9")):
                self.assertEqual(self.run_tier("quick", "--slots", "4", "--seed", seed, output="runs/" + name)[0], 0)
        def folder(name):
            return self.root / "runs" / name
        # An old summary without the list is rebuilt from the lane's record, which has it.
        saved = json.loads((folder("known") / "index-report.json").read_text())
        for row in saved["components"]:
            row.pop("reply_limits_asked", None), row.pop("reply_limits_count_as", None)
        (folder("known") / "index-report.json").write_text(json.dumps(saved))
        self.said("report", "--output", folder("known"))
        self.assertEqual({one["component"]: one["reply_limits_asked"] for one in self.read("known")["components"]}, {name: [8192, 32768] for name in QUICK})
        self.lose_limits("lost"), self.lose_limits("lost-too"), self.lose_limits("partly", ["mmlu_pro"])
        self.lose_limits("odd", limits=[8192, 16384])  # a list that does not end at the ceiling says nothing either
        for name in ("lost", "lost-too", "odd"):
            rows = self.read(name)["components"]
            self.assertEqual([(one["reply_limits_asked"], one["score"] is not None, one["reply_ceiling"]) for one in rows], [(None, True, 32768)] * 4, name)  # each score stands
        self.lose_limits("bare", ceiling=False), self.lose_limits("bare-too", ceiling=False)  # the ceiling lost too: only the flag says that it asked again
        for name in ("bare", "bare-too"):
            self.assertEqual([(one["reply_limits_asked"], one["score"] is not None, one["reply_ceiling"]) for one in self.read(name)["components"]], [(None, True, None)] * 4, name)
        # Two unknowns, in both orders, and one unknown beside a known, in both orders: no pair, and no pool of two.
        for first, second in (("lost", "lost-too"), ("lost-too", "lost"), ("lost", "known"), ("known", "lost"), ("odd", "known"),
                              ("bare", "bare-too"), ("bare-too", "bare"), ("bare", "known"), ("bare", "once"), ("once", "bare"), ("lost", "bare")):
            code, said = self.said("compare", folder(first), folder(second), "--json", self.root / "pair.json")
            found = json.loads((self.root / "pair.json").read_text())
            self.assertEqual((code, found["pairs"], found["components_left_out"], [run["index"]["value"] is not None for run in found["runs"]]), (0, [], QUICK, [True, True]), (first, second, said))
            self.assertIn("reply limits that are not all recorded", said)
            code, said = self.said("pool", folder(first), folder(second), "--json", self.root / "pool.json")
            pooled = json.loads((self.root / "pool.json").read_text())
            unknown = [name for name in (first, second) if name not in ("known", "once")]
            self.assertEqual(sorted(set(pooled["pooled_runs"])), [name for name in (first, second) if name in ("known", "once")], (first, second, said))
            self.assertEqual(sorted({one["run"] for one in pooled["separated"] if one.get("differs_in") == ["reply limits"]}), sorted(unknown), (first, second, said))
            self.assertIn("its record does not say with which reply limits", said)
        # One benchmark unknown: the other three keep their pair and their pool, whichever run is named first.
        for first, second in (("partly", "known"), ("known", "partly")):
            code, said = self.said("compare", folder(first), folder(second), "--json", self.root / "pair.json")
            found = json.loads((self.root / "pair.json").read_text())
            self.assertEqual((code, [sorted(pair["components"]) for pair in found["pairs"]], found["components_left_out"]), (0, [sorted(set(QUICK) - {"mmlu_pro"})], ["mmlu_pro"]), said)
            code, said = self.said("pool", folder(first), folder(second), "--json", self.root / "pool.json")
            pooled = json.loads((self.root / "pool.json").read_text())
            self.assertEqual((code, sorted(pooled["pooled_runs"]), [(one["run"], one["component"]) for one in pooled["separated"]]), (0, ["known", "partly"], [("partly", "mmlu_pro")]), said)
        # The fixed control is as it was.
        code, said = self.said("compare", folder("once"), folder("once-too"), "--json", self.root / "pair.json")
        self.assertEqual([sorted(pair["components"]) for pair in json.loads((self.root / "pair.json").read_text())["pairs"]], [sorted(QUICK)], said)

    SPARK = {"cache_mib_per_token": 0.03, "other_mib": 3000.0}  # an invented small model: 1,229 MiB for a question of 40,960 tokens

    def on_cards(self, output, *extra, memory=SPARK, free=24564.0, room=99, tier="quick"):
        """A run on stand-in cards. `room` is how many at once the server really loads, whatever was worked out."""
        looks, plain = [], lane.run

        def loads(request, folder, *given, **named):
            if request.get("concurrency", 1) > room:
                self.asked.append(("no room", request["concurrency"]))
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": {}, "attempts": [{"outcome": "refused: " + index.NO_ROOM}]}))
                raise lane.HarnessError(index.NO_ROOM + "; see private/server.log")
            report = plain(request, folder, *given, **named)
            if "concurrency" in request:  # as the lane records it
                report["identity"]["concurrency"] = request["concurrency"]
                made.left_by_the_lane(folder, report, regrade=None)
                (folder / "run.json").write_text(json.dumps({"state": report["state"], "identity": {"concurrency": request["concurrency"]}, "attempts": [{"asked": True}]}))
            return report

        def look(request, cache, say):
            looks.append(request)
            if isinstance(memory, Exception):
                raise memory
            return memory
        del self.asked[:], self.requests[:]
        with mock.patch.object(index, "accelerator", lambda: "cuda"), mock.patch.object(escalate, "memory_of", look), mock.patch.object(escalate, "free_gpu_mib", lambda: free), \
                mock.patch.object(lane, "run", loads):
            code, said = self.run_tier(tier, *extra, output="runs/" + output)
        return code, said, looks, [(request.get("concurrency", 1), request["limits"]["output_tokens_per_item"]) for request in self.requests]

    def test_the_cards_free_memory_decides_how_many_a_quick_run_asks_at_once(self):
        code, said, looks, asked = self.on_cards("many")
        # 24,564 MiB less 3%, 512 and the model's 3,000 leave 20,315: 16 of 1,229 each, and 16 is the most.
        self.assertEqual((code, asked), (0, [(16, 32768)] * 4), said)
        self.assertEqual((len(looks), "concurrency" in looks[0]), (1, False))  # one look for the whole run, with a single question's context
        rows, setup = {one["component"]: one for one in self.read("many")["components"]}, self.read("many", "index-run.json")["setup"]
        self.assertEqual((setup["slots"], setup["at_once"]), (16, {"chosen_by": "the_cards_free_memory", "most": 16}))
        self.assertEqual((rows["gpqa_diamond"]["slots"], rows["gpqa_diamond"]["at_once_chosen"]),
                         (16, {"asked": 16, "used": 16, "because": escalate.THE_MOST, "memory": {"free_mib": 24564, "model_and_buffers_mib": 3000, "each_mib": 1229}}))
        self.assertIn("at most 16 at once, by the cards' memory", said)
        # The same command again asks nothing, looks at nothing and keeps what the rows say.
        code, _, looks, asked = self.on_cards("many", free=9000.0)
        self.assertEqual((code, looks, {one["component"]: one.get("at_once_chosen") for one in self.read("many")["components"]}), (0, [], {name: one.get("at_once_chosen") for name, one in rows.items()}))
        # A number given by hand is that number, and another setup for the folder.
        self.assertEqual(self.on_cards("many", "--slots", "16")[0], 2)
        code, said, looks, asked = self.on_cards("hand", "--slots", "6")
        self.assertEqual((code, looks, asked[:4], "at_once" in self.read("hand", "index-run.json")["setup"]), (0, [], [(6, 32768)] * 4, False))
        # How many were asked at once is no part of a setup: the two runs are pooled.
        code, said = self.said("pool", self.root / "runs/many", self.root / "runs/hand", "--json", self.root / "pool.json")
        self.assertEqual(json.loads((self.root / "pool.json").read_text())["separated"], [])

    def test_a_standard_run_asks_as_many_as_the_cards_hold_and_pools_and_compares_with_one_of_candidate_11(self):
        code, said, looks, _ = self.on_cards("new", tier="standard")
        self.assertEqual((code, len(looks)), (0, 1), said)
        asked = {name: (request.get("concurrency", 1), card_sampling.FIELD in request["server"], request["limits"]["output_tokens_per_item"], (request.get("escalation") or {}).get("limits"))
                 for (name, _), request in zip(self.asked, self.requests)}
        ladder = [8192, 32768, 65536]  # the first limit first, and not one asking with the last: that is the quick tier's alone
        self.assertEqual(asked, {**{name: (16, True, 8192, ladder) for name in ("gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench")},
                                 "tau2_retail": (1, False, 8192, None), "mrcr": (1, True, 8192, [8192, 32768])})  # one conversation at a time, and no card for one that offers tools
        rows = {one["component"]: one for one in self.read("new")["components"]}
        self.assertEqual(rows["tau2_retail"]["sampling"]["because"], card_sampling.TOOLS)
        self.assertFalse({"tau2_retail", "mrcr"} & {name for name, one in rows.items() if one.get("at_once_chosen")})
        # The same tier as candidate.11 had it: four at once, on the processor.
        index.use(definition.load("capability-index-v1.0-candidate.11"))
        try:
            code, said, looks, _ = self.on_cards("old", "--seed", "2", tier="standard")
        finally:
            index.use(definition.load())
        self.assertEqual((code, looks, {(request.get("concurrency", 1), card_sampling.FIELD in request["server"]) for request in self.requests}), (0, [], {(4, False), (1, False)}), said)
        self.assertEqual([self.read(name, "index-run.json")["setup"]["definition"]["index"][-2:] for name in ("old", "new")], ["11", "16"])
        for order in (("old", "new"), ("new", "old")):
            code, said = self.said("pool", *(self.root / "runs" / name for name in order), "--json", self.root / "pool.json")
            found = json.loads((self.root / "pool.json").read_text())
            self.assertEqual((code, found["index"], {tuple(part.split(" (")[0] for part in one["differs_in"]) for one in found["separated"]}), (2, None, {("definition",)}), said)  # all else is the same
            code, said = self.said("compare", *(self.root / "runs" / name for name in order), "--json", self.root / "compare.json")
            found = json.loads((self.root / "compare.json").read_text())
            self.assertEqual((code, len(found["pairs"]), found["components_left_out"], {(note["what"], note["done"]) for note in found["notes"]}),
                             (0, 1, [], {("at_once", "noted"), ("sampling_place", "noted")}), said)
        setups = [self.read(name, "index-run.json")["setup"] for name in ("old", "new")]
        self.assertEqual([batches.same_run_setup(one, setups[1]) for one in (setups[0], {**setups[0], "definition": setups[1]["definition"]})], [False, True])

    def test_how_many_at_once_goes_by_each_benchmarks_own_context(self):
        code, said, _, _ = self.on_cards("some", free=8000.0, tier="standard")
        # 8,000 MiB less 3%, 512 and the model's 3,000 leave 4,248. A question of GPQA Diamond has 16,384 tokens and takes 492, one of LiveCodeBench 10,240 and 307.
        found = {name: (request.get("concurrency", 1), request["server"]["context_tokens"]) for (name, _), request in zip(self.asked, self.requests)}
        self.assertEqual((code, found["gpqa_diamond"], found["livecodebench"], found["mrcr"][0]), (0, (8, 16384), (13, 10240), 1), said)
        # The full tier's BBEH mini is asked several at once too. Whatever a benchmark's context is, that many of it fit.
        code, said, _, _ = self.on_cards("full", "--components", "gpqa_diamond,ifbench,livecodebench,bbeh_mini", free=8000.0, tier="full")
        self.assertEqual((code, len(self.requests)), (0, 4), said)
        for request in self.requests:
            each = self.SPARK["cache_mib_per_token"] * request["server"]["context_tokens"]
            self.assertEqual(request["concurrency"], min(16, int(4248 // each)), request["panel"])
        # With room for less than one question of a long context, one is asked, and the server says whether it loads.
        self.assertEqual(escalate.first_slots(16, 4, 131072, self.SPARK, 6000.0)[0], 1)

    def test_a_quick_run_on_cards_asks_to_sample_there_and_with_a_plain_sampler_that_counts_as_the_processor(self):
        code, said, looks, _ = self.on_cards("card")
        self.assertEqual((code, [request["server"].get(card_sampling.FIELD) for request in self.requests], card_sampling.FIELD in looks[0]["server"]), (0, [True] * 4, False), said)
        self.assertEqual(self.read("card")["setup"]["sampling_on_card"], {"asked": True, "because": "the_tier_asks_where_the_sampler_is_plain"})
        self.assertEqual({one["sampling"]["ran_on"] for one in self.read("card")["components"]}, {"card"})
        page = (self.root / "runs/card/index-report.html").read_text()
        self.assertEqual((said.count("Sampling ran on the graphics card.\n"), page.count("<tr><th>Sampling ran</th><td>on the graphics card</td></tr>")), (1, 1))
        # The same run on the processor: with a plain sampler the same setup for the pool, for a comparison and for `--batch next`, and each says where it was.
        with mock.patch.object(index, "asks_for_the_card", lambda *_: False):
            code, said, _, _ = self.on_cards("processor", "--seed", "2")
        self.assertEqual((code, [card_sampling.FIELD in request["server"] for request in self.requests]), (0, [False] * 4))
        self.assertIn("Sampling ran on the processor (not asked for the card).\n", said)
        code, said = self.said("pool", self.root / "runs/card", self.root / "runs/processor", "--json", self.root / "pool.json")
        found = json.loads((self.root / "pool.json").read_text())
        self.assertEqual((code, found["pooled_runs"], found["separated"], found["pooled_all_the_same"]["where sampling ran"]), (0, ["card", "processor"], [], ["card", "processor"]))
        self.assertEqual({(one["setup"]["sampling counts"], one["sampling"]["ran_on"], one["sampling"]["counts_as"]) for one in found["components"]}, {("as_the_processor", "both", "as_the_processor")})
        self.assertIn("where sampling ran (card; processor)", said)
        code, said = self.said("compare", self.root / "runs/card", self.root / "runs/processor", "--json", self.root / "compare.json")
        found = json.loads((self.root / "compare.json").read_text())
        note = found["notes"][0]
        self.assertEqual((code, len(found["pairs"]), found["components_left_out"], len(found["notes"]), note["what"], note["done"], note["values"][1]["IFBench"]), (0, 1, [], 1, "sampling_place", "noted", "processor"), said)
        self.assertEqual(said.count("card and processor sampled in other places (card; processor). With these samplers both count as the processor, and that leaves nothing out."), 1, said)
        # With a top-k and a penalty the card is another matter: said once for all benchmarks, each run keeps its own index, and none is named as higher.
        kept = {}
        for name in ("card", "processor"):
            saved = self.read(name, "index-run.json")
            kept[name] = json.dumps(saved)
            saved["setup"]["model"]["sampler_sent"] = NOT_PLAIN
            (self.root / "runs" / name / "index-run.json").write_text(json.dumps(saved))
        code, said = self.said("compare", self.root / "runs/card", self.root / "runs/processor", "--json", self.root / "compare.json")
        found = json.loads((self.root / "compare.json").read_text())
        self.assertEqual((code, found["pairs"], found["components_left_out"], {note["what"] for note in found["notes"]}), (0, [], QUICK[:4], {"sampling"}), said)
        self.assertEqual((said.count("left out of the differences"), "is higher" in said, index.NOT_MATCHED in said, index.OWN_INDEX in said), (1, False, True, True), said)
        self.assertEqual(found["runs"][0]["index"]["value"], 48.3)
        for name in ("card", "processor"):
            (self.root / "runs" / name / "index-run.json").write_text(kept[name])
        setups = [self.read(name, "index-run.json")["setup"] for name in ("card", "processor")]
        elsewhere = {**setups[1], "sampling_on_card": {"asked": False}}
        self.assertTrue(batches.same_run_setup(setups[0], elsewhere))
        other = [{**setup, "model": {**setup["model"], "sampler_sent": NOT_PLAIN}} for setup in (setups[0], elsewhere)]  # as only candidate.9 asked for the card
        self.assertEqual((batches.same_run_setup(*other), batches.same_run_setup(other[0], other[0])), (False, True))
        # A folder from before the setting is continued as it was: the setup is the same one, and what is finished is not asked again.
        saved = self.read("card", "index-run.json")
        del saved["setup"]["sampling_on_card"]
        (self.root / "runs/card/index-run.json").write_text(json.dumps(saved))
        code, said, _, asked = self.on_cards("card")
        self.assertEqual((code, asked), (0, []), said)

    def test_a_model_with_a_top_k_or_a_penalty_samples_on_the_processor_and_the_report_says_why(self):
        for name, sampler in (("top-k", "temperature=0.6,top_k=20"), ("penalty", "temperature=0.6,repeat_penalty=1.1")):
            code, said, _, _ = self.on_cards(name, "--sampler", sampler)
            self.assertEqual((code, [card_sampling.FIELD in request["server"] for request in self.requests]), (0, [False] * 4), said)
            self.assertEqual(self.read(name)["setup"]["sampling_on_card"], {"asked": False, "because": card_sampling.SAMPLER})
            self.assertEqual([one["sampling"] for one in self.read(name)["components"]], [{"asked": False, "ran_on": "processor", "because": card_sampling.SAMPLER, "counts_as": "as_the_processor"}] * 4)
            self.assertIn("Sampling ran on the processor (the model's sampler has a top-k or a penalty).\n", said)

    def test_a_benchmark_that_has_begun_keeps_the_place_it_began_with(self):
        self.breaks["ifbench"] = "wall_time_limit"
        with mock.patch.object(index, "asks_for_the_card", lambda *_: False):
            self.on_cards("begun")
        self.assertEqual(index.settled_on_card(self.root / "runs/begun/runs/ifbench"), False)
        self.breaks.clear()
        code, said, _, _ = self.on_cards("begun")
        self.assertEqual((code, [card_sampling.FIELD in request["server"] for request in self.requests]), (0, [False]), said)

    def test_a_benchmark_killed_between_two_limits_keeps_its_replies_and_what_it_began_with(self):
        """Its own run.json names no attempt then: only its rungs' do."""
        self.breaks["gpqa_diamond"] = "wall_time_limit"
        code, said, _, asked = self.on_cards("killed", free=8000.0)
        self.assertEqual(asked[0], (8, 8192), said)
        folder = self.root / "runs/killed/runs/gpqa_diamond"
        rung = folder / "rungs/8192"
        rung.mkdir(parents=True)
        (rung / "replies").write_text("hours of work")
        (rung / "run.json").write_text(json.dumps({"state": "complete", "attempts": [{"asked": True}]}))
        begun = {"concurrency": 8, "limits": {"output_tokens_per_item": 8192}, "escalation": {"escalates": True, "limits": [8192, 32768]}, "server": {card_sampling.FIELD: True}}
        (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": begun, "attempts": []}))
        (folder / "report.json").unlink()  # a report is written when a run ends
        self.breaks.clear()
        code, said, _, asked = self.on_cards("killed", "--components", "gpqa_diamond")  # with room for sixteen now
        self.assertEqual((asked, (rung / "replies").is_file()), ([(8, 8192)], True), said)
        # A folder that was begun and never asked holds nothing to keep.
        (rung / "run.json").write_text(json.dumps({"state": "incomplete", "attempts": [{"outcome": "refused"}]}))
        (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": begun, "attempts": []}))
        self.assertFalse(index.asked_before(folder))

    def left(self, name, files):
        """A folder of GPQA Diamond as an abrupt end left it: each file with its text, or as JSON."""
        folder = self.root / "runs" / name / "runs/gpqa_diamond"
        for path, content in files.items():
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_text(content if isinstance(content, str) else json.dumps(content))
        return folder

    def test_a_folder_whose_reply_limit_was_asked_is_kept_and_what_it_cannot_tell_is_refused_intact(self):
        begun = {"state": "incomplete", "identity": {"concurrency": 4}, "attempts": []}
        # As an independent review left it: the folder's own record names no attempt, and that of its first limit says that it asked.
        folder = self.left("less", {"run.json": begun, "rungs/8192/run.json": {**begun, "attempts": [{"asked": True}]}, "rungs/8192/kept.example": "marker"})
        self.on_cards("less", free=6500.0)
        self.assertEqual((folder / "rungs/8192/kept.example").read_text(), "marker")
        refused = {"outcome": "refused: " + index.NO_ROOM}
        for name, files, why in (
                ("output", {"run.json": begun, "rungs/8192/run.json": {**begun, "attempts": [refused]}, "rungs/8192/private/harness/predictions/m/a.jsonl": "{}"},
                 "gpqa_diamond/rungs/8192/private/harness is there and no attempt says that a question was asked"),
                ("report", {"run.json": {**begun, "attempts": [refused]}, "report.json": made.report_of("gpqa_diamond", GPQA[0], state="incomplete", outcome="killed")}, "gpqa_diamond/report.json is there and no attempt says that a question was asked"),
                ("stranger", {"run.json": begun, "replies": "hours of work"}, "gpqa_diamond/replies is there and no attempt says that a question was asked"),
                ("torn", {"run.json": begun, "rungs/8192/run.json": '{"attempts": ['}, "gpqa_diamond/rungs/8192/run.json cannot be read"),
                ("torn-first", {"run.json": "{"}, "gpqa_diamond/run.json cannot be read"),
                ("no-record", {"run.json": begun, "rungs/8192/private/server.log": "loaded"}, "gpqa_diamond/rungs/8192 holds files and no run.json"),
                ("no-parent", {"rungs/8192/run.json": {**begun, "attempts": [{"asked": True}]}}, "gpqa_diamond holds files and no run.json")):
            folder = self.left(name, files)
            before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
            code, said, _, asked = self.on_cards(name, free=6500.0)
            self.assertEqual((code, len(asked), {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}), (2, 3, before), name)  # the other three are asked
            row = self.read(name)["components"][0]
            self.assertEqual((row["score"], why in row["problem"], "Nothing in it was changed." in row["problem"], why in said), (None, True, True, True), (name, row["problem"]))
            self.assertRaises(index.IndexError_, index.remove_unasked, folder)
            self.assertTrue(folder.is_dir())

    def test_a_folder_in_which_only_the_model_failed_to_load_begins_again(self):
        begun = {"state": "incomplete", "identity": {"concurrency": 4}, "attempts": []}
        for name, attempts in (("never", []), ("refused", [{"outcome": "refused: " + index.NO_ROOM}]), ("killed-loading", [{"outcome": "running", "wall_seconds": 3.0}])):
            folder = self.left(name, {"run.json": begun, "rungs/8192/run.json": {**begun, "attempts": attempts}, "rungs/8192/private/server.log": "out of memory",
                                      "rungs/8192/private/dataset/a.jsonl": "{}", "rungs/8192/.lock": "", "rungs/8192/private/.env": ""})
            (folder / "rungs/8192/private/harness").mkdir()
            self.assertIsNone(index.unclear(folder), name)
            code, said, _, asked = self.on_cards(name, free=6500.0)
            self.assertEqual((code, len(asked), (folder / "rungs").exists()), (0, 4, False), said)

    def test_who_asks_for_the_card(self):
        panels, spark, lfm3 = {**index.TIERS["quick"], "tau2_retail": "tau2-retail-12-v1"}, index.MODELS["spark-x2.6-4b"], index.MODELS["lfm3-1.7b"]
        self.assertEqual([name for name, panel in panels.items() if index.asks_for_the_card(name, panel, "quick", "cuda", spark)], ["gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench"])
        self.assertFalse(any(index.asks_for_the_card(name, panel, "quick", "cuda", lfm3) for name, panel in panels.items()))  # its card names a top-k and a repeat penalty
        self.assertFalse(any(index.asks_for_the_card(name, panel, tier, kind, spark) for tier, kind in (("standard", "metal"), ("full", "cpu"), ("quick", "metal"), ("quick", "cpu")) for name, panel in panels.items()))
        for tier in ("standard", "full"):  # as the quick tier, by the definition: all but the benchmarks that offer tools
            self.assertEqual([name for name, panel in index.TIERS[tier].items() if not index.asks_for_the_card(name, panel, tier, "cuda", spark)], ["tau2_retail"], tier)
            self.assertFalse(any(index.asks_for_the_card(name, panel, tier, "cuda", lfm3) for name, panel in index.TIERS[tier].items()), tier)
        on_request = {name: one.get("panel") or next(iter(one["panels"].values())) for name, one in index.DEFINITION["on_request"].items()
                      if not index.COMPONENTS[name].get("agent")}
        self.assertEqual(sorted(name for name, panel in on_request.items() if index.offers_tools(name, panel)), ["automation_bench", "bfcl", "bfcl_single"])
        self.assertEqual(self.run_tier("quick", output="runs/mac")[0], 0)  # a stand-in machine without an NVIDIA card
        self.assertEqual((self.read("mac")["setup"]["sampling_on_card"], self.read("mac")["components"][0]["sampling"]),
                         ({"asked": False, "because": "no_nvidia_card"}, {"asked": False, "ran_on": "processor", "because": "not_asked", "counts_as": "as_the_processor"}))

    def test_less_memory_asks_fewer_and_too_little_for_the_usual_number_begins_with_the_first_limit(self):
        code, said, _, asked = self.on_cards("ten", free=16900.0)
        self.assertEqual((code, asked[0]), (0, (10, 32768)), said)
        self.assertIn("Fewer at once than 16, as many as the cards' free memory held: GPQA Diamond 10", said)
        # Three contexts of the last limit are fewer than the usual four, so the first limit is asked first, with as many as its smaller context allows.
        code, said, _, asked = self.on_cards("little", free=8000.0)
        self.assertEqual((code, asked[0], self.requests[0]["escalation"]["limits"]), (0, (8, 8192), [8192, 32768]), said)
        # With less still, LiveCodeBench too begins with the first limit, and several at once, so its re-asks are several at once as well.
        code, said, _, asked = self.on_cards("less", free=6500.0)
        self.assertEqual((code, [one[1] for one in asked], all(one[0] > 1 for one in asked)), (0, [8192] * 4, True), said)

    def test_where_the_estimate_was_too_high_one_fewer_is_tried_and_where_nothing_is_known_the_usual_number(self):
        code, said, _, asked = self.on_cards("tight", room=14)
        self.assertEqual((code, self.asked[:2], asked[0]), (0, [("no room", 16), ("no room", 15)], (14, 32768)), said)
        chosen = self.read("tight")["components"][0]["at_once_chosen"]
        self.assertEqual((chosen["asked"], chosen["used"], chosen["because"]), (16, 14, escalate.COULD_NOT_LOAD))
        for name, given in (("no-log", {"memory": None}), ("no-smi", {"free": None})):
            code, said, looks, asked = self.on_cards(name, **given)
            self.assertEqual((code, len(looks), asked[0], self.read(name)["components"][0]["at_once_chosen"]), (0, 1, (4, 32768), {"asked": 16, "used": 4, "because": escalate.NO_FIGURES}))
        # Cards that hold nothing end after a few tries: the usual number down to it with both limits, never sixteen starts of each.
        code, said, _, asked = self.on_cards("nothing", memory=None, room=1)
        self.assertEqual((asked[0], self.asked[:4]), ((1, 8192), [("no room", 4), ("no room", 4), ("no room", 3), ("no room", 2)]))

    def test_a_stop_while_the_memory_is_looked_at_ends_the_run_and_the_same_command_continues(self):
        code, said, _, asked = self.on_cards("stopped", memory=lane.HarnessError("interrupted while the server was starting"))
        self.assertEqual((code, asked), (3, []), said)
        self.assertEqual(self.on_cards("stopped")[0], 0)

    def test_one_at_a_time_a_quick_run_never_asks_once_with_the_last_limit(self):
        with mock.patch.object(index, "accelerator", lambda: "cuda"):
            self.assertEqual(self.run_tier("quick", "--slots", "1", output="runs/one")[0], 0)
        self.assertEqual([request.get("escalation") for request in self.requests], [{"ceiling_tokens": 32768, "limits": [8192, 32768]}] * 4)
        self.assertTrue(all("concurrency" not in request for request in self.requests))

    def test_plan_says_the_most_each_tier_can_write_and_what_the_runs_beside_it_wrote(self):
        self.assertEqual(self.run_tier("quick", output="runs/plain")[0], 0)
        ask = ("plan", "--model", self.file, "--sampler", "temperature=0.6,top_p=0.95", "--sampler-source", self.SOURCE, "--tier", "quick", "--slots", "4", "--output")
        code, said = self.said(*ask, self.root / "elsewhere/next")  # no run of this model beside it: the hours are at the definition's speeds
        self.assertEqual(code, 0, said)
        self.assertIn("No finished run of", said)
        table = said.split("The most a tier can write")[1]
        for words in ("Hours are at 190 tokens a second one at a time and 400 with several at once",
                      # 50 questions at 8,192 and again at 32,768: 2,048,000 tokens, and 1.4 hours at 400 a second.
                      "quick     GPQA Diamond              50 8,192, 32,768                      2,048,000   1.4\n",
                      "quick     LiveCodeBench v6          30 8,192, 32,768                      1,228,800   0.9\n",
                      "quick     in all                       without conversations              6,553,600   4.6\n",
                      # Asked once with the last limit where the cards hold it, all four write a fifth less: 160 x 32,768.
                      "quick     asked once                   where the cards hold the last limit     5,242,880   3.6\n",
                      "standard  GPQA Diamond             100 8,192, 32,768, 65,536             10,649,600   7.4\n",
                      "standard  OpenAI MRCR               48 8,192, 32,768                      1,966,080   2.9\n",
                      "full      GPQA Diamond             198 8,192, 16,384, 32,768, 65,536     24,330,240  16.9\n",
                      "A conversation's figure is the run's budget of replies for it"):
            self.assertIn(words, table)
        self.assertNotIn("standard  asked once", table)
        code, said = self.said(*ask, self.root / "runs/next")
        # Beside a run of this model, a benchmark's hours are at the speed that run measured, and marked.
        self.assertRegex(said.split("The most a tier can write")[1], r"quick     GPQA Diamond              50 8,192, 32,768                      2,048,000 +[0-9.]+\*\n")
        # What the run beside it wrote: each benchmark with the limits it was asked with, its tokens, its time and how many replies had not ended.
        earlier = said.split("What the runs of ")[1]
        self.assertIn("plain", earlier)
        row = next(line for line in earlier.splitlines() if "GPQA Diamond" in line)
        self.assertEqual(row.split()[:2] + [row.split("GPQA Diamond")[1].split()[0], "8,192, 32,768" in row], ["plain", "quick", "50", True])
        self.assertEqual(index.most_tokens("gpqa_diamond", "gpqa-diamond-50-v1", "quick"), 50 * (8192 + 32768))
        self.assertEqual(index.most_tokens("mrcr", "mrcr-8needle-32k-48-v1", "full"), 48 * (8192 + 16384 + 32768))
        self.assertIsNone(index.most_tokens("terminal_bench", "terminal-bench-2.1:sample_12", "full"))

    def test_plan_gives_a_range_of_minutes_where_whole_runs_were_measured_and_says_so_where_not(self):
        def line(*words, kind="cuda", free=24563.0):
            with mock.patch.object(index, "accelerator", lambda: kind), mock.patch.object(escalate, "free_gpu_mib", lambda: free):
                code, said = self.said("plan", *words)
            self.assertEqual(code, 0, said)
            self.assertNotIn("hours. A run measures", said)
            return next(one for one in said.splitlines() if one.startswith(("Time: ", "No time estimate")))
        spark, lfm3 = ("--model", "spark-x2.6-4b"), ("--model", "lfm3-1.7b")
        # The whole commands took 81 minutes with sampling on the card, and 43 to 45 on the processor.
        self.assertEqual(line(*spark), "Time: about 45 to 120 minutes, from 4 whole runs of files of 1.1 and 2.6 GB on one RTX 4090 with 24 GB. It depends mostly on how long the model's replies are: with short ones it can be under half the lower figure.")
        self.assertEqual(line(*lfm3), "Time: about 30 to 70 minutes, from 4 whole runs of files of 1.1 and 2.6 GB on one RTX 4090 with 24 GB. It depends mostly on how long the model's replies are: with short ones it can be under half the lower figure.")
        for one in definition.load()["reply_limits"]["minutes"]["runs"]:  # every run that the range comes from lies in it
            name = "spark-x2.6-4b" if one["file_gb"] == 2.6 else "lfm3-1.7b"
            settings = {"temperature": 1.0, "top_k": 0 if one["sampling"] == "card" else 20}
            with mock.patch.dict(index.MODELS, {name: {**index.MODELS[name], "sampler": {**index.MODELS[name]["sampler"], "settings": settings}}}):
                low, high = [int(word) for word in line("--model", name).split() if word.isdigit()][:2]
            self.assertTrue(all(low < value < high for value in one["minutes"]), one)
        none = "No time estimate for this run. The whole quick tier takes about 79 minutes for a 4B model at Q4_K_M on one RTX 4090 (measured). It depends mostly on how long a model's replies are, and less on its file."
        for words, named in (((*spark, "--slots", "4"), {}), (spark, {"free": 12000.0}), (spark, {"free": None}), (spark, {"kind": "metal"}), (("--model", "minicpm5-15b-a2.5b"), {}),
                             ((*spark, "--components", "ifbench"), {}), ((*spark, "--reply-limit", "ifbench=8192"), {}), ((*spark, "--tool-use-diagnostic"), {})):
            self.assertEqual(line(*words, **named), none, (words, named))
        self.assertEqual(line(*spark, "--tier", "standard"), "No time estimate: no whole run of the standard tier has been measured.")

    def test_next_continues_a_run_of_its_batch_that_did_not_finish(self):
        self.breaks = {"ifbench": "harness_failed"}
        self.assertEqual(self.batch("next", "a")[0], 2)
        self.breaks = {}
        code, said = self.batch("next", "a")
        self.assertEqual((code, self.read("a", "index-run.json")["setup"]["batch"], [one["component"] for one in self.read("a")["components"] if one["score"] is not None]), (0, 1, QUICK), said)
        self.assertNotIn("is not asked in batch", said)


for name in dir(made.CandidateFiveRunTests):  # only this class's own tests: the run's are in their own module
    if name.startswith("test_") and name not in vars(BatchRunTests):
        setattr(BatchRunTests, name, None)


class PoolTests(made.MadeUpRuns):
    def batch(self, name, number, share=0.5, component="gpqa_diamond", **more):
        panel = batches.panel_of(batches.plan(index.TIERS, declared())[component], number)
        return self.made(name, "quick", components=(component,), shares={component: share}, panels={component: panel}, batch=number, label=more.pop("label", "m"), **more)[0]

    def pool(self, *folders):
        code, said = self.said("pool", *folders, "--json", self.root / "pool.json")
        return code, said, json.loads((self.root / "pool.json").read_text())

    def setup_of(self, tier, components=None, label="m", **more):
        """With the rising reply limits as `run` records them: one that --reply-limit gave is not among them."""
        setup = super().setup_of(tier, components, label, **more)
        ladders = {name: definition.ladder(index.DEFINITION, name, tier) for name in setup["panels"] if index.COMPONENTS[name].get("reply_ceiling")}
        return {**({"reply_ladders": ladders, "reply_ceilings": {name: steps[-1] for name, steps in ladders.items()}, "escalation": {"factor": 2, "by_the_lane": True}} if ladders else {}), **setup}

    REST = ("mmlu_pro", "ifbench", "livecodebench")

    def part(self, name, components, **setup):
        """A run that `--components` limited to these, with what the lane records of its server and sampler."""
        identity = {}
        if "libraries" in setup:
            identity["server"] = {"binary_sha256": setup["server_sha256"], "beside_binary_sha256": setup.pop("libraries")}
        if "temperature" in setup:
            warmth = setup.pop("temperature")
            setup["model"] = {"label": "m", "sha256": "2" * 64, "sampler": {"settings": {"temperature": warmth}, "source": "x"}}
        folder = self.made(name, "quick", components=components, label="m", **setup)[0]
        for component in components if identity else ():
            saved = folder / "runs" / component
            report = json.loads((saved / "report.json").read_text())
            report["identity"].update(identity)
            made.left_by_the_lane(saved, report)
        return folder

    def test_runs_that_asked_different_benchmarks_are_pooled_only_where_the_whole_setup_is_the_same(self):
        by_hand = lambda binary, libraries: {"runtime": batches.CUSTOM_SERVER, "server_sha256": binary, "libraries": libraries}  # noqa: E731
        build = lambda number: {"runtime": "llama-cpp-%s-linux-x86_64-cuda" % number}  # noqa: E731
        near = "7" * 63 + "8"  # differs from the other in its last digit alone
        for name, one, other, words in (
                ("sampler", {"temperature": 0.6}, {"temperature": 1.0}, "sampler (temperature: 0."), ("build", build("b13368"), build("b14000"), "server build ("),
                ("limit", {}, {"reply_ceilings": {}}, "reply limits by hand ("), ("pinned", build("b13368"), by_hand("7" * 64, "a" * 64), "server build ("),
                ("program", by_hand("7" * 64, "a" * 64), by_hand(near, "a" * 64), "server build (custom binary: "),
                ("libraries", by_hand("7" * 64, "7" * 64), by_hand("7" * 64, near), "server build (libraries: "),
                ("same", {"temperature": 0.6, **build("b13368")}, {"temperature": 0.6, **build("b13368")}, None), ("same by hand", by_hand("7" * 64, "a" * 64), by_hand("7" * 64, "a" * 64), None)):
            gpqa, rest = self.part(name + "-gpqa", ("gpqa_diamond",), **one), self.part(name + "-rest", self.REST, **other)
            for order in ((gpqa, rest), (rest, gpqa)):
                with self.subTest((name, [folder.name for folder in order])):
                    code, said, found = self.pool(*order)
                    if words is None:
                        self.assertEqual((code, len(found["pooled_runs"]), found["separated"], sum(one["questions"] for one in found["components"])), (0, 2, [], 160), said)
                        continue
                    self.assertEqual((code, found["index"], len(found["pooled_runs"]), "INDEX" in said), (2, None, 1, False), said)
                    self.assertIn("of the 2 runs named, no two are of one setup", found["not_pooled"])
                    self.assertIn(words if order[0] is gpqa else words.split(" (")[0] + " (", said)

    def test_the_machine_the_seed_and_how_many_at_once_part_no_runs_on_other_benchmarks_either(self):
        plain = self.part("plain", ("gpqa_diamond",), runtime="llama-cpp-b1-linux")
        for name, more in (("machine", {"machine": {"gpus": [{"name": "another card"}], "system": "Linux"}, "runtime": "llama-cpp-b1-macos"}), ("seed", {"seed": 7}), ("slots", {"slots": 1})):
            rest = self.part(name, self.REST, **{"runtime": "llama-cpp-b1-linux", **more})
            for order in ((plain, rest), (rest, plain)):
                code, said, found = self.pool(*order)
                self.assertEqual((code, found["separated"], len(found["pooled_runs"])), (0, [], 2), (name, said))

    def test_one_limit_by_hand_is_one_setup_in_every_run_that_has_it(self):
        ladders = {name: 32768 for name in self.REST}
        short = lambda number: made.report_of("gpqa_diamond", GPQA[number - 1], 0.5, limit=2048)  # noqa: E731
        whole = self.made("whole", "quick", label="m", reply_ceilings=ladders, reports={"gpqa_diamond": short(1)})[0]
        more = self.batch("more", 2, reply_ceilings={}, reports={"gpqa_diamond": short(2)})
        code, said, found = self.pool(whole, more)
        self.assertEqual((code, found["separated"], found["components"][0]["questions"]), (0, [], 100), said)
        self.assertEqual(self.pool(more, self.part("plain", self.REST))[0], 2)

    def test_runs_asked_under_two_definitions_are_never_one_pool(self):
        rest, older = self.part("rest", self.REST), "capability-index-v1.0-candidate.15"
        index.use(definition.load(older))
        try:
            gpqa = self.part("older", ("gpqa_diamond",))
        finally:
            index.use(definition.load())
        unknown = self.part("unknown", ("gpqa_diamond",), definition=None)
        for other, words in ((gpqa, "another setup than %s: definition ("), (unknown, "its own record does not say which definition of the index it was asked under")):
            for order in ((other, rest), (rest, other)):
                code, said, found = self.pool(*order)
                self.assertEqual((code, found["index"]), (2, None), said)
                self.assertIn(words % order[0].name if "%" in words else words, said)

    def test_a_score_whose_sampling_is_not_known_is_in_no_pool(self):
        rest = self.part("rest", self.REST)
        for name, place in (("unknown", "unknown"), ("both", "both"), ("missing", None)):
            gpqa = self.sampled(name, 1, place)
            for order in ((gpqa, rest), (rest, gpqa)):
                code, said, found = self.pool(*order)
                self.assertEqual((code, found["index"], found["pooled_runs"]), (2, None, ["rest"]), said)
                self.assertIn("%s, GPQA Diamond: how it sampled is not known (" % name, said)
            self.assertIsNotNone(index.read_run(gpqa)["components"][0]["score"])  # its own report is what it was
        code, said, found = self.pool(self.root / "both", self.part("a", self.REST[:1]), self.part("b", self.REST[1:]))  # the others are pooled, and it is named
        self.assertEqual((code, found["pooled_runs"], [one["component"] for one in found["components"]]), (0, ["a", "b"], list(self.REST)), said)
        self.assertIn("GPQA Diamond", found["index"]["not_measured"])

    def test_only_distinct_runs_with_a_score_count_for_the_largest_set(self):
        a, b = self.part("a", ("gpqa_diamond",), temperature=0.6), self.part("b", ("mmlu_pro",), temperature=0.6)
        c = self.part("c", ("ifbench",), temperature=1.0)
        d = self.part("d", ("livecodebench",), temperature=1.0, reports={"livecodebench": made.report_of("livecodebench", "livecodebench-v6-30-v1", state="incomplete", outcome="wall_time_limit")})
        copy = self.root / "copy"
        shutil.copytree(c, copy)
        for order in itertools.permutations((a, b, c, d)):  # 1.0 has one score, whatever else was begun or copied with it
            code, said, found = self.pool(*order, copy, c)
            self.assertEqual((code, sorted(found["pooled_runs"])), (0, ["a", "b"]), said)
        self.assertRegex(said, r"(?m)^  copy, IFBench: it is a copy of c: the same saved replies$|^  c, IFBench: it is a copy of copy: ")
        for folders, words in (((c, copy), "no two are of one setup"), ((c, c), "a pool takes two runs of one setup or more, and one was named"), ((c,), "and one was named")):
            code, said, found = self.pool(*folders)
            self.assertEqual((code, found["index"], words in found["not_pooled"], words in said), (2, None, True, True), said)

    def test_the_largest_set_of_runs_of_one_setup_is_pooled_whatever_order_they_are_named_in(self):
        a = self.part("a", ("gpqa_diamond",), temperature=0.6)
        b, c = self.part("b", ("gpqa_diamond", "mmlu_pro"), temperature=1.0), self.part("c", ("ifbench", "livecodebench"), temperature=1.0)
        whole = []
        for order in itertools.permutations((a, b, c)):
            code, said, found = self.pool(*order)
            self.assertEqual((code, sorted(found["pooled_runs"]), {one["run"] for one in found["separated"]}), (0, ["b", "c"], {"a"}), said)
            self.assertTrue(said.startswith("LEFT OUT: a. This is a pool of the other 2 runs."), said)
            self.assertIn("a, GPQA Diamond: another setup than b: sampler (temperature: 1.0 and 0.6)", said)
            whole.append((found["index"]["value"], found["index"]["interval"], [(one["component"], one["score"], one["questions"]) for one in found["components"]]))
        self.assertEqual(len({json.dumps(one) for one in whole}), 1)
        code, said, found = self.pool(a, b)  # b's GPQA Diamond is refused, and its MMLU-Pro does not come in without it
        self.assertEqual((code, found["index"], [one["component"] for one in found["components"]]), (2, None, ["gpqa_diamond"]), said)
        d = self.part("d", ("mmlu_pro",), temperature=0.6)  # now two sets of two
        for order in itertools.permutations((a, b, c, d)):
            code, said, found = self.pool(*order)
            self.assertEqual((code, found["index"], found["pooled_runs"], sorted(found["tied"])), (2, None, [], [["a", "d"], ["b", "c"]]), said)
            self.assertIn("nothing was pooled: the runs named are of 2 setups with 2 runs each, and nothing says which is meant: a and d; b and c. Name the runs of one of them", said)

    def test_two_batches_of_one_setup_are_one_larger_sample_and_the_interval_narrows(self):
        first = self.made("first", "quick", label="m")[0]  # every benchmark of the quick tier: 30 of GPQA Diamond's first 50 right
        second = self.batch("second", 2, 0.5)
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        code, said, found = self.pool(first, second)
        self.assertEqual((code, found["version"], found["experimental"], found["publishable"], found["pooled_runs"], found["separated"], found["rounds"]),
                         (0, "infergrade.capability_index_pool.candidate_1", True, False, ["first", "second"], [], [1]))
        gpqa = found["components"][0]
        self.assertEqual((gpqa["component"], gpqa["questions"], gpqa["batches"], gpqa["of_batches"], gpqa["of_questions"], gpqa["asked_more_than_once"]), ("gpqa_diamond", 100, [1, 2], 4, 198, 0))
        self.assertEqual((gpqa["score"], gpqa["interval"], gpqa["interval_from"]), (0.55, index.wilson(55, 100), "Wilson's, over all the questions pooled"))
        self.assertLess(gpqa["interval"][1] - gpqa["interval"][0], index.wilson(30, 50)[1] - index.wilson(30, 50)[0])
        self.assertEqual([(one["run"], one["batches"], one["questions"], one["score"], one["far_from_the_others"]) for one in gpqa["runs"]],
                         [("first", [1], 50, 0.6, False), ("second", [2], 50, 0.5, False)])
        self.assertEqual(gpqa["reply_budget"], {"replies": 100, "reached_an_answer": 100, "reached_an_answer_share": 1.0})
        # The other benchmarks are the first run's alone, and the index is an estimate without tool use.
        self.assertEqual(([(one["component"], one["questions"], one["counted"]) for one in found["components"]], found["index"]["value"], found["index"]["estimated"], found["index"]["not_measured"]),
                         ([("gpqa_diamond", 100, True), ("mmlu_pro", 50, True), ("ifbench", 30, True), ("livecodebench", 30, True)],
                          round(((55 + 76) / 2 + 50 + 40) / 3, 1), True, ["tau2 retail"]))
        lines = said.splitlines()
        self.assertEqual(lines[0], "InferGrade capability index, pooled over 2 runs of one setup (experimental, %s): measured on this model file, on the machines of these runs" % definition.CURRENT)
        # Every score with its interval and its questions, each row led by the share of replies that reached an answer, and one line on what batches cannot do.
        for words in ("Runs      first, second", "INDEX     51.8*  (95% interval ", ", 210 questions)   over every question that these runs asked, each counted once",
                      "          " + batches.NOT_TO_NOTHING, "An interval that overlaps another model's decides nothing between the two."):
            self.assertIn(words, said)
        self.assertRegex(said, r"GPQA Diamond +100% +55\.0% +45\.2 to +64\.4 +100 +198 1, 2 +first 60\.0% of 50 · second 50\.0% of 50\n")
        self.assertIn("changed 14 to 23% of its grades", found["not_to_nothing"])
        for word in ("is higher", "better than", "beats", "ranks"):  # a report of one setup says nothing of an order between models
            self.assertNotIn(word, said)
        self.assertNotIn("Left out of the pool", said)
        self.assertEqual({path: path.read_bytes() for path in self.root.rglob("*") if path.is_file() and path.name != "pool.json"}, before, "nothing is written into the folders")

    def test_a_pool_names_the_run_whose_replies_came_back_empty(self):
        first, second = self.batch("first", 1), self.batch("second", 2)
        code, said, found = self.pool(first, second)
        self.assertEqual((code, "Many empty replies" in said, found["many_empty_replies"], found["many_empty_replies_words"]), (0, False, [], {}))
        score = found["components"][0]["score"]
        folder = second / "runs/gpqa_diamond"
        report = json.loads((folder / "report.json").read_text())
        for item in report["items"][-6:]:
            item.update(empty_answer=True, output_tokens=1)
        (folder / "report.json").write_text(json.dumps(report))
        made.regraded(folder)
        code, said, found = self.pool(first, second)
        words = "Many empty replies (second, GPQA Diamond 6 of 50): this score may measure a serving fault, not the model"
        self.assertEqual((code, said.splitlines().count("          " + words), found["many_empty_replies_words"]), (0, 1, {"counted": words}))
        self.assertEqual(([(one["run"], one["component"], one["unexplained"]) for one in found["many_empty_replies"]], found["components"][0]["score"], found["components"][0]["counted"]),
                         ([("second", "gpqa_diamond", 6)], score, True))

    def test_one_model_file_with_and_without_its_earlier_reasoning_is_two_setups(self):
        folders = [self.batch("talks-%d" % number, number, 0.5, component="tau2_retail") for number in (1, 2, 3)]
        for folder, sent in zip(folders, ("none", "all", "none")):
            saved = folder / "runs/tau2_retail"
            report = json.loads((saved / "report.json").read_text())
            report["identity"]["harness"] = {**(report["identity"].get("harness") or {}), "generate": {"reasoning_history": sent}}
            made.left_by_the_lane(saved, report)
        code, said, found = self.pool(*folders)
        self.assertEqual([(one["run"], one["differs_in"]) for one in found["separated"]], [("talks-2", ["the model's own earlier reasoning (not sent back and sent back)"])], said)
        self.assertIn("  talks-2, tau2 retail: another setup than talks-1: the model's own earlier reasoning (not sent back and sent back)", said)
        self.assertEqual([run["run"] for run in found["components"][0]["runs"]], ["talks-1", "talks-3"])

    def test_the_harness_default_for_earlier_reasoning_is_one_setup_with_all_and_another_than_none(self):
        folders = [self.batch("talks-%d" % number, number, 0.5, component="tau2_retail") for number in (1, 2, 3)]
        for folder, generate in zip(folders, ({}, {"reasoning_history": "all"}, {"reasoning_history": "none"})):
            saved = folder / "runs/tau2_retail"
            report = json.loads((saved / "report.json").read_text())
            report["identity"]["harness"] = {**(report["identity"].get("harness") or {}), "generate": generate}
            made.left_by_the_lane(saved, report)
        code, said, found = self.pool(*folders)
        self.assertEqual([(one["run"], one["differs_in"]) for one in found["separated"]], [("talks-3", ["the model's own earlier reasoning (sent back and not sent back)"])], said)
        self.assertEqual([run["run"] for run in found["components"][0]["runs"]], ["talks-1", "talks-2"])

    def test_three_batches_of_tau2_retail_are_the_standard_tiers_conversations_and_are_counted(self):
        folders = [self.batch("talks-%d" % number, number, 0.5, component="tau2_retail") for number in (1, 2, 3)]
        self.assertEqual([index.read_run(folder)["components"][0]["counted"] for folder in folders], [False] * 3)  # each run alone shows them
        code, said, found = self.pool(*folders[:2])
        self.assertEqual((code, found["components"][0]["questions"], found["components"][0]["counted"], found["components"][0]["too_few_to_count"], found["index"]["value"]),
                         (2, 24, False, {"questions": 24, "counted_from": 36}, None))
        code, said, found = self.pool(*folders)
        talks = found["components"][0]
        self.assertEqual((code, talks["questions"], talks["batches"], talks["counted"], talks["diagnostic"], "too_few_to_count" in talks, found["index"]["categories"]),
                         (0, 36, [1, 2, 3], True, False, False, {"tool_use": {"value": 50.0, "components": ["tau2_retail"]}}))
        # Question for question that is the standard tier's panel, and a standard run pools with a fourth batch.
        self.assertEqual(sorted(item for number in (1, 2, 3) for item in lane.load_panel(batches.panel_of(batches.plan(index.TIERS, declared())["tau2_retail"], number))["item_ids"]),
                         sorted(lane.load_panel(index.TIERS["standard"]["tau2_retail"])["item_ids"]))
        standard = self.made("standard", "standard", components=("tau2_retail",), label="m")[0]
        code, said, found = self.pool(standard, self.batch("talks-4", 4, 0.5, component="tau2_retail"))
        self.assertEqual((code, found["components"][0]["questions"], found["components"][0]["batches"], found["components"][0]["counted"]), (0, 48, [1, 2, 3, 4], True))

    def test_a_batch_whose_grades_are_disputed_stays_out_of_the_count_and_one_that_is_only_unverified_does_not(self):
        folders = [self.batch("talks-%d" % number, number, 0.5, component="tau2_retail") for number in (1, 2, 3)]
        saved = folders[0] / "runs/tau2_retail"
        made.regraded(saved, identical=False)
        row = index.read_run(folders[0])["components"][0]
        self.assertEqual((row["regrade"], row["counted"], row["diagnostic"], row["disputed"]), ("differs", False, True, True))
        for order in (folders, folders[::-1]):
            code, said, found = self.pool(*order)
            talks = found["components"][0]
            self.assertEqual((code, talks["questions"], sorted(one["run"] for one in talks["runs"]), talks["counted"], talks["too_few_to_count"], found["index"]["value"]),
                             (2, 24, ["talks-2", "talks-3"], False, {"questions": 24, "counted_from": 36}, None))
            self.assertIn("  talks-1, tau2 retail: its grades are in doubt, so it is not counted: the offline regrade gave other grades than the run", said)
        # A fourth batch brings the conversations that can be counted to 36.
        code, said, found = self.pool(*folders, self.batch("talks-4", 4, 0.5, component="tau2_retail"))
        self.assertEqual((code, found["components"][0]["questions"], found["components"][0]["counted"]), (0, 36, True))
        # A report that its own saved files contradict is as much in doubt.
        report = json.loads((saved / "report.json").read_text())
        (saved / "rescore.json").unlink()
        failed = {"identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report), "kind": lane.REGRADE_CONTRADICTED, "reason": "a log changed"}
        (saved / lane.REGRADE_FAILED).write_text(json.dumps(failed))
        code, said, found = self.pool(*folders)
        self.assertEqual((code, found["index"]["value"], "the report is not what its own saved files say: a log changed" in said), (2, None, True), said)
        # A regrade that could not be done, or has not run, is a caveat: every conversation counts and the pool is not verified.
        (saved / lane.REGRADE_FAILED).write_text(json.dumps({**failed, "kind": lane.REGRADE_NOT_RUN, "reason": "offline"}))
        for reason in ("regrade_failed", "regrade_missing"):
            code, said, found = self.pool(*folders)
            talks = found["components"][0]
            self.assertEqual((code, talks["questions"], talks["counted"], talks["verified"], [why["reason"] for why in talks["not_verified"]], found["index"]["value"], found["separated"]),
                             (0, 36, True, False, [reason], 50.0, []))
            (saved / lane.REGRADE_FAILED).unlink(missing_ok=True)

    def test_a_pool_treats_a_regrade_that_differs_as_a_single_run_does(self):
        for component, kept in (("gpqa_diamond", False), ("livecodebench", True)):  # programs run again: the run's own grade stays counted
            folders = [self.batch("%s-%d" % (component, number), number, component=component) for number in (1, 2)]
            made.regraded(folders[0] / "runs" / component, identical=False)
            self.assertEqual(index.read_run(folders[0])["components"][0]["counted"], kept)
            code, said, found = self.pool(*folders)
            self.assertEqual((code, len(found["components"][0]["runs"]), found["components"][0]["verified"], len(found["separated"])), (0 if kept else 2, 1 + kept, not kept, 1 - kept), said)

    def test_a_standard_run_counts_as_the_batches_it_holds(self):
        standard = self.made("standard", "standard", components=("gpqa_diamond",), label="m")[0]
        code, said, found = self.pool(standard, self.batch("third", 3))
        gpqa = found["components"][0]
        self.assertEqual((code, gpqa["questions"], gpqa["batches"], [one["batches"] for one in gpqa["runs"]], gpqa["score"]), (0, 150, [1, 2, 3], [[1, 2], [3]], (60 + 25) / 150))

    def test_a_question_that_two_runs_asked_counts_once_and_a_repeat_is_named_as_another_asking(self):
        code, said, found = self.pool(self.batch("one", 1, 0.6), self.batch("again", 1, 0.4, seed=2, round=2))
        gpqa = found["components"][0]  # the first 20 right both times, the next 10 once, the other 20 never
        self.assertEqual((code, gpqa["questions"], gpqa["replies"], gpqa["asked_more_than_once"], gpqa["score"], gpqa["batches"], found["rounds"]), (0, 50, 50, 50, 0.5, [1], [1, 2]))
        self.assertEqual((gpqa["interval_from"], [one["round"] for one in gpqa["runs"]], gpqa["reply_budget"]["replies"]), ("the spread of the questions, with Student's t", [1, 2], 100))
        self.assertIn("GPQA Diamond: 50 of its 50 questions were asked by more than one run. Each counts once, with the mean of its grades", said)
        self.assertIn("Some of these runs asked batches again with another seed.", said)

    def with_runner(self, name, number, **runner):
        report = made.report_of("gpqa_diamond", GPQA[number - 1], 0.5)
        report["identity"]["runner"] = runner
        return self.made(name, "quick", components=("gpqa_diamond",), label="m", panels={"gpqa_diamond": GPQA[number - 1]}, batch=number, reports={"gpqa_diamond": report})[0]

    def test_runs_are_pooled_by_the_benchmarks_scoring_version_and_not_by_the_digest_of_the_lanes_code(self):
        # The same scoring version under two digests of the lane's code: one setup. The digests stay in the report, for an audit.
        code, said, found = self.pool(self.with_runner("a", 1, scoring_version=1, lane_sha256="a" * 64), self.with_runner("b", 2, scoring_version=1, lane_sha256="b" * 64))
        gpqa = found["components"][0]
        self.assertEqual((code, found["separated"], gpqa["questions"], gpqa["setup"]["scoring version"], gpqa["setup"]["lane code"], [one["lane_sha256"][:1] for one in gpqa["runs"]]),
                         (0, [], 100, 1, None, ["a", "b"]))
        self.assertEqual(found["pooled_all_the_same"], {"lane code": [["a" * 64], ["b" * 64]]})
        # Another scoring version is another setup, whatever the code's digest.
        code, said, found = self.pool(self.with_runner("c", 1, scoring_version=1, lane_sha256="a" * 64), self.with_runner("d", 2, scoring_version=2, lane_sha256="a" * 64))
        self.assertEqual((found["pooled_runs"], [one["run"] for one in found["separated"]]), (["c"], ["d"]))
        self.assertIn("  d, GPQA Diamond: another setup than c: scoring version (1 and 2)", said)
        # A run from before the lane recorded one is held to the digest of its code, as the prototype held every run.
        code, said, found = self.pool(self.with_runner("e", 1, lane_sha256="a" * 64), self.with_runner("f", 2, lane_sha256="b" * 64), self.with_runner("g", 3, lane_sha256="a" * 64))
        self.assertEqual((found["pooled_runs"], [one["run"] for one in found["separated"]], found["components"][0]["batches"]), (["e", "g"], ["f"], [1, 3]))
        self.assertIn("  f, GPQA Diamond: another setup than e: lane code (aaaaaaaaaaaaaaaa... and bbbbbbbbbbbbbbbb...)", said)
        # And one that escalated its reply limit is no setup with one that did not.
        rising = made.report_of("gpqa_diamond", GPQA[1], 0.5)
        rising["identity"]["escalation"] = {"first_tokens": 8192, "factor": 2, "ceiling_tokens": 65536, "limits": [8192, 16384, 32768, 65536], "escalates": True}
        climbed = self.made("climbed", "quick", components=("gpqa_diamond",), label="m", panels={"gpqa_diamond": GPQA[1]}, batch=2, reports={"gpqa_diamond": rising})[0]
        code, said, found = self.pool(self.batch("fixed", 1), climbed)
        self.assertIn("  fixed, GPQA Diamond: another setup than climbed: reply limits (8,192 then 16,384 then 32,768 then 65,536; 8,192 tokens)", said)

    def test_a_run_with_another_setup_is_left_out_and_the_reason_names_what_differs(self):
        first = self.batch("first", 1, 0.6)
        longer = self.made("longer", "quick", components=("gpqa_diamond",), label="m", panels={"gpqa_diamond": GPQA[1]}, batch=2,
                           reports={"gpqa_diamond": made.report_of("gpqa_diamond", GPQA[1], 0.7, limit=32768)})[0]
        other_server = self.batch("other-server", 4, runtime="llama-cpp-b14000-linux-x86_64-cuda")
        unfinished = self.made("unfinished", "quick", components=("gpqa_diamond",), label="m", panels={"gpqa_diamond": GPQA[1]}, batch=2,
                               reports={"gpqa_diamond": made.report_of("gpqa_diamond", GPQA[1], state="incomplete", outcome="wall_time_limit")})[0]
        code, said, found = self.pool(first, longer, other_server, unfinished)
        self.assertEqual((code, found["pooled_runs"], found["components"][0]["questions"], [one["run"] for one in found["separated"]]),
                         (2, ["first"], 50, ["longer", "other-server", "unfinished"]))
        self.assertIsNone(found["index"])
        self.assertTrue(said.startswith("capability index: nothing was pooled: of the 4 runs named, no two are of one setup.\n  longer, GPQA Diamond: "), said)
        self.assertNotIn("INDEX", said)
        for words in ("  longer, GPQA Diamond: another setup than first: reply limits (8,192; 32,768 tokens)",
                      "  other-server, GPQA Diamond: another setup than first: server build (llama and b14000)", "  unfinished, GPQA Diamond: it has no counted score there: "):
            self.assertIn(words, said)
        # Another machine, another seed and another number at once are no other setup: they are named, and pooled.
        elsewhere = self.batch("elsewhere", 2, seed=7, slots=1, machine={"gpus": [{"name": "RTX 3090"}], "system": "Linux"}, runtime="llama-cpp-b1-macos")
        same_build = self.batch("first-again", 1, 0.6, runtime="llama-cpp-b1-linux")
        code, said, found = self.pool(same_build, elsewhere)
        self.assertEqual((code, found["separated"], found["components"][0]["questions"], found["pooled_all_the_same"]),
                         (0, [], 100, {"machine": ["RTX 4090", "RTX 3090"], "seed": [1, 7], "at once": [4, 1]}))
        self.assertIn("These runs differ in machine (RTX 4090; RTX 3090), seed (1; 7), at once (4; 1), and are pooled all the same", said)
        code, said, found = self.pool(same_build, longer, elsewhere)  # and where two are left, what is not among them comes first
        self.assertEqual((code, found["pooled_runs"], found["index"]["value"] is not None), (0, ["first-again", "elsewhere"], True), said)
        self.assertTrue(said.startswith("LEFT OUT: longer. This is a pool of the other 2 runs. The reasons are below.\n\nInferGrade "), said)
        self.assertEqual(self.said("pool", unfinished)[0], 2)

    def served(self, name, number, binary, runtime=batches.CUSTOM_SERVER, libraries="a" * 64, setup_names=None):
        """A batch whose records say which server file it was asked with, and which libraries lay beside that."""
        report = made.report_of("gpqa_diamond", GPQA[number - 1], 0.5)
        report["identity"]["server"] = {"mode": "managed", "binary_sha256": binary, "beside_binary_sha256": libraries, "context_tokens": 16384}
        return self.made(name, "quick", components=("gpqa_diamond",), label="m", panels={"gpqa_diamond": GPQA[number - 1]}, batch=number, runtime=runtime,
                         server_sha256=setup_names or binary, reports={"gpqa_diamond": report})[0]

    def test_servers_given_by_hand_are_one_build_only_where_their_files_are_the_same(self):
        seven, eight, cuda, metal = "7" * 64, "8" * 64, "llama-cpp-b13368-linux-x86_64-cuda", "llama-cpp-b13368-macos-aarch64-metal"
        ours = self.served("ours", 1, seven)
        for name, more, why in (("same", {}, None),
                                ("other", {"binary": eight}, "another setup than ours: server build (custom binary: 7777777777777777... and 8888888888888888...)"),
                                ("beside", {"libraries": "b" * 64}, "another setup than ours: server build (libraries: aaaaaaaaaaaaaaaa... and bbbbbbbbbbbbbbbb...)"),
                                ("pinned", {"runtime": cuda}, "another setup than ours: server build ("),
                                ("two-names", {"setup_names": eight}, "its records name two servers given by --server-binary (8888888888888888... and 7777777777777777...)"),
                                ("unrecorded", {"libraries": None}, "does not hold the digests of that file and the libraries beside it")):
            with self.subTest(name):
                code, said, found = self.pool(ours, self.served(name, 2, **{"binary": seven, **more}))
                self.assertEqual((code, found["pooled_runs"], found["components"][0]["questions"], [one["run"] for one in found["separated"]]),
                                 (0, ["ours", name], 100, []) if why is None else (2, ["ours"], 50, [name]), said)
                self.assertIn(why or "", said)
        # A run whose own records disagree is no setup for others either, wherever it is named.
        code, said, found = self.pool(self.root / "two-names", ours)
        self.assertEqual((found["pooled_runs"], [one["run"] for one in found["separated"]]), (["ours"], ["two-names"]), said)
        # Two records with the same blank where a digest belongs name no build, and neither is pooled.
        code, said, found = self.pool(self.served("blank", 1, seven, libraries=""), self.served("blank-too", 2, seven, libraries=""))
        self.assertEqual((found["pooled_runs"], sorted(one["run"] for one in found["separated"])), ([], ["blank", "blank-too"]), said)
        # A pinned build is one build on two machines, whatever its files are there.
        code, said, found = self.pool(self.served("cuda", 1, seven, cuda), self.served("metal", 2, eight, metal, libraries="b" * 64))
        self.assertEqual((code, found["separated"], found["components"][0]["questions"], found["components"][0]["setup"]["server build"]), (0, [], 100, "b13368"), said)
        # Side by side they are still shown and compared, as other servers are.
        code, said = self.said("compare", ours, self.served("theirs", 1, eight))
        self.assertEqual((code, "Differences on the same questions" in said), (0, True), said)

    def test_folders_of_two_models_or_two_modes_are_refused_whatever_they_asked_and_in_any_order(self):
        ours, other = self.batch("ours", 1), {"label": "theirs", "sha256": "9" * 64}
        disjoint = self.batch("disjoint", 1, component="ifbench", model=other)
        same = self.batch("same", 2, model=other)
        both = self.made("both", "quick", components=("gpqa_diamond", "ifbench"), label="theirs", model=other)[0]
        another_mode = self.batch("another-mode", 1, component="ifbench", protocol="no_thinking_v1")
        for theirs, what, values in ((disjoint, "model file", ("2" * 16, "9" * 16)), (same, "model file", ("2" * 16, "9" * 16)), (both, "model file", ("2" * 16, "9" * 16)),
                                     (another_mode, "mode", ("reference_v1", "no_thinking_v1"))):
            for one, two, shown in ((ours, theirs, values), (theirs, ours, values[::-1])):
                code, said = self.said("pool", one, two, "--json", self.root / "refused.json")
                self.assertEqual((code, (self.root / "refused.json").exists(), "INDEX" in said), (2, False, False), said)
                self.assertIn("%s and %s are runs of another %s (%s" % (one.name, two.name, what, shown[0]), said)
                self.assertIn(shown[1], said)
        # One of several is enough, and one model's runs of different benchmarks are still one index.
        self.assertEqual(self.said("pool", ours, self.batch("ours-2", 2), disjoint)[0], 2)
        code, said, found = self.pool(ours, self.batch("ours-too", 1, component="ifbench"))
        self.assertEqual((code, found["model"]["sha256"], [one["component"] for one in found["components"]]), (0, "2" * 64, ["gpqa_diamond", "ifbench"]))
        self.assertIn("does not record its model file, so it cannot be pooled", self.said("pool", ours, self.batch("nameless", 2, model={"label": "m", "sha256": ""}))[1])

    def sampled(self, name, number, place, asked=True, **more):
        """A batch whose record says that its server was asked to sample on the card, and whose log says where it did."""
        folder = self.batch(name, number, **more)
        for path in (folder / "runs").glob("*/report.json"):
            report = json.loads(path.read_text())
            report["identity"]["server"] = {card_sampling.FIELD: True} if asked else {}
            report["identity_sha256"] = lane._digest(report["identity"])
            if place:
                report["sampling"] = {"asked": asked, "ran_on": place, "because": card_sampling.ASKED, "requests": {}}
            path.write_text(json.dumps(report))
            made.regraded(path.parent)
        return folder

    def test_what_a_rows_sampling_counts_as(self):
        for place, sent, found in (("processor", None, "as_the_processor"), ("processor", NOT_PLAIN, "as_the_processor"), ("card", PLAIN, "as_the_processor"),
                                   ("card", NOT_PLAIN, "card_sampler_not_plain"), ("card", {**PLAIN, "top_k": 20}, "card_sampler_not_plain"),
                                   ("card", None, None), ("both", PLAIN, None), ("unknown", PLAIN, None), (None, PLAIN, None)):
            self.assertEqual(batches.counts_as(place, sent), found, (place, sent))

    def test_batches_are_pooled_and_compared_where_their_sampling_counts_as_alike(self):
        def run(name, number, place, sent=None, **more):
            model = {"label": more.pop("label", "m"), "sha256": "2" * 64, **({"sampler_sent": sent} if sent else {})}
            return self.sampled(name, number, place, model=model, **more)
        plain, other = PLAIN, NOT_PLAIN
        for name, first, second, alike in (
                ("plain, card and processor", ("card", plain), ("processor", plain), True), ("plain, card and card", ("card", plain), ("card", plain), True),
                ("not plain, card and processor", ("card", other), ("processor", other), False), ("not plain, card and card", ("card", other), ("card", other), True),
                ("not plain, processor and processor", ("processor", other), ("processor", other), True),
                ("card, settings not recorded", ("card", None), ("processor", None), False), ("both", ("both", plain), ("both", plain), False),
                ("unknown", ("unknown", plain), ("unknown", plain), False), ("no section", ("processor", plain), (None, plain), False)):
            folders = [run("%s %d" % (name, number), number, *how) for number, how in enumerate((first, second), 1)]
            for order in (folders, folders[::-1]):
                code, said, found = self.pool(*order)
                apart, unknown = alike and first[0] != second[0], sum(batches.counts_as(*how) is None for how in (first, second))
                self.assertEqual((code, [one["questions"] for one in found["components"]], len(found["separated"])), (0, [100], 0) if alike else (2, [50] if unknown < 2 else [], max(unknown, 1)), (name, said))
                gpqa = found["components"][0] if alike else {}
                # Two places that count as one are named, and each run keeps its own.
                self.assertEqual(("where sampling ran" in found["pooled_all_the_same"], "where sampling ran (" in said), (apart, apart), name)
                self.assertEqual([one["sampling_ran_on"] for one in gpqa["runs"]] if alike else None, [how[0] for how in (first, second)][::1 if order == folders else -1] if alike else None, name)
            again = run(name + " again", 1, *second, share=0.2, label="n")  # the first batch once more, so that the two asked the same questions
            code, said = self.said("compare", folders[0], again, "--json", self.root / "compare.json")
            found = json.loads((self.root / "compare.json").read_text())
            notes = [(note["what"], note["done"]) for note in found["notes"]]
            self.assertEqual((code, len(found["pairs"]), notes), (0, 1, [("sampling_place", "noted")] if apart else []) if alike else (0, 0, [("sampling", "left_out")]), (name, said))
            self.assertEqual("is higher" in said, alike, name)
        self.assertIn("ways that are not known to be alike (on the processor; in a place that no log shows)", said)
        code, said = self.said("compare", self.root / "plain, card and processor 1", self.root / "plain, card and processor again")
        self.assertIn("m and n sampled in other places (card; processor). With these samplers both count as the processor, and that leaves nothing out.", said)
        code, said = self.said("compare", self.root / "not plain, card and processor 1", self.root / "not plain, card and processor again")
        self.assertIn("their replies sampled in other ways (on the graphics card with a sampler that is not plain; on the processor), which can change a score.", said)
        # Two models: one with a plain sampler on the card, and one with a top-k and a penalty on the processor.
        code, said = self.said("compare", self.root / "plain, card and card 1", self.root / "not plain, processor and processor again")
        self.assertEqual((code, "left out" in said, "m is higher" in said), (0, False, True), said)
        row = index.read_run(self.root / "no section 2")["components"][0]["sampling"]
        self.assertEqual((row["ran_on"], row["counts_as"]), ("unknown", None))

    def test_another_scoring_version_or_sandbox_is_neither_pooled_nor_compared(self):
        one, two = self.with_runner("v1", 1, scoring_version=1, lane_sha256="a" * 64), self.with_runner("v2", 1, scoring_version=2, lane_sha256="a" * 64)
        code, said = self.said("compare", one, two)
        self.assertEqual((code, "GPQA Diamond is left out of the differences: v1 and v2 had other scoring versions (1 and 2)." in said, index.NOT_MATCHED in said), (0, True, True), said)
        same = self.with_runner("v1-other-code", 1, scoring_version=1, lane_sha256="b" * 64)
        self.assertNotIn(index.NOT_MATCHED, self.said("compare", one, same)[1])  # the digest of the code decides nothing where a version is recorded
        self.assertEqual([index.NOT_MATCHED in self.said("compare", self.with_runner("old-%s" % letter, 1, lane_sha256=letter * 64), self.with_runner("old-%s-2" % letter, 1, lane_sha256=other * 64))[1]
                          for letter, other in (("a", "a"), ("b", "c"))], [False, True])
        panels = [batches.panel_of(batches.plan(index.TIERS, declared())["livecodebench"], number) for number in (1, 2)]
        folders = [self.made(kind, "quick", components=("livecodebench",), label="m", panels={"livecodebench": panel}, batch=number,
                             reports={"livecodebench": made.report_of("livecodebench", panel, 0.5, kind=kind)})[0] for number, (kind, panel) in enumerate(zip(("linux_confine", "docker"), panels), 1)]
        code, said, found = self.pool(*folders)
        self.assertEqual((found["pooled_runs"], [one["run"] for one in found["separated"]]), (["docker"], ["linux_confine"]))
        self.assertIn("another setup than docker: benchmark tools (sandbox", said)

    def test_how_many_were_asked_at_once_separates_nothing_and_is_always_named(self):
        one, two = self.batch("sixteen", 1, slots=16), self.batch("ten", 2, slots=10)
        code, said, found = self.pool(one, two)
        self.assertEqual((code, found["separated"], found["pooled_all_the_same"], [each["at_once"] for each in found["components"][0]["runs"]]), (0, [], {"at once": [16, 10]}, [[16], [10]]))
        self.assertIn("These runs differ in at once (16; 10), and are pooled all the same", said)
        # The setups name the same most, and the cards' memory gave each benchmark its own number: the rows decide what is said.
        path = two / "index-run.json"
        saved = json.loads(path.read_text())
        saved["setup"]["slots"] = 16
        path.write_text(json.dumps(saved))
        self.assertEqual(self.pool(one, two)[2]["pooled_all_the_same"], {"at once": [16, 10]})
        other = self.batch("one", 1, 0.3, slots=1, label="other")
        code, said = self.said("compare", one, other, "--json", self.root / "compare.json")
        found = json.loads((self.root / "compare.json").read_text())
        self.assertEqual((code, len(found["pairs"]), [(note["component"], note["what"], note["values"], note["done"]) for note in found["notes"]]),
                         (0, 1, [(None, "at_once", [{"GPQA Diamond": [16]}, {"GPQA Diamond": [1]}], "noted")]))
        self.assertIn("m and other asked other numbers of questions at once (16; 1). That leaves nothing out.", said)
        self.assertEqual(batches.at_once_words({"A": [16, 4], "B": [16, 16]}), "A 16 then 4, B 16")
        self.assertEqual(batches.at_once_of({"slots": 16, "escalation": {"rungs": [{"asked": 50, "at_once": 16}, {"asked": 9, "at_once": 4}, {"asked": None, "at_once": None}]}}), [16, 4])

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
        self.assertEqual((code, "asked panels that share no question (gpqa-diamond-batch-2-v1 and gpqa-diamond-50-v1)" in said), (0, True), said)

    def test_a_folder_of_an_earlier_definition_is_still_reported_compared_and_pooled(self):
        # A quick run as candidate.5 asked it: four benchmarks with one fixed limit each, tau2 retail counted, no MMLU-Pro.
        index.use(definition.load(made.CANDIDATE_5))
        try:
            old = self.made("old", "quick", label="m")[0]
            other = self.made("old-other", "quick", label="n", shares={"gpqa_diamond": 0.3})[0]
        finally:
            index.use(definition.load())
        code, said = self.said("report", "--output", old)
        report = json.loads((old / "index-report.json").read_text())
        self.assertEqual((code, report["version"], report["index"]["index"], report["index"]["components_counted"], report["index"]["estimated"]),
                         (0, index.VERSION, definition.CURRENT, ["gpqa_diamond", "ifbench", "livecodebench"], True), said)
        rows = {one["component"]: one for one in report["components"]}
        # By today's definition: tau2 retail's 12 conversations are shown, and the fixed limits of then are said to be another measurement.
        self.assertEqual((rows["tau2_retail"]["counted"], rows["tau2_retail"]["too_few_to_count"]["counted_from"], rows["gpqa_diamond"]["reply_limit"],
                          [caveat["caveat"] for caveat in rows["gpqa_diamond"]["caveats"]]), (False, 36, 16384, ["reply_limit_not_escalated"]))
        code, said = self.said("compare", old, other)
        self.assertEqual((code, "n is higher" in said or "m is higher" in said or "no clear difference" in said), (0, True), said)
        code, said, found = self.pool(old)
        self.assertEqual((code, [one["component"] for one in found["components"]], found["index"]), (2, ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"], None))  # one run is no pool
        # It is no setup with a run of today, whose first limit is another: the pool says which part differs.
        code, said, found = self.pool(old, self.batch("today", 2))
        self.assertIn("  today, GPQA Diamond: another setup than old: definition (index: capability-index-v1.0-candidate.5 and %s; " % definition.CURRENT, said)
        self.assertIn("reply limits (16,384; 8,192 tokens)", said)


if __name__ == "__main__":
    unittest.main()
