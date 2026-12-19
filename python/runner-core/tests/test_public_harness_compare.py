"""Comparing two finished runs: only fair pairs, and no verdict from runs that cannot carry one."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from infergrade import cli
from infergrade import public_harness as lane
from infergrade import public_harness_compare as pair


class CompareTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def made(self, name, wrong=(), panel="mmlu-pro-compare-350-v1", model="a", scores=None, identity=(), items=(), regrade=(), server=(), seal=True, **report):
        """A finished and regraded run in which every question is right except `wrong`. `items` changes the first items."""
        pinned = lane.load_panel(panel)
        metrics, ids = lane.METRICS[pinned["benchmark"]], pinned["item_ids"]
        rows = [lane._item(item, "%s-%s" % (model, n in wrong), "stop", 100, 50, 1.5, None, dict.fromkeys(metrics, scores[n] if scores else float(n not in wrong)), metrics, 4096)
                for n, item in enumerate(ids)]
        for row, change in zip(rows, items):
            row.update(change)
        known = {"panel_id": panel, "panel_sha256": lane._digest(pinned), "protocol": "paired_v1", "limits": {"x": 1}, "model": {"label": model, "sha256": model * 64}, "port": ord(model),
                 "runner": {"v": 1}, **dict(identity)}
        made = {"report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": known, "identity_sha256": lane._digest(known), "items": rows,
                "summary": lane.summarize(rows, metrics), "thinking": {"requested": "off"}, "attempts": [{"started_unix": sum(map(ord, name))}],
                "reported_server": {"build": "b1", "chat_template_sha256": "t", "context_tokens_per_slot": 8192, "slots": 1, "gpu_layers_offloaded": 9, "gpu_layers_total": 9, **dict(server)}, **report}
        folder = self.work / name
        folder.mkdir(exist_ok=True)
        (folder / "report.json").write_text(json.dumps(made))
        if seal:
            self.seal(folder, metrics, regrade)
        return folder

    def seal(self, folder, metrics=("correct",), regrade=()):
        """What `rescore` would write for the report as it is now."""
        made = lane._load(folder / "report.json")
        total = {name: sum(item["scores"][name] for item in made["items"]) / (len(made["items"]) if name in lane._CONTINUOUS else 1) for name in metrics}
        again = {"identity_sha256": made["identity_sha256"], "report_sha256": lane._digest(made), "items": len(made["items"]), "harness_regrade_identical": True, "authors_scorer_identical": None,
                 "metrics": {name: {"run": total[name], "harness_regrade_mismatches": []} for name in metrics}, **dict(regrade)}
        (folder / "rescore.json").write_text(json.dumps(again))

    def edit(self, folder, change, seal):
        report = lane._load(folder / "report.json")
        change(report)
        (folder / "report.json").write_text(json.dumps(report))
        if seal:
            self.seal(folder)

    def test_the_plans_cases_get_the_plans_answers(self):
        reference = self.made("q8", range(100))
        for label, wrong, verdict, change in (("nothing changed", range(100), "no_damage_beyond_margin", (0, 0)), ("a collapse", range(160), "damage_beyond_margin", (0, 60)),
                                              ("too close to call", list(range(95)) + list(range(100, 109)), "unresolved", (5, 9))):
            with self.subTest(label):
                found = pair.run(reference, self.made("q4", wrong, model="b"), 0.03, 0.05)
                answer = found["metrics"]["correct"]
                self.assertEqual((answer["verdict"], (answer["gains"], answer["losses"]), len(answer["changed_items"])), (verdict, change, sum(change)))
                self.assertEqual((found["items"], found["publishable"], found["same_model_file"]), (350, False, False))
                self.assertEqual(answer["passed"], {"reference": 250, "candidate": 350 - len(wrong)})

    def test_a_repeat_is_named_as_one(self):
        found = pair.run(self.made("one"), self.made("two"), 0.03, 0.05)
        self.assertEqual((found["same_model_file"], found["replies_that_differ"]), (True, 0))
        with self.assertRaisesRegex(lane.HarnessError, "with itself"):
            pair.run(self.work / "one", self.work / "one", 0.03, 0.05)
        shutil.copytree(self.work / "one", self.work / "copy")
        with self.assertRaisesRegex(lane.HarnessError, "copies of one run"):
            pair.run(self.work / "one", self.work / "copy", 0.03, 0.05)
        self.edit(self.work / "copy", lambda report: report["attempts"].append({"started_unix": 5}), seal=True)
        with self.assertRaisesRegex(lane.HarnessError, "share replies"):  # copied half way, then finished on its own
            pair.run(self.work / "one", self.work / "copy", 0.03, 0.05)

    def test_continuous_scores_use_the_grouped_interval(self):
        size = len(lane.load_panel("mrcr-2needle-12-v1")["item_ids"])
        found = pair.run(self.made("one", panel="mrcr-2needle-12-v1", scores=[0.9] * size), self.made("two", panel="mrcr-2needle-12-v1", model="b", scores=[0.5 + n / 100 for n in range(size)]), 0.03, 0.05)
        self.assertEqual((found["metrics"]["mrcr_score"]["groups"], "gains" in found["metrics"]["mrcr_score"]), (size, False))

    def test_an_unfair_pair_is_refused(self):
        reference = self.made("q8")
        for label, change, message in (("limits", {"identity": {"limits": {"x": 2}}}, "differ in: limits"), ("protocol", {"identity": {"protocol": "reference_v1"}}, "protocol"),
                                       ("our code", {"identity": {"runner": {"v": 2}}}, "runner"), ("panel", {"panel": "mmlu-pro-28-v1"}, "panel_id"),
                                       ("engine", {"server": {"build": "b2"}}, "build"), ("template", {"server": {"chat_template_sha256": "u"}}, "chat_template"),
                                       ("half on the GPU", {"server": {"gpu_layers_offloaded": 4}}, "gpu_layers"), ("one attached", {"evidence_tier": "community_observation"}, "managed"), ("another context", {"server": {"context_tokens_per_slot": 4096}}, "context_tokens")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                pair.run(reference, self.made("q4", model="b", **change), 0.03, 0.05)

    def test_unfinished_or_unproven_runs_are_refused(self):
        reference = self.made("q8")
        for label, change, message in (("incomplete", {"state": "incomplete"}, "complete runs"), ("older report", {"report_version": "old"}, "complete runs"),
                                       ("regrade of another run", {"regrade": {"identity_sha256": "x"}}, "regrade"), ("regrade differs", {"regrade": {"harness_regrade_identical": False}}, "regrade"),
                                       ("authors differ", {"regrade": {"authors_scorer_identical": False}}, "regrade"),
                                       ("a listed mismatch", {"regrade": {"metrics": {"correct": {"run": 350, "harness_regrade_mismatches": [1]}}}}, "regrade"),
                                       ("another total", {"regrade": {"metrics": {"correct": {"run": 300, "harness_regrade_mismatches": []}}}}, "regrade")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                pair.run(reference, self.made("q4", model="b", **change), 0.03, 0.05)
        (self.work / "q4/rescore.json").unlink()
        with self.assertRaisesRegex(lane.HarnessError, "rescore"):
            pair.run(reference, self.work / "q4", 0.03, 0.05)

    def test_an_edited_report_is_refused_even_with_a_matching_regrade(self):
        def scores(value):
            return lambda report: [item["scores"].update(correct=value) for item in report["items"]]
        for label, change, message in (("a repeated question", lambda r: r["items"].__setitem__(-1, r["items"][0]), "panel's order"), ("another order", lambda r: r["items"].reverse(), "panel's order"),
                                       ("unknown questions", lambda r: [item.update(item_id=n) for n, item in enumerate(r["items"])], "panel's order"), ("a lost question", lambda r: r["items"].pop(), "panel's order"),
                                       ("scores of 7", scores(7), "valid grade"), ("scores of 0.99", scores(0.99), "valid grade"), ("scores that are true", scores(True), "valid grade"),
                                       ("other scores", scores(0.0), "summary"), ("hidden cut-offs", lambda r: [item.update(hit_token_cap=True) for item in r["items"]], "summary"),
                                       ("other limits", lambda r: r["identity"]["limits"].update(x=2), "recorded ones")):
            with self.subTest(label):
                reference, candidate = self.made("q8"), self.made("q4", model="b")
                for folder in (reference, candidate):
                    self.edit(folder, change, seal=False)
                with self.assertRaisesRegex(lane.HarnessError, "not the one that was regraded"):
                    pair.run(reference, candidate, 0.03, 0.05)
                for folder in (reference, candidate):
                    self.seal(folder)
                with self.assertRaisesRegex(lane.HarnessError, message):
                    pair.run(reference, candidate, 0.03, 0.05)

    def test_weak_runs_show_numbers_but_no_verdict_and_no_damage(self):
        capped, stray, empty = {"hit_token_cap": True}, {"inline_think_tag": True}, {"empty_answer": True}
        for items, words, verdict in (([capped] * 36, "36 of 350 replies were cut off", "withheld"), ([stray] * 8, "8 of 350", "withheld"), ([empty] * 36, "36 of 350 replies were empty", "withheld"),
                                      ([{**capped, **stray}] * 7 + [capped] * 28, None, "damage_beyond_margin")):
            for weak_side in ("q8", "q4"):
                found = pair.run(self.made("q8", items=items if weak_side == "q8" else ()), self.made("q4", range(100), model="b", items=items if weak_side == "q4" else ()), 0.03, 0.05)
                answer = found["metrics"]["correct"]
                self.assertEqual((answer["verdict"], answer["change_detected"]), (verdict, None if words else "loss"), "a withheld control has shown nothing")
                self.assertIn(words or "", " ".join(found["weak_spots"]["reference" if weak_side == "q8" else "candidate"]))
                self.assertLess(answer["interval"][1], 0)

    def test_thinking_that_was_asked_for_must_be_there(self):
        asked = {"thinking": {"requested": "on"}}
        found = pair.run(self.made("q8", **asked), self.made("q4", model="b", items=[{"reasoning_characters": 9}], **asked), 0.03, 0.05)
        self.assertEqual((found["metrics"]["correct"]["verdict"], len(found["weak_spots"]["reference"]), found["weak_spots"]["candidate"]), ("withheld", 1, []))

    def test_two_attached_servers_get_no_verdict(self):
        unknown = {"evidence_tier": "community_observation", "reported_server": {}}
        found = pair.run(self.made("q8", **unknown), self.made("q4", range(100), model="b", **unknown), 0.03, 0.05)
        self.assertEqual((found["metrics"]["correct"]["verdict"], found["metrics"]["correct"]["change_detected"]), ("withheld", None))

    def test_smaller_panels_are_the_start_of_the_large_one(self):
        whole = lane.load_panel("mmlu-pro-compare-1000-v1")
        self.assertFalse(set(whole["item_ids"]) & set(lane.load_panel("mmlu-pro-28-v1")["item_ids"]))
        for count in (350, 700):
            part = lane.load_panel("mmlu-pro-compare-%d-v1" % count)
            self.assertEqual((part["panel_id"], part["dataset"]), ("mmlu-pro-compare-%d-v1" % count, whole["dataset"]))
            for key in ("item_ids", "strata", "item_sha256", "sent_sha256"):
                self.assertEqual(part[key], whole[key][:count])

    def test_the_command(self):
        self.made("q8"), self.made("q4", model="b")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = cli.main(["public-benchmark", "compare", "--reference", str(self.work / "q8"), "--candidate", str(self.work / "q4"), "--margin", "0.03"])
        self.assertEqual((code, json.loads(out.getvalue())["margin"]), (0, 0.03))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["public-benchmark", "compare", "--reference", str(self.work / "q8"), "--candidate", str(self.work / "q4"), "--margin", "3"]), 2)


if __name__ == "__main__":
    unittest.main()
