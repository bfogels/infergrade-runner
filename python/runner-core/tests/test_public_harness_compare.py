"""Comparing two finished runs: only fair pairs, and no verdict from runs that cannot carry one."""
import contextlib
import io
import json
from pathlib import Path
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

    def made(self, name, wrong=(), panel="mmlu-pro-compare-350-v1", model="a", scores=None, identity=(), summary=(), regrade=(), server=(), **report):
        """A finished run in which every question is right except `wrong`."""
        pinned = lane.load_panel(panel)
        metrics, ids = lane.METRICS[pinned["benchmark"]], pinned["item_ids"]
        items = [{"item_id": item, "status": "graded", "reply_sha256": "%s-%s" % (model, n in wrong), "scores": dict.fromkeys(metrics, scores[n] if scores else float(n not in wrong))}
                 for n, item in enumerate(ids)]
        known = {"panel_id": panel, "protocol": "paired_v1", "limits": {"x": 1}, "model": {"label": model, "sha256": model * 64}, "port": ord(model), "runner": {"v": 1}, **dict(identity)}
        made = {"report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": known, "identity_sha256": lane._digest(known), "items": items,
                "summary": {"scheduled": len(ids), "hit_token_cap": 0, "items_with_reasoning": 0, **dict(summary)}, "thinking": {"requested": "off"},
                "reported_server": {"build": "b1", "chat_template_sha256": "t", "gpu_layers_offloaded": 9, "gpu_layers_total": 9, **dict(server)}, **report}
        again = {"identity_sha256": made["identity_sha256"], "items": len(ids), "harness_regrade_identical": True, "authors_scorer_identical": None, **dict(regrade)}
        folder = self.work / name
        folder.mkdir(exist_ok=True)
        (folder / "report.json").write_text(json.dumps(made))
        (folder / "rescore.json").write_text(json.dumps(again))
        return folder

    def test_the_plans_cases_get_the_plans_answers(self):
        reference = self.made("q8", range(100))
        for label, wrong, verdict, change in (("nothing changed", range(100), "no_damage_beyond_margin", (0, 0)), ("a collapse", range(160), "damage_beyond_margin", (0, 60)),
                                              ("too close to call", list(range(95)) + list(range(100, 109)), "unresolved", (5, 9))):
            with self.subTest(label):
                found = pair.run(reference, self.made("q4", wrong, model="b"), 0.03, 0.05)
                answer = found["metrics"]["correct"]
                self.assertEqual((answer["verdict"], (answer["gains"], answer["losses"]), len(answer["changed_items"])), (verdict, change, sum(change)))
                self.assertEqual((found["items"], found["publishable"], found["same_model_file"]), (350, False, False))

    def test_a_repeat_is_named_as_one(self):
        found = pair.run(self.made("one"), self.made("two"), 0.03, 0.05)
        self.assertEqual((found["same_model_file"], found["replies_that_differ"]), (True, 0))
        with self.assertRaisesRegex(lane.HarnessError, "with itself"):
            pair.run(self.work / "one", self.work / "one", 0.03, 0.05)

    def test_continuous_scores_use_the_grouped_interval(self):
        size = len(lane.load_panel("mrcr-2needle-12-v1")["item_ids"])
        found = pair.run(self.made("one", panel="mrcr-2needle-12-v1", scores=[0.9] * size), self.made("two", panel="mrcr-2needle-12-v1", model="b", scores=[0.5 + n / 100 for n in range(size)]), 0.03, 0.05)
        self.assertEqual((found["metrics"]["mrcr_score"]["groups"], "gains" in found["metrics"]["mrcr_score"]), (size, False))

    def test_an_unfair_pair_is_refused(self):
        reference = self.made("q8")
        for label, change, message in (("limits", {"identity": {"limits": {"x": 2}}}, "differ in: limits"), ("protocol", {"identity": {"protocol": "reference_v1"}}, "protocol"),
                                       ("our code", {"identity": {"runner": {"v": 2}}}, "runner"), ("panel", {"panel": "mmlu-pro-28-v1"}, "panel_id"),
                                       ("engine", {"server": {"build": "b2"}}, "build"), ("template", {"server": {"chat_template_sha256": "u"}}, "chat_template"),
                                       ("half on the GPU", {"server": {"gpu_layers_offloaded": 4}}, "gpu_layers"), ("attached", {"evidence_tier": "community_observation"}, "managed")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                pair.run(reference, self.made("q4", model="b", **change), 0.03, 0.05)

    def test_unfinished_or_unproven_runs_are_refused(self):
        reference = self.made("q8")
        for label, change, message in (("incomplete", {"state": "incomplete"}, "complete runs"), ("older report", {"report_version": "old"}, "complete runs"),
                                       ("regrade of another run", {"regrade": {"identity_sha256": "x"}}, "regrade"), ("regrade differs", {"regrade": {"harness_regrade_identical": False}}, "regrade"),
                                       ("authors differ", {"regrade": {"authors_scorer_identical": False}}, "regrade"), ("lost question", {"items": []}, "every question")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                pair.run(reference, self.made("q4", model="b", **change), 0.03, 0.05)
        (self.work / "q4/rescore.json").unlink()
        with self.assertRaisesRegex(lane.HarnessError, "rescore"):
            pair.run(reference, self.work / "q4", 0.03, 0.05)

    def test_weak_runs_show_numbers_but_no_verdict(self):
        for summary, words, verdict in (({"hit_token_cap": 36}, "36 of 350 replies were cut off", "withheld"), ({"items_with_reasoning": 8}, "8 of 350", "withheld"),
                                        ({"hit_token_cap": 35, "items_with_reasoning": 7}, None, "no_damage_beyond_margin")):
            found = pair.run(self.made("q8"), self.made("q4", model="b", summary=summary), 0.03, 0.05)
            self.assertEqual(found["metrics"]["correct"]["verdict"], verdict)
            self.assertIn(words or "", " ".join(found["weak_spots"]["candidate"]))
            self.assertIsNotNone(found["metrics"]["correct"]["interval"])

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
