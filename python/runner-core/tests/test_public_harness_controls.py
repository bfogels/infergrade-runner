"""Named answers that the harnesses graded in real runs, read back through the lane's own reader. No harness is needed.

fixtures/public_harness/graded_rows.json holds rows of the harnesses' own logs from 25 December 2026. Of a reply only the line
with the answer is left, and nothing of a question. test_public_harness_escalate.py sends fixed replies to the real scorers.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from infergrade import capability_index as index
from infergrade import public_harness as lane
from infergrade import public_harness_livecodebench as lcb

ROWS = json.loads((Path(__file__).with_name("fixtures") / "public_harness/graded_rows.json").read_text(encoding="utf-8"))
LIMIT = 32768  # the last reply limit of both runs


class SavedGradeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def panel(self, name):
        """The panel of the saved items, in its order, and their rows. The question is a stand-in, and so is its digest."""
        whole, saved = lane.load_panel(name), ROWS[name]
        places = sorted(whole["item_ids"].index(row["id"]) for row in saved)
        panel = {key: [value[place] for place in places] if key in lane.PER_ITEM else value for key, value in whole.items()}
        return panel, sorted(saved, key=lambda row: panel["item_ids"].index(row["id"]))

    def inspect(self, name):
        panel, saved = self.panel(name)
        samples = [{**row, "messages": [{"role": "user", "content": "question %s" % row["id"]}, {"role": "assistant", **row["output"]["choices"][0]["message"]}]} for row in saved]
        panel.update(item_sha256=[lane.inspect_log.item_digest(sample) for sample in samples],
                     sent_sha256=[hashlib.sha256(sample["messages"][0]["content"].encode()).hexdigest() for sample in samples])
        (self.work / "log.json").write_text(json.dumps({"samples": samples}))
        return lane.ingest(self.work, "m", panel, [], LIMIT)

    def evalscope(self, name, **changed):
        """`changed`: item id to what its saved score says instead."""
        panel, saved = self.panel(name)
        coded, logs = lcb.applies(panel), {"predictions": [], "reviews": []}
        rows = [{lane._ROW_ID[panel["benchmark"]]: row["id"], "prompt": "question %s" % row["id"]} for row in saved]
        asked = [[{"role": "system", "content": "s"}] * coded + [{"role": "user", "content": row["prompt"]}] for row in rows]
        if coded:
            panel["sent_sha256"] = [lcb.sent_digest(messages) for messages in asked]
        for place, (row, entry) in enumerate(zip(rows, saved)):
            messages = asked[place] + [{"role": "assistant", **entry["model_output"]["choices"][0]["message"]}]
            logs["predictions"].append({"index": place, "model_output": entry["model_output"], "messages": messages, "metadata": row})
            logs["reviews"].append({"index": place, "messages": messages, "sample_score": {"sample_metadata": row, "score": {**entry["score"], **changed.get(entry["id"], {})}}})
        for kind, entries in logs.items():
            (self.work / kind / "m").mkdir(parents=True, exist_ok=True)
            (self.work / kind / "m" / (lcb.log_name() if coded else panel["benchmark"] + "_default.jsonl")).write_text("".join(json.dumps(entry) + "\n" for entry in entries))
        items = lane.ingest(self.work, "m", panel, rows, LIMIT)
        return [lcb.without_the_untested(item) for item in items] if coded else items

    def test_inspect_grades_are_read_as_right_wrong_and_no_answer(self):
        for name, expected in (("gpqa-diamond-50-v1", {"recafnH3RRnMBXEb1": 1.0, "recZdZxsN0AxDx0pB": 0.0, "recclFbsjbaiVVnnV": 0.0}),
                               ("mmlu-pro-compare-batch-1-v1", {6065: 1.0, 1305: 0.0, 10278: 0.0})):
            with self.subTest(name):
                items = self.inspect(name)
                self.assertEqual({item["item_id"]: item["scores"] for item in items}, {item: {"correct": grade} for item, grade in expected.items()})
                # The same from the answer key and the reply's last line, without the harness's grade.
                self.assertEqual({row["id"]: float(row["output"]["choices"][0]["message"]["content"][-1]["text"] == "ANSWER: " + row["target"]) for row in ROWS[name]}, expected)
                self.assertEqual([row["scores"]["choice"]["value"] for row in ROWS[name]], ["C", "I", "N"])
                self.assertEqual([item["item_id"] for item in items if item["empty_answer"] and item["hit_token_cap"]], [list(expected)[2]])
                score = lane.summarize(items, lane.METRICS[lane.load_panel(name)["benchmark"]])["scores"]["correct"]
                self.assertEqual((score["passed"], score["rate"]), (1, 1 / 3), "no answer stays in the denominator")

    def test_ifbench_keeps_the_loose_and_the_strict_grade_apart_and_the_index_counts_the_loose_one(self):
        items = self.evalscope("ifbench-30-v1")
        self.assertEqual({item["item_id"]: (item["scores"]["prompt_level_loose"], item["scores"]["prompt_level_strict"]) for item in items},
                         {"3": (1.0, 1.0), "75": (0.0, 0.0), "48": (1.0, 0.0)})
        scores = lane.summarize(items, lane.METRICS["ifbench"])["scores"]
        self.assertEqual((scores["prompt_level_loose"]["passed"], scores["prompt_level_strict"]["passed"]), (2, 1))
        self.assertEqual(index.COMPONENTS["ifbench"]["metric"], "prompt_level_loose")

    def test_livecodebench_passes_only_a_program_that_passed_every_test(self):
        name = "livecodebench-v6-30-v1"
        items = {item["item_id"]: item for item in self.evalscope(name)}
        results = {row["id"]: row["score"]["metadata"]["eval_results"]["0"][0] for row in ROWS[name]}
        self.assertEqual({item: found["scores"]["acc"] for item, found in items.items()}, {item: float(all(one is True for one in found)) for item, found in results.items()})
        self.assertEqual([item for item, found in items.items() if found["scores"]["acc"]], ["abc400_e"])
        # Among the failures: a wrong answer, no program at all, and two that passed their first tests, one of which then crashed.
        self.assertEqual((results["abc399_f"], results["3697"], items["3697"]["code_found"]), ([-2], [-4], False))
        late = [found for found in results.values() if found[0] is True and found[-1] is not True]
        self.assertEqual(sorted(str(found[-1]) for found in late), ["-4", "False"])

    def test_a_livecodebench_row_whose_grader_failed_is_never_a_pass(self):
        """The saved runs hold no such row, so the one that passed is changed into each kind."""
        for changed in ({"status": "failed"}, {"metadata": {}}, {"value": {}}, {"value": None}):
            with self.subTest(changed):
                item = next(item for item in self.evalscope("livecodebench-v6-30-v1", abc400_e=changed) if item["item_id"] == "abc400_e")
                self.assertEqual((item["status"], item["scores"]), ("ungraded", None))


if __name__ == "__main__":
    unittest.main()
