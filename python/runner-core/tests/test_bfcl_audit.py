"""The audit of BFCL's checker: fixed draw, blind sheets, two reviewers, and a rule that cannot flatter."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock

from infergrade import bfcl_audit as audit
from infergrade import public_harness as lane
from test_public_harness_bfcl import talk

CATEGORIES = ("multi_turn_base", "multi_turn_long_context", "multi_turn_miss_func", "multi_turn_miss_param")


def run_of(label, failed):
    """A finished run in which these conversations failed. 10 conversations in each category."""
    items, samples = [], {}
    for number in range(40):
        item = "%s_%d" % (CATEGORIES[number // 10], number)
        items.append({"item_id": item, "stratum": CATEGORIES[number // 10], "scores": {"correct": float(number not in failed)}, "finish_reason": "stop"})
        sample = talk(item, score=0, why="Response mismatch at turn 0\n  missing results: ['b.txt']")
        sample["metadata"] = {"raw_ground_truth": [["ls(a=True)"], ["sort(file_name='a.txt')"]]}
        samples[item] = sample
    return {"identity": {"panel_sha256": "p", "protocol": "paired_v1", "model": {"label": label, "sha256": label}}, "items": items}, samples


class AuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name) / "audit"
        self.runs = {"secret-q4": run_of("secret-q4", range(40)), "secret-q8": run_of("secret-q8", range(0, 40, 2))}
        patcher = mock.patch.object(audit, "load_run", side_effect=lambda folder: self.runs[folder.name])
        patcher.start()
        self.addCleanup(patcher.stop)

    def draw(self, size=50):
        return audit.draw([Path(name) for name in self.runs], self.folder, size)

    def review(self, choose=lambda case: ("model_error", "model_error")):
        drawn = lane._load(self.folder / "audit.json")
        for case in drawn["cases"]:
            for reviewer, verdict in zip(("r1", "r2")[:case["reviews_needed"]], choose(case)):
                audit.record(self.folder, reviewer, case["case"], verdict, "The folder was never opened.")
        return audit.report(self.folder)

    def test_the_draw_is_fixed_random_and_holds_the_same_share_of_every_category(self):
        drawn = self.draw()
        self.assertEqual((len(drawn["cases"]), drawn["failed_conversations"], drawn["conversations_graded"], drawn["model_files"]), (50, 60, 80, 2))
        self.assertEqual(sorted(sum(case["category"] == name for case in drawn["cases"]) for name in CATEGORIES), [12, 12, 13, 13])
        self.assertEqual(sum(case["reviews_needed"] == 2 for case in drawn["cases"]), 20)
        first = {path.name: path.read_bytes() for path in self.folder.rglob("*") if path.is_file()}
        with self.assertRaisesRegex(lane.HarnessError, "drawn once"):
            self.draw()
        self.folder = self.folder.with_name("again")
        self.draw()
        self.assertEqual({path.name: path.read_bytes() for path in self.folder.rglob("*") if path.is_file()}, first)

    def test_uneven_categories_keep_their_share(self):
        self.assertEqual(audit.allocate({"a": 70, "b": 20, "c": 10}, 50), {"a": 35, "b": 10, "c": 5})
        for counts in ({"a": 1, "b": 1, "c": 99}, {"a": 33, "b": 33, "c": 33}):
            given = audit.allocate(counts, 50)
            self.assertEqual(sum(given.values()), 50)
            self.assertTrue(all(given[name] <= counts[name] and abs(given[name] - counts[name] * 50 / sum(counts.values())) < 1 for name in counts))

    def test_too_few_failures_or_unfit_runs_are_refused(self):
        with self.assertRaisesRegex(lane.HarnessError, "at least 50"):
            self.draw(49)
        self.runs.pop("secret-q8")
        with self.assertRaisesRegex(lane.HarnessError, "hold 40 failed"):
            self.draw()
        with self.assertRaisesRegex(lane.HarnessError, "given twice"):
            audit.draw([Path("secret-q4")] * 2, self.folder, 50)
        self.runs["other"] = run_of("other", range(40))
        self.runs["other"][0]["identity"]["panel_sha256"] = "q"
        with self.assertRaisesRegex(lane.HarnessError, "same panel"):
            self.draw()
        self.assertFalse(self.folder.exists())

    def test_a_sheet_shows_question_calls_expectation_and_reason_but_not_the_model(self):
        self.draw()
        sheet = (self.folder / "case-001.md").read_text()
        for part in ("List the files.", "Now sort them.", "ls(a=True)", "The tool returned:\n\n    a.txt", "Expected calls:\n\n    sort(file_name='a.txt')", "Response mismatch at turn 0", "missing results: ['b.txt']",
                     "User turn 2 of 2", "Tools: ls", "New tools: none"):
            self.assertIn(part, sheet)
        for path in self.folder.rglob("*"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600, path.name)
            if path.is_file() and path.name != "key.json":
                self.assertNotIn("secret", path.read_text(), path.name)
        self.assertEqual((stat.S_IMODE(self.folder.stat().st_mode), (self.folder / ".gitignore").read_text()), (0o700, "*\n"))
        key = lane._load(self.folder / "do-not-open/key.json")
        self.assertEqual({run["model"]["label"] for run in key["runs"]}, {"secret-q4", "secret-q8"})

    def test_a_stopped_conversation_is_explained_on_its_sheet(self):
        sample = talk("c", turns=(("List the files.", [["ls", "{}"]]),), score=0, why="State mismatch")
        sample["metadata"] = {"raw_ground_truth": [["ls()"], ["sort(file_name='a.txt')"]]}
        sample["messages"][1]["tool_calls"][0].update(arguments={}, parse_error="bad")
        sample["messages"][2]["error"] = {"message": "Tool broken not found"}
        text = audit.sheet({"case": "001", "item_id": "c", "category": "x", "finish_reason": "turn_limit"}, sample)
        for part in ("stopped after 50 replies", "User turn 2 of 2 was never asked", "could not be read", "The harness refused the call:\n\n    Tool broken not found"):
            self.assertIn(part, text)

    def test_reviews_are_final_labelled_and_limited_to_what_is_needed(self):
        cases = self.draw()["cases"]
        single = next(case["case"] for case in cases if case["reviews_needed"] == 1)
        double = next(case["case"] for case in cases if case["reviews_needed"] == 2)
        good = ("model_error", "It never opened the folder.")
        audit.record(self.folder, "r1", single, *good)
        audit.record(self.folder, "r1", double, *good)
        for reviewer, case, verdict, reason, message in (
                ("r1", double, "checker_error", good[1], "final"), ("r2", single, *good, "all the reviews"), ("r2", "999", *good, "no case"),
                ("Jane Doe", double, *good, "short label"), ("r2", double, "fine", good[1], "must be one of"), ("r2", double, "unclear", " ", "reason")):
            with self.subTest(message), self.assertRaisesRegex(lane.HarnessError, message):
                audit.record(self.folder, reviewer, case, verdict, reason)
        audit.record(self.folder, "r2", double, *good)
        self.assertNotIn(audit.next_case(self.folder, "r3"), (single, double))
        # Beside the sheets nothing tells the second reviewer what the first decided.
        for path in self.folder.iterdir():
            if path.is_file():
                self.assertNotRegex(path.read_text(), "model_error|It never opened the folder", path.name)

    def test_nothing_is_shown_before_every_review_is_in(self):
        case = self.draw()["cases"][0]["case"]
        audit.record(self.folder, "r1", case, "checker_error", "The answer was right.")
        early = audit.report(self.folder)
        self.assertEqual((early["state"], early["decision"], early["headline_weight_now"]), ("incomplete", "not_decided", 0))
        self.assertFalse({"verdicts", "agreement", "checker_error_share"} & set(early))

    def test_edited_sheets_and_reviews_are_refused(self):
        self.draw()
        self.review()
        reviews = self.folder / "do-not-open/reviews.jsonl"
        lines = reviews.read_text()
        for changed in (lines + lines.split("\n")[0] + "\n", lines.replace("model_error", "great", 1), lines + json.dumps({"case": "001", "reviewer": "r9", "verdict": "unclear", "reason": "x"}) + "\n"):
            reviews.write_text(changed)
            with self.assertRaisesRegex(lane.HarnessError, "do not fit"):
                audit.report(self.folder)
        reviews.write_text(lines)
        sheet = self.folder / "case-007.md"
        sheet.write_text(sheet.read_text() + " ")
        with self.assertRaisesRegex(lane.HarnessError, "case 007 was changed"):
            audit.report(self.folder)

    def test_unclear_and_disputed_cases_count_against_the_checker(self):
        self.draw()
        result = self.review(lambda case: {"001": ("checker_error", "checker_error"), "002": ("unclear", "unclear")}.get(
            case["case"], ("model_error", "checker_error") if case["case"] in self.doubles()[:3] else ("model_error", "model_error")))
        self.assertEqual(result["state"], "complete")
        share = result["checker_error_share"]
        self.assertEqual((result["verdicts"]["checker_error"], result["disputed"]), (1, 3))
        self.assertEqual((share["sure"], share["with_unclear"]), (1 / 50, 5 / 50))
        self.assertEqual((result["agreement"]["cases"], result["agreement"]["agreed"]), (20, 17))
        self.assertEqual(result["decision"], "unresolved")

    def doubles(self):
        return [case["case"] for case in lane._load(self.folder / "audit.json")["cases"] if case["reviews_needed"] == 2 and case["case"] not in ("001", "002")]

    def test_repeats_of_one_conversation_count_as_copies(self):
        self.draw()
        result = self.review()
        self.assertTrue(result["effective_cases"] <= result["distinct_conversations"] < 50, result)
        self.assertLess(result["checker_error_share"]["interval_95"][0], 1e-9)
        self.assertGreater(result["checker_error_share"]["interval_95"][1], lane.wilson_score_interval(0, 50, 0.95)[1], "50 cases from fewer conversations must give a wider interval")

    def test_the_decision_rule(self):
        self.assertEqual(audit.decide(0.0, 0.10, 0.8), "may_be_considered_for_headline_weight")
        self.assertEqual(audit.decide(0.0, 0.101, 1.0), "unresolved")
        self.assertEqual(audit.decide(0.101, 0.4, 1.0), "stays_diagnostic")
        for low, high in ((0.0, 0.05), (0.2, 0.4)):
            self.assertEqual(audit.decide(low, high, 0.79), "unresolved", "reviewers who disagree settle nothing")
        spotless = [lane.wilson_score_interval(0, cases, 0.95)[1] for cases in (34, 35)]
        self.assertTrue(spotless[0] > audit.MAX_CHECKER_SHARE >= spotless[1], "the guide says 35 conversations")

    def test_agreement_and_kappa(self):
        pairs = [("model_error", "model_error")] * 6 + [("checker_error", "checker_error")] * 2 + [("model_error", "checker_error")] * 2
        result = audit.agreement(pairs)
        self.assertEqual((result["agreed"], result["share"]), (8, 0.8))
        self.assertAlmostEqual(result["cohens_kappa"], (0.8 - 0.56) / (1 - 0.56))
        self.assertIsNone(audit.agreement([("model_error", "model_error")] * 3)["cohens_kappa"])

    def test_the_command_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(audit.main(["draw", "--run", "secret-q4", "--run", "secret-q8", "--output", str(self.folder), "--size", "50"]), 0)
            self.assertEqual(audit.main(["next", "--audit", str(self.folder), "--reviewer", "r1"]), 0)
            self.assertEqual(audit.main(["record", "--audit", str(self.folder), "--reviewer", "r1", "--case", "001", "--verdict", "unclear", "--reason", "Two readings are possible."]), 0)
            self.assertEqual(audit.main(["record", "--audit", str(self.folder), "--reviewer", "r1", "--case", "001", "--verdict", "unclear", "--reason", "Two readings are possible."]), 2)
            self.assertEqual(audit.main(["report", "--audit", str(self.folder)]), 0)
        self.assertIn("case-001.md", out.getvalue())
        self.assertIn("not_decided", out.getvalue())
        self.assertIn("a review is final", err.getvalue())
        self.assertNotIn("secret", out.getvalue())


if __name__ == "__main__":
    unittest.main()
