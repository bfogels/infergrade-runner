"""The dated status of the index's benchmarks: it follows its schema, it is what the script writes, and every figure has a source."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("benchmark_status", ROOT / "scripts/benchmark_status.py")
status_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(status_script)
AS_OF = "2026-12-28"


def run(score, low, high, size, model="A", panel="p", questions=100, limits=(8192,)):
    return {"component": "x", "model": model, "parameters_billion": size, "score": score, "interval": [low, high], "questions": questions, "panel": panel,
            "reply_limits": list(limits), "minutes": 5, "machine": "RTX 4090", "written": "2026-12-25", "folder": model, "report_sha256": "0" * 64}


class TheSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.definition, cls.citations, cls.evidence = status_script.load(AS_OF)
        cls.path = status_script.FOLDER / AS_OF / "status.json"
        cls.status = json.loads(cls.path.read_text(encoding="utf-8"))
        cls.by_id = {one["id"]: one for one in cls.status["benchmarks"]}

    def problems(self, status):
        return status_script.problems(status, self.definition, self.citations, self.evidence)

    def test_the_committed_file_follows_its_schema_and_every_figure_has_a_source(self):
        self.assertEqual(self.problems(self.status), [])

    def test_the_committed_file_is_what_the_script_writes(self):
        self.assertEqual(self.path.read_text(encoding="utf-8"), status_script.made(AS_OF))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(status_script.main(["check", "--as-of", AS_OF]), 0)

    def test_a_figure_that_no_source_holds_is_refused(self):
        for change in (
            lambda made: made["benchmarks"][0]["evidence"]["room"].update(says="A maker reports 99.9% for Kimi K3.1 Pro."),
            lambda made: made["benchmarks"][0]["time"][0].update(says="3 minutes for 50 questions."),
            lambda made: made["benchmarks"][0]["evidence"]["cited"]["sources"][0].update(quote="77"),
            lambda made: made["benchmarks"][0]["evidence"]["cited"]["sources"][0].update(at="citation_count.cited_by.no_such_benchmark"),
            lambda made: made["benchmarks"][0]["evidence"]["cited"].update(sources=[]),
            lambda made: made["benchmarks"][0]["retirement"].update(state="likely"),
            lambda made: made["candidates"][0].update(likelihood=0.4),
        ):
            made = copy.deepcopy(self.status)
            change(made)
            self.assertNotEqual(self.problems(made), [])

    def test_every_benchmark_of_the_index_is_there_with_the_questions_of_each_tier(self):
        self.assertEqual([one["id"] for one in self.status["benchmarks"]], self.definition["run_order"])
        self.assertEqual({one["id"]: one["measures"] for one in self.status["benchmarks"]}, {name: one["measures"] for name, one in self.definition["components"].items()})
        self.assertEqual({one["tier"]: one["questions"] for one in self.by_id["gpqa_diamond"]["tiers"]}, {"quick": 50, "standard": 100, "full": 198})
        self.assertEqual({one["tier"]: one["questions"] for one in self.by_id["tau2_retail"]["tiers"]}, {"standard": 36, "full": 114})
        self.assertEqual(self.by_id["automation_bench"]["on_request"], [12, 30, 102])

    def test_only_a_counted_benchmark_can_meet_the_retirement_rule(self):
        for one in self.status["benchmarks"]:
            self.assertEqual(one["retirement"]["state"] == "not_counted", one["role"] != "counted", one["id"])
            self.assertEqual(one["why_not_counted"] is None, one["role"] == "counted", one["id"])
        self.assertEqual([one["id"] for one in self.status["benchmarks"] if one["retirement"]["state"] == "meets_the_rule"], ["gpqa_diamond", "livecodebench"])

    def test_candidates_go_through_all_six_rules_and_say_which_were_not_checked(self):
        rules = [one["id"] for one in self.status["rules"]["admission"]]
        self.assertEqual([one["says"] for one in self.status["rules"]["admission"]], self.definition["admission"])
        for one in self.status["candidates"]:
            self.assertEqual([point["rule"] for point in one["checklist"]], rules)
            self.assertTrue(one["stands_between"], one["id"])
            for point in one["checklist"]:
                self.assertEqual(point["state"] == "not_checked", not point["sources"], (one["id"], point))
        held = {one["id"] for one in self.status["benchmarks"]}
        self.assertFalse(held & {one["id"] for one in self.status["candidates"]})

    def test_nothing_comes_from_a_site_whose_data_may_not_be_used(self):
        self.assertNotIn("artificialanalysis", self.path.read_text(encoding="utf-8").lower())
        for one in self.evidence["maker_scores"]:
            self.assertIn(one["source"]["kind"], ("model_card", "definition"))

    def test_no_path_of_a_persons_machine_is_in_either_file(self):
        for name in ("status.json", "evidence.json"):
            text = (self.path.parent / name).read_text(encoding="utf-8")
            self.assertNotIn("/Users/", text)
            self.assertNotIn("/private/", text)


class TheRefresh(unittest.TestCase):
    """The snapshot that the reader's records made, held against the one before it."""

    @classmethod
    def setUpClass(cls):
        cls.name = AS_OF + "b"
        cls.definition, cls.citations, cls.evidence = status_script.load(cls.name)
        cls.path = status_script.FOLDER / cls.name / "status.json"
        cls.status = json.loads(cls.path.read_text(encoding="utf-8"))

    def test_the_committed_file_is_what_the_script_writes_and_says_nobody_reviewed_it(self):
        self.assertEqual(self.path.read_text(encoding="utf-8"), status_script.made(self.name))
        self.assertFalse(self.status["refresh"]["reviewed_by_a_person"])
        self.assertIn("**No person has reviewed this yet.**", status_script.pull_request(self.status))

    def test_the_text_of_the_pull_request_carries_the_doubts_the_changes_and_the_rate(self):
        refresh, text = self.status["refresh"], status_script.pull_request(self.status)
        for doubt in refresh["doubts"]:
            self.assertIn("- " + doubt, text)
        for one in refresh["changes"]["cited"]:
            self.assertIn("| %s | %s | %d | %d |" % (one["name"], "yes" if one["in_the_index"] else "no", one["before"], one["now"]), text)
        self.assertIn("%d of %d verdicts were the same" % (refresh["reading"]["same_kind"], refresh["reading"]["read_again"]), text)
        self.assertEqual(sum(refresh["reading"]["kinds"].values()), refresh["reading"]["mentions"])

    def test_the_count_follows_the_records(self):
        records = status_script.records_of(status_script.refresh_of(self.name))
        records = status_script.mentions.as_settled(records, status_script.resolutions_of(status_script.refresh_of(self.name)))
        self.assertEqual(status_script.against_the_records(self.citations, records), [])
        changed = copy.deepcopy(records)
        next(one for record in changed for one in record["mentions"] if one["kind"] == "training_data")["benchmark"] = "gaia"
        self.assertEqual(len(status_script.against_the_records(self.citations, changed)), 1)

    def test_what_the_resolutions_changed_in_the_count_is_said(self):
        settled, text = self.status["refresh"]["settled"], status_script.pull_request(self.status)
        self.assertEqual((settled["disagreements"], settled["first_stands"] + settled["second_stands"]), (51, 51))
        self.assertEqual([(one["name"], one["first_reading"], one["now"]) for one in settled["changed"]], [("GPQA Diamond", 17, 18), ("SWE-bench (no variant)", 8, 7)])
        by_id = {one["id"]: one["evidence"]["cited"]["releases"]["all"] for one in self.status["benchmarks"]}
        self.assertEqual(by_id["gpqa_diamond"], 18)
        self.assertIn("GPQA Diamond: 17 citations by the first reading alone, 18 now.", text)
        self.assertIn("**No person has reviewed that.**", text)

    def test_a_release_with_another_name_is_the_same_release(self):
        old = {"counts": {"releases": 1}, "releases": [{"release": "acme/Lark-3-Flash", "models": [{"repositories": [{"id": "acme/Lark-3-Flash"}, {"id": "acme/Lark-3-Air"}]}]}],
               "benchmarks": [{"id": "x", "name": "X", "evaluation_releases": ["acme/Lark-3-Flash"]}], "definition": {"components": []}}
        new = copy.deepcopy(old)
        new["releases"][0]["release"] = "acme/Lark-3-Air"
        new["benchmarks"][0]["evaluation_releases"] = ["acme/Lark-3-Air"]
        empty = {"benchmarks": [], "candidates": [], "cited_and_not_assessed": []}
        self.assertEqual(status_script.changes(empty, empty, old, new)["cited"], [])
        new["releases"][0]["models"][0]["repositories"] = [{"id": "acme/Wren-1"}]
        self.assertEqual([(one["came"], one["went"]) for one in status_script.changes(empty, empty, old, new)["cited"]], [(["acme/Lark-3-Air"], ["acme/Lark-3-Flash"])])

    def test_a_score_on_a_card_counts_for_the_same_part_and_never_from_a_third_party(self):
        citations = {"definition": {"components": [{"component": "tau2_retail", "benchmark": "tau2_bench"}, {"component": "bfcl", "benchmark": "bfcl_v4"}, {"component": "ifbench", "benchmark": "ifbench"}]}}
        one = lambda benchmark, quote, score, **more: {"benchmark": benchmark, "quote": quote, "score": score, "kind": "reported_evaluation", "repeats_third_party_figures": False, **more}  # noqa: E731
        record = {"card": {"repository": "a/b", "revision": "c"}, "mentions": [
            one("tau2_bench", "tau2-bench Telecom 98.2", 98.2), one("tau2_bench", "tau2-bench Retail 77.9", 77.9), one("bfcl_v4", "BFCL v4 99", 99),
            one("ifbench", "IFBench", None, repeats_third_party_figures=True), one("ifbench", "IFBench 70", 70, kind="comparison")]}
        found = status_script.with_card_scores({"maker_scores": []}, [record], citations)["maker_scores"]
        self.assertEqual([(score["component"], score["score"]) for score in found], [("tau2_retail", 77.9)])


class TheRules(unittest.TestCase):
    def test_a_small_and_a_large_model_are_compared_only_on_the_same_questions_and_limits(self):
        small, large = run(0.5, 0.4, 0.6, 1.7, "small"), run(0.8, 0.71, 0.87, 35, "large")
        self.assertEqual(status_script.apart_test([small, large], "question")["state"], "not_met")
        self.assertEqual(status_script.apart_test([small, {**large, "panel": "q"}], "question")["state"], "not_measured")
        self.assertEqual(status_script.apart_test([small, {**large, "reply_limits": [16384]}], "question")["state"], "not_measured")

    def test_too_few_questions_settle_nothing_and_a_close_pair_on_many_meets_the_rule(self):
        self.assertEqual(status_script.apart_test([run(0.5, 0.3, 0.7, 4), run(0.5, 0.3, 0.7, 30)], "question")["state"], "not_settled")
        self.assertEqual(status_script.apart_test([run(0.74, 0.65, 0.82, 4), run(0.59, 0.49, 0.68, 30)], "question")["state"], "not_settled")
        self.assertEqual(status_script.apart_test([run(0.5, 0.49, 0.51, 4), run(0.51, 0.5, 0.52, 30)], "question")["state"], "met")

    def test_our_own_runs_alone_never_say_that_the_strongest_models_leave_room(self):
        ours = [run(0.6, 0.5, 0.7, 4)]
        maker = {"model": "M", "score": 91.0, "source": {"kind": "model_card", "card": "a/b", "row": "r", "score": 91.0}}
        self.assertEqual(status_script.room_fact(ours, [], "question")["state"], "not_measured")
        self.assertEqual(status_script.room_fact(ours, [maker], "question")["state"], "no")
        self.assertEqual(status_script.room_fact(ours, [{**maker, "score": 90.0}], "question")["state"], "yes")

    def test_the_lowest_and_highest_of_several_need_a_wider_gap(self):
        low, high = run(0.3, 0.2, 0.41, 1.7, "a"), run(0.47, 0.355, 0.58, 4, "b")
        self.assertEqual(status_script.bottom_fact([low, high], 0.0, "guessing", "question")["state"], "yes")
        between = [run(0.4, 0.3, 0.5, 3, name) for name in "cdef"]
        self.assertEqual(status_script.bottom_fact([low, high] + between, 0.0, "guessing", "question")["state"], "not_settled")

    def test_a_benchmark_that_few_cards_name_is_not_called_uncited(self):
        count = {"releases": 112, "counted_on": "24 Dec 2026"}
        for number, state in ((0, "no"), (1, "rarely"), (3, "yes")):
            self.assertEqual(status_script.cited_fact(count, {"all": number, "small": 0, "medium": 0, "large": number}, "X", {})["state"], state)


if __name__ == "__main__":
    unittest.main()
