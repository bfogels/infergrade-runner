"""Reply budget: how much of a model's score on a benchmark depends on how many tokens a reply may take.

No model, server or harness runs here. Reports are written by the test in the lane's shape, complete enough for the lane's own
checks to take them, and `run` is tried with the lane's `run` and `rescore` replaced by stand-ins, as the tests of setup effects do.

The stand-in model is one that repeats itself: every question has one reply of a fixed length and a fixed grade. Under a limit
below that length the reply is cut off while thinking and is wrong; under any other it is the same reply. A test that wants
another draw says so for single questions.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import io
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import capability_index as index  # noqa: E402
import reply_budget as budget  # noqa: E402
from infergrade import paired_difference as paired  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402


# The ladder is the index's own reply limit with half and double of it, and these tests name its rungs in tokens. They keep to the
# definition they were written with, candidate.5, where GPQA Diamond has one fixed limit of 16,384: a definition file is never edited,
# and none of the arithmetic here depends on which one is current. Under candidate.6 the same rule gives 4,096, 8,192 and 16,384.
def setUpModule():
    index.use(index.definition.load("capability-index-v1.0-candidate.5"))


def tearDownModule():
    index.use(index.definition.load())

GPQA, MRCR = "gpqa-diamond-50-v1", "mrcr-8needle-32k-24-v1"
STARTS = itertools.count(1_700_000_000)
CARD = "https://huggingface.co/org/model/blob/" + "a" * 40 + "/README.md"
SAMPLER = {"settings": {"temperature": 1.0, "top_p": 0.95}, "source": CARD}
# Fifty questions. 0 to 23 end within 1,000 to 6,750 tokens, 24 to 33 within 9,000 to 13,500, 34 to 44 within 17,000 to 27,000,
# and 45 to 49 never end. Right when they end: all of the first 34 but three, and 34 to 39.
LENGTHS = [1000 + 250 * n for n in range(24)] + [9000 + 500 * n for n in range(10)] + [17000 + 1000 * n for n in range(11)] + [10 ** 6] * 5
RIGHT = set(range(40)) - {5, 24, 30}


def seal(folder):
    """What the lane's `rescore` would write for the report as it is now."""
    made = lane._load(folder / "report.json")
    benchmark = lane.load_panel(made["identity"]["panel_id"])["benchmark"]
    scorer = lane.load_pins()["scorers"].get(benchmark, {})
    official = "run_eval.py" in scorer.get("files", {})
    metrics = {}
    for name in lane.METRICS[benchmark]:
        scores = [item["scores"][name] for item in made["items"]]
        total = math.fsum(scores) / len(scores) if name in lane._CONTINUOUS else int(sum(scores))
        metrics[name] = {"run": total, "harness_regrade_mismatches": [], **({"authors_scorer": total, "authors_scorer_mismatches": []} if official else {})}
    (folder / "rescore.json").write_text(json.dumps({
        "rescore_version": lane.RESCORE_VERSION, "model_server_used": False, "authors_scorer_commit": scorer["commit"] if official else None,
        "identity_sha256": made["identity_sha256"], "report_sha256": lane._digest(made), "items": len(made["items"]), "harness_regrade_identical": True,
        "authors_scorer_identical": True if official else None, "metrics": metrics}))


def finished(folder, panel, limit, lengths=LENGTHS, right=RIGHT, label="m-q4_k_m", sha="a" * 64, seed=1, slots=1, context=None, other=None, cut_but_right=(),
             points=None, sealed=True, harness="0" * 64, **report):
    """A finished and regraded run of the stand-in model under one reply limit.

    `other` gives single questions another reply at this limit: {question: (its length, whether it is right)}. `cut_but_right`
    names cut-off replies that the harness grades right all the same. `points` are scores from 0 to 1 in place of right or wrong.
    """
    pinned = lane.load_panel(panel)
    metrics, rows = lane.METRICS[pinned["benchmark"]], []
    for n, item in enumerate(pinned["item_ids"]):
        length, good = (other or {}).get(n, (lengths[n], n in right))
        cut = length > limit
        value = (points[n] if points else float(good)) if not cut else float(n in cut_but_right)
        text = "" if cut else "answer %d%s" % (n, " drawn again at %d" % limit if n in (other or {}) else "")
        content = [{"type": "reasoning", "reasoning": "t" * (3 * min(length, limit))}, {"type": "text", "text": text}]
        rows.append(lane._item(item, content, "max_tokens" if cut else "stop", 100, limit if cut else length, 1.5, None, dict.fromkeys(metrics, value), metrics, limit))
    context = context or index.context_for(limit, pinned)
    known = {"panel_id": panel, "panel_sha256": lane._digest(pinned), "protocol": "reference_v1", "sampler": SAMPLER, "port": 8123,
             "limits": {"output_tokens_per_item": limit, "total_output_tokens": min(50_000_000, (len(rows) + 8) * limit), "wall_seconds": 43200, "request_timeout_seconds": 3600},
             "model": {"label": label, "sha256": sha}, "harness": {"name": pinned["harness"], "lock_sha256": harness}, "runner": {"version": "test", "lane_sha256": "1" * 64},
             "server": {"mode": "managed", "context_tokens": context, "gpu_layers": 99}, **({"concurrency": slots} if slots > 1 else {})}
    known["generation"] = lane.generation_config({**known, "seed": seed})
    seen = {"build": "b13368", "chat_template_sha256": "t" * 64, "context_tokens_per_slot": context, "slots": slots, "gpu_layers_offloaded": 9, "gpu_layers_total": 9}
    made = {"report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": known, "items": rows,
            "summary": lane.summarize(rows, metrics), "thinking": {"requested": "on", "verdict": "thinking_observed"}, "identity_sha256": lane._digest(known), "reported_server": seen,
            "attempts": [{"started_unix": next(STARTS), "wall_seconds": 600.0, "outcome": "finished", "asked": True}], **report}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(made))
    if sealed:
        seal(folder)
    return made


class Made(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def rungs(self, *limits, panel=GPQA, **change):
        """One run folder for each reply limit. `change` is {limit: what is other in that run}."""
        folders = {}
        for limit in limits:
            folders[limit] = self.work / panel / str(limit)
            finished(folders[limit], panel, limit, **change.get("at_%d" % limit, {}), **{key: value for key, value in change.items() if not key.startswith("at_")})
        return {panel: folders}

    def one(self, *limits, **change):
        return budget.build_report(self.rungs(*limits, **change))["benchmarks"][0]


class LadderTests(Made):
    def test_every_rung_is_read_as_the_index_run_reads_it(self):
        found = budget.build_report(self.rungs(8192, 16384, 32768))
        self.assertEqual((found["version"], found["publishable"], found["protocols"], found["seeds"], found["at_once"], found["model"]),
                         (budget.VERSION, False, ["reference_v1"], [1], [1], {"label": "m-q4_k_m", "sha256": "a" * 64}))
        one = found["benchmarks"][0]
        self.assertEqual((one["name"], one["questions"], one["index_reply_limit"], one["counted_in_the_index"], one["floor"]), ("GPQA Diamond", 50, 16384, True, 0.25))
        low, middle, high = one["rungs"]
        # At 16,384: questions 34 to 49 run out, 16 of 50. Of the 34 that end, 31 are right: 62%.
        self.assertEqual((middle["limit"], middle["state"], middle["score"], middle["passed"], middle["ran_out"], middle["ran_out_while_thinking"]), (16384, "measured", 0.62, 31, 16, 16))
        self.assertEqual((middle["reached_an_answer"], middle["reached_and_scored"], round(middle["score_among_reached"], 4)), (34, 31.0, round(31 / 34, 4)))
        for end, wilson in zip(middle["interval"], index.wilson(31, 50)):  # the lane's own interval, which the index run takes
            self.assertAlmostEqual(end, wilson, places=6)
        # Its replies in order of length: 34 that ended, then 16 at the limit. The index's median is the 26th of them, the 90th percentile the 45th.
        self.assertEqual((middle["tokens"]["median"], middle["tokens"]["p90"], middle["tokens"]["longest"]), (9500, 16384, 16384))
        self.assertEqual(middle["tokens"]["total"], sum(min(length, 16384) for length in LENGTHS))
        self.assertEqual((middle["thinking"]["characters_median"], middle["thinking"]["replies_with_thinking"], middle["context_tokens"], middle["at_once"]), (3 * 9500, 50, 24576, 1))
        self.assertEqual(middle["seconds"], {"wall": 600.0, "per_question": 12.0, "generation": 75.0})
        # At 8,192 the ten replies of 9,000 to 13,500 tokens run out too, eight of them right ones: 23 of 50. At 32,768 six more are right: 37 of 50.
        self.assertEqual([(rung["score"], rung["ran_out"], rung["reached_an_answer"], rung["context_tokens"]) for rung in (low, high)], [(0.46, 26, 24, 16384), (0.74, 5, 45, 40960)])

    def test_a_smaller_limit_is_derived_from_token_counts_as_the_index_report_does(self):
        folders = self.rungs(8192, 16384)
        one = budget.build_report(folders)["benchmarks"][0]
        # Below the lowest rung, from its own replies: one right reply ended within 1,024 tokens, five within 2,048, twelve of thirteen within 4,096.
        self.assertEqual(one["derived_from"], 8192)
        self.assertEqual([(point["limit"], point["points"], point["share"], point["reached_an_answer"], point["ran_out"]) for point in one["derived"]],
                         [(1024, 1.0, 0.02, 1, 49), (2048, 5.0, 0.1, 5, 45), (4096, 12.0, 0.24, 13, 37)])
        self.assertEqual(one["derived"][2]["interval"], index.wilson(12, 50))
        # The same figures as the index report's own table for that run, step by step, and one more at the limit of the rung below.
        for rung in one["rungs"]:
            same = index.component_result("gpqa_diamond", GPQA, folders[GPQA][rung["limit"]], {})["passed_within"]
            mine = {str(point["limit"]): point["points"] for point in rung["derived"]}
            self.assertEqual({step: points for step, points in same.items() if int(step) < rung["limit"]}, {step: points for step, points in mine.items() if int(step) in index.LIMIT_STEPS})
        self.assertEqual([point["limit"] for point in one["rungs"][1]["derived"]], [1024, 2048, 4096, 8192])

    def test_neighbouring_rungs_are_paired_question_by_question(self):
        one = self.one(8192, 16384, 32768)
        first, second = one["pairs"]
        # 16,384 to 32,768: six of the sixteen replies that had run out are right now, none is lost. +12 points, and Tango's interval from those counts.
        self.assertEqual((second["from"], second["to"], second["state"], second["questions"], second["gained"], second["lost"]), (16384, 32768, "compared", 50, 6, 0))
        self.assertAlmostEqual(second["difference_points"], 12.0)
        self.assertEqual(second["interval_points"], [100 * end for end in paired.score_interval(6, 0, 50)])
        self.assertEqual(([round(end, 1) for end in second["interval_points"]], second["level"], second["change"]), ([4.0, 23.8], 0.95, "gain"))
        self.assertTrue(second["exact_check"]["confirms"])
        self.assertLessEqual(second["exact_check"]["p_value"], 0.025)
        self.assertEqual(second["flipped"], {"gained": [lane.load_panel(GPQA)["item_ids"][n] for n in range(34, 40)], "lost": []})
        self.assertEqual(second["ran_out_at_the_smaller_limit"], {"questions": 16, "ended_at_the_larger": 11, "gained": 6, "lost": 0, "cannot_be_the_same_reply": 0})
        self.assertEqual(second["ended_at_the_smaller_limit"], {"questions": 34, "same_reply": 34, "another_reply": 0, "gained": 0, "lost": 0})
        self.assertIs(second["replies_repeat"], True)
        # Derived against measured: the 32,768 run says 16,384 would have scored 31 of 50, and the 16,384 run did.
        self.assertEqual(second["derived_check"], {"limit": 16384, "from": 32768, "derived_points": 31.0, "derived_share": 0.62, "measured_points": 31.0, "measured_share": 0.62,
                                                   "questions_that_differ": 0, "cut_off_and_scored_all_the_same": 0, "another_reply": 0, "matches": True})
        self.assertEqual(second["words"], [
            "From 16,384 to 32,768 tokens: +12.0 points (95% interval +4.0 to +23.8) on the same 50 questions.",
            "Of the 16 replies that had run out at 16,384, 11 ended at 32,768, and 6 became right.",
            "Of the 34 that had ended, all 34 are the same reply at 32,768 (same text, same length, same thinking).",
            "Every reply that could be checked is the same under the larger limit, so the difference comes from the replies that had run out.",
            "Derived against measured at 16,384: the run at 32,768 says 62.0%, the run at 16,384 scored 62.0%. They agree on every question."])
        self.assertEqual((first["gained"], first["lost"], round(first["difference_points"], 6), first["ran_out_at_the_smaller_limit"]["ended_at_the_larger"]), (8, 0, 16.0, 10))

    def test_the_conclusion_says_what_was_measured_what_was_derived_and_recommends_nothing(self):
        found = budget.build_report(self.rungs(16384, 32768))
        one = found["benchmarks"][0]
        self.assertEqual(one["conclusion"],
                         "At 16,384 tokens 16 of 50 replies ran out and the score was 62.0%. At 32,768 tokens 5 ran out, and the score rose to 74.0% "
                         "(difference +12.0 points, 95% interval +4.0 to +23.8 on the same 50 questions). More budget than 32,768 tokens was not measured. "
                         "Below 16,384 tokens nothing was measured. By the token counts of that run, a limit of 8,192 would have scored 46.0%, 4,096 would have scored 24.0%, "
                         "2,048 would have scored 10.0%, 1,024 would have scored 2.0% (derived, not measured).")
        self.assertTrue(one["about_derived"].startswith("Checked on these rungs: 34 of the 34 replies that had ended under a smaller limit are the same reply under the next larger one"))
        self.assertIn("it is checked, not proven: llama-server does not log the seed", one["about_derived"])
        text = budget.text_report(found)
        # One sentence first: "helped" is said because the smallest limit against the largest is told apart from no change, by every test.
        self.assertEqual(one["headline"], "More room helped: 62% at 16K, 74% at 32K; 5 of 50 still ran out.")
        self.assertEqual((one["smallest_to_largest"]["gained"], one["smallest_to_largest"]["lost"], one["smallest_to_largest"]["change"]), (6, 0, "gain"))
        for needed in ("RESULT   More room helped: 62% at 16K, 74% at 32K; 5 of 50 still ran out.\n           At 16,384 tokens 16 of 50 replies ran out and the score was 62.0%.", "derived from 16,384", "31 of 34", "Ran out at 16,384: 16 of 16 while still thinking",
                       "It is biased by which questions got answered", "not a recommendation of a reply limit", "No model was asked at that limit",
                       "Higher at the larger limit: %s" % ", ".join(lane.load_panel(GPQA)["item_ids"][34:40])):
            self.assertIn(needed, text)
        for word in ("recommend a", "best limit", "should use", "right budget"):
            self.assertNotIn(word, text)
        json.dumps(found)  # plain JSON, and nothing of the reports is left in it
        self.assertNotIn("_rows", json.dumps(found))

    def test_one_rung_alone_gives_the_derived_part_and_says_what_it_cannot(self):
        one = self.one(16384)
        self.assertEqual((len(one["rungs"]), one["pairs"], [point["limit"] for point in one["derived"]]), (1, [], [1024, 2048, 4096, 8192]))
        self.assertIn("No other limit was measured, so what more budget gains is not known.", one["conclusion"])
        self.assertTrue(one["about_derived"].startswith("No two rungs here could be set side by side"))

    def test_no_difference_and_a_small_one_are_not_told_apart_from_no_change(self):
        # Nothing runs out at either limit: no reply changes, and the interval is Tango's for no changed answer.
        short = [1000] * 50
        same = self.one(8192, 16384, lengths=short)
        self.assertIn("At 8,192 tokens none of 50 replies ran out and the score was 74.0%. At 16,384 tokens no reply ran out, and the score stayed at 74.0% (difference +0.0 points, 95% interval -7.1 to +7.1 on the same 50 questions; not told apart from no change).",
                      same["conclusion"])
        self.assertEqual(same["pairs"][0]["words"][1], "No reply had run out at 8,192.")
        # One reply alone ended under the smaller limit: it is the same one, and the report says how little that is.
        thin = self.one(8192, 16384, lengths=[1000] + [9000] * 49)
        self.assertIn("Checked on these rungs: the 1 reply that had ended under a smaller limit is the same reply under the next larger one", thin["about_derived"])
        self.assertTrue(thin["about_derived"].endswith("With 1 reply to check, that rests on little."))
        none = self.one(8192, 16384, lengths=[9000] * 50)
        self.assertIs(none["pairs"][0]["replies_repeat"], None)
        self.assertTrue(none["about_derived"].startswith("On these rungs no reply had ended under a smaller limit, so nothing shows whether a larger limit continues the same replies."))
        # Two replies gained among fifty: +4 points, and the interval reaches below zero.
        two = self.one(8192, 16384, lengths=[1000] * 48 + [9000] * 2, right=set(range(50)))
        self.assertEqual((two["pairs"][0]["gained"], two["pairs"][0]["change"], two["pairs"][0]["exact_check"]), (2, None, None))
        self.assertIn("which is not told apart from no change", two["pairs"][0]["words"][0])


class SignTestTests(Made):
    """A rise that rests on a few questions is said as no more than the strictest of the tests supports."""

    def test_the_exact_sign_test_is_two_sided_and_uses_only_the_questions_that_changed(self):
        self.assertEqual([budget.sign_test(up, down) for up, down in ((4, 0), (0, 4), (5, 0), (6, 0), (3, 1), (0, 0), (2, 2))], [0.125, 0.125, 0.0625, 0.03125, 0.625, 1.0, 1.0])
        self.assertEqual(budget.sign_test(7, 0), 2 / 2 ** 7)

    def test_four_questions_up_and_none_down_is_not_said_as_a_rise(self):
        # From 8,192 to 16,384 ten more replies end. Here four of them are right: 4 up, 0 down, of 50.
        one = self.one(8192, 16384, right=RIGHT - {25, 26, 27, 28})
        found = one["pairs"][0]
        self.assertEqual((found["gained"], found["lost"], found["change"]), (4, 0, "gain"))  # the interval and exact_margin's check both call it a gain, and that is kept as data
        self.assertTrue(found["interval_points"][0] > 0 and found["exact_check"]["confirms"] and found["exact_check"]["p_value"] <= 0.025)
        self.assertEqual(found["sign_test"], {"p_value": 0.125, "needed": 0.05})
        self.assertIsNone(budget.told_apart(found))
        self.assertTrue(found["words"][0].endswith("on the same 50 questions. Not told apart from no change: 4 up and 0 down is p = 0.125 by the sign test. "
                                                   "The interval and the exact check (p = 0.024) alone would call it a rise."), found["words"][0])
        self.assertIn("on the same 50 questions; not told apart from no change)", one["conclusion"])
        self.assertTrue(one["headline"].startswith("No clear effect of more room: "), one["headline"])
        self.assertNotIn("helped", one["headline"] + one["conclusion"])

    def test_a_rise_that_every_test_supports_is_said_plainly(self):
        found = self.one(8192, 16384)["pairs"][0]  # eight up and none down
        self.assertEqual((found["gained"], found["lost"], found["sign_test"]["p_value"], budget.told_apart(found)), (8, 0, 2 / 2 ** 8, "gain"))
        self.assertTrue(found["words"][0].endswith("on the same 50 questions."), found["words"][0])

    def test_one_limit_alone_says_nothing_about_more_room(self):
        one = self.one(16384)
        self.assertEqual((one["headline"], one["smallest_to_largest"]), ("One limit measured: 62% at 16K; 16 of 50 replies ran out.", None))


class AnotherDrawTests(Made):
    def test_a_reply_that_is_not_the_same_at_the_larger_limit_is_seen_and_said(self):
        # At 32,768, question 2 is another reply and wrong now, and question 45, which had run out, ends after 12,000 tokens: shorter than the smaller limit allows.
        one = self.one(16384, 32768, at_32768={"other": {2: (1500, False), 45: (12000, True)}})
        found = one["pairs"][0]
        self.assertEqual(found["ended_at_the_smaller_limit"], {"questions": 34, "same_reply": 33, "another_reply": 1, "gained": 0, "lost": 1})
        self.assertEqual((found["ran_out_at_the_smaller_limit"]["cannot_be_the_same_reply"], found["ran_out_at_the_smaller_limit"]["gained"], found["replies_repeat"]), (1, 7, False))
        self.assertEqual((found["gained"], found["lost"], found["derived_check"]["questions_that_differ"], found["derived_check"]["another_reply"]), (7, 1, 2, 2))
        said = " ".join(found["words"])
        self.assertIn("Of the 34 that had ended, 33 are the same reply at 32,768 (same text, same length, same thinking); 1 changed grade (0 up, 1 down), which more room cannot explain: it is another draw.", said)
        self.assertIn("1 of the replies that had run out is shorter at 32,768 than at 16,384, so it is another reply too.", said)
        self.assertIn("These two runs are in part separate draws", said)
        self.assertIn("They differ on 2 questions: on 2 the reply was not the same reply.", said)
        self.assertIn("these rungs are in part separate draws. A derived point then says what this run's replies would have scored if cut short", one["about_derived"])

    def test_a_cut_off_reply_that_is_graded_right_is_what_a_derived_point_cannot_see(self):
        one = self.one(8192, 16384, at_8192={"cut_but_right": {26}})
        check = one["pairs"][0]["derived_check"]
        self.assertEqual((check["derived_points"], check["measured_points"], check["questions_that_differ"], check["cut_off_and_scored_all_the_same"], check["another_reply"], check["matches"]),
                         (23.0, 24.0, 1, 1, 0, False))
        self.assertIs(one["pairs"][0]["replies_repeat"], True)  # the replies are the same ones; only the grade of a cut-off one differs
        self.assertIn("They differ on 1 question: 1 cut-off reply scored all the same, which token counts cannot show.", one["pairs"][0]["words"][-1])
        self.assertIn("except for cut-off replies that are graded right all the same (1 here)", one["about_derived"])
        self.assertEqual(one["rungs"][0]["ran_out_and_scored"], 1.0)

    def test_several_questions_at_once_are_said_with_the_report(self):
        found = budget.build_report(self.rungs(8192, 16384, slots=4))
        self.assertEqual(found["at_once"], [4])
        self.assertTrue(found["benchmarks"][0]["notes"][0].startswith("Questions were asked several at once (4 at once at every limit). The benchmark runner's guide says that replies are then not reproducible from the seed"))
        self.assertEqual(found["notes"], [])
        self.assertIn("Asked     thinking on, the makers' sampler (reference_v1) · seed 1 · 4 questions at once", budget.text_report(found))


class RefusalTests(Made):
    def test_two_rungs_that_differ_in_more_than_the_limit_are_not_paired(self):
        for label, change, reason in (("another seed", {"seed": 2}, "the runs also differ in: generation"), ("another harness", {"harness": "9" * 64}, "the runs also differ in: harness"),
                                      ("another number at once", {"slots": 2}, None), ("another context than the index sizes", {"context": 65536}, None)):
            with self.subTest(label):
                one = self.one(8192, 16384, at_16384=change)
                if reason is None:  # the context differs between rungs by design, and the number at once decides which replies are drawn, not whether two rungs may be set side by side
                    self.assertEqual((one["pairs"][0]["state"], one["pairs"][0]["at_once"]), ("compared", [1, change.get("slots", 1)]))
                    self.assertEqual("The smaller limit was asked 1 at once and the larger 2, so nothing but the seed ties their replies together." in one["pairs"][0]["words"], "slots" in change)
                    self.assertEqual(one["notes"], ["Questions were asked several at once (2 at once at 16,384 tokens). " + budget.MANY_AT_ONCE.split(". ", 1)[1]] if "slots" in change else [])
                    continue
                self.assertEqual((one["pairs"][0]["state"], one["pairs"][0]["reason"]), ("refused", reason))
                self.assertIn("At 16,384 tokens 16 ran out and the score was 62.0%%. The two runs are not compared question by question: %s." % reason, one["conclusion"])
                self.assertEqual([rung["state"] for rung in one["rungs"]], ["measured", "measured"])
        other_build = self.rungs(8192, 16384)
        report = json.loads((other_build[GPQA][16384] / "report.json").read_text())
        report["reported_server"]["build"] = "b99999"
        (other_build[GPQA][16384] / "report.json").write_text(json.dumps(report))
        seal(other_build[GPQA][16384])
        self.assertEqual(budget.build_report(other_build)["benchmarks"][0]["pairs"][0]["reason"], "the servers reported different values for: build")

    def test_a_ladder_is_one_model_and_one_run_for_each_limit(self):
        folders = self.rungs(8192)
        finished(self.work / "other", GPQA, 16384, sha="b" * 64, label="m-q8_0")
        folders[GPQA][16384] = self.work / "other"
        with self.assertRaisesRegex(budget.BudgetError, r"these runs are of more than one model file \(m-q4_k_m, m-q8_0\)"):
            budget.build_report(folders)
        finished(self.work / "twice", GPQA, 8192)
        with self.assertRaisesRegex(budget.BudgetError, "two runs of gpqa-diamond-50-v1 have a reply limit of 8,192 tokens"):
            budget.given_runs([str(self.work / GPQA), str(self.work / "twice")])

    def test_a_rung_without_a_finished_and_regraded_run_has_no_score_and_the_rest_is_reported(self):
        folders = self.rungs(8192, 16384, 32768)
        (folders[GPQA][16384] / "rescore.json").unlink()
        report = json.loads((folders[GPQA][32768] / "report.json").read_text())
        report["state"] = "incomplete"
        report["summary"].update(graded=17)
        (folders[GPQA][32768] / "report.json").write_text(json.dumps(report))
        folders[GPQA][65536] = self.work / "not-asked"
        one = budget.build_report(folders)["benchmarks"][0]
        self.assertEqual([(rung["limit"], rung["state"]) for rung in one["rungs"]], [(8192, "measured"), (16384, "refused"), (32768, "not_finished"), (65536, "not_run")])
        self.assertEqual(one["pairs"], [])
        self.assertEqual(one["notes"], ["The rung at 16,384 tokens has no score: each folder needs a finished run and its regrade; run `rescore` first.",
                                        "The rung at 32,768 tokens has no score: the run is not finished (17 of 50 answered). The same command continues it.",
                                        "The rung at 65,536 tokens has no score: it was not asked yet."])
        self.assertIn("No other limit was measured", one["conclusion"])

    def test_benchmarks_whose_items_are_many_replies_have_no_ladder(self):
        for panel, words in (("tau2-retail-12-v1", "one conversation of tau2 retail is many replies"), ("scicode-6-v1", "one problem of SciCode is many replies"),
                             ("bfcl-multi-turn-40-v1", "one conversation of BFCL multi-turn is many replies"), ("automation-bench-12-v1", "automation-bench-12-v1 has no ladder: one item of ")):
            with self.subTest(panel), self.assertRaisesRegex(budget.BudgetError, words):
                budget.supported(panel)
        self.assertEqual([budget.supported(panel)[0] for panel in (GPQA, "ifbench-30-v1", "mmlu-pro-28-v1", "bbeh-mini-46-v1", "livecodebench-v6-30-v1", MRCR, "bfcl-single-turn-40-v1")],
                         ["gpqa_diamond", "ifbench", "mmlu_pro", "bbeh_mini", "livecodebench", "mrcr", "bfcl_single"])
        with self.assertRaisesRegex(lane.HarnessError, "unknown panel"):
            budget.supported("no-such-panel")

    def test_the_ladder_is_the_index_limit_with_half_and_double_or_the_one_given(self):
        self.assertEqual([budget.ladder(name, None) for name in ("gpqa_diamond", "mmlu_pro")], [[8192, 16384, 32768], [4096, 8192, 16384]])
        self.assertEqual(budget.ladder("gpqa_diamond", "32768, 8192,8192"), [8192, 32768])
        # Under a definition that escalates a benchmark's limit, the ladder is the lane's own limits for it, each as a run with that one fixed limit.
        index.use(index.definition.load(index.definition.LAST_CANDIDATE))
        try:
            self.assertEqual([budget.ladder(name, None) for name in ("gpqa_diamond", "mrcr", "tau2_retail")], [[8192, 16384, 32768, 65536], [8192, 16384, 32768], [4096, 8192, 16384]])
            self.assertEqual(budget.ladder("gpqa_diamond", "8192,16384"), [8192, 16384])
            index.use(index.definition.load("capability-index-v0.2"))  # one limit of 32,768: half and double of it, as for any fixed one
            self.assertEqual(budget.ladder("gpqa_diamond", None), [16384, 32768, 65536])
        finally:
            index.use(index.definition.load("capability-index-v1.0-candidate.5"))
        for bad in ("", "many", "32", "131072", "8192,x"):
            with self.subTest(bad), self.assertRaisesRegex(budget.BudgetError, "--limits takes reply limits in tokens from 64 to 65,536"):
                budget.ladder("gpqa_diamond", bad)


class ScoreTests(Made):
    """MRCR's score is a similarity from 0 to 1, not right or wrong."""

    POINTS = [0.2 + 0.03 * n for n in range(24)]

    def test_scores_from_0_to_1_are_summed_for_a_derived_point_and_resampled_for_a_difference(self):
        lengths = [3000] * 8 + [10000] * 12 + [10 ** 6] * 4
        one = self.one(8192, 16384, panel=MRCR, lengths=lengths, points=self.POINTS)
        low, high = one["rungs"]
        self.assertEqual((one["continuous"], low["passed"], low["ran_out"], high["ran_out"]), (True, None, 16, 4))
        self.assertAlmostEqual(low["score"], sum(self.POINTS[:8]) / 24)
        self.assertAlmostEqual(high["score"], sum(self.POINTS[:20]) / 24)
        found = one["pairs"][0]
        self.assertEqual((found["gained"], found["lost"], found["interval_from"], found["level"], found["exact_check"]), (12, 0, "resampling whole questions", 0.975, None))
        self.assertAlmostEqual(found["difference_points"], 100 * sum(self.POINTS[8:20]) / 24)
        self.assertLess(found["interval_points"][0], found["difference_points"])
        self.assertIn("(97.5% interval ", found["words"][0])
        self.assertIn("and 12 scored higher", found["words"][1])
        self.assertAlmostEqual(found["derived_check"]["derived_points"], sum(self.POINTS[:8]))
        self.assertTrue(found["derived_check"]["matches"])
        # Too few scores changed for a resampled interval: the difference stands without one, and the report says so.
        few = self.one(8192, 16384, panel=MRCR, lengths=[3000] * 21 + [10000] * 3, points=self.POINTS)["pairs"][0]
        self.assertEqual((few["interval_points"], few["gained"], few["change"]), (None, 3, None))
        self.assertIn("with no interval", few["words"][0])


class PageTests(Made):
    def test_the_page_holds_every_figure_marks_measured_apart_from_derived_and_needs_no_script_or_network(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = budget.main(["report", "--runs", str(self.rungs(8192, 16384, 32768)[GPQA][8192].parent), "--output", str(self.work / "out")])
        self.assertEqual(code, 0, out.getvalue())
        page = (self.work / "out/budget-report.html").read_text()
        saved = json.loads((self.work / "out/budget-report.json").read_text())
        self.assertEqual((saved["version"], [rung["limit"] for rung in saved["benchmarks"][0]["rungs"]]), (budget.VERSION, [8192, 16384, 32768]))
        self.assertEqual((self.work / "out/budget-report.txt").read_text(), budget.text_report(saved))
        for needed in ("Reply budget of m-q4_k_m", "GPQA Diamond", "Score by reply limit",
                       '<p class="result">More room helped: 46% at 8K, 62% at 16K, 74% at 32K; 5 of 50 still ran out.</p>', ">guessing</text>", "[data-theme=dark]", "Replies that ran out, by reply limit",
                       "Measured: a run with that reply limit", "Derived from the run at 8,192 tokens, not asked", "What the next larger run says about this limit",
                       "Measured at 32,768 tokens: 74.0%, 95% interval", "Derived from the run at 8,192 tokens, not asked: a limit of 4,096 would have scored 24.0%",
                       "<td>16,384 → 32,768</td><td>+12.0</td><td>+4.0 to +23.8</td><td>6</td><td>0</td><td>16</td><td>11</td><td>34</td><td>34</td><td>62.0%</td><td>62.0%</td>",
                       "31 of 34 (91.2%)", "It is biased by which questions got answered", "What guessing scores: 25.0%", "prefers-color-scheme:dark", "one question at a time"):
            self.assertIn(needed, page)
        for unwanted in ("<script", "http://", "https://", "<link", "<img"):
            self.assertNotIn(unwanted, page)
        self.assertEqual(page.count("<svg"), page.count("</svg>"))
        # The charts are open. The account of each step, the table of every figure and the setup are closed until asked for.
        for title in ("GPQA Diamond: step by step", "GPQA Diamond: all figures", "GPQA Diamond: read before using a derived point", "Setup", "How to read this"):
            self.assertIn('<details class="card"><summary><h2>%s</h2>' % title, page)
        self.assertNotIn("<details open", page)
        self.assertLess(page.index("<h3>Score by reply limit</h3>"), page.index('<details class="card">'))
        # The questions whose grade changed are in the JSON and the text report by their ids. A page for readers does not print record ids.
        ids = lane.load_panel(GPQA)["item_ids"]
        self.assertTrue(saved["benchmarks"][0]["pairs"][0]["flipped"]["gained"])
        self.assertFalse([name for name in ids if name in page])
        self.assertNotIn(">floor<", page)
        self.assertNotIn("(reference_v1)</p>", page)  # the mode in words where the page begins; its name is in the closed Setup
        self.assertEqual(page.count('<h3>Score by reply limit</h3>'), 1)  # one chart for each benchmark, and the share that ran out in a chart of its own beneath it
        # A measured point is filled and a derived one is hollow: three of each in the score chart, and a ring at both limits that a larger run speaks about.
        score = page.split("<h3>Score by reply limit</h3>")[1].split("<h3>")[0]
        self.assertEqual((score.count('r="5" fill="var(--series)"'), score.count('r="4.5" fill="var(--surface)"'), score.count('r="9" fill="none"')), (3, 3, 2))


class RunTests(unittest.TestCase):
    """The commands from start to report, with the lane, the downloads and the machine replaced. No model runs."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "M-Q4_K_M.gguf").write_bytes(b"weights")
        self.model = self.root / "model.json"
        self.model.write_text(json.dumps({"label": "m-q4_k_m", "path": str(self.root / "M-Q4_K_M.gguf"), "sampler": SAMPLER}))
        self.asked, self.requests, self.interrupt = [], [], None

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            lane.validate_request(request)
            limit = request["limits"]["output_tokens_per_item"]
            self.asked.append((request["panel"], limit, resume))
            self.requests.append(request)
            stopped = self.interrupt == (request["panel"], limit)
            report = finished(folder, request["panel"], limit, label=request["model"]["label"], sha=request["model"]["sha256"], seed=request["seed"],
                              slots=request.get("concurrency", 1), context=request["server"]["context_tokens"], sealed=False, **({"state": "incomplete"} if stopped else {}))
            if stopped:
                report["attempts"][-1]["outcome"] = "interrupted"
                (folder / "report.json").write_text(json.dumps(report))
            (folder / "run.json").write_text(json.dumps({"state": report["state"], "identity": report["identity"], "attempts": [{"asked": True}]}))
            return report

        def lane_rescore(folder, cache, model_code_on_this_machine=False):
            seal(folder)
            return {"harness_regrade_identical": True, "authors_scorer_identical": None}

        for target, name, value in (
                (index, "accelerator", lambda: "metal"), (index, "commit", lambda: "abc"), (index, "prepare", lambda panels, say, cache=None, python=None: {}),
                (index, "machine", lambda kind: {"accelerator": kind, "system": "Darwin", "chip": "stand-in", "gpus": []}), (index, "harness_python_problem", lambda harnesses, python, cache: None),
                (index, "server_files", lambda files, kind, binary, say: {"server": "/s", "server_sha256": "1" * 64, "runtime": "llama"}),
                (index, "wait_until_free", lambda say, shared=False: None), (lane, "run", lane_run), (lane, "rescore", lane_rescore)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, command, *extra, output="ladder"):
        out, err = io.StringIO(), io.StringIO()
        where = ["--output", str(self.root / output), "--files", str(self.root / "files")] if command == "run" else []
        with redirect_stdout(out), redirect_stderr(err):
            code = budget.main([command, "--model", str(self.model), "--panels", GPQA, *where, *extra])
        return code, out.getvalue() + err.getvalue()

    def test_the_plan_names_every_rung_its_context_and_its_tokens_and_starts_nothing(self):
        code, said = self.call("plan")
        self.assertEqual((code, self.asked), (0, []))
        lines = [" ".join(line.split()) for line in said.splitlines()]
        self.assertIn("m-q4_k_m on metal, one question at a time, thinking on, the makers' sampler, seed 1", lines)
        for line in ("GPQA Diamond gpqa-diamond-50-v1 50 8,192 16,384 300,000 409,600", "GPQA Diamond gpqa-diamond-50-v1 50 16,384 24,576 300,000 819,200",
                     "GPQA Diamond gpqa-diamond-50-v1 50 32,768 40,960 300,000 1,638,400", "About 900,000 tokens in all by the guess, and at most 2,867,200: no reply can be longer than its limit."):
            self.assertIn(line, lines)
        self.assertIn("One question at a time, so that a larger limit continues the same replies", said)
        code, said = self.call("plan", "--limits", "4096,8192", "--slots", "4")
        self.assertIn("4 questions at once", said)
        self.assertNotIn("32,768", said)
        with mock.patch.object(index, "sandbox_problem", return_value="no sandbox here"):  # a benchmark that runs the model's programs says where
            code, said = self.call("plan", "--panels", "livecodebench-v6-30-v1")
        self.assertEqual(code, 0, said)
        self.assertIn("LiveCodeBench v6 is graded by running the programs that the model writes, in a sandbox and nowhere else. This machine has none: no sandbox here", said)
        self.assertIn("LiveCodeBench v6 livecodebench-v6-30-v1 30 32,768", " ".join(said.split()))
        self.assertEqual(self.call("plan", "--limits", "12")[0], 2)

    def test_every_rung_is_the_index_runs_own_request_and_only_the_limit_and_its_context_differ(self):
        code, said = self.call("run")
        self.assertEqual(code, 0, said)
        self.assertEqual(self.asked, [(GPQA, limit, False) for limit in (8192, 16384, 32768)])
        for request, limit in zip(self.requests, (8192, 16384, 32768)):  # thinking on, the makers' sampler, the same seed, one question at a time
            self.assertEqual((request["protocol"], request["sampler"], request["seed"], "concurrency" in request), ("reference_v1", SAMPLER, 1, False))
            self.assertEqual(request, index.request_for("gpqa_diamond", GPQA, {"label": "m-q4_k_m", "sampler": SAMPLER}, {
                "model": request["model"]["path"], "model_sha256": request["model"]["sha256"], "server": "/s", "server_sha256": "1" * 64}, "metal", 1, 1, limit, 12.0))
        self.assertEqual([request["server"]["context_tokens"] for request in self.requests], [16384, 24576, 40960])
        # What the harness is handed for two rungs differs in the reply limit and in nothing else: the same seed and sampler go out with every question.
        sent = [lane.generation_config(request) for request in self.requests]
        self.assertEqual([one["max_tokens"] for one in sent], [8192, 16384, 32768])
        self.assertEqual(len({json.dumps({**one, "max_tokens": None}, sort_keys=True) for one in sent}), 1)
        self.assertEqual(sent[0]["seed"], 1)
        for name in ("budget-run.json", "budget-report.json", "budget-report.txt", "budget-report.html"):
            self.assertTrue((self.root / "ladder" / name).is_file(), name)
        saved = json.loads((self.root / "ladder/budget-report.json").read_text())
        self.assertEqual([(rung["limit"], rung["score"]) for rung in saved["benchmarks"][0]["rungs"]], [(8192, 0.46), (16384, 0.62), (32768, 0.74)])
        self.assertEqual((saved["setup"]["seed"], saved["setup"]["slots"], saved["setup"]["commit"]), (1, 1, "abc"))
        self.assertIn("[3 of 3] gpqa-diamond-50-v1, replies of up to 32,768 tokens", said)
        self.assertIn("74.0%, 5 of 50 replies ran out", said)
        self.assertIn("RESULT   More room helped: 46% at 8K, 62% at 16K, 74% at 32K; 5 of 50 still ran out.\n           At 8,192 tokens 26 of 50 replies ran out and the score was 46.0%.", said)
        code, _ = self.call("run")  # nothing is asked again
        self.assertEqual((code, len(self.asked)), (0, 3))
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(budget.main(["report", "--output", str(self.root / "ladder")]), 0)
        self.assertIn("More budget than 32,768 tokens was not measured.", out.getvalue())

    def test_a_stop_ends_the_ladder_with_3_and_the_same_command_continues_it(self):
        self.interrupt = (GPQA, 16384)
        code, said = self.call("run")
        self.assertEqual((code, self.asked), (3, [(GPQA, 8192, False), (GPQA, 16384, False)]))
        self.assertIn("stopped. The same command continues.", said)
        saved = json.loads((self.root / "ladder/budget-report.json").read_text())  # a stopped ladder has a report of what is there
        self.assertEqual([rung["state"] for rung in saved["benchmarks"][0]["rungs"]], ["measured", "not_finished", "not_run"])
        self.interrupt = None
        code, _ = self.call("run")
        self.assertEqual((code, self.asked[2:]), (0, [(GPQA, 16384, True), (GPQA, 32768, False)]))

    def test_a_ladder_can_grow_and_takes_no_other_seed_or_number_at_once(self):
        self.assertEqual(self.call("run", "--limits", "8192,16384")[0], 0)
        code, said = self.call("run", "--limits", "32768")  # a rung more: the two that are there are not asked again
        self.assertEqual((code, self.asked), (0, [(GPQA, 8192, False), (GPQA, 16384, False), (GPQA, 32768, False)]))
        saved = json.loads((self.root / "ladder/budget-run.json").read_text())
        self.assertEqual(saved["setup"]["panels"][GPQA]["limits"], [8192, 16384, 32768])
        self.assertEqual(len(json.loads((self.root / "ladder/budget-report.json").read_text())["benchmarks"][0]["pairs"]), 2)
        for extra, word in ((("--seed", "2"), "seed"), (("--slots", "4"), "slots")):
            code, said = self.call("run", *extra)
            self.assertEqual(code, 2)
            self.assertIn("holds a ladder with another setup (%s)" % word, said)
        self.assertEqual(len(self.asked), 3)
        code, said = self.call("run", "--slots", "4", "--limits", "8192,16384", output="at-once")
        self.assertEqual((code, [request["concurrency"] for request in self.requests[3:]]), (0, [4, 4]))
        self.assertIn("Questions were asked several at once (4 at once at every limit).", said)

    def test_what_cannot_be_asked_is_refused_before_anything_is_fetched(self):
        with mock.patch.object(index, "server_files", side_effect=AssertionError("fetched the server")):
            for extra, word in ((("--panels", "tau2-retail-12-v1"), "has no ladder"), (("--panels", "gpqa-diamond-50-v1,gpqa-diamond-100-v1"), "are the same benchmark"),
                                (("--limits", "100000"), "--limits takes reply limits"), (("--panels", "nowhere-v1"), "unknown panel")):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = budget.main(["run", "--model", str(self.model), "--panels", GPQA, "--output", str(self.root / "no"), *extra])
                self.assertEqual(code, 2)
                self.assertIn("reply budget: ", err.getvalue())
                self.assertIn(word, err.getvalue())
        self.assertEqual((self.asked, (self.root / "no").exists()), ([], False))
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(budget.main(["report", "--output", str(self.root / "nothing-here")]), 2)
        self.assertIn("there is no reply-budget ladder in", err.getvalue())


if __name__ == "__main__":
    unittest.main()
