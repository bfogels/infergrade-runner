"""Setup effects: what another setup of one model loses against a reference setup, on the same questions.

No model, server or harness runs here. Reports are written by the test in the lane's shape, complete enough for the lane's own
comparison to take them, and `run` is tried with the lane's `run` and `rescore` replaced by stand-ins.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import capability_index as index  # noqa: E402
import setup_effects as effects  # noqa: E402
from infergrade import paired_difference as paired  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_kv_cache as kv_cache  # noqa: E402
from infergrade import quant_divergence as divergence  # noqa: E402

MMLU, BFCL, IFBENCH = effects.PANELS
STARTS = itertools.count(1_700_000_000)  # two runs never share a start, or the lane takes them for copies of one run
CARD = "https://huggingface.co/org/model/blob/" + "a" * 40 + "/README.md"


def cache_record(types):
    """What a server logs about a cache of these types: 8,192 cells, 6 layers, 256 values a layer."""
    sizes = {side: round(kv_cache.megabytes(types[side], 8192, 6, 256), 2) for side in "kv"}
    return {"k": types["k"], "v": types["v"], "flash_attention": "enabled", "k_mib": sizes["k"], "v_mib": sizes["v"], "cells": [8192], "layers": [6],
            "rotation_k": None, "rotation_v": None, "graph_splits": "1"}


def seal(folder):
    """What the lane's `rescore` would write for the report as it is now."""
    made = lane._load(folder / "report.json")
    benchmark = lane.load_panel(made["identity"]["panel_id"])["benchmark"]
    scorer = lane.load_pins()["scorers"].get(benchmark, {})
    official = "run_eval.py" in scorer.get("files", {})  # IFBench is also graded by its authors' scorer
    metrics = {}
    for name in lane.METRICS[benchmark]:
        total = int(sum(item["scores"][name] for item in made["items"]))
        metrics[name] = {"run": total, "harness_regrade_mismatches": [], **({"authors_scorer": total, "authors_scorer_mismatches": []} if official else {})}
    (folder / "rescore.json").write_text(json.dumps({
        "rescore_version": lane.RESCORE_VERSION, "model_server_used": False, "authors_scorer_commit": scorer["commit"] if official else None,
        "identity_sha256": made["identity_sha256"], "report_sha256": lane._digest(made), "items": len(made["items"]), "harness_regrade_identical": True,
        "authors_scorer_identical": True if official else None, "metrics": metrics}))


def finished(folder, panel, label="m-q8_0", sha="a" * 64, wrong=(), limit=2048, cut=(), cache=None, identity=(), server=(), sealed=True, **report):
    """A finished and regraded run in which every question is right except `wrong`, and the replies in `cut` ran into the limit."""
    pinned = lane.load_panel(panel)
    metrics = lane.METRICS[pinned["benchmark"]]
    rows = [lane._item(item, "%s-%s" % (sha[:1], n in wrong), "max_tokens" if n in cut else "stop", 100, limit if n in cut else 50, 1.5, None,
                       dict.fromkeys(metrics, float(n not in wrong)), metrics, limit) for n, item in enumerate(pinned["item_ids"])]
    known = {"panel_id": panel, "panel_sha256": lane._digest(pinned), "protocol": "paired_v1", "sampler": None, "port": 8123,
             "limits": {"output_tokens_per_item": limit, "total_output_tokens": 1_000_000, "wall_seconds": 7200, "request_timeout_seconds": 3600},
             "model": {"label": label, "sha256": sha}, "harness": {"name": pinned["harness"], "lock_sha256": "0" * 64}, "runner": {"version": "test", "lane_sha256": "1" * 64},
             "server": {"mode": "managed", "context_tokens": 16384, "gpu_layers": 99, **({kv_cache.FIELD: cache} if cache else {})}, **dict(identity)}
    seed = known.pop("seed", 1)
    known["generation"] = lane.generation_config({**known, "seed": seed})
    seen = {"build": "b13368", "chat_template_sha256": "t" * 64, "context_tokens_per_slot": 16384, "slots": 1, "gpu_layers_offloaded": 9, "gpu_layers_total": 9, **dict(server)}
    attempt = {"started_unix": next(STARTS), "wall_seconds": 60.0, "outcome": "finished", "asked": True}
    made = {"report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": known, "items": rows,
            "summary": lane.summarize(rows, metrics), "thinking": {"requested": lane.THINKING_REQUESTED[lane.PROTOCOLS[known["protocol"]]["thinking"]]}}
    if cache:  # a run that names its cache types also records what the server said about them, and how it was started
        seen[kv_cache.FIELD] = cache_record(cache)
        launch = lane.server_command({"model": {"label": label, "path": "<model>"}, "server": {**known["server"], "binary": "<llama-server>"}}, known["port"], 1)
        made.update({kv_cache.FIELD: kv_cache.section(known["server"], seen), "requested_server": {"arguments": launch}, "model_label": label})
        attempt["server"] = dict(seen)
    made.update(identity_sha256=lane._digest(known), reported_server=seen, attempts=[attempt], **report)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(made))
    if sealed:
        seal(folder)
    return made


def divergence_record(reference, candidate, same_top=81.863, synthetic=True):
    """A record as `quant_divergence compare` writes it."""
    statistics = {"kld_max": 9.0, "kld_p999": 3.0, "kld_p99": 1.1, "kld_p95": 0.53, "kld_p90": 0.36, "kld_median": 0.074, "kld_mean": 0.152489,
                  "kld_mean_uncertainty": 0.004355, "perplexity_candidate": 29.8, "perplexity_candidate_uncertainty": 1.7, "perplexity_reference": 27.5,
                  "perplexity_reference_uncertainty": 1.5, "perplexity_log_ratio": 0.0788, "perplexity_log_ratio_uncertainty": 0.0116,
                  "probability_shift_rms_pct": 8.098, "probability_shift_rms_pct_uncertainty": 0.261, "same_top_token_pct": same_top, "same_top_token_pct_uncertainty": 0.603}
    if reference == candidate:
        statistics.update(dict.fromkeys(("kld_max", "kld_p999", "kld_p99", "kld_p95", "kld_p90", "kld_median", "kld_mean"), 0.0), same_top_token_pct=100.0)
    return {"format": divergence.FORMAT, "synthetic": synthetic, "reference_key": "e" * 64, "reference": {"label": "Q8_0", "sha256": reference, "size_bytes": 4000},
            "reference_logits_sha256": "f" * 64, "corpus": {"sha256": "c" * 64, "size_bytes": 600}, "settings": {"context_tokens": 512, "chunks": 16, "gpu_layers": 99},
            "runtime": {"tool": divergence.TOOL, "binary_sha256": "d" * 64, "build": None}, "candidate": {"label": "file", "sha256": candidate, "size_bytes": 2000},
            "role": "self_control" if reference == candidate else "candidate", "scored_tokens": divergence.scored_tokens(512, 16), "statistics": statistics, "duration_s": 24.0}


class Made(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def setup(self, tag, label="m-q8_0", sha="a" * 64, wrong=None, panels=effects.PANELS, **change):
        """One setup's runs, a folder for each panel. `wrong` names the questions it got wrong, by panel."""
        for panel in panels:
            finished(self.work / tag / panel, panel, label, sha, (wrong or {}).get(panel, ()), **change)
        return self.work / tag

    def report(self, *variants, reference=None, **options):
        return effects.build_report([reference or self.work / "q8"], [[variant] for variant in variants], **options)


# The reference gets the first 80, 30 and 50 questions wrong. Worked out by hand below.
Q8 = {MMLU: range(80), BFCL: range(30), IFBENCH: range(50)}
Q4 = {MMLU: [*range(75), *range(80, 93)], BFCL: range(36), IFBENCH: range(2, 52)}


POOLED_ON = "on MMLU-Pro, BFCL single-turn and IFBench, pooled (420 questions)"
SHOWN_ONLY = ". The capability index shows BFCL single-turn as a diagnostic and never counts it"


class ArithmeticTests(Made):
    def test_every_benchmark_and_the_pool_are_counted_question_by_question(self):
        self.setup("q8", wrong=Q8)
        found = self.report(self.setup("q4", "m-q4_k_m", "b" * 64, Q4))
        self.assertEqual((found["margin"], found["alpha"], found["protocols"], found["publishable"]), (0.03, 0.05, ["paired_v1"], False))
        variant = found["variants"][0]
        rows = {row["name"]: row for row in variant["benchmarks"]}
        # MMLU-Pro, 200 questions: the variant gets 75 to 79 right that the reference missed, and misses 80 to 92. 5 - 13 = -8 of 200 = -4 points.
        self.assertEqual(rows["MMLU-Pro"]["counts"], {"both_right": 107, "both_wrong": 75, "only_reference_right": 13, "only_variant_right": 5})
        self.assertEqual((rows["MMLU-Pro"]["questions"], rows["MMLU-Pro"]["score"], round(rows["MMLU-Pro"]["difference_points"], 6)), (200, {"reference": 0.6, "variant": 0.56}, -4.0))
        # BFCL single-turn, 120: six more wrong, none gained. -6 of 120 = -5 points.
        self.assertEqual(rows["BFCL single-turn"]["counts"], {"both_right": 84, "both_wrong": 30, "only_reference_right": 6, "only_variant_right": 0})
        self.assertAlmostEqual(rows["BFCL single-turn"]["difference_points"], -5.0)
        # IFBench, 100: two gained and two lost. The totals are equal and four answers changed.
        self.assertEqual(rows["IFBench"]["counts"], {"both_right": 48, "both_wrong": 48, "only_reference_right": 2, "only_variant_right": 2})
        self.assertEqual((rows["IFBench"]["difference_points"], rows["IFBench"]["metric"]), (0.0, "prompt_level_loose"))
        for row in rows.values():  # the interval is Tango's, from these counts
            low, high = paired.score_interval(row["counts"]["only_variant_right"], row["counts"]["only_reference_right"], row["questions"])
            self.assertEqual(row["interval_points"], [100 * low, 100 * high])
        # Pooled: 420 questions, 7 gained and 21 lost. -14 of 420 = -3.33 points. Not the mean of -4, -5 and 0, which is -3.
        pool = variant["pooled"]
        self.assertEqual(pool["counts"], {"both_right": 239, "both_wrong": 153, "only_reference_right": 21, "only_variant_right": 7})
        self.assertEqual((pool["questions"], pool["benchmarks"]), (420, ["MMLU-Pro", "BFCL single-turn", "IFBench"]))
        self.assertAlmostEqual(pool["difference_points"], -100 * 14 / 420)
        self.assertEqual(pool["interval_points"], [100 * end for end in paired.score_interval(7, 21, 420)])
        self.assertAlmostEqual(pool["score"]["reference"], 260 / 420)
        self.assertEqual((variant["result"]["kind"], variant["result"]["short"]), ("loss", "loses 3.3 points"))
        # The result names what it rests on, and says which of it the index never counts: a number alone reads as a loss on everything.
        self.assertEqual(variant["result"]["words"], "loses 3.3 points (0.9 to 6.1) %s. Whether that is more than the tolerated 3 points is open%s" % (POOLED_ON, SHOWN_ONLY))
        self.assertEqual({name: row["index_role"] for name, row in rows.items()}, {"MMLU-Pro": "counted", "BFCL single-turn": "diagnostic", "IFBench": "counted"})
        self.assertEqual(rows["BFCL single-turn"]["diagnostic"], False)  # the benchmark runner's own word is about another benchmark, and is kept as it was
        self.assertIn("every question counts once", found["statistics"]["pooled"])
        # 28 of 420 answers differ. For a random draw: 28/420 * ((1.959964 + 0.841621) / loss) ** 2, rounded up.
        more = pool["more_questions"]
        self.assertEqual((more["answers_that_differ"], more["drawn_at_random"]), (28, {"1": 5233, "2": 1309, "5": 210}))
        self.assertEqual(more["fixed_set"], {"1": 9909, "2": 2473, "5": 433})  # a fixed set takes about twice as many
        text = effects.text_report(found)
        self.assertIn("RESULT   Against the reference: loses 3.3 points (0.9 to 6.1) %s." % POOLED_ON, text)
        self.assertIn("all, pooled", text)
        self.assertIn("Not the capability index's weighting.", text)
        self.assertIn("28 of 420 answers differ (6.7%). To tell a loss of 1, 2 or 5 points from none at that rate takes about 5,233 / 1,309 / 210 questions", text)

    def test_a_result_on_one_benchmark_names_it_and_draws_no_pooled_row(self):
        """A pool of one benchmark is that benchmark again. The result says which one and how many questions, and that the index never counts it."""
        self.setup("q8", wrong=Q8, panels=(BFCL,))
        found = self.report(self.setup("q4", "m-q4_k_m", "b" * 64, {BFCL: range(50)}, panels=(BFCL,)))
        variant = found["variants"][0]
        self.assertEqual((variant["pooled"]["benchmarks"], variant["pooled"]["questions"], variant["result"]["short"]), (["BFCL single-turn"], 120, "loses 16.7 points"))
        self.assertTrue(variant["result"]["words"].startswith("loses 16.7 points ("), variant["result"]["words"])
        self.assertIn(") on BFCL single-turn (120 questions). That is more than the tolerated 3 points. The capability index shows BFCL single-turn as a diagnostic "
                      "and never counts it", variant["result"]["words"])
        self.assertNotIn("over 120 questions", variant["result"]["words"])
        page, text = effects.setup_effects_html.page(found), effects.text_report(found)
        self.assertIn('<p class="result">Loses 16.7 points on BFCL single-turn (120 questions, not counted in the index)</p>', page)
        self.assertEqual((page.count("All, pooled"), text.count("all, pooled"), text.count("every question counts once"), page.count("every question counts once")), (0, 0, 0, 0))
        self.assertEqual(page.count('<div class="ci-group"><span>BFCL single-turn</span>'), 1)
        self.assertIn("RESULT   Against the reference: loses 16.7 points (", text)
        self.assertIn("on BFCL single-turn (120 questions).", text)
        self.assertIn("BFCL single-turn a diagnostic in the index, never counted", text)
        self.assertIn("<li>20 of 120 answers differ (16.7%). To tell a loss of 1 / 2 / 5 points from none takes ", page)  # the pool's own figures stay, behind a click

    def test_no_changed_answer_still_leaves_an_interval(self):
        self.setup("q8", wrong=Q8)
        pool = self.report(self.setup("same", "m-q6_k", "b" * 64, Q8))["variants"][0]["pooled"]
        # Tango's interval without a changed answer is z^2 / (n + z^2) each way: 3.8415 / 423.8415 = 0.906 points.
        self.assertEqual((pool["difference_points"], [round(end, 3) for end in pool["interval_points"]]), (0.0, [-0.906, 0.906]))
        self.assertEqual(pool["result"]["words"], "no loss shown: %s the difference is +0.0 points (-0.9 to +0.9), so any loss is smaller than the tolerated 3 points%s" % (POOLED_ON, SHOWN_ONLY))
        self.assertEqual(pool["more_questions"]["share_assumed"], 3 / 420)  # no changed answer still allows about 3 in 420

    def test_cut_off_replies_that_could_decide_it_make_the_pooled_result_depend_on_the_limit(self):
        self.setup("q8", wrong=Q8)
        # The variant's replies to questions 100 to 111 were cut off: 6% of MMLU-Pro and 10% of BFCL, which is not over the lane's 10%, and none of
        # IFBench's 100. All 24 were graded as the reference's. Counted as lost they are 24 losses among 420 questions.
        variant = self.report(self.setup("q4", "m-q4_k_m", "b" * 64, Q8, cut={*range(100, 112)}))["variants"][0]
        pool = variant["pooled"]
        self.assertEqual((pool["benchmarks"], pool["cut_off_in_either"], pool["difference_points"], pool["depends_on_reply_limit"]), (["MMLU-Pro", "BFCL single-turn", "IFBench"], 24, 0.0, True))
        self.assertAlmostEqual(pool["cut_off_check"]["cut_off_counted_as_lost"]["difference_points"], -100 * 24 / 420)
        self.assertEqual(variant["result"]["kind"], "depends_on_reply_limit")
        self.assertIn("depends on the reply limit", variant["result"]["words"])
        # The draft rules ask for more room above 5%, the comparison withholds only above 10%: said, not chosen.
        self.assertTrue(any("12 of 200 replies of the variant were cut off. Above 5% the draft index rules ask for a second run" in note for note in variant["notes"]))


class WordingTests(unittest.TestCase):
    """Each result in plain words, from the lane's statements about gains and losses among 420 questions and a tolerated loss of 3 points."""

    def said(self, gains, losses, questions=420, **options):
        return effects.said(effects.judged(gains, losses, questions, 0.03, 0.05), 0.03, 0.05, **options)

    def test_a_loss_is_said_with_its_size_and_whether_it_is_beyond_what_is_tolerated(self):
        self.assertEqual(self.said(7, 21)["words"], "loses 3.3 points (0.9 to 6.1) over 420 questions. Whether that is more than the tolerated 3 points is open")
        self.assertEqual(self.said(0, 40)["words"], "loses 9.5 points (7.1 to 12.7) over 420 questions. That is more than the tolerated 3 points")
        self.assertEqual(self.said(0, 5)["words"], "loses 1.2 points (0.3 to 2.8) over 420 questions. That is less than the tolerated 3 points")
        self.assertEqual([self.said(*counts)["kind"] for counts in ((7, 21), (0, 40), (0, 5))], ["loss"] * 3)

    def test_no_loss_shown_needs_the_whole_interval_above_the_tolerated_loss(self):
        found = self.said(0, 0)
        self.assertEqual((found["kind"], found["short"]), ("no_loss_shown", "no loss shown"))
        self.assertEqual(found["words"], "no loss shown: over 420 questions the difference is +0.0 points (-0.9 to +0.9), so any loss is smaller than the tolerated 3 points")
        gain = self.said(21, 7)
        self.assertEqual(gain["kind"], "no_loss_shown")
        self.assertEqual(gain["words"], "no loss shown: over 420 questions it scores 3.3 points higher (0.9 to 6.1). An improvement is not a claim until new questions confirm it")

    def test_an_interval_that_reaches_past_the_tolerated_loss_is_not_enough_questions(self):
        found = self.said(5, 9, 350)
        self.assertEqual((found["kind"], found["short"]), ("not_enough", "not enough questions to tell"))
        self.assertEqual(found["words"], "not enough questions to tell: over 350 questions the difference is -1.1 points (-3.6 to +1.1), which leaves a loss of up to 3.6 points open")

    def test_a_weak_run_and_a_result_that_hangs_on_cut_off_replies_get_no_result(self):
        withheld = dict(effects.judged(0, 40, 420, 0.03, 0.05), verdict="withheld", change_detected=None)
        self.assertEqual(effects.in_words(withheld, 0.03, weak=["the variant: 60 of 200 replies were cut off"]),
                         ("withheld", "no result: the variant: 60 of 200 replies were cut off"))
        found = self.said(0, 40, depends=["the reply limit"])
        self.assertEqual((found["kind"], found["short"], found["exact_check"]), ("depends_on_reply_limit", "depends on the reply limit", None))

    def test_the_exact_check_takes_back_what_the_interval_alone_would_say(self):
        # 7 losses among 100 questions: Tango's interval is -13.75 to -3.04, wholly beyond 3 points. The exact p-value for that is 0.044, and 0.025 is needed.
        answer = effects.judged(0, 7, 100, 0.03, 0.05)
        self.assertEqual((answer["verdict"], round(100 * answer["interval"][1], 2)), ("damage_beyond_margin", -3.04))
        found = effects.said(answer, 0.03, 0.05)
        self.assertEqual((found["exact_check"]["verdict"], found["exact_check"]["change"], round(found["exact_check"]["verdict_p_value"], 3)), ("unresolved", "loss", 0.044))
        self.assertEqual(found["words"], "loses 7.0 points (3.0 to 13.7) over 100 questions. Whether that is more than the tolerated 3 points is open. The interval alone would also say "
                                         "that the loss is larger than the tolerated one (p = 0.044, and 0.025 is needed); the exact check does not confirm it")

    def test_the_three_paired_tools_of_the_repository_are_set_side_by_side(self):
        # 4 losses among 420: Tango says a loss, the wider interval of paired_analysis does not, the index's normal approximation does.
        found = effects.other_methods([-1] * 4 + [0] * 416, paired.score_interval(0, 4, 420))
        self.assertEqual([found[name]["says"] for name in ("paired_difference", "paired_analysis", "capability_index_compare")], ["loss", None, "loss"])
        self.assertEqual(([round(end, 2) for end in found["paired_analysis"]["interval_points"]], found["agree"]), ([-1.99, 0.09], False))
        self.assertTrue(effects.other_methods([-1] * 21 + [1] * 7 + [0] * 392, paired.score_interval(7, 21, 420))["agree"])


class RefusalTests(Made):
    def setUp(self):
        super().setUp()
        self.setup("q8", wrong=Q8)

    def reasons(self, **change):
        variant = self.report(self.setup("variant", "m-q4_k_m", "b" * 64, Q4, **change))["variants"][0]
        self.assertEqual((variant["pooled"], variant["benchmarks"], variant["result"]["kind"]), (None, [], "refused"))
        return " | ".join(one["reason"] for one in variant["not_compared"])

    def test_the_lanes_rules_refuse_whatever_else_differs(self):
        for label, change, reason in (
                ("another reply limit", {"limit": 4096}, "the runs also differ in: generation, limits"),
                ("another protocol", {"identity": {"protocol": "reference_v1", "sampler": {"settings": {"temperature": 0.6}, "source": CARD}}}, "the runs also differ in: generation, protocol, sampler"),
                ("another harness", {"identity": {"harness": {"name": "inspect", "lock_sha256": "9" * 64}}}, "the runs also differ in: harness"),
                ("another Runner", {"identity": {"runner": {"version": "other", "lane_sha256": "1" * 64}}}, "the runs also differ in: runner"),
                ("another server build", {"server": {"build": "b99999"}}, "the servers reported different values for: build"),
                ("another chat template", {"server": {"chat_template_sha256": "u" * 64}}, "the servers reported different values for: chat_template_sha256")):
            with self.subTest(label):
                self.assertIn(reason, self.reasons(**change))

    def test_another_seed_is_refused(self):
        drawn = {"protocol": "reference_v1", "sampler": {"settings": {"temperature": 0.6}, "source": CARD}}
        self.setup("drawn", wrong=Q8, panels=[MMLU], identity={**drawn, "seed": 1})
        variant = self.report(self.setup("variant", "m-q4_k_m", "b" * 64, Q4, panels=[MMLU], identity={**drawn, "seed": 2}), reference=self.work / "drawn")["variants"][0]
        self.assertIn("runs are paired by seed, but the comparator used [1] and the candidate [2]", variant["not_compared"][0]["reason"])

    def test_other_panels_are_named_and_never_paired(self):
        variant = self.report(self.setup("variant", "m-q4_k_m", "b" * 64, Q4, panels=["mmlu-pro-28-v1", BFCL]))["variants"][0]
        self.assertEqual([row["panel"] for row in variant["benchmarks"]], [BFCL])
        self.assertEqual({one["panel"]: one["reason"] for one in variant["not_compared"]},
                         {MMLU: "only the reference ran it", IFBENCH: "only the reference ran it", "mmlu-pro-28-v1": "only the variant ran it"})
        self.assertEqual(variant["pooled"]["questions"], 120)
        alone = self.report(self.setup("elsewhere", "m-q3_k_m", "c" * 64, panels=["mmlu-pro-28-v1"]))
        self.assertEqual(alone["variants"][0]["result"]["kind"], "refused")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(effects.main(["report", "--reference", str(self.work / "q8"), "--variant", str(self.work / "elsewhere")]), 2)
        self.assertIn("mmlu-pro-28-v1, only the variant ran it", out.getvalue())

    def test_a_variant_that_is_not_the_same_model_is_refused(self):
        other = self.report(self.setup("other", "other-q4_k_m", "b" * 64, Q4))["variants"][0]
        self.assertEqual((other["refused"], other["benchmarks"], other["result"]["kind"]),
                         ("it is not the same model: its label names other, and the reference's names m", [], "refused"))
        unnamed = self.report(self.setup("unnamed", "m-small", "c" * 64, Q4))["variants"][0]
        self.assertIn("nothing shows that it is the same model: the label m-small names no quantization that Runner knows", unnamed["refused"])
        self.assertIn("not compared: nothing shows that it is the same model", effects.text_report(self.report(self.work / "unnamed")))
        # The quantization is found as quant_identity writes it, however the label spells it. What is left is the model.
        self.assertEqual([effects.model_named(label) for label in ("spark-x2.6-4b-q8_0", "Spark-X2.6-4B-Q4KM", "model.Q_4_K_M", "model-bf16", "model-f16")],
                         [("spark_x2_6_4b", "q8_0"), ("spark_x2_6_4b", "q4_k_m"), ("model", "q4_k_m"), ("model", "bf16"), ("model_f16", None)])

    def test_too_many_cut_off_replies_withhold_the_result_and_stay_out_of_the_pool(self):
        # Questions 90 to 119 of each panel: 15% of MMLU-Pro and 25% of BFCL, over the lane's 10%, and 10 of IFBench's 100, which is not over it.
        variant = self.report(self.setup("cut", "m-q4_k_m", "b" * 64, Q4, cut=set(range(90, 120))))["variants"][0]
        rows = {row["name"]: row for row in variant["benchmarks"]}
        self.assertEqual({name: row["state"] for name, row in rows.items()}, {"MMLU-Pro": "withheld", "BFCL single-turn": "withheld", "IFBench": "compared"})
        # Withheld because the three ways of counting them do not agree, and the result says what each of them says.
        self.assertEqual(rows["BFCL single-turn"]["result"]["words"], "no result: the variant: 30 of 120 replies were cut off; the answer changes with how they are counted: "
                         "as graded, loses 5.0 points; counted as lost, loses 30.0 points; counted as won, no loss shown")
        self.assertEqual([round(rows["BFCL single-turn"]["cut_off_check"][way]["difference_points"], 1) for way in effects.WAYS], [-5.0, -30.0, 20.0])
        self.assertEqual((rows["BFCL single-turn"]["beside_the_result"], rows["IFBench"]["caveats"]), ([], []), "a benchmark without a result has nothing beside it")
        self.assertEqual((variant["pooled"]["questions"], variant["pooled"]["benchmarks"]), (100, ["IFBench"]))
        self.assertTrue(any(note.startswith("Not pooled: MMLU-Pro, BFCL single-turn.") for note in variant["notes"]))
        self.assertIn("BFCL single-turn no result: the variant: 30 of 120 replies were cut off; the answer changes", " ".join(effects.text_report(self.report(self.work / "cut")).split()))
        everywhere = self.report(self.setup("all-cut", "m-q3_k_m", "c" * 64, Q4, cut=set(range(100))))["variants"][0]
        self.assertEqual((everywhere["pooled"], everywhere["result"]["kind"]), (None, "withheld"))
        self.assertIn("100 of 200 replies were cut off", everywhere["result"]["words"])

    def test_many_cut_off_replies_that_cannot_change_the_answer_leave_the_result_standing_with_a_caveat(self):
        # The variant's first 25 replies of each panel were cut off: 12.5% of MMLU-Pro, 21% of BFCL and 25% of IFBench, all over the lane's 10%. It gets
        # so much wrong that counting all 25 as won still leaves a loss beyond the tolerated one, so every benchmark keeps its result and is pooled.
        bad = {MMLU: range(150), BFCL: range(100), IFBENCH: range(100)}
        result = self.report(self.setup("cut", "m-q2_k", "b" * 64, bad, cut=set(range(25))))
        variant = result["variants"][0]
        rows = {row["name"]: row for row in variant["benchmarks"]}
        self.assertEqual({name: (row["state"], row["result"]["kind"], row["depends_on_reply_limit"]) for name, row in rows.items()},
                         dict.fromkeys(("MMLU-Pro", "BFCL single-turn", "IFBench"), ("compared", "loss", False)))
        self.assertEqual(rows["MMLU-Pro"]["caveats"], [{"side": "variant", "caveat": "replies_cut_off", "items": 25, "of": 200, "words": "25 of 200 replies were cut off"}])
        self.assertEqual(rows["MMLU-Pro"]["beside_the_result"], [
            "beside the result, the variant: 25 of 200 replies were cut off",
            "counted as graded, with every cut-off reply counted as lost, and with every one counted as won, the answer is the same"])
        self.assertEqual({rows["MMLU-Pro"]["cut_off_check"][way]["verdict"] for way in effects.WAYS}, {"damage_beyond_margin"})
        self.assertEqual((variant["pooled"]["benchmarks"], variant["pooled"]["questions"], variant["result"]["kind"]), (["MMLU-Pro", "BFCL single-turn", "IFBench"], 420, "loss"))
        text = " ".join(effects.text_report(result).split())
        self.assertIn("MMLU-Pro beside the result, the variant: 25 of 200 replies were cut off", text)
        self.assertIn("Above 5% the draft index rules ask for a second run with twice the reply limit.", text)
        self.assertIn("MMLU-Pro, beside the result, the variant: 25 of 200 replies were cut off", effects.setup_effects_html.page(result))

    def test_unfinished_runs_are_not_compared_and_a_run_without_a_regrade_is_with_a_caveat(self):
        folder = self.setup("variant", "m-q4_k_m", "b" * 64, Q4)
        (folder / MMLU / "rescore.json").unlink()
        report = json.loads((folder / BFCL / "report.json").read_text())
        report["state"] = "incomplete"
        report["summary"].update(graded=17)
        (folder / BFCL / "report.json").write_text(json.dumps(report))
        result = self.report(folder)
        variant = result["variants"][0]
        self.assertEqual({one["panel"]: one["reason"] for one in variant["not_compared"]}, {BFCL: "the variant's run is not finished (17 of 120 answered)"})
        self.assertEqual(variant["pooled"]["benchmarks"], ["MMLU-Pro", "IFBench"], "a regrade that has not run takes nothing out of the pool")
        rows = {row["name"]: row for row in variant["benchmarks"]}
        self.assertEqual(rows["MMLU-Pro"]["caveats"], [{"side": "variant", "caveat": "regrade_missing", "words": "the offline regrade has not run, so its grades rest on the run's own grading alone"}])
        self.assertIn("MMLU-Pro beside the result, the variant: the offline regrade has not run", " ".join(effects.text_report(result).split()))
        # A regrade that could not be done is a caveat with its reason. One that found the report to contradict its saved files is still refused.
        made = lane._load(folder / MMLU / "report.json")
        note = {"rescore_version": lane.RESCORE_VERSION, "identity_sha256": made["identity_sha256"], "report_sha256": lane._digest(made)}
        (folder / MMLU / lane.REGRADE_FAILED).write_text(json.dumps({**note, "kind": lane.REGRADE_NOT_RUN, "reason": "the harness could not regrade the saved replies: it was not done within 900 seconds, and was stopped"}))
        told = {row["name"]: row for row in self.report(folder)["variants"][0]["benchmarks"]}["MMLU-Pro"]["caveats"]
        self.assertEqual((told[0]["caveat"], "it was not done within 900 seconds" in told[0]["words"]), ("regrade_could_not_run", True))
        (folder / MMLU / lane.REGRADE_FAILED).write_text(json.dumps({**note, "kind": lane.REGRADE_CONTRADICTED, "reason": "saved log changed since the run: x"}))
        variant = self.report(folder)["variants"][0]
        self.assertEqual({one["panel"]: one["reason"] for one in variant["not_compared"]}[MMLU], "a run's regrade found that its report contradicts its saved files: saved log changed since the run: x")
        # And so is a regrade that gave other grades.
        (folder / MMLU / lane.REGRADE_FAILED).unlink()
        seal(folder / MMLU)
        again = lane._load(folder / MMLU / "rescore.json")
        (folder / MMLU / "rescore.json").write_text(json.dumps({**again, "harness_regrade_identical": False}))
        self.assertEqual({one["panel"]: one["reason"] for one in self.report(folder)["variants"][0]["not_compared"]}[MMLU], "a run's regrade is missing or disagrees with it")

    def test_a_run_that_asked_everything_and_has_no_score_says_why(self):
        folder = self.setup("variant", "m-q4_k_m", "b" * 64, Q4)
        report = json.loads((folder / IFBENCH / "report.json").read_text())
        for item in report["items"]:  # the grader could not grade one reply
            item.update(status="ungraded", scores=None)
        summary = lane.summarize(report["items"], lane.METRICS["ifbench"])
        self.assertIsNone(summary["scores"])
        # As the lane writes it now, with the reason in words.
        report.update(state="incomplete", summary=summary, no_score=lane.no_score(summary, lane.TOO_MANY_WITHOUT_A_GRADE))
        report["attempts"][-1]["outcome"] = lane.TOO_MANY_WITHOUT_A_GRADE
        (folder / IFBENCH / "report.json").write_text(json.dumps(report))
        reason = {one["panel"]: one["reason"] for one in self.report(folder)["variants"][0]["not_compared"]}[IFBENCH]
        self.assertEqual(reason, "the variant's run has no score: 100 of 100 items have no grade (100 whose reply the harness gave no grade), and a score can stand beside at most 5 here. "
                                 "Nothing was scored: this is not a score of 0%")
        # As a report from before the lane named this ending has it: finished, incomplete, and no word of why.
        del report["no_score"], report["summary"]["without_a_grade"]
        report["attempts"][-1]["outcome"] = "finished"
        (folder / IFBENCH / "report.json").write_text(json.dumps(report))
        reason = {one["panel"]: one["reason"] for one in self.report(folder)["variants"][0]["not_compared"]}[IFBENCH]
        self.assertEqual(reason, "the variant's run has no score: everything was asked, and 100 of 100 items have no grade")

    def test_a_folder_has_to_hold_one_setup_with_one_run_of_each_panel(self):
        mixed = self.setup("mixed", "m-q4_k_m", "b" * 64, panels=[MMLU])
        finished(mixed / BFCL, BFCL, "m-q2_k", "c" * 64)
        with self.assertRaisesRegex(effects.EffectsError, r"a variant holds runs of more than one setup \(m-q2_k, m-q4_k_m\)"):
            self.report(mixed)
        twice = self.setup("twice", "m-q4_k_m", "b" * 64, panels=[MMLU])
        finished(twice / "again", MMLU, "m-q4_k_m", "b" * 64)
        with self.assertRaisesRegex(effects.EffectsError, "a variant has two runs of mmlu-pro-compare-200-v1"):
            self.report(twice)
        with self.assertRaisesRegex(effects.EffectsError, "holds no run of the public benchmark lane"):
            self.report(self.work)
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(effects.main(["report", "--reference", str(self.work / "q8"), "--variant", str(self.work / "nowhere")]), 2)
        self.assertIn("setup effects: there is no folder", err.getvalue())


class LadderTests(Made):
    def setUp(self):
        super().setUp()
        self.setup("q8", wrong=Q8)

    def test_a_ladder_names_its_control_and_what_a_split_error_rate_would_change(self):
        # Q6 answers as the reference. Q5 loses 6 questions of MMLU-Pro: 420 questions, -1.43 points, -3.08 to -0.51, a loss at 95%.
        steady, weaker = self.setup("q6", "m-q6_k", "b" * 64, Q8), self.setup("q5", "m-q5_k_m", "c" * 64, {**Q8, MMLU: range(86)})
        alone = self.report(steady)
        self.assertEqual(alone["variants"][0]["result"]["kind"], "no_loss_shown")
        self.assertTrue(alone["notes"][0].startswith("No variant here shows a loss. The draft index rules count \"no loss\" only beside a control"))
        both = self.report(steady, weaker)
        self.assertEqual([one["result"]["kind"] for one in both["variants"]], ["no_loss_shown", "loss"])
        self.assertFalse(any("control" in note for note in both["notes"]))  # the weaker file is the control
        self.assertIn("Split over 2 variants, as the draft index rules ask, each would be 97.5%", both["notes"][0])
        split = both["variants"][1]["pooled"]["with_error_rate_split"]
        self.assertEqual((split["alpha"], split["variants"], split["kind"]), (0.025, 2, "loss"))
        self.assertNotIn("_changes", both["variants"][1]["pooled"])
        json.dumps(both)  # plain JSON

    def test_the_same_file_with_another_kv_cache_is_a_variant_and_a_file_with_another_cache_is_not(self):
        f16, q8 = {"k": "f16", "v": "f16"}, {"k": "q8_0", "v": "q8_0"}
        reference = self.setup("f16", wrong=Q8, panels=[MMLU], cache=f16)
        cache = self.setup("kv", "m-q8_0-kv-q8_0", "a" * 64, {MMLU: range(83)}, panels=[MMLU], cache=q8)
        file_too = self.setup("both", "m-q4_k_m", "b" * 64, Q4, panels=[MMLU], cache=q8)
        found = self.report(cache, file_too, reference=reference)
        first, second = found["variants"]
        self.assertEqual((first["differs_in"], first["kv_cache"], first["pooled"]["counts"]["only_reference_right"], found["reference"]["kv_cache"]), ("kv_cache", q8, 3, f16))
        self.assertIn("they differ in the model file and in the KV cache types", second["not_compared"][0]["reason"])
        text = effects.text_report(found)
        self.assertIn("m-q8_0-kv-q8_0  (the same file with a q8_0 K and a q8_0 V cache)", text)
        self.assertIn("Reference   m-q8_0, a f16 K and a f16 V cache", text)
        # A variant that names its types against a reference that names none is refused by the lane as well.
        self.assertIn("only one of them names its KV cache types", self.report(cache)["variants"][0]["not_compared"][0]["reason"])

    def test_the_token_level_measure_stands_beside_the_variant_whose_file_it_is(self):
        files = {}
        for name, record in (("q4", divergence_record("a" * 64, "b" * 64)), ("itself", divergence_record("a" * 64, "a" * 64)), ("elsewhere", divergence_record("9" * 64, "b" * 64)),
                             ("broken", {"format": divergence.FORMAT}), ("q3", divergence_record("a" * 64, "d" * 64))):
            files[name] = self.work / (name + ".json")
            files[name].write_text(json.dumps(record))
        found = self.report(self.setup("q4", "m-q4_k_m", "b" * 64, Q4), self.setup("q2", "m-q2_k", "c" * 64, Q4), divergence_files=list(files.values()))
        (measure,), none = found["variants"][0]["token_level"], found["variants"][1]["token_level"]
        self.assertEqual((measure["same_top_token_pct"], measure["kld_mean"], measure["tokens"], measure["reference_against_itself"], none),
                         (81.863, 0.152489, 4080, {"same_top_token_pct": 100.0, "kld_mean": 0.0}, []))
        self.assertEqual({Path(one["file"]).stem: one["reason"] for one in found["token_level_not_used"]},
                         {"elsewhere": "it was measured against another reference file", "broken": found["token_level_not_used"][1]["reason"],
                          "the record of file": "no variant of this report is that file"})
        text = effects.text_report(found)
        self.assertIn("Token level      The same next token first as the reference on 81.9% of 4,080 tokens (+/- 0.6). Mean KL divergence 0.152 nats per token. "
                      "The reference against itself: 100.0%. Invented values, not a measurement.", text)
        self.assertIn("not how good its answers are", text)

    def test_the_page_holds_every_figure_and_needs_no_script_or_network(self):
        files = self.work / "q4.json"
        files.write_text(json.dumps(divergence_record("a" * 64, "b" * 64)))
        out = io.StringIO()
        with redirect_stdout(out):
            code = effects.main(["report", "--reference", str(self.work / "q8"), "--variant", str(self.setup("q4", "m-q4_k_m", "b" * 64, Q4)),
                                 "--variant", str(self.setup("other", "other-q4_k_m", "c" * 64)), "--divergence", str(files), "--output", str(self.work / "out")])
        self.assertEqual(code, 0)
        page = (self.work / "out/effects-report.html").read_text()
        saved = json.loads((self.work / "out/effects-report.json").read_text())
        self.assertEqual((saved["version"], saved["variants"][0]["pooled"]["counts"]["only_reference_right"]), (effects.VERSION, 21))
        self.assertEqual((self.work / "out/effects-report.txt").read_text(), effects.text_report(saved))
        for needed in ("Setup effects against m-q8_0", "Loses 3.3 points", "loses 3.3 points (0.9 to 6.1) %s" % POOLED_ON, "All, pooled", "<td>239</td><td>153</td><td>21</td><td>7</td>",
                       "81.9%", "it is not the same model: its label names other", "every question counts once", "prefers-color-scheme:dark", "[data-theme=dark]", 'class="ig-report"'):
            self.assertIn(needed, page)
        # The headline of a variant names what it rests on and how many questions that is.
        self.assertIn('<p class="result">Loses 3.3 points %s</p>' % POOLED_ON, page)
        # One chart: a group for each benchmark and for the pool, and in it a row for each variant that has it.
        self.assertEqual([page.count('<div class="ci-group"><span>%s</span>' % name) for name in ("MMLU-Pro", "BFCL single-turn", "IFBench", "All, pooled")], [1, 1, 1, 1])
        self.assertIn("a diagnostic in the index, never counted", page.split('<div class="ci-group"><span>BFCL single-turn</span>')[1].split("</div>")[0])
        self.assertNotIn("a diagnostic in the capability index", page.split('<div class="ci-group"><span>MMLU-Pro</span>')[1].split("</div>")[0])
        # Each variant's table and notes are closed until asked for, and no number is said as "about more than".
        self.assertIn('<details class="card"><summary><h2>m-q4_k_m: every figure</h2>', page)
        self.assertNotIn("<details open", page)
        self.assertNotIn("about more than", page)
        self.assertNotIn("paired_v1", page)
        self.assertIn("thinking off, greedy decoding", page)
        for unwanted in ("<script", "http://", "https://", "<link", "<img"):
            self.assertNotIn(unwanted, page)
        self.assertEqual(page.count("<svg"), page.count("</svg>"))


class RunTests(unittest.TestCase):
    """The `run` command from start to report, with the lane, the downloads and the machine replaced. No model runs."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.files = {}
        for name in ("Model-Q8_0", "Model-Q4_K_M", "Model-Q2_K", "Other-Q4_K_M"):
            self.files[name] = self.root / (name + ".gguf")
            self.files[name].write_bytes(name.encode())
        self.asked, self.requests, self.interrupt = [], [], None
        self.wrong = {"model-q8_0": Q8, "model-q4_k_m": Q4, "model-q2_k": {MMLU: range(140), BFCL: range(70), IFBENCH: range(80)}, "model-q8_0-kv-q8_0": Q8}

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            label, panel = request["model"]["label"], request["panel"]
            lane.validate_request(request, cache_types=True)
            self.asked.append((label, panel, resume))
            self.requests.append(request)
            stopped = self.interrupt == (label, panel)
            report = finished(folder, panel, label, request["model"]["sha256"], self.wrong[label].get(panel, ()), limit=request["limits"]["output_tokens_per_item"],
                              cache=request["server"].get(kv_cache.FIELD), sealed=False, **({"state": "incomplete"} if stopped else {}))
            if stopped:
                report["attempts"][-1]["outcome"] = "interrupted"
                (folder / "report.json").write_text(json.dumps(report))
            (folder / "run.json").write_text(json.dumps({"state": report["state"], "identity": report["identity"], "attempts": [{"asked": True}]}))
            return report

        self.regrade_fails = {}  # (setup, panel): the kind of a regrade that ends without grades

        def lane_rescore(folder, cache, model_code_on_this_machine=False):
            kind = self.regrade_fails.get((folder.parent.name, folder.name))
            if kind:  # as the lane's own `rescore` does: a note in the folder, then the error
                report = lane._load(folder / "report.json")
                (folder / lane.REGRADE_FAILED).write_text(json.dumps({"rescore_version": lane.RESCORE_VERSION, "identity_sha256": report["identity_sha256"],
                                                                      "report_sha256": lane._digest(report), "kind": kind, "reason": "it could not be done"}))
                raise lane.RescoreError("it could not be done", kind)
            seal(folder)
            return {"harness_regrade_identical": True, "authors_scorer_identical": None}

        for target, name, value in (
                (index, "accelerator", lambda: "metal"), (index, "commit", lambda: "abc"), (index, "prepare", lambda panels, say, cache=None: {}),
                (index, "server_files", lambda files, kind, binary, say: {"server": "/s", "server_sha256": "1" * 64, "runtime": "llama"}),
                (index, "wait_until_free", lambda say, shared=False: None), (lane, "run", lane_run), (lane, "rescore", lane_rescore)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, *extra, variants=("Model-Q4_K_M", "Model-Q2_K"), output="run"):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = effects.main(["run", "--reference", str(self.files["Model-Q8_0"]), *[word for name in variants for word in ("--variant", str(self.files[name]))],
                                 "--output", str(self.root / output), "--files", str(self.root / "files"), *extra])
        return code, out.getvalue() + err.getvalue()

    def test_a_ladder_is_asked_under_the_paired_mode_and_a_second_call_asks_nothing_again(self):
        code, said = self.call()
        self.assertEqual(code, 0, said)
        self.assertEqual(self.asked, [(label, panel, False) for label in ("model-q8_0", "model-q4_k_m", "model-q2_k") for panel in effects.PANELS])
        for request in self.requests:  # thinking off and greedy: no sampler, no seed, and the same limits and context for every setup of a panel
            self.assertEqual((request["protocol"], "sampler" in request, "seed" in request, request["limits"]["output_tokens_per_item"]), ("paired_v1", False, False, 2048))
            self.assertNotIn(kv_cache.FIELD, request["server"])
        by_panel = {panel: {json.dumps({**request, "model": None}, sort_keys=True) for request in self.requests if request["panel"] == panel} for panel in effects.PANELS}
        self.assertEqual([len(same) for same in by_panel.values()], [1, 1, 1])
        self.assertEqual(self.requests[1]["server"]["context_tokens"], 16384)  # BFCL's panel names the least it runs with
        for name in ("effects-run.json", "effects-report.json", "effects-report.txt", "effects-report.html"):
            self.assertTrue((self.root / "run" / name).is_file(), name)
        saved = json.loads((self.root / "run/effects-report.json").read_text())
        self.assertEqual([(one["label"], one["result"]["kind"], one["pooled"]["questions"]) for one in saved["variants"]], [("model-q4_k_m", "loss", 420), ("model-q2_k", "loss", 420)])
        self.assertIn("RESULT   Against the reference: loses 3.3 points (0.9 to 6.1) %s." % POOLED_ON, said)
        # What each file weighs is the trade a reader is making, so the run writes it down for the page.
        self.assertEqual([(one["label"], one["file_bytes"]) for one in (saved["reference"], *saved["variants"])],
                         [(name, len(name)) for name in ("model-q8_0", "model-q4_k_m", "model-q2_k")])
        self.assertEqual(json.loads((self.root / "run/effects-run.json").read_text())["setup"]["setups"]["model-q8_0"], {"sha256": saved["reference"]["sha256"], "kv_cache": None})
        self.assertIn("[9 of 9] model-q2_k, ifbench-100-v1", said)
        code, _ = self.call()
        self.assertEqual((code, len(self.asked)), (0, 9))

    def test_who_made_each_file_is_said_beside_it_when_the_caller_says_so_and_never_guessed(self):
        """A local GGUF names no repository. `--source NAME=owner/repo` says where a file is from; without it nothing is claimed either way."""
        code, said = self.call()
        self.assertEqual(code, 0, said)
        plain = (self.root / "run/effects-report.html").read_text()
        self.assertNotIn("quant", plain.split("</style>")[1].lower())  # files of unknown origin: no "quant by", and no line about providers
        self.assertNotIn("quant", said.lower())
        self.assertNotIn("source", json.loads((self.root / "run/effects-report.json").read_text())["reference"])
        asked = len(self.asked)
        code, said = self.call("--source", "model-q8_0=maker/Model-GGUF", "--source", "model-q4_k_m=maker/Model-GGUF", "--source", "model-q2_k=someone/Model-Q2-GGUF")
        self.assertEqual((code, len(self.asked)), (0, asked), said)  # the same folder, and nothing is asked again: a source is no part of the setup
        saved = json.loads((self.root / "run/effects-report.json").read_text())
        self.assertEqual([(one["label"], one["source"]) for one in (saved["reference"], *saved["variants"])], [
            ("model-q8_0", {"repository": "maker/Model-GGUF", "provider": "maker"}), ("model-q4_k_m", {"repository": "maker/Model-GGUF", "provider": "maker"}),
            ("model-q2_k", {"repository": "someone/Model-Q2-GGUF", "provider": "someone"})])
        page = (self.root / "run/effects-report.html").read_text()
        open_part = __import__("re").sub(r'<details class="card">.*?</details>', "", page.split("</style>")[1], flags=__import__("re").S)
        # Beside the reference, beside each variant's result and beside each of its rows in the chart: open, and one line that the files differ in who made them.
        self.assertEqual((open_part.count("quant by maker") >= 3, open_part.count("quant by someone") >= 2, open_part.count("Files are from different quant providers.")), (True, True, 1))
        self.assertIn(' · quant by maker</span></h2>', open_part)
        self.assertIn("Reference   model-q8_0  (sha256 ", said)
        self.assertIn(", quant by maker)\nFiles are from different quant providers.\n", said)
        self.assertIn(", quant by someone)\n", said)
        # One provider for every file: each is named, and there is no line about a difference.
        code, said = self.call("--source", "model-q2_k=maker/Model-GGUF")
        again = (self.root / "run/effects-report.html").read_text()
        self.assertEqual((code, "different quant providers" in again + said, "quant by someone" in again), (0, False, False), said)
        # A later call without the flag keeps what the folder knows.
        self.assertEqual(self.call()[0], 0)
        self.assertIn("quant by maker", (self.root / "run/effects-report.html").read_text())
        for wrong in ("model-q8_0", "nobody=maker/Model-GGUF", "model-q8_0=maker", "model-q8_0=https://huggingface.co/maker/Model-GGUF"):
            code, said = self.call("--source", wrong)
            self.assertEqual((code, "--source takes NAME=owner/repo" in said), (2, True), wrong)

    def test_a_regrade_that_could_not_run_is_a_caveat_and_one_that_contradicts_the_report_is_not_compared(self):
        self.regrade_fails = {("model-q4_k_m", MMLU): lane.REGRADE_NOT_RUN}
        code, said = self.call(variants=("Model-Q4_K_M",))
        self.assertEqual(code, 0, said)
        self.assertIn("the offline regrade failed: it could not be done. The run is compared, and the report says so beside its result", said)
        saved = json.loads((self.root / "run/effects-report.json").read_text())
        rows = {row["name"]: row for row in saved["variants"][0]["benchmarks"]}
        self.assertEqual((saved["variants"][0]["pooled"]["questions"], [one["caveat"] for one in rows["MMLU-Pro"]["caveats"]]), (420, ["regrade_could_not_run"]))
        self.regrade_fails = {("model-q4_k_m", MMLU): lane.REGRADE_CONTRADICTED}
        code, said = self.call(variants=("Model-Q4_K_M",), output="contradicted")
        self.assertEqual(code, 2, said)
        self.assertIn("the offline regrade failed: it could not be done, so this run cannot be compared", said)
        saved = json.loads((self.root / "contradicted/effects-report.json").read_text())
        self.assertEqual((saved["variants"][0]["pooled"]["questions"], [one["panel"] for one in saved["variants"][0]["not_compared"]]), (220, [MMLU]))

    def test_a_stop_ends_the_run_with_3_and_the_same_command_continues_it(self):
        self.interrupt = ("model-q4_k_m", BFCL)
        code, said = self.call()
        self.assertEqual((code, len(self.asked), self.asked[-1]), (3, 5, ("model-q4_k_m", BFCL, False)))
        self.assertIn("stopped. The same command continues.", said)
        self.assertFalse((self.root / "run/effects-report.json").exists())
        self.interrupt = None
        code, _ = self.call()
        self.assertEqual((code, self.asked[5:]), (0, [("model-q4_k_m", BFCL, True), ("model-q4_k_m", IFBENCH, False), *[("model-q2_k", panel, False) for panel in effects.PANELS]]))
        # A variant can be added later: what was asked is not asked again.
        code, _ = self.call("--kv-cache", "q8_0", variants=(), output="other")
        self.assertEqual(code, 0)

    def test_a_folder_takes_no_other_limit_and_a_variant_of_another_model_is_never_asked(self):
        self.assertEqual(self.call(variants=("Model-Q4_K_M",), output="short")[0], 0)
        asked = len(self.asked)
        code, said = self.call("--reply-limit", "4096", variants=("Model-Q4_K_M",), output="short")
        self.assertEqual(code, 2)
        self.assertIn("holds a run with another setup (reply limit)", said)
        code, said = self.call("--kv-cache", "q8_0", variants=("Model-Q4_K_M",), output="short")  # the runs there name no cache types
        self.assertIn("another setup (names cache types", said)
        code, said = self.call(variants=("Other-Q4_K_M",), output="fresh")
        self.assertEqual(code, 2)
        self.assertIn("other-q4_k_m is not asked: it is not the same model: its label names other, and the reference's names model", said)
        with mock.patch.object(effects.gguf, "read_gguf_architecture", side_effect=lambda path: "llama" if "Q8" in path else "qwen3"):
            code, said = self.call(variants=("Model-Q4_K_M",), output="fresh")
        self.assertIn("model-q4_k_m is not asked: it is not the same model: its file is a qwen3 model, and the reference's a llama model", said)
        with mock.patch.object(effects.divergence, "read_gguf_vocabulary_size", side_effect=lambda path: 1000 if "Q8" in path else 2000):
            code, said = self.call(variants=("Model-Q4_K_M",), output="fresh")
        self.assertIn("its file declares 2000 tokens, and the reference's 1000", said)
        code, said = self.call(variants=(), output="fresh")
        self.assertIn("give at least one variant", said)
        self.assertEqual(len(self.asked), asked)  # nothing was asked by any of these calls

    def test_a_kv_cache_variant_makes_every_setup_name_its_cache_types(self):
        code, said = self.call("--kv-cache", "q8_0", "--panels", MMLU, variants=("Model-Q4_K_M",))
        self.assertEqual(code, 0, said)
        self.assertEqual([(request["model"]["label"], request["server"][kv_cache.FIELD]) for request in self.requests],
                         [("model-q8_0", {"k": "f16", "v": "f16"}), ("model-q4_k_m", {"k": "f16", "v": "f16"}), ("model-q8_0-kv-q8_0", {"k": "q8_0", "v": "q8_0"})])
        self.assertEqual(self.requests[0]["model"]["sha256"], self.requests[2]["model"]["sha256"])
        saved = json.loads((self.root / "run/effects-report.json").read_text())
        self.assertEqual([(one["label"], one["differs_in"], one["result"]["kind"]) for one in saved["variants"]],
                         [("model-q4_k_m", "model_file", "not_enough"), ("model-q8_0-kv-q8_0", "kv_cache", "no_loss_shown")])
        code, said = self.call("--kv-cache", "q2", variants=(), output="bad")
        self.assertEqual(code, 2)
        self.assertIn("--kv-cache takes one type for both sides, or K/V. Each is one of: f32, f16, q8_0, q4_0", said)
        self.assertIn("--kv-cache f16 is what the reference runs with", self.call("--kv-cache", "f16", variants=(), output="bad")[1])


if __name__ == "__main__":
    unittest.main()
