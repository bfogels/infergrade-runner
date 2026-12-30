"""The endpoint tuner: its decision rules, its search against invented servers, and its link to real reports."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
from dataclasses import asdict, replace
import io
import json
import os
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest import mock

from infergrade import cli
from infergrade import endpoint_performance as perf
from infergrade import endpoint_tuner as tuner
from infergrade import public_harness as lane
import simulated_endpoints as invented
from test_public_harness import make_request

DIGEST = "a" * 64
ONE = tuner.Setup("invented-gguf", "llama_cpp", "one_card")
TWO, SPLIT = replace(ONE, layout="two_copies"), replace(ONE, layout="split")
HERE = (16384, 4)


def measured_spec(**changes):
    spec = {"spec_version": tuner.SPEC_VERSION, "evidence": "measured",
            "cards": [{"index": n, "name": "Test card", "memory_total_mb": 24564, "memory_free_mb": 24100} for n in (0, 1)],
            "models": [{"label": "m-q4", "format": "gguf", "path": "/m.gguf", "sha256": DIGEST, "size_bytes": 9_000_000_000}],
            "engines": {"llama_cpp": {"binary": "/llama-server", "binary_sha256": DIGEST}},
            "options": {"layouts": list(tuner.LAYOUTS), "caches": ["native"], "batches": ["standard"]},
            "workload": perf.DOCUMENTS, "requests": {"longest_tokens": 2500, "reply_tokens": 512, "thinking": False}, "sessions": 4,
            "target": {"first_answer_ms": 2000, "share": 0.95}, "reserve_mb_per_card": 2048, "objective": "on_time_per_second",
            "budget": {"gpu_hours": 4.0, "trial_seconds": 600}}
    return {**spec, **changes}


def cards(spec, used=(0,), added=12000, free=9000):
    return [{"index": card["index"], "name": card["name"], "memory_total_mb": card["memory_total_mb"],
             "lowest_free_mb": free if card["index"] in used else 24000, "added_mb": added if card["index"] in used else 0} for card in spec["cards"]]


def rows(late=(0, 0, 0), fast_ms=500.0, late_ms=9000.0):
    """90 requests with this many late first questions, follow-ups and new documents."""
    return [tuner.Request(kind, late_ms if n // 3 < late[n % 3] else fast_ms, n // 3 >= late[n % 3], True)
            for n in range(tuner.REQUESTS) for kind in [perf.KINDS[n % 3]]]


SPEC = tuner.validate_spec(invented.make_spec())


def run_of(setup=ONE, cell=HERE, purpose="layout", number=1, spec=SPEC, seconds=100.0, used=None, free=9000, rounds=1, **options):
    """One simulated run. The target is 95% within 1,500 ms. A long run repeats the same requests."""
    settings = {"evidence": "simulated", "outcome": "ran", "gpu_seconds": 280 * rounds, "requests": options.pop("requests", rows()) * rounds, "seconds": seconds * rounds, "loaded_seconds": seconds * rounds,
                "longest_request_tokens": cell[0] - 512, "unexpected_reuse": 0, "sessions_busy": cell[1], "cards": cards(spec, used or tuner.cards_for(spec, setup), free=free)}
    return tuner.make_trial(spec, tuner.Proposal(number, purpose, setup, *cell, rounds=rounds), **{**settings, **options})


class SpecTests(unittest.TestCase):
    def test_only_closed_lists(self):
        tuner.validate_spec(measured_spec())
        good = measured_spec()
        for path, value in ((("command",), "rm -rf /"), (("engines",), {"llama_cpp": {"binary": "/s", "binary_sha256": DIGEST, "flags": "--x"}}),
                            (("engines",), {"mine": {}}), (("options", "layouts"), ["three_cards"]), (("options", "caches"), ["reduced"]),
                            (("options", "batches"), []), (("objective",), "vibes"), (("sessions",), 9), (("target", "share"), 0.99), (("target", "share"), 1),
                            (("budget", "trial_seconds"), 5), (("budget", "gpu_hours"), 0.0), (("reserve_mb_per_card",), 30000), (("cards",), []),
                            (("models", 0, "label"), "../x"), (("models", 0, "format"), "safetensors"), (("evidence",), "simulated"),
                            (("workload",), tuner.SIMULATED_WORKLOAD), (("workload",), "short-chat-30-v1")):
            spec = node = copy.deepcopy(good)
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(lane.HarnessError):
                tuner.validate_spec(spec)

    def test_a_workload_cannot_answer_for_longer_documents_than_it_sends(self):
        spec = measured_spec(requests={"longest_tokens": 15360, "reply_tokens": 1024, "thinking": False})
        with self.assertRaisesRegex(lane.HarnessError, "at most about 2700 tokens, in windows up to 32768, so it cannot show how a server handles requests of 15360"):
            tuner.validate_spec(spec)

    def test_the_window_holds_the_longest_request_and_its_reply(self):
        self.assertEqual(tuner.target_cell(SPEC), (16384, 4))
        self.assertEqual(tuner.target_cell(tuner.validate_spec(measured_spec())), (8192, 4))  # this workload asks for at least 6,144 plus the reply
        with self.assertRaisesRegex(lane.HarnessError, "up to 32768"):
            tuner.validate_spec(invented.make_spec(requests={"longest_tokens": 32768, "reply_tokens": 1, "thinking": False}))


class MemoryTests(unittest.TestCase):
    def spec(self, size_gb, layout=None, **changes):
        spec = invented.make_spec(**changes)
        spec["models"][0].update(size_bytes=int(size_gb * 1e9), **({"dense_cache": layout} if layout else {}))
        return tuner.validate_spec(spec)

    def test_rules_out_only_what_certainly_does_not_fit(self):
        big = self.spec(34)  # at least 27,600 MB of it must be on cards with 22,516 MB usable each
        self.assertRegex(tuner.memory_problem(big, ONE, *HERE), "needs at least 27561 MB, and 22516 MB is usable")
        self.assertIsNotNone(tuner.memory_problem(big, TWO, *HERE))
        self.assertIsNone(tuner.memory_problem(big, SPLIT, *HERE))

    def test_an_unknown_cache_layout_stays_testable(self):
        dense = {"layers": 32, "kv_heads": 8, "head_dim": 128}  # 128 KiB per token: four windows of 16K take 8 GiB
        self.assertIsNone(tuner.memory_problem(self.spec(17), ONE, *HERE))
        known = self.spec(17, dense)
        need = int(0.85 * 17e9 / 1024 ** 2 + 8192)
        self.assertEqual(need, 21972)
        self.assertIsNone(tuner.memory_problem(known, ONE, *HERE))
        self.assertRegex(tuner.memory_problem(known, ONE, 16384, 8), "needs at least")
        self.assertIsNone(tuner.memory_problem(known, TWO, 16384, 8))  # four sessions per copy
        self.assertIsNone(tuner.memory_problem(known, replace(ONE, cache="reduced"), 16384, 8))
        self.assertIsNone(tuner.memory_problem(known, replace(ONE, engine="vllm"), 16384, 8), "vLLM can let sessions wait, so this is not certain")


class JudgeTests(unittest.TestCase):
    """The limit is 95% of each kind of question within 1,500 ms."""

    def state(self, *trials, quality=None):
        verdict = tuner.judge(SPEC, trials, quality)
        return verdict.state, verdict.reason

    def test_the_chances_behind_the_rules(self):
        self.assertAlmostEqual(tuner.at_most(0, 90, 0.05), 0.95 ** 90)
        self.assertAlmostEqual(tuner.at_most(1, 90, 0.05), 0.95 ** 90 + 90 * 0.05 * 0.95 ** 89)
        self.assertAlmostEqual(tuner.at_most(90, 90, 0.05), 1.0)
        self.assertAlmostEqual(tuner.at_most(500, 10000, 0.05), 0.51, places=2)  # a two-hour run
        most = 30 * tuner.STARTS[1]  # questions of one kind a finalist can be asked
        self.assertLessEqual(tuner.at_most(0, most, 0.02), tuner.PASS_RISK, "98% can be confirmed")
        self.assertGreater(tuner.at_most(0, most, 0.01), tuner.PASS_RISK, "99% cannot, so it is refused")

    def test_one_run_is_enough_only_far_from_the_target(self):
        for expected, requests in (
                ("meets_target", rows()), ("meets_target", rows((1, 0, 0))), ("unresolved", rows((1, 1, 0))),  # two late answers of 90 could be a 5% problem
                ("meets_target", rows(fast_ms=1200.0)), ("unresolved", rows(fast_ms=1201.0)),  # within 80% of the target, or closer
                ("unresolved", rows((6, 0, 0), late_ms=2240.0)), ("too_slow", rows((6, 0, 0), late_ms=2260.0)),  # late by less or more than 50%
                ("unresolved", rows((5, 0, 0)))):
            with self.subTest(expected=expected):
                self.assertEqual(self.state(run_of(requests=requests))[0], expected)

    def test_a_rejection_close_to_the_target_is_repeated_and_one_run_says_so(self):
        near = run_of(requests=rows((12, 0, 12), late_ms=2000.0))
        verdict = tuner.judge(SPEC, [near])
        self.assertEqual((verdict.state, verdict.again, verdict.failed), ("unresolved", True, False))
        self.assertIn("in one run, too close to the limit for a verdict", verdict.reason)
        self.assertEqual(self.state(near, near), ("too_slow", "24 of 60 first questions were late or unanswered in 2 runs"))
        self.assertEqual(self.state(run_of(requests=rows((12, 0, 12))))[1], "12 of 30 first questions were late or unanswered in one run")
        self.assertEqual(self.state(run_of())[1], "on time in one run")

    def test_how_often_a_server_could_still_fail(self):
        self.assertEqual([round(tuner.could_fail(bad, starts), 2) for bad, starts in ((0, 1), (0, 3), (0, 4), (1, 5), (4, 4))], [0.95, 0.63, 0.53, 0.66, 1.0])
        self.assertEqual([tuner.slow_start(SPEC, run_of(requests=rows(late))) for late in ((0, 0, 0), (1, 1, 1), (2, 0, 0))], [False, False, True])

    def test_a_cached_follow_up_cannot_hide_slow_first_questions(self):
        spec = tuner.validate_spec(invented.make_spec(target={"first_answer_ms": 1500, "share": 0.85}))
        requests = rows((10, 0, 0))
        self.assertGreater(sum(row.on_time for row in requests) / 90, 0.85)
        verdict = tuner.judge(spec, [run_of(spec=spec, requests=requests)])
        self.assertEqual((verdict.state, verdict.reason), ("too_slow", "10 of 30 first questions were late or unanswered in one run"))

    def test_unanswered_and_unknown_requests_are_never_on_time(self):
        failed = [replace(row, on_time=False, first_answer_ms=None, finished=False) if n < 18 else row for n, row in enumerate(rows())]
        self.assertEqual(self.state(run_of(requests=failed))[0], "too_slow")
        unknown = [replace(row, on_time=None, first_answer_ms=None, finished=False) if n < 18 else row for n, row in enumerate(rows())]
        self.assertEqual(self.state(run_of(requests=unknown))[0], "unresolved")
        self.assertLess(run_of(requests=unknown).rate, run_of().rate)
        few = [replace(row, on_time=None, first_answer_ms=None, finished=False) if n < 3 else row for n, row in enumerate(rows())]
        self.assertEqual(self.state(*(run_of(number=n, purpose="confirm", requests=few) for n in (1, 2, 3)))[0], "unresolved")

    def test_a_reply_cut_off_by_its_limit_is_not_a_completion(self):
        cut = run_of(requests=[replace(row, finished=n % 2 == 0) for n, row in enumerate(rows())])
        self.assertEqual((run_of().rate, cut.rate), (0.9, 0.45))

    def test_confirmation_uses_only_the_fresh_starts(self):
        search = [run_of(number=n) for n in (1, 2, 3)]

        def fresh(*late):
            return [run_of(number=4 + n, purpose="confirm", requests=rows(one)) for n, one in enumerate(late)]
        self.assertEqual(self.state(*search, *fresh((1, 0, 0), (0, 1, 0), (0, 0, 1)))[0], "meets_target")  # 1 of 90 per kind
        self.assertEqual(self.state(*search, *fresh((1, 0, 0), (1, 0, 0), (0, 0, 0)))[0], "unresolved", "2 of 90 first questions are too many, and the search runs cannot help")
        self.assertEqual(self.state(*search, *fresh((1, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 0)))[0], "meets_target")  # 2 of 120

    def test_memory_is_checked_on_every_card(self):
        self.assertEqual(self.state(run_of(free=2048))[0], "meets_target")
        self.assertEqual(self.state(run_of(free=2047)), ("memory_limit", "card 0 had 2047 MB free at its fullest, and 2048 MB must stay free"))
        uneven = cards(SPEC, (0, 1))
        uneven[1]["lowest_free_mb"] = 100
        self.assertEqual(self.state(run_of(SPLIT, cards=uneven))[0], "memory_limit")
        self.assertEqual(self.state(run_of(), run_of(outcome="out_of_memory", requests=()))[0], "memory_limit")

    def test_a_run_without_proof_never_counts(self):
        for reason, options in (("no memory record", {"cards": None}), ("not on the cards", {"cards": cards(SPEC, (1,))}),
                                ("not on the cards", {"cards": cards(SPEC, (0,), added=3)}), ("not every scheduled", {"requests": rows()[:-1]})):
            for requests in (rows(), rows((30, 30, 30))):  # neither for a pass nor for a miss
                trial = run_of(**{"requests": requests, **options})
                with self.subTest(reason=reason):
                    self.assertEqual((trial.outcome, self.state(trial)[0]), ("unusable", "unresolved"))
                    self.assertIn(reason, trial.reason)
        with self.assertRaisesRegex(lane.HarnessError, "other cards"):
            run_of(cards=[{**card, "name": "Another card"} for card in cards(SPEC)])

    def test_an_easier_test_can_show_a_miss_but_not_a_pass(self):
        for reason, options in (("had 2000 tokens, not 15872", {"longest_request_tokens": 2000}), ("an unknown number", {"longest_request_tokens": None}),
                                ("only 1 of the planned 4 sessions were kept busy", {"sessions_busy": 1}), ("an unknown number of the planned", {"sessions_busy": None}),
                                ("reused text in 3", {"unexpected_reuse": 3}), ("did not say what it reused", {"unexpected_reuse": None})):
            with self.subTest(reason=reason):
                state, why = self.state(run_of(**options))
                self.assertEqual(state, "unresolved")
                self.assertIn(reason, why)
                self.assertEqual(self.state(run_of(requests=rows((30, 0, 0)), **options))[0], "too_slow")

    def test_a_server_that_failed_once_never_passes(self):
        good = [run_of(number=n, purpose="confirm") for n in range(1, 6)]
        self.assertEqual(self.state(*good)[0], "meets_target")
        died, absent = run_of(outcome="server_died", requests=()), tuner.trial_without_report(SPEC, run_of().proposal, "error: could not load model")
        self.assertEqual(self.state(*good, died), ("unresolved", "the server failed in 1 of 6 starts (died under load)"))
        self.assertEqual(self.state(*good, absent), ("unresolved", "the server failed in 1 of 6 starts (never came up)"))
        self.assertTrue(tuner.judge(SPEC, [*good, absent]).failed)

    def test_a_run_cut_off_by_its_time_limit(self):
        def cut(late, asked):
            found = [row if n < 3 * asked else replace(row, on_time=None, first_answer_ms=None, finished=False) for n, row in enumerate(rows(late))]
            return run_of(requests=found, cannot_pass=tuner.TIME_LIMIT)
        self.assertEqual(self.state(cut((5, 0, 5), 10)), ("too_slow", "5 of 10 first questions were late or unanswered in one run"))
        self.assertEqual(self.state(cut((0, 0, 0), 29)), ("unresolved", tuner.TIME_LIMIT))

    def test_quality_counts_only_for_a_setup_that_is_fast_enough(self):
        self.assertEqual(self.state(run_of(), quality="loss")[0], "quality_loss")
        self.assertEqual(self.state(run_of(requests=rows((30, 0, 0))), quality="loss")[0], "too_slow")
        self.assertEqual(self.state(run_of(), quality="unresolved")[0], "meets_target")


class SearchTests(unittest.TestCase):
    def search(self, execute, spec=None, quality=None):
        return invented.tune(spec or invented.make_spec(), execute, quality)

    def answers(self, rule, **changes):
        """A noiseless server: rule(setup, context, sessions) gives late answers per kind, seconds, or an outcome."""
        spec = tuner.validate_spec(invented.make_spec(**changes))

        def execute(step):
            found = rule(step.setup, step.context_tokens, step.sessions)
            if isinstance(found, str):
                result = run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, spec, outcome=found, requests=())
            else:
                result = run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, spec, rounds=step.rounds, seconds=found[1], requests=rows(found[0]))
            return result
        return self.search(execute, spec)

    def test_layouts_first_then_fresh_starts_in_alternating_order(self):
        seconds = {"one_card": 100, "two_copies": 90, "split": 200}
        found, trials = self.answers(lambda setup, context, sessions: ((0, 0, 0), seconds[setup.layout]) if sessions <= 4 and context <= 16384 else ((30, 0, 30), 100))
        steps = [(trial.proposal.purpose, trial.proposal.setup.layout) for trial in trials]
        self.assertEqual(steps[:3], [("layout", "one_card"), ("layout", "two_copies"), ("layout", "split")])
        self.assertEqual(steps[3:9], [("confirm", name) for name in ("two_copies", "one_card", "one_card", "two_copies", "two_copies", "one_card")])
        self.assertEqual((found["state"], found["best"]["setup"]["layout"], len(found["best"]["runs"])), ("met", "two_copies", 3))
        self.assertEqual(found["cheapest_alternative"]["setup"]["layout"], "one_card")
        self.assertAlmostEqual(found["cheapest_alternative"]["trade_off"]["relative_rate"], 0.9)
        self.assertIsNone(found["close_second"])

    def test_the_plan_depends_only_on_the_results(self):
        server = invented.Server("two engines", 3)
        _, trials = self.search(server.execute, server.spec)
        self.assertGreater(len(trials), 15)
        for done in range(len(trials)):
            self.assertEqual(tuner.Book(server.spec, trials[:done]).next(), trials[done].proposal)

    def test_no_maximum_without_an_observed_miss(self):
        found, _ = self.answers(lambda *_: ((0, 0, 0), 100))
        for axis, highest in (("sessions", 8), ("context", 32768)):
            self.assertEqual((found["next_failure"][axis]["observed"], found["next_failure"][axis]["highest_pass"]), (False, highest))
            self.assertIn("not a maximum", found["next_failure"][axis]["text"])
        found, _ = self.answers(lambda setup, context, sessions: ((30, 0, 0), 100) if sessions > 4 else ((0, 0, 0), 100))
        self.assertEqual((found["next_failure"]["sessions"]["state"], found["next_failure"]["sessions"]["sessions"]), ("too_slow", 8))
        self.assertIn("Nothing between 4 and 8 was tested", found["next_failure"]["sessions"]["text"])

    def test_nothing_is_said_about_an_untested_point(self):
        found, trials = self.answers(lambda setup, context, sessions: "out_of_memory" if context > 16384 else ((0, 0, 0), 100))
        tested = {(t.proposal.context_tokens, t.proposal.sessions) for t in trials if t.proposal.setup == tuner.Setup(**found["best"]["setup"])}
        self.assertEqual({(cell["context_tokens"], cell["sessions"]) for cell in found["grid"] if cell["state"] != "untested"}, tested)
        self.assertEqual(len(found["grid"]), 16)
        self.assertNotIn((32768, 8), tested, "a harder point than one that ran out of memory is not tried")

    def test_an_exhausted_budget_is_unresolved_and_never_exceeded(self):
        for hours in (0.1, 0.5, 0.8, 1.5):
            found, trials = self.answers(lambda *_: ((0, 0, 0), 100), budget={"gpu_hours": hours, "trial_seconds": 600})
            self.assertEqual(found["stopped_by"], "budget_spent")
            self.assertLessEqual(found["budget"]["used_gpu_hours"], hours)
            self.assertEqual(found["state"], "met_in_short_tests" if hours > 0.5 else "unresolved", hours)
            self.assertEqual(found["best"] is None, hours <= 0.5)
        slow, _ = self.answers(lambda *_: ((30, 30, 30), 100), budget={"gpu_hours": 0.5, "trial_seconds": 600})
        self.assertEqual(slow["state"], "unresolved", "layouts that were not tried leave the question open")
        self.assertIn(None, [entry["reason"] for entry in slow["not_tested"]])

    def test_only_the_limit_that_binds_is_tuned(self):
        _, trials = self.answers(lambda setup, *_: ((0, 0, 0), 100) if setup.cache == "reduced" else "out_of_memory")
        tuned = {trial.proposal.setup for trial in trials if trial.proposal.purpose == "tune"}
        self.assertEqual({(setup.cache, setup.batch) for setup in tuned}, {("reduced", "standard")})
        _, trials = self.answers(lambda setup, context, sessions: ((0, 0, 0), 100) if setup.batch == "small" or sessions == 1 else ((30, 0, 30), 100))
        self.assertEqual({(t.proposal.setup.cache, t.proposal.setup.batch) for t in trials if t.proposal.purpose == "tune"}, {("native", "small")})
        _, trials = self.answers(lambda *_: ((30, 0, 30), 100))
        self.assertFalse([t for t in trials if t.proposal.purpose == "tune"], "a setup that is slow with one session is not waiting for others")

    def test_below_the_target_when_nothing_meets_it(self):
        found, _ = self.answers(lambda setup, context, sessions: ((0, 0, 0), 100) if sessions == 1 else ((30, 0, 30), 100), budget={"gpu_hours": 20.0, "trial_seconds": 600})
        self.assertEqual((found["state"], found["best"]["sessions"]), ("met_below_target", 1))
        self.assertTrue(any("not the load you asked for" in note for note in found["notes"]))
        found, _ = self.answers(lambda *_: ((30, 30, 30), 100), budget={"gpu_hours": 20.0, "trial_seconds": 600})
        self.assertEqual((found["state"], found["best"]), ("not_met", None))

    def test_a_start_that_never_came_up_counts_against_the_setup(self):
        """It leaves a log and no report. It used to be ignored, and the answer said that no start had failed."""
        spec = tuner.validate_spec(invented.make_spec(options={"layouts": ["one_card"], "caches": ["native"], "batches": ["standard"]}))
        confirming = []

        def execute(step):
            confirming.extend([step.number] if step.purpose == "confirm" else [])
            if step.purpose == "confirm" and len(confirming) in (1, 3):
                return tuner.trial_without_report(spec, step, "error: could not load model")
            return run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, spec, rounds=step.rounds)
        found, _ = self.search(execute, spec)
        self.assertEqual((found["state"], found["best"]), ("unresolved", None), "not at the target and not with fewer sessions either")
        self.assertIn("the server failed in 1 of 2 starts (never came up)", [row["reason"] for row in found["at_target"]])
        self.assertEqual([(row["starts"], row["did_not_start"], row["server_died"]) for row in found["failed_starts"]][0], (2, 1, 0))
        text = tuner.render(found)
        self.assertIn("Failed starts: invented-gguf · llama_cpp · one card, 4 sessions at 16384 tokens: 1 never came up of 2 starts", text)
        self.assertNotIn("No start failed", text)

    def test_a_failed_start_at_another_load_counts_too(self):
        """Nothing about the load explains a server that never came up, so a setup confirmed before loses its recommendation."""
        def rule(setup, context, sessions):
            return "did_not_start" if sessions > 4 and setup.layout == "two_copies" else ((0, 0, 0), 50 if setup.layout == "two_copies" else 100)
        found, _ = self.answers(rule, budget={"gpu_hours": 20.0, "trial_seconds": 600})
        self.assertEqual(found["best"]["setup"]["layout"], "one_card")
        self.assertIn("its server never came up in 1 of 6 starts in this search, and nothing explains why", [row["reason"] for row in found["at_target"]])

    def test_a_setup_that_died_at_another_load_must_show_more(self):
        def rule(setup, context, sessions):
            return "server_died" if sessions > 4 and setup.layout == "two_copies" else ((0, 0, 0), 50 if setup.layout == "two_copies" else 100)
        found, trials = self.answers(rule, budget={"gpu_hours": 20.0, "trial_seconds": 600})
        best = found["best"]
        self.assertEqual((best["setup"]["layout"], len(best["runs"]), best["reliability"]["at_other_loads"]["failed"]), ("two_copies", 5, 1))
        self.assertIn("At other loads its server failed in 1 of", tuner.render(found))

    def test_the_confidence_stands_beside_the_recommendation(self):
        found, _ = self.answers(lambda *_: ((0, 0, 0), 118))
        seen = found["best"]["reliability"]
        self.assertEqual((seen["starts"], seen["failed_or_slow"], round(seen["failed_or_slow_could_be_up_to"], 2)), (5, 0, 0.45))  # the search, three confirmations and the long run
        lines = tuner.render(found).splitlines()
        at = next(n for n, line in enumerate(lines) if line.startswith("Recommended: "))
        self.assertEqual(lines[at + 1], "  0 of 5 starts failed or were slow. A server that does so in up to 45% of its starts could still look like this.")
        self.assertEqual(lines[at + 2], "  Each short test lasted about 118 seconds.")

    def test_a_slow_start_lowers_the_confidence_even_if_the_setup_passes(self):
        spec = tuner.validate_spec(invented.make_spec(options={"layouts": ["one_card"], "caches": ["native"], "batches": ["standard"]}))
        found, _ = self.search(lambda step: run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, spec, rounds=step.rounds, requests=rows((2, 0, 0) if step.number == 3 else (0, 0, 0))), spec)
        seen = found["best"]["reliability"]
        self.assertEqual((found["state"], seen["starts"], seen["failed_or_slow"], round(seen["failed_or_slow_could_be_up_to"], 2)), ("met", 6, 1, 0.58))

    def test_what_the_search_cannot_show_is_always_said(self):
        for rule in (lambda *_: ((0, 0, 0), 100), lambda *_: ((30, 30, 30), 100), lambda *_: "out_of_memory"):
            found, _ = self.answers(rule)
            for text in ("heat or long use", "in bursts", "ranked by on time per second", "fastest first answer or most sessions does not exist yet"):
                self.assertIn(text, " ".join(found["not_covered"]))
                self.assertIn(text, tuner.render(found))
            self.assertEqual(found["asked"]["objective"], "on_time_per_second")

    def test_every_option_asked_for_is_tested_or_listed(self):
        for rule in (lambda *_: ((0, 0, 0), 100), lambda *_: ((30, 30, 30), 100), lambda setup, *_: ((0, 0, 0), 100) if setup.cache == "reduced" else "out_of_memory"):
            found, trials = self.answers(rule)
            tested = {trial.proposal.setup.name for trial in trials if (trial.proposal.context_tokens, trial.proposal.sessions) == HERE}
            listed = [entry["name"] for entry in found["not_tested"]]
            self.assertEqual((len(listed) + len(tested), tested & set(listed)), (12, set()))  # 3 layouts, 2 caches, 2 batch sizes

    def test_a_cache_that_only_fits_reduced_is_tried(self):
        spec = invented.make_spec(options={"layouts": ["one_card"], "caches": ["native", "reduced"], "batches": ["standard"]})
        spec["models"][0].update(size_bytes=int(12e9), dense_cache={"layers": 64, "kv_heads": 8, "head_dim": 128})  # 16 GiB native, 8 GiB reduced
        self.assertEqual(tuner.Book(tuner.validate_spec(spec), []).next().setup.cache, "reduced")

    def test_a_cheaper_alternative_is_cheaper(self):
        seconds = {"one_card": 50, "two_copies": 90, "split": 60}
        found, _ = self.answers(lambda setup, *_: ((0, 0, 0), seconds[setup.layout]))
        self.assertEqual(found["best"]["setup"]["layout"], "one_card")
        self.assertIsNone(found["cheapest_alternative"])
        self.assertIn("already uses one card", found["no_cheaper_because"])
        self.assertEqual(found["runner_up"]["setup"]["layout"], "split")
        self.assertIn("Cheaper alternative: none, because the best setup already uses one card.", tuner.render(found))

    def test_an_open_setup_with_fewer_cards_is_named_next_to_the_recommendation(self):
        for objective in tuner.OBJECTIVES:
            found, _ = self.answers(lambda setup, *_: ((2, 0, 0), 100) if setup.layout == "one_card" else ((0, 0, 0), 100), objective=objective)
            self.assertEqual((found["best"]["cards"], found["still_open"]["cheaper"]), ([0, 1], [ONE.name]))
            self.assertIn("Still open, and it uses fewer cards: %s" % ONE.name, tuner.render(found))
            self.assertIn("still open", found["no_cheaper_because"])

    def test_fewest_cards(self):
        seconds = {"one_card": 200, "two_copies": 50, "split": 60}
        found, _ = self.answers(lambda setup, *_: ((0, 0, 0), seconds[setup.layout]), objective="fewest_cards")
        self.assertEqual((found["best"]["setup"]["layout"], found["runner_up"]["setup"]["layout"]), ("one_card", "two_copies"))
        # With time for only one finalist, the smaller one is confirmed.
        found, _ = self.answers(lambda setup, *_: ((0, 0, 0), seconds[setup.layout]), objective="fewest_cards", budget={"gpu_hours": 0.75, "trial_seconds": 600})
        self.assertEqual((found["best"]["setup"]["layout"], found["stopped_by"]), ("one_card", "budget_spent"))

    def test_fewer_people_get_more_time_for_the_same_questions(self):
        self.assertEqual([tuner.run_limit(SPEC, (16384, sessions)) for sessions in (1, 2, 4, 8)], [2400, 1200, 600, 600])
        book = tuner.Book(SPEC, [])
        self.assertEqual([book.cap((16384, sessions)) for sessions in (1, 4)], [4800, 1200])

    def test_runs_cut_off_with_an_observed_miss_do_not_stop_the_search(self):
        def execute(step):
            late = [replace(row, on_time=None, first_answer_ms=None, finished=False) if n >= 60 else row for n, row in enumerate(rows((20, 0, 20)))]
            return run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, requests=late, cannot_pass=tuner.TIME_LIMIT)
        found, trials = self.search(execute)
        self.assertGreater(len(trials), 3)
        self.assertNotEqual(found["stopped_by"], "runs_do_not_count")
        self.assertEqual({row["state"] for row in found["at_target"]}, {"too_slow"})

    def test_runs_that_cannot_count_stop_the_search_early(self):
        found, trials = self.search(lambda step: run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, cards=None))
        self.assertEqual((len(trials), found["stopped_by"], found["state"]), (3, "runs_do_not_count", "unresolved"))
        self.assertIn("no memory record", found["stop_detail"])

    def test_quality_at_this_load(self):
        def rule(step):
            return run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, rounds=step.rounds, seconds={"one_card": 100, "two_copies": 50, "split": 200}[step.setup.layout])

        def checks(outcome, cell=HERE, evidence="simulated"):
            return {"quality_version": tuner.QUALITY_VERSION, "evidence": evidence, "checks": [
                {"setup": asdict(TWO), "context_tokens": cell[0], "sessions": cell[1], "outcome": outcome, "report_sha256": DIGEST}]}
        best = {}
        for name, quality in (("none", None), ("good", checks("no_loss")), ("loss", checks("loss")), ("elsewhere", checks("loss", (16384, 1)))):
            found, _ = self.search(rule, quality=quality)
            best[name] = (found["best"]["setup"]["layout"], found["best"]["quality"]["outcome"], any("Quality at this load was not checked" in note for note in found["notes"]))
        self.assertEqual(best, {"none": ("two_copies", "not_checked", True), "good": ("two_copies", "no_loss", False),
                                "loss": ("one_card", "not_checked", True), "elsewhere": ("two_copies", "not_checked", True)})
        with self.assertRaisesRegex(lane.HarnessError, "measured quality checks cannot join a simulated search"):
            self.search(rule, quality=checks("no_loss", evidence="measured"))
        found, _ = self.search(rule, quality=checks("no_loss"))
        self.assertEqual(found["best"]["quality"]["report_sha256"], DIGEST)
        for wrong in ("", "none", "A" * 64):
            broken = checks("no_loss")
            broken["checks"][0]["report_sha256"] = wrong
            with self.assertRaisesRegex(lane.HarnessError, "must be the SHA-256 of the report"):
                self.search(rule, quality=broken)

    def test_equal_setups_are_called_equal_and_the_smaller_one_wins(self):
        speed = iter([100, 99, 300] + [100, 99, 101, 98, 99, 100] * 5)
        found, _ = self.answers(lambda *_: ((0, 0, 0), next(speed)))
        self.assertEqual((found["best"]["setup"]["layout"], found["close_second"]), ("one_card", TWO.name))


class SimulatedStudyTests(unittest.TestCase):
    """A short version of the study in simulated_endpoints.py. The seeds are fixed, so this cannot fail by chance."""
    SEEDS = range(1000, 1025)

    # What the docs say it does badly, with the most false answers allowed here. Every other surface allows one.
    BAD = {"fails in 30 to 100% of starts": 2, "fails in 5 to 30% of starts": 13, "slow in 10 to 40% of starts": 11, "slows down, time constant 30 minutes": 7,
           "slow after a run on both cards": 3}

    def test_every_surface(self):
        least = {"smooth": 22, "memory cliff": 21, "splitting helps": 22, "two copies help": 18, "caching hides slow first questions": 20, "two engines": 18}
        for surface in invented.SURFACES:
            found = invented.study(surface, self.SEEDS)
            false = sum(count for name, count in found["outcomes"].items() if name.startswith("false"))
            with self.subTest(surface=surface):
                self.assertEqual(found["over_budget"], 0)
                self.assertGreaterEqual(found["outcomes"]["best"], least.get(surface, 0), found)
                self.assertLessEqual(false, self.BAD.get(surface, 1), found)
                if "time constant" in surface:
                    self.assertGreater(found["false_before_the_long_run"], 15, "this is what the long run is for")

    def test_close_to_the_target(self):
        for share, most in ((0.90, 0), (0.94, 1), (0.95, 2)):
            self.assertLessEqual(invented.borderline(share, self.SEEDS)["search_says_met"], most)
        self.assertGreaterEqual(invented.borderline(0.995, self.SEEDS)["search_says_met"], 15)


class LongRunTests(unittest.TestCase):
    """One server start under load for at least 20 minutes, judged by its last 270 requests."""

    def long(self, late_in_each_round, rounds=12, seconds=110.0, **options):
        requests = [row for number in range(rounds) for row in rows(late_in_each_round(number))]
        settings = {"evidence": "simulated", "outcome": "ran", "gpu_seconds": 1.0, "requests": requests, "seconds": seconds * rounds, "loaded_seconds": seconds * rounds, "longest_request_tokens": 15872, "unexpected_reuse": 0, "sessions_busy": 4, "cards": cards(SPEC)}
        return tuner.make_trial(SPEC, tuner.Proposal(9, "long", ONE, *HERE, rounds=rounds), **{**settings, **options})

    def state(self, trial):
        verdict = tuner.judge(SPEC, [run_of(number=n, purpose="confirm") for n in (1, 2, 3)] + [trial])
        return verdict.state, verdict.reason

    def test_the_end_is_judged_by_itself(self):
        self.assertEqual(self.state(self.long(lambda number: (0, 0, 0)))[0], "meets_target")
        warm = self.long(lambda number: (4, 0, 4) if number >= 9 else (0, 0, 0))
        self.assertGreater(sum(row.on_time for row in warm.requests) / len(warm.requests), 0.97)
        self.assertEqual(self.state(warm), ("too_slow", "12 of 90 first questions were late or unanswered in the last part of 22 minutes under load"))
        self.assertEqual(self.state(self.long(lambda number: (1, 0, 0) if number >= 9 else (0, 0, 0)))[0], "unresolved")  # 3 of 90 could be 5%

    def test_the_whole_run_must_hold_too(self):
        self.assertIn("in the whole run", self.state(self.long(lambda number: (4, 0, 0) if number < 8 else (0, 0, 0)))[1])

    def test_a_long_run_that_is_not_one(self):
        missing = self.long(lambda number: (0, 0, 0), requests=rows() * 11)
        self.assertEqual((missing.outcome, missing.reason), ("unusable", "not every scheduled request is accounted for"))
        book = tuner.Book(SPEC, [run_of(), self.long(lambda number: (0, 0, 0), seconds=500.0)])
        self.assertEqual(book.rate(ONE, HERE), 0.9, "finalists are still chosen by the short search runs")
        self.assertEqual(self.state(self.long(lambda number: (0, 0, 0), rounds=10))[1], "the long run lasted only 18 minutes")
        self.assertEqual(self.state(self.long(lambda number: (0, 0, 0), cannot_pass=tuner.TIME_LIMIT)), ("unresolved", tuner.TIME_LIMIT))
        self.assertEqual(self.state(self.long(lambda number: (0, 0, 0), cards=None))[0], "meets_target")  # no result, so it neither helps nor hurts
        spec = invented.make_spec()
        for minutes in (9, 121):
            spec["budget"]["long_run_minutes"] = minutes
            with self.assertRaisesRegex(lane.HarnessError, "from 10 to 120"):
                tuner.validate_spec(spec)

    def search(self, warm_late=(), **changes):
        """Every setup is fine in short tests. Those named have late answers at the end of a long run."""
        spec = tuner.validate_spec(invented.make_spec(**changes))

        def execute(step):
            rate = {"two_copies": 90.0, "split": 100.0, "one_card": 110.0}[step.setup.layout]
            requests = [row for number in range(step.rounds) for row in rows((9, 0, 9) if step.purpose == "long" and step.setup.layout in warm_late and number >= step.rounds - 4 else (0, 0, 0))]
            return tuner.make_trial(spec, step, evidence="simulated", outcome="ran", gpu_seconds=2 * rate * step.rounds, requests=requests, seconds=rate * step.rounds, loaded_seconds=rate * step.rounds,
                                    longest_request_tokens=step.context_tokens - 512, unexpected_reuse=0, sessions_busy=step.sessions, cards=cards(spec, tuner.cards_for(spec, step.setup)))
        return invented.tune(spec, execute)

    def test_only_a_long_run_makes_a_recommendation(self):
        found, trials = self.search()
        runs = [trial for trial in trials if trial.proposal.purpose == "long"]
        self.assertEqual((len(runs), found["state"], found["recommended"]), (1, "met", found["best"]["name"]))
        self.assertGreaterEqual(runs[0].seconds, 1200)
        text = tuner.render(found)
        self.assertIn("\nAnswer: the target is met, also at the end of a long run.\n", text)
        self.assertRegex(text, r"first +start 100.0% on time, median 500 ms  \|  end 100.0%, 500 ms")
        early = tuner.answer(SPEC, trials[:trials.index(runs[0])])
        self.assertEqual((early["state"], early["recommended"]), ("met_in_short_tests", None))
        self.assertTrue(tuner.render(early).splitlines()[1].endswith("in short tests only. Long use was not tested."))
        self.assertNotIn("ecommend", tuner.render(early))

    def test_a_setup_that_fails_warm_hands_over_to_the_next(self):
        plain = {"layouts": list(tuner.LAYOUTS), "caches": ["native"], "batches": ["standard"]}
        found, trials = self.search(("two_copies",), options=plain, budget={"gpu_hours": 8.0, "trial_seconds": 600})
        self.assertEqual([trial.proposal.setup.layout for trial in trials if trial.proposal.purpose == "long"][0], "two_copies")
        self.assertEqual((found["state"], found["best"]["setup"]["layout"] != "two_copies", [run["met_the_target"] for run in found["long_runs"]]), ("met", True, [False, True]))
        self.assertIn("start 100.0% on time, median 500 ms  |  end  70.0%, 500 ms", tuner.render(found))
        found, _ = self.search(("two_copies",), options=plain, budget={"gpu_hours": 2.67, "trial_seconds": 600})
        self.assertEqual((found["state"], found["recommended"]), ("met_in_short_tests", None))
        self.assertIn("Another setup or load failed its long run.", tuner.render(found).splitlines()[1])

    def test_its_cost_is_kept_from_the_start(self):
        spec = tuner.validate_spec(invented.make_spec(budget={"gpu_hours": 3.0, "trial_seconds": 600, "long_run_minutes": 20}))
        self.assertEqual(tuner.Book(spec, []).left, 3.0 * 3600 - 2 * 2400)
        small = tuner.validate_spec(invented.make_spec(budget={"gpu_hours": 2.0, "trial_seconds": 600}))
        self.assertEqual(tuner.Book(small, []).left, 2.0 * 3600)
        self.assertIn("more than half of the budget", tuner.long_refusal(small))


class SeparationTests(unittest.TestCase):
    def test_simulated_results_are_marked_everywhere(self):
        server = invented.Server("smooth", 1)
        found, trials = invented.tune(server.spec, server.execute)
        self.assertEqual((found["evidence"], found["notice"], found["publishable"]), ("simulated", tuner.SIMULATED, False))
        self.assertIn("simulated", found["answer_version"])
        self.assertNotEqual(found["answer_version"], tuner.ANSWER_VERSIONS["measured"])
        self.assertTrue(tuner.render(found).startswith("SIMULATED. "))
        self.assertEqual({trial.evidence for trial in trials}, {"simulated"})

    def test_the_two_cannot_be_mixed(self):
        real = tuner.validate_spec(measured_spec())
        proposal = tuner.Book(real, []).next()
        with self.assertRaisesRegex(lane.HarnessError, "simulated results cannot join a measured search"):
            tuner.make_trial(real, proposal, evidence="simulated", outcome="ran", gpu_seconds=1)
        forged = replace(run_of(), evidence="measured")
        for trials in ([run_of()], [forged]):
            with self.assertRaisesRegex(lane.HarnessError, "mixes simulated and measured"):
                tuner.Book(real, trials).next()
        with self.assertRaisesRegex(lane.HarnessError, "mixes simulated and measured"):
            tuner.Book(SPEC, [forged])
        with self.assertRaisesRegex(lane.HarnessError, "belongs to another search"):
            tuner.Book(tuner.validate_spec(invented.make_spec(sessions=2)), [run_of()])
        with self.assertRaisesRegex(lane.HarnessError, "no real request"):
            tuner.performance_request(SPEC, run_of().proposal)


def schedule(requests, sessions, began):
    """Start and end times: each session takes the next conversation when it is free, and asks its questions one after another."""
    free = [began] * sessions
    for start in range(0, len(requests), 3):
        session = free.index(min(free))
        for row in requests[start:start + 3]:
            if row["outcome"] != "missing":
                row.update(started_ns=free[session], ended_ns=free[session] + int(row["total_ms"] * 10 ** 6))
                free[session] = row["ended_ns"]


def report_for(spec, proposal, late=(0, 0, 0), prompt_tokens="known", stopped=None, missing=0, open_at_once=None, **changes):
    """A report with the fields and the arithmetic of endpoint_performance.run. The opt-in test checks a real one."""
    request, _ = tuner.performance_request(spec, proposal)
    lengths = perf.known_lengths(request["workload"])["lengths"]
    requests, planned = [], [row for number in range(proposal.rounds) for row in rows(late(number) if callable(late) else late)]
    for n, row in enumerate(planned):
        if n >= len(planned) - missing:
            requests.append({"request": n, "outcome": "missing", "first_answer_ms": None, "kind": row.kind})
            continue
        requests.append({"request": n, "outcome": "answered", "first_answer_ms": row.first_answer_ms, "kind": row.kind,
                         "finish_reason": "stop", "separate_thinking": False, "inline_thinking": False, "tokens": 100, "thinking_tokens": 0,
                         "prompt_tokens": round(1.05 * lengths[n % len(lengths)]) if prompt_tokens == "known" else prompt_tokens, "reused_prompt_tokens": None, "total_ms": row.first_answer_ms + 1000})
    # Every run at its own time, with all sessions busy: each takes the next conversation as soon as it is free, and asks its questions one after another.
    for row in requests:  # a follow-up reuses most of its prompt, never more than all of it
        if "prompt_tokens" in row:
            row["reused_prompt_tokens"] = min(2400, row["prompt_tokens"] or 0) if row["kind"] == "follow_up" else min(10, row["prompt_tokens"] or 0)
    schedule(requests, open_at_once or proposal.sessions, (1_766_000_000 + 10000 * proposal.number) * 10 ** 9)
    target = request["first_answer_target_ms"]
    level = {"concurrency": proposal.sessions, "peak_pressure_level": None, "summary": perf.summarize(requests, target), "by_kind": perf.by_kind(requests, target, False), "by_round": perf.by_round(requests, target, False),
             "unexpected_reuse": perf.unexpected_reuse(requests), "shortened_prompts": perf.shortened_prompts(requests, request["workload"]), "requests": requests}
    report = {"report_version": perf.REPORT_VERSION, "experimental": True, "publishable": False, "state": "incomplete" if stopped else "complete", "stopped_by": stopped,
              "evidence_tier": "managed_local_run", "model_label": request["model"]["label"],
              "request": {**{key: request[key] for key in ("workload", "load", "reply", "limits", "first_answer_target_ms")}, "body": perf.request_body(request),
                          "model": {key: value for key, value in request["model"].items() if key != "path"},
                          "server": {key: value for key, value in request["server"].items() if key != "binary"}, "model_name_sha256": None, "slots": proposal.sessions},
              "sampler_confirmed_by_server_log": stopped is None, "workload_sha256": DIGEST, "client": {"version": "0.15.0"},
              "engine": "llama.cpp", "hardware": {"system": "Linux", "gpus": ["Test card, 595.58.03"] * len(spec["cards"]), "visible_gpus": ",".join(map(str, tuner.cards_for(spec, proposal.setup)))},
              "machine_before": {"system": "Linux"}, "machine_after": {"system": "Linux"}, "reported_server": {"build": "b1", "served_model_sha256": DIGEST, "context_tokens_per_slot": proposal.context_tokens, "slots": proposal.sessions,
                                                                                                        "chat_template_sha256": DIGEST, "gpu_layers_offloaded": 33, "gpu_layers_total": 33, "thinking_switch": True}, "runner": {"version": "0"}, "wall_seconds": 40.0 + level["summary"]["seconds_to_drain"], "levels": [level]}
    return {**report, **changes}


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.spec = tuner.validate_spec(measured_spec())
        self.setup = tuner.Setup("m-q4", "llama_cpp", "one_card")
        self.proposal = tuner.Proposal(1, "layout", self.setup, 8192, 4)

    def trial(self, report, memory="kept"):
        return tuner.trial_from_report(self.spec, self.proposal, report, cards(self.spec) if memory == "kept" else memory)

    def test_a_request_the_lane_accepts(self):
        request, environment = tuner.performance_request(self.spec, self.proposal)
        self.assertEqual(perf.validate_request(request), request)
        self.assertEqual((request["workload"], request["load"], request["server"]["context_tokens"]), ("document-chat-30-v1", {"concurrency": [4], "requests_per_level": 90}, 8192))
        self.assertEqual(environment, {"CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        _, environment = tuner.performance_request(self.spec, replace(self.proposal, setup=replace(self.setup, layout="split")))
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_refuses_what_the_lane_cannot_do(self):
        for change, reason in (({"layout": "two_copies"}, "two servers behind one address"), ({"engine": "vllm"}, "cannot start vllm"),
                               ({"cache": "reduced"}, "cache type"), ({"batch": "small"}, "batch sizes")):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, reason):
                tuner.performance_request(self.spec, replace(self.proposal, setup=replace(self.setup, **change)))
        with self.assertRaisesRegex(lane.HarnessError, "at least 6656 tokens"):
            tuner.performance_request(self.spec, replace(self.proposal, context_tokens=4096))

    def test_what_could_not_be_tested_is_listed(self):
        def execute(step):
            return tuner.trial_from_report(self.spec, step, report_for(self.spec, step), cards(self.spec, tuner.cards_for(self.spec, step.setup)))
        found, trials = invented.tune(self.spec, execute)
        self.assertEqual({trial.proposal.setup.layout for trial in trials}, {"one_card", "split"})
        self.assertEqual([(entry["name"], "two servers behind one address" in entry["reason"]) for entry in found["not_tested"]], [("m-q4 · llama_cpp · two copies", True)])
        self.assertEqual((found["evidence"], found["notice"], found["state"]), ("measured", None, "met"))
        self.assertTrue(any("not how longer documents perform" in note for note in found["not_covered"]))
        self.assertIn("needs a window of at least 6656", next(cell["reason"] for cell in found["grid"] if cell["context_tokens"] == 4096))

    def test_a_good_and_a_slow_report(self):
        good = self.trial(report_for(self.spec, self.proposal))
        self.assertEqual((good.outcome, good.cannot_pass, len(good.requests)), ("ran", None, 90))
        self.assertAlmostEqual(good.gpu_seconds, 2 * (40 + good.seconds))  # both cards were kept for it
        self.assertEqual(tuner.judge(self.spec, [good]).state, "meets_target")
        self.assertEqual(good.seconds, 36.0)  # eight rounds of four conversations, with 4.5 seconds each
        self.assertAlmostEqual(good.rate, 90 / 36)
        self.assertEqual(tuner.judge(self.spec, [self.trial(report_for(self.spec, self.proposal, (30, 0, 0)))]).state, "too_slow")

    def test_a_report_from_a_mac_is_refused(self):
        for changes in ({"machine_before": {"system": "Darwin"}}, {"machine_after": {"system": "Darwin"}}, {"machine_before": {"system": None}},
                        {"hardware": {"system": "Darwin", "gpus": [], "visible_gpus": "0"}}):
            with self.subTest(changes=changes), self.assertRaisesRegex(lane.HarnessError, "cannot have these cards"):
                self.trial(report_for(self.spec, self.proposal, **changes))

    def test_what_the_report_says_about_the_hardware_must_fit(self):
        def hardware(gpus=("Test card, 595.58.03",) * 2, visible="0"):
            return {"system": "Linux", "architecture": "x86_64", "cpus": 32, "gpus": list(gpus), "chip": None, "visible_gpus": visible}
        self.assertEqual(self.trial(report_for(self.spec, self.proposal, engine="llama.cpp", hardware=hardware())).outcome, "ran")
        for found in (hardware(("Test card, 1",)), hardware(("Other, 1", "Test card, 1")), hardware(visible="1"), hardware(visible=None)):
            with self.subTest(found=found), self.assertRaisesRegex(lane.HarnessError, "other cards"):
                self.trial(report_for(self.spec, self.proposal, hardware=found))
        with self.assertRaisesRegex(lane.HarnessError, "with llama.cpp"):
            self.trial(report_for(self.spec, self.proposal, engine="vllm"))

    def test_figures_must_follow_from_the_requests(self):
        def changed(change):
            report = report_for(self.spec, self.proposal)
            change(report["levels"][0])
            return report
        for name, change in (("a shorter drain time", lambda level: level["summary"].update(seconds_to_drain=40.0)), ("longer than the whole run", lambda level: level.update(summary=perf.summarize(level["requests"], 2000, False, 5000.0))),
                             ("another rate", lambda level: level["summary"].update(on_time_per_second=9.0)), ("no reuse", lambda level: level.update(unexpected_reuse=1)),
                             ("another answer time", lambda level: level["requests"][0].update(first_answer_ms=9000.0)), ("hidden reuse", lambda level: level["requests"][0].update(reused_prompt_tokens=2600))):
            with self.subTest(name=name), self.assertRaisesRegex(lane.HarnessError, "do not follow from its requests|longer than the whole run"):
                self.trial(changed(change))

    def readings(self, **changes):
        """The card readings of the speed report, in the shape the performance lane writes them."""
        def card(index):
            return {"card": index, "name": "Test card", "memory_total_mib": 24564, "used_before_load_mib": 100, "used_after_load_mib": 12100 if index == 0 else 100, "used_peak_mib": 12600 if index == 0 else 100,
                    "used_after_stop_mib": 100, "lowest_free_mib": 11500 if index == 0 else 24000, "ours_after_load_mib": 12000 if index == 0 else 0, "ours_peak_mib": 12500 if index == 0 else 0,
                    "not_ours_peak_mib": 100, "used_by_this_run": index == 0, "memory_attributable": True, "activity_attributable": True, "not_attributable_because": [], "busy_percent": None,
                    "power_watts": None, "temperature_c": None, "by_minute": [], "samples": 90, "largest_gap_seconds": 2.0, **(changes if index == 0 else {})}
        return {"source": "nvidia-smi", "state": "measured", "because": None, "every_seconds": 1.0, "samples": 90, "samples_without_answer": 0, "cards": [card(0), card(1)]}

    def test_readings_inside_the_report_come_before_a_separate_file(self):
        trial = self.trial(report_for(self.spec, self.proposal, card_readings=self.readings()), cards(self.spec, free=1))
        self.assertEqual((trial.outcome, trial.cards[0]["lowest_free_mb"], trial.cards[0]["added_mb"]), ("ran", 11500, 12500))
        nothing = {"source": "nvidia-smi", "state": "not_measured", "because": "nvidia_smi_missing", "every_seconds": 1.0, "samples": 0, "samples_without_answer": 3, "cards": []}
        unknown = {"memory_attributable": False, "activity_attributable": False, "ours_peak_mib": None, "not_attributable_because": ["process_owner_unknown"], "ours_after_load_mib": None, "not_ours_peak_mib": None, "used_by_this_run": None}
        with self.assertRaisesRegex(lane.HarnessError, "contradicts itself"):
            self.trial(report_for(self.spec, self.proposal, card_readings=self.readings(memory_attributable=False)))
        for section in (nothing, self.readings(**unknown), self.readings(largest_gap_seconds=11.0), self.readings(used_after_stop_mib=None)):
            trial = self.trial(report_for(self.spec, self.proposal, card_readings=section), cards(self.spec))
            self.assertEqual((trial.outcome, trial.reason), ("unusable", "no memory record for the cards"))

    def test_settings_this_module_does_not_know_are_refused(self):
        report = report_for(self.spec, self.proposal)
        report["request"].update(engine="llama.cpp", hardware={"system": "Linux"}, model_name_sha256=None)  # declared, and they change nothing here
        self.assertEqual(self.trial(report).outcome, "ran")
        for path in ((), ("server",), ("load",)):
            report = report_for(self.spec, self.proposal)
            node = report["request"]
            for key in path:
                node = node[key]
            node["cache_type"] = "q4_0"
            with self.subTest(path=path), self.assertRaisesRegex(lane.HarnessError, "another run"):
                self.trial(report)

    def test_a_report_of_something_else_is_refused(self):
        other = tuner.performance_request(self.spec, replace(self.proposal, sessions=2))[0]
        for changes in ({"report_version": "x"}, {"evidence_tier": "community_observation"}, {"simulated": True}, {"source": "simulated"}, {"evidence_class": "replayed"}, {"origin": "estimated"}, {"evidence_source": "simulation"}, {"replay": True}, {"hardware": None},
                        {"state": "incomplete"}, {"stopped_by": "interrupted"}):
            with self.subTest(changes=changes), self.assertRaises(lane.HarnessError):
                self.trial(report_for(self.spec, self.proposal, **changes))
        for key, value in (("slots", 2), ("load", other["load"]), ("first_answer_target_ms", 3000), ("model", {"label": "m-q4", "sha256": "b" * 64}),
                           ("body", {}), ("reply", {"max_tokens": 64, "thinking": False})):
            report = report_for(self.spec, self.proposal)
            report["request"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(lane.HarnessError, "another run: %s|do not follow from its requests|number of slots" % key):
                self.trial(report)
        report = report_for(self.spec, self.proposal)
        report["levels"][0]["requests"][5]["request"] = 4
        with self.assertRaisesRegex(lane.HarnessError, "every scheduled request once|do not follow from its requests"):
            self.trial(report)

    def test_the_planned_sessions_must_have_been_busy(self):
        """A client that asked one question at a time once counted as four sessions."""
        for open_at_once, kept in ((1, False), (3, False), (4, True)):
            trial = self.trial(report_for(self.spec, self.proposal, open_at_once=open_at_once))
            self.assertEqual((trial.outcome, tuner.judge(self.spec, [trial]).state == "meets_target"), ("ran", kept))
        self.assertEqual(tuner.judge(self.spec, [self.trial(report_for(self.spec, self.proposal, (30, 0, 30), open_at_once=1))]).state, "too_slow", "slow even with less to do")
        report = report_for(self.spec, self.proposal, open_at_once=1)
        level = report["levels"][0]
        for row in level["requests"][:4]:  # one short overlap of four
            row["started_ns"] = level["requests"][0]["started_ns"]
        level.update(summary=perf.summarize(level["requests"], 2000), by_kind=perf.by_kind(level["requests"], 2000, False))
        self.assertEqual((level["summary"]["peak_in_flight"], tuner.sessions_kept_busy(level["requests"])), (4, 1))
        long = replace(self.proposal, purpose="long", rounds=4)
        rows_ = report_for(self.spec, long)["levels"][0]["requests"]
        self.assertEqual(tuner.sessions_kept_busy(rows_), 4)
        for before, row in zip(rows_[269:], rows_[270:]):  # only the last round is asked one by one
            row.update(started_ns=before["ended_ns"], ended_ns=before["ended_ns"] + 10 ** 9)
        self.assertEqual(tuner.sessions_kept_busy(rows_), 1)

    def test_prompts_the_server_may_have_cut(self):
        for shortened, reason in ((3, "the server may have cut 3 prompts short"), (None, "nothing shows that the server read every prompt whole")):
            report = report_for(self.spec, self.proposal)
            level = report["levels"][0]
            for row in level["requests"][:3]:
                row.update(prompt_tokens=100, reused_prompt_tokens=min(100, row["reused_prompt_tokens"]))  # as if the start of the document had been dropped
            level.update(summary=perf.summarize(level["requests"], 2000), by_kind=perf.by_kind(level["requests"], 2000, False),
                         shortened_prompts=perf.shortened_prompts(level["requests"], "document-chat-30-v1"))
            self.assertEqual(level["shortened_prompts"], 3)
            if shortened is None:
                del level["shortened_prompts"]
            trial = self.trial(report)
            self.assertEqual((trial.outcome, trial.reason), ("unusable", reason))
        self.assertEqual(self.trial(report_for(self.spec, self.proposal, prompt_tokens=None)).outcome, "unusable")

    def test_a_long_run_slower_at_the_end_does_not_pass(self):
        proposal = replace(self.proposal, purpose="long", rounds=6)
        report = report_for(self.spec, proposal, lambda number: (0, 0, 0))
        trial = tuner.trial_from_report(self.spec, proposal, report)
        self.assertIsNone(trial.cannot_pass)
        level = report["levels"][0]
        for row in level["requests"][-90:]:
            row.update(first_answer_ms=1600.0, total_ms=2600.0)
        schedule(level["requests"], 4, level["requests"][0]["started_ns"])
        level.update(summary=perf.summarize(level["requests"], 2000), by_kind=perf.by_kind(level["requests"], 2000, False), by_round=perf.by_round(level["requests"], 2000, False))
        trial = tuner.trial_from_report(self.spec, proposal, report)
        self.assertIn("the last round was clearly slower than the first", trial.cannot_pass)
        self.assertEqual(tuner.judge_long(self.spec, trial).state, "unresolved")

    def test_an_unconfirmed_sampler_and_impossible_times(self):
        trial = self.trial(report_for(self.spec, self.proposal, sampler_confirmed_by_server_log=False))
        self.assertEqual((trial.outcome, trial.reason), ("unusable", "the server's log does not confirm the sampler"))
        report = report_for(self.spec, self.proposal)
        level = report["levels"][0]
        level["requests"][1]["ended_ns"] = level["requests"][1]["started_ns"] - 100
        level.update(summary=perf.summarize(level["requests"], 2000), by_kind=perf.by_kind(level["requests"], 2000, False))
        with self.assertRaisesRegex(lane.HarnessError, "do not follow from its requests"):
            self.trial(report)

    def test_a_run_on_the_processor_or_without_a_memory_record_counts_for_nothing(self):
        for server in ({"gpu_layers_offloaded": None, "gpu_layers_total": None}, {"gpu_layers_offloaded": 20, "gpu_layers_total": 33}):
            trial = self.trial(report_for(self.spec, self.proposal, reported_server=server))
            self.assertEqual((trial.outcome, trial.reason), ("unusable", "part of the model did not run on a GPU"))
        self.assertEqual(self.trial(report_for(self.spec, self.proposal), None).outcome, "unusable")
        self.assertEqual(self.trial(report_for(self.spec, self.proposal), cards(self.spec, added=0)).outcome, "unusable")

    def test_short_requests_and_unreported_lengths_cannot_pass(self):
        for tokens in (2499, None):
            trial = self.trial(report_for(self.spec, self.proposal, prompt_tokens=tokens))
            self.assertEqual(tuner.judge(self.spec, [trial]).state, "unresolved")

    def test_early_stops(self):
        self.assertEqual(self.trial(report_for(self.spec, self.proposal, stopped="server_exited")).outcome, "server_died")
        full = tuner.trial_from_report(self.spec, self.proposal, report_for(self.spec, self.proposal, stopped="server_exited"), cards(self.spec), "CUDA error: out of memory")
        self.assertEqual(full.outcome, "out_of_memory")
        for reason in ("interrupted", "client_failed", "memory_pressure_critical"):  # these say nothing about the server
            self.assertEqual(self.trial(report_for(self.spec, self.proposal, stopped=reason)).outcome, "unusable")
        cut = self.trial(report_for(self.spec, self.proposal, stopped="wall_time_limit", missing=9))
        self.assertEqual((cut.outcome, tuner.judge(self.spec, [cut]).state), ("ran", "unresolved"))
        slow = self.trial(report_for(self.spec, self.proposal, (20, 0, 20), stopped="wall_time_limit", missing=9))
        self.assertEqual(tuner.judge(self.spec, [slow]).state, "too_slow", "enough answers were already late")

    def test_thinking_mixed_into_the_answer_cannot_be_timed(self):
        report = report_for(self.spec, self.proposal)
        level = report["levels"][0]
        level["requests"][7]["inline_thinking"] = True
        level.update(summary=perf.summarize(level["requests"], 2000), by_kind=perf.by_kind(level["requests"], 2000, False))
        trial = self.trial(report)
        self.assertEqual(trial.outcome, "unusable")
        self.assertIn("mix thinking", trial.reason)

    def test_a_server_that_never_started(self):
        full = tuner.trial_without_report(self.spec, self.proposal, "alloc_tensor_range: failed to allocate CUDA0 buffer of size 99")
        self.assertEqual((full.outcome, full.gpu_seconds), ("out_of_memory", 2 * 762))  # the whole limit, because the time is unknown
        self.assertEqual(tuner.trial_without_report(self.spec, self.proposal, "could not load model").outcome, "did_not_start")
        self.assertEqual(tuner.trial_without_report(self.spec, replace(self.proposal, sessions=1), "").gpu_seconds, 2 * 2562)
        self.assertEqual(tuner.trial_without_report(self.spec, replace(self.proposal, purpose="long", rounds=12), "").gpu_seconds, 2 * 2400)

    def test_a_complete_run_with_missing_records_counts_for_nothing(self):
        trial = self.trial(report_for(self.spec, self.proposal, (20, 0, 20), missing=9))
        self.assertEqual((trial.outcome, trial.reason), ("unusable", "the client's records are incomplete"))

    def test_the_time_limit_grows_for_fewer_sessions(self):
        limits = [tuner.performance_request(self.spec, replace(self.proposal, sessions=sessions))[0]["limits"]["wall_seconds"] for sessions in (1, 2, 4, 8)]
        self.assertEqual(limits, [2562, 1362, 762, 762])  # 600 seconds for four sessions, and 162 to read the documents

    def test_contracts_grow_with_the_window(self):
        def contracts(longest, reply=512, **changes):
            return tuner.validate_spec(measured_spec(workload=tuner.CONTRACTS, requests={"longest_tokens": longest, "reply_tokens": reply, "thinking": False}, **changes))
        self.assertEqual([tuner.target_cell(contracts(longest))[0] for longest in (2900, 3000, 6500, 13900, 14000, 29000)], [4096, 8192, 8192, 16384, 32768, 32768])
        with self.assertRaisesRegex(lane.HarnessError, "at most about 29034 tokens"):
            contracts(30000)
        with self.assertRaisesRegex(lane.HarnessError, "a reply of 513 tokens is too long for contract-chat: its requests fill each window up to the last 512"):
            contracts(2000, 513)
        spec = contracts(6500)
        for context, name, limit in ((8192, "contract-chat-30-8k-v1", 945), (16384, "contract-chat-30-16k-v1", 1347), (32768, "contract-chat-30-32k-v1", 2067)):
            request, _ = tuner.performance_request(spec, replace(self.proposal, context_tokens=context))
            self.assertEqual((request["workload"], request["limits"]["wall_seconds"]), (name, limit))
        self.assertEqual([tuner.request_tokens(spec, context) for context in (8192, 16384)], [6500, 8193], "a request that a smaller window holds says nothing about a larger one")
        self.assertIn("more than half", tuner.long_refusal(contracts(29000)))  # four rounds of the longest contracts
        self.assertIsNone(tuner.long_refusal(contracts(29000, budget={"gpu_hours": 8.0, "trial_seconds": 600})))

    def test_the_workload_table_fits_the_workload_files(self):
        for window, (name, longest, total) in tuner.WORKLOADS[tuner.CONTRACTS].items():
            found = lane._load(lane._resources() / "workloads" / (name + ".json"))
            self.assertEqual((found["window_tokens"], found["request_tokens"]["longest"], found["request_tokens"]["all"]), (window, longest, total))
        self.assertEqual(set(perf.CHATS) - {name for choices in tuner.WORKLOADS.values() for name, _, _ in choices.values()}, {"contract-chat-30-4k-v1"})  # held one contract twice

    def test_a_long_run_on_one_server_start(self):
        proposal = replace(self.proposal, purpose="long", rounds=12)
        request, _ = tuner.performance_request(self.spec, proposal)
        self.assertEqual((request["load"], request["limits"]["wall_seconds"]), ({"concurrency": [4], "requests_per_level": 1080}, 2400))
        section = self.readings(activity_attributable=False, not_attributable_because=["another_program_computing"])
        warm = report_for(self.spec, proposal, lambda number: (9, 0, 9) if number >= 9 else (0, 0, 0), card_readings=section)
        start = warm["levels"][0]["requests"][0]["started_ns"]
        section["cards"][0].update(temperature_c={"mean": 60.0, "peak": 80.0}, by_minute=[
            {"started_ns": start + minute * 60 * 10 ** 9, "samples": 60, "busy_percent": None, "power_watts": None, "temperature_c": 40.0 + 2 * minute} for minute in range(20)])
        trial = tuner.trial_from_report(self.spec, proposal, warm)
        last = (warm["levels"][0]["requests"][-270]["started_ns"] - start) // (60 * 10 ** 9)  # the minute in which the last part began
        self.assertGreater(last, 0)
        self.assertEqual((trial.outcome, len(trial.requests), trial.cards[0]["temperatures_c"], trial.cards[0]["shared_activity"]), ("ran", 1080, [40.0, 40.0 + 2 * last, 78.0], True))
        self.assertIn("in the last part", tuner.judge_long(self.spec, trial).reason)
        text = tuner.render(tuner.answer(self.spec, [trial]))
        self.assertIn("card 0: 40, %d, 78 C in" % (40 + 2 * last) + " the first minute, when the last part began, and at the end, partly another program's", text)
        self.assertIn("cannot all be called this server's, and speed may suffer from what else ran: card 0 in run 1 (another_program_computing)", text)
        with self.assertRaisesRegex(lane.HarnessError, "another run: limits, load"):
            self.trial(warm)
        warm["levels"][0]["by_round"][11]["on_time"] = 90
        with self.assertRaisesRegex(lane.HarnessError, "do not follow from its requests"):
            tuner.trial_from_report(self.spec, proposal, warm)

    def test_a_reduced_cache_that_cannot_be_tried_is_listed(self):
        spec = tuner.validate_spec(measured_spec(options={"layouts": ["one_card"], "caches": ["native", "reduced"], "batches": ["standard"]}))
        found, _ = invented.tune(spec, lambda step: tuner.trial_without_report(spec, step, "CUDA error: out of memory"))
        self.assertEqual([(entry["name"], entry["reason"]) for entry in found["not_tested"]], [("m-q4 · llama_cpp · one card · reduced cache", "the performance lane cannot set the cache type yet")])
        self.assertIn("reduced cache: the performance lane cannot set the cache type yet", tuner.render(found))

    def test_the_same_report_cannot_count_twice(self):
        trial = self.trial(report_for(self.spec, self.proposal))
        with self.assertRaisesRegex(lane.HarnessError, "counted twice"):
            tuner.Book(self.spec, [trial, replace(trial, proposal=replace(self.proposal, number=2))])
        edited = self.trial(report_for(self.spec, self.proposal, wall_seconds=130.0, client={"version": "other"}))  # other notes on the same requests
        with self.assertRaisesRegex(lane.HarnessError, "counted twice"):
            tuner.Book(self.spec, [trial, replace(edited, proposal=replace(self.proposal, number=2))])
        moved = report_for(self.spec, self.proposal)
        for row in moved["levels"][0]["requests"]:
            row.update(started_ns=row["started_ns"] + 1, ended_ns=row["ended_ns"] + 1)
        with self.assertRaisesRegex(lane.HarnessError, "began before an earlier run had ended"):
            tuner.Book(self.spec, [trial, replace(self.trial(moved), proposal=replace(self.proposal, number=2))])


def swap(rows_, one, other):
    """Exchange the times of two requests."""
    for key in ("started_ns", "ended_ns"):
        rows_[one][key], rows_[other][key] = rows_[other][key], rows_[one][key]


def recount(report):
    """Rebuild the figures of a changed report, as a forger would."""
    level = report["levels"][0]
    level.update(summary=perf.summarize(level["requests"], 2000), by_kind=perf.by_kind(level["requests"], 2000, False),
                 by_round=perf.by_round(level["requests"], 2000, False), shortened_prompts=perf.shortened_prompts(level["requests"], report["request"]["workload"]))
    return report


class ContradictionTests(unittest.TestCase):
    """Reports whose own fields contradict what was asked or each other. Each of these once gave a four-session "met"."""

    def setUp(self):
        self.spec = tuner.validate_spec(measured_spec())
        self.proposal = tuner.Proposal(1, "layout", tuner.Setup("m-q4", "llama_cpp", "one_card"), 8192, 4)

    def outcome(self, change):
        report = report_for(self.spec, self.proposal)
        change(report)
        try:
            trial = tuner.trial_from_report(self.spec, self.proposal, report, cards(self.spec))
        except lane.HarnessError as error:
            return "refused: %s" % error
        return tuner.judge(self.spec, [trial]).state

    def test_none_of_them_passes(self):
        def rows_(report):
            return report["levels"][0]["requests"]

        def each(name, value):
            return lambda report: [row.update({name: value}) for row in rows_(report)] and recount(report)
        cases = {
            "server failure on a complete run": lambda report: report.update(server_failure="server_exited"),
            "layers of -1": lambda report: report["reported_server"].update(gpu_layers_total=-1, gpu_layers_offloaded=-1),
            "layers of true": lambda report: report["reported_server"].update(gpu_layers_total=True, gpu_layers_offloaded=True),
            "more tokens than allowed": each("tokens", 513),
            "an ending the lane calls failed": each("finish_reason", "error"),
            "shortened prompts false": lambda report: report["levels"][0].update(shortened_prompts=False),
            "concurrency 4.0": lambda report: report["levels"][0].update(concurrency=4.0),
            "an answer after its request ended": lambda report: rows_(report)[0].update(ended_ns=rows_(report)[0]["started_ns"] + 1),
            "a run far over its time limit": lambda report: report.update(wall_seconds=report["request"]["limits"]["wall_seconds"] + 10000),
            "a negative run time": lambda report: report.update(wall_seconds=-1),
            "no stopped_by": lambda report: report.pop("stopped_by"),
            "a cached reply": lambda report: rows_(report)[0].update(response_cached=True),
            "a cached source": lambda report: report.update(source="cached"),
            "a padded replayed source": lambda report: report.update(source=" replayed "),
            "99 slots": lambda report: report["reported_server"].update(slots=99),
            "16 tokens per slot": lambda report: report["reported_server"].update(context_tokens_per_slot=16),
            "another model label": lambda report: report.update(model_label="other"),
            "a simulated flag hidden by a second spelling": lambda report: report.update(simulated=True, Simulated=False),
            "client errors on a complete run": lambda report: report.update(client_errors=["TimeoutError"]),
            "an answer cut off early": lambda report: rows_(report)[0].update(cut_off_early=True),
            "a first token after the request ended": lambda report: rows_(report)[0].update(first_token_ms=50000.0),
            "a reply longer than its request": lambda report: rows_(report)[0].update(total_ms=50000.0) and None or recount(report),
            "negative thinking tokens": lambda report: rows_(report)[0].update(thinking_tokens=-111) or recount(report),
            "more requests open than the client had sessions": lambda report: [row.update(started_ns=rows_(report)[0]["started_ns"] + n // 8 * 1500 * 10 ** 6,
                                                                                             ended_ns=rows_(report)[0]["started_ns"] + (n // 8 + 1) * 1500 * 10 ** 6)
                                                                                  for n, row in enumerate(rows_(report))] and recount(report),
            "an answer of zero tokens": lambda report: rows_(report)[0].update(tokens=0) or recount(report),
            "more reused than read": lambda report: rows_(report)[1].update(reused_prompt_tokens=rows_(report)[1]["prompt_tokens"] + 1) or recount(report),
            "a follow-up before its question's answer": lambda report: swap(rows_(report), 0, 1) or recount(report),
            "a follow-up beside another conversation's question": lambda report: swap(rows_(report), 1, 3) or recount(report),
            "a string for a flag": lambda report: rows_(report)[0].update(separate_thinking="false"),
            "more thinking than the whole reply": lambda report: [row.update(thinking_tokens=9999) for row in rows_(report)] and recount(report),
        }
        self.assertEqual(self.outcome(lambda report: None), "meets_target")
        for name, change in cases.items():
            with self.subTest(name=name):
                self.assertNotEqual(self.outcome(change), "meets_target")

    def test_missing_usage_and_handoffs_are_fine(self):
        def handoff(report):  # the next question starts the moment the last answer ends
            rows_ = report["levels"][0]["requests"]
            rows_[1].update(started_ns=rows_[0]["ended_ns"])
        self.assertEqual(self.outcome(handoff), "meets_target")
        self.assertEqual(self.outcome(lambda report: [row.update(tokens=None) for row in report["levels"][0]["requests"]] and recount(report)), "meets_target")

    def test_idle_time_is_not_time_under_load(self):
        """Four rounds take about two minutes. Spreading them out or naming a long drain once passed for 20 minutes."""
        spec, proposal = self.spec, replace(self.proposal, purpose="long", rounds=4)

        def warm(change, rounds=4):
            asked = replace(proposal, rounds=rounds)
            report = report_for(spec, asked)
            change(report)
            level = report["levels"][0]
            report["wall_seconds"] = 40 + level["summary"]["seconds_to_drain"]
            trial = tuner.trial_from_report(spec, asked, report, cards(spec))
            return trial, tuner.judge_long(spec, trial)

        def drain(report):
            level = report["levels"][0]
            level["summary"] = perf.summarize(level["requests"], 2000, False, 1200.0)

        def gap(seconds):
            def move(report):
                for row in report["levels"][0]["requests"][180:]:
                    row.update(started_ns=row["started_ns"] + seconds * 10 ** 9, ended_ns=row["ended_ns"] + seconds * 10 ** 9)
                recount(report)
            return move
        trial, verdict = warm(drain)
        self.assertLess(trial.loaded_seconds, 200)
        self.assertIn("the long run lasted only 2 minutes", verdict.reason)
        shown = tuner.answer(spec, [trial])
        self.assertEqual(round(shown["long_runs"][0]["minutes_under_load"]), 2, "the drain is not time under load")
        self.assertIn("2 minutes under load", tuner.render(shown))
        self.assertGreater(trial.seconds, 1000, "elapsed time still counts for rates and the budget")
        for seconds in (1100, 650, 11):
            trial, verdict = warm(gap(seconds))
            self.assertIn("no request was open for %d seconds" % seconds, verdict.reason)
        self.assertEqual(warm(gap(9))[1].reason, "the long run lasted only 2 minutes")  # a short pause is no rest, but still short
        trial, verdict = warm(lambda report: None, rounds=36)  # 20 minutes without a pause
        self.assertGreater(trial.loaded_seconds, 1200)
        self.assertIsNone(verdict)

    def test_missing_optional_clock_readings_are_fine(self):
        def drop(report):
            for row in report["levels"][0]["requests"]:
                row.pop("total_ms")
                row["first_token_ms"] = None
            recount(report)
        self.assertEqual(self.outcome(drop), "meets_target")
        self.assertEqual(self.outcome(lambda report: [row.update(first_token_ms=row["first_answer_ms"]) for row in report["levels"][0]["requests"]]), "meets_target")

    def test_a_reused_prompt_prefix_is_not_a_cached_reply(self):
        self.assertEqual(self.outcome(lambda report: report["levels"][0]["requests"][1].update(cached_tokens=2400)), "meets_target")

    def test_two_at_a_time_with_one_burst_of_four_is_not_four_sessions(self):
        report = report_for(self.spec, self.proposal, open_at_once=2)
        rows_ = report["levels"][0]["requests"]
        for row in (rows_[3], rows_[6], rows_[9]):  # four conversations open together once, at the start
            length = row["ended_ns"] - row["started_ns"]
            row.update(started_ns=rows_[0]["started_ns"], ended_ns=rows_[0]["started_ns"] + length)
        recount(report)
        self.assertEqual(perf.peak_in_flight(rows_), 4)
        self.assertLess(tuner.sessions_kept_busy(rows_), 4)
        self.assertNotEqual(tuner.judge(self.spec, [tuner.trial_from_report(self.spec, self.proposal, report, cards(self.spec))]).state, "meets_target")
        honest = report_for(self.spec, self.proposal)["levels"][0]["requests"]
        took = max(row["ended_ns"] for row in honest) - min(row["started_ns"] for row in honest)
        average = sum(row["ended_ns"] - row["started_ns"] for row in honest) / took
        self.assertGreater(average, 3.7)  # an honest four-session run
        self.assertEqual(tuner.sessions_kept_busy(honest), 4)

    def test_genuine_stops_still_count(self):
        died = report_for(self.spec, self.proposal, stopped="server_exited", server_failure="server_exited")
        self.assertEqual(tuner.trial_from_report(self.spec, self.proposal, died, cards(self.spec)).outcome, "server_died")
        slow = report_for(self.spec, self.proposal, (20, 0, 20), stopped="wall_time_limit", missing=9)
        self.assertEqual(tuner.judge(self.spec, [tuner.trial_from_report(self.spec, self.proposal, slow, cards(self.spec))]).state, "too_slow")


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.runs, self.payload = self.work / "runs", measured_spec()
        (self.work / "spec.json").write_text(json.dumps(self.payload))
        self.spec = tuner.validate_spec(self.payload)

    def run_cli(self, action, *extra, spec="spec.json"):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["endpoint-tune", action, "--spec", str(self.work / spec), "--runs", str(self.runs), *extra])
        return code, out.getvalue(), err.getvalue()

    def finish(self, number, memory=True, **options):
        folder = self.runs / ("%03d" % number)
        saved = json.loads((folder / "proposal.json").read_text())["proposal"]
        proposal = tuner.Proposal(**{**saved, "setup": tuner.Setup(**saved["setup"])})
        (folder / "speed").mkdir()
        (folder / "speed/report.json").write_text(json.dumps(report_for(self.spec, proposal, **options)))
        if memory:
            (folder / "cards.json").write_text(json.dumps({"cards_version": tuner.CARDS_VERSION, "source": "nvidia-smi", "report_sha256": lane._sha256_file(folder / "speed/report.json"), "cards": cards(self.spec, tuner.cards_for(self.spec, proposal.setup))}))

    def test_a_whole_search_by_hand(self):
        code, out, _ = self.run_cli("plan")
        first = json.loads(out)
        self.assertEqual((code, first["next"]["purpose"]), (0, "layout"))
        perf.validate_request(json.loads((self.runs / "001/request.json").read_text()))
        words = shlex.split(first["command"])
        self.assertEqual(words[:7], ["env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=0", "infergrade", "endpoint-performance", "--request-file", str(self.runs / "001/request.json")])
        self.assertEqual(self.run_cli("plan")[1], out, "a planned run without a result is offered again")
        for number in range(1, 40):
            self.finish(number)
            planned = json.loads(self.run_cli("plan")[1])
            if planned["next"] is None:
                break
        self.assertEqual(planned["stopped_by"], "finished")
        code, out, _ = self.run_cli("report")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("Answer: the target is met, also at the end of a long run."))
        self.assertIn("Recommended: m-q4", out)
        self.assertNotIn("SIMULATED", out)
        self.assertRegex(out, "Repeat it with: env .*/00[0-9]/request.json --output NEW_FOLDER")
        code, out, _ = self.run_cli("report", "--json")
        self.assertEqual(json.loads(out)["answer_version"], tuner.ANSWER_VERSIONS["measured"])

    def test_short_tests_alone_are_no_answer(self):
        (self.work / "spec.json").write_text(json.dumps(measured_spec(budget={"gpu_hours": 2.0, "trial_seconds": 600})))
        self.spec = tuner.validate_spec(measured_spec(budget={"gpu_hours": 2.0, "trial_seconds": 600}))
        for number in range(1, 40):
            if json.loads(self.run_cli("plan")[1])["next"] is None:
                break
            self.finish(number)
        code, out, _ = self.run_cli("report")
        self.assertEqual(code, 3)
        self.assertTrue(out.startswith("Answer: the target is met in short tests only. Long use was not tested."))
        self.assertIn("no long run: it could take 1.3 GPU-hours, more than half of the budget", out)
        self.assertNotIn("ecommend", out)

    def test_each_window_of_one_workload_is_its_own_protocol(self):
        self.payload = measured_spec(workload=tuner.CONTRACTS, requests={"longest_tokens": 2500, "reply_tokens": 512, "thinking": False})
        self.spec = tuner.validate_spec(self.payload)
        (self.work / "spec.json").write_text(json.dumps(self.payload))
        seen = set()
        for number in range(1, 40):
            if json.loads(self.run_cli("plan")[1])["next"] is None:
                break
            name = json.loads((self.runs / ("%03d" % number) / "request.json").read_text())["workload"]
            seen.add(name)
            self.finish(number, workload_sha256=lane._digest(name))
        self.assertGreater(len(seen), 1)
        self.assertEqual(self.run_cli("report")[0], 0)

    def test_without_a_memory_record_there_is_no_answer(self):
        for number in (1, 2, 3):
            self.assertIsNotNone(json.loads(self.run_cli("plan")[1])["next"])
            self.finish(number, memory=False)
        self.assertEqual(json.loads(self.run_cli("plan")[1])["stopped_by"], "runs_do_not_count")
        code, out, _ = self.run_cli("report")
        self.assertEqual(code, 3)
        self.assertIn("Answer: unresolved.", out)
        self.assertIn("  No start gave a result.", out)

    def test_results_cannot_be_left_out_or_borrowed(self):
        for number in (1, 2):
            self.run_cli("plan")
            self.finish(number)
        (self.runs / "001").rename(self.work / "kept")
        self.assertIn("without gaps", self.run_cli("report")[2])
        (self.work / "kept").rename(self.runs / "001")
        (self.work / "other.json").write_text(json.dumps({**self.payload, "sessions": 2}))
        self.assertIn("another specification", self.run_cli("report", spec="other.json")[2])
        path, memory = self.runs / "002/speed/report.json", self.runs / "002/cards.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "workload_sha256": "b" * 64}))
        self.assertIn("must come from nvidia-smi and name the SHA-256 of the report beside it", self.run_cli("report")[2])
        memory.write_text(json.dumps({**json.loads(memory.read_text()), "report_sha256": lane._sha256_file(path)}))
        code, _, err = self.run_cli("report")
        self.assertEqual(code, 2)
        self.assertIn("another version of the test", err)

    def test_a_server_that_never_came_up_left_only_its_log(self):
        self.run_cli("plan")
        (self.runs / "001/speed/private").mkdir(parents=True)
        (self.runs / "001/speed/private/server.log").write_text("error: could not load model")
        self.assertIn("Failed starts: m-q4 · llama_cpp · one card, 4 sessions at 8192 tokens: 1 never came up of one start", self.run_cli("report")[1])

    def test_a_server_that_ran_out_of_memory_left_only_its_log(self):
        self.run_cli("plan")
        private = self.runs / "001/speed/private"
        private.mkdir(parents=True)
        (private / "server.log").write_text("ggml: CUDA error: out of memory")
        self.assertEqual(json.loads(self.run_cli("plan")[1])["next"]["setup"]["layout"], "split")
        self.assertIn("memory limit (the server ran out of memory)", self.run_cli("report")[1])

    def test_simulated_specifications_are_refused(self):
        (self.work / "spec.json").write_text(json.dumps(invented.make_spec()))
        for action in ("plan", "report"):
            code, _, err = self.run_cli(action)
            self.assertEqual((code, "measured runs only" in err), (2, True))


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealReportTests(unittest.TestCase):
    """Real AIPerf against a stand-in server. It proves the link between the two programs, and nothing about speed."""

    def test_a_real_report_is_read_and_a_stand_in_cannot_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            made = make_request(work)
            spec = measured_spec(engines={"llama_cpp": {key: made["server"][key] for key in ("binary", "binary_sha256")}})
            spec["models"][0].update(made["model"])
            spec = tuner.validate_spec(spec)
            proposal = tuner.Book(spec, []).next()
            request, environment = tuner.performance_request(spec, proposal)
            with mock.patch.dict(os.environ, environment), mock.patch.object(lane, "readiness_problem", return_value=None), \
                    mock.patch.object(lane, "competing_benchmark", return_value=False):
                report = perf.run(request, work / "out", lane.default_cache())
            self.assertEqual(report["state"], "complete")
            found = json.loads((work / "out/report.json").read_text())
            if found["machine_before"]["system"] == "Darwin":
                with self.assertRaisesRegex(lane.HarnessError, "cannot have these cards"):
                    tuner.trial_from_report(spec, proposal, found, cards(spec))
            # From here on as if the stand-in had run on a machine with the cards of the specification.
            found.update(machine_before={"system": "Linux"}, machine_after={"system": "Linux"}, hardware={"system": "Linux", "gpus": ["Test card, 1"] * 2, "visible_gpus": "0"})
            found.pop("card_readings", None)
            self.assertGreater(found["levels"][0]["requests"][0]["started_ns"], 1_700_000_000 * 10 ** 9, "start times must be dates, or copies could not be told apart")
            trial = tuner.trial_from_report(spec, proposal, found, cards(spec))
            self.assertEqual((trial.outcome, len(trial.requests), sum(row.on_time for row in trial.requests)), ("ran", 90, 90))
            self.assertEqual(trial.cannot_pass, "the longest request had 5 tokens, not 2500")
            self.assertEqual(tuner.judge(spec, [trial]).state, "unresolved")


if __name__ == "__main__":
    unittest.main()
