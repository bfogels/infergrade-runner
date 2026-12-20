"""The endpoint tuner: its decision rules, its search against invented servers, and its link to real reports."""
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


def run_of(setup=ONE, cell=HERE, purpose="layout", number=1, spec=SPEC, seconds=100.0, used=None, free=9000, **options):
    """One simulated run. The target is 95% within 1,500 ms."""
    settings = {"evidence": "simulated", "outcome": "ran", "gpu_seconds": 280, "requests": options.pop("requests", rows()), "seconds": seconds,
                "longest_request_tokens": cell[0] - 512, "unexpected_reuse": 0, "cards": cards(spec, used or tuner.cards_for(spec, setup), free=free)}
    return tuner.make_trial(spec, tuner.Proposal(number, purpose, setup, *cell), **{**settings, **options})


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
        with self.assertRaisesRegex(lane.HarnessError, "at most about 2700 tokens, so it cannot show how a server handles requests of 15360"):
            tuner.validate_spec(spec)

    def test_the_window_holds_the_longest_request_and_its_reply(self):
        self.assertEqual(tuner.target_cell(SPEC), (16384, 4))
        self.assertEqual(tuner.target_cell(tuner.validate_spec(measured_spec())), (8192, 4))  # this workload asks for at least 6,144 plus the reply
        with self.assertRaisesRegex(lane.HarnessError, "goes up to 32768"):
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
        most = 30 * tuner.STARTS[1]  # questions of one kind a finalist can be asked
        self.assertLessEqual(tuner.at_most(0, most, 0.02), tuner.PASS_RISK, "98% can be confirmed")
        self.assertGreater(tuner.at_most(0, most, 0.01), tuner.PASS_RISK, "99% cannot, so it is refused")

    def test_one_run_is_enough_only_far_from_the_target(self):
        for expected, requests in (
                ("meets_target", rows()), ("meets_target", rows((1, 0, 0))), ("unresolved", rows((1, 1, 0))),  # two late answers of 90 could be a 5% problem
                ("meets_target", rows(fast_ms=1200.0)), ("unresolved", rows(fast_ms=1201.0)),  # within 80% of the target, or closer
                ("unresolved", rows((6, 0, 0), late_ms=1640.0)), ("too_slow", rows((6, 0, 0), late_ms=1660.0)),  # late by less or more than 10%
                ("unresolved", rows((5, 0, 0)))):
            with self.subTest(expected=expected):
                self.assertEqual(self.state(run_of(requests=requests))[0], expected)

    def test_a_cached_follow_up_cannot_hide_slow_first_questions(self):
        spec = tuner.validate_spec(invented.make_spec(target={"first_answer_ms": 1500, "share": 0.85}))
        requests = rows((10, 0, 0))
        self.assertGreater(sum(row.on_time for row in requests) / 90, 0.85)
        verdict = tuner.judge(spec, [run_of(spec=spec, requests=requests)])
        self.assertEqual((verdict.state, verdict.reason), ("too_slow", "10 of 30 first questions were late or unanswered"))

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
                                ("reused text in 3", {"unexpected_reuse": 3}), ("did not say what it reused", {"unexpected_reuse": None})):
            with self.subTest(reason=reason):
                state, why = self.state(run_of(**options))
                self.assertEqual(state, "unresolved")
                self.assertIn(reason, why)
                self.assertEqual(self.state(run_of(requests=rows((30, 0, 0)), **options))[0], "too_slow")

    def test_a_server_that_died_once_never_passes(self):
        good = [run_of(number=n, purpose="confirm") for n in range(1, 6)]
        self.assertEqual(self.state(*good)[0], "meets_target")
        self.assertEqual(self.state(*good, run_of(outcome="server_died", requests=())), ("unresolved", "the server died in 1 of 6 starts"))

    def test_quality_counts_only_for_a_setup_that_is_fast_enough(self):
        self.assertEqual(self.state(run_of(), quality="loss")[0], "quality_loss")
        self.assertEqual(self.state(run_of(requests=rows((30, 0, 0))), quality="loss")[0], "too_slow")
        self.assertEqual(self.state(run_of(), quality="unresolved")[0], "meets_target")


class SearchTests(unittest.TestCase):
    def search(self, execute, spec=None, quality=None):
        return tuner.tune(spec or invented.make_spec(), execute, quality)

    def answers(self, rule, **changes):
        """A noiseless server: rule(setup, context, sessions) gives late answers per kind, seconds, or an outcome."""
        spec = tuner.validate_spec(invented.make_spec(**changes))

        def execute(step):
            found = rule(step.setup, step.context_tokens, step.sessions)
            if isinstance(found, str):
                result = run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, spec, outcome=found, requests=())
            else:
                result = run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, spec, seconds=found[1], requests=rows(found[0]))
            return result
        return self.search(execute, spec)

    def test_layouts_first_then_fresh_starts_in_alternating_order(self):
        seconds = {"one_card": 100, "two_copies": 90, "split": 200}
        found, trials = self.answers(lambda setup, context, sessions: ((0, 0, 0), seconds[setup.layout]) if sessions <= 4 and context <= 16384 else ((30, 0, 30), 100))
        steps = [(trial.proposal.purpose, trial.proposal.setup.layout) for trial in trials]
        self.assertEqual(steps[:3], [("layout", "one_card"), ("layout", "two_copies"), ("layout", "split")])
        self.assertEqual(steps[3:9], [("confirm", name) for name in ("two_copies", "one_card", "one_card", "two_copies", "two_copies", "one_card")])
        self.assertEqual((found["state"], found["recommended"]["setup"]["layout"], found["recommended"]["starts"]), ("met", "two_copies", 3))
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
        tested = {(t.proposal.context_tokens, t.proposal.sessions) for t in trials if t.proposal.setup == tuner.Setup(**found["recommended"]["setup"])}
        self.assertEqual({(cell["context_tokens"], cell["sessions"]) for cell in found["grid"] if cell["state"] != "untested"}, tested)
        self.assertEqual(len(found["grid"]), 16)
        self.assertNotIn((32768, 8), tested, "a harder point than one that ran out of memory is not tried")

    def test_an_exhausted_budget_is_unresolved_and_never_exceeded(self):
        for hours in (0.1, 0.5, 0.8, 1.5):
            found, trials = self.answers(lambda *_: ((0, 0, 0), 100), budget={"gpu_hours": hours, "trial_seconds": 600})
            self.assertEqual(found["stopped_by"], "budget_spent")
            self.assertLessEqual(found["budget"]["used_gpu_hours"], hours)
            self.assertEqual(found["state"], "met" if hours > 0.5 else "unresolved", hours)
            self.assertEqual(found["recommended"] is None, hours <= 0.5)
        slow, _ = self.answers(lambda *_: ((30, 30, 30), 100), budget={"gpu_hours": 0.5, "trial_seconds": 600})
        self.assertEqual(slow["state"], "unresolved", "layouts that were not tried leave the question open")

    def test_only_the_limit_that_binds_is_tuned(self):
        _, trials = self.answers(lambda setup, *_: ((0, 0, 0), 100) if setup.cache == "reduced" else "out_of_memory")
        tuned = {trial.proposal.setup for trial in trials if trial.proposal.purpose == "tune"}
        self.assertEqual({(setup.cache, setup.batch) for setup in tuned}, {("reduced", "standard")})
        _, trials = self.answers(lambda setup, context, sessions: ((0, 0, 0), 100) if setup.batch == "small" or sessions == 1 else ((30, 0, 30), 100))
        self.assertEqual({(t.proposal.setup.cache, t.proposal.setup.batch) for t in trials if t.proposal.purpose == "tune"}, {("native", "small")})
        _, trials = self.answers(lambda *_: ((30, 0, 30), 100))
        self.assertFalse([t for t in trials if t.proposal.purpose == "tune"], "a setup that is slow with one session is not waiting for others")

    def test_below_the_target_when_nothing_meets_it(self):
        found, _ = self.answers(lambda setup, context, sessions: ((0, 0, 0), 100) if sessions == 1 else ((30, 0, 30), 100))
        self.assertEqual((found["state"], found["recommended"]["sessions"]), ("met_below_target", 1))
        self.assertTrue(any("not the load you asked for" in note for note in found["notes"]))
        found, _ = self.answers(lambda setup, context, sessions: ((0, 0, 0), 100) if context <= 8192 else ((30, 0, 30), 100))
        self.assertEqual((found["state"], found["recommended"]["context_tokens"], found["recommended"]["sessions"]), ("met_below_target", 8192, 4))
        found, _ = self.answers(lambda *_: ((30, 30, 30), 100), budget={"gpu_hours": 20.0, "trial_seconds": 600})
        self.assertEqual((found["state"], found["recommended"]), ("not_met", None))

    def test_a_pass_where_less_load_failed_is_repeated(self):
        book = tuner.Book(SPEC, [run_of(cell=(16384, 2), requests=rows((30, 0, 0))), run_of(number=2), *(run_of(s, number=n) for n, s in ((3, TWO), (4, SPLIT)))])
        self.assertEqual((book.next().purpose, book.next().setup), ("repeat", ONE))

    def test_runs_that_cannot_count_stop_the_search_early(self):
        found, trials = self.search(lambda step: run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, cards=None))
        self.assertEqual((len(trials), found["stopped_by"], found["state"]), (3, "runs_do_not_count", "unresolved"))
        self.assertIn("no memory record", found["stop_detail"])

    def test_quality_at_this_load(self):
        def rule(step):
            return run_of(step.setup, (step.context_tokens, step.sessions), step.purpose, step.number, seconds={"one_card": 100, "two_copies": 50, "split": 200}[step.setup.layout])

        def checks(outcome, cell=HERE, evidence="simulated"):
            return {"quality_version": tuner.QUALITY_VERSION, "evidence": evidence, "checks": [
                {"setup": asdict(TWO), "context_tokens": cell[0], "sessions": cell[1], "outcome": outcome, "report_sha256": DIGEST}]}
        best = {}
        for name, quality in (("none", None), ("good", checks("no_loss")), ("loss", checks("loss")), ("elsewhere", checks("loss", (16384, 1)))):
            found, _ = self.search(rule, quality=quality)
            best[name] = (found["recommended"]["setup"]["layout"], found["recommended"]["quality"], any("Quality at this load was not checked" in note for note in found["notes"]))
        self.assertEqual(best, {"none": ("two_copies", "not_checked", True), "good": ("two_copies", "no_loss", False),
                                "loss": ("one_card", "not_checked", True), "elsewhere": ("two_copies", "not_checked", True)})
        with self.assertRaisesRegex(lane.HarnessError, "measured quality checks cannot join a simulated search"):
            self.search(rule, quality=checks("no_loss", evidence="measured"))

    def test_equal_setups_are_called_equal_and_the_smaller_one_wins(self):
        speed = iter([100, 99, 300] + [100, 99, 101, 98, 99, 100] * 5)
        found, _ = self.answers(lambda *_: ((0, 0, 0), next(speed)))
        self.assertEqual((found["recommended"]["setup"]["layout"], found["close_second"]), ("one_card", TWO.name))


class SimulatedStudyTests(unittest.TestCase):
    """A short version of the study in docs/endpoint_tuner.md. The seeds are fixed, so this cannot fail by chance."""
    SEEDS = range(1000, 1025)

    def test_every_surface(self):
        least = {"smooth": 23, "memory cliff": 22, "splitting helps": 22, "two copies help": 20, "caching hides slow first questions": 20, "two engines": 21}
        for surface in invented.SURFACES:
            found = invented.study(surface, self.SEEDS)
            false = sum(count for name, count in found["outcomes"].items() if name.startswith("false"))
            with self.subTest(surface=surface):
                self.assertEqual(found["over_budget"], 0)
                self.assertGreaterEqual(found["outcomes"]["best"], least.get(surface, 0), found)
                if surface != "a server that rarely dies":  # four starts cannot catch that; the docs say so
                    self.assertLessEqual(false, 2 if surface == "a server that dies" else 1, found)

    def test_close_to_the_target(self):
        for share, most in ((0.90, 0), (0.94, 1), (0.95, 2)):
            self.assertLessEqual(invented.borderline(share, self.SEEDS)["search_says_met"], most)
        self.assertGreaterEqual(invented.borderline(0.995, self.SEEDS)["search_says_met"], 19)


class SeparationTests(unittest.TestCase):
    def test_simulated_results_are_marked_everywhere(self):
        server = invented.Server("smooth", 1)
        found, trials = tuner.tune(server.spec, server.execute)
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


def report_for(spec, proposal, late=(0, 0, 0), prompt_tokens=2600, stopped=None, missing=0, **changes):
    """A report with the fields and the arithmetic of endpoint_performance.run. The opt-in test checks a real one."""
    request, _ = tuner.performance_request(spec, proposal)
    requests = []
    for n, row in enumerate(rows(late)):
        if n >= tuner.REQUESTS - missing:
            requests.append({"request": n, "outcome": "missing", "first_answer_ms": None, "kind": row.kind})
            continue
        requests.append({"request": n, "outcome": "answered", "first_answer_ms": row.first_answer_ms, "kind": row.kind, "started_ns": n * 10 ** 9 + 1, "ended_ns": (n + 2) * 10 ** 9,
                         "finish_reason": "stop", "separate_thinking": False, "inline_thinking": False, "tokens": 100, "thinking_tokens": 0,
                         "prompt_tokens": prompt_tokens, "reused_prompt_tokens": 2400 if row.kind == "follow_up" else 10, "total_ms": row.first_answer_ms + 1000})
    target = request["first_answer_target_ms"]
    level = {"concurrency": proposal.sessions, "peak_pressure_level": None, "summary": perf.summarize(requests, target), "by_kind": perf.by_kind(requests, target, False),
             "unexpected_reuse": perf.unexpected_reuse(requests), "requests": requests}
    report = {"report_version": perf.REPORT_VERSION, "experimental": True, "publishable": False, "state": "incomplete" if stopped else "complete", "stopped_by": stopped,
              "evidence_tier": "managed_local_run", "model_label": request["model"]["label"],
              "request": {**{key: request[key] for key in ("workload", "load", "reply", "limits", "first_answer_target_ms")}, "body": perf.request_body(request),
                          "model": {key: value for key, value in request["model"].items() if key != "path"},
                          "server": {key: value for key, value in request["server"].items() if key != "binary"}, "model_name_sha256": None, "slots": proposal.sessions},
              "sampler_confirmed_by_server_log": stopped is None, "workload_sha256": DIGEST, "client": {"version": "0.15.0"},
              "reported_server": {"gpu_layers_offloaded": 33, "gpu_layers_total": 33}, "runner": {"version": "0"}, "wall_seconds": 120.0 + proposal.number, "levels": [level]}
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
        found, trials = tuner.tune(self.spec, execute)
        self.assertEqual({trial.proposal.setup.layout for trial in trials}, {"one_card", "split"})
        self.assertEqual([(entry["name"], "two servers behind one address" in entry["reason"]) for entry in found["not_tested"]], [("m-q4 · llama_cpp · two copies", True)])
        self.assertEqual((found["evidence"], found["notice"], found["state"]), ("measured", None, "met"))
        self.assertTrue(any("not how longer documents perform" in note for note in found["notes"]))
        self.assertIn("needs a window of at least 6656", next(cell["reason"] for cell in found["grid"] if cell["context_tokens"] == 4096))

    def test_a_good_and_a_slow_report(self):
        good = self.trial(report_for(self.spec, self.proposal))
        self.assertEqual((good.outcome, good.cannot_pass, len(good.requests), good.gpu_seconds), ("ran", None, 90, 242.0))  # both cards were kept for it
        self.assertEqual(tuner.judge(self.spec, [good]).state, "meets_target")
        self.assertAlmostEqual(good.rate, 90 / 91, places=3)
        self.assertEqual(tuner.judge(self.spec, [self.trial(report_for(self.spec, self.proposal, (30, 0, 0)))]).state, "too_slow")

    def test_a_report_of_something_else_is_refused(self):
        other = tuner.performance_request(self.spec, replace(self.proposal, sessions=2))[0]
        for changes in ({"report_version": "x"}, {"evidence_tier": "community_observation"}, {"simulated": True}, {"evidence": "measured"},
                        {"state": "incomplete"}, {"stopped_by": "interrupted"}):
            with self.subTest(changes=changes), self.assertRaises(lane.HarnessError):
                self.trial(report_for(self.spec, self.proposal, **changes))
        for key, value in (("slots", 2), ("load", other["load"]), ("first_answer_target_ms", 3000), ("model", {"label": "m-q4", "sha256": "b" * 64}),
                           ("body", {}), ("reply", {"max_tokens": 64, "thinking": False})):
            report = report_for(self.spec, self.proposal)
            report["request"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(lane.HarnessError, "another run: %s" % key):
                self.trial(report)
        report = report_for(self.spec, self.proposal)
        report["levels"][0]["requests"][5]["request"] = 4
        with self.assertRaisesRegex(lane.HarnessError, "every scheduled request once"):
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
        for reason in ("interrupted", "client_failed", "memory_pressure_critical"):
            self.assertEqual(self.trial(report_for(self.spec, self.proposal, stopped=reason)).outcome, "unusable")
        cut = self.trial(report_for(self.spec, self.proposal, stopped="wall_time_limit", missing=9))
        self.assertEqual((cut.outcome, tuner.judge(self.spec, [cut]).state), ("ran", "unresolved"))
        slow = self.trial(report_for(self.spec, self.proposal, (20, 0, 20), stopped="wall_time_limit", missing=9))
        self.assertEqual(tuner.judge(self.spec, [slow]).state, "too_slow", "enough answers were already late")

    def test_thinking_mixed_into_the_answer_cannot_be_timed(self):
        report = report_for(self.spec, self.proposal)
        report["levels"][0]["requests"][7]["inline_thinking"] = True
        trial = self.trial(report)
        self.assertEqual(trial.outcome, "unusable")
        self.assertIn("mix thinking", trial.reason)

    def test_a_server_that_never_started(self):
        full = tuner.trial_without_report(self.spec, self.proposal, "alloc_tensor_range: failed to allocate CUDA0 buffer of size 99")
        self.assertEqual((full.outcome, full.gpu_seconds), ("out_of_memory", 1200))  # the whole limit, because the time is unknown
        self.assertEqual(tuner.trial_without_report(self.spec, self.proposal, "could not load model").outcome, "unusable")

    def test_the_same_report_cannot_count_twice(self):
        trial = self.trial(report_for(self.spec, self.proposal))
        with self.assertRaisesRegex(lane.HarnessError, "counted twice"):
            tuner.Book(self.spec, [trial, replace(trial, proposal=replace(self.proposal, number=2))])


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
            (folder / "cards.json").write_text(json.dumps({"cards_version": tuner.CARDS_VERSION, "source": "nvidia-smi", "cards": cards(self.spec, tuner.cards_for(self.spec, proposal.setup))}))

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
        self.assertIn("Best of the confirmed setups: m-q4", out)
        self.assertNotIn("SIMULATED", out)
        self.assertRegex(out, "Repeat it with: env .*/00[0-9]/request.json --output NEW_FOLDER")
        code, out, _ = self.run_cli("report", "--json")
        self.assertEqual(json.loads(out)["answer_version"], tuner.ANSWER_VERSIONS["measured"])

    def test_without_a_memory_record_there_is_no_answer(self):
        for number in (1, 2, 3):
            self.assertIsNotNone(json.loads(self.run_cli("plan")[1])["next"])
            self.finish(number, memory=False)
        self.assertEqual(json.loads(self.run_cli("plan")[1])["stopped_by"], "runs_do_not_count")
        code, out, _ = self.run_cli("report")
        self.assertEqual(code, 3)
        self.assertIn("Answer: unresolved.", out)

    def test_results_cannot_be_left_out_or_borrowed(self):
        for number in (1, 2):
            self.run_cli("plan")
            self.finish(number)
        (self.runs / "001").rename(self.work / "kept")
        self.assertIn("without gaps", self.run_cli("report")[2])
        (self.work / "kept").rename(self.runs / "001")
        (self.work / "other.json").write_text(json.dumps({**self.payload, "sessions": 2}))
        self.assertIn("another specification", self.run_cli("report", spec="other.json")[2])
        path = self.runs / "002/speed/report.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "workload_sha256": "b" * 64}))
        code, _, err = self.run_cli("report")
        self.assertEqual(code, 2)
        self.assertIn("another version of the test", err)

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
            trial = tuner.trial_from_report(spec, proposal, json.loads((work / "out/report.json").read_text()), cards(spec))
            self.assertEqual((trial.outcome, len(trial.requests), sum(row.on_time for row in trial.requests)), ("ran", 90, 90))
            self.assertEqual(trial.cannot_pass, "the longest request had 5 tokens, not 2500")
            self.assertEqual(tuner.judge(spec, [trial]).state, "unresolved")


if __name__ == "__main__":
    unittest.main()
