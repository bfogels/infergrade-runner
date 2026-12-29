"""Experimental offline simultaneous-request reader (infergrade.workload_capacity) and its synthetic controls.

Every session here is SYNTHETIC (invented values, "synthetic": true): hand-built waves or the built-in deterministic
stand-in server. No model, runtime, server, subprocess or network.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ast
import copy
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import unittest
from unittest import mock

from infergrade import workload_capacity as wc
from infergrade import workload_capacity_controls as controls

SHA = "a" * 64
OTHER_SHA = "b" * 64
CONTEXT = 1000
OUTPUT = 16
MARKER = "SECRET-PROMPT-TEXT-123"


def request(i, dispatch, wait=0.2, outcome="completed", end=None, processed=CONTEXT, reused=0, output=OUTPUT,
            duration=1.0):
    r = {"id": i, "dispatch_at_s": dispatch, "outcome": outcome}
    if outcome == "completed":
        r.update(first_visible_at_s=round(dispatch + wait, 4), done_at_s=round(dispatch + wait + duration, 4),
                 prompt_processed=processed, prompt_reused=reused, output_tokens=output)
    else:
        r["end_at_s"] = dispatch + 0.5 if end is None else end
    return r


def wave(c, waits=0.2, cache="cold", context=CONTEXT, reused=0, gap=0.001, **extra):
    """A wave of c requests dispatched `gap` apart; `waits` is one wait for all or a list, one per request."""
    waits = waits if isinstance(waits, list) else [waits] * c
    requests = [request(i + 1, round(i * gap, 4), wait=w, processed=context - reused, reused=reused)
                for i, w in enumerate(waits)]
    return dict({"context_tokens": context, "cache": cache, "concurrency": c, "served_sha256": SHA,
                 "runtime": "rt-1", "send_at_s": 0.0, "requests": requests}, **extra)


def session(waves, series=None, limits=None, waves_per_level=3):
    numbered = []
    for i, w in enumerate(waves):
        w = copy.deepcopy(w)
        w["wave"] = i + 1
        numbered.append(w)
    return {"format": wc.FORMAT, "synthetic": True,
            "model": {"label": "Synthetic test", "sha256": SHA, "size_bytes": 1000},
            "conditions": {"machine": "m1", "runtime": "rt-1", "backend": "metal", "generation": "fixed",
                           "server_slots": 4, "observed_context_per_sequence_tokens": 2048},
            "limits": dict({"first_visible_s": 1.0, "quantile": 0.95, "max_failed_requests": 0,
                            "max_dispatch_skew_s": 0.05}, **(limits or {})),
            "plan": {"waves_per_level": waves_per_level, "output_tokens": OUTPUT,
                     "series": series or [{"context_tokens": CONTEXT, "cache": "cold", "concurrency": [1, 2, 4]}]},
            "waves": numbered}


def levels(*specs, repeat=3):
    """Waves interleaved by round: specs are (c, waits) pairs."""
    return [wave(c, waits) for _ in range(repeat) for c, waits in specs]


def derive(data):
    return wc.derive(wc.validate(wc.load(json.dumps(data).encode())))


def only_series(data):
    result = derive(data)
    assert len(result["series"]) == 1
    return result["series"][0]


def statuses(series):
    return [(lv["concurrency"], lv["status"]) for lv in series["levels"]]


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name="session.json"):
        return os.path.join(self.tmp.name, name)

    def run_reader(self, data=None, raw=None, json_mode=False):
        with open(self.path(), "wb") as handle:
            handle.write(raw if raw is not None else json.dumps(data).encode())
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = wc.main([self.path()] + (["--json"] if json_mode else []))
        return code, out.getvalue(), err.getvalue()

    def run_controls(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = controls.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def text(self, data):
        code, out, err = self.run_reader(data)
        self.assertEqual((code, err), (0, ""))
        return out


class SyntheticControls(Cli):
    def test_every_control_reads_as_expected(self):
        for name, control in controls.CONTROLS.items():
            with self.subTest(control=name):
                result = controls.read(name)
                self.assertTrue(result["synthetic"])
                for s in result["series"]:
                    expected = control["expected"][(s["context_tokens"], s["cache"])]
                    self.assertEqual((s["verdict"], s["highest_passing"], s["first_failing"]), expected)

    def test_check_command_passes_and_reports_synthetic(self):
        code, out, err = self.run_controls("--check")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("SYNTHETIC CONTROLS: 16 of 16 series read as expected.", out)
        rows = [line for line in out.splitlines() if line.startswith(("ok ", "FAIL "))]
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(line.endswith("[synthetic]") for line in rows))
        self.assertTrue(out.startswith("Synthetic accounting check"))

    def test_check_command_fails_when_a_control_reads_differently(self):
        broken = dict(controls.CONTROLS["boundary"], expected={
            (4096, "cold"): ("no_limit_in_range", 8, None), (4096, "reuse"): ("limit_bracketed", 4, 8),
            (1024, "cold"): ("no_limit_in_range", 4, None)})
        with mock.patch.dict(controls.CONTROLS, {"boundary": broken}):
            code, out, _ = self.run_controls("--check")
        self.assertEqual(code, 1)
        self.assertIn("FAIL", out)

    def test_boundary_separates_prompt_sizes_and_cache_conditions(self):
        result = controls.read("boundary")
        by = {(s["context_tokens"], s["cache"]): s for s in result["series"]}
        self.assertEqual(statuses(by[(4096, "cold")]), [(1, "pass"), (2, "pass"), (4, "fail"), (8, "fail")])
        self.assertEqual(statuses(by[(4096, "reuse")]), [(1, "pass"), (2, "pass"), (4, "pass"), (8, "fail")])
        reuse4 = by[(4096, "reuse")]["levels"][2]
        self.assertEqual(reuse4["prompt_reused_tokens"], {"min": 3584, "max": 3584})
        self.assertEqual(reuse4["requests"], 12)  # never pooled with the 12 cold requests at the same level
        self.assertEqual(by[(4096, "cold")]["levels"][2]["prompt_reused_tokens"], {"min": 0, "max": 0})

    def test_builds_are_deterministic_and_always_synthetic(self):
        for name in controls.CONTROLS:
            self.assertEqual(controls.build(name), controls.build(name))
            self.assertIs(controls.build(name)["synthetic"], True)

    def test_write_then_read_and_never_overwrite(self):
        out_path = self.path("out.json")
        code, out, err = self.run_controls("rejected", out_path)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("SYNTHETIC", out)
        before = Path(out_path).read_bytes()
        self.assertEqual(json.loads(before)["synthetic"], True)
        self.assertEqual(oct(os.stat(out_path).st_mode & 0o777), "0o600")
        code, _, err = self.run_controls("boundary", out_path)
        self.assertEqual(code, 2)
        self.assertIn("already exists", err)
        self.assertEqual(Path(out_path).read_bytes(), before)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(wc.main([out_path]), 0)
        self.assertIn("SYNTHETIC FIXTURE: invented values, not a measurement.", out.getvalue())

    def test_usage_errors(self):
        self.assertEqual(self.run_controls("no-such-control", self.path("x.json"))[0], 2)
        self.assertEqual(self.run_controls("boundary")[0], 2)
        self.assertFalse(os.path.exists(self.path("x.json")))
        code, out, _ = self.run_controls("--list")
        self.assertEqual(code, 0)
        for name in controls.CONTROLS:
            self.assertIn(name, out)


class Levels(unittest.TestCase):
    def test_all_levels_pass_is_not_a_maximum(self):
        s = only_series(session(levels((1, 0.2), (2, 0.3), (4, 0.5))))
        self.assertEqual(s["verdict"], "no_limit_in_range")
        self.assertEqual((s["highest_passing"], s["first_failing"]), (4, None))
        self.assertIn("Highest tested level that met the limits with cold 1000-token prompts: 4 simultaneous "
                      "requests, the top of the tested range. No boundary was found; nothing above 4 was tested.",
                      s["statement"])
        self.assertTrue(s["statement"].startswith(wc.SYNTHETIC_MARK + ": "))

    def test_bracketed_limit_names_only_tested_levels(self):
        s = only_series(session(levels((1, 0.2), (2, 0.3), (4, 1.5))))
        self.assertEqual((s["verdict"], s["highest_passing"], s["first_failing"]), ("limit_bracketed", 2, 4))
        self.assertIn("In these tests the boundary is between 2 and 4; levels in between were not tested.",
                      s["statement"])
        self.assertIn("plan levels between 2 and 4", s["next_action"])

    def test_adjacent_levels_do_not_mention_untested_levels(self):
        data = session(levels((1, 0.2), (2, 1.5)), series=[{"context_tokens": CONTEXT, "cache": "cold",
                                                             "concurrency": [1, 2]}])
        s = only_series(data)
        self.assertEqual(s["verdict"], "limit_bracketed")
        self.assertIn("Highest tested level that met the limits with cold 1000-token prompts: 1 request at a time.",
                      s["statement"])
        self.assertNotIn("in between", s["statement"])
        self.assertEqual(s["next_action"], "Repeat the session to check that this boundary holds.")

    def test_lowest_level_failing(self):
        s = only_series(session(levels((1, 1.5), (2, 1.6), (4, 1.7))))
        self.assertEqual((s["verdict"], s["highest_passing"], s["first_failing"]), ("no_level_passed", None, 1))
        self.assertIn("Even one request at a time did not stay within them.", s["statement"])
        data = session(levels((2, 1.5), (4, 1.7)), series=[{"context_tokens": CONTEXT, "cache": "cold",
                                                             "concurrency": [2, 4]}])
        self.assertIn("Lower levels were not tested.", only_series(data)["statement"])

    def test_a_lower_failure_with_a_higher_pass_is_inconsistent(self):
        s = only_series(session(levels((1, 0.2), (2, 1.5), (4, 0.5))))
        self.assertEqual((s["verdict"], s["highest_passing"]), ("inconsistent", None))
        self.assertIn("No highest passing level is stated.", s["statement"])

    def test_an_unrun_level_stops_the_summary(self):
        s = only_series(session(levels((1, 0.2), (4, 0.5))))
        self.assertEqual(statuses(s), [(1, "pass"), (2, "not_run"), (4, "pass")])
        self.assertEqual((s["verdict"], s["highest_passing"], s["unresolved_level"]), ("unresolved", 1, 2))
        self.assertIn("This is not a boundary", s["statement"])
        self.assertIn("Level 4 also met the limits but is above the unresolved level.", s["statement"])
        self.assertEqual(s["next_action"], "Run the planned waves at level 2.")

    def test_limit_equal_to_the_wait_is_met_exactly(self):
        # 0.4 - 0.1 is 0.30000000000000004 in binary floating point; the recorded decimals differ by exactly 0.3.
        w = wave(1, send_at_s=0.1)
        w["requests"][0].update(dispatch_at_s=0.1, first_visible_at_s=0.4, done_at_s=1.4)
        data = session([w] * 3, limits={"first_visible_s": 0.3},
                       series=[{"context_tokens": CONTEXT, "cache": "cold", "concurrency": [1]}])
        self.assertEqual(only_series(data)["levels"][0]["status"], "pass")

    def test_tail_quantile_is_a_nearest_rank_over_all_requests(self):
        waits = [0.2, 0.2, 0.2, 0.2, 0.2, 1.5]
        def lv(q):
            series = [{"context_tokens": CONTEXT, "cache": "cold", "concurrency": [2]}]
            waves = [wave(2, waits[i * 2:i * 2 + 2]) for i in range(3)]
            return only_series(session(waves, limits={"quantile": q}, series=series))["levels"][0]

        slow = lv(0.95)
        self.assertEqual((slow["status"], slow["first_visible_s"]["quantile_rank"]), ("fail", 6))
        self.assertEqual(slow["first_visible_s"]["over_limit"], 1)
        self.assertEqual(slow["reasons"][0]["code"], "first_visible_over_limit")
        self.assertEqual(lv(0.5)["status"], "pass")
        self.assertEqual(wc._smallest_tail_sample(Fraction("0.95")), 20)
        self.assertEqual(wc._nearest_rank(list(range(19)), 19, Fraction("0.95"))[0], 19)
        self.assertEqual(wc._nearest_rank(list(range(20)), 20, Fraction("0.95"))[0], 19)

    def test_optional_completion_limit(self):
        data = session(levels((1, 0.2), (2, 0.2), (4, 0.2)), limits={"completion_s": 1.1})
        s = only_series(data)
        self.assertEqual(statuses(s), [(1, "fail"), (2, "fail"), (4, "fail")])
        self.assertEqual(s["levels"][0]["reasons"][0]["code"], "completion_over_limit")


class Failures(unittest.TestCase):
    def test_one_failure_under_good_medians_misses_the_limits(self):
        waves = levels((1, 0.2), (2, 0.2), (4, 0.2))
        waves[-1]["requests"][1] = request(2, 0.001, outcome="timeout", end=60.0)
        s = only_series(session(waves))
        level = s["levels"][2]
        self.assertEqual(level["status"], "fail")
        self.assertEqual(level["failed"], {"timeout": 1})
        self.assertEqual(level["first_visible_s"]["median"], 0.202)  # includes each request's 0-3 ms send offset
        self.assertTrue(level["first_visible_s"]["quantile_on_failed_request"])
        self.assertIn("1 of 12 requests failed (1 timed out); 0 allowed", s["statement"])

    def test_allowed_failures_still_count_as_slower_than_any_wait(self):
        waves = levels((4, 0.2), repeat=3)
        waves[0]["requests"][0] = request(1, 0.0, outcome="failed", end=0.0)
        series = [{"context_tokens": CONTEXT, "cache": "cold", "concurrency": [4]}]
        level = only_series(session(waves, limits={"max_failed_requests": 1}, series=series))["levels"][0]
        # 12 requests: the p95 nearest rank is the 12th, which is the failed request.
        self.assertEqual(level["status"], "fail")
        self.assertEqual(level["reasons"], [{"code": "first_visible_over_limit", "value": None, "limit": 1.0,
                                             "rank": 12, "of": 12}])
        big = [wave(8, 0.2) for _ in range(3)]
        big[0]["requests"][0] = request(1, 0.0, outcome="failed", end=0.0)
        series = [{"context_tokens": CONTEXT, "cache": "cold", "concurrency": [8]}]
        data = session(big, limits={"max_failed_requests": 1}, series=series)
        data["conditions"]["server_slots"] = 8  # all 8 stream together, which 4 declared slots would contradict
        level = only_series(data)["levels"][0]
        self.assertEqual((level["status"], level["failed"], level["requests"]), ("pass", {"failed": 1}, 24))

    def test_failures_over_budget_decide_a_short_level(self):
        waves = levels((1, 0.2), (2, 0.2)) + [wave(4, 0.2)]
        waves[-1]["requests"][0] = request(1, 0.0, outcome="no_visible_text", end=2.0)
        level = only_series(session(waves))["levels"][2]
        self.assertEqual((level["waves"], level["status"]), (1, "fail"))

    def test_a_short_level_without_failures_is_unresolved(self):
        waves = levels((1, 0.2), (2, 0.2)) + [wave(4, 0.2)] * 2
        s = only_series(session(waves))
        self.assertEqual(s["levels"][2]["status"], "insufficient")
        self.assertEqual((s["verdict"], s["highest_passing"]), ("unresolved", 2))
        self.assertEqual(s["next_action"], "Complete the planned waves at level 4.")

    def test_extra_waves_are_never_dropped_or_chosen(self):
        waves = levels((1, 0.2), (2, 0.2), (4, 0.2)) + [wave(4, 0.2)]
        level = only_series(session(waves))["levels"][2]
        self.assertEqual((level["status"], level["requests"]), ("invalid", 16))
        self.assertEqual(level["reasons"][0], {"code": "extra_waves", "waves": 4, "planned": 3})

    def test_fast_rejections_do_not_count_as_missing_overlap(self):
        waves = levels((1, 0.2), (2, 0.2), (4, 0.2))
        waves[-1]["requests"][3] = request(4, 0.003, outcome="failed", end=0.004)
        waves[-1]["requests"][0] = request(1, 0.0, outcome="failed", end=0.001)  # ended before the last dispatch
        level = only_series(session(waves))["levels"][2]
        self.assertEqual((level["status"], level["failed"]), ("fail", {"failed": 2}))
        self.assertNotIn("invalid_waves", level)


class WaveValidity(unittest.TestCase):
    def level4(self, mutate, **kw):
        waves = levels((1, 0.2), (2, 0.2), (4, 0.2))
        mutate(waves[-1])
        return only_series(session(waves, **kw))

    def problems(self, s):
        return s["levels"][2]["invalid_waves"][0]["problems"]

    def test_requests_that_never_overlapped(self):
        def sequential(w):
            t = 0.0
            for r in w["requests"]:
                r.update(dispatch_at_s=round(t, 4), first_visible_at_s=round(t + 0.2, 4), done_at_s=round(t + 0.3, 4))
                t += 0.31
        s = self.level4(sequential, limits={"max_dispatch_skew_s": 5})
        self.assertEqual(self.problems(s), ["no_overlap"])
        self.assertEqual((s["verdict"], s["highest_passing"]), ("unresolved", 2))
        self.assertIn("unresolved (invalid waves)", s["statement"])

    def test_dispatch_skew_from_the_intended_send_time(self):
        def slow_launch(w):
            w["requests"][3]["dispatch_at_s"] = 0.06
            w["requests"][3].update(first_visible_at_s=0.26, done_at_s=1.26)
        self.assertEqual(self.problems(self.level4(slow_launch)), ["dispatch_skew"])

        def late_wave(w):  # all requests together, but 60 ms after the instant they were meant to go
            w["send_at_s"] = 0.0
            for r in w["requests"]:
                for key in ("dispatch_at_s", "first_visible_at_s", "done_at_s"):
                    r[key] = round(r[key] + 0.06, 4)
        self.assertEqual(self.problems(self.level4(late_wave)), ["dispatch_skew"])

    def test_waits_run_from_the_intended_send_time(self):
        w = wave(1)
        w["requests"][0].update(dispatch_at_s=0.04, first_visible_at_s=1.01, done_at_s=2.0)  # 0.97 s after dispatch
        series = [{"context_tokens": CONTEXT, "cache": "cold", "concurrency": [1]}]
        level = only_series(session([w] * 3, series=series))["levels"][0]
        self.assertEqual(level["status"], "fail")
        self.assertEqual(level["first_visible_s"]["median"], 1.01)
        self.assertEqual(level["dispatch_skew_s"], 0.04)

    def test_missing_request(self):
        def drop(w):
            w["requests"].pop()
        s = self.level4(drop)
        self.assertEqual(self.problems(s), ["request_count"])
        self.assertEqual(s["levels"][2]["invalid_waves"][0]["recorded"], 3)

    def test_served_identity(self):
        def swap(w):
            w["served_sha256"] = OTHER_SHA
        self.assertEqual(self.problems(self.level4(swap)), ["identity_mismatch"])

        def runtime(w):
            w["runtime"] = "rt-2"
        self.assertEqual(self.problems(self.level4(runtime)), ["identity_mismatch"])

    def test_requests_must_match_the_planned_workload(self):
        def short_prompt(w):
            w["requests"][2]["prompt_processed"] = CONTEXT - 10
        self.assertEqual(self.problems(self.level4(short_prompt)), ["request_mismatch"])

        def short_reply(w):
            w["requests"][2]["output_tokens"] = OUTPUT - 1
        self.assertEqual(self.problems(self.level4(short_reply)), ["request_mismatch"])

    def test_peak_in_flight_replays_the_timeline(self):
        def r(d, e):
            return {"dispatch": Fraction(d), "end": Fraction(e)}
        self.assertEqual(wc.peak_in_flight([r(0, 1), r(1, 2)]), 1)  # touching is not overlap
        self.assertEqual(wc.peak_in_flight([r(0, 2), r(1, 3), r(Fraction(3, 2), 4)]), 3)


class CacheConditions(unittest.TestCase):
    REUSE = [{"context_tokens": CONTEXT, "cache": "reuse", "shared_prefix_tokens": 900, "concurrency": [1, 2]}]

    def reuse_waves(self, reused):
        return [wave(c, 0.1, cache="reuse", reused=reused) for _ in range(3) for c in (1, 2)]

    def test_verified_reuse_passes(self):
        s = only_series(session(self.reuse_waves(900), series=self.REUSE))
        self.assertEqual(s["verdict"], "no_limit_in_range")
        self.assertEqual(s["shared_prefix_tokens"], 900)

    def test_unconfirmed_reuse_is_neither_pass_nor_fail(self):
        for reused in (0, 901):
            with self.subTest(reused=reused):
                waves = self.reuse_waves(900)
                for r in waves[1]["requests"]:
                    r.update(prompt_reused=reused, prompt_processed=CONTEXT - reused)
                s = only_series(session(waves, series=self.REUSE))
                self.assertEqual(statuses(s), [(1, "pass"), (2, "unverified")])
                self.assertEqual(s["levels"][1]["reasons"][0],
                                 {"code": "cache_unconfirmed", "requests": 2, "completed": 6})

    def test_cold_with_reported_reuse_is_unverified(self):
        waves = levels((1, 0.2), (2, 0.2), (4, 0.2))
        waves[0]["requests"][0].update(prompt_reused=10, prompt_processed=CONTEXT - 10)
        s = only_series(session(waves))
        self.assertEqual(s["levels"][0]["status"], "unverified")
        self.assertEqual(s["verdict"], "unresolved")
        self.assertIn("No level is resolved", s["statement"])
        text = wc.reason_text(s["levels"][0], wc.validate(session(waves)), {"cache": "cold"})
        self.assertIn("the runtime reported reused prompt tokens in 1 of 3 completed requests", text)

    def test_cold_and_reuse_series_are_reported_separately(self):
        series = [{"context_tokens": CONTEXT, "cache": "cold", "concurrency": [1, 2]}] + self.REUSE
        waves = [wave(c, 0.5) for _ in range(3) for c in (1, 2)] + self.reuse_waves(900)
        result = derive(session(waves, series=series))
        self.assertEqual([(s["cache"], [lv["requests"] for lv in s["levels"]]) for s in result["series"]],
                         [("cold", [3, 6]), ("reuse", [3, 6])])


class Rendering(Cli):
    def test_text_states_scope_and_never_a_capacity(self):
        out = self.text(controls.build("boundary"))
        self.assertIn("SYNTHETIC FIXTURE: invented values, not a measurement.", out)
        self.assertIn("Not independently verified.", out)
        self.assertIn("p95 is a nearest rank over all requests at a level: with fewer than 20 requests it is the "
                      "slowest one.", out)
        self.assertIn("One request at a time says nothing about simultaneous users.", out)
        self.assertIn("An agent calling the model step by step is one serial user.", out)
        self.assertIn("Levels above 4 send more requests than the declared 4 server slots. In flight and receiving "
                      "are the client's view, not slot use", out)
        self.assertNotIn("wait for a free slot", out)  # the timings never show slot use
        self.assertIn(wc.QUALITY, out)
        lowered = out.lower()
        for phrase in ("capacity", "can serve", "supports", "recommend", "fits", "users supported"):
            self.assertNotIn(phrase, lowered)
        tested = {"1", "2", "4", "8"}  # every level count named in a result is a tested level
        named = (re.findall(r"(\d+) simultaneous requests", out) + re.findall(r"between (\d+) and (\d+)", out)
                 + re.findall(r"nothing above (\d+)", out) + re.findall(r"next tested level, (\d+)", out))
        self.assertTrue(named)
        self.assertLessEqual({n for item in named for n in (item if isinstance(item, tuple) else (item,))}, tested)

    def test_failure_columns_and_reasons(self):
        out = self.text(controls.build("rejected"))
        self.assertIn("12/24", out)
        self.assertIn("0.61 / failed / 0.62", out)
        self.assertIn("12 of 24 requests failed (12 ended in an error); 0 allowed", out)

    def test_invalid_wave_text(self):
        out = self.text(controls.build("serialized"))
        self.assertIn("Level 4: wave 3: the last request was sent", out)
        self.assertIn("so they did not overlap; also invalid: waves 6, 9.", out)

    def test_json_is_strict_and_carries_scope(self):
        code, out, err = self.run_reader(controls.build("hidden_timeout"), json_mode=True)
        self.assertEqual((code, err), (0, ""))
        result = json.loads(out)  # no NaN or Infinity: a failed quantile is null with a flag
        self.assertEqual(result["quality"], "unknown")
        self.assertEqual(result["scope"], list(wc.SCOPE))
        level = result["series"][0]["levels"][2]
        self.assertIsNone(level["first_visible_s"]["quantile"])
        self.assertTrue(level["first_visible_s"]["quantile_on_failed_request"])
        self.assertNotIn("Infinity", out)
        self.assertNotIn("NaN", out)


class StrictInput(Cli):
    def rejected(self, data=None, raw=None):
        code, out, err = self.run_reader(data, raw=raw)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("Nothing was read.", err)
        self.assertNotIn(MARKER, err)
        return err

    def good(self):
        return session(levels((1, 0.2), (2, 0.2), (4, 0.2)))

    def test_text_cannot_be_smuggled_in(self):
        for where in ("session", "model", "conditions", "limits", "plan", "wave", "request"):
            with self.subTest(where=where):
                data = self.good()
                target = {"session": data, "model": data["model"], "conditions": data["conditions"],
                          "limits": data["limits"], "plan": data["plan"], "wave": data["waves"][0],
                          "request": data["waves"][0]["requests"][0]}[where]
                target["prompt"] = MARKER
                self.assertIn("unknown field 'prompt'", self.rejected(data))

    def test_strings_cannot_hold_paths_or_markup(self):
        for path in (("model", "label"), ("conditions", "machine"), ("conditions", "runtime")):
            with self.subTest(field=path):
                data = self.good()
                data[path[0]][path[1]] = "/Users/" + MARKER
                self.rejected(data)
        data = self.good()
        data["waves"][0]["runtime"] = "<b>" + MARKER
        self.rejected(data)

    def test_json_hygiene(self):
        raw = json.dumps(self.good()).encode()
        self.rejected(raw=raw.replace(b'"synthetic": true', b'"synthetic": true, "synthetic": true'))
        self.rejected(raw=raw.replace(b'"first_visible_s": 1.0', b'"first_visible_s": NaN'))
        self.rejected(raw=b"\xff" + raw)
        self.rejected(raw=b"[]")
        self.rejected(raw=b" " * (wc.MAX_BYTES + 1))

    def test_identity_and_format(self):
        cases = [(("format",), "infergrade.experimental.document_chat_timings.v0"), (("synthetic",), "yes"),
                 (("model", "sha256"), "A" * 64), (("model", "size_bytes"), 0),
                 (("conditions", "server_slots"), 0)]
        for path, value in cases:
            with self.subTest(path=path):
                data = self.good()
                target = data
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                self.rejected(data)

    def test_limits_must_be_explicit_and_sane(self):
        for key, value in (("first_visible_s", 0), ("first_visible_s", True), ("quantile", 0.4),
                           ("quantile", 1.5), ("max_failed_requests", -1), ("max_dispatch_skew_s", 0),
                           ("max_dispatch_skew_s", 11), ("completion_s", -1)):
            with self.subTest(key=key, value=value):
                data = self.good()
                data["limits"][key] = value
                self.rejected(data)
        data = self.good()
        del data["limits"]["first_visible_s"]
        self.assertIn("missing field 'first_visible_s'", self.rejected(data))
        data = self.good()
        data["limits"]["quantile"] = 1
        self.assertEqual(self.run_reader(data)[0], 0)
        self.assertIn("slowest time to first visible text", self.text(data))

    def test_plan_coverage(self):
        def plan(**change):
            data = self.good()
            data["plan"].update(change)
            return data
        self.assertIn("fewer than 3 waves cannot support a result", self.rejected(plan(waves_per_level=2)))
        self.rejected(plan(series=[]))
        for bad in ([1, 1, 2], [2, 1], [0], [257], []):
            self.rejected(plan(series=[{"context_tokens": CONTEXT, "cache": "cold", "concurrency": bad}]))
        self.rejected(plan(series=[{"context_tokens": CONTEXT, "cache": "warm", "concurrency": [1]}]))
        self.rejected(plan(series=[{"context_tokens": CONTEXT, "cache": "cold", "shared_prefix_tokens": 10,
                                    "concurrency": [1]}]))
        for shared in (None, 0, CONTEXT):
            s = {"context_tokens": CONTEXT, "cache": "reuse", "concurrency": [1]}
            if shared is not None:
                s["shared_prefix_tokens"] = shared
            self.rejected(plan(series=[s]))
        dup = {"context_tokens": CONTEXT, "cache": "cold", "concurrency": [1]}
        self.rejected(plan(series=[dup, dict(dup, concurrency=[2])]))

    def test_waves_must_be_planned_and_numbered(self):
        data = self.good()
        data["waves"][0]["concurrency"] = 3
        self.assertIn("is not a planned level", self.rejected(data))
        data = self.good()
        data["waves"][0]["context_tokens"] = 2048
        self.assertIn("is not a planned prompt size and cache condition", self.rejected(data))
        data = self.good()
        data["waves"][0]["cache"] = "reuse"
        self.rejected(data)
        data = self.good()
        data["waves"][1]["wave"] = 5
        self.assertIn("waves must be numbered", self.rejected(data))
        data = self.good()
        data["waves"][0]["requests"] = []
        self.rejected(data)

    def test_requests_fail_closed(self):
        def mutate(fn):
            data = self.good()
            fn(data["waves"][2]["requests"])
            return data
        self.assertIn("numbered 1, 2, 3", self.rejected(mutate(lambda rs: rs[1].update(id=3))))
        self.assertIn("numbered 1, 2, 3", self.rejected(mutate(lambda rs: rs[0].update(id=True))))
        self.assertIn("dispatch order", self.rejected(mutate(lambda rs: rs[0].update(dispatch_at_s=0.003))))
        self.rejected(mutate(lambda rs: rs[0].update(dispatch_at_s=-0.0001)))
        self.rejected(mutate(lambda rs: rs[0].update(outcome="cancelled")))
        self.rejected(mutate(lambda rs: rs[0].pop("done_at_s")))
        self.rejected(mutate(lambda rs: rs[0].update(end_at_s=2.0)))
        self.rejected(mutate(lambda rs: rs[0].update(first_visible_at_s=rs[0]["dispatch_at_s"])))
        self.rejected(mutate(lambda rs: rs[0].update(done_at_s=0.1)))
        self.rejected(mutate(lambda rs: rs[0].update(prompt_reused=-1)))
        self.rejected(mutate(lambda rs: rs[0].update(output_tokens=0)))
        self.rejected(mutate(lambda rs: rs[0].update(dispatch_at_s=float("inf"))))
        self.rejected(mutate(lambda rs: rs.__setitem__(0, {"id": 1, "dispatch_at_s": 0, "outcome": "timeout"})))
        self.rejected(mutate(lambda rs: rs.__setitem__(0, {"id": 1, "dispatch_at_s": 0.5, "outcome": "timeout",
                                                           "end_at_s": 0.4})))
        self.rejected(mutate(lambda rs: rs.__setitem__(0, dict(request(1, 0.0, outcome="failed"),
                                                               output_tokens=3))))

    def test_unreadable_file(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(wc.main([self.path("missing.json")]), 2)
        self.assertIn("Cannot read the session file", err.getvalue())


class Offline(unittest.TestCase):
    NETWORK = {"subprocess", "socket", "urllib", "http", "ssl", "asyncio", "multiprocessing", "requests"}

    def imports(self, module):
        tree = ast.parse(Path(module.__file__).read_text())
        names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        names |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        return names

    def test_no_process_or_network_imports(self):
        for module, allowed in ((wc, {"infergrade.file_choice"}), (controls, {"infergrade"})):
            with self.subTest(module=module.__name__):
                names = self.imports(module)
                self.assertFalse({n.split(".")[0] for n in names} & self.NETWORK)
                self.assertEqual({n for n in names if n.startswith("infergrade")}, allowed)

    def test_controls_run_without_processes_or_sockets(self):
        refuse = mock.Mock(side_effect=AssertionError("no processes or sockets"))
        with mock.patch.object(subprocess, "Popen", refuse), mock.patch.object(socket, "socket", refuse):
            rows = controls.check()
        self.assertTrue(all(expected == observed for _, _, expected, observed in rows))


class ReviewCriteria(Cli):
    """Methodology review criteria: intended send time, observed per-sequence context, few-request tails, overlap
    from timestamps and synthetic marking."""

    def test_dispatch_before_the_intended_send_time_is_rejected(self):
        data = session(levels((1, 0.2), (2, 0.2), (4, 0.2)))
        data["waves"][0]["send_at_s"] = 0.01
        code, _, err = self.run_reader(data)
        self.assertEqual(code, 2)
        self.assertIn("earlier than the wave's intended send time", err)
        data = session(levels((1, 0.2), (2, 0.2), (4, 0.2)))
        del data["waves"][0]["send_at_s"]
        self.assertEqual(self.run_reader(data)[0], 2)

    def test_requests_must_fit_the_observed_per_sequence_context(self):
        def plan(per_sequence, context):
            data = session([], series=[{"context_tokens": context, "cache": "cold", "concurrency": [1]}])
            data["conditions"]["observed_context_per_sequence_tokens"] = per_sequence
            return data
        code, _, err = self.run_reader(plan(1000 + OUTPUT - 1, 1000))
        self.assertEqual(code, 2)
        self.assertIn("exceed the observed per-sequence context", err)
        self.assertEqual(self.run_reader(plan(1000 + OUTPUT, 1000))[0], 0)
        data = plan(4096, 1000)
        del data["conditions"]["observed_context_per_sequence_tokens"]
        self.assertIn("missing field 'observed_context_per_sequence_tokens'", self.run_reader(data)[2])
        self.assertIn("4096 context tokens per sequence (observed)", self.text(plan(4096, 1000)))

    def test_few_requests_report_the_slowest_not_a_percentile(self):
        out = self.text(controls.build("boundary"))
        self.assertIn("Level 4: slowest of 12 requests: time to first visible text 2.16 s against a 2.00 s limit.",
                      out)
        self.assertIn("0.60 / =max / 0.60", out)
        self.assertIn("p95 of 24 requests: time to first visible text 8.91 s against a 2.00 s limit", out)

    def test_overlap_is_shown_from_timestamps(self):
        result = controls.read("serialized")
        level = result["series"][0]["levels"][2]
        self.assertEqual(level["peak_in_flight"], {"min": 1, "max": 1})
        self.assertEqual(result["series"][0]["levels"][1]["peak_in_flight"], {"min": 2, "max": 2})
        out = self.text(controls.build("serialized"))
        row = next(line for line in out.splitlines() if line.strip().startswith("4 "))
        self.assertEqual(row.split()[:2], ["4", "1"])

    def test_measured_sessions_are_not_marked_synthetic(self):
        data = controls.build("no_limit")
        data["synthetic"] = False
        out = self.text(data)
        for mark in ("SYNTHETIC FIXTURE", "[synthetic]", wc.SYNTHETIC_MARK):
            self.assertNotIn(mark, out)
        code, out, _ = self.run_reader(data, json_mode=True)
        self.assertFalse(json.loads(out)["series"][0]["statement"].startswith(wc.SYNTHETIC_MARK))

    def test_synthetic_results_are_marked_on_each_series(self):
        out = self.text(controls.build("boundary"))
        results = [line for line in out.splitlines() if line.strip().startswith("Result")]
        self.assertEqual(len(results), 3)
        self.assertTrue(all(wc.SYNTHETIC_MARK in line for line in results))
        headings = [line for line in out.splitlines() if line.startswith(("Cold prompt", "Prompt reuse"))]
        self.assertTrue(headings and all(line.endswith("[synthetic]") for line in headings))


class ReviewCorrections(Cli):
    """DR findings F1 to F4, reproduced exactly as reported against e22fa856, plus the valid cases they must not
    disturb."""

    @staticmethod
    def complete(r, first, done, processed, reused=0, output=128):
        r.pop("end_at_s", None)
        r.update(outcome="completed", first_visible_at_s=first, done_at_s=done, prompt_processed=processed,
                 prompt_reused=reused, output_tokens=output)

    @staticmethod
    def reject(r):
        for key in wc.COMPLETED_FIELDS:
            r.pop(key, None)
        r.update(outcome="failed", end_at_s=r["dispatch_at_s"])

    # F1 --------------------------------------------------------------------------------------------------------------

    def f1_session(self):
        """DR repro: the `rejected` control (4 declared slots) with all 8 level-8 requests completed together."""
        data = controls.build("rejected")
        for w in data["waves"]:
            if w["concurrency"] == 8:
                for r in w["requests"]:
                    self.complete(r, 0.5, 4.0, 1024)
        return data

    def test_f1_more_receiving_than_declared_slots_is_withheld(self):
        s = only_series(self.f1_session())
        level8 = s["levels"][3]
        self.assertEqual(level8["status"], "invalid")
        self.assertEqual([w["problems"] for w in level8["invalid_waves"]], [["slot_contradiction"]] * 3)
        self.assertEqual((level8["peak_in_flight"], level8["peak_receiving"]), ({"min": 8, "max": 8},) * 2)
        self.assertEqual((s["verdict"], s["highest_passing"], s["unresolved_level"]), ("unresolved", 4, 8))
        self.assertIn("This is not a boundary", s["statement"])
        self.assertNotIn("8 simultaneous", s["statement"])
        out = self.text(self.f1_session())
        self.assertIn("8 requests were receiving output at one instant, more than the declared 4 server slots: either "
                      "the server ran more requests at once than declared, so its per-sequence context may differ "
                      "too, or output reached the client late; the timings cannot tell which", out)
        self.assertIn("Next: Check the server's actual slot count and per-sequence context", out)
        self.assertNotIn("wait for a free slot", out)

    def test_f1_queued_requests_beyond_the_slots_are_not_a_contradiction(self):
        # Valid control: 8 in flight from the client's view, at most 4 receiving output at once.
        level8 = next(s for s in controls.read("boundary")["series"]
                      if (s["context_tokens"], s["cache"]) == (4096, "cold"))["levels"][3]
        self.assertEqual((level8["status"], level8["peak_in_flight"], level8["peak_receiving"]),
                         ("fail", {"min": 8, "max": 8}, {"min": 4, "max": 4}))
        self.assertNotIn("invalid_waves", level8)
        # A later request whose first text arrives exactly when an earlier one ends does not overlap it.
        w = wave(2, 0.2)
        w["requests"][0].update(first_visible_at_s=0.2, done_at_s=1.0)
        w["requests"][1].update(first_visible_at_s=1.0, done_at_s=1.5)
        data = session([w] * 3, series=[{"context_tokens": CONTEXT, "cache": "cold", "concurrency": [2]}])
        data["conditions"]["server_slots"] = 1
        level = only_series(data)["levels"][0]
        self.assertEqual((level["status"], level["peak_receiving"]), ("pass", {"min": 1, "max": 1}))

    def test_f1_receiving_is_unchanged_by_a_constant_delivery_delay_and_ignores_failures(self):
        def req(first, done, outcome="completed"):
            return {"outcome": outcome, "dispatch": Fraction(0), "first_visible": Fraction(first),
                    "done": Fraction(done), "end": Fraction(done)}
        timeline = [req("0.2", "1.0"), req("0.5", "1.2"), req("1.0", "1.4")]
        delayed = [dict(r, first_visible=r["first_visible"] + Fraction("0.3"), done=r["done"] + Fraction("0.3"))
                   for r in timeline]
        self.assertEqual(wc.peak_receiving(timeline), 2)
        self.assertEqual(wc.peak_receiving(delayed), 2)
        self.assertEqual(wc.peak_receiving(timeline + [req("0.1", "2.0", outcome="timeout")]), 2)

    def test_f1_oversubscribed_control_would_have_read_no_limit(self):
        s = controls.read("oversubscribed")["series"][0]
        self.assertEqual(statuses(s), [(1, "pass"), (2, "pass"), (4, "pass"), (8, "invalid")])
        self.assertEqual(s["levels"][3]["peak_receiving"], {"min": 8, "max": 8})

    # F2 --------------------------------------------------------------------------------------------------------------

    def test_f2_token_only_reuse_never_stands_for_the_prefix(self):
        # DR repro A: every request reports 1 reused token and 4095 processed.
        data = controls.build("no_limit")
        for w in data["waves"]:
            for r in w["requests"]:
                r.update(prompt_reused=1, prompt_processed=4095)
        s = only_series(data)
        self.assertEqual(statuses(s), [(1, "unverified"), (2, "unverified"), (4, "unverified")])
        self.assertEqual((s["verdict"], s["highest_passing"]), ("unresolved", None))
        self.assertIn("No level is resolved", s["statement"])
        out = self.text(data)
        self.assertIn("runtime counts did not confirm reuse of the whole 3584-token shared prefix in 12 of 12 "
                      "completed requests (tokens reused per request at this level: 1)", out)

    def test_f2_varied_reuse_depths_are_never_pooled(self):
        # DR repro B: the first request of each wave reports 1 reused token, the rest the whole prefix.
        data = controls.build("no_limit")
        for w in data["waves"]:
            w["requests"][0].update(prompt_reused=1, prompt_processed=4095)
        s = only_series(data)
        self.assertEqual(statuses(s), [(1, "unverified"), (2, "unverified"), (4, "unverified")])
        self.assertEqual(s["levels"][2]["prompt_reused_tokens"], {"min": 1, "max": 3584})
        row = next(line for line in self.text(data).splitlines() if line.strip().startswith("4 "))
        self.assertIn("1-3584", row)  # the text table shows the achieved reuse, not only the declared prefix

    def test_f2_partial_reuse_is_unverified_and_whole_prefix_counts(self):
        for reused, status in ((1, "unverified"), (899, "unverified"), (900, "pass")):
            with self.subTest(reused=reused):
                waves = CacheConditions.reuse_waves(None, 900)
                waves[1]["requests"][1].update(prompt_reused=reused, prompt_processed=CONTEXT - reused)
                s = only_series(session(waves, series=CacheConditions.REUSE))
                self.assertEqual(statuses(s)[1], (2, status))
        s = controls.read("partial_reuse")["series"][0]
        self.assertEqual(statuses(s), [(1, "pass"), (2, "pass"), (4, "unverified"), (8, "fail")])
        self.assertIn("planned to reuse their whole 3584-token shared prefix", s["statement"])

    # F3 --------------------------------------------------------------------------------------------------------------

    def test_f3_a_pass_with_fewer_in_flight_names_the_achieved_count(self):
        # DR repro: budget 2, quantile 0.5, 2 of 4 requests instantly rejected in one level-4 wave.
        data = controls.build("no_limit")
        data["limits"].update(max_failed_requests=2, quantile=0.5)
        w = next(w for w in data["waves"] if w["concurrency"] == 4)
        for r in w["requests"][2:]:
            self.reject(r)
        s = only_series(data)
        level4 = s["levels"][2]
        self.assertEqual((level4["status"], level4["peak_in_flight"]), ("pass", {"min": 2, "max": 4}))
        self.assertIn(": 4 requests sent together, with as few as 2 in flight at once after early failures (2 of 12 "
                      "requests failed), the top of the tested range.", s["statement"])
        self.assertNotIn("4 simultaneous requests", s["statement"])
        # Without early failures the level is named as before.
        self.assertIn(": 4 simultaneous requests, the top", controls.read("no_limit")["series"][0]["statement"])

    # F4 --------------------------------------------------------------------------------------------------------------

    def f4_session(self, first, limit=0.2):
        data = controls.build("serial_only")
        data["limits"]["first_visible_s"] = limit
        for w in data["waves"]:
            w["requests"][0]["first_visible_at_s"] = first
        return data

    def test_f4_a_miss_never_prints_equal_to_its_limit(self):
        # DR repro: limit 0.2 s, first visible text at 0.2004 s.
        out = self.text(self.f4_session(0.2004))
        self.assertIn("time to first visible text 0.2004 s against a 0.2000 s limit", out)
        self.assertNotIn("0.20 s against a 0.20 s limit", out)
        reason = only_series(self.f4_session(0.2004))["levels"][0]["reasons"][0]
        self.assertEqual((reason["value"], reason["limit"]), (0.2004, 0.2))
        reason = only_series(self.f4_session(0.20004))["levels"][0]["reasons"][0]
        self.assertGreater(reason["value"], reason["limit"])  # below 4 decimals the JSON keeps them apart too
        self.assertIn("0.20004 s against a 0.20000 s limit", self.text(self.f4_session(0.20004)))
        self.assertIn("slowest of 3 requests: time to first visible text 2.16 s against a 2.00 s limit",
                      self.text(controls.build("boundary")).replace("12 requests", "3 requests"))

    def test_f4_a_miss_closer_than_any_shown_decimal_still_reads_as_over(self):
        data = self.f4_session(0.20000000000001)
        reason = only_series(data)["levels"][0]["reasons"][0]
        self.assertGreater(reason["value"], reason["limit"])
        self.assertIn("time to first visible text just over the 0.20 s limit (by less than 1e-10 s)", self.text(data))

    def test_f4_limits_print_as_declared_and_equal_values_meet_them(self):
        out = self.text(self.f4_session(0.2004, limit=0.2004))
        self.assertIn("first visible text at most 0.2004 s", out)
        self.assertEqual(only_series(self.f4_session(0.2004, limit=0.2004))["levels"][0]["status"], "pass")

    def test_f4_dispatch_skew_never_prints_equal_to_the_allowance(self):
        data = session(levels((1, 0.2), (2, 0.2), (4, 0.2)))
        last = data["waves"][-1]["requests"][3]
        last.update(dispatch_at_s=0.0504, first_visible_at_s=0.2504, done_at_s=1.2504)
        out = self.text(data)
        self.assertIn("the last request was sent 0.0504 s after the intended send time, more than the 0.0500 s "
                      "allowed", out)


if __name__ == "__main__":
    unittest.main()
