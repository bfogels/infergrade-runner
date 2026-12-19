"""Accounting and timing rules, then real AIPerf against a stand-in server (opt-in).

Opt-in tests need `infergrade public-benchmark prepare` and INFERGRADE_TEST_PUBLIC_HARNESS=1.
No model runs, so no time here says anything about a model.
"""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from infergrade import endpoint_performance as perf
from infergrade import public_harness as lane
from test_public_harness import make_request

REQUEST = {"load": {"requests_per_level": 0}, "reply": {"max_tokens": 64, "thinking": False}, "limits": {"request_timeout_seconds": 5}}


def performance_request(work, requests=6, levels=(1, 2), target=2000, thinking=False, **behavior):
    lane_request = make_request(work, **behavior)
    return {"request_version": perf.REQUEST_VERSION, "workload": "short-chat-30-v1", "model": lane_request["model"],
            "server": lane_request["server"], "load": {"concurrency": list(levels), "requests_per_level": requests},
            "reply": {"max_tokens": 64, "thinking": thinking}, "first_answer_target_ms": target,
            "limits": {"wall_seconds": 60, "request_timeout_seconds": 20}}


class ValidationTests(unittest.TestCase):
    def test_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            good = performance_request(Path(temporary))
            perf.validate_request(good)
            for path, value in ((("load", "concurrency"), [2, 1]), (("load", "concurrency"), []), (("load", "concurrency"), [1, 99]),
                                (("load", "requests_per_level"), 1), (("load", "extra"), 1), (("reply", "thinking"), "yes"),
                                (("workload",), "mine"), (("first_answer_target_ms",), 0), (("limits", "wall_seconds"), 1),
                                (("server", "gpu_layers"), -1), (("simulate",), True),
                                (("server",), {"mode": "attach", "url": "http://127.0.0.1:8000", "model_name": "m"})):
                request = copy.deepcopy(good)
                node = request
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.subTest(path=path, value=value), self.assertRaises(lane.HarnessError):
                    perf.validate_request(request)

    def test_requests_carry_the_plain_greedy_sampler(self):
        body = perf.request_body({"reply": {"max_tokens": 9, "thinking": True}})
        self.assertEqual((body["temperature"], body["max_tokens"], body["repeat_penalty"], body["samplers"]), (0.0, 9, 1.0, ["temperature"]))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})


class AccountingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def rows(self, *requests, scheduled=None, duplicate=False):
        """Each request: (events, overrides). Events are (milliseconds, field, text)."""
        request = dict(REQUEST, load={"requests_per_level": scheduled or len(requests)})
        records, raws = [], []
        for number, (events, extra) in enumerate(requests):
            if events is None:
                continue
            meta = {"session_num": number, "x_request_id": "id-%d" % number, "benchmark_phase": "profiling", "request_start_ns": 1 + number * 10 ** 9,
                    "request_end_ns": 1 + number * 10 ** 9 + extra.get("seconds", 1) * 10 ** 9}
            answers = [ms for ms, field, text in events if field == "content" and text]
            metrics = {"request_latency": {"value": 1000.0}}
            if answers:
                metrics["time_to_first_output_token"] = {"value": answers[0] + extra.get("drift", 0)}
            records.append({"metadata": dict(meta, was_cancelled=extra.get("cancelled", False)), "metrics": metrics, "error": extra.get("error")})
            last = {"choices": [{"delta": {}, "finish_reason": extra.get("finish", "stop")}], "usage": extra.get("usage", {"completion_tokens": 2})}
            payload = {**perf.request_body(request), "messages": [{"role": "user", "content": "q%d" % (number % 3)}], **extra.get("payload", {})}
            if extra.get("raw", True):
                raws.append({"metadata": dict(meta, x_request_id=extra.get("raw_id", "id-%d" % number)), "start_perf_ns": 0, "status": extra.get("status", 200), "payload": payload,
                             "responses": [{"perf_ns": ms * 10 ** 6, "packets": [{"value": json.dumps({"choices": [{"delta": {field: text}}]})}]}
                                           for ms, field, text in events] + [{"perf_ns": 1, "packets": [{"value": json.dumps(last)}, {"value": "[DONE]"}]}]})
        records += records[:1] if duplicate else []
        (self.folder / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(records)))
        (self.folder / "profile_export_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raws))
        return perf.account(self.folder, request, ["q0", "q1", "q2"])

    ANSWER = [(0, "content", ""), (200, "content", "Blue")]

    def test_every_request_gets_one_outcome(self):
        rows = self.rows((self.ANSWER, {}), ([(300, "reasoning_content", "hm"), (3000, "content", "Blue")], {}),
                         ([(300, "reasoning_content", "hm")], {}), ([], {}), (self.ANSWER, {"error": {"type": "x"}}),
                         (self.ANSWER, {"status": 500}), (self.ANSWER, {"cancelled": True}), ([(200, "content", "  ")], {}),
                         (self.ANSWER, {"drift": 100}), (None, {}), (self.ANSWER, {"finish": None}), (self.ANSWER, {"finish": "content_filter"}),
                         (self.ANSWER, {"usage": {"completion_tokens": 65}}), (self.ANSWER, {"error": {"type": "x"}, "raw": False}))
        self.assertEqual([row["outcome"] for row in rows], ["answered", "answered", "no_answer", "no_answer", "failed", "failed",
                                                            "failed", "no_answer", "timing_disagrees", "missing", "failed",
                                                            "failed", "failed", "failed"])
        self.assertEqual([row["first_answer_ms"] for row in rows][:3], [200, 3000, None])
        self.assertTrue(rows[1]["separate_thinking"])

    def test_a_two_second_target_fails_an_answer_at_three_seconds(self):
        summary = perf.summarize(self.rows((self.ANSWER, {}), ([(300, "reasoning_content", "hm"), (3000, "content", "Blue")], {})), 2000)
        self.assertEqual((summary["on_time"], summary["on_time_share"], summary["first_answer_ms"]), (1, 0.5, {"p50": 200, "p95": 3000}))

    def test_requests_without_an_answer_are_misses_not_gaps(self):
        summary = perf.summarize(self.rows((self.ANSWER, {}), ([(300, "reasoning_content", "hm")], {}), (self.ANSWER, {"status": 500})), 2000)
        self.assertEqual((summary["on_time"], summary["scheduled"]), (1, 3))
        self.assertEqual(summary["first_answer_ms"], {"p50": None, "p95": None})

    def test_timing_is_withheld_when_it_cannot_be_trusted(self):
        for request in (([(300, "content", "<think>hm</think>"), (3000, "content", "Blue")], {}), ([(24, "content", "[THINK]hm[/THINK] Blue")], {}),
                        (self.ANSWER, {"drift": 50}), (None, {})):
            summary = perf.summarize(self.rows((self.ANSWER, {}), request), 2000)
            self.assertIsNotNone(summary["withheld"])
            self.assertIsNone(summary["first_answer_ms"])
            self.assertNotIn("on_time", summary)

    def test_blank_lines_are_not_the_first_answer(self):
        rows = self.rows(([(20, "content", "\n\n"), (300, "reasoning_content", "hm"), (3000, "content", "Blue")], {}),
                         ([(20, "content", "\n\n"), (40, "content", "Blue")], {}))
        summary = perf.summarize(rows, 2000, thinking=False)
        self.assertEqual(([row["first_answer_ms"] for row in rows], summary["on_time"], summary["withheld"]), ([3000, 40], 1, None))

    def test_untagged_thinking_is_not_taken_for_an_answer(self):
        """Thinking was requested, the server reports none, and the text may be all thinking."""
        rows = self.rows((self.ANSWER, {"finish": "length"}))
        self.assertIsNone(perf.summarize(rows, 2000)["withheld"])
        self.assertIn("not reported separately", perf.summarize(rows, 2000, thinking=True)["withheld"])
        self.assertEqual(perf.summarize(rows, 2000)["hit_token_cap"], 1)

    def test_a_timeout_lasts_until_the_client_gave_up(self):
        timeout = {"error": {"type": "TimeoutError"}, "seconds": 0}
        summary = perf.summarize(self.rows((self.ANSWER, {}), (self.ANSWER, timeout)), 2000)
        self.assertEqual(summary["seconds_to_drain"], 6.0)  # second request starts at 1 s and waits 5 s
        self.assertAlmostEqual(summary["on_time_per_second"], 1 / 6)
        gateway = {"error": {"type": "HTTPError", "code": 504, "message": "Gateway Timeout"}, "seconds": 0}
        self.assertEqual(perf.summarize(self.rows((self.ANSWER, {}), (self.ANSWER, gateway)), 2000)["seconds_to_drain"], 1.0)

    def test_a_stalled_failure_still_counts_toward_the_time(self):
        """Its own record ends at the last event, 4 s before the client was done with it."""
        rows = self.rows((self.ANSWER, {"seconds": 1}), (self.ANSWER, {"error": {"type": "x"}, "seconds": 0}))
        self.assertEqual(perf.summarize(rows, 2000)["seconds_to_drain"], 1.0)
        self.assertEqual(perf.client_seconds(self.folder), 0.0)
        (self.folder / "profile_export_aiperf.json").write_text(json.dumps(
            {"start_time": "2026-12-19T12:53:13.25", "end_time": "2026-12-19T12:53:18.25"}))
        self.assertEqual(perf.summarize(rows, 2000, client_took=perf.client_seconds(self.folder))["seconds_to_drain"], 5.0)

    def test_load_and_tokens_are_reported_only_if_known(self):
        rows = self.rows((self.ANSWER, {"seconds": 3}), (self.ANSWER, {"seconds": 3}), (self.ANSWER, {"usage": {}}))
        summary = perf.summarize(rows, None)
        self.assertEqual((summary["peak_in_flight"], summary["tokens"], summary["thinking_tokens"]), (3, None, None))

    def test_a_client_that_did_nothing_is_not_a_complete_run(self):
        def problem(exit_code, *requests):
            return perf.level_problem(perf.summarize(self.rows(*requests), None), exit_code)

        failed = (self.ANSWER, {"error": {"type": "x"}})
        self.assertEqual(problem(0, (None, {}), (None, {})), "client_records_incomplete")
        self.assertEqual(problem(0, (self.ANSWER, {"drift": 50})), "timing_disagrees")
        self.assertEqual(problem(1, failed, (self.ANSWER, {})), "client_failed")
        self.assertIsNone(problem(1, failed, failed))  # every request failed: a result, not a broken client
        self.assertIsNone(problem(0, (self.ANSWER, {})))

    def test_changed_requests_duplicates_and_strangers_are_refused(self):
        for change in ({"temperature": 1}, {"messages": [{"role": "user", "content": "other"}]}):
            with self.assertRaisesRegex(lane.HarnessError, "not sent as requested"):
                self.rows((self.ANSWER, {"payload": change}))
        with self.assertRaisesRegex(lane.HarnessError, "different requests"):
            self.rows((self.ANSWER, {"raw_id": "other"}))
        for options in ({"scheduled": 1}, {"duplicate": True}):
            with self.assertRaisesRegex(lane.HarnessError, "twice, or one that was never scheduled"):
                self.rows((self.ANSWER, {}), (self.ANSWER, {}), **options)

    def test_only_known_error_names_leave_the_client(self):
        (self.folder / "client.log").write_text("--model-names '/Users/someone/AcmeSecretError'\nProjectFalconTimeout?\nConnectionError: x\n")
        level = self.folder / "load-1"
        level.mkdir()
        errors = ({"type": "Bad Request", "code": 400}, {"type": "TimeoutError"}, {"type": "/tmp/secret"}, None)
        (level / "profile_export.jsonl").write_text("".join(json.dumps({"error": error}) + "\n" for error in errors))
        self.assertEqual(perf.client_errors(self.folder), ["ConnectionError", "HTTP 400", "TimeoutError", "other"])
        self.assertEqual(perf.client_errors(self.folder / "absent"), [])

    def test_percentile_counts_every_request(self):
        self.assertEqual(perf.percentile([1, 2, 3, 4], 0.5), 2)
        self.assertEqual(perf.percentile([1] * 19 + [None], 0.95), 1)
        self.assertIsNone(perf.percentile([1] * 18 + [None] * 2, 0.95))


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealClientTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_client_needs_nothing_from_the_network_or_this_machines_caches(self):
        """It used to fetch a word list at start, and passed only where one was already cached."""
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "aiperf"), lane.default_cache())
        settings = perf.client_settings(home, self.work)
        self.assertTrue(any(Path(settings["TIKTOKEN_CACHE_DIR"]).iterdir()))
        with tempfile.TemporaryDirectory(dir="/tmp") as empty, mock.patch.dict(os.environ, TMPDIR=empty):
            self.assertEqual(self.run_perf(performance_request(self.work, requests=2, levels=(1,)))["state"], "complete")

    def run_perf(self, request):
        return perf.run(request, self.work / "out", lane.default_cache())

    def test_two_load_levels_on_a_managed_server(self):
        report = self.run_perf(performance_request(self.work))
        self.assertEqual((report["state"], report["evidence_tier"], report["request"]["slots"]), ("complete", "managed_local_run", 2),
                         (self.work / "out/private/client.log").read_text()[-4000:])
        self.assertEqual([(level["concurrency"], level["summary"]["answered"], level["summary"]["on_time"]) for level in report["levels"]],
                         [(1, 6, 6), (2, 6, 6)])
        self.assertEqual([level["summary"]["peak_in_flight"] for level in report["levels"]], [1, 2])
        self.assertTrue(report["sampler_confirmed_by_server_log"])
        text = (self.work / "out/report.json").read_text()
        self.assertNotIn(str(self.work), text)
        self.assertNotIn("Blue", text)
        self.assertNotIn(str(self.work), subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout)

    def test_cut_streams_are_failures_and_a_silent_client_is_not_complete(self):
        cut = self.run_perf(performance_request(self.work, requests=2, levels=(1,), cut=True))
        self.assertEqual((cut["levels"][0]["summary"]["failed"], cut["levels"][0]["summary"]["on_time"]), (2, 0))
        with mock.patch.object(perf, "client_command", return_value=["true"]):
            silent = perf.run(performance_request(self.work, requests=2, levels=(1,)), self.work / "silent", lane.default_cache())
        self.assertEqual((silent["state"], silent["stopped_by"]), ("incomplete", "client_records_incomplete"))

    def test_a_server_that_dies_is_not_a_server_at_its_limit(self):
        request = performance_request(self.work, requests=4, dies_after=2)
        port = lane._free_port()
        with lane.leashed(lane.server_command(request, port, 2), lane._base_env({}), self.work / "own.log", self.work):
            time.sleep(0.5)
            report = self.run_perf(dict(request, model={"label": "mine"}, server={
                "mode": "attach", "url": "http://127.0.0.1:%d/v1" % port, "model_name": "m"}))
        self.assertEqual((report["state"], report["stopped_by"], len(report["levels"])), ("incomplete", "server_gone", 1))

    def test_thinking_first_then_an_answer_at_three_seconds_on_an_attached_server(self):
        request = performance_request(self.work, requests=2, levels=(1,), thinking=True,
                                      stream=[[0.3, "reasoning_content", "hm"], [3.0, "content", "Blue"]])
        port = lane._free_port()
        with lane.leashed(lane.server_command(request, port), lane._base_env({}), self.work / "own.log", self.work) as own:
            time.sleep(0.5)
            report = self.run_perf(dict(request, model={"label": "mine"}, server={
                "mode": "attach", "url": "http://127.0.0.1:%d/v1" % port, "model_name": "m"}))
            self.assertIsNone(own.poll())
        summary = report["levels"][0]["summary"]
        self.assertEqual((report["evidence_tier"], summary["answered"], summary["on_time"]), ("community_observation", 2, 0))
        self.assertTrue(2900 < summary["first_answer_ms"]["p50"] < 3300, summary)


if __name__ == "__main__":
    unittest.main()
