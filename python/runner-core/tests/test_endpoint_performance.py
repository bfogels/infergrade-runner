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

SENT = {"temperature": 0.0}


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
                                (("server", "gpu_layers"), -1), (("simulate",), True)):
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

    def rows(self, *requests, scheduled=None):
        """Each request: (events, overrides). Events are (milliseconds, field, text)."""
        records, raws = [], []
        for number, (events, extra) in enumerate(requests):
            if events is None:
                continue
            meta = {"session_num": number, "benchmark_phase": "profiling", "request_start_ns": 0, "request_end_ns": 10 ** 9}
            answers = [ms for ms, field, text in events if field == "content" and text]
            metrics = {"request_latency": {"value": 1000.0}, "output_token_count": {"value": len(answers)}}
            if answers:
                metrics["time_to_first_output_token"] = {"value": answers[0] + extra.get("drift", 0)}
            records.append({"metadata": dict(meta, was_cancelled=extra.get("cancelled", False)), "metrics": metrics, "error": extra.get("error")})
            raws.append({"metadata": meta, "start_perf_ns": 0, "status": extra.get("status", 200), "payload": extra.get("payload", SENT),
                         "responses": [{"perf_ns": ms * 10 ** 6, "packets": [{"value": json.dumps({"choices": [{"delta": {field: text}}]})}]}
                                       for ms, field, text in events] + [{"perf_ns": 1, "packets": [{"value": "[DONE]"}]}]})
        (self.folder / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(records)))
        (self.folder / "profile_export_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raws))
        return perf.account(self.folder, scheduled or len(requests), SENT)

    ANSWER = [(0, "content", ""), (200, "content", "Blue")]

    def test_every_request_gets_one_outcome(self):
        rows = self.rows((self.ANSWER, {}), ([(300, "reasoning_content", "hm"), (3000, "content", "Blue")], {}),
                         ([(300, "reasoning_content", "hm")], {}), ([], {}), (self.ANSWER, {"error": {"type": "x"}}),
                         (self.ANSWER, {"status": 500}), (self.ANSWER, {"cancelled": True}), ([(200, "content", "  ")], {}),
                         (self.ANSWER, {"drift": 100}), (None, {}))
        self.assertEqual([row["outcome"] for row in rows], ["answered", "answered", "no_answer", "no_answer", "failed", "failed",
                                                            "failed", "no_answer", "timing_disagrees", "missing"])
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
        for request in (([(300, "content", "<think>hm</think>"), (3000, "content", "Blue")], {}), (self.ANSWER, {"drift": 50}), (None, {})):
            summary = perf.summarize(self.rows((self.ANSWER, {}), request), 2000)
            self.assertIsNotNone(summary["withheld"])
            self.assertIsNone(summary["first_answer_ms"])
            self.assertNotIn("on_time", summary)

    def test_changed_settings_and_unscheduled_requests_are_refused(self):
        with self.assertRaisesRegex(lane.HarnessError, "requested settings"):
            self.rows((self.ANSWER, {"payload": {"temperature": 1}}))
        with self.assertRaisesRegex(lane.HarnessError, "never scheduled"):
            self.rows((self.ANSWER, {}), (self.ANSWER, {}), scheduled=1)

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

    def run_perf(self, request):
        return perf.run(request, self.work / "out", lane.default_cache())

    def test_two_load_levels_on_a_managed_server(self):
        report = self.run_perf(performance_request(self.work))
        self.assertEqual((report["state"], report["evidence_tier"], report["request"]["slots"]), ("complete", "managed_local_run", 2))
        self.assertEqual([(level["concurrency"], level["summary"]["answered"], level["summary"]["on_time"]) for level in report["levels"]],
                         [(1, 6, 6), (2, 6, 6)])
        text = (self.work / "out/report.json").read_text()
        self.assertNotIn(str(self.work), text)
        self.assertNotIn("Blue", text)
        self.assertNotIn(str(self.work), subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout)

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
