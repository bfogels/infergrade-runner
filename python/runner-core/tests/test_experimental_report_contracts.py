"""Exercise both lane writers and their offline readers with synthetic replies and a simulated clock.

All data stays in temporary directories. No server, subprocess, port or accelerator.
"""
import contextlib
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import endpoint_performance as perf
from infergrade import experimental_jobs as worker
from infergrade import public_harness as lane
from infergrade import public_harness_compare as comparison
from test_public_harness import make_request
from test_server_packet_a import packet as first
from test_server_packet_b import packet as second, seen


def replies(folder, request, _planned):
    """Stand in for the load generator's per-request observations, before aggregation."""
    rows = []
    level = int(folder.name.split("-", 1)[1])
    offset = request["load"]["concurrency"].index(level) * 10
    for n in range(request["load"]["requests_per_level"]):
        start = (1_800_000_000 + offset) * 10**9 + (n // level) * 10**8
        row = {"request": n, "outcome": "answered", "first_token_ms": 20.0, "first_answer_ms": 20.0,
               "started_ns": start, "ended_ns": start + 80_000_000, "total_ms": 80.0, "finish_reason": "stop",
               "separate_thinking": False, "inline_thinking": False, "tokens": 5, "thinking_tokens": None,
               "prompt_tokens": 5, "reused_prompt_tokens": 0}
        if request["workload"] == perf.DOCUMENTS:
            row["kind"] = perf.KINDS[n % len(perf.KINDS)]
        rows.append(row)
    return rows


@unittest.skipUnless(os.name == "posix", "the two lanes run on macOS and Linux")
class ReportContracts(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.cache = self.work / "cache"
        assets = self.work / "assets"
        assets.mkdir()
        self.base = make_request(assets)
        server, model = self.base["server"], self.base["model"]
        self.found = {"server": server["binary"], "server_sha256": server["binary_sha256"], "model": model["path"]}
        stack.enter_context(mock.patch.dict(first.MODEL, sha256=model["sha256"]))
        stack.enter_context(mock.patch.dict(second.REHEARSAL, model={**model, "file": "model.gguf"}))

        panel = lane.load_panel("ifbench-30-v1")
        metrics = lane.METRICS[panel["benchmark"]]
        rows = [{"key": key, "prompt": "example"} for key in panel["item_ids"]]
        items = [lane._item(key, "example", "stop", 5, 5, 0.1, None, dict.fromkeys(metrics, float(i % 2)), metrics, 256)
                 for i, key in enumerate(panel["item_ids"])]
        grades = [item["scores"] for item in items]
        clock = mock.Mock(monotonic=mock.Mock(side_effect=itertools.count(100, 10)), time=mock.Mock(side_effect=itertools.count(1_700_000_000, 100)))
        watch = mock.Mock()
        watch.report.return_value = perf.card_readings.Watch().report(on_cards=False)
        child = mock.Mock(returncode=0, poll=lambda: 0)
        def finished(_command, _env, log, _cwd):
            log.touch()
            return contextlib.nullcontext(child)

        def ingest(work, *_args):
            return items if (work.parent / "harness.log").is_file() else []

        for patch in (
            mock.patch("subprocess.Popen", side_effect=AssertionError("unexpected child process")),
            mock.patch("socket.socket.connect", side_effect=AssertionError("unexpected network access")),
            mock.patch.object(lane, "time", clock), mock.patch.object(perf, "time", clock),
            mock.patch.object(lane, "leashed", side_effect=finished),
            mock.patch("socket.create_connection", side_effect=ConnectionRefusedError),
            mock.patch.object(lane, "_free_port", return_value=9001), mock.patch.object(lane, "_wait_ready"),
            mock.patch.object(lane, "machine_sample", return_value={"system": "Linux", "pressure_level": 1, "swap_used_mb": 0}),
            mock.patch.object(lane, "competing_benchmark", return_value=False),
            mock.patch.object(lane, "verify_prepared", side_effect=lambda home, spec, *_: {  # as the lane describes the files that it checked
                "name": spec["name"], "packages": [{"name": one["name"], "version": one["version"], "files_verified": 3} for one in spec["packages"]], "lock_sha256": spec["lock_sha256"]}),
            mock.patch.object(lane, "read_rows", return_value=rows),
            mock.patch.object(lane, "ingest", side_effect=ingest),
            mock.patch.object(lane, "_regrade_evalscope", return_value=grades),
            mock.patch.object(lane, "_authors_grades", return_value={metric: [score[metric] for score in grades] for metric in metrics}),
            mock.patch.object(perf.card_readings, "Watch", return_value=contextlib.nullcontext(watch)),
            mock.patch.object(perf, "hardware", return_value={"system": "Linux", "architecture": "x86_64", "cpus": 1,
                                                             "chip": "test", "gpus": [], "visible_gpus": ""}),
            mock.patch.object(perf, "account", side_effect=replies), mock.patch.object(perf, "client_seconds", return_value=9.0),
            mock.patch.object(perf, "write_conversations", return_value=[]), mock.patch.object(lane, "_jsonl", return_value=[]),
        ):
            stack.enter_context(patch)

    def run_job(self, name, request):
        folder = self.work / name
        folder.mkdir()
        server = request["server"]
        setup = {key: request[key] for key in ("model", "server")}
        path = folder / "setups.json"
        path.write_text(json.dumps({"setups": {"local": setup}}))
        setups = worker.load_setups(path)
        kind = "public-benchmark" if "panel" in request else "endpoint-performance"
        job = worker.validate_job({"job_version": worker.JOB_VERSION, "setup": "local", "type": kind,
                                   **{key: value for key, value in request.items() if key not in (*setup, "request_version")}})
        self.assertEqual(worker.build_request(job, setups), request)
        observed = seen("cuda" if server["gpu_layers"] else "cpu", server["context_tokens"])
        observed["slots"] = max(request.get("load", {}).get("concurrency", [1]))
        if kind == "public-benchmark":
            count = len(lane.load_panel(request["panel"])["item_ids"])
        else:
            count = request["load"]["requests_per_level"] * len(request["load"]["concurrency"])
        expected = folder / "expected.log"
        expected.write_text(self.reply_logged("test -> greedy") * count)
        evidence = lane._server_evidence(expected)
        self.assertEqual(evidence["lengths"], [5] * count)
        with mock.patch.object(lane, "observe_server", return_value=observed), mock.patch.object(lane, "_server_evidence", return_value=evidence):
            written = worker.run_job(job, folder, setups, self.cache, lambda line: None)
        report = json.loads((folder / "run-1/report.json").read_text())
        self.assertEqual(report["state"], "complete")
        self.assertFalse(report["publishable"])
        self.assertEqual(written, report)
        self.assertEqual(worker.run_job(job, folder, setups, self.cache, lambda line: None), report)
        self.assertFalse((folder / "run-2").exists())
        self.results[name] = (job, report)
        if kind == "public-benchmark":
            if request["panel"] == "ifbench-30-v1":
                self.assertNotIn("server_log_start", report["attempts"][0])
            logged = report["attempts"][0]["server_logged"]
            self.assertEqual(logged["generations"], len(report["items"]))
            self.assertEqual(logged["output_tokens"], sum(item["output_tokens"] for item in report["items"]))
            expected.replace(folder / "run-1/private/server.log")  # the regrade reads the log itself, not what the run was told it holds
            self.regrades[name] = lane.rescore(folder / "run-1", self.cache)
        return report

    def reply_logged(self, chain):
        """What llama-server logs for one reply of five tokens under the sampler of the panels."""
        params = ", ".join("%s = %s" % ("temp" if key == "temperature" else key, value) for key, value in lane.sampler(self.base).items())
        return "sampler chain: %s\nsampler params: %s |\nslot print_timing: id 0 | eval time = 1.0 ms / 5 tokens\n" % (chain, params)

    def panel_request(self):
        return {**self.base, "server": first.server_request(self.found, "cpu", 8192),
                "model": {**self.base["model"], "label": first.MODEL["label"]}, "limits": first.panel_limits("cpu")}

    def test_packet_accepts_a_resumed_panel_after_one_lost_reply(self):
        """Keep the last running record, as if killed after the server logged a reply but before the harness saved it."""
        out = self.work / "interrupted"
        log = out / "private/server.log"
        panel = self.panel_request()
        reply = self.reply_logged("logits -> greedy")
        write = lane.write_json_atomic

        def interrupt(path, record, **options):
            if not record["attempts"]:  # the first record of a new folder names none yet
                return write(path, record, **options)
            last = record["attempts"][-1]
            if last["outcome"] == "running":
                write(path, record, **options)
                if last.get("asked"):
                    log.write_text(reply)
                    raise InterruptedError("lost reply")  # leave the final counter update unsaved

        finished = lane.leashed.side_effect

        def complete(command, env, path, cwd):
            if path.name == "harness.log":
                with log.open("a") as stream:
                    stream.write(reply * 30)
            return finished(command, env, path, cwd)

        with mock.patch.object(lane, "observe_server", return_value=seen("cpu", 8192)):
            with mock.patch.object(lane, "write_json_atomic", side_effect=interrupt), self.assertRaisesRegex(InterruptedError, "lost reply"):
                lane.run(panel, out, self.cache)
            interrupted = lane._load(out / "run.json")["attempts"][-1]
            self.assertNotIn("server_logged", interrupted)
            self.assertEqual(interrupted["server_log_start"], 0)
            with mock.patch.object(lane, "leashed", side_effect=complete):
                report = lane.run(panel, out, self.cache, resume=True)
        self.assertEqual(report, lane._load(out / "report.json"))
        attempts = report["attempts"]
        for attempt in attempts:
            self.assertNotIn("server_log_start", attempt)
        self.assertEqual([a["outcome"] for a in attempts], ["killed", "finished"])
        self.assertEqual([a["server_logged"]["generations"] for a in attempts], [1, 30])
        self.assertEqual([a["server_logged"]["output_tokens"] for a in attempts], [5, 150])
        result = {"report": report, "regrade": lane.rescore(out, self.cache)}
        self.assertIsNone(first.stage_problem("panel", result, "cpu", self.found["server_sha256"]))

    def test_worker_packets_comparison_and_tuner_read_what_the_lanes_write(self):
        """Worker, packets and paired comparison only. Keep the full suite's method name for Hub's deployment_runner_check."""
        self.results, self.regrades = {}, {}
        digest = self.found["server_sha256"]
        panel = self.panel_request()
        report = self.run_job("panel", panel)
        self.assertIsNone(first.stage_problem("panel", {"report": report, "regrade": self.regrades["panel"]}, "cpu", digest))
        name = "small-ifbench-standard"
        other = self.run_job(name, second.request_for(name, self.found, "cpu", self.work))
        self.assertEqual(set(other), first.PANEL_FIELDS)
        self.assertIsNone(second.text_problem(name, other, self.regrades[name], "cpu", digest))

        self.run_job("repeat", panel)
        runs = [comparison.load(self.work / folder / "run-1") for folder in ("panel", "repeat")]
        self.pair = comparison.compare([runs[0]], [runs[1]], 0.05)
        self.assertTrue(self.pair["same_model_file"])
        self.assertFalse(self.pair["publishable"])

        short = self.run_job("short", first.speed_request(self.found, "cpu", **first.check_load("cpu", "speed")))
        self.assertEqual([level["summary"]["peak_in_flight"] for level in short["levels"]], [1, 4])
        self.assertLess(short["levels"][0]["requests"][-1]["ended_ns"], short["levels"][1]["requests"][0]["started_ns"])
        self.assertIsNone(first.stage_problem("speed", {"report": short}, "cpu", digest))
