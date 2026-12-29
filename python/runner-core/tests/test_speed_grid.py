"""The speed grid: what it plans, how it continues, what its table says and what it refuses.

No model, server or client runs here. The measurement itself, endpoint_performance.run, is replaced by a stand-in
that writes reports in the lane's shape. Every GGUF is a hand-built metadata header with no tensors.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import capability_index as index  # noqa: E402
from with_linux_servers import setUpModule, tearDownModule  # noqa: E402,F401
import speed_grid as grid  # noqa: E402
import speed_grid_html as page_of  # noqa: E402
from infergrade import endpoint_performance as perf  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade.memory_fit import GIB, MIB  # noqa: E402
from test_context_capacity import LLAMA, SPARK, SPARK_MEASURED, SPARK_SIZE, write_gguf  # noqa: E402 - LLAMA: 131,072 bytes of context cache per token, trained for 32,768

FOUND = {"server": "/s", "server_sha256": "1" * 64, "model": "/m.gguf", "model_sha256": "2" * 64}
CARDS = [{"index": str(number), "name": "NVIDIA GeForce RTX 4090", "memory.total": "24564", "driver_version": "595.71.05"} for number in (0, 1)]
# Lines as llama-server b13368 wrote them in a real run on a processor.
SERVER_LOG = """0.00.668.121 I load_tensors:   CPU_Mapped model buffer size =   205.09 MiB
0.00.668.122 I load_tensors:   CPU_Mapped model buffer size =     0.07 MiB
0.02.141.419 I llama_context:        CPU  output buffer size =     0.98 MiB
0.02.163.112 I llama_kv_cache:        CPU KV buffer size =    48.00 MiB
0.02.163.139 I llama_kv_cache: size =   48.00 MiB (  2048 cells,   6 layers,  2/2 seqs), K (f16):   24.00 MiB, V (f16):   24.00 MiB
0.02.175.128 I llama_kv_cache:        CPU KV buffer size =    15.00 MiB
0.02.175.136 I llama_kv_cache: size =   15.00 MiB (   768 cells,   5 layers,  2/2 seqs), K (f16):    7.50 MiB, V (f16):    7.50 MiB
0.02.179.761 I sched_reserve:        CPU compute buffer size =    67.78 MiB
"""
NO_MEMORY = "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 20480.00 MiB on device 0: cudaMalloc failed: out of memory"


def requests(count, chat, first_ms=400.0, write_ms=2000.0, tokens=101, prompt=6000, answered=None):
    """One answered request after another, as the lane's `account` returns them: 50 reply tokens a second, 15,000 read."""
    rows = []
    for number in range(count):
        row = {"request": number, "outcome": "answered", "first_answer_ms": first_ms, "first_token_ms": first_ms, "total_ms": first_ms + write_ms, "finish_reason": "stop",
               "separate_thinking": False, "inline_thinking": False, "tokens": tokens, "thinking_tokens": None, "prompt_tokens": prompt, "reused_prompt_tokens": 0,
               "started_ns": 1 + number * 10 ** 10, "ended_ns": 1 + number * 10 ** 10 + int((first_ms + write_ms) * 1e6)}
        if chat:
            row["kind"] = perf.KINDS[number % 3]
            if row["kind"] == "follow_up":  # reads only the new question, so it is fast and says nothing about reading
                row.update(reused_prompt_tokens=prompt - 50, first_answer_ms=40.0, first_token_ms=40.0, total_ms=40.0 + write_ms)
        if answered is not None and number >= answered:
            row = {"request": number, "outcome": "failed", "first_answer_ms": None, **({"kind": row["kind"]} if chat else {})}
        rows.append(row)
    return rows


def lane_report(request, rows=None, stopped_by=None, cards=None):
    """A report as endpoint-performance writes it, for one load level."""
    chat = request["workload"] in perf.CHATS
    rows = requests(request["load"]["requests_per_level"], chat) if rows is None else rows
    level = {"concurrency": request["load"]["concurrency"][0], "peak_pressure_level": None, "summary": perf.summarize(rows, None), "by_kind": perf.by_kind(rows, None, False),
             "by_round": None, "unexpected_reuse": 0 if chat else None, "shortened_prompts": 0 if chat else None, "requests": rows}
    return {"report_version": perf.REPORT_VERSION, "state": "incomplete" if stopped_by else "complete", "stopped_by": stopped_by, "levels": [level],
            "reported_server": {"build": "b13368", "context_tokens_per_slot": request["server"]["context_tokens"], "slots": level["concurrency"],
                                "gpu_layers_offloaded": request["server"]["gpu_layers"] and 25, "gpu_layers_total": 25},
            "card_readings": {"state": "measured", "because": None, "cards": cards} if cards else {"state": "not_measured", "because": "nvidia_smi_missing", "cards": []},
            "client_errors": ["TimeoutError"] if stopped_by else None}


class PlanTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.file = write_gguf(temporary.name, LLAMA)
        self.size = os.path.getsize(self.file)

    def test_every_machine_has_a_grid_and_the_quick_one_is_part_of_it(self):
        for kind, both in grid.DEFAULTS.items():
            (contexts, parallel), (few_contexts, few_parallel) = both[False], both[True]
            self.assertTrue(set(few_contexts) <= set(contexts) and set(few_parallel) <= set(parallel), kind)
            self.assertLess(len(few_contexts) * len(few_parallel), len(contexts) * len(parallel), kind)
        self.assertEqual(grid.DEFAULTS["cuda"][False], ((8192, 32768, grid.LIMIT), (1, 2, 4, 8)))
        self.assertNotIn(grid.LIMIT, grid.DEFAULTS["cpu"][False][0])  # a processor would read a long context for hours

    def test_the_speed_check_is_the_same_two_cells_on_every_machine(self):
        found = grid.speed_check()
        self.assertEqual((found["contexts"], found["parallel"], found["reply_tokens"], found["named"]["check"]), ([8192], [1, 4], 256, grid.CHECK))
        for kind in ("cuda", "metal", "cpu"):
            with mock.patch.object(index, "accelerator", lambda: kind), redirect_stdout(io.StringIO()) as said, redirect_stderr(io.StringIO()) as refused:
                self.assertEqual(grid.main(["plan", "--model", "spark-x2.6-4b", "--files", str(Path(self.file).parent / "none"), "--check"]), 0)
                self.assertIn("Planned contexts: 8,192. Requests at once: 1, 4.", said.getvalue())
                self.assertEqual(grid.main(["plan", "--model", "spark-x2.6-4b", "--check", "--parallel", "8"]), 2)
                self.assertIn("--check asks the same cells everywhere", refused.getvalue())
        # The file is what two machines are compared on, so a command that would ask something else says so instead of asking.
        with mock.patch.object(grid, "requests_for", lambda *_: 6), self.assertRaisesRegex(grid.GridError, "A changed load or client needs a new check"):
            grid.speed_check()

    def test_a_context_gets_the_lanes_own_workload_that_fills_it(self):
        self.assertEqual([grid.workload_for(context, 256) for context in (2048, 4096, 8192, 16384, 32768, 131072)],
                         ["short-chat-30-v1", "contract-chat-30-4k-v2", "contract-chat-30-8k-v1", "contract-chat-30-16k-v1", "contract-chat-30-32k-v1", "contract-chat-30-32k-v1"])
        self.assertEqual(grid.workload_for(4096, 512), "contract-chat-30-4k-v2")
        self.assertEqual(grid.workload_for(7936, 256), "contract-chat-30-8k-v1")
        self.assertEqual(grid.workload_for(7680, 256), "contract-chat-30-4k-v2")  # too little room for the 8K contracts beside the reply
        # Nothing of our own: every name is a workload of the performance lane, and the contracts are its newest version of each window.
        self.assertTrue(all(name in perf.CHATS for name in grid.CONTRACTS.values()) and grid.SHORT in perf.WORKLOADS)

    def test_every_cell_is_a_request_that_the_performance_lane_accepts(self):
        for quick in (False, True):
            for context in (2048, 4096, 8192, 16384, 32768, 131072):
                for parallel in (1, 2, 4, 8, 16, 31, 64):
                    setup = {"contexts": [context], "parallel": [parallel], "reply_tokens": 256, "quick": quick, "model": {"label": "m"}, "gpu_layers": 99,
                             "cell_minutes": 30, "request_seconds": 900}
                    cell = grid.planned(setup, {"status": "refused"})[0]
                    request = perf.validate_request(grid.request_for(cell, setup, FOUND))
                    self.assertEqual((request["load"]["concurrency"], request["server"]["context_tokens"]), ([parallel], context))
                    self.assertGreaterEqual(cell["requests"], (3 if cell["workload"] in perf.CHATS else 1) * parallel, (context, parallel, quick))
                    self.assertNotIn("first_answer_target_ms", request)  # the grid times answers; it does not judge them
        self.assertEqual([grid.requests_for("contract-chat-30-8k-v1", parallel, True) for parallel in (1, 2, 4, 8)], [6, 6, 12, 24])
        self.assertEqual([grid.requests_for("contract-chat-30-8k-v1", parallel, False) for parallel in (1, 2, 4, 8)], [18, 18, 24, 48])

    def test_the_models_limit_comes_from_the_file(self):
        self.assertEqual(grid.trained_context(self.file), 32768)
        self.assertEqual(grid.resolved([8192, grid.LIMIT, 32768], 32768), [8192, 32768])  # the limit and 32K are one row here
        self.assertEqual(grid.resolved([grid.LIMIT], 40000), [39936])  # down to a step the server keeps exactly
        with self.assertRaisesRegex(grid.GridError, "trained for 32,768 tokens"):
            grid.resolved([65536], 32768)
        with self.assertRaisesRegex(grid.GridError, "does not name the context"):
            grid.resolved([grid.LIMIT], None)
        self.assertIsNone(grid.trained_context(str(Path(self.file).with_name("absent.gguf"))))
        for words in ("8000", "512", "8192,most", "2000000"):
            with self.subTest(words=words), self.assertRaises(grid.GridError):
                grid.contexts_from(words, "cuda", False)
        self.assertEqual(grid.contexts_from("32768, LIMIT", "cuda", False), [32768, grid.LIMIT])
        with self.assertRaises(grid.GridError):
            grid.numbers("1,65", "--parallel", 1, 64)

    def test_the_estimate_is_context_capacitys_and_sorts_each_cell(self):
        plan = grid.estimates(self.file, 4 * GIB, [1, 2, 4])
        self.assertEqual(plan["status"], "estimated")
        said = {(context, parallel): grid.predicted(plan, context, parallel) for context in (8192, 16384) for parallel in (1, 2, 4)}
        self.assertEqual({name: one["verdict"] for name, one in said.items()},
                         {(8192, 1): "fits", (8192, 2): "fits", (8192, 4): "does_not_fit", (16384, 1): "fits", (16384, 2): "does_not_fit", (16384, 4): "does_not_fit"})
        self.assertEqual(said[(8192, 2)]["kv_cache_bytes"], 2 * GIB)
        self.assertEqual((said[(8192, 2)]["low_bytes"], said[(8192, 2)]["high_bytes"]), (self.size + 2 * GIB + 256 * MIB, self.size + 3 * GIB))
        # Between the two ranges the estimate leaves it open.
        self.assertEqual(grid.predicted(grid.estimates(self.file, int(2.5 * GIB), [2]), 8192, 2)["verdict"], "may_fit")
        # The figures for one cell are the planner's own: at the largest context it allows, they are the allocation it reports.
        for row in plan["rows"]:
            for column, key in (("conservative", "high_bytes"), ("optimistic", "low_bytes")):
                most = row[column]
                if most["binding_limit"] == "memory_budget":
                    self.assertEqual(grid.predicted(plan, most["max_context_per_sequence_tokens"], row["sequences"])[key], most["estimated_allocation_bytes"])

    def test_a_file_the_estimator_does_not_cover_gets_no_estimate_and_the_reason(self):
        windowed = write_gguf(os.path.dirname(self.file), {**LLAMA, "llama.attention.sliding_window": 512}, "windowed.gguf")
        said = grid.predicted(grid.estimates(windowed, 4 * GIB, [1]), 8192, 1)
        self.assertEqual(said["verdict"], "no_estimate")
        self.assertIn("sliding_window_attention", said["why"])
        self.assertEqual(grid.estimates(str(Path(self.file).with_name("absent.gguf")), GIB, [1])["status"], "refused")
        self.assertEqual(grid.estimate_words(said), "no estimate")

    def test_a_file_with_sliding_window_layers_is_estimated_as_the_server_allocates_it(self):
        # The header of the real Spark-X2.6-4B file and the cells of its first run on one RTX 4090, from the server's own log.
        windowed = write_gguf(os.path.dirname(self.file), SPARK, "spark.gguf")
        with open(windowed, "ab") as handle:
            handle.truncate(SPARK_SIZE)
        plan = grid.estimates(windowed, 24564 * MIB, [1, 2, 4, 8])
        self.assertEqual((plan["status"], plan["cache_layout_policy"]), ("estimated", "context_cache_layout_v2"))
        for context, parallel, buffers_mib, cache_mib in SPARK_MEASURED:
            said = grid.predicted(plan, context, parallel)
            self.assertEqual((said["verdict"], said["kv_cache_bytes"], said["policy"]), ("fits", cache_mib * MIB, "context_cache_layout_v2"), (context, parallel))
            self.assertTrue(said["low_bytes"] < buffers_mib * MIB < said["high_bytes"], (context, parallel))
        # The cell that did not load, "failed to allocate buffer for kv cache", is ruled out before anything starts.
        setup = {"contexts": [8192, 32768, 1048576], "parallel": [1, 2, 4, 8], "reply_tokens": 256, "quick": False}
        cells = {cell["cell"]: cell for cell in grid.planned(setup, plan)}
        self.assertEqual(cells["1048576x1"]["predicted"]["verdict"], "does_not_fit")
        self.assertIn("the estimate needs at least 38.8 GiB and the budget is 24.0 GiB", grid.why_not_tried(cells["1048576x1"], {}, False))
        self.assertEqual(grid.estimate_words(cells["32768x8"]["predicted"]), "fits (12.5 to 13.3 GiB)")
        # A plan kept from before the policy was named is the first policy's, with the figures it always had.
        old = grid.estimates(self.file, 4 * GIB, [2])
        del old["cache_layout_policy"]
        self.assertEqual((grid.predicted(old, 8192, 2)["kv_cache_bytes"], grid.predicted(old, 8192, 2)["policy"]), (2 * GIB, "context_cache_layout_v1"))

    def test_a_cell_that_cannot_fit_is_not_loaded(self):
        setup = {"contexts": [8192, 16384], "parallel": [1, 2, 4], "reply_tokens": 256, "quick": True}
        cells = {cell["cell"]: cell for cell in grid.planned(setup, grid.estimates(self.file, 4 * GIB, [1, 2, 4]))}
        roomy = {cell["cell"]: cell for cell in grid.planned(setup, grid.estimates(self.file, 64 * GIB, [1, 2, 4]))}
        self.assertIsNone(grid.why_not_tried(cells["8192x2"], {}, False))
        self.assertIn("the estimate needs at least 4.3 GiB and the budget is 4.0 GiB", grid.why_not_tried(cells["8192x4"], {}, False))
        self.assertIsNone(grid.why_not_tried(cells["8192x4"], {}, True))
        # What a smaller cell could not hold, a larger one cannot either. A cell that is smaller in one direction says nothing.
        failed = {"8192x2": {**roomy["8192x2"], "state": "did_not_fit"}}
        self.assertIn("8,192 tokens for each of 2 at once already did not fit", grid.why_not_tried(roomy["16384x2"], failed, False))
        self.assertIn("already did not fit", grid.why_not_tried(roomy["8192x4"], failed, False))
        self.assertIsNone(grid.why_not_tried(roomy["16384x1"], failed, False))
        self.assertIsNone(grid.why_not_tried(roomy["8192x1"], failed, False))
        self.assertIsNone(grid.why_not_tried(roomy["16384x1"], {"8192x1": {**roomy["8192x1"], "state": "failed"}}, False))  # only memory rules out

    def test_the_memory_to_fit_into_is_the_chosen_cards_or_the_machine(self):
        self.assertEqual(grid.memory_budget("cuda", {"gpus": CARDS}, "0", None), (24564 * MIB, "the memory of card 0"))
        self.assertEqual(grid.memory_budget("cuda", {"gpus": CARDS}, "0,1", None), (2 * 24564 * MIB, "the memory of cards 0,1"))
        self.assertEqual(grid.memory_budget("cuda", {"gpus": CARDS}, "0", 12.5), (int(12.5 * GIB), "given with --memory-gb"))
        with self.assertRaisesRegex(grid.GridError, "no card 3"):
            grid.memory_budget("cuda", {"gpus": CARDS}, "0,3", None)
        total, what = grid.memory_budget("metal", {"gpus": []}, None, None)
        self.assertEqual((total > GIB, what), (True, "this machine's memory"))

    def test_plan_prints_the_grid_and_starts_nothing(self):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(index, "accelerator", lambda: "cuda"), mock.patch.object(index, "machine", lambda kind: {"gpus": CARDS}), \
                mock.patch.object(perf, "run", side_effect=AssertionError("plan must not measure")):
            self.assertEqual(grid.main(["plan", "--model", self.file, "--cards", "1", "--contexts", "8192,limit", "--parallel", "1,8"]), 0)
            self.assertEqual(grid.main(["plan", "--model", "spark-x2.6-4b", "--files", str(Path(self.file).parent / "none")]), 0)
        text = out.getvalue()
        self.assertIn("Memory to fit into: 24.0 GiB, the memory of card 1.", text)
        self.assertRegex(text, r"32,768 +8 +contract-chat-30-32k-v1 +48 +does not fit \(32\.3 to 33\.0 GiB\), of 24\.0 GiB")
        self.assertIn("The model file is not here yet (2.6 GB to fetch)", text)
        self.assertIn("Planned contexts: 8,192, 32,768, the model's limit. Requests at once: 1, 2, 4, 8.", text)
        self.assertEqual(grid.load_model(self.file)["cards"], "0")
        self.assertEqual(grid.load_model("ornith-1.5-35b-a3b")["cards"], "0,1")
        with self.assertRaisesRegex(grid.GridError, "neither a listed model"):
            grid.load_model("no-such-model")


class ReadingTests(unittest.TestCase):
    REQUEST = {"workload": "contract-chat-30-8k-v1", "load": {"concurrency": [2], "requests_per_level": 6}, "server": {"context_tokens": 8192, "gpu_layers": 99}}

    def test_the_figures_come_from_the_requests_the_lane_accounted_for(self):
        found = grid.figures(lane_report(self.REQUEST), 8192)
        self.assertEqual((found["scheduled"], found["answered"], found["failed"], found["requests_timed"]), (6, 6, 0, 6))
        self.assertEqual((found["first_token_ms"], found["first_answer_ms"]), ({"p50": 400.0, "p95": 400.0}, {"p50": 400.0, "p95": 400.0}))
        self.assertEqual(found["tokens_per_second_one"], 50.0)  # 100 tokens after the first, in two seconds
        # All 606 reply tokens over the time from the first request to the end of the last.
        self.assertEqual(found["tokens_per_second_total"], round(606 / found["seconds"], 2))
        # Follow-ups reuse what was read, so only the four first and fresh requests say how long reading takes.
        self.assertEqual(found["reading"], {"requests": 4, "prompt_tokens": 6000, "seconds": 0.4, "tokens_per_second": 15000.0, "full_context_seconds": round(8192 / 15000, 3)})
        self.assertEqual(grid.remarks(found, 2, []), ["only 1 of the 2 requests was ever open at once, so this load was never reached"])

    def test_short_prompts_time_no_reading_and_missing_answers_are_named(self):
        short = dict(self.REQUEST, workload="short-chat-30-v1")
        found = grid.figures(lane_report(short, requests(6, False, answered=4)), 2048)
        self.assertIsNone(found["reading"])
        self.assertEqual((found["answered"], found["failed"], found["first_token_ms"]), (4, 2, {"p50": 400.0, "p95": None}))  # a percentile on a miss is null
        self.assertIn("2 of 6 requests got no usable answer (TimeoutError); the times are of the others", grid.remarks(found, 1, ["TimeoutError"]))
        nothing = grid.figures(lane_report(short, requests(6, False, answered=0)), 2048)
        self.assertEqual((nothing["tokens_per_second_one"], nothing["tokens_per_second_total"], nothing["first_token_ms"]["p50"]), (None, None, None))
        # A model that mixes thinking into its answers has no time to a first answer, by the lane's rule. Its first token still has one.
        mixed = requests(6, False)
        mixed[0]["inline_thinking"] = True
        found = grid.figures(lane_report(short, mixed), 2048)
        self.assertEqual((found["first_answer_ms"]["p50"], found["first_token_ms"]["p50"]), (None, 400.0))
        self.assertIn("first-token time shown, not first visible answer: replies mix thinking", grid.remarks(found, 1, [])[0])

    def test_the_servers_log_gives_its_buffers_and_its_last_word(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "server.log"
            self.assertEqual(grid.server_said(log), {"buffers_mib": None, "buffers_total_mib": None, "kv_cache_mib": None, "kv_caches": None, "memory_error": None})
            log.write_text(SERVER_LOG)
            said = grid.server_said(log)
            self.assertEqual(said["buffers_mib"], {"model": {"CPU": 205.16}, "kv": {"CPU": 63.0}, "compute": {"CPU": 67.78}})  # several lines for one device add up
            self.assertEqual((said["kv_cache_mib"], said["buffers_total_mib"], said["memory_error"]), (63.0, 335.9, None))
            self.assertEqual(said["kv_caches"][1], {"mib": 15.0, "cells": 768, "layers": 5, "sequences": 2})
            log.write_text(SERVER_LOG + "0.03 E " + NO_MEMORY + "\n0.03 E llama_init_from_model: failed to initialize the context\n")
            self.assertTrue(grid.server_said(log)["memory_error"].endswith("cudaMalloc failed: out of memory"))

    def test_a_note_is_written_once_with_the_cells_it_is_about(self):
        cells = [{"context": 2048, "parallel": 1, "state": "measured", "remarks": ["x"]}, {"context": 2048, "parallel": 2, "state": "measured", "remarks": ["x", "y"]},
                 {"context": 4096, "parallel": 1, "state": "did_not_fit", "reason": "did not fit: z", "remarks": []}, {"context": 4096, "parallel": 2, "state": "skipped", "reason": "not tried: w"}]
        self.assertEqual(grid.notes(cells), [("every measured cell", "x"), ("2,048 x 2", "y"), ("4,096 x 1", "did not fit: z"), ("4,096 x 2", "not tried: w")])

    def test_what_makes_times_no_evidence_is_said(self):
        quiet = {"others_running": False, "busy": False, "load_average": 0.2, "cpus": 32}
        setup = {"gpu_layers": 99, "shared_machine": False}
        self.assertEqual(grid.not_evidence(setup, lane_report(self.REQUEST), quiet), [])
        self.assertEqual(grid.not_evidence({**setup, "gpu_layers": 0}, None, quiet), ["the model ran on the processor, not on a card or GPU"])
        self.assertEqual(grid.not_evidence(setup, None, {**quiet, "others_running": True}), ["another model server or benchmark was running on this machine"])
        self.assertEqual(grid.not_evidence({**setup, "shared_machine": True}, None, quiet), ["the run was told that it shares this machine"])
        self.assertEqual(grid.not_evidence(setup, None, {**quiet, "busy": True, "load_average": 20.0}), ["the processors were already busy with other work when the command started"])
        shared = [{"card": 0, "used_by_this_run": True, "activity_attributable": False, "not_attributable_because": ["another_program_computing"]},
                  {"card": 1, "used_by_this_run": False, "activity_attributable": False, "not_attributable_because": ["another_program_computing"]}]
        self.assertEqual(grid.not_evidence(setup, lane_report(self.REQUEST, cards=shared), quiet), ["card 0 was not this run's alone (another_program_computing)"])
        with mock.patch.object(os, "getloadavg", lambda: (9.0, 1.0, 1.0)), mock.patch.object(os, "cpu_count", lambda: 8):
            self.assertEqual(grid.load_now(), {"load_average": 9.0, "cpus": 8, "busy": True})
        with mock.patch.object(os, "getloadavg", lambda: (3.9, 9.0, 9.0)), mock.patch.object(os, "cpu_count", lambda: 8):
            self.assertFalse(grid.load_now()["busy"])


class RunTests(unittest.TestCase):
    """The `run` command from start to report, with the measurement, the downloads and the machine replaced. No model runs."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.file = write_gguf(str(self.root), LLAMA)
        self.kind, self.asked, self.seen_cards, self.shared = "cuda", [], [], []
        self.room = 10 ** 9  # tokens of context the stand-in cards hold; beyond it the stand-in server dies while loading
        self.interrupt, self.busy, self.dies, self.silent, self.rows = None, None, None, None, None

        def perf_run(request, folder, cache, say=None, beside_others=False):
            context, parallel = request["server"]["context_tokens"], request["load"]["concurrency"][0]
            name = grid.name_of(context, parallel)
            self.asked.append(name)
            self.seen_cards.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
            self.shared.append(beside_others)
            perf.validate_request(request)
            self.assertFalse(folder.exists() and any(folder.iterdir()), "the lane refuses a folder that holds an earlier attempt")
            (folder / "private").mkdir(parents=True)
            log = folder / "private" / "server.log"
            if self.interrupt == name:
                raise lane.HarnessError("interrupted while the server was starting")
            if self.dies == name:
                log.write_text("0.01 I main: loading model\n")
                raise lane.HarnessError("the server exited while loading the model; see private/server.log")
            if context * parallel > self.room:
                log.write_text("0.01 E %s\n" % NO_MEMORY)
                raise lane.HarnessError("the server exited while loading the model; see private/server.log")
            cache_mib = context * parallel * 131072 / MIB
            log.write_text("0.01 I load_tensors:   CUDA0 model buffer size =   900.00 MiB\n0.02 I llama_kv_cache:      CUDA0 KV buffer size = %.2f MiB\n"
                           "0.02 I llama_kv_cache: size = %.2f MiB (%d cells,  32 layers,  %d/%d seqs), K (f16): 1.00 MiB, V (f16): 1.00 MiB\n" % (
                               cache_mib, cache_mib, context, parallel, parallel))
            count = request["load"]["requests_per_level"]
            rows = self.rows or requests(count, request["workload"] in perf.CHATS, answered=0 if self.silent == name else None)
            cards = [{"card": 0, "name": CARDS[0]["name"], "memory_total_mib": 24564, "used_by_this_run": True, "activity_attributable": True, "not_attributable_because": [],
                      "ours_peak_mib": int(cache_mib) + 500, "used_peak_mib": int(cache_mib) + 600, "lowest_free_mib": 1000, "not_ours_peak_mib": 100}] if self.kind == "cuda" else None
            return lane_report(request, rows, cards=cards)

        for target, name, value in (
                (index, "accelerator", lambda: self.kind), (index, "commit", lambda: "abc"),
                (index, "server_files", lambda files, kind, binary, say: {"server": "/s", "server_sha256": "1" * 64, "runtime": "llama-cpp-test"}),
                (index, "model_file", lambda model, files, say: (self.file, "2" * 64)),
                (index, "machine", lambda kind: {"gpus": CARDS if kind == "cuda" else [], "chip": "test chip", "system": "Linux" if kind != "metal" else "Darwin"}),
                (index, "wait_until_free", lambda say, shared=False: self.busy), (grid, "prepare", lambda workloads, say, cache: None),
                (lane, "competing_benchmark", lambda *args, **options: False), (os, "getloadavg", lambda: (0.1, 0.1, 0.1)), (perf, "run", perf_run)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, *extra, contexts="4096,8192", parallel="1,2", memory="8"):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = grid.main(["run", "--model", self.file, "--label", "stand-in", "--quick", "--contexts", contexts, "--parallel", parallel, "--memory-gb", memory,
                              "--output", str(self.root / "run"), "--files", str(self.root / "files"), *extra])
        return code, out.getvalue() + err.getvalue()

    def summary(self):
        return json.loads((self.root / "run" / "speed-grid-report.json").read_text())

    def cells(self):
        return {cell["cell"]: cell for cell in self.summary()["cells"]}

    def assert_every_cell_has_a_number_or_a_reason(self, summary):
        """What the rehearsal in CI asserts on a real run."""
        self.assertEqual(len(summary["cells"]), len(summary["setup"]["contexts"]) * len(summary["setup"]["parallel"]))
        for cell in summary["cells"]:
            if cell["state"] == "measured":
                self.assertTrue(cell["figures"]["tokens_per_second_total"] and cell["figures"]["first_token_ms"]["p50"], cell["cell"])
            else:
                self.assertTrue(cell["reason"], cell["cell"])

    def test_a_run_measures_every_cell_smallest_first_and_a_second_call_measures_nothing_again(self):
        code, said = self.call()
        self.assertEqual((code, self.asked), (0, ["4096x1", "4096x2", "8192x1", "8192x2"]))
        for name in ("speed-grid-run.json", "speed-grid-report.json", "speed-grid-report.txt", "speed-grid-report.html"):
            self.assertTrue((self.root / "run" / name).is_file(), name)
        summary = self.summary()
        self.assertEqual((summary["complete"], summary["measured"], summary["speed_evidence"], summary["not_evidence"]), (True, 4, True, []))
        self.assert_every_cell_has_a_number_or_a_reason(summary)
        self.assertEqual(set(self.seen_cards), {"0"})  # the model's own card, chosen as on the two-GPU server
        self.assertEqual(set(self.shared), {False})
        self.assertIn("first token 0.40 s, 50.0 tokens a second for one request", said)
        self.assertNotIn("NOT SPEED EVIDENCE", said)
        code, said = self.call()
        self.assertEqual((code, len(self.asked)), (0, 4))
        self.assertIn("nothing is asked again", said)

    def test_the_estimate_is_set_against_what_the_server_and_the_cards_said(self):
        self.call()
        one = self.cells()["8192x2"]
        self.assertEqual((one["fit"], one["predicted"]["verdict"], one["server_said"]["kv_cache_mib"], one["memory"]["ours_peak_mib"]), (True, "fits", 2048.0, 2548))
        self.assertEqual(one["estimate_check"], "as estimated; context cache 2,048 MiB by the server, 2,048 MiB estimated; 2.5 GiB on the cards at the peak, inside the estimated range")
        text = (self.root / "run" / "speed-grid-report.txt").read_text()
        self.assertRegex(text, r"8,192 +2 +yes +fits \(2\.3 to 3\.0 GiB\) +0\.40 s +0\.40 s +50\.0 +\d+\.\d +0\.55 s \* +6 of 6")
        self.assertIn("8,192 x 2  6,000 tokens (73% of the context) in 0.40 s, 15,000 tokens a second. At that rate the whole context would take 0.55 s.", text)
        self.assertIn("They say nothing about how\ncapable the model is.", text)
        # The report names the policy that made the estimate.
        self.assertIn("Estimates are context_capacity's, from the file's header (context_cache_layout_v1)", text)
        self.assertEqual(self.summary()["estimate"]["cache_layout_policy"], "context_cache_layout_v1")

    def test_without_cards_to_read_the_servers_own_buffers_stand_beside_the_estimate(self):
        self.kind = "metal"
        self.call(contexts="8192", parallel="2")
        one = self.cells()["8192x2"]
        self.assertEqual((one["memory"], one["server_said"]["buffers_total_mib"]), ({"cards": None, "why_not": "nvidia_smi_missing"}, 2948.0))
        self.assertEqual(one["estimate_check"], "as estimated; context cache 2,048 MiB by the server, 2,048 MiB estimated; 2.9 GiB in the server's own buffers, inside the estimated range")

    def test_a_cell_that_does_not_fit_is_named_and_larger_ones_are_not_loaded(self):
        self.room = 8192
        code, said = self.call(contexts="4096,8192,16384")
        self.assertEqual((code, self.asked), (0, ["4096x1", "4096x2", "8192x1", "8192x2", "16384x1"]))
        cells = self.cells()
        self.assertEqual({name: cell["state"] for name, cell in cells.items()},
                         {"4096x1": "measured", "4096x2": "measured", "8192x1": "measured", "8192x2": "did_not_fit", "16384x1": "did_not_fit", "16384x2": "skipped"})
        self.assertEqual(cells["8192x2"]["reason"], "did not fit: the server gave up while loading. Its log: 0.01 E " + NO_MEMORY)
        self.assertEqual((cells["8192x2"]["fit"], cells["8192x2"]["estimate_check"]), (False, "DID NOT FIT, though the estimate was sure"))
        self.assertIn("already did not fit, and this needs more", cells["16384x2"]["reason"])
        self.assert_every_cell_has_a_number_or_a_reason(self.summary())
        text = (self.root / "run" / "speed-grid-report.txt").read_text()
        self.assertRegex(text, r"8,192 +2 +NO +fits")
        # A reason that two cells share is written once, and a remark on every measured cell is not repeated for each.
        self.assertIn("  8,192 x 2, 16,384 x 1: did not fit: the server gave up while loading.", text)
        self.assertEqual(self.summary()["notes"][0]["cells"], "4,096 x 2")
        # Asked for, the ruled-out cell is loaded after all. What was settled stays.
        code, _ = self.call("--try-all", contexts="4096,8192,16384")
        self.assertEqual((code, self.asked[5:], self.cells()["16384x2"]["state"]), (0, ["16384x2"], "did_not_fit"))

    def test_a_cell_the_estimate_rules_out_is_not_loaded_unless_asked(self):
        code, _ = self.call(memory="2")
        cells = self.cells()
        self.assertEqual((code, self.asked, cells["8192x2"]["state"]), (0, ["4096x1", "4096x2", "8192x1"], "skipped"))
        self.assertIn("not tried: the estimate needs at least 2.3 GiB and the budget is 2.0 GiB", cells["8192x2"]["reason"])
        self.assertEqual(cells["4096x2"]["estimate_check"].split(";")[0], "fits, which the estimate left open")
        code, _ = self.call("--try-all", memory="2")
        self.assertEqual((code, self.asked[3:]), (0, ["8192x2"]))
        self.assertTrue(self.cells()["8192x2"]["estimate_check"].startswith("FITS, though the estimate ruled it out"))

    def test_a_server_that_dies_without_a_memory_error_is_not_called_too_big(self):
        self.dies = "4096x2"
        code, _ = self.call()
        cells = self.cells()
        self.assertEqual((code, len(self.asked), cells["4096x2"]["state"], cells["4096x2"]["fit"]), (2, 4, "did_not_load", None))
        self.assertIn("its log names no memory error", cells["4096x2"]["reason"])
        self.assertEqual(cells["8192x2"]["state"], "measured")  # so nothing larger was ruled out by it
        self.dies = None
        self.assertEqual((self.call()[0], len(self.asked)), (2, 4))  # a settled cell is kept, with its reason
        code, _ = self.call("--retry-failed")
        self.assertEqual((code, self.asked[4:], self.cells()["4096x2"]["state"]), (0, ["4096x2"], "measured"))

    def test_a_stop_ends_the_run_with_3_and_the_same_command_continues_it(self):
        self.interrupt = "4096x2"
        code, said = self.call()
        self.assertEqual((code, self.asked), (3, ["4096x1", "4096x2"]))
        self.assertIn("stopped. The same command continues.", said)
        cells = self.cells()
        self.assertEqual([cells[name]["state"] for name in ("4096x1", "4096x2", "8192x1")], ["measured", "stopped", "not_run"])
        self.assertFalse(self.summary()["complete"])
        self.interrupt = None
        code, _ = self.call()
        self.assertEqual((code, self.asked[2:]), (0, ["4096x2", "8192x1", "8192x2"]))  # the first cell is not measured again
        self.assertTrue(self.summary()["complete"])

    def test_a_load_that_was_stopped_midway_is_measured_again_from_its_start(self):
        real, stopped = perf.run, []

        def stopped_once(request, folder, cache, **options):
            report = real(request, folder, cache, **options)
            if not stopped:
                stopped.append(True)
                report.update(state="incomplete", stopped_by="interrupted")
            return report

        with mock.patch.object(perf, "run", stopped_once):
            self.assertEqual(self.call()[0], 3)
            self.assertEqual((self.asked, self.cells()["4096x1"]["state"]), (["4096x1"], "stopped"))
            self.assertEqual(self.call()[0], 0)
        self.assertEqual(self.asked, ["4096x1", "4096x1", "4096x2", "8192x1", "8192x2"])

    def test_a_folder_takes_no_other_setup_but_the_grid_can_grow(self):
        self.assertEqual(self.call()[0], 0)
        for extra, word in ((("--reply-tokens", "128"), "reply_tokens"), (("--cards", "0,1"), "cards"), (("--cpu",), "gpu_layers")):
            code, said = self.call(*extra)
            self.assertEqual(code, 2, extra)
            self.assertIn("holds a grid with another setup (%s" % word, said)
        code, said = self.call(memory="9")
        self.assertIn("memory_budget_bytes", said)
        self.assertEqual(len(self.asked), 4)
        code, _ = self.call(contexts="16384", parallel="1,2,4")
        self.assertEqual((code, self.asked[4:]), (0, ["4096x4", "8192x4", "16384x1", "16384x2"]))
        self.assertEqual((len(self.summary()["cells"]), self.cells()["16384x4"]["state"]), (9, "skipped"))  # the estimate rules that one out

    def test_a_machine_that_stays_busy_ends_the_run_and_the_cell_is_asked_later(self):
        self.busy = "another local model server or benchmark is running"
        code, said = self.call()
        self.assertEqual((code, self.asked), (2, []))
        self.assertIn("the machine stayed busy", said)
        self.assertEqual(self.cells()["4096x1"]["reason"], "not run yet; the same command continues")
        self.busy = None
        self.assertEqual((self.call()[0], len(self.asked)), (0, 4))

    def test_a_run_on_the_processor_or_beside_another_says_that_it_is_no_speed_evidence(self):
        code, said = self.call("--cpu", "--share-machine", contexts="2048", parallel="1")
        summary = self.summary()
        self.assertEqual((code, summary["speed_evidence"], set(self.shared), set(self.seen_cards)), (0, False, {True}, {None}))
        self.assertEqual(summary["not_evidence"], ["the model ran on the processor, not on a card or GPU", "the run was told that it shares this machine"])
        self.assertIn("NOT SPEED EVIDENCE for this machine", said)
        self.assertEqual((summary["setup"]["cards"], summary["setup"]["memory_budget_is"], summary["cells"][0]["workload"]), (None, "given with --memory-gb", "short-chat-30-v1"))
        self.assertIn("Not speed evidence for this machine", (self.root / "run" / "speed-grid-report.html").read_text())

    def test_a_cell_without_an_answer_has_a_reason_and_no_number(self):
        self.silent = "4096x2"
        code, _ = self.call()
        one = self.cells()["4096x2"]
        self.assertEqual((code, one["state"], one["fit"]), (2, "failed", True))
        self.assertEqual(one["reason"], "loaded, but none of the 6 requests was answered")
        self.assert_every_cell_has_a_number_or_a_reason(self.summary())

    def test_memory_pressure_is_a_misfit_only_when_the_machine_is_this_runs_alone(self):
        real = perf.run

        def pressed(request, folder, cache, **options):
            report = real(request, folder, cache, **options)
            if request["load"]["concurrency"] == [2]:
                report.update(state="incomplete", stopped_by="memory_pressure_critical")
            return report

        with mock.patch.object(perf, "run", pressed):
            code, _ = self.call("--share-machine", contexts="4096")
            shared = self.cells()["4096x2"]
            self.assertEqual((code, shared["state"], shared["fit"], shared.get("figures"), shared["remarks"]), (2, "failed", None, None, []))
            self.assertIn("while it was shared with other work, so this does not say whether the cell fits", shared["reason"])
            self.kind = "metal"
            code, _ = self.call("--output", str(self.root / "alone"), contexts="4096,8192")
            alone = {cell["cell"]: cell for cell in json.loads((self.root / "alone" / "speed-grid-report.json").read_text())["cells"]}
            self.assertEqual((code, alone["4096x2"]["state"], alone["4096x2"]["fit"], alone["8192x2"]["state"]), (0, "did_not_fit", False, "skipped"))
            self.assertEqual(alone["4096x2"]["reason"], "did not fit: it loaded, then memory pressure became critical under the load")

    def test_the_load_this_command_makes_itself_is_not_another_load(self):
        loads = iter([(0.2, 0.0, 0.0)] + [(30.0, 0.0, 0.0)] * 20)  # quiet at the start, then the cells' own work
        with mock.patch.object(os, "getloadavg", lambda: next(loads)):
            self.assertEqual(self.call()[0], 0)
        self.assertEqual((self.summary()["not_evidence"], self.summary()["speed_evidence"]), ([], True))
        with mock.patch.object(os, "getloadavg", lambda: (30.0, 0.0, 0.0)), mock.patch.object(lane, "competing_benchmark", lambda *args, **options: True):
            self.assertEqual(self.call("--share-machine", "--output", str(self.root / "busy"), contexts="4096", parallel="1")[0], 0)
        busy = json.loads((self.root / "busy" / "speed-grid-report.json").read_text())
        self.assertEqual(busy["not_evidence"], ["another model server or benchmark was running on this machine",
                                                "the processors were already busy with other work when the command started"])
        self.assertEqual(busy["cells"][0]["before"]["load_average"], 30.0)

    def test_both_cards_are_one_setup_whatever_their_order(self):
        code, _ = self.call("--cards", "1, 0", memory="40")
        self.assertEqual((code, set(self.seen_cards), self.summary()["setup"]["cards"]), (0, {"0,1"}, "0,1"))
        self.assertIsNone(os.environ.get("CUDA_VISIBLE_DEVICES"))  # the choice ends with the cell

    def test_the_page_holds_every_figure_and_needs_no_script_or_network(self):
        self.room = 8192
        self.call(contexts="4096,8192,16384")
        page = (self.root / "run" / "speed-grid-report.html").read_text()
        for word in ("<script", "http://", "https://", "<link", "@import"):
            self.assertNotIn(word, page)
        for word in ("stand-in on 2 × NVIDIA GeForce RTX 4090", "What fits, and how fast together", "One request at a time", "Did not fit", "Not tried", "15,000", "0.40 s", "2,048 MiB",
                     "As estimated", "tokens/s, whole load", "They say nothing about how capable the model is", 'class="ig-report"'):
            self.assertIn(word, page)
        # Open on the page: the title line, the numbers, and under each card at most two short sentences. How the page is made is one closed list at its end.
        open_part = __import__("re").sub(r'<details class="card">.*?</details>', "", page.split("</style>")[1], flags=__import__("re").S)
        for prose in __import__("re").findall(r'<p class="note[^"]*">(.*?)</p>', open_part):
            self.assertLessEqual((len(__import__("re").findall(r"[.?!](?: |$)", prose)), len(prose.split())), (2, 40), prose)
        self.assertIn('<details class="card"><summary><h2>How to read this</h2></summary><ul class="notes">', page)
        self.assertIn('<details class="card"><summary><h2>Notes on cells</h2>', page)
        self.assertNotIn("These numbers belong to this machine", open_part)
        self.assertEqual(page.count("<svg"), 2)  # one panel for each context that has a measured cell
        # Why a cell has no number is said once, in the notes: no cell of a table holds a reason, which made rows hundreds of pixels tall.
        self.assertEqual(page.count("the server gave up while loading"), 1)
        self.assertIn('<td class="none"><div>Did not fit</div></td>', page)
        self.assertNotRegex(page, r"<td[^>]*>(Did not fit|Not tried): ")
        # What a reader looks for first is open; the tables of every figure are closed until asked for, without a script.
        for title in ("Notes on cells", "How long reading takes", "The memory estimate against what happened", "All figures", "Setup", "How to read this"):
            self.assertIn("<details class=\"card\"><summary><h2>%s</h2>" % title, page)
        self.assertNotIn("<details open", page)
        for word in ("context_capacity", "cards 0", "contract-chat-30-8k-v1</td>"):  # words of the code, not of a reader
            self.assertNotIn(word, page)

    def test_a_listed_model_says_who_made_its_file_and_a_local_file_says_nothing(self):
        self.call()
        self.assertNotIn("source", self.summary()["setup"]["model"])
        self.assertNotIn("quant by", (self.root / "run" / "speed-grid-report.html").read_text() + (self.root / "run" / "speed-grid-report.txt").read_text())
        # The same grid for a model whose address names its Hugging Face repository: no part of what makes the folder the same grid, so the folder continues.
        url = "https://huggingface.co/maker/Model-GGUF/resolve/%s/Model-Q4_K_M.gguf" % ("0123abcd" * 5)
        with mock.patch.object(grid, "load_model", lambda name, label=None: {"label": "stand-in", "url": url, "cards": "0"}):
            code, said = self.call()
        self.assertEqual((code, "another setup" in said), (0, False), said)
        self.assertEqual(self.summary()["setup"]["model"]["source"], {"repository": "maker/Model-GGUF", "revision": "0123abcd" * 5, "provider": "maker"})
        page = (self.root / "run" / "speed-grid-report.html").read_text()
        self.assertRegex(page.split('<p class="lede">')[1].split("</p>")[0], r" · quant by maker$")
        self.assertIn('<tr><th>Quant by</th><td>maker <span class="meta">maker/Model-GGUF</span></td></tr>', page)
        self.assertIn(" · quant by maker\n", (self.root / "run" / "speed-grid-report.txt").read_text())

    def test_a_context_that_the_prompts_did_not_fill_is_a_memory_result_and_not_a_speed_at_that_context(self):
        """The longest pinned load fills a window of 32,768 tokens. A longer context is asked with it, so its row says what fits, and its speed is named by its prompts."""
        self.call(contexts="8192,32768", parallel="1")
        cells = {cell["cell"]: cell for cell in self.summary()["cells"]}
        self.assertEqual((cells["8192x1"]["state"], cells["32768x1"]["state"]), ("measured", "measured"))
        # The stand-in's prompts are 6,000 tokens whatever the context: 73% of 8,192 and 18% of 32,768.
        self.assertEqual([round(page_of.filled(cells[name]), 2) for name in ("8192x1", "32768x1")], [0.73, 0.18])
        self.assertEqual([page_of.memory_only(cells[name]) for name in ("8192x1", "32768x1")], [False, True])
        self.assertFalse(page_of.memory_only({**cells["32768x1"], "state": "did_not_fit", "figures": None}))
        page = (self.root / "run" / "speed-grid-report.html").read_text()
        row = page.split("<tr><td>32,768 tokens<div")[1].split("</tr>")[0]
        self.assertIn("memory result: the prompts filled 18% of it", row)
        self.assertIn('<div class="big">Fits', row)
        self.assertIn("GiB on the cards at the peak", row)
        self.assertIn("with 6k-token prompts: ", row)
        self.assertNotIn("each request ", row)  # no speed stands in that row as the speed of that context
        filled = page.split("<tr><td>8,192 tokens</td>")[2].split("</tr>")[0]  # its row of the grid, after its row of "One request at a time"
        self.assertIn('<div class="small">each request 50.0</div>', filled)
        self.assertNotIn("Fits", filled)
        self.assertIn("<h3>32,768-token window, prompts of about 6,000 tokens</h3>", page)
        self.assertIn("<td>Fits, memory result</td>", page)
        self.assertNotIn("fill most of the window", page)  # what was measured is said: the prompts' length and their share of the context
        self.assertIn("Measured: the time to read prompts of the length shown.", page)
        text = (self.root / "run" / "speed-grid-report.txt").read_text()
        self.assertRegex(text, r"32,768 +1 +yes .*‡\n")
        self.assertNotRegex(text, r" 8,192 +1 +yes .*‡\n")
        self.assertIn("32,768 tokens: the prompts were about 6,000 tokens, 18% of it. The row says that it fits; its speeds are those of 6,000-token prompts.", text)
        again = io.StringIO()
        with redirect_stdout(again):
            self.assertEqual(grid.main(["report", "--output", str(self.root / "run")]), 0)
        self.assertIn("InferGrade speed grid, experimental", again.getvalue())
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(grid.main(["report", "--output", str(self.root / "none")]), 2)


if __name__ == "__main__":
    unittest.main()
