"""Tests for the experimental ``infergrade bench`` command.

No model is loaded and no benchmark tool runs: every llama.cpp child is
answered by a fake. Fixture text is a sanitized subset of llama.cpp b10069
llama-batched-bench output (tiny model, depths 256 and 512, 16 generated
tokens, 2 repetitions, context 768); paths and device names are removed.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import http.client
import inspect
import io
import json
import os
import re
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade import speed_bench as sb  # noqa: E402
from infergrade import transport  # noqa: E402
from infergrade.cli import main  # noqa: E402
from own_harness_cache import use_own_harness_cache  # noqa: E402


def setUpModule():
    use_own_harness_cache()


BUILD_ID = "b" * 64

_ROW = ('{"n_kv_max": 768, "n_batch": 2048, "n_ubatch": 512, "flash_attn": -1, "is_pp_shared": 0, '
        '"n_gpu_layers": 999, "n_threads": 8, "n_threads_batch": 8, "pp": %d, "tg": %d, "pl": 1, "n_kv": %d, '
        '"t_pp": %s, "speed_pp": %s, "t_tg": %s, "speed_tg": %s, "t": %s, "speed": 1000.0}')
MEASURE_JSONL = "\n".join([
    _ROW % (128, 16, 144, "0.079098", "1618.245728", "0.099464", "160.862228", "0.178562"),
    _ROW % (256, 16, 272, "0.148579", "1722.989136", "0.101178", "158.137146", "0.249757"),
    _ROW % (256, 16, 272, "0.146980", "1741.733521", "0.099931", "160.110474", "0.246911"),
    _ROW % (512, 16, 528, "0.297438", "1721.367188", "0.102371", "156.294266", "0.399809"),
    _ROW % (512, 16, 528, "0.296815", "1724.980103", "0.102719", "155.764755", "0.399534"),
]) + "\n"
PROBE_JSONL = _ROW % (16, 1, 17, "0.027594", "579.836182", "0.006724", "148.720993", "0.034318") + "\n"
RUNTIME_LOG = """\
0.00.081.826 I llama_prepare_model_devices: using device MTL0 (Fixture GPU) (unknown id) - 12123 MiB free
0.00.121.902 I load_tensors: offloaded 23/23 layers to GPU
0.00.121.904 I load_tensors:   CPU_Mapped model buffer size =    35.16 MiB
0.00.121.904 I load_tensors:  MTL0_Mapped model buffer size =   636.18 MiB
0.00.122.290 I llama_context: n_ctx         = 768
0.00.122.291 I llama_context: flash_attn    = auto
0.00.123.693 I llama_kv_cache: size =   16.50 MiB (   768 cells,  22 layers,  1/1 seqs), K (f16):    8.25 MiB, V (f16):    8.25 MiB
0.00.124.232 I resolve_fused_ops: Flash Attention enabled
0.00.130.526 I sched_reserve:       MTL0 compute buffer size =    70.50 MiB
0.00.130.529 I sched_reserve:        CPU compute buffer size =     8.76 MiB
0.01.650.432 I llama_perf_context_print:        load time =      93.86 ms
"""
VERSION_TEXT = "version: 10069 (178a6c449)\nbuilt with a fixture compiler\n"
MACOS_TIME = """\
        1.67 real         0.10 user         0.08 sys
           751108096  maximum resident set size
                   0  swaps
            60867856  peak memory footprint
"""

_HUB_ENV = {
    "INFERGRADE_HUB_TOKEN": "tripwire-token",
    "INFERGRADE_API_TOKEN": "tripwire-token",
    "INFERGRADE_API_URL": "https://hub.invalid",
    "INFERGRADE_RUN_TOKEN": "tripwire-token",
    "HF_TOKEN": "tripwire-token",
    "LLAMA_ARG_N_GPU_LAYERS": "1",
}


def _gguf_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_synthetic_gguf(path, block_count=22, context_length=2048, file_type=15, architecture="llama", vocab=3000):
    """Metadata-only GGUF; a large token array precedes file_type to exercise skipping."""
    entries = [
        _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string(architecture),
        _gguf_string("general.name") + struct.pack("<I", 8) + _gguf_string("synthetic-test-model"),
        _gguf_string("%s.context_length" % architecture) + struct.pack("<II", 4, context_length),
        _gguf_string("%s.block_count" % architecture) + struct.pack("<II", 4, block_count),
        _gguf_string("tokenizer.ggml.tokens") + struct.pack("<II", 9, 8) + struct.pack("<Q", vocab)
        + b"".join(_gguf_string("tok%d" % index) for index in range(vocab)),
        _gguf_string("tokenizer.ggml.scores") + struct.pack("<II", 9, 6) + struct.pack("<Q", vocab) + b"\0" * (4 * vocab),
        _gguf_string("general.file_type") + struct.pack("<II", 4, file_type),
    ]
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries)
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def with_contexts(*values):
    """MEASURE_JSONL with each row's runtime-reported n_kv_max replaced."""
    lines = MEASURE_JSONL.splitlines()
    return "\n".join(line.replace('"n_kv_max": 768', '"n_kv_max": %d' % value) for line, value in zip(lines, values)) + "\n"


def time_metrics():
    return sb.parse_time_output(MACOS_TIME, "macos_usr_bin_time_l")


def probe_ok(log=RUNTIME_LOG):
    return sb.ChildResult(0, PROBE_JSONL, log, 0.34, time_metrics())


def measure_ok(stdout=MEASURE_JSONL, log=RUNTIME_LOG):
    return sb.ChildResult(0, stdout, log, 1.67, time_metrics())


def version_ok():
    return sb.ChildResult(0, "", VERSION_TEXT, 0.05, {"method": "unavailable"})


def alloc_failure():
    stderr = "ggml_metal_buffer_init: error: failed to allocate buffer\nllama_init_from_model: failed to create context\n"
    return sb.ChildResult(1, "", stderr, 0.2, time_metrics())


class FakeRunner:
    """Answer child commands by label prefix; records every call."""

    def __init__(self, responses):
        self.responses = dict(responses)
        self.calls = []

    def __call__(self, command, label, measure_memory=True):
        self.calls.append({"command": list(command), "label": label, "measure_memory": measure_memory})
        matches = [key for key in self.responses if label.startswith(key)]
        if not matches:
            raise AssertionError("Unexpected child label: %s" % label)
        response = self.responses[max(matches, key=len)]
        return response(command, label) if callable(response) else response


def default_runner(**overrides):
    responses = {"version": version_ok(), "probe-r": probe_ok(), "measure-r": measure_ok()}
    responses.update(overrides)
    return FakeRunner(responses)


def fake_runtime(differs=False, pinned=True):
    return {
        "binary_path": "/opt/fake-runtime/llama-batched-bench",
        "identity": {
            "runtime_family": "llama.cpp",
            "runtime_id": "llama-cpp-b10069-test",
            "runtime_build_id": BUILD_ID,
            "build": "b10069",
            "selection_basis": "active_signed_catalog" if pinned else "catalog_rollback",
            "pinned": pinned,
            "maturity": "reviewed_candidate",
            "catalog": {"generation": "fixture"},
            "package_verification": "fixture",
            "bench_tool": {"name": "llama-batched-bench", "sha256": "a" * 64, "size_bytes": 1},
            "differs_from_selected_runtime": differs,
            "selected_runtime_id": "llama-cpp-b9050-test" if differs else None,
        },
    }


def fake_hardware():
    return {"chip": "Fixture chip", "memory_bytes": 17179869184, "gpu": None, "os": "macOS fixture", "arch": "arm64"}


def fake_state():
    return {"load_average_1m": 1.25, "memory_free_percent": 55, "swap_used_mib": 0.0, "power_source": "ac"}


def smoke_options(model_path, **overrides):
    values = dict(model_path=str(model_path), depths=(256, 512), n_gen=16, repetitions=2)
    values.update(overrides)
    return sb.BenchOptions(**values)


def run_with(options, runner, runtime=None, **kwargs):
    return sb.run_bench(
        options,
        runner_factory=lambda path: runner,
        runtime_resolver=lambda opts: runtime or fake_runtime(),
        hardware_capture=fake_hardware,
        state_capture=fake_state,
        **kwargs,
    )


def bench_args(model, **overrides):
    values = dict(
        model_path=model, long=False, depths=None, n_gen=128, repetitions=3, repeat=1, context=None,
        max_gpu_layers=999, threads=None, flash_attn="auto", batch_size=2048, ubatch_size=512,
        runtime_build_id=None, child_timeout=1800.0, json=False,
    )
    values.update(overrides)
    return Namespace(**values)


class _TempDirTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="ig-bench-")
        self.addCleanup(shutil.rmtree, self.tempdir)
        self.model = os.path.join(self.tempdir, "synthetic-model.Q4_K_M.gguf")
        self.sha = write_synthetic_gguf(self.model)


# --------------------------------------------------------------------------


class ParserTests(unittest.TestCase):
    def test_batched_rows_become_depth_measurements(self):
        rows = sb.parse_batched_jsonl(MEASURE_JSONL)
        self.assertEqual(len(rows), 5)
        measurements = sb.measurements_from_batched(rows, [256, 512], 2, 16, 1)
        self.assertEqual([m["depth_tokens"] for m in measurements], [256, 512])
        first = measurements[0]
        group = [r for r in rows[1:] if r["pp"] == 256]
        self.assertAlmostEqual(first["pp_tokens_per_s"], sum(r["speed_pp"] for r in group) / 2)
        self.assertAlmostEqual(first["tg_tokens_per_s"], sum(r["speed_tg"] for r in group) / 2)
        self.assertAlmostEqual(first["prompt_processing_s"], sum(r["t_pp"] for r in group) / 2)
        self.assertAlmostEqual(first["tool_seconds"], round(sum(r["t"] for r in group), 4))
        expected_ttft = sum(r["t_pp"] for r in group) / 2 + (sum(r["t_tg"] for r in group) / 2) / 16
        self.assertAlmostEqual(first["approx_ttft_s_derived"], expected_ttft)
        self.assertEqual(first["n_samples"], 2)
        self.assertEqual(first["allocated_context_reported"], [768])
        self.assertEqual(first["allocated_context_missing_rows"], 0)

    def test_incomplete_output_is_refused(self):
        rows = sb.parse_batched_jsonl(MEASURE_JSONL)[:-1]
        with self.assertRaisesRegex(sb.BenchError, "incomplete"):
            sb.measurements_from_batched(rows, [256, 512], 2, 16, 1)

    def test_runtime_log_reports_placement_context_kv_types_and_buffers(self):
        log = sb.parse_runtime_log(RUNTIME_LOG)
        self.assertEqual(log["layers_offloaded"], [23, 23])
        self.assertEqual(log["n_ctx_observed"], [768])
        self.assertEqual(log["flash_attn_resolved"], "enabled")
        self.assertAlmostEqual(log["load_time_ms"][-1], 93.86)
        self.assertAlmostEqual(log["kv_cache_mib"], 16.5)
        self.assertEqual(log["kv_cache_cells"], 768)
        self.assertEqual(log["kv_cache_types"], ["f16", "f16"])
        self.assertEqual(log["model_buffers_mib"], {"CPU_Mapped": 35.16, "MTL0_Mapped": 636.18})
        self.assertIn("MTL0", log["compute_buffers_mib"])
        self.assertEqual(log["device"], "Fixture GPU")
        self.assertFalse(log["alloc_failure"])

    def test_allocation_failures_are_classified(self):
        result = alloc_failure()
        log = sb.parse_runtime_log(result.stderr)
        self.assertTrue(log["alloc_failure"])
        self.assertEqual(sb._failure_class(result, log), "allocation_failure")

    def test_version_time_and_spread(self):
        self.assertEqual(sb.parse_version_output(VERSION_TEXT), {"build_number": 10069, "commit": "178a6c449"})
        metrics = time_metrics()
        self.assertEqual(metrics["max_rss_bytes"], 751108096)
        self.assertEqual(metrics["peak_footprint_bytes"], 60867856)
        linux = sb.parse_time_output("\tMaximum resident set size (kbytes): 2048\n", "linux_usr_bin_time_v")
        self.assertEqual(linux["max_rss_bytes"], 2048 * 1024)
        self.assertAlmostEqual(sb.spread([90.0, 100.0, 110.0]), 0.2)
        self.assertIsNone(sb.spread([100.0]))


class ContextAssessmentTests(unittest.TestCase):
    def _runs(self, stdout=MEASURE_JSONL, log_ctx=(768,)):
        measurements = sb.measurements_from_batched(sb.parse_batched_jsonl(stdout), [256, 512], 2, 16, 1)
        return [{"measurements": measurements, "n_ctx_observed": list(log_ctx)}]

    def test_equal_context_confirmed_by_the_runtime(self):
        check = sb.assess_context(768, [256, 512], self._runs())
        self.assertEqual(check["state"], sb.CONTEXT_CONFIRMED_EQUAL)
        self.assertEqual(check["allocated_context"], 768)
        self.assertTrue(check["matches_request"])
        self.assertTrue(check["comparable_across_depths"])

    def test_differing_contexts_are_recorded_not_claimed_equal(self):
        stdout = with_contexts(768, 768, 1024, 1024, 1024)
        check = sb.assess_context(768, [256, 512], self._runs(stdout))
        self.assertEqual(check["state"], sb.CONTEXT_DIFFERS)
        self.assertIsNone(check["allocated_context"])
        self.assertFalse(check["comparable_across_depths"])
        self.assertEqual({d["depth_tokens"]: d["reported"] for d in check["reported_by_depth"]}, {256: [768, 1024], 512: [1024]})

    def test_missing_context_report_is_not_confirmed(self):
        stdout = MEASURE_JSONL.replace('"n_kv_max": 768, ', "")
        check = sb.assess_context(768, [256, 512], self._runs(stdout))
        self.assertEqual(check["state"], sb.CONTEXT_NOT_CONFIRMED)
        self.assertIn("did not report", check["reason"])

    def test_log_disagreement_is_not_confirmed(self):
        check = sb.assess_context(768, [256, 512], self._runs(log_ctx=(1024,)))
        self.assertEqual(check["state"], sb.CONTEXT_NOT_CONFIRMED)
        self.assertIn("disagree", check["reason"])

    def test_runtime_allocation_different_from_request_is_reported(self):
        check = sb.assess_context(512, [256, 512], self._runs())
        self.assertEqual(check["state"], sb.CONTEXT_CONFIRMED_EQUAL)
        self.assertFalse(check["matches_request"])

    def test_single_depth_makes_no_cross_depth_claim(self):
        measurements = sb.measurements_from_batched(
            sb.parse_batched_jsonl("\n".join(MEASURE_JSONL.splitlines()[:3])), [256], 2, 16, 1)
        check = sb.assess_context(768, [256], [{"measurements": measurements, "n_ctx_observed": [768]}])
        self.assertEqual(check["state"], sb.CONTEXT_CONFIRMED_EQUAL)
        self.assertIsNone(check["comparable_across_depths"])


class PlanningTests(unittest.TestCase):
    def test_one_requested_context_covers_every_depth_with_room_for_output(self):
        self.assertEqual(sb.allocated_context([1024], 128), 1280)
        self.assertEqual(sb.allocated_context([1024, 8192], 128), 8448)
        self.assertEqual(sb.allocated_context([1024, 8192], 128, 9000), 9000)
        with self.assertRaises(sb.BenchError):
            sb.allocated_context([1024, 8192], 128, 8192)

    def test_gpu_layer_step_down(self):
        self.assertEqual(sb.gpu_layer_candidates(22), [999, 22, 17, 11, 6, 0])
        self.assertEqual(sb.gpu_layer_candidates(None), [999, 0])
        self.assertEqual(sb.gpu_layer_candidates(22, 0), [0])
        self.assertEqual(sb.gpu_layer_candidates(22, 10), [10, 6, 0])

    def test_batched_command_is_offline_single_request_fixed_context(self):
        options = sb.BenchOptions(model_path="m.gguf", depths=(1024, 8192))
        prompts, warmups = sb.batched_measure_prompts([1024, 8192], 3)
        self.assertEqual(prompts, [128, 1024, 1024, 1024, 8192, 8192, 8192])
        self.assertEqual(warmups, 1)
        command = sb.batched_command("llama-batched-bench", "m.gguf", options, 8448, 999, prompts, 128)
        joined = " ".join(command)
        for fragment in ("-c 8448", "-npl 1", "-ctk f16", "-ctv f16", "-fit off", "--offline", "-ngl 999", "-ntg 128"):
            self.assertIn(fragment, joined)
        self.assertNotIn("-hf", command)
        self.assertNotIn("-t", command)

    def test_depths_beyond_model_context_are_skipped_and_labelled(self):
        kept, skipped = sb.plan_depths(sb.BenchOptions(model_path="m.gguf", depths=(1024, 8192)), {"context_length": 2048})
        self.assertEqual(kept, [1024])
        self.assertEqual(skipped[0]["depth_tokens"], 8192)
        with self.assertRaises(sb.BenchError):
            sb.plan_depths(sb.BenchOptions(model_path="m", depths=(4096,)), {"context_length": 2048})

    def test_option_validation_refuses_downloads_and_non_f16_kv(self):
        with self.assertRaisesRegex(sb.BenchError, "never downloads"):
            sb.BenchOptions(model_path="https://huggingface.co/x/y.gguf").validate()
        for bad in (dict(cache_type_k="q8_0"), dict(repeat=0), dict(depths=(1024, 1024)), dict(n_gen=0),
                    dict(n_threads=0), dict(child_timeout_s=0)):
            with self.assertRaises(sb.BenchError, msg=str(bad)):
                sb.BenchOptions(model_path="m.gguf", **bad).validate()

    def test_child_environment_drops_overrides_and_credentials(self):
        env = sb.child_environment({
            "PATH": "/usr/bin", "HOME": "/home/x", "LLAMA_ARG_N_GPU_LAYERS": "1", "LLAMA_ARG_CTX_SIZE": "9",
            "HF_TOKEN": "secret", "HUGGING_FACE_HUB_TOKEN": "secret", "INFERGRADE_HUB_TOKEN": "secret",
            "INFERGRADE_API_URL": "https://example.invalid", "INFERGRADE_RUNTIME_CACHE_DIR": "/cache",
        })
        self.assertEqual(env, {"PATH": "/usr/bin", "HOME": "/home/x", "INFERGRADE_RUNTIME_CACHE_DIR": "/cache"})


class GgufMetadataTests(_TempDirTest):
    def test_reads_architecture_layers_context_and_declared_type(self):
        path = os.path.join(self.tempdir, "q.gguf")
        write_synthetic_gguf(path, block_count=36, context_length=40960, file_type=17, architecture="qwen3", vocab=160000)
        meta = sb.read_gguf_bench_metadata(path)
        self.assertEqual(meta["architecture"], "qwen3")
        self.assertEqual(meta["block_count"], 36)
        self.assertEqual(meta["context_length"], 40960)
        self.assertEqual(meta["file_type_label"], "Q5_K_M")

    def test_non_gguf_is_refused(self):
        path = os.path.join(self.tempdir, "x.bin")
        Path(path).write_bytes(b"NOTGGUF")
        with self.assertRaisesRegex(sb.BenchError, "not a GGUF"):
            sb.read_gguf_bench_metadata(path)


class RunBenchTests(_TempDirTest):
    def test_bad_version_stops_before_load_even_with_a_plausible_version_line(self):
        for result, message in (
            (sb.ChildResult(1, VERSION_TEXT, "", 0.1), "version check failed"),
            (sb.ChildResult(0, "", VERSION_TEXT, 0.1, timed_out=True), "version check timed out"),
            (sb.ChildResult(0, "version: 20000 (ab12)", "", 0.1), "reports build 20000"),
            (sb.ChildResult(0, "version: 20000 (unknown)", "", 0.1), "reports build 20000"),
            (sb.ChildResult(0, "", "version: 20000", 0.1), "reports build 20000"),
            (sb.ChildResult(0, "version: 10069 (ab12)", VERSION_TEXT, 0.1), "conflicting versions"),
            (sb.ChildResult(0, "version: 20000 (unknown)", VERSION_TEXT, 0.1), "conflicting versions"),
        ):
            with self.subTest(message=message):
                runner = default_runner(version=result)
                with self.assertRaisesRegex(sb.BenchError, message):
                    run_with(smoke_options(self.model), runner)
                self.assertEqual([c["label"] for c in runner.calls], ["version"])

    def test_equivalent_version_lines_agree_across_streams(self):
        version = sb.ChildResult(0, "version:   10069  (178A6C449)\r\n", VERSION_TEXT, 0.1)
        record = run_with(smoke_options(self.model), default_runner(version=version))
        self.assertEqual(record["runtime"]["version_reported"],
                         {"build_number": 10069, "commit": "178a6c449", "matches_release": True})

    def test_opaque_commit_can_disprove_but_cannot_confirm_a_release(self):
        version = sb.ChildResult(0, "version: 10069 (unknown)", "", 0.1)
        record = run_with(smoke_options(self.model), default_runner(version=version))
        self.assertEqual(record["runtime"]["version_reported"],
                         {"build_number": 10069, "commit": None, "matches_release": None})
        self.assertIn("Could not compare", sb.render_summary(record))

    def test_unknown_release_comparison_is_visible_and_never_counts_as_agreement(self):
        for release, text in (("b10069", "library version: 10069 (abc)"),
                              ("b10069", "version: 20000.1 (abc)"), (None, VERSION_TEXT),
                              ("custom", VERSION_TEXT)):
            with self.subTest(release=release):
                runtime = fake_runtime()
                runtime["identity"]["build"] = release
                runner = default_runner(version=sb.ChildResult(0, text, "", 0.1))
                record = run_with(smoke_options(self.model), runner, runtime=runtime)
                report = record["runtime"]["version_reported"]
                self.assertIsNone(report["matches_release"])
                self.assertEqual(report["build_number"], 10069 if text == VERSION_TEXT else None)
                self.assertIn("Could not compare the bench tool version", sb.render_summary(record))

    def test_complete_record_has_actual_settings_stage_timings_and_no_local_paths(self):
        runner = default_runner()
        record = run_with(smoke_options(self.model), runner)
        self.assertEqual(record["record_type"], "infergrade.experimental.speed.v0")
        self.assertTrue(record["experimental"])
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["file"]["sha256"], self.sha)
        self.assertEqual(record["file"]["filename"], "synthetic-model.Q4_K_M.gguf")
        self.assertIsNone(record["workload"]["deployment_profile"])
        self.assertIn("not one of the Runner's deployment profiles", record["workload"]["not_a_deployment_profile"])
        self.assertEqual(record["context"]["state"], sb.CONTEXT_CONFIRMED_EQUAL)
        self.assertEqual(record["context"]["allocated_context"], 768)
        reported = record["settings"]["reported"]
        self.assertEqual(reported["allocated_context"], 768)
        self.assertEqual(reported["n_batch"], 2048)
        self.assertEqual(reported["n_threads"], 8)
        self.assertEqual(reported["kv_cache_types"], ["f16", "f16"])
        self.assertEqual(reported["flash_attn_resolved"], "enabled")
        self.assertEqual(reported["layers_offloaded"], [23, 23])
        self.assertEqual(record["settings"]["requested"]["concurrency"], 1)
        self.assertEqual(record["settings"]["mismatches"], [])
        self.assertEqual(record["settings"]["offload"], "full")
        self.assertTrue(record["settings"]["placement_consistent_across_runs"])
        self.assertEqual(record["derived_fields"], {"approx_ttft_s_derived": sb.TTFT_BASIS})
        self.assertIn("Derived, not measured", record["derived_fields"]["approx_ttft_s_derived"])
        self.assertIn(sb.CONTEXT_COMPARABILITY, record["notes"])
        self.assertEqual(record["runtime"]["version_reported"]["build_number"], 10069)
        self.assertIs(record["runtime"]["version_reported"]["matches_release"], True)
        self.assertEqual(record["load"]["probe_s"], 0.34)
        self.assertEqual(record["load"]["runtime_reported_s"], 0.094)
        stages = record["stage_seconds"]
        for key in ("runtime_verification_s", "hash_s", "version_s"):
            self.assertIn(key, stages)
        run = stages["runs"][0]
        self.assertEqual(run["load_probe_s"], 0.34)
        self.assertEqual(run["measure_s"], 1.67)
        self.assertAlmostEqual(run["warmup_tool_s"], 0.1786, places=4)
        self.assertEqual([d["depth_tokens"] for d in run["depths_tool_s"]], [256, 512])
        memory = record["memory"]
        self.assertEqual(memory["peak_rss_bytes"], 751108096)
        self.assertEqual(memory["peak_footprint_bytes"], 60867856)
        self.assertEqual(memory["method"], "macos_usr_bin_time_l")
        self.assertIn("Metal", memory["limitation"])
        self.assertIn("this experimental speed workload", memory["scope"])
        self.assertEqual(record["hardware"]["gpu"], "Fixture GPU")
        self.assertEqual(record["network"]["uploads"], 0)
        self.assertFalse(record["network"]["hub_contacted"])
        dumped = json.dumps(record)
        self.assertNotIn(self.tempdir, dumped)
        self.assertNotIn("/opt/fake-runtime", dumped)
        self.assertEqual([c["label"] for c in runner.calls], ["version", "probe-r1-ngl999", "measure-r1-ngl999"])
        for call in runner.calls[1:]:
            command = call["command"]
            self.assertIn("--offline", command)
            self.assertEqual(command[command.index("-c") + 1], "768")

    def test_summary_wording_is_scoped_and_labelled(self):
        summary = sb.render_summary(run_with(smoke_options(self.model), default_runner()))
        self.assertIn("EXPERIMENTAL", summary)
        self.assertIn("not a Runner deployment profile", summary)
        self.assertIn("nothing uploaded", summary)
        self.assertIn("confirmed by the runtime for every depth", summary)
        self.assertIn("prompt time (s)", summary)
        self.assertIn("not the time to first visible text", summary)
        self.assertIn("likely in the page cache after hashing. Not controlled.", summary)
        self.assertNotIn("already in cache", summary)
        self.assertIn("may exclude GPU buffers on Metal", summary)
        self.assertIn("fit for other tasks or contexts: unknown", summary)
        self.assertIn("not added to the above", summary)
        self.assertIn("power ac", summary)
        for forbidden in ("TTFT", "Cold load", "identical", "will fit", "needs "):
            self.assertNotIn(forbidden, summary)

    def test_the_type_in_the_header_is_shown_as_the_headers_word(self):
        # A published Q8_0 file says type 15 (Q4_K_M) in its header. The report must not give that as its own finding.
        model = os.path.join(self.tempdir, "synthetic-model-q8_0.gguf")
        write_synthetic_gguf(model, file_type=15)
        summary = sb.render_summary(run_with(smoke_options(model), default_runner()))
        self.assertIn("synthetic-model-q8_0.gguf", summary)
        self.assertEqual(summary.count("Q4_K_M"), 1)
        self.assertIn("type in its header: Q4_K_M,", summary)

    def test_a_type_without_a_name_is_shown_as_unknown(self):
        write_synthetic_gguf(self.model, file_type=999)
        summary = sb.render_summary(run_with(smoke_options(self.model), default_runner()))
        self.assertIn("type in its header: unknown,", summary)

    def test_runtime_that_differs_from_selected_is_named_in_the_first_lines(self):
        record = run_with(smoke_options(self.model), default_runner(), runtime=fake_runtime(differs=True))
        head = sb.render_summary(record).splitlines()[:5]
        self.assertTrue(any("differs from the runtime selected" in line for line in head), head)
        self.assertTrue(any("selected for benchmark jobs" in note for note in record["notes"]))

    def test_unequal_context_is_reported_honestly(self):
        stdout = with_contexts(768, 768, 1024, 1024, 1024)
        record = run_with(smoke_options(self.model, repeat=2), default_runner(**{"measure-r": measure_ok(stdout)}))
        self.assertEqual(record["context"]["state"], sb.CONTEXT_DIFFERS)
        self.assertIsNone(record["settings"]["reported"]["allocated_context"])
        self.assertTrue(any("not comparable with each other" in note for note in record["notes"]))
        self.assertTrue(all(item["tg_within_proposed_threshold"] is None for item in record["repeat"]["spread"]))
        summary = sb.render_summary(record)
        self.assertIn("NOT CONFIRMED EQUAL", summary)
        self.assertIn("NOT comparable", summary)
        self.assertIn("withheld (context not confirmed)", summary)
        self.assertNotIn("for every depth", summary)

    def test_reported_setting_mismatch_is_shown(self):
        log = RUNTIME_LOG.replace("K (f16)", "K (q8_0)")
        record = run_with(smoke_options(self.model), default_runner(**{"measure-r": measure_ok(log=log)}))
        self.assertIn({"setting": "cache_types", "requested": ["f16", "f16"], "reported": ["q8_0", "f16"]},
                      record["settings"]["mismatches"])
        self.assertIn("runtime reported", sb.render_summary(record))

    def test_memory_unavailable_is_never_estimated(self):
        no_mem = {"method": "unavailable"}
        runner = default_runner(**{
            "probe-r": sb.ChildResult(0, PROBE_JSONL, RUNTIME_LOG, 0.3, no_mem),
            "measure-r": sb.ChildResult(0, MEASURE_JSONL, RUNTIME_LOG, 1.6, no_mem),
        })
        record = run_with(smoke_options(self.model), runner)
        self.assertIsNone(record["memory"]["peak_rss_bytes"])
        self.assertEqual(record["memory"]["method"], "unavailable")
        self.assertIn("Memory        unavailable", sb.render_summary(record))

    def test_step_down_records_attempts_and_labels_partial_offload(self):
        partial_log = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 22/23")
        runner = default_runner(**{
            "probe-r1-ngl999": alloc_failure(),
            "probe-r1-ngl22": probe_ok(partial_log),
            "measure-r1-ngl22": measure_ok(log=partial_log),
        })
        record = run_with(smoke_options(self.model), runner)
        self.assertEqual(record["status"], "partial")
        self.assertEqual(record["settings"]["offload"], "partial")
        self.assertEqual(record["settings"]["requested"]["n_gpu_layers"], 22)
        self.assertEqual(record["settings"]["offload_attempts"],
                         [{"stage": "probe", "n_gpu_layers": 999, "returncode": 1, "failure": "allocation_failure"}])
        self.assertTrue(any("Partial GPU offload" in note for note in record["notes"]))
        self.assertIn("PARTIAL", sb.render_summary(record))

    def test_measurement_allocation_failure_reprobes_at_the_lower_placement(self):
        partial_log = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 22/23")
        runner = default_runner(**{
            "measure-r1-ngl999": alloc_failure(),
            "probe-r1-ngl22": probe_ok(partial_log),
            "measure-r1-ngl22": measure_ok(log=partial_log),
        })
        record = run_with(smoke_options(self.model), runner)
        self.assertEqual([c["label"] for c in runner.calls],
                         ["version", "probe-r1-ngl999", "measure-r1-ngl999", "probe-r1-ngl22", "measure-r1-ngl22"])
        run = record["repeat"]["per_run"][0]
        self.assertEqual(run["layers_offloaded"], run["probe_layers_offloaded"])
        self.assertTrue(record["settings"]["placement_consistent_across_runs"])

    def test_tool_or_flag_failure_does_not_step_down_or_blame_the_model(self):
        stderr = ("error: invalid argument: --output-format\n"
                  "usage: /opt/private-build/bin/llama-batched-bench [options]\n")
        runner = default_runner(**{"probe-r": sb.ChildResult(1, "", stderr, 0.1, time_metrics())})
        with self.assertRaises(sb.BenchError) as caught:
            run_with(smoke_options(self.model), runner)
        message = str(caught.exception)
        self.assertEqual([c["label"] for c in runner.calls], ["version", "probe-r1-ngl999"])
        self.assertEqual(caught.exception.attempts,
                         [{"stage": "probe", "n_gpu_layers": 999, "returncode": 1, "failure": "runtime_failure"}])
        self.assertIn("not a memory allocation failure", message)
        self.assertIn("runtime_failure", message)
        self.assertNotIn("load this model", message)
        self.assertNotIn("/opt/private-build", message)

    def test_timeout_does_not_step_down(self):
        timed_out = sb.ChildResult(-9, "", "", 1800.0, time_metrics(), timed_out=True)
        runner = default_runner(**{"measure-r": timed_out})
        with self.assertRaisesRegex(sb.BenchError, "timeout") as caught:
            run_with(smoke_options(self.model), runner)
        self.assertEqual([a["n_gpu_layers"] for a in caught.exception.attempts], [999])
        self.assertNotIn("load this model", str(caught.exception))

    def test_unreported_offload_is_not_labelled_full(self):
        log = RUNTIME_LOG.replace("0.00.121.902 I load_tensors: offloaded 23/23 layers to GPU\n", "")
        record = run_with(smoke_options(self.model), default_runner(
            **{"probe-r": probe_ok(log), "measure-r": measure_ok(log=log)}))
        self.assertEqual(record["settings"]["offload"], sb.OFFLOAD_NOT_REPORTED)
        self.assertEqual(record["repeat"]["per_run"][0]["offload"], sb.OFFLOAD_NOT_REPORTED)
        self.assertTrue(any("unconfirmed" in note for note in record["notes"]))
        self.assertIn("GPU offload   not_reported", sb.render_summary(record))

    def test_no_loadable_setting_raises_without_a_record(self):
        runner = FakeRunner({"version": version_ok(), "probe-r": alloc_failure()})
        with self.assertRaises(sb.BenchError) as caught:
            run_with(smoke_options(self.model), runner)
        self.assertEqual([a["n_gpu_layers"] for a in caught.exception.attempts], [999, 22, 17, 11, 6, 0])

    def test_incomplete_measurement_is_never_reported_as_complete(self):
        truncated = "\n".join(MEASURE_JSONL.splitlines()[:-2])
        with self.assertRaisesRegex(sb.BenchError, "incomplete"):
            run_with(smoke_options(self.model), default_runner(**{"measure-r": measure_ok(truncated)}))

    def test_repeat_reports_run_to_run_spread(self):
        record = run_with(smoke_options(self.model, repeat=3), default_runner())
        self.assertEqual(record["repeat"]["runs"], 3)
        spread = record["repeat"]["spread"][0]
        self.assertEqual(spread["statistic"], "(max - min) / median of per-run means")
        self.assertEqual(spread["tg_spread"], 0.0)
        self.assertTrue(spread["tg_within_proposed_threshold"])
        self.assertEqual(record["measurements"][0]["stddev_basis"], "across_runs_of_run_means")
        self.assertEqual(len(record["stage_seconds"]["runs"]), 3)
        self.assertIn("Run-to-run", sb.render_summary(record))

    def test_repeat_is_pinned_to_run_one_placement(self):
        # Run 2 hits an allocation failure at run 1's placement: it must not step down and mix placements.
        runner = default_runner(**{"probe-r2-ngl999": alloc_failure()})
        with self.assertRaisesRegex(sb.BenchError, "placement used by run 1") as caught:
            run_with(smoke_options(self.model, repeat=2), runner)
        labels = [c["label"] for c in runner.calls]
        self.assertEqual(labels, ["version", "probe-r1-ngl999", "measure-r1-ngl999", "probe-r2-ngl999"])
        self.assertEqual([a["n_gpu_layers"] for a in caught.exception.attempts], [999])

    def test_repeat_after_step_down_reuses_the_lower_placement(self):
        partial_log = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 22/23")
        runner = default_runner(**{
            "probe-r1-ngl999": alloc_failure(),
            "probe-r": probe_ok(partial_log),
            "measure-r": measure_ok(log=partial_log),
        })
        record = run_with(smoke_options(self.model, repeat=2), runner)
        self.assertEqual([c["label"] for c in runner.calls if "-r2-" in c["label"]],
                         ["probe-r2-ngl22", "measure-r2-ngl22"])
        self.assertTrue(record["settings"]["placement_consistent_across_runs"])
        self.assertTrue(record["repeat"]["spread"][0]["tg_within_proposed_threshold"])

    def test_differing_reported_placement_withholds_the_repeatability_verdict(self):
        partial_log = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 22/23")
        runner = default_runner(**{
            "probe-r2": probe_ok(partial_log),
            "measure-r2": measure_ok(log=partial_log),
        })
        record = run_with(smoke_options(self.model, repeat=2), runner)
        self.assertEqual(record["context"]["state"], sb.CONTEXT_CONFIRMED_EQUAL)
        self.assertFalse(record["settings"]["placement_consistent_across_runs"])
        self.assertEqual([p["layers_offloaded"] for p in record["settings"]["placement_by_run"]], [[23, 23], [22, 23]])
        for item in record["repeat"]["spread"]:
            self.assertIsNone(item["tg_within_proposed_threshold"])
            self.assertEqual(item["withheld_reason"], "placement differed between runs")
        self.assertTrue(any("Placement differed" in note for note in record["notes"]))
        summary = sb.render_summary(record)
        self.assertIn("Placement     differed: run 1 999 layers requested, 23/23 offloaded", summary)
        self.assertIn("run 2 999 layers requested, 22/23 offloaded", summary)
        self.assertIn("withheld (placement differed between runs)", summary)

    def test_probe_and_measure_placement_mismatch_withholds_the_verdict(self):
        partial_log = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 22/23")
        record = run_with(smoke_options(self.model, repeat=2), default_runner(**{"measure-r": measure_ok(log=partial_log)}))
        self.assertFalse(record["settings"]["placement_consistent_across_runs"])
        self.assertTrue(all(item["tg_within_proposed_threshold"] is None for item in record["repeat"]["spread"]))

    def test_file_change_during_bench_discards_the_record(self):
        def measure(command, label):
            with open(self.model, "ab") as handle:
                handle.write(b"changed")
            return measure_ok()
        with self.assertRaisesRegex(sb.BenchError, "changed during the bench"):
            run_with(smoke_options(self.model), default_runner(**{"measure-r": measure}))

    def test_missing_pinned_tool_measures_nothing_and_has_no_fallback(self):
        runner = FakeRunner({})

        def unavailable(options):
            raise sb.RuntimeUnavailable("Managed runtime build bbbbbbbbbbbb does not include llama-batched-bench.")

        def run(options, **kwargs):
            return sb.run_bench(options, runner_factory=lambda path: runner, runtime_resolver=unavailable,
                                hardware_capture=fake_hardware, state_capture=fake_state, **kwargs)

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = sb.cli_main(bench_args(self.model, json=True), run=run)
        self.assertEqual(code, 1)
        self.assertEqual(runner.calls, [])
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("pinned, verified benchmark tool is unavailable", stderr.getvalue())
        self.assertIn("does not fall back", stderr.getvalue())

    def test_default_resolver_wraps_pinned_runtime_errors(self):
        from infergrade import speed_bench_runtime
        with mock.patch.object(speed_bench_runtime, "resolve_managed_bench_binary",
                               side_effect=speed_bench_runtime.PinnedRuntimeError("missing")):
            with self.assertRaises(sb.RuntimeUnavailable):
                sb.resolve_runtime(sb.BenchOptions(model_path=self.model))


# --------------------------------------------------------------------------
# Interrupt cleanup


class _FakeProc:
    def __init__(self, pid=424242, interrupt_on_wait=True):
        self.pid = pid
        self.returncode = None
        self.interrupt_on_wait = interrupt_on_wait
        self.waits = 0

    def wait(self, timeout=None):
        self.waits += 1
        if self.interrupt_on_wait and self.waits == 1:
            raise KeyboardInterrupt()
        self.returncode = -15 if self.interrupt_on_wait else 0
        return self.returncode

    def poll(self):
        return self.returncode


def _group_has_live_process(pgid):
    """True if any non-zombie process is still in the group (macOS killpg reports EPERM for zombie-only groups)."""
    listing = subprocess.run(["ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True).stdout
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == str(pgid) and not parts[1].startswith("Z"):
            return True
    return False


class InterruptTests(_TempDirTest):
    @unittest.skipIf(os.name == "nt", "process groups are POSIX-only")
    def test_ctrl_c_kills_the_child_process_group(self):
        proc = _FakeProc()
        runner = sb.ChildRunner(Path(self.tempdir), 30, popen=lambda *a, **k: proc)
        with mock.patch("infergrade.speed_bench.os.killpg") as killpg:
            with self.assertRaises(KeyboardInterrupt):
                runner(["llama-batched-bench", "-m", "x"], "measure-r1-ngl999")
        killpg.assert_called_with(proc.pid, signal.SIGTERM)

    def test_windows_cleanup_targets_the_child_without_killpg(self):
        child = mock.Mock()
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("fixture", 1), -1]
        with mock.patch.object(sb, "os") as windows:
            windows.name = "nt"
            sb.terminate_process_group(child, grace_s=1)
        windows.killpg.assert_not_called()
        child.terminate.assert_called_once_with()
        child.kill.assert_called_once_with()
        self.assertEqual(child.wait.call_count, 2)

    def test_ctrl_c_during_measurement_reports_nothing_and_exits_130(self):
        measurement = _FakeProc(pid=515151, interrupt_on_wait=True)
        measurement.terminate = mock.Mock()

        def popen(command, stdout, stderr, **kwargs):
            joined = " ".join(command)
            if "--version" in joined:
                stderr.write(VERSION_TEXT.encode())
                return _FakeProc(interrupt_on_wait=False)
            if "-npp 16 " in joined:
                stdout.write(PROBE_JSONL.encode())
                return _FakeProc(interrupt_on_wait=False)
            stdout.write(MEASURE_JSONL.splitlines()[0].encode() + b"\n")  # partial output before the interrupt
            return measurement

        def run(options, **kwargs):
            return sb.run_bench(options, runner_factory=lambda path: sb.ChildRunner(path, 30, popen=popen),
                                runtime_resolver=lambda opts: fake_runtime(), hardware_capture=fake_hardware,
                                state_capture=fake_state, **kwargs)

        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(sb.os, "killpg", create=True) as killpg, redirect_stderr(stderr), redirect_stdout(stdout):
            code = sb.cli_main(bench_args(self.model, json=True, depths="256,512", n_gen=16, repetitions=2), run=run)
        self.assertEqual(code, 130)
        self.assertEqual(stdout.getvalue(), "")
        if os.name == "nt":
            measurement.terminate.assert_called_once_with()
            killpg.assert_not_called()
        else:
            killpg.assert_called_with(measurement.pid, signal.SIGTERM)
        self.assertIn("no result was reported", stderr.getvalue())

    @unittest.skipIf(os.name == "nt", "process groups are POSIX-only")
    def test_second_interrupt_during_cleanup_still_reaches_sigkill(self):
        class Stubborn:
            pid = 434343
            returncode = None

            def __init__(self):
                self.waits = 0

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.waits += 1
                if self.waits == 1:
                    os.kill(os.getpid(), signal.SIGINT)  # a second Ctrl-C arrives during the grace wait
                    raise subprocess.TimeoutExpired("child", timeout)
                self.returncode = -9
                return self.returncode

        with mock.patch("infergrade.speed_bench.os.killpg") as killpg:
            with self.assertRaises(KeyboardInterrupt):
                sb.terminate_process_group(Stubborn(), grace_s=0.01)
        self.assertEqual([c.args[1] for c in killpg.call_args_list], [signal.SIGTERM, signal.SIGKILL])

    @unittest.skipIf(os.name == "nt", "process groups are POSIX-only")
    def test_sigterm_stops_the_child_reports_nothing_and_exits_143(self):
        # `sleep` stands in for the benchmark child; no model or benchmark tool runs.
        group = {}
        original_popen = subprocess.Popen

        def popen(*args, **kwargs):
            proc = original_popen(*args, **kwargs)
            group["pgid"] = proc.pid
            return proc

        def run(options, **kwargs):
            runner = sb.ChildRunner(Path(self.tempdir), 60, popen=popen)
            runner(["sleep", "60"], "measure-sigterm", measure_memory=False)
            raise AssertionError("child finished without being terminated")

        timer = threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGTERM))
        stdout, stderr = io.StringIO(), io.StringIO()
        timer.start()
        try:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = sb.cli_main(bench_args(self.model, json=True), run=run)
        finally:
            timer.cancel()
        self.assertEqual(code, sb.EXIT_TERMINATED)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("no result was reported", stderr.getvalue())
        deadline = time.monotonic() + 5
        alive = True
        while time.monotonic() < deadline:
            alive = _group_has_live_process(group["pgid"])
            if not alive:
                break
            time.sleep(0.1)
        self.assertFalse(alive, "child process group survived SIGTERM")
        self.assertIsNot(signal.getsignal(signal.SIGTERM), sb._raise_terminated)

    @unittest.skipIf(os.name == "nt", "process groups are POSIX-only")
    def test_real_interrupt_kills_child_and_grandchild(self):
        # Uses the Python interpreter and `sleep` as stand-ins; no model or benchmark tool runs.
        runner = sb.ChildRunner(Path(self.tempdir), 60)
        script = "import subprocess, time; subprocess.Popen(['sleep', '60']); time.sleep(60)"
        group = {}
        original_popen = subprocess.Popen

        def popen(*args, **kwargs):
            proc = original_popen(*args, **kwargs)
            group["pgid"] = proc.pid
            return proc

        runner.popen = popen
        timer = threading.Timer(1.0, lambda: __import__("_thread").interrupt_main())
        timer.start()
        try:
            with self.assertRaises(KeyboardInterrupt):
                runner([sys.executable, "-c", script], "measure-real")
        finally:
            timer.cancel()
        deadline = time.monotonic() + 5
        alive = True
        while time.monotonic() < deadline:
            alive = _group_has_live_process(group["pgid"])
            if not alive:
                break
            time.sleep(0.1)
        self.assertFalse(alive, "child process group survived the interrupt")


# --------------------------------------------------------------------------
# Local only: no network, no transport, no credentials in children


@contextlib.contextmanager
def network_tripwires():
    """Patch sockets, HTTP clients and every public transport function."""
    trips = {}

    def tripwire(name):
        trips[name] = mock.Mock(side_effect=AssertionError("network/transport touched: %s" % name))
        return trips[name]

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(socket.socket, "connect", tripwire("socket.connect")))
        stack.enter_context(mock.patch.object(socket.socket, "connect_ex", tripwire("socket.connect_ex")))
        stack.enter_context(mock.patch.object(socket.socket, "sendto", tripwire("socket.sendto")))
        stack.enter_context(mock.patch.object(socket, "create_connection", tripwire("socket.create_connection")))
        stack.enter_context(mock.patch.object(socket, "getaddrinfo", tripwire("socket.getaddrinfo")))
        stack.enter_context(mock.patch.object(urllib.request, "urlopen", tripwire("urllib.urlopen")))
        stack.enter_context(mock.patch.object(http.client.HTTPConnection, "connect", tripwire("http.connect")))
        for name, value in inspect.getmembers(transport, inspect.isfunction):
            if value.__module__ == transport.__name__ and not name.startswith("_"):
                stack.enter_context(mock.patch.object(transport, name, tripwire("transport." + name)))
        yield trips


class LateBindingTests(unittest.TestCase):
    def test_host_capture_helpers_resolve_capture_at_call_time(self):
        calls = []

        def fake_capture(command, timeout=5.0):
            calls.append(command[0])
            return None

        with mock.patch.object(sb, "_capture", fake_capture), \
                mock.patch("infergrade.speed_bench.subprocess.run", side_effect=AssertionError("real host call")):
            sb.capture_hardware()
            sb.capture_machine_state()
        if sb.platform.system() == "Darwin":
            self.assertIn("sysctl", calls)


class ZeroNetworkTests(_TempDirTest):
    def test_tripwires_fire_on_network_and_transport_use(self):
        with network_tripwires() as trips:
            with self.assertRaises(AssertionError):
                urllib.request.urlopen("https://example.invalid")
            with self.assertRaises(AssertionError):
                socket.create_connection(("example.invalid", 443))
            with self.assertRaises(AssertionError):
                transport.upload_bundle("bundle", "https://hub.invalid")
        self.assertTrue(trips["urllib.urlopen"].called)
        self.assertTrue(trips["transport.upload_bundle"].called)
        self.assertGreater(len([name for name in trips if name.startswith("transport.")]), 5)

    def test_bench_cli_makes_no_network_or_transport_call(self):
        runner = default_runner()
        stdout = io.StringIO()
        with network_tripwires() as trips, mock.patch.dict(os.environ, _HUB_ENV), \
                mock.patch.object(sb, "ChildRunner", side_effect=lambda path, timeout: runner), \
                mock.patch("infergrade.speed_bench_runtime.resolve_managed_bench_binary", return_value=fake_runtime()), \
                mock.patch.object(sb, "capture_hardware", fake_hardware), \
                mock.patch.object(sb, "capture_machine_state", fake_state), \
                mock.patch("infergrade.speed_bench.subprocess.run",
                           side_effect=AssertionError("host command run during the CLI test")) as host_run, \
                redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            code = main(["bench", self.model, "--depths", "256,512", "--n-gen", "16", "--repetitions", "2", "--json"])
        self.assertEqual(code, 0)
        host_run.assert_not_called()  # the capture patches took effect; no sysctl/pmset/memory_pressure ran
        for name, trip in trips.items():
            self.assertFalse(trip.called, name)
        record = json.loads(stdout.getvalue())
        self.assertEqual(record["hardware"]["chip"], "Fixture chip")
        self.assertEqual(record["machine_state"]["start"], fake_state())
        self.assertEqual(record["network"]["uploads"], 0)
        for call in runner.calls:
            command = call["command"]
            if call["label"] != "version":
                self.assertIn("--offline", command)
            for forbidden in ("-hf", "-hfr", "--hf-repo", "-hff", "--hf-file", "-hft", "--hf-token", "-dr", "--docker-repo"):
                self.assertNotIn(forbidden, command)
            self.assertFalse(any("://" in part for part in command))

    def test_child_processes_never_inherit_tokens_or_hub_urls(self):
        captured = {}

        class Proc:
            pid = 1
            returncode = 0

            def wait(self, timeout=None):
                return 0

            def poll(self):
                return 0

        def popen(command, **kwargs):
            captured.update(kwargs)
            return Proc()

        with mock.patch.dict(os.environ, _HUB_ENV):
            sb.ChildRunner(Path(self.tempdir), 5, popen=popen)(["llama-batched-bench"], "x")
        for key in _HUB_ENV:
            self.assertNotIn(key, captured["env"])
        self.assertTrue(captured["start_new_session"])


# --------------------------------------------------------------------------
# CLI


class CliTests(_TempDirTest):
    def test_bench_is_hidden_from_default_help_and_labelled_experimental_in_all_help(self):
        default, advanced = io.StringIO(), io.StringIO()
        with redirect_stdout(default), self.assertRaises(SystemExit):
            main(["--help"])
        with redirect_stdout(advanced), self.assertRaises(SystemExit):
            main(["--all", "--help"])
        self.assertNotIn("bench ", default.getvalue())
        self.assertIn("bench", advanced.getvalue())
        self.assertIn("[experimental]", advanced.getvalue())

    def test_bench_refuses_urls_before_doing_anything(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr), redirect_stdout(io.StringIO()):
            code = main(["bench", "https://huggingface.co/org/model/resolve/main/model.gguf"])
        self.assertEqual(code, 1)
        self.assertIn("never downloads", stderr.getvalue())
        self.assertIn("No result was reported", stderr.getvalue())

    def test_long_flag_adds_the_8k_depth(self):
        self.assertEqual(sb.options_from_args(bench_args("m.gguf", long=True)).depths, (1024, 8192))
        self.assertEqual(sb.options_from_args(bench_args("m.gguf")).depths, (1024,))
        self.assertEqual(sb.options_from_args(bench_args("m.gguf", depths="512,2048")).depths, (512, 2048))

    def test_json_prints_the_record_and_summary_is_the_default(self):
        def run(options, **kwargs):
            return run_with(options, default_runner(), **kwargs)

        args = dict(depths="256,512", n_gen=16, repetitions=2)
        out_json, out_text = io.StringIO(), io.StringIO()
        with redirect_stdout(out_json), redirect_stderr(io.StringIO()):
            self.assertEqual(sb.cli_main(bench_args(self.model, json=True, **args), run=run), 0)
        with redirect_stdout(out_text), redirect_stderr(io.StringIO()):
            self.assertEqual(sb.cli_main(bench_args(self.model, **args), run=run), 0)
        self.assertEqual(json.loads(out_json.getvalue())["file"]["sha256"], self.sha)
        self.assertTrue(out_text.getvalue().startswith("InferGrade bench (EXPERIMENTAL)"))

    def test_start_and_read_failures_exit_cleanly(self):
        def popen(*args, **kwargs):
            raise FileNotFoundError("missing")

        with self.assertRaisesRegex(sb.BenchError, "could not start"):
            sb.ChildRunner(Path(self.tempdir), 5, popen=popen)(["missing-tool"], "probe-r1-ngl999")

        def run(options, **kwargs):
            raise PermissionError("denied")

        stderr = io.StringIO()
        with redirect_stderr(stderr), redirect_stdout(io.StringIO()):
            code = sb.cli_main(bench_args("m.gguf"), run=run)
        self.assertEqual(code, 1)
        self.assertIn("No result was reported", stderr.getvalue())

    def test_no_schema_file_is_added_to_the_contract(self):
        schemas = Path(__file__).resolve().parents[3] / "schemas"
        self.assertFalse((schemas / "experimental").exists())
        for path in schemas.rglob("*.json"):
            self.assertNotIn(sb.RECORD_TYPE, path.read_text(encoding="utf-8"), path.name)

# --------------------------------------------------------------------------
# Placement: missing vs conflicting, partial offload and CPU-only controls

PLACEMENT_OFFLOAD_LINE = "0.00.121.902 I load_tensors: offloaded 23/23 layers to GPU\n"
NO_PLACEMENT = RUNTIME_LOG.replace(PLACEMENT_OFFLOAD_LINE, "")
PARTIAL = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 22/23")
CPU = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 0/23")


def placement(record):
    return (record["settings"].get("placement") or {}).get("state")


class PlacementUnreportedTests(_TempDirTest):
    def unreported(self, repeat):
        runner = default_runner(**{"probe-r": probe_ok(NO_PLACEMENT), "measure-r": measure_ok(log=NO_PLACEMENT)})
        return run_with(smoke_options(self.model, repeat=repeat), runner)

    def test_m1_three_runs_without_placement_withhold_repeatability(self):
        record = self.unreported(3)
        for item in record["repeat"]["spread"]:
            self.assertIsNone(item["tg_within_proposed_threshold"])
            self.assertEqual(item["withheld_reason"], "placement not reported by the runtime")
        self.assertEqual(placement(record), "not_reported")
        self.assertIsNone(record["settings"]["placement_consistent_across_runs"])
        self.assertFalse(record["settings"]["placement"]["comparable_with_confirmed_placement"])

    def test_speed_and_success_are_kept(self):
        record = self.unreported(3)
        self.assertEqual(len(record["measurements"]), 2)
        self.assertTrue(all(m["tg_tokens_per_s"] > 0 and m["pp_tokens_per_s"] > 0 for m in record["measurements"]))
        args = bench_args(self.model, repeat=3)
        out = io.StringIO()
        with redirect_stdout(out):
            code = sb.cli_main(args, run=lambda options, **kw: record)
        self.assertEqual(code, 0)
        self.assertIn("tok/s", out.getvalue())

    def test_warning_is_near_the_top_and_in_the_record(self):
        for repeat in (1, 3):
            record = self.unreported(repeat)
            self.assertTrue(any("placement" in w.lower() and "unconfirmed" in w.lower() for w in record["warnings"]))
            head = sb.render_summary(record).splitlines()[:3]
            self.assertTrue(any(line.startswith("WARNING") and "unconfirmed" in line for line in head), head)


class PlacementMissingVersusConflictingTests(_TempDirTest):
    def record(self, **overrides):
        return run_with(smoke_options(self.model, repeat=2), default_runner(**overrides))

    def test_one_run_unreported_is_missing_not_conflicting(self):
        record = self.record(**{"probe-r2": probe_ok(NO_PLACEMENT), "measure-r2": measure_ok(log=NO_PLACEMENT)})
        self.assertEqual(placement(record), "not_reported")
        self.assertEqual(record["repeat"]["spread"][0]["withheld_reason"], "placement not reported by the runtime")

    def test_measurement_unreported_after_reported_probe_is_missing(self):
        record = self.record(**{"measure-r": measure_ok(log=NO_PLACEMENT)})
        self.assertEqual(placement(record), "not_reported")

    def test_reported_placements_that_differ_are_conflicting(self):
        record = self.record(**{"probe-r2": probe_ok(PARTIAL), "measure-r2": measure_ok(log=PARTIAL)})
        self.assertEqual(placement(record), "conflicting")
        self.assertFalse(record["settings"]["placement_consistent_across_runs"])
        self.assertEqual(record["repeat"]["spread"][0]["withheld_reason"], "placement differed between runs")

    def test_conflict_wins_over_missing(self):
        record = run_with(smoke_options(self.model, repeat=3), default_runner(**{
            "probe-r2": probe_ok(PARTIAL), "measure-r2": measure_ok(log=PARTIAL),
            "probe-r3": probe_ok(NO_PLACEMENT), "measure-r3": measure_ok(log=NO_PLACEMENT)}))
        self.assertEqual(placement(record), "conflicting")


class PlacementOffloadControlTests(_TempDirTest):
    def test_consistent_partial_offload_is_confirmed_and_keeps_its_note(self):
        runner = default_runner(**{"probe-r": probe_ok(PARTIAL), "measure-r": measure_ok(log=PARTIAL)})
        record = run_with(smoke_options(self.model, repeat=3), runner)
        self.assertEqual(placement(record), "confirmed_consistent")
        self.assertTrue(record["repeat"]["spread"][0]["tg_within_proposed_threshold"])
        self.assertEqual(record["settings"]["offload"], "partial")
        self.assertTrue(any("Partial GPU offload" in note for note in record["notes"]))

    def test_cpu_only_control_is_not_called_partial(self):
        runner = default_runner(**{"probe-r": probe_ok(CPU), "measure-r": measure_ok(log=CPU)})
        record = run_with(smoke_options(self.model, repeat=2, max_gpu_layers=0), runner)
        self.assertEqual(record["settings"]["offload"], "cpu_only")
        self.assertEqual(placement(record), "confirmed_consistent")
        self.assertTrue(record["repeat"]["spread"][0]["tg_within_proposed_threshold"])
        self.assertFalse(any("Partial GPU offload" in note for note in record["notes"]))
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["warnings"], [])

    def test_gpu_requested_but_cpu_reported_is_warned(self):
        runner = default_runner(**{"probe-r": probe_ok(CPU), "measure-r": measure_ok(log=CPU)})
        record = run_with(smoke_options(self.model), runner)
        self.assertEqual(record["settings"]["offload"], "cpu_only")
        self.assertTrue(any("offloaded no layers" in w for w in record["warnings"]))

    def test_full_offload_confirmed_has_no_warning(self):
        record = run_with(smoke_options(self.model, repeat=2), default_runner())
        self.assertEqual(placement(record), "confirmed_consistent")
        self.assertEqual(record["warnings"], [])
        self.assertFalse(sb.render_summary(record).splitlines()[1].startswith("WARNING"))


# --------------------------------------------------------------------------
# Mixed and impossible offload reports

MIX_LINE = "0.00.121.902 I load_tensors: offloaded 23/23 layers to GPU\n"
MIX_FULL = RUNTIME_LOG
MIX_CPU = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 0/23")
MIX_PARTIAL = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 22/23")
MIX_NONE = RUNTIME_LOG.replace(MIX_LINE, "")
MIX_OVER = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 24/23")
MIX_ZERO = RUNTIME_LOG.replace("offloaded 23/23", "offloaded 0/0")


def mixed_runs(*logs):
    """One (probe log, measurement log) pair per run."""
    responses = {}
    for index, (probe, measure) in enumerate(logs, start=1):
        responses["probe-r%d" % index] = probe_ok(probe)
        responses["measure-r%d" % index] = measure_ok(log=measure)
    return responses


class _MixedBase(_TempDirTest):
    def record(self, *logs, **options):
        return run_with(smoke_options(self.model, repeat=len(logs), **options), default_runner(**mixed_runs(*logs)))

    def text(self, record):
        return "\n".join(record["notes"] + record["warnings"] + [sb.render_summary(record)])

    def assert_no_cpu_attribution(self, record):
        text = self.text(record)
        self.assertNotIn("CPU inference", text)
        self.assertNotIn("offloaded no layers", text)
        self.assertNotEqual(record["settings"]["offload"], "cpu_only")


class MixedReportTests(_MixedBase):
    def test_cpu_then_full_is_not_called_cpu(self):
        record = self.record((MIX_CPU, MIX_CPU), (MIX_FULL, MIX_FULL))
        self.assert_no_cpu_attribution(record)
        self.assertEqual(record["settings"]["placement"]["state"], "conflicting")
        self.assertEqual(record["settings"]["offload"], "mixed")
        self.assertTrue(any("run 1 0/23 (probe 0/23); run 2 23/23 (probe 23/23)" in n for n in record["notes"]))
        summary = sb.render_summary(record)
        self.assertIn("Placement     differed: run 1 999 layers requested, 0/23 offloaded (probe 0/23)\n              "
                      "run 2 999 layers requested, 23/23 offloaded (probe 23/23)", summary)
        self.assertNotIn(", 0/23 offloaded)", summary)

    def test_full_then_cpu_is_not_called_cpu(self):
        record = self.record((MIX_FULL, MIX_FULL), (MIX_CPU, MIX_CPU))
        self.assert_no_cpu_attribution(record)
        self.assertNotIn(", 23/23 offloaded)", sb.render_summary(record))

    def test_cpu_plus_missing_is_not_called_cpu(self):
        record = self.record((MIX_CPU, MIX_CPU), (MIX_NONE, MIX_NONE))
        self.assert_no_cpu_attribution(record)
        self.assertEqual(record["settings"]["placement"]["state"], "not_reported")
        self.assertIn("Placement     not confirmed: run 1 999 layers requested, 0/23 offloaded (probe 0/23)\n              "
                      "run 2 999 layers requested, not reported offloaded (probe not reported)", sb.render_summary(record))

    def test_probe_cpu_measurement_full_in_one_run(self):
        record = self.record((MIX_CPU, MIX_FULL))
        self.assert_no_cpu_attribution(record)
        self.assertEqual(record["settings"]["placement"]["state"], "conflicting")

    def test_partial_mixed_with_full_is_not_called_partial(self):
        record = self.record((MIX_PARTIAL, MIX_PARTIAL), (MIX_FULL, MIX_FULL))
        self.assertFalse(any("Partial GPU offload" in n for n in record["notes"]))
        self.assertEqual(record["settings"]["offload"], "mixed")


class UniformCpuStaysDistinctTests(_MixedBase):
    def test_uniform_cpu_control(self):
        record = self.record((MIX_CPU, MIX_CPU), (MIX_CPU, MIX_CPU), max_gpu_layers=0)
        self.assertEqual(record["settings"]["offload"], "cpu_only")
        self.assertTrue(any("CPU inference" in n for n in record["notes"]))
        self.assertEqual(record["warnings"], [])
        self.assertIn("GPU offload   cpu_only (0 layers requested, 0/23 offloaded)", sb.render_summary(record))

    def test_uniform_cpu_with_gpu_requested_warns(self):
        record = self.record((MIX_CPU, MIX_CPU), (MIX_CPU, MIX_CPU))
        self.assertTrue(any("offloaded no layers" in w for w in record["warnings"]))


class ImpossibleCountTests(_MixedBase):
    def check(self, log, text):
        for record in (self.record((log, log)), self.record((log, log), (log, log))):
            self.assertNotEqual(record["settings"]["offload"], "full")
            self.assertEqual(record["settings"]["placement"]["state"], "not_reported")
            self.assertEqual(record["settings"]["placement"]["invalid_reports"], ["%s (invalid)" % text])
            self.assertEqual(record["repeat"]["per_run"][0]["offload"], "invalid_report")
            self.assertTrue(any("unconfirmed" in w for w in record["warnings"]))
            self.assertIn("%s (invalid)" % text, sb.render_summary(record))
            self.assertNotIn("GPU offload   full", sb.render_summary(record))
            for item in record["repeat"]["spread"]:
                self.assertIsNone(item["tg_within_proposed_threshold"])

    def test_more_layers_than_exist(self):
        self.check(MIX_OVER, "24/23")

    def test_zero_total_layers(self):
        self.check(MIX_ZERO, "0/0")

    def test_impossible_next_to_valid_does_not_confirm(self):
        record = self.record((MIX_FULL, MIX_FULL), (MIX_OVER, MIX_OVER))
        self.assertEqual(record["settings"]["placement"]["state"], "not_reported")
        self.assertIsNone(record["repeat"]["spread"][0]["tg_within_proposed_threshold"])


class PlacementHelperTests(unittest.TestCase):
    def test_unused_placement_helper_removed(self):
        self.assertFalse(hasattr(sb, "_placement"))

    def test_valid_layer_counts(self):
        valid = [[0, 23], [22, 23], [23, 23]]
        invalid = [[24, 23], [0, 0], [-1, 23], [1], None, [], [True, 1], ["1", "2"]]
        self.assertTrue(all(sb._valid_layers(v) for v in valid))
        self.assertFalse(any(sb._valid_layers(v) for v in invalid))


# --------------------------------------------------------------------------
# Headline basis and per-run reporting

BASIS_UNREPORTED = RUNTIME_LOG.replace("0.00.121.902 I load_tensors: offloaded 23/23 layers to GPU\n", "")


def basis_scaled(pp_factor, tg_factor):
    """MEASURE_JSONL with every prompt and generation rate multiplied (times left as recorded)."""
    text = re.sub(r'"speed_pp": ([0-9.]+)', lambda m: '"speed_pp": %.6f' % (float(m.group(1)) * pp_factor), MEASURE_JSONL)
    return re.sub(r'"speed_tg": ([0-9.]+)', lambda m: '"speed_tg": %.6f' % (float(m.group(1)) * tg_factor), text)


BASIS_SKEW = ((1.0, 1.0), (1.03, 1.02), (1.6, 1.5))  # one fast outlier run: mean of run means != median


class SkewedRepeatTests(_TempDirTest):
    def record(self, log=RUNTIME_LOG):
        responses = {"probe-r": probe_ok(log)}
        for index, (pp, tg) in enumerate(BASIS_SKEW, start=1):
            responses["measure-r%d" % index] = measure_ok(basis_scaled(pp, tg), log=log)
        return run_with(smoke_options(self.model, repeat=3), default_runner(**responses))

    def test_headline_is_the_median_of_run_means_not_the_mean(self):
        record = self.record()
        for item, spread in zip(record["measurements"], record["repeat"]["spread"]):
            tg, pp = spread["tg_tokens_per_s_per_run"], spread["pp_tokens_per_s_per_run"]
            self.assertEqual(item["central_basis"], "median_of_run_means")
            self.assertAlmostEqual(item["tg_tokens_per_s"], statistics.median(tg), places=3)
            self.assertGreater(abs(statistics.fmean(tg) - statistics.median(tg)), 1.0)
            self.assertAlmostEqual(item["tg_run_means_min"], min(tg), places=3)
            self.assertAlmostEqual(item["tg_run_means_max"], max(tg), places=3)
            self.assertAlmostEqual(item["pp_run_means_min"], min(pp), places=3)
            self.assertAlmostEqual(item["pp_run_means_max"], max(pp), places=3)
            self.assertEqual(item["stddev_basis"], "across_runs_of_run_means")
            self.assertAlmostEqual(item["tg_stddev"], statistics.stdev(item_tg for item_tg in tg), places=1)
            self.assertFalse(spread["tg_within_proposed_threshold"])  # ~49% spread, placement confirmed

    def test_summary_labels_basis_min_max_and_prompt_rates(self):
        summary = sb.render_summary(self.record())
        self.assertIn("median of the per-run means across 3 runs", summary)
        self.assertIn("sample standard deviation of those per-run means", summary)
        self.assertIn("prompt min", summary)
        self.assertIn("prompt tok/s per run", summary)
        self.assertIn("not met", summary)

    def test_unconfirmed_placement_still_withholds_and_is_shown(self):
        record = self.record(BASIS_UNREPORTED)
        self.assertEqual(record["measurements"][0]["central_basis"], "median_of_run_means")
        self.assertTrue(all(s["tg_within_proposed_threshold"] is None for s in record["repeat"]["spread"]))
        summary = sb.render_summary(record)
        self.assertTrue(summary.splitlines()[1].startswith("WARNING"))
        self.assertIn("withheld (placement not reported by the runtime)", summary)
        self.assertIn("prompt tok/s per run", summary)


class RuntimeEvidenceTests(_TempDirTest):
    def edited(self, index=-1, **edits):
        rows = [json.loads(line) for line in MEASURE_JSONL.splitlines()]
        rows[index].update(edits)
        return measure_ok("\n".join(json.dumps(row) for row in rows))

    def test_bad_measurements_abort_without_cli_output(self):
        for field, value in (("speed_pp", 0), ("speed_tg", -1), ("speed_tg", None),
                             ("speed_pp", float("inf")), ("speed_tg", float("nan")),
                             ("speed_tg", True), ("t_tg", False), ("t_pp", -1),
                             ("t", float("nan")), ("t_pp", "0.3"),
                             ("pp", 512.5), ("tg", 16.2), ("pl", 1.9), ("pl", True),
                             ("n_kv_max", 768.9), ("n_kv_max", 128), ("n_kv", 512)):
            with self.subTest(field=field, value=value):
                runner = default_runner(**{"measure-r2": self.edited(**{field: value})})
                def run(options, **kwargs):
                    return run_with(smoke_options(self.model, repeat=2), runner)
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = sb.cli_main(bench_args(self.model, json=True), run=run)
                self.assertEqual(code, 1)
                self.assertEqual(out.getvalue(), "")
                self.assertIn("No result was reported", err.getvalue())

    def test_bad_probe_or_warmup_is_refused(self):
        probe = sb.ChildResult(0, PROBE_JSONL.replace('"pp": 16', '"pp": 1'), RUNTIME_LOG, 0.34, time_metrics())
        for key, child in (("probe-r", probe), ("measure-r", self.edited(0, pp=1)),
                           ("measure-r", self.edited(0, t=float("nan")))):
            with self.subTest(key=key), self.assertRaises(sb.BenchError):
                run_with(smoke_options(self.model), default_runner(**{key: child}))

    def test_nonfinite_json_backstop(self):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            code = sb.cli_main(bench_args(self.model, json=True),
                               run=lambda *a, **k: {"value": float("nan")})
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")

    def test_runtime_settings_must_agree_across_rows_and_runs(self):
        changed = measure_ok(MEASURE_JSONL.replace('"n_threads": 8', '"n_threads": 2'))
        for child in (self.edited(n_threads=1), self.edited(n_gpu_layers=0),
                      self.edited(0, n_batch=32), changed):
            with self.assertRaises(sb.BenchError):
                run_with(smoke_options(self.model, repeat=2), default_runner(**{"measure-r2": child}))

    def test_conflicting_offload_lines_survive_with_both_counts(self):
        log = RUNTIME_LOG.replace("23/23", "12/23") + RUNTIME_LOG
        for key, child in (("probe-r2", probe_ok(log)), ("measure-r2", measure_ok(log=log))):
            record = run_with(smoke_options(self.model, repeat=2), default_runner(**{key: child}))
            self.assertEqual(placement(record), "conflicting")
            self.assertTrue(all(item["tg_within_proposed_threshold"] is None for item in record["repeat"]["spread"]))
            self.assertIn("12/23", sb.render_summary(record))
            self.assertIn("23/23", sb.render_summary(record))
        duplicate = default_runner(**{"measure-r": measure_ok(log=RUNTIME_LOG * 2)})
        self.assertEqual(placement(run_with(smoke_options(self.model), duplicate)), "confirmed_consistent")


class SingleRunLabelTests(_TempDirTest):
    def test_single_run_headline_is_labelled_mean_of_repetitions(self):
        record = run_with(smoke_options(self.model), default_runner())
        item = record["measurements"][0]
        self.assertEqual(item["central_basis"], "mean_of_within_run_repetitions")
        self.assertNotIn("tg_run_means_min", item)
        summary = sb.render_summary(record)
        self.assertIn("mean of 2 repetitions in one process", summary)
        self.assertNotIn("per-run means", summary)

    def test_single_measurement_has_no_standard_deviation(self):
        rows = MEASURE_JSONL.strip().splitlines()
        result = measure_ok("\n".join(rows[i] for i in (0, 1, 3)))
        record = run_with(smoke_options(self.model, repetitions=1), default_runner(**{"measure-r": result}))
        summary = sb.render_summary(record)
        self.assertIn("Sample standard deviation is unavailable", summary)
        self.assertNotIn("+/-", summary)
        for row in record["measurements"]:
            self.assertIsNone(row["pp_stddev"])
            self.assertIsNone(row["tg_stddev"])


if __name__ == "__main__":
    unittest.main()
