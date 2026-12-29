"""KV cache types of a managed server: requested, confirmed from the server's own log, and compared on their own.

Every report here is written by the lane's own code, against the stand-in server and a stand-in harness.
No model runs, so no score here says anything about a model or about a cache type.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from infergrade import agent_tasks
from infergrade import endpoint_compare
from infergrade import endpoint_performance as perf
from infergrade import experimental_jobs
from infergrade import index_components
from infergrade import paired_difference as paired
from infergrade import public_harness as lane
from infergrade import public_harness_compare as pair
from infergrade import public_harness_kv_cache as kv_cache
from infergrade import public_harness_load
from test_public_harness import FAKE_HARNESS, make_request
import own_python

REAL_LOG = Path(__file__).with_name("llama_server_b13368_kv_cache.txt")  # saved from llama-server b13368 loading LFM3-1.7B with its default cache
# Lines the real server could write after it has loaded. None of them is about what the run was started with.
LATER = (b"0.09.000.000 I sched_reserve: graph: nodes = 1038, splits = 5, input objects = 4, input tensors = 13\n",
         b"0.09.000.000 I llama_kv_cache: size =   96.00 MiB (  8192 cells,   6 layers,  1/1 seqs), K (f16):   48.00 MiB, V (f16):   48.00 MiB\n",
         b"0.09.000.000 I llama_context: flash_attn            = disabled\n",
         b"0.09.000.000 I llama_kv_cache: n_rot_k = 512, n_embd_head_k_all = 128\n")
LOADED = b"I srv  server_run_i: model loaded\n"
# Answers the same command line as EvalScope for MRCR: a whole conversation per item and a fraction as its score, read from scores.json beside it.
FAKE_MRCR = r'''#!%s
import json, sys, urllib.request
from pathlib import Path
arg = lambda n: sys.argv[sys.argv.index(n) + 1]
assert sys.argv[1:5] == ["-I", "-m", "evalscope.cli.cli", "eval"]
work, name = Path(arg("--work-dir")), arg("--datasets")
rows = [json.loads(l) for l in (Path(json.loads(arg("--dataset-args"))[name]["local_path"]) / "default_train.jsonl").read_text().splitlines()]
files = [work / kind / arg("--model-id") / (name + "_default.jsonl") for kind in ("predictions", "reviews")]
for f in files: f.parent.mkdir(parents=True, exist_ok=True)
settings = json.loads(arg("--generation-config")); extra = settings.pop("extra_body")
scores = json.loads(Path(sys.argv[0]).with_name("scores.json").read_text())
for i, row in enumerate(rows):
    asked = json.loads(row["prompt"])
    r = json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(
        arg("--api-url") + "/chat/completions", json.dumps(dict(model="m", messages=asked, **settings, **extra)).encode(), {"Content-Type": "application/json"})))
    c = r["choices"][0]; said = asked + [{"role": "assistant", "content": c["message"]["content"]}]
    out = {"usage": {"input_tokens": r["usage"]["prompt_tokens"], "output_tokens": r["usage"]["completion_tokens"]}, "time": 0.1, "error": None,
           "choices": [{"message": {"content": c["message"]["content"]}, "stop_reason": c["finish_reason"]}]}
    with files[0].open("a") as f: f.write(json.dumps({"index": i, "model_output": out, "metadata": row, "messages": said}) + "\n")
    with files[1].open("a") as f: f.write(json.dumps({"index": i, "messages": said, "sample_score": {"sample_metadata": row, "score": {
        "status": "success", "value": {"mrcr_score": scores[i]}}}}) + "\n")
'''


def with_cache(request, k, v, **server):
    return {**request, "server": {**request["server"], kv_cache.FIELD: {"k": k, "v": v}, **server}}


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.request = {
            "request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1",
            "model": {"label": "m", "path": "/m.gguf", "sha256": "0" * 64},
            "server": {"mode": "managed", "binary": "/s", "binary_sha256": "0" * 64, "context_tokens": 8192, "gpu_layers": 99},
            "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 60000, "wall_seconds": 3600, "request_timeout_seconds": 600}}

    def test_a_request_that_names_no_cache_types_is_started_and_identified_as_before(self):
        for allowed in (False, True):
            checked = lane.validate_request(self.request, cache_types=allowed)
            self.assertEqual(checked["server"], self.request["server"])
            self.assertEqual(lane.server_command(checked, 5000), [
                "/s", "-m", "/m.gguf", "--alias", "m", "--host", "127.0.0.1", "--port", "5000", "-c", "8192", "-np", "1", "-ngl", "99", "--fit", "off", "--jinja",
                "--reasoning-format", "deepseek", "--no-cache-prompt", "--cache-ram", "0", "--no-ui", "--verbosity", "4"])
        panel = lane.load_panel("ifbench-30-v1")
        identity = lane._identity(self.request, panel, {}, 5000)
        self.assertEqual(sorted(identity["server"]), ["beside_binary_sha256", "binary_sha256", "context_tokens", "gpu_layers", "mode"])
        # The server packets work this digest out from these two files alone.
        self.assertEqual(identity["runner"]["lane_sha256"], lane._digest([lane._sha256_file(Path(name)) for name in (lane.__file__, lane.inspect_log.__file__)]))
        named = lane._identity(with_cache(self.request, "f16", "f16"), panel, {}, 5000)
        self.assertNotEqual(named["runner"]["lane_sha256"], identity["runner"]["lane_sha256"], "the code that reads the cache is part of such a run")

    def test_k_and_v_are_named_separately_and_reach_the_command_line_with_flash_attention(self):
        request = lane.validate_request(with_cache(self.request, "q8_0", "q4_0"), cache_types=True)
        self.assertEqual(lane.server_command(request, 5000)[-6:], ["-ctk", "q8_0", "-ctv", "q4_0", "-fa", "on"])
        self.assertEqual(lane.server_command(request, 5000)[:-6], lane.server_command(self.request, 5000))
        panel = lane.load_panel("ifbench-30-v1")
        digests = {lane._digest(lane._identity(with_cache(self.request, k, v), panel, {}, 5000)) for k, v in (("f16", "f16"), ("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q8_0", "q4_0"), ("q4_0", "q8_0"))}
        self.assertEqual(len(digests | {lane._digest(lane._identity(self.request, panel, {}, 5000))}), 6, "every pair of types, and naming none, is a run of its own")
        for bad in ({"k": "q8_0"}, {"k": "q8_0", "v": "q8_0", "flash_attention": "off"}, {"k": "q5_1", "v": "q8_0"}, {"k": "Q8_0", "v": "q8_0"}, {"k": 8, "v": 8},
                    {"k": ["q8_0"], "v": "q8_0"}, {"k": "auto", "v": "auto"}, {}):
            with self.subTest(bad=bad), self.assertRaisesRegex(lane.HarnessError, "must name k and v"):
                lane.validate_request({**self.request, "server": {**self.request["server"], "kv_cache": bad}}, cache_types=True)
        with self.assertRaisesRegex(lane.HarnessError, "kv_cache must be dict"):
            lane.validate_request({**self.request, "server": {**self.request["server"], "kv_cache": "q8_0"}}, cache_types=True)
        attached = {**self.request, "model": {"label": "m"}, "server": {"mode": "attach", "url": "http://127.0.0.1:8000/v1", "model_name": "m", "kv_cache": {"k": "f16", "v": "f16"}}}
        with self.assertRaisesRegex(lane.HarnessError, "unknown fields: 'kv_cache'"):  # nothing could confirm them
            lane.validate_request(attached, cache_types=True)

    def test_callers_that_do_not_record_the_types_refuse_them(self):
        named = with_cache(self.request, "q8_0", "q8_0")
        with self.assertRaisesRegex(lane.HarnessError, "unknown fields: 'kv_cache'"):
            lane.validate_request(named)
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            base = make_request(work)
            tasks = {"request_version": agent_tasks.REQUEST_VERSION, "tasks": "sample_12", "trials": 1, "protocol": "paired_v1", "model": base["model"],
                     "server": dict(base["server"], context_tokens=32768),
                     "limits": {"turns_per_task": 2, "output_tokens_per_reply": 512, "total_output_tokens": 100000, "wall_seconds": 900, "time_multiplier": 1, "free_disk_gb": 5}}
            agent_tasks.validate_request(tasks)
            with self.assertRaisesRegex(lane.HarnessError, "unknown fields: 'kv_cache'"):
                agent_tasks.validate_request(with_cache(tasks, "q8_0", "q8_0"))
            setups = work / "setups.json"
            setups.write_text(json.dumps({"setups": {"small": {"model": base["model"], "server": base["server"]}}}))
            experimental_jobs.load_setups(setups)
            setups.write_text(json.dumps({"setups": {"small": {"model": base["model"], "server": with_cache(base, "q8_0", "q8_0")["server"]}}}))
            with self.assertRaisesRegex(lane.HarnessError, "unknown fields: 'kv_cache'"):  # so a Hub cannot queue such a run yet
                experimental_jobs.load_setups(setups)

    def test_the_speed_lane_takes_the_same_field(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = make_request(Path(temporary))
            request = {"request_version": perf.REQUEST_VERSION, "workload": "short-chat-30-v1", "model": base["model"], "server": base["server"],
                       "load": {"concurrency": [1, 2], "requests_per_level": 6}, "reply": {"max_tokens": 64, "thinking": False}, "limits": {"wall_seconds": 60, "request_timeout_seconds": 20}}
            self.assertNotIn("kv_cache", perf.validate_request(request)["server"])
            checked = perf.validate_request(with_cache(request, "q4_0", "q4_0"))
            self.assertEqual(lane.server_command(checked, 5000, 2)[-6:], ["-ctk", "q4_0", "-ctv", "q4_0", "-fa", "on"])
            with self.assertRaisesRegex(lane.HarnessError, "must name k and v"):
                perf.validate_request(with_cache(request, "q4_0", "q3_0"))


class GuideTests(unittest.TestCase):
    """docs/kv_cache_precision.md states sizes and limits. They are worked out here, not typed in."""

    def setUp(self):
        self.text = (Path(__file__).resolve().parents[3] / "docs/kv_cache_precision.md").read_text(encoding="utf-8")

    def test_the_memory_in_the_guide_follows_from_the_formula(self):
        self.assertIn("`q8_0` takes %.1f%% of\n`f16` and `q4_0` %.1f%%" % (100 * 8.5 / 16, 100 * 4.5 / 16), self.text)
        rows = {kind: sizes for kind, *sizes in re.findall(r"^\| `(\w+)` \| ([\d,.]+)(?: MiB)? \| ([\d,.]+)(?: MiB)? \| ([\d,.]+)(?: MiB)? \|", self.text, re.MULTILINE)}
        self.assertEqual(sorted(rows), ["f16", "q4_0", "q8_0"])
        for kind, sizes in rows.items():
            whole, window = (2 * kv_cache.megabytes(kind, cells, layers, 1024) for cells, layers in ((40960, 9), (1024, 27)))  # K and V
            self.assertEqual([float(size.replace(",", "")) for size in sizes], [round(whole, 1), round(window, 1), round(whole + window, 1)], kind)
        self.assertIn("| `q8_0` | 765.0 | 57.4 | 822.4 | %.1f MiB |" % (1548 - 822.375), self.text)
        self.assertIn("| `q4_0` | 405.0 | 30.4 | 435.4 | 1,112.6 MiB |", self.text)
        self.assertEqual(round(1548 - 435.375, 1), 1112.6)
        self.assertIn("36 such layers would take %s MiB at `f16`" % format(round(2 * kv_cache.megabytes("f16", 40960, 36, 1024)), ","), self.text)
        # The example record: each line of the log is rounded on its own, then added up.
        self.assertIn('"k_mib": %.2f, "v_mib": %.2f, "cells": [40960, 1024], "layers": [9, 27]' % ((round(kv_cache.megabytes("q4_0", 40960, 9, 1024), 2) + round(kv_cache.megabytes("q4_0", 1024, 27, 1024), 2),) * 2), self.text)

    def test_what_the_first_experiment_can_show_is_computed(self):
        alpha = 0.05 / 4  # four planned comparisons
        self.assertIn("--alpha %s" % alpha, self.text)
        open_loss = -paired.compare(0, 0, 24, 0.03, alpha)["interval"][0]
        self.assertIn("of up to %.1f points open" % (100 * open_loss), self.text)
        needed = next(lost for lost in range(1, 25) if paired.compare(0, lost, 24, 0.03, alpha)["verdict"] == "damage_beyond_margin")
        self.assertIn("%d lost and none gained\n  reads as damage, and %d does not" % (needed, needed - 1), self.text)
        self.assertIn("at least %d questions when none changes. At an error\n  rate of 0.05 it takes %d" % (paired.fewest_items(0.03, alpha), paired.fewest_items(0.03, 0.05)), self.text)
        self.assertEqual(round(paired.items_to_clear(0.10, 0.03), -1), 870)

        def twelve(change):
            return paired.compare_groups({str(n): [change + n / 1000] for n in range(12)}, 0.03, alpha)

        steady = paired.compare_groups({str(n): [0.001 if n % 2 else -0.001] for n in range(12)}, 0.03, alpha)
        self.assertIn("widened by about %d points either way" % round(100 * steady["interval"][1]), self.text)
        self.assertEqual([twelve(-drop)["verdict"] for drop in (0.6, 0.7)], ["unresolved", "damage_beyond_margin"])
        self.assertIn("only a mean drop of about\n  0.7 of the score's range reads as damage", self.text)
        self.assertEqual(twelve(0.15)["verdict"], "unresolved", "twelve better conversations still clear nothing")
        self.assertIn("only if the `f16` run's own mean is above about 0.7", self.text)
        panel = lane.load_panel("longbench-v2-docs-24-v1")
        self.assertIn("passes %d of %d" % (panel["same_letter_passes"], len(panel["item_ids"])), self.text)
        self.assertEqual((pair.MAX_CUT_OFF, lane.documents.MAX_UNREAD), (0.10, 0.10))
        self.assertIn("than 10% of the replies of either run are cut off or empty", self.text)
        self.assertIn("`k_mib` and `v_mib` at %s%% of the `f16` run's for `q8_0` and at\n  %s%% for `q4_0`" % (100 * 8.5 / 16, 100 * 4.5 / 16), self.text)


class LogTests(unittest.TestCase):
    """What the words of the real server's log settle, and what they leave open."""

    def setUp(self):
        self.real = REAL_LOG.read_bytes()

    def test_reads_the_real_servers_log_lines(self):
        found = kv_cache.read(self.real)
        self.assertEqual(found, {"k": "f16", "v": "f16", "flash_attention": None, "k_mib": 51.75, "v_mib": 51.75, "cells": [8192, 768], "layers": [6, 5],
                                 "rotation_k": 0, "rotation_v": 0, "graph_splits": "2"})
        # That model stores 512 values per token and layer on each side. Size follows from cells, layers and the bits of the type.
        self.assertEqual([kv_cache.megabytes("f16", cells, layers, 512) for cells, layers in zip(found["cells"], found["layers"])], [48.0, 3.75])
        self.assertEqual([kv_cache.megabytes(kind, 8192, 6, 512) for kind in ("f32", "q8_0", "q4_0")], [96.0, 25.5, 13.5])
        # That run named no cache types, so its server chose flash attention itself. Such a log never confirms a run that names them.
        asked = {"kv_cache": {"k": "f16", "v": "f16"}}
        self.assertIn("did not confirm flash attention", kv_cache.problem(asked, {"kv_cache": found}))
        self.assertIsNone(kv_cache.problem(asked, {"kv_cache": kv_cache.read(self.real.replace(b"= auto", b"= enabled"))}))

    def test_a_log_that_is_missing_mixed_or_about_something_else_settles_nothing(self):
        quantized = self.real.replace(b"K (f16)", b"K (q8_0)").replace(b"V (f16)", b"V (q4_0)")
        self.assertEqual([kv_cache.read(quantized)[side] for side in "kv"], ["q8_0", "q4_0"])
        one_cache = self.real.replace(b"K (f16):   48.00", b"K (q8_0):   25.50")
        self.assertEqual([kv_cache.read(one_cache)[side] for side in "kv"], [None, "f16"], "two caches of different types settle no type")
        without = b"\n".join(line for line in self.real.split(b"\n") if b"llama_kv_cache: size" not in line)
        self.assertEqual([kv_cache.read(without)[name] for name in ("k", "v", "k_mib", "cells")], [None, None, None, []])
        self.assertEqual(kv_cache.read(b"")["flash_attention"], None)
        # Another kind of memory, and the same words inside a longer name, are not the cache.
        other = b"0.00 I llama_memory_recurrent: size =    0.61 MiB (     1 cells,  24 layers,  1 seqs  0 rs_seq), R (f32):    0.61 MiB, S (f32):    0.00 MiB, P (f32):    0.00 MiB\n"
        self.assertEqual(kv_cache.read(other)["cells"], [])

    def test_flash_attention_is_confirmed_only_by_the_servers_own_words(self):
        def flash(asked, *probes):
            lines = [b"0.00 I llama_context: flash_attn            = " + asked] if asked else []
            lines += [b"0.00 I resolve_fused_ops: Flash Attention " + probe for probe in probes]  # while loading, as the real server writes them
            lines += [line for line in self.real.split(b"\n") if b"flash_attn" not in line and b"Flash Attention" not in line]
            return kv_cache.read(b"\n".join(lines))["flash_attention"]

        self.assertEqual(flash(b"enabled"), "enabled")
        self.assertEqual(flash(b"auto", b"enabled"), None, "the server chose it. A run that names cache types asks for it by name, and the log has to say so")
        self.assertEqual(flash(b"auto"), None)
        self.assertEqual(flash(b"auto", b"not supported, set to disabled"), "disabled")
        self.assertEqual(flash(b"auto", b"over K/V rows enabled"), None, "another feature")
        self.assertEqual(flash(b"disabled"), "disabled")
        self.assertEqual(flash(b"disabled", b"enabled"), "disabled")
        self.assertEqual(flash(b"enabled", b"not supported, set to disabled"), "disabled")
        self.assertEqual(flash(None, b"enabled"), None)

    def test_each_way_a_server_can_contradict_the_request_is_named(self):
        asked = {"kv_cache": {"k": "q8_0", "v": "q4_0"}}

        def problem(**changes):
            found = {**kv_cache.read(self.real.replace(b"= auto", b"= enabled").replace(b"K (f16)", b"K (q8_0)").replace(b"V (f16)", b"V (q4_0)")), **changes}
            return kv_cache.problem(asked, {"kv_cache": found})

        self.assertIsNone(problem())
        self.assertIn("used a f16 K cache and a q4_0 V cache, not the requested q8_0 and q4_0", problem(k="f16"))
        self.assertIn("used a q4_0 K cache and a q8_0 V cache", problem(k="q4_0", v="q8_0"))
        self.assertIn("does not show one type", problem(v=None))
        for state in ("disabled", None):
            self.assertIn("did not confirm flash attention", problem(flash_attention=state))
        self.assertIn("does not show one type", kv_cache.problem(asked, {}))

    def test_only_this_attempts_part_of_the_log_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            log, earlier = Path(temporary) / "server.log", self.real.replace(b"(f16)", b"(q8_0)")
            log.write_bytes(earlier + self.real)
            request = {"server": {"mode": "managed", "kv_cache": {"k": "q8_0", "v": "q8_0"}}}
            base = "http://127.0.0.1:%d/v1" % lane._free_port()  # nobody answers: only the log is read
            self.assertEqual(lane.observe_server(base, request, log, len(earlier))["kv_cache"]["k"], "f16")
            self.assertEqual(lane.observe_server(base, request, log)["kv_cache"]["k"], "q8_0", "read from the earlier attempt's start, only its own load counts")
            self.assertNotIn("kv_cache", lane.observe_server(base, {"server": {"mode": "managed"}}, log))


class LoadPartTests(unittest.TestCase):
    """Only what the server wrote while it loaded says what the run was started with."""

    def setUp(self):
        self.named = REAL_LOG.read_bytes().replace(b"= auto", b"= enabled")
        self.end = self.named.index(LOADED) + len(LOADED)
        self.record = kv_cache.read(self.named)

    def test_lines_after_the_servers_word_that_it_is_loaded_change_nothing(self):
        self.assertEqual((self.record["k"], self.record["flash_attention"], self.record["graph_splits"]), ("f16", "enabled", "2"))
        for later in LATER:
            with self.subTest(later=later):
                self.assertEqual(kv_cache.read(self.named + later), self.record)
                self.assertEqual(kv_cache.read(self.named[:self.end] + later + self.named[self.end:]), self.record)
                before = self.named.rindex(b"\n", 0, self.end - 1) + 1
                self.assertNotEqual(kv_cache.read(self.named[:before] + later + self.named[before:]), self.record, "the same line inside the load part is part of the record")

    def test_a_run_that_reads_before_that_word_is_written_gets_the_same_record(self):
        """The real server answers /health just before it writes the word, so a run can read the log without it."""
        early = self.named[:self.named.rindex(b"\n", 0, self.end - 1) + 1]
        self.assertNotIn(b"model loaded", early)
        self.assertEqual(kv_cache.read(early), self.record)
        # A build that never writes the word is read to the end of the attempt, as before.
        self.assertNotEqual(kv_cache.read(early + LATER[0]), self.record)


class SizeTests(unittest.TestCase):
    """llama-server prints each size from a 32-bit float with two decimals. An honest pair must never be refused for that."""

    @staticmethod
    def printed(size):
        single = struct.unpack("f", struct.pack("f", size))[0]  # (float)bytes
        return float("%.2f" % struct.unpack("f", struct.pack("f", single / 1048576.0))[0])

    def report(self, kind, values, caches=1):
        size = values * {"f16": 2, "q8_0": 34 / 32, "q4_0": 18 / 32}[kind]
        return {"items": [], "reported_server": {"kv_cache": {"k": kind, "v": kind, "k_mib": round(caches * self.printed(size), 2), "v_mib": round(caches * self.printed(size), 2),
                                                               "cells": [8] * caches, "layers": [1] * caches}}}

    def test_honest_pairs_of_any_size_pass_and_a_wrong_label_does_not(self):
        # Two honest pairs as the server would print them, 14.4 and 14.7 GiB a side at f16. The first allowance, for the two decimals alone, refused both.
        for kind, blocks, sizes in (("q4_0", 241311987, (14728.51, 4142.4)), ("q8_0", 246647439, (15054.17, 7997.52))):
            self.assertEqual((self.printed(32 * blocks * 2), self.printed(32 * blocks * {"q4_0": 18, "q8_0": 34}[kind] / 32)), sizes)
            self.assertIsNone(kv_cache.pair_problem(self.report("f16", 32 * blocks), self.report(kind, 32 * blocks), True), kind)
        # From 32 values to hundreds of GiB a side, in steps that land on every kind of rounding.
        blocks = [*range(1, 3000), *(10 ** 6 + 7919 * n for n in range(3000)), *(2 * 10 ** 8 + 104729 * n for n in range(3000)), *(3 * 10 ** 9 + 1299709 * n for n in range(3000))]
        for count in blocks:
            for kind in ("q8_0", "q4_0"):
                for caches in (1, 2):
                    self.assertIsNone(kv_cache.pair_problem(self.report("f16", 32 * count, caches), self.report(kind, 32 * count, caches), True), (count, kind, caches))
        # The allowance stays far below what a wrong label costs: a cache as large as another type's is refused at every size.
        for count in (1000, 10 ** 6, 241311987, 3 * 10 ** 9):
            for real, called in (("f16", "q4_0"), ("f16", "q8_0"), ("q8_0", "q4_0")):
                labelled = self.report(real, 32 * count)
                labelled["reported_server"]["kv_cache"].update(k=called, v=called)
                self.assertIn("do not follow their types", kv_cache.pair_problem(self.report("f16", 32 * count), labelled, True), (count, real, called))


class Lane:
    """Runs of the lane itself with the stand-in harness of test_public_harness.py, on a panel of four questions."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.home, self.started = self.work / "home", 0
        self.prepare()
        self.ready = {"package": "evalscope", "version": "x"}
        for name, value in (("harness_home", self.home), ("load_panel", self.panel), ("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(lane, "verify_prepared", side_effect=lambda *_: dict(self.ready))
        patcher.start()
        self.addCleanup(patcher.stop)

    def prepare(self):
        python = self.home / "venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_HARNESS % own_python.LINE)
        python.chmod(0o755)
        rows = [{"key": str(n), "prompt": "question %d" % n} for n in range(6)]
        data = self.home / "scorers/ifbench/data.jsonl"
        data.parent.mkdir(parents=True)
        data.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.panel = {"panel_id": "ifbench-30-v1", "benchmark": "ifbench", "harness": "evalscope", "dataset": {"file": "data.jsonl", "rows": 6}, "item_ids": ["1", "2", "3", "5"],
                      "rows_sha256": hashlib.sha256("".join(lane._canonical_row(rows[n]) for n in (1, 2, 3, 5)).encode()).hexdigest()}

    def request(self, k=None, v=None, model="model", **behavior):
        """One model file for every request, unless another is named. Switches of a build go into build.json beside the server."""
        request = make_request(self.work)
        if model != "model":
            path = self.work / (model + ".gguf")
            path.write_text(json.dumps({"size": 2}))
            request["model"] = {"label": model, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        build = self.work / "build.json"
        build.write_text(json.dumps(behavior)) if behavior else build.unlink(missing_ok=True)
        request["panel"] = self.panel["panel_id"]
        return with_cache(request, k, v or k) if k else request

    def run_lane(self, name, request, **options):
        while int(time.time()) == self.started:  # two runs that start in the same second are taken for copies of one
            time.sleep(0.05)
        self.started = int(time.time())
        return lane.run(request, self.work / name, self.work / "cache", poll_seconds=0.05, **options)

    def regrade(self, name):
        """The real `rescore`. Only the harness's own second pass is replaced, which the stand-in harness cannot make."""
        report = lane._load(self.work / name / "report.json")
        scores = [item["scores"] for item in report["items"]]
        with mock.patch.object(lane, "_regrade_evalscope", return_value=scores), \
                mock.patch.object(lane, "_authors_grades", return_value={metric: [score[metric] for score in scores] for metric in scores[0]}):
            return lane.rescore(self.work / name, self.work / "cache")

    def finished(self, name, *types, **options):
        report = self.run_lane(name, self.request(*types, **options))
        self.assertEqual(report["state"], "complete", report["attempts"])
        self.regrade(name)
        return self.work / name

    def edit(self, name, change, source=None):
        """A copy of a finished run with its report changed, and the regrade bound to the changed report as `rescore` would bind it."""
        folder = self.work / name
        folder.mkdir()
        report = lane._load(self.work / (source or "q4") / "report.json")
        change(report)
        again = lane._load(self.work / (source or "q4") / "rescore.json")
        (folder / "report.json").write_text(json.dumps(report))
        (folder / "rescore.json").write_text(json.dumps({**again, "report_sha256": lane._digest(report), "identity_sha256": report["identity_sha256"]}))
        return folder


class LaneTests(Lane, unittest.TestCase):
    def test_a_run_records_the_requested_types_beside_what_the_server_said(self):
        report = self.run_lane("out", self.request("q8_0", "q4_0"))
        self.assertEqual((report["state"], report["evidence_tier"]), ("complete", "managed_local_run"))
        effective = report["reported_server"]["kv_cache"]
        self.assertEqual(report["kv_cache"], {"requested": {"k": "q8_0", "v": "q4_0", "flash_attention": "on"}, "effective": effective})
        self.assertEqual({key: effective[key] for key in ("k", "v", "flash_attention", "cells", "layers", "rotation_k", "rotation_v")},
                         {"k": "q8_0", "v": "q4_0", "flash_attention": "enabled", "cells": [4096, 768], "layers": [6, 5], "rotation_k": 128, "rotation_v": 64})
        # 8.5 and 4.5 bits per value, where f16 has 16 and would take 24 MiB and 3.75 MiB a side.
        self.assertEqual((effective["k_mib"], effective["v_mib"]), (12.75 + 1.99, 6.75 + 1.05))
        self.assertEqual(report["identity"]["server"]["kv_cache"], {"k": "q8_0", "v": "q4_0"})
        self.assertEqual(report["requested_server"]["arguments"][-6:], ["-ctk", "q8_0", "-ctv", "q4_0", "-fa", "on"])
        self.assertEqual([attempt["server"]["kv_cache"] for attempt in report["attempts"]], [effective])
        self.assertEqual(sorted(set(report) - {"kv_cache"}), sorted(["attempts", "evidence_tier", "experimental", "identity", "identity_sha256", "items", "model_label", "native_logs", "observed",
                                                                    "publishable", "report_version", "reported_server", "requested_server", "state", "summary", "thinking"]))
        self.assertTrue(pair.check_parity(report, self.regrade("out")))
        # The same request with other types, or with none, is another run.
        others = [lane._identity(self.request(*types), self.panel, self.ready, report["identity"]["port"]) for types in (("q4_0", "q8_0"), ("f16",), ())]
        self.assertEqual(len({lane._digest(identity) for identity in (report["identity"], *others)}), 4)
        self.assertEqual(lane._digest(lane._identity(self.request("q8_0", "q4_0"), self.panel, self.ready, report["identity"]["port"])), report["identity_sha256"])

    def test_a_server_that_does_not_confirm_the_types_is_never_asked_a_question(self):
        cases = ((("q8_0",), {"kv_types": ["f16", "f16"]}, "used a f16 K cache and a f16 V cache, not the requested q8_0 and q8_0"),
                 (("q8_0", "q4_0"), {"kv_swapped": True}, "used a q4_0 K cache and a q8_0 V cache, not the requested q8_0 and q4_0"),
                 (("q8_0", "f16"), {"kv_types": ["q8_0", "q8_0"]}, "used a q8_0 K cache and a q8_0 V cache"),
                 (("q8_0",), {"kv_silent": True}, "does not show one type"),
                 (("q8_0",), {"kv_second": ["f16", "f16"]}, "does not show one type"),
                 (("q4_0",), {"flash": "disabled"}, "did not confirm flash attention"),
                 (("q4_0",), {"flash": "unsupported"}, "did not confirm flash attention"),
                 (("q4_0",), {"flash": "silent"}, "did not confirm flash attention"),
                 (("f16",), {"flash": "disabled"}, "did not confirm flash attention"))
        for number, (types, behavior, message) in enumerate(cases):
            with self.subTest(types=types, behavior=behavior):
                request, name = self.request(*types, **behavior), "refused-%d" % number
                with self.assertRaisesRegex(lane.HarnessError, message):
                    self.run_lane(name, request)
                self.assertFalse((self.work / name / "report.json").exists())
                record = lane._load(self.work / name / "run.json")
                self.assertTrue(record["attempts"][0]["outcome"].startswith("refused"), record["attempts"][0]["outcome"])
                self.assertNotIn("asked", record["attempts"][0])
                self.assertFalse(Path(request["model"]["path"] + ".requests").exists(), "the stand-in server writes down every question it gets")

    def test_a_resumed_run_cannot_change_its_types_and_each_attempt_has_to_confirm_them(self):
        (self.home / "venv/bin/fail").write_text("")
        first = self.run_lane("out", self.request("q8_0"))
        self.assertEqual((first["state"], first["attempts"][0]["outcome"]), ("incomplete", "harness_failed"))
        (self.home / "venv/bin/fail").unlink()
        for types in (("q4_0",), ("q8_0", "q4_0"), ("f16",)):
            with self.subTest(types=types), self.assertRaisesRegex(lane.HarnessError, "earlier run used a different server"):
                self.run_lane("out", self.request(*types), resume=True)
        with self.assertRaisesRegex(lane.HarnessError, "earlier run used a different .*server"):
            self.run_lane("out", self.request(), resume=True)
        # The same request, but this time the server falls back to f16.
        with self.assertRaisesRegex(lane.HarnessError, "used a f16 K cache"):
            self.run_lane("out", self.request("q8_0", kv_types=["f16", "f16"]), resume=True)
        self.assertEqual(lane._load(self.work / "out/run.json")["state"], "incomplete")
        second = self.run_lane("out", self.request("q8_0"), resume=True)
        self.assertEqual((second["state"], [bool(attempt.get("asked")) for attempt in second["attempts"]]), ("complete", [True, False, True]))
        self.assertTrue(self.regrade("out")["harness_regrade_identical"], "the refused attempt's part of the log is not held against the two that asked")
        self.assertEqual([attempt["server"]["kv_cache"]["k"] for attempt in second["attempts"]], ["q8_0", "f16", "q8_0"])

    def test_regrading_reads_the_saved_server_log_again(self):
        self.finished("q4", "q4_0")
        log = self.work / "q4/private/server.log"
        honest = log.read_bytes()
        log.write_bytes(honest.replace(b"K (q4_0)", b"K (f16)"))
        with self.assertRaisesRegex(lane.HarnessError, "saved server log says about the cache"):
            self.regrade("q4")
        log.write_bytes(honest)

        def changed(change):
            report = lane._load(self.work / "q4/report.json")
            change(report)
            (self.work / "q4/report.json").write_text(json.dumps(report))
            try:
                with self.assertRaises(lane.HarnessError) as refused:
                    self.regrade("q4")
            finally:
                (self.work / "q4/report.json").write_text(json.dumps(original))
            return str(refused.exception)

        original = lane._load(self.work / "q4/report.json")
        self.assertIn("did not confirm the same cache", changed(lambda report: report["attempts"][0]["server"]["kv_cache"].update(k_mib=1.0)))
        self.assertIn("disagrees with its settings", changed(lambda report: report["kv_cache"]["effective"].update(k="f16")))
        self.assertIn("where each attempt begins", changed(lambda report: report["attempts"][0].pop("server_log_start")))
        self.assertTrue(self.regrade("q4")["harness_regrade_identical"])

    def test_lines_written_after_loading_do_not_undo_a_finished_run(self):
        self.finished("q4", "q4_0")
        log = self.work / "q4/private/server.log"
        honest = log.read_bytes()
        end = honest.index(LOADED) + len(LOADED)
        for later in LATER:
            with self.subTest(later=later):
                log.write_bytes(honest + later)
                self.assertTrue(self.regrade("q4")["harness_regrade_identical"])
                log.write_bytes(honest[:end] + later + honest[end:])  # right after loading, before the first question
                self.assertTrue(self.regrade("q4")["harness_regrade_identical"])
                before = honest.rindex(b"\n", 0, end - 1) + 1
                log.write_bytes(honest[:before] + later + honest[before:])
                with self.assertRaisesRegex(lane.HarnessError, "saved server log says about the cache"):
                    self.regrade("q4")
        log.write_bytes(honest)
        self.assertTrue(pair.load(self.work / "q4"))

    def test_a_resume_on_a_server_with_another_cache_record_is_refused_before_any_question(self):
        """Once it finished as complete, and only the regrade then said that the attempts did not agree."""
        (self.home / "venv/bin/fail").write_text("")
        request = self.request("q8_0")
        self.assertEqual(self.run_lane("out", request)["attempts"][0]["outcome"], "harness_failed")
        (self.home / "venv/bin/fail").unlink()
        asked = Path(request["model"]["path"] + ".requests").read_bytes()
        for behavior, changed in (({"splits": 7}, "graph_splits"), ({"splits": "2 / 3"}, "graph_splits")):
            with self.subTest(behavior=behavior), self.assertRaisesRegex(lane.HarnessError, r"KV cache record changed since the earlier attempt \(%s\); resume on a server that logs the same" % changed):
                self.run_lane("out", self.request("q8_0", **behavior), resume=True)
            record = lane._load(self.work / "out/run.json")
            self.assertEqual((record["state"], record["attempts"][-1]["outcome"][:7], "asked" in record["attempts"][-1]), ("incomplete", "refused", False))
            self.assertEqual(Path(request["model"]["path"] + ".requests").read_bytes(), asked, "no question reached the other server")
        second = self.run_lane("out", self.request("q8_0"), resume=True)  # the refused attempts asked nothing, so the folder is not lost
        self.assertEqual((second["state"], [bool(attempt.get("asked")) for attempt in second["attempts"]]), ("complete", [True, False, False, True]))
        self.assertTrue(self.regrade("out")["harness_regrade_identical"])

    def test_the_log_of_a_run_that_named_no_types_cannot_confirm_a_report_rewritten_to_name_them(self):
        """A server started without cache types logs f16 and chooses flash attention itself. That is not the run a named report claims."""
        self.assertEqual(self.run_lane("plain", self.request(logs_cache=True))["state"], "complete")
        self.assertTrue(self.regrade("plain")["harness_regrade_identical"])
        report = lane._load(self.work / "plain/report.json")
        self.assertNotIn("kv_cache", report)
        logged = (self.work / "plain/private/server.log").read_bytes()
        self.assertIn(b"flash_attn            = auto", logged)
        self.assertIn(b"Flash Attention enabled", logged)
        claimed = {**kv_cache.read(logged), "flash_attention": "enabled"}
        self.assertEqual((claimed["k"], claimed["v"]), ("f16", "f16"))
        report["identity"]["server"]["kv_cache"] = {"k": "f16", "v": "f16"}
        report["identity_sha256"] = lane._digest(report["identity"])
        report["requested_server"]["arguments"] += ["-ctk", "f16", "-ctv", "f16", "-fa", "on"]
        report["reported_server"]["kv_cache"] = claimed
        for attempt in report["attempts"]:
            attempt["server"]["kv_cache"], attempt["server_log_start"] = claimed, 0
        report["kv_cache"] = kv_cache.section(report["identity"]["server"], report["reported_server"])
        self.assertIsNone(kv_cache.recorded_problem(report), "the rewritten report agrees with itself")
        (self.work / "plain/report.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(lane.HarnessError, "saved server log says about the cache"):
            self.regrade("plain")

    def test_the_index_refuses_runs_that_name_cache_types_and_the_curve_check_shows_them(self):
        named, plain = self.finished("store/named", "f16"), self.finished("store/plain")
        sha = lane._load(plain / "report.json")["identity"]["model"]["sha256"]
        setups = index_components.check_setups([{"setup": "ash", "family": "Ash", "checkpoint": "Ash-4B", "quant": "Q4", "strong": False, "gpus": 1, "model_sha256": sha}])
        runs, refused = index_components.read_runs(self.work / "store", setups)
        self.assertEqual([run.folder for run in runs], ["plain"])
        self.assertEqual([(entry["run"], entry["because"]) for entry in refused],
                         [("named", "the index has no rules for runs that name KV cache types; keep such runs in another folder")])
        pair.load(named)  # a sound run of the benchmark lane. Only the index has no rules for it
        # The curve check takes two runs of one setup, so both name the same types. It has to say which.
        request = self.request("f16")
        self.run_lane("store/shorter", {**request, "limits": {**request["limits"], "output_tokens_per_item": 128}})
        self.regrade("store/shorter")
        found = pair.check_curve(named, self.work / "store/shorter")
        self.assertEqual(found["kv_cache"], {name: lane._load(folder / "report.json")["kv_cache"] for name, folder in (("longer", named), ("shorter", self.work / "store/shorter"))})
        self.assertEqual(found["kv_cache"]["longer"]["requested"], {"k": "f16", "v": "f16", "flash_attention": "on"})
        request = self.request()
        self.run_lane("store/plain-shorter", {**request, "limits": {**request["limits"], "output_tokens_per_item": 128}})
        self.regrade("store/plain-shorter")
        self.assertNotIn("kv_cache", pair.check_curve(plain, self.work / "store/plain-shorter"), "checks of runs that name no types keep their exact fields")

    def test_only_the_cache_types_may_differ_and_the_output_says_so(self):
        full, small = self.finished("f16", "f16"), self.finished("q4", "q4_0")
        found = pair.run(full, small, 0.03, 0.05)
        self.assertEqual((found["differs_in"], found["same_model_file"]), ("kv_cache", True))
        self.assertEqual([found["kv_cache"][side]["requested"] for side in ("comparator", "candidate")],
                         [{"k": "f16", "v": "f16", "flash_attention": "on"}, {"k": "q4_0", "v": "q4_0", "flash_attention": "on"}])
        self.assertEqual([found["kv_cache"][side]["effective"]["k_mib"] for side in ("comparator", "candidate")], [27.75, 7.8])
        self.assertIn(pair.CACHE_NOTE, found["notes"])
        self.assertEqual(found["metrics"]["prompt_level_loose"]["items"], 4)
        # A caller that judges model files or builds gets the old refusal, whatever the runs name.
        reports = [pair.load(folder) for folder in (full, small)]
        with self.assertRaisesRegex(lane.HarnessError, "also differ in: server"):
            pair.compare([reports[0]], [reports[1]], 0.03)
        self.assertEqual(pair.unfair(*reports), "the runs also differ in: server")
        # A repeat has to be of one side's own types.
        middle = self.finished("q8", "q8_0")
        with self.assertRaisesRegex(lane.HarnessError, "repeat is not the same setup"):
            pair.run(full, small, 0.03, 0.05, middle)
        self.assertEqual(pair.run(full, small, 0.03, 0.05, self.finished("q4-again", "q4_0"))["repeat"]["repeats"], "candidate")
        same = pair.run(small, self.work / "q4-again", 0.03, 0.05)  # one file, one pair of types: nothing was changed
        self.assertEqual((same["differs_in"], same["same_model_file"], pair.CACHE_NOTE in same["notes"]), (None, True, False))
        self.assertEqual(same["kv_cache"]["candidate"]["requested"], {"k": "q4_0", "v": "q4_0", "flash_attention": "on"})

        plain = self.finished("plain")
        self.assertNotIn("kv_cache", lane._load(plain / "report.json"))
        for first, second in ((plain, small), (small, plain)):
            with self.assertRaisesRegex(lane.HarnessError, "only one of them names its KV cache types"):
                pair.run(first, second, 0.03, 0.05)
        other_file = self.finished("other-file-f16", "f16", model="other")
        with self.assertRaisesRegex(lane.HarnessError, "differ in the model file and in the KV cache types"):
            pair.run(other_file, small, 0.03, 0.05)
        same_types = pair.run(full, other_file, 0.03, 0.05)  # two model files with one cache type: the comparison this lane always made
        self.assertEqual((same_types["differs_in"], same_types["same_model_file"]), ("model_file", False))
        self.assertNotIn(pair.CACHE_NOTE, same_types["notes"])
        ordinary = pair.run(plain, self.finished("other-file-plain", model="other"), 0.03, 0.05)
        self.assertFalse({"differs_in", "kv_cache"} & set(ordinary), "comparisons of runs that name no types keep their exact fields")

    def test_a_pair_that_differs_in_more_than_the_types_is_refused(self):
        self.finished("f16", "f16")
        self.finished("q4", "q4_0")

        def refused(message, name, request):
            self.assertEqual(self.run_lane(name, request)["state"], "complete")
            self.regrade(name)
            with self.subTest(name=name), self.assertRaisesRegex(lane.HarnessError, message):
                pair.run(self.work / "f16", self.work / name, 0.03, 0.05)

        request = self.request("q4_0")
        refused("also differ in: server", "context", with_cache(request, "q4_0", "q4_0", context_tokens=8192))
        refused("also differ in: generation, limits", "limit", {**request, "limits": {**request["limits"], "output_tokens_per_item": 128}})
        refused("also differ in: server", "layers", with_cache(request, "q4_0", "q4_0", gpu_layers=5))
        # Reports that were changed after the run. Each is checked on its own before any pair is looked at.
        def effective(report, **changes):
            for found in (report["reported_server"]["kv_cache"], report["kv_cache"]["effective"], *(attempt["server"]["kv_cache"] for attempt in report["attempts"])):
                found.update(changes)

        for message, change in (
                ("used a f16 K cache and a q4_0 V cache, not the requested q4_0 and q4_0", lambda report: effective(report, k="f16")),
                ("did not confirm flash attention", lambda report: effective(report, flash_attention="disabled")),
                ("does not show one type", lambda report: effective(report, v=None)),
                ("disagrees with its settings", lambda report: report["kv_cache"]["requested"].update(k="f16")),
                ("disagrees with its settings", lambda report: report.pop("kv_cache")),
                ("does not record what the server said", lambda report: report["reported_server"].pop("kv_cache")),
                ("does not record what the server said", lambda report: effective(report, cells=[])),
                ("did not confirm the same cache", lambda report: report["attempts"][0]["server"].pop("kv_cache")),
                ("does not record how the server was started", lambda report: report.update(requested_server=None)),
                ("launch disagrees", lambda report: report["requested_server"]["arguments"].__setitem__(-5, "f16")),
                ("sizes of the servers' K caches do not follow their types", lambda report: effective(report, k_mib=25.88)),
                ("sizes of the servers' V caches do not follow their types", lambda report: effective(report, v_mib=7.4)),
                ("differ in cells or layers", lambda report: effective(report, cells=[8192, 768]))):
            with self.subTest(message=message):
                folder = self.edit("edited", change)
                with self.assertRaisesRegex(lane.HarnessError, message):
                    pair.run(self.work / "f16", folder, 0.03, 0.05)
                for path in folder.iterdir():
                    path.unlink()
                folder.rmdir()

        def unrequested(report):
            report["identity"]["server"].pop("kv_cache")
            report["identity_sha256"] = lane._digest(report["identity"])

        with self.assertRaisesRegex(lane.HarnessError, "reports cache types that it did not request"):
            pair.load(self.edit("unrequested", unrequested, source="f16"))
        # The same questions have to reach both servers at the same length.
        first, second = (pair.load(self.work / name) for name in ("f16", "q4"))
        self.assertIsNone(kv_cache.pair_problem(first, second, True))
        longer = copy.deepcopy(second)
        longer["items"][2]["input_tokens"] += 1
        self.assertEqual(kv_cache.pair_problem(first, longer, True), "a question reached the two servers at different lengths")
        self.assertIsNone(kv_cache.pair_problem(first, longer, False), "a conversation's later prompts hold the model's own earlier replies")

    def test_the_server_packets_strict_reader_refuses_a_run_that_names_cache_types(self):
        from test_server_packet_a import packet, panel_regrade
        request = self.request("f16", build="b13368-x", tokens=40)
        request["server"].update(context_tokens=8192, gpu_layers=0)
        request["limits"] = packet.panel_limits("cpu")
        self.ready["lock_sha256"] = lane.load_pins()["harnesses"]["evalscope"]["lock_sha256"]

        def verdict(report):
            with mock.patch.dict(packet.MODEL, label=request["model"]["label"], sha256=request["model"]["sha256"]):
                return packet.stage_problem("panel", {"report": report, "regrade": panel_regrade(report)}, "cpu", request["server"]["binary_sha256"])

        named = self.run_lane("named", request)
        self.assertEqual((named["state"], set(named) - packet.PANEL_FIELDS), ("complete", {"kv_cache"}))
        self.assertIsNotNone(verdict(named))
        request["server"].pop("kv_cache")
        self.assertIsNone(verdict(self.run_lane("plain", request)), "the same run without the field is what the packet takes")


class LoadCheckTests(unittest.TestCase):
    """The load check takes two runs of one setup at different loads. Runs that name cache types have to show them.

    These reports are the load check's own hand-built ones, with a cache record read from the real server's log.
    """

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def run_at(self, name, concurrency, types=None):
        import test_public_harness_compare as finished
        import test_public_harness_documents as loads
        made = type("Made", (), {"work": self.work, "made": finished.CompareTests.made, "seal": finished.CompareTests.seal, "run_at": loads.LoadCheckTests.run_at})()
        if not types:
            return made.run_at(name, concurrency)
        server = {"mode": "managed", "context_tokens": 32768, "gpu_layers": 9, "kv_cache": {"k": types, "v": types}}
        seen = {"kv_cache": kv_cache.read(REAL_LOG.read_bytes().replace(b"= auto", b"= enabled").replace(b"(f16)", b"(%s)" % types.encode()))}
        launch = lane.server_command({"model": {"label": "a", "path": "<model>"}, "server": {**server, "binary": "<llama-server>"}}, ord("a"), concurrency)
        return made.run_at(name, concurrency, identity={"server": server}, server=seen, kv_cache=kv_cache.section(server, seen), requested_server={"arguments": launch}, model_label="a")

    def test_the_load_check_shows_the_cache_types_of_both_runs(self):
        found = public_harness_load.run(self.run_at("alone", 1, "q8_0"), self.run_at("loaded", 4, "q8_0"), 0.1, 0.05)
        self.assertEqual(found["result"], "no_loss_beyond_margin")
        self.assertEqual([found["kv_cache"][side]["requested"] for side in ("alone", "loaded")], [{"k": "q8_0", "v": "q8_0", "flash_attention": "on"}] * 2)
        self.assertEqual(found["kv_cache"]["loaded"]["effective"]["k"], "q8_0")
        self.assertNotIn("kv_cache", public_harness_load.run(self.run_at("plain-alone", 1), self.run_at("plain-loaded", 4), 0.1, 0.05))
        with self.assertRaisesRegex(lane.HarnessError, "also differ in: server"):
            public_harness_load.run(self.run_at("alone-f16", 1, "f16"), self.work / "loaded", 0.1, 0.05)


class ContinuousTests(Lane, unittest.TestCase):
    """MRCR's score is a fraction. A comparison of cache types has to keep it one."""

    def prepare(self):
        python = self.home / "venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_MRCR % own_python.LINE)
        python.chmod(0o755)
        rows = [{"random_string_to_prepend": "mark%d" % n, "prompt": json.dumps([{"role": "user", "content": "write a poem about tapirs %d" % n}, {"role": "assistant", "content": "poem %d" % n},
                                                                                {"role": "user", "content": "Prepend mark%d to the 1st poem about tapirs" % n}])} for n in range(12)]
        data = self.home / "scorers/openai_mrcr/data.jsonl"
        data.parent.mkdir(parents=True)
        data.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.panel = {"panel_id": "mrcr-2needle-12-v1", "benchmark": "openai_mrcr", "harness": "evalscope", "dataset": {"file": "data.jsonl", "rows": 12},
                      "item_ids": [row["random_string_to_prepend"] for row in rows], "rows_sha256": hashlib.sha256("".join(map(lane._canonical_row, rows)).encode()).hexdigest()}

    def scored(self, name, scores, *types):
        (self.home / "venv/bin/scores.json").write_text(json.dumps(scores))
        return self.finished(name, *types)

    def test_mrcr_stays_a_fraction_and_twelve_conversations_cannot_clear_a_cache_type(self):
        full = self.scored("f16", [0.5 + n / 100 for n in range(12)], "f16")
        better = self.scored("q4", [0.6 + n / 50 for n in range(12)], "q4_0")  # higher in every conversation
        found = pair.run(full, better, 0.03, 0.05)
        answer = found["metrics"]["mrcr_score"]
        self.assertEqual((found["differs_in"], found["panel_id"], answer["groups"], answer["answers"], "passed" in answer), ("kv_cache", "mrcr-2needle-12-v1", 12, None, False))
        self.assertAlmostEqual(answer["mean"]["candidate"] - answer["mean"]["comparator"], answer["difference"])
        # Counted as pass or fail, twelve of twelve unchanged or better would read as no damage. As fractions of twelve conversations it cannot.
        self.assertEqual((answer["verdict"], "gains" in answer, answer["outcome"] in ("unresolved", "improvement_detected")), ("unresolved", False, True))
        self.assertLess(answer["interval"][0], -0.03, "a kind of conversation that is not among these twelve could still collapse")
        collapsed = pair.run(full, self.scored("q4-collapsed", [0.0] * 12, "q4_0"), 0.03, 0.05)["metrics"]["mrcr_score"]
        self.assertEqual((collapsed["verdict"], collapsed["change_detected"]), ("damage_beyond_margin", "loss"))


class SpeedLaneTests(unittest.TestCase):
    """The speed lane starts and checks its server with the benchmark lane's own functions, so it takes the same field."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        rows = [{"key": "1", "prompt": "question 1"}]
        data = self.work / "home/scorers/ifbench/data.jsonl"
        data.parent.mkdir(parents=True)
        data.write_text(json.dumps(rows[0]) + "\n")
        panel = {"panel_id": "ifbench-30-v1", "benchmark": "ifbench", "harness": "evalscope", "dataset": {"file": "data.jsonl", "rows": 1}, "item_ids": ["1"],
                 "rows_sha256": hashlib.sha256(lane._canonical_row(rows[0]).encode()).hexdigest()}
        for name, value in (("harness_home", self.work / "home"), ("load_panel", panel), ("readiness_problem", None), ("competing_benchmark", False), ("verify_prepared", {})):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, k, v, **behavior):
        base = make_request(self.work, **behavior)
        return with_cache({"request_version": perf.REQUEST_VERSION, "workload": "short-chat-30-v1", "model": base["model"], "server": base["server"],
                           "load": {"concurrency": [1, 2], "requests_per_level": 6}, "reply": {"max_tokens": 64, "thinking": False},
                           "limits": {"wall_seconds": 60, "request_timeout_seconds": 20}}, k, v)

    def test_a_speed_run_never_starts_its_load_on_a_server_that_does_not_confirm_the_types(self):
        for number, (types, behavior, message) in enumerate(((("q8_0", "q8_0"), {"kv_types": ["f16", "f16"]}, "used a f16 K cache and a f16 V cache"),
                                                              (("q8_0", "q4_0"), {"kv_swapped": True}, "used a q4_0 K cache and a q8_0 V cache"),
                                                              (("q4_0", "q4_0"), {"kv_silent": True}, "does not show one type"),
                                                              (("q4_0", "q4_0"), {"flash": "disabled"}, "did not confirm flash attention"))):
            with self.subTest(behavior=behavior), self.assertRaisesRegex(lane.HarnessError, message):
                perf.run(self.request(*types, **behavior), self.work / ("out-%d" % number), self.work / "cache")
            self.assertFalse((self.work / ("out-%d" % number) / "private/load-1").exists())
        self.assertNotIn(str(self.work), subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout)

    def test_a_speed_report_names_the_code_that_read_the_cache(self):
        request = self.request("f16", "f16")
        plain = perf.validate_request({**request, "server": {name: value for name, value in request["server"].items() if name != "kv_cache"}})
        self.assertEqual(sorted(perf.runner_identity(plain)), ["card_readings_sha256", "performance_sha256", "version"])
        named = perf.runner_identity(perf.validate_request(request))
        self.assertEqual(named, {**perf.runner_identity(plain), "kv_cache_sha256": lane._sha256_file(Path(kv_cache.__file__))})

    def observed(self, k, v, slots=2, **behavior):
        """Start the stand-in as the speed lane does, and return what its checks see."""
        request = perf.validate_request(self.request(k, v, **behavior))
        port, log = lane._free_port(), self.work / ("server-%s-%s.log" % (k, v))
        with lane._Stop() as stop, lane.leashed(lane.server_command(request, port, slots), lane._base_env({"HOME": str(self.work)}), log, self.work) as process:
            lane._wait_ready("http://127.0.0.1:%d/health" % port, process, stop, time.monotonic() + 60, lambda: None)
            seen = lane.observe_server("http://127.0.0.1:%d/v1" % port, request, log)
        self.assertIsNone(lane.setting_problem(request, seen, slots))
        return request, seen

    def report(self, k, v, start):
        """The speed comparison's own finished report, with the cache types as requested and as a real start of the stand-in logged them.

        A whole speed report needs the real client, which the opt-in tests of test_endpoint_performance.py run.
        """
        from test_endpoint_compare import report, rows
        request, seen = self.observed(k, v)
        made = report(rows(start=start))
        made["request"]["server"]["kv_cache"] = request["server"]["kv_cache"]
        made["reported_server"]["kv_cache"] = seen["kv_cache"]
        return made

    def test_two_speed_runs_with_other_types_are_never_called_controlled_and_show_each_cache(self):
        full, small = self.report("f16", "f16", 1), self.report("q4_0", "q4_0", 10 ** 12)
        self.assertEqual((full["reported_server"]["kv_cache"]["k_mib"], small["reported_server"]["kv_cache"]["k_mib"]), (55.5, 15.61), "two slots, so twice the bytes of one")
        found = endpoint_compare.compare(full, small)
        self.assertEqual(found["label"], "practical_deployment")
        self.assertIn("these settings differ or exist on one side only: kv_cache", found["not_controlled_because"])
        self.assertIn("the servers reported different KV cache types or flash attention", found["not_controlled_because"])
        self.assertEqual([found["sides"][side]["kv_cache"]["effective"]["v"] for side in ("first", "second")], ["f16", "q4_0"])
        again = self.report("q4_0", "q4_0", 10 ** 13)
        self.assertEqual(endpoint_compare.label(small, again)["label"], "controlled")
        plain = copy.deepcopy(full)
        plain["request"]["server"].pop("kv_cache")
        plain["reported_server"].pop("kv_cache")
        self.assertIn("these settings differ or exist on one side only: kv_cache", endpoint_compare.compare(plain, small)["not_controlled_because"])
        self.assertNotIn("kv_cache", endpoint_compare.compare(plain, small)["sides"]["first"])
        for message, change in (("used a f16 K cache", lambda report: report["reported_server"]["kv_cache"].update(k="f16")),
                                ("does not record its requested KV cache types", lambda report: report["reported_server"].pop("kv_cache")),
                                ("did not confirm flash attention", lambda report: report["reported_server"]["kv_cache"].update(flash_attention=None)),
                                ("reports KV cache types that it did not request", lambda report: report["request"]["server"].pop("kv_cache"))):
            edited = copy.deepcopy(small)
            change(edited)
            with self.subTest(message=message), self.assertRaisesRegex(lane.HarnessError, message):
                endpoint_compare.compare(full, edited)


if __name__ == "__main__":
    unittest.main()
