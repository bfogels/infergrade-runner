"""Escalating reply limits and scoring versions in the public benchmark lane, with a stand-in server and a stand-in harness.

The stand-in model's replies depend on the limit as a model's do ("needs" in fake_llama_server.py): a reply ends once it has
room, and is cut off in its thinking until then. No real model, harness or network is used.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import capability_index as index
from infergrade import cli
from infergrade import public_harness as lane
from infergrade import public_harness_compare as compare
from infergrade import public_harness_escalate as escalate
from infergrade import public_harness_scoring as scoring
from test_public_harness import FAKE_HARNESS, make_request
import own_python

# The stand-in harness of the lane's own tests, which keeps the model's thinking as the real harnesses do.
HIDDEN = '"reasoning": "hidden"'
HARNESS = FAKE_HARNESS.replace(HIDDEN, '"reasoning": m["reasoning_content"]')
# Question 1 ends within the first limit, 2 within the second, 3 within the third, and 5 never ends.
NEEDS = [["question 1", 100], ["question 2", 300], ["question 3", 600], ["question 5", None]]
METRICS = lane.METRICS["ifbench"]


def saved_grades(_home, private, _scratch, _panel, _label, _identity):
    """In place of the harness's regrade: the grades that the run itself gave, read from the rung's own report."""
    return [item["scores"] or {} for item in lane._load(private.parent / "report.json")["items"]]


def saved_authors_grades(_home, private, _scratch, _panel, _label):
    return {name: [(item["scores"] or {name: 0.0})[name] for item in lane._load(private.parent / "report.json")["items"]] for name in METRICS}


class Lane(unittest.TestCase):
    def setUp(self):
        self.assertEqual(FAKE_HARNESS.count(HIDDEN), 1)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.home, self.out = self.work / "home", self.work / "out"
        python = self.home / "venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(HARNESS % own_python.LINE)
        python.chmod(0o755)
        self.rows = [{"key": str(n), "prompt": "question %d" % n} for n in range(6)]
        data = self.home / "scorers/ifbench/data.jsonl"
        data.parent.mkdir(parents=True)
        data.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.panel = {"panel_id": "ifbench-30-v1", "benchmark": "ifbench", "harness": "evalscope", "dataset": {"file": "data.jsonl", "rows": 6},
                      "item_ids": ["1", "2", "3", "5"],
                      "rows_sha256": hashlib.sha256("".join(lane._canonical_row(self.rows[n]) for n in (1, 2, 3, 5)).encode()).hexdigest()}
        self.ready = {"package": "evalscope", "version": "x"}
        for name, value in (("harness_home", self.home), ("load_panel", self.panel), ("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(lane, "verify_prepared", side_effect=lambda *_: dict(self.ready))
        patcher.start()
        self.addCleanup(patcher.stop)

    def request(self, ceiling=1024, needs=NEEDS, **behavior):
        return {**make_request(self.work, needs=needs, **behavior), "escalation": {"ceiling_tokens": ceiling}}

    def run_lane(self, request, **options):
        return lane.run(request, self.out, self.work / "cache", poll_seconds=0.05, **options)

    def rescore(self):
        with mock.patch.object(lane, "_regrade_evalscope", side_effect=saved_grades), mock.patch.object(lane, "_authors_grades", side_effect=saved_authors_grades):
            return lane.rescore(self.out, self.work / "cache")

    def rung(self, limit, name="report.json"):
        return lane._load(self.out / "rungs" / str(limit) / name)


def index_asked(folder):
    return [attempt for path in folder.glob("**/run.json") for attempt in lane._load(path)["attempts"] if attempt.get("asked")]


class RequestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.request = make_request(Path(temporary.name))

    def test_a_request_names_the_ceiling_and_may_name_the_factor(self):
        checked = lane.validate_request({**self.request, "escalation": {"ceiling_tokens": 1024}})
        self.assertEqual(checked["escalation"], {"ceiling_tokens": 1024, "factor": 2}, "the default factor is spelled out, so both ways to ask for it are one run")
        self.assertEqual(lane.validate_request({**self.request, "escalation": {"ceiling_tokens": 1024, "factor": 4}})["escalation"]["factor"], 4)
        self.assertNotIn("escalation", lane.validate_request(self.request))
        for asked, words in (({"ceiling_tokens": 256}, "more than limits.output_tokens_per_item"), ({"ceiling_tokens": 65537}, "at most 65536"),
                             ({"ceiling_tokens": 1024, "factor": 1}, "between 2 and 8"), ({"ceiling_tokens": 1024, "factor": 9}, "between 2 and 8"),
                             ({"ceiling_tokens": 1024, "factor": 2.0}, "must be int"), ({}, "is missing: ceiling_tokens"),
                             ({"ceiling_tokens": 1024, "first_tokens": 128}, "unknown fields")):
            with self.subTest(asked=asked), self.assertRaisesRegex(lane.HarnessError, words):
                lane.validate_request({**self.request, "escalation": asked})
        with self.assertRaisesRegex(lane.HarnessError, "prompt_cache takes no escalation"):
            lane.validate_request({**self.request, "prompt_cache": False, "escalation": {"ceiling_tokens": 1024}})
        large = {**self.request, "server": {**self.request["server"], "context_tokens": 1_048_000}}
        with self.assertRaisesRegex(lane.HarnessError, "context for escalation.ceiling_tokens would be out of range"):
            lane.validate_request({**large, "escalation": {"ceiling_tokens": 1024}})

    def test_the_rungs_multiply_up_to_the_ceiling_which_is_always_the_last(self):
        def limits(first, ceiling, **more):
            return escalate.limits_of({"limits": {"output_tokens_per_item": first}, "escalation": {"ceiling_tokens": ceiling, **more}})
        self.assertEqual(limits(8192, 32768), [8192, 16384, 32768])
        self.assertEqual(limits(8192, 40000), [8192, 16384, 32768, 40000])
        self.assertEqual(limits(8192, 8193), [8192, 8193])
        self.assertEqual(limits(1000, 65536, factor=4), [1000, 4000, 16000, 64000, 65536])

    def test_a_request_may_name_its_limits_one_by_one_and_leave_a_step_out(self):
        checked = lane.validate_request({**self.request, "escalation": {"ceiling_tokens": 1024, "limits": [256, 1024]}})
        self.assertEqual(checked["escalation"], {"ceiling_tokens": 1024, "limits": [256, 1024]})  # no factor: the list says everything
        self.assertEqual(escalate.limits_of(checked), [256, 1024])
        panel = {"benchmark": "ifbench"}
        named = escalate.named(checked, panel)
        self.assertEqual(named, {"first_tokens": 256, "factor": None, "ceiling_tokens": 1024, "limits": [256, 1024], "escalates": True, "ladder": [256, 1024]})
        # A run that names a factor keeps its exact fields, and the two are different runs even where the limits come out the same.
        doubled = escalate.named(lane.validate_request({**self.request, "escalation": {"ceiling_tokens": 1024}}), panel)
        self.assertEqual(doubled, {"first_tokens": 256, "factor": 2, "ceiling_tokens": 1024, "limits": [256, 512, 1024], "escalates": True})
        self.assertNotEqual(named["limits"], doubled["limits"])
        # Read back out of a run's identity, as a regrade does: the same limits, and the same request.
        identity = {"limits": checked["limits"], "server": checked["server"], "model": checked["model"], "escalation": named}
        self.assertEqual(escalate.limits_of(escalate._as_request(identity)), [256, 1024])
        whole = {**identity, "protocol": checked["protocol"], "sampler": checked.get("sampler"), "generation": {"seed": 1}}
        self.assertEqual(lane._asked(whole)["escalation"], checked["escalation"])
        self.assertEqual(lane._asked({**whole, "escalation": doubled})["escalation"], {"ceiling_tokens": 1024, "factor": 2})
        # On a benchmark that keeps one limit the identity still says what was asked for.
        self.assertEqual(escalate.named(checked, {"benchmark": "tau2_retail"})["limits"], [256])
        for asked, words in (({"ceiling_tokens": 1024, "limits": [256, 1024], "factor": 2}, "limits or a factor, not both"),
                             ({"ceiling_tokens": 1024, "limits": [512, 1024]}, "must rise from limits.output_tokens_per_item"),
                             ({"ceiling_tokens": 1024, "limits": [256, 512]}, "must rise from"), ({"ceiling_tokens": 1024, "limits": [256]}, "must rise from"),
                             ({"ceiling_tokens": 1024, "limits": [256, 768, 512, 1024]}, "must rise from"), ({"ceiling_tokens": 1024, "limits": [256, 512, 512, 1024]}, "must rise from"),
                             ({"ceiling_tokens": 1024, "limits": [256, 512.0, 1024]}, "must rise from"), ({"ceiling_tokens": 1024, "limits": "256,1024"}, "must be list")):
            with self.subTest(asked=asked), self.assertRaisesRegex(lane.HarnessError, words):
                lane.validate_request({**self.request, "escalation": asked})

    def test_how_many_at_once_a_larger_limit_asks_comes_from_the_memory_the_cards_have(self):
        seen = {"cache_mib_per_token": 0.125, "other_mib": 3000.0}  # 128 KB of cache a token, 3 GB of weights and buffers on the cards
        # 24 GB free: 3% and 512 MiB are left alone, the model takes 3,000, and 20,326 are left for contexts.
        for context, wanted, fits in ((16384, 4, 4), (24576, 4, 4), (40960, 4, 3), (40960, 2, 2), (73728, 4, 2), (73728, 8, 2), (131072, 4, 1), (1_000_000, 4, 1)):
            with self.subTest(context=context, wanted=wanted):
                used, why = escalate.slots_that_fit(wanted, context, seen, 24564.0)
                self.assertEqual((used, why["asked"], why["used"], why["because"]), (fits, wanted, fits, escalate.AS_ASKED if fits == wanted else escalate.BY_MEMORY))
                self.assertEqual(why["memory"], {"free_mib": 24564, "model_and_buffers_mib": 3000, "each_mib": round(0.125 * context), **({"estimate_exceeded": True} if context == 1_000_000 else {})})  # one that not even one place is there for
        # Never more than the first rung asked, and never fewer than one: a context that fits nowhere is tried with one, and the server says so.
        self.assertEqual(escalate.slots_that_fit(4, 40960, seen, 2000.0)[0], 1)
        # Where nothing is known of the memory, as many as the first rung: no nvidia-smi, or a server that logged no cache.
        for known, free in ((None, 24564.0), (seen, None), (None, None)):
            self.assertEqual(escalate.slots_that_fit(4, 40960, known, free), (4, {"asked": 4, "used": 4, "because": escalate.AS_ASKED}))
        self.assertEqual(escalate.slots_that_fit(1, 40960, seen, 24564.0), (1, {"asked": 1, "used": 1, "because": escalate.AS_ASKED}))

    def test_a_first_asking_begins_with_what_fits_up_to_the_most_or_with_the_usual_number(self):
        seen = {"cache_mib_per_token": 0.03, "other_mib": 3000.0}
        for free, fits, because in ((24564.0, 16, escalate.THE_MOST), (16900.0, 10, escalate.BY_MEMORY), (2000.0, 1, escalate.BY_MEMORY)):
            used, why = escalate.first_slots(16, 4, 40960, seen, free)
            self.assertEqual((used, why["asked"], why["used"], why["because"]), (fits, 16, fits, because))
        for known, free in ((None, 24564.0), (seen, None)):
            self.assertEqual(escalate.first_slots(16, 4, 40960, known, free), (4, {"asked": 16, "used": 4, "because": escalate.NO_FIGURES}))

    def test_the_memory_is_read_from_a_server_that_is_started_for_one_question_and_stopped(self):
        log = (Path(__file__).parent / "llama_server_b13368_kv_cache.txt").read_bytes()
        started = []

        @contextlib.contextmanager
        def leashed(command, env, path, cwd):
            started.append(command)
            path.write_bytes(log)
            yield None
            started.append("stopped")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(lane, "leashed", leashed), mock.patch.object(lane, "_wait_ready") as ready, \
                mock.patch.object(escalate, "mac_memory", return_value=None), mock.patch.object(lane, "_free_port", return_value=1):
            asked = lane.validate_request(self.request)
            self.assertEqual(escalate.memory_of(asked, Path(folder), lambda line: None), escalate.memory_seen(log))
            self.assertEqual((started[0][started[0].index("-np") + 1], started[1]), ("1", "stopped"))
            ready.side_effect = lane.HarnessError(escalate.NO_ROOM)
            self.assertIsNone(escalate.memory_of(asked, Path(folder), lambda line: None))
            ready.side_effect = lane.HarnessError("interrupted while the server was starting")
            with self.assertRaisesRegex(lane.HarnessError, "interrupted"):
                escalate.memory_of(asked, Path(folder), lambda line: None)

    def test_what_a_server_logged_about_its_memory_is_read_from_its_load_and_nothing_is_guessed(self):
        log = (Path(__file__).parent / "llama_server_b13368_kv_cache.txt").read_bytes()
        seen = escalate.memory_seen(log)
        # Two caches of 96 and 7.5 MiB, the larger over 8,192 tokens, and a compute buffer of 69.77 MiB that is not on the processor.
        self.assertEqual((round(seen["cache_mib_per_token"] * 8192, 2), seen["other_mib"]), (103.5, 69.77))
        cuda = (b"load_tensors:        CUDA0 model buffer size =  2400.00 MiB\nload_tensors:   CPU_Mapped model buffer size =   300.00 MiB\n"
                b"llama_kv_cache: size = 8192.00 MiB ( 65536 cells,  34 layers,  4/4 seqs), K (f16): 4096.00 MiB, V (f16): 4096.00 MiB\n"
                b"sched_reserve:      CUDA0 compute buffer size =   600.00 MiB\nsched_reserve:        CPU compute buffer size =    20.00 MiB\nsrv  server_run_i: model loaded\n"
                b"llama_kv_cache: size = 1.00 MiB ( 1 cells,  34 layers,  4/4 seqs), K (f16): 0.50 MiB, V (f16): 0.50 MiB\n")  # after the load: not read
        # The size is of four questions' contexts and the cells are of one: 2,048 MiB over 65,536 tokens for each.
        self.assertEqual(escalate.memory_seen(cuda), {"cache_mib_per_token": 0.03125, "other_mib": 3000.0})
        # The two lines of a real server for two places, as in test_context_capacity.py. One place of the same model would log half of each size.
        two = (b"llama_kv_cache: size =  416.00 MiB ( 16384 cells,  13 layers,  2/2 seqs), K\nllama_kv_cache: size =  195.00 MiB (  2560 cells,  39 layers,  2/2 seqs), K\n")
        one = two.replace(b"416.00", b"208.00").replace(b"195.00", b" 97.50").replace(b"2/2", b"1/1")
        self.assertEqual((escalate.memory_seen(two), round(escalate.memory_seen(two)["cache_mib_per_token"] * 16384, 2)), (escalate.memory_seen(one), 305.5))
        # A server whose places share the cells of one stream names all of them in the line, so nothing is divided.
        self.assertEqual(escalate.memory_seen(two.replace(b"2/2", b"2/1"))["cache_mib_per_token"] * 16384, 611.0)
        self.assertIsNone(escalate.memory_seen(b"nothing about a cache\n"))
        self.assertIsNone(escalate.memory_seen(b""))

    def test_the_free_memory_is_that_of_the_cards_this_run_uses(self):
        said = "0, 24564, 500\n1, 24564, 10000\n"
        with mock.patch.object(lane, "_output", return_value=said), mock.patch.dict(escalate.os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            self.assertEqual(escalate.free_gpu_mib(), 24064.0)
        with mock.patch.object(lane, "_output", return_value=said), mock.patch.dict(escalate.os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}):
            self.assertEqual(escalate.free_gpu_mib(), 24064.0 + 14564.0)
        with mock.patch.object(lane, "_output", return_value=said), mock.patch.dict(escalate.os.environ):
            escalate.os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(escalate.free_gpu_mib(), 24064.0 + 14564.0)
        for nothing in ("", "0, [N/A], 3\n"):  # no NVIDIA card, or a card that does not say
            with mock.patch.object(lane, "_output", return_value=nothing):
                self.assertIsNone(escalate.free_gpu_mib())

    METAL = (b"0.00.137.123 I cmn  common_param:   - MTL0    : Apple M1 Pro (12124 MiB, 12123 MiB free)\n0.00.137.124 I cmn  common_param:   - BLAS    : Accelerate (0 MiB, 0 MiB free)\n"
             b"0.00.137.130 I cmn  common_param:   - CPU     : Apple M1 Pro (16384 MiB, 16384 MiB free)\n0.00.187.902 I llama_prepare_model_devices: using device MTL0 (Apple M1 Pro) (unknown id) - 12123 MiB free\n"
             b"load_tensors:   CPU_Mapped model buffer size =   262.50 MiB\nload_tensors:  MTL0_Mapped model buffer size =  2474.63 MiB\n"
             b"llama_kv_cache: size =  720.00 MiB ( 10240 cells,   9 layers,  2/2 seqs), K (f16)\nllama_kv_cache: size =  216.00 MiB (  1024 cells,  27 layers,  2/2 seqs), K (f16)\n"
             b"sched_reserve:       MTL0 compute buffer size =    93.34 MiB\nsched_reserve:        CPU compute buffer size =    31.03 MiB\nsrv  server_run_i: model loaded\n")

    @staticmethod
    @contextlib.contextmanager
    def a_mac(memory_gib, empty_mib, files_mib, page=16384, purgeable_mib=0, reusable_mib=0, programs_mib=0, compressed_mib=0):
        """What `sysctl hw.memsize` and `vm_stat` print on a Mac, in place of this machine's own."""
        def pages(mib):
            return mib * 2 ** 20 // page
        said = {"hw.memsize": "%d\n" % (memory_gib * 2 ** 30), "vm.page_reusable_count": "%d\n" % pages(reusable_mib),
                "vm_stat": "Mach Virtual Memory Statistics: (page size of %d bytes)\nPages free: %30d.\nPages active:   343072.\nPages speculative:  1578.\nPages purgeable: %9d.\n"
                "\"Translation faults\":  1.\nPages purged:  999999.\nFile-backed pages: %20d.\nAnonymous pages:   %9d.\nPages stored in compressor: 999999.\nPages occupied by compressor: %9d.\n" % (
                    page, pages(empty_mib), pages(purgeable_mib), pages(files_mib), pages(programs_mib), pages(compressed_mib))}
        with mock.patch.object(lane, "_output", side_effect=lambda *command: said[command[-1]]), mock.patch.object(escalate, "MAC_SETTLES_SECONDS", 0), mock.patch.object(escalate, "MAC_LOOK_SECONDS", 0):
            yield

    def test_a_macs_server_log_says_what_metal_recommends_and_what_lies_on_the_processor(self):
        seen = escalate.memory_seen(self.METAL)
        self.assertEqual(seen, {"cache_mib_per_token": 468 / 10240, "other_mib": 2567.97, "working_set_mib": 12124.0, "processor_mib": 293.53})
        self.assertNotIn("working_set_mib", escalate.memory_seen(self.METAL.replace(b"MTL0 ", b"CUDA0 ")))  # nothing new is said of cards

    def test_a_macs_free_memory_is_what_no_program_needs_less_what_is_kept_and_never_more_than_metal_recommends(self):
        seen = {**escalate.memory_seen(self.METAL), "processor_mib": 300.0}
        for mac, working_set, free in (((16, 1000, 7000), 12124.0, 8000 - 2048 - 300), ((16, 0, 14000), 9000.0, 9000), ((36, 10000, 16000), 27648.0, 26000 - 4608 - 300),
                                       ((128, 60000, 50000), 110100.0, 110000 - 16384 - 300), ((8, 100, 1000), 5461.0, 0)):  # an eighth, at least 2 GiB
            with self.subTest(mac=mac), self.a_mac(*mac):
                self.assertEqual(escalate.free_mac_mib({**seen, "working_set_mib": working_set}), free)
        with self.a_mac(16, 1000, 7000, page=4096):  # the page size is read, not assumed
            self.assertEqual(escalate.free_mac_mib(seen), 5652)
        with self.a_mac(16, 1000, 7000):
            self.assertIsNone(escalate.free_mac_mib(None))
            self.assertIsNone(escalate.free_mac_mib({"cache_mib_per_token": 0.1, "other_mib": 1.0}))  # a log without Metal's figure
            # What the first load pushed out of other programs is not free: never more than before it, and never less than nothing.
            for before, free in ((3000.0, 2700), (-500.0, 0), (90000.0, 5652)):
                self.assertEqual(escalate.free_mac_mib({**seen, "settled_mib": before, "settled_lowest": before}), free)
        for said in ({"vm_stat": "", "hw.memsize": "17179869184\n"}, {"vm_stat": "(page size of 16384 bytes)\nPages free: 5.\n", "hw.memsize": "17179869184\n"},
                     {"vm_stat": "(page size of 16384 bytes)\nPages free: 5.\nFile-backed pages: 5.\n", "hw.memsize": ""}):
            with mock.patch.object(lane, "_output", side_effect=lambda *command, said=said: said.get(command[-1], "")), mock.patch.object(escalate, "MAC_SETTLES_SECONDS", 0), mock.patch.object(escalate, "MAC_LOOK_SECONDS", 0):
                self.assertIsNone(escalate.free_mac_mib(seen))

    @contextlib.contextmanager
    def leashed(self, command, env, path, cwd):
        path.write_bytes(self.METAL)
        yield None

    def test_the_look_at_a_macs_memory_notes_what_was_not_needed_before_the_load(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(lane, "leashed", self.leashed), mock.patch.object(lane, "_wait_ready"), mock.patch.object(lane, "_free_port", return_value=1), self.a_mac(16, 1000, 7000):
            seen = escalate.memory_of(lane.validate_request(self.request), Path(folder), lambda line: None)
        self.assertEqual({name: value for name, value in seen.items() if name in escalate.memory_seen(self.METAL)}, escalate.memory_seen(self.METAL))
        self.assertEqual({name: seen[name] for name in ("settled_mib", "settled_lowest", "settled_middle", "settled_highest", "decided_by", "others_mib")},
                         {**{"settled_" + name: 8000 - 2048 for name in ("mib", "lowest", "middle", "highest")}, "decided_by": "before_the_load", "others_mib": 0.0})
        self.assertEqual((seen["looks_before"], seen["looks_after"]), ([5952] * 45, [5952] * 45))  # every look is kept

    def test_what_macos_gives_without_compressing_counts_and_what_programs_use_does_not(self):
        with self.a_mac(16, 100, 4000, purgeable_mib=120, reusable_mib=700, programs_mib=5000, compressed_mib=3000):
            self.assertEqual(escalate.mac_look(), {"free": 100 + 4000 + 120 + 700 - 2048, "others": 5000 + 3000 - 820})
        with self.a_mac(16, 100, 4000), mock.patch.object(lane, "_output", side_effect=lambda *command, old=lane._output: "" if command[-1] == "vm.page_reusable_count" else old(*command)):
            self.assertEqual(escalate.mac_look()["free"], 4100 - 2048)  # a macOS that does not say this one

    @contextlib.contextmanager
    def looks(self, figures):
        """What one look after another says of a 16 GB Mac, in place of this machine's own."""
        left = iter(figures)

        def look():
            free = next(left)
            return None if free is None else {"free": free, "others": 6000.0}
        with self.a_mac(16, 0, 0), mock.patch.object(escalate, "mac_look", side_effect=look):
            yield left

    def test_a_moment_in_which_another_program_borrows_memory_does_not_decide_the_number(self):
        # As it was seen on a Mac: macOS's own on-device model wires 2 GB for a while, about once a minute.
        steady, dip = [2750.0] * 26, [1450.0, 1150.0, 1145.0, 1147.0, 545.0, 508.0, 524.0, 513.0, 509.0, 874.0, 1287.0, 1546.0]
        for figures in (dip + steady + [2620.0] * 52, steady + dip + [2620.0] * 52):  # it goes on lower than before, so the looks go on too
            with self.looks(figures):
                found = escalate.mac_memory()
            # Never more than what is left at the worst moment with the part kept for everything else used up: 508 and 2,048.
            self.assertEqual((found["mib"], found["lowest"], found["middle"], found["highest"]), (508.0 + 2048, 508.0, 2620.0, 2750.0))
        with self.looks([2750.0] * 16 + [1500.0] * 12 + [2750.0] * 17):
            self.assertEqual(escalate.mac_memory()["mib"], 2750.0)

    def test_memory_that_is_short_most_of_the_time_or_not_told_stays_the_smaller_figure(self):
        with self.looks([500.0] * 25 + [6000.0] * 20):
            self.assertEqual(escalate.mac_memory()["mib"], 500.0)
        with self.looks([-1900.0] + [6000.0] * 44):  # once, almost nothing was left
            self.assertEqual(escalate.mac_memory()["mib"], 148.0)
        with self.looks([6000.0, None]):
            self.assertIsNone(escalate.mac_memory())

    # After a process of 3 GB ended on an M1 Pro: what other programs had lost looks free, until they take it back.
    TAKEN_BACK = [5745, 5731, 5680, 5632, 5629, 5627, 5400, 5179, 5160, 5144, 5140, 5132, 5100, 5072, 5070, 5062, 5055, 5046, 5047, 5049, 5046, 5044, 5000, 4957, 4940, 4937, 4936, 4935, 4934, 4933,
                  4933, 4932, 4930, 4929, 4930, 4931, 4928, 4924, 4923, 4922, 4921, 4920, 4919, 4918, 4917]

    def test_memory_that_falls_because_others_take_it_back_counts_by_its_lowest_look(self):
        self.assertTrue(escalate.falling(self.TAKEN_BACK))
        self.assertFalse(any(map(escalate.falling, ([5.0] * 45, [9.0, 1.0] * 22, [5.0], self.TAKEN_BACK[::-1]))))
        with self.looks(self.TAKEN_BACK):  # so it looks when a run begins just after another server ended
            self.assertEqual(escalate.mac_memory()["mib"], 4917)

    def settled(self, before, after):
        def of(looks):
            with self.looks(looks):
                return escalate.mac_memory()
        found = of(before), of(after)
        with self.a_mac(16, 0, 0):  # its kept part is this Mac's, whatever machine runs the test
            decides, mib, by = escalate.settled_mac_memory(*found)
        return round(mib), by, decides["lowest"]

    def test_the_looks_after_the_load_count_for_more_only_where_they_are_higher_all_the_time_and_do_not_fall(self):
        before = [9984.0, 10204.0, 10713.0] * 15
        # As on a Mac Studio: 10 GB in every look, and 16 after the model was loaded once. The lowest of them counts.
        self.assertEqual(self.settled(before, [16614.0, 16235.0, 17083.0] * 15), (16235, "after_the_load", 16235.0))
        # What our own load pushed out of other programs and they take back is not free.
        self.assertEqual(self.settled([4650.0, 4623.0, 4631.0] * 15, self.TAKEN_BACK), (4631, "before_the_load", 4623.0))
        # One look no higher than the figure from before, and that one stays. Lower ones count, as they always did.
        self.assertEqual(self.settled(before, [16000.0] * 44 + [10200.0]), (10204, "before_the_load", 9984.0))
        # Somebody gave memory back while the first looks were taken, and it stayed so. The worst moment of them has to fit as well.
        rose = [1919.0, 2374.0, 2300.0] * 12 + [3959.0] * 9
        self.assertEqual(self.settled(rose, [3992.0, 3939.0, 3983.0] * 15), (3939, "after_the_load", 3939.0))
        self.assertEqual(self.settled([900.0] + rose[1:], [3992.0, 3939.0, 3983.0] * 15), (2948, "after_the_load", 3939.0))
        self.assertEqual(self.settled(before, [6000.0] * 45), (6000, "after_the_load", 6000.0))

    def test_a_later_look_ends_early_when_it_finds_what_was_there_before_the_run_and_waits_out_a_moment(self):
        seen = {**escalate.memory_seen(self.METAL), "processor_mib": 0.0, "settled_mib": 2700.0, "settled_lowest": 2500.0}
        with self.looks([2800.0, 2700.0, 2750.0, 9.0]) as left:
            self.assertEqual((escalate.free_mac_mib(seen), next(left)), (2700.0, 9.0))
        with self.looks([700.0, 700.0] + [2800.0] * 43):
            self.assertEqual(escalate.free_mac_mib(seen), 2700.0)
        with self.looks([1000.0] * 45):  # other programs have taken more meanwhile, and keep it
            self.assertEqual(escalate.free_mac_mib(seen), 1000.0)
        with self.looks([9000.0] * 45):  # and never more than was settled on
            self.assertEqual(escalate.free_mac_mib(seen), 2700.0)

    # What a later look can find where 12,000 was settled on and 10,000 was the lowest look before. 3,000 for the model and 2,000 for each question.
    SETTLED = {"settled_mib": 12000.0, "settled_lowest": 10000.0, "working_set_mib": 13000.0, "processor_mib": 0.0, "cache_mib_per_token": 2000 / 40960, "other_mib": 3000.0}
    LOWER = {"low for 42 looks and back for three": ([6000.0] * 42 + [10000.0] * 3, 6000.0), "falling": ([12000.0] * 15 + [11000.0] * 15 + [10000.0] * 15, 10000.0),
             "falling from the first look on": ([12000.0, 11000.0] + [10000.0] * 43, 10000.0), "a little lower all the time": ([11000.0] * 45, 11000.0),
             "lower from the last third on, and staying": ([12500.0] * 30 + [9000.0] * 60, 9000.0), "lower at the very end, and staying": ([12500.0] * 42 + [9000.0] * 48, 9000.0)}

    def test_a_later_look_that_is_lower_for_long_or_falls_always_wins_over_what_was_settled_on(self):
        for name, (looks, used) in self.LOWER.items():  # one look lower at the beginning, and every one is taken
            with self.subTest(name), self.looks([min(looks[0], 11999.0), *looks[1:]]):
                self.assertEqual(escalate.free_mac_mib(self.SETTLED), used)
        for looks, slots in (([6000.0] * 42 + [10000.0] * 3, 1), ([12000.0, 11000.0] + [10000.0] * 43, 3), ([12000.0] * 45, 4)):
            with self.looks(looks):
                self.assertEqual(escalate.mac_slots(16, 40960, self.SETTLED)[0], slots)

    def test_a_later_look_ends_early_only_where_its_first_looks_are_as_high_and_do_not_fall(self):
        for looks, taken in (([12000.0] * 45, 3), ([12500.0, 12100.0, 12300.0] * 15, 3), ([12500.0, 12400.0, 12300.0] * 15, 45), ([11999.0] + [12500.0] * 44, 45)):
            with self.subTest(looks[:3]), self.looks(looks) as left:
                self.assertEqual((escalate.free_mac_mib(self.SETTLED), len(looks) - len(list(left))), (12000.0, taken))

    def test_a_short_dip_is_ridden_out_in_a_later_look_too_as_far_as_the_kept_part_covers_it(self):
        for at in (0, 20, 38):  # at the beginning, in the middle, and just before the end
            for dip, used in ((10500.0, 12000.0), (8000.0, 8000.0 + 2048)):
                with self.subTest((at, dip)), self.looks(([11999.0] + [12000.0] * 40)[:at] + [dip] * 4 + [12000.0] * (41 - at)):
                    self.assertEqual(escalate.free_mac_mib(self.SETTLED), used)
        with self.looks([11999.0] + [12000.0] * 39 + [10500.0] * 12 + [12000.0] * 38) as left:  # not over after 45 looks: it looks on until that is known
            self.assertEqual((escalate.free_mac_mib(self.SETTLED), 90 - len(list(left))), (12000.0, 53))

    def test_the_looks_after_the_load_are_never_cut_short_and_a_lower_or_falling_figure_wins(self):
        steady = [12000.0] * 45
        for name, (looks, used) in self.LOWER.items():
            with self.subTest(name):
                self.assertEqual(self.settled(steady, looks)[:2], (used, "after_the_load"))
        self.assertEqual(self.settled(steady, steady)[:2], (12000, "before_the_load"))
        self.assertEqual(self.settled(steady, [12000.0] * 20 + [10500.0] * 4 + [12000.0] * 21)[:2], (12000, "before_the_load"))  # a short dip
        # And in the look itself, with the server's log in place of a server: three looks as before, then lower ones.
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(lane, "leashed", self.leashed), mock.patch.object(lane, "_wait_ready"), mock.patch.object(lane, "_free_port", return_value=1), self.looks([12000.0, *steady] + [12000.0] * 3 + [6000.0] * 42):
            seen = escalate.memory_of(lane.validate_request(self.request), Path(folder), lambda line: None)
        self.assertEqual((seen["settled_mib"], seen["decided_by"], len(seen["looks_after"])), (6000.0, "after_the_load", 45))

    def test_the_first_looks_and_those_of_a_re_ask_have_nothing_to_go_back_to(self):
        without = {name: value for name, value in self.SETTLED.items() if not name.startswith("settled_")}  # what a later reply limit or a run that goes on knows
        for name, (looks, used) in self.LOWER.items():
            with self.subTest(name), self.looks(looks):
                self.assertEqual(escalate.mac_memory()["mib"], used)
            with self.subTest(name), self.looks(looks):
                self.assertEqual(escalate.free_mac_mib(without), used)
        with self.looks([12000.0] * 45) as left:
            self.assertEqual((escalate.free_mac_mib(without), list(left)), (12000.0, []))

    def test_the_two_macs_that_the_rule_was_made_for(self):
        # 10 GB in every look, and after a load 16 in every one: that may still count, by its lowest.
        self.assertEqual(self.settled([9984.0, 10204.0, 10713.0] * 15, [16614.0, 16235.0, 17083.0] * 15), (16235, "after_the_load", 16235.0))
        # Falsely high just after a server ended: the lowest counts in the first looks, and in the looks after the load it raises nothing.
        with self.looks(self.TAKEN_BACK):
            self.assertEqual(escalate.mac_memory()["mib"], 4917)
        self.assertEqual(self.settled([4650.0, 4623.0, 4631.0] * 15, self.TAKEN_BACK)[:2], (4631, "before_the_load"))

    def test_what_would_fit_with_other_programs_closed_is_worked_out_the_same_way(self):
        seen = {**escalate.memory_seen(self.METAL), "settled_mib": 5000.0, "settled_lowest": 5000.0, "settled_middle": 5000.0, "settled_highest": 5000.0, "settled_seconds": 45.0, "others_mib": 9000.0,
                "decided_by": "before_the_load", "looks_before": [5000], "looks_after": [5000]}
        with mock.patch.object(escalate, "free_mac_mib", return_value=4700.0):
            used, why = escalate.mac_slots(16, 16384, seen)
        # 4,700 less 3%, 512 and the model's 2,568 leave 1,479: one of 749. With 9,000 more, Metal's 12,124 is the limit: 11.
        self.assertEqual((used, why["memory"]["others_hold_mib"], why["memory"]["fit_with_others_closed"], why["memory"]["decided_by"], why["memory"]["looks_before"]), (1, 9000, 11, "before_the_load", [5000]))

    def test_how_many_a_mac_asks_at_once_and_one_where_nothing_is_known(self):
        seen = {**escalate.memory_seen(self.METAL), "working_set_mib": 27648.0}
        # 36 GB: 24,000 MiB not needed less 4,608 and 293.53 are 19,098. Less 3%, 512 and the model's 2,568 that is 15,445: 8 of 1,872, and more than 16 of 749.
        with self.a_mac(36, 8000, 16000):
            for most, context, fits, because in ((16, 40960, 8, escalate.BY_MEMORY), (4, 40960, 4, escalate.THE_MOST), (16, 16384, 16, escalate.THE_MOST), (16, 1_000_000, 1, escalate.BY_MEMORY)):
                used, why = escalate.mac_slots(most, context, seen)
                self.assertEqual((used, why["asked"], why["used"], why["because"], why["chosen_by"]), (fits, most, fits, because, "this_macs_free_memory"))
            self.assertEqual(why["memory"], {"free_mib": 19098, "model_and_buffers_mib": 2568, "each_mib": 45703, "estimate_exceeded": True, "working_set_mib": 27648})
        self.assertEqual(escalate.mac_slots(16, 40960, None), (1, {"asked": 16, "used": 1, "because": escalate.NO_FIGURES, "chosen_by": "this_macs_free_memory"}))

    def test_each_rung_gets_the_context_its_limit_needs_and_a_later_one_as_many_at_once_as_it_is_given(self):
        asked = lane.validate_request({**self.request, "concurrency": 4, "escalation": {"ceiling_tokens": 1024}})
        first, last = escalate.rung_request(asked, 256, 0), escalate.rung_request(asked, 1024, 2)
        several = escalate.rung_request(asked, 1024, 2, 3)
        self.assertEqual((several["concurrency"], several["server"]["context_tokens"]), (3, 4096 + 768))  # the context is each item's: the server gets three of them
        self.assertEqual(lane.server_command(several, 1, 3)[lane.server_command(several, 1, 3).index("-c") + 1], str(3 * (4096 + 768)))
        self.assertEqual((first["server"]["context_tokens"], first["concurrency"], first["limits"]["output_tokens_per_item"]), (4096, 4, 256))
        self.assertEqual((last["server"]["context_tokens"], "concurrency" in last, last["limits"]["output_tokens_per_item"]), (4096 + 768, False, 1024))
        self.assertNotIn("escalation", last)
        # llama-server rounds a slot's context up to a multiple of 256, so a ceiling that is none gets the next one.
        self.assertEqual(escalate.rung_request(lane.validate_request({**self.request, "escalation": {"ceiling_tokens": 1000}}), 1000, 2)["server"]["context_tokens"], 4864)
        # A rung's budgets are the lane's largest, whatever the run's are: the run hands each rung what it has left.
        self.assertEqual([last["limits"][name] for name in escalate.BUDGETS], [lane.LIMITS[name][1] for name in escalate.BUDGETS])
        self.assertEqual(lane.validate_request(last)["limits"], last["limits"])

    def test_livecodebench_in_a_sandbox_asks_its_re_asks_several_at_once_too(self):
        asked = {**self.request, "panel": "livecodebench-v6-30-v1", "model_code": "runs_in_a_sandbox", "concurrency": 16, "escalation": {"ceiling_tokens": 1024, "limits": [256, 1024]}}
        again = escalate.rung_request(lane.validate_request(asked), 1024, 1, 9)
        self.assertEqual((again["concurrency"], again["limits"]["output_tokens_per_item"], again["model_code"]), (9, 1024, "runs_in_a_sandbox"))
        panel = lane.load_panel("livecodebench-v6-30-v1")
        self.assertIsNone(lane.lcb.request_problem(again, panel) or lane.documents.with_load(again, panel)[1])

    def test_what_a_re_ask_is_follows_from_who_started_the_server_and_how_many_were_asked_at_once(self):
        managed = lane.validate_request(self.request)
        self.assertEqual(escalate.expected(managed)[0], "continued")
        self.assertEqual(escalate.expected({**managed, "concurrency": 2})[0], "asked_again")
        self.assertEqual(escalate.expected({**managed, "concurrency": 1})[0], "continued")
        attached = {"model": {"label": "m"}, "server": {"mode": "attach", "url": "http://127.0.0.1:8000/v1", "model_name": "m"}}
        self.assertEqual(escalate.expected(attached), ("asked_again", escalate.WHY["attached"]))

    def test_a_reply_continues_another_only_if_it_begins_with_it(self):
        thinking = "step by step, the charge on the capacitor is found first, and then"
        self.assertTrue(escalate.continues(("", thinking), ("ANSWER: B", thinking + " the field between the plates.")))
        self.assertTrue(escalate.continues(("", thinking + " the fi"), ("ANSWER: B", thinking + " the field.")), "the last characters of a cut-off reply are not compared")
        self.assertTrue(escalate.continues(("ANSWER: the field is uniform and", thinking), ("ANSWER: the field is uniform and equal to 3", thinking)))
        self.assertFalse(escalate.continues(("", thinking), ("ANSWER: B", "Another line of thought altogether, about the dielectric and its")))
        self.assertFalse(escalate.continues(("ANSWER: the field is uniform and", thinking), ("ANSWER: the field is uniform and equal", thinking + " more")), "an answer goes on only after the same thinking")
        self.assertFalse(escalate.continues(("", ""), ("ANSWER: B", thinking)), "an empty reply shows nothing")
        self.assertFalse(escalate.continues(("", "short"), ("ANSWER: B", "short and more")), "nor does one of a few characters")


class PanelTests(unittest.TestCase):
    """With the pinned panels as they are."""

    def test_single_replies_escalate_and_items_of_many_replies_keep_a_fixed_limit(self):
        asked = {name: escalate.escalates(lane.load_panel(name)) for name in (
            "gpqa-diamond-50-v1", "mmlu-pro-28-v1", "bbeh-mini-46-v1", "ifbench-30-v1", "mrcr-2needle-12-v1", "mrcr-8needle-32k-24-v1", "bfcl-single-turn-40-v1",
            "livecodebench-v6-30-v1", "tau2-retail-12-v1", "automation-bench-12-v1", "bfcl-multi-turn-40-v1", "scicode-6-v1", "super-gpqa-26-v1", "longbench-v2-docs-24-v1")}
        self.assertEqual([name for name, yes in asked.items() if not yes],
                         ["tau2-retail-12-v1", "automation-bench-12-v1", "bfcl-multi-turn-40-v1", "scicode-6-v1", "super-gpqa-26-v1", "longbench-v2-docs-24-v1"])
        for name in ("tau2-retail-12-v1", "automation-bench-12-v1", "bfcl-multi-turn-40-v1", "scicode-6-v1"):
            self.assertEqual(escalate.why_fixed(lane.load_panel(name)), escalate.MANY_REPLIES)
        self.assertEqual(escalate.why_fixed(lane.load_panel("super-gpqa-26-v1")), escalate.NOT_AMONG)
        self.assertTrue(set(escalate.ESCALATES).isdisjoint(lane.MANY_REPLIES))

    def test_a_part_of_a_panel_keeps_each_items_own_entries_and_nothing_else_changes(self):
        for name in ("gpqa-diamond-50-v1", "mrcr-8needle-32k-24-v1", "livecodebench-v6-30-v1", "bfcl-single-turn-40-v1"):
            whole = lane.load_panel(name)
            asks = [whole["item_ids"][place] for place in (1, 4)]
            panel = escalate._narrowed(whole, asks)
            self.assertEqual(panel["item_ids"], asks)
            for field, value in whole.items():
                with self.subTest(panel=name, field=field):
                    if field in lane.PER_ITEM:
                        self.assertEqual(panel[field], [value[1], value[4]])
                    else:
                        self.assertEqual(panel[field], value)
            # Every list that holds one entry for each item is known by name. One that is as long by chance is not taken for one.
            self.assertEqual({field for field, value in whole.items() if isinstance(value, list) and len(value) == len(whole["item_ids"])} - set(lane.PER_ITEM), set())
            self.assertEqual(lane._digest(escalate._narrowed(whole, whole["item_ids"])), lane._digest(whole), "all of it is the panel itself")
            for wrong in ([asks[1], asks[0]], [asks[0], asks[0]], [], ["not an item"]):
                with self.assertRaisesRegex(lane.HarnessError, "not the panel's, or not in its order"):
                    escalate._narrowed(whole, wrong)

    def test_every_benchmark_that_the_lane_knows_has_a_scoring_version(self):
        known = set(lane.METRICS) | {panel["benchmark"] for panel in lane.list_panels().values()}
        missing = sorted(known - set(scoring.VERSIONS))
        self.assertEqual(missing, [], "these benchmarks have no scoring version. Give each one in public_harness_scoring.py: a new benchmark starts at 1, "
                                      "with one line that says what the version covers")
        for benchmark, (number, words) in scoring.VERSIONS.items():
            self.assertTrue(type(number) is int and number >= 1 and words.strip(), benchmark)
            self.assertEqual((scoring.version(benchmark), scoring.covers(benchmark)), (number, words))
        with self.assertRaisesRegex(lane.HarnessError, r"new_bench has no scoring version; give it one in public_harness_scoring.py \(a new benchmark starts at 1\)"):
            scoring.version("new_bench")
        # A run of such a benchmark is refused before anything is asked, because its identity cannot be made.
        with mock.patch.dict(scoring.VERSIONS, clear=True), self.assertRaisesRegex(lane.HarnessError, "has no scoring version"):
            lane._identity({"protocol": "paired_v1", "limits": {"output_tokens_per_item": 1, "request_timeout_seconds": 5}, "model": {"label": "m"},
                            "server": {"mode": "attach", "url": "u"}}, lane.load_panel("ifbench-30-v1"), {}, None)

    def test_the_version_is_in_every_identity_beside_the_code_digest_and_does_not_move_with_the_code(self):
        asked = {"protocol": "paired_v1", "limits": {"output_tokens_per_item": 1, "request_timeout_seconds": 5}, "model": {"label": "m"}, "server": {"mode": "attach", "url": "u"}}
        runner = lane._identity(asked, lane.load_panel("gpqa-diamond-50-v1"), {}, None)["runner"]
        self.assertEqual((sorted(runner), runner["scoring_version"]), (["lane_sha256", "scoring_version", "version"], scoring.VERSIONS["gpqa_diamond"][0]))
        with mock.patch.dict(scoring.VERSIONS, gpqa_diamond=(7, "raised")):
            raised = lane._identity(asked, lane.load_panel("gpqa-diamond-50-v1"), {}, None)["runner"]
        self.assertEqual((raised["scoring_version"], raised["lane_sha256"]), (7, runner["lane_sha256"]))
        # A run that escalates is made by more code, and its digest says so. Its scoring version is the benchmark's.
        steps = lane._identity({**asked, "escalation": {"ceiling_tokens": 4, "factor": 2}}, lane.load_panel("gpqa-diamond-50-v1"), {}, None)
        self.assertNotEqual(steps["runner"]["lane_sha256"], runner["lane_sha256"])
        self.assertEqual(steps["runner"]["scoring_version"], runner["scoring_version"])
        self.assertEqual(steps["escalation"], {"first_tokens": 1, "factor": 2, "ceiling_tokens": 4, "limits": [1, 2, 4], "escalates": True})


class SavedReplyTests(unittest.TestCase):
    """What the two Inspect readers take from a rung's log, for the check that a re-ask begins with the reply before it."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.private = Path(temporary.name)
        (self.private / "harness").mkdir()

    def test_inspect_replies_are_read_with_their_thinking(self):
        content = [{"type": "reasoning", "reasoning": "first the units"}, {"type": "text", "text": "ANSWER: C"}]
        (self.private / "harness/a.json").write_text(json.dumps({"samples": [
            {"id": 7, "output": {"choices": [{"message": {"content": content}}]}}, {"id": 9, "output": {"choices": [{"message": {"content": "plain"}}]}}, {"id": 11, "output": {}}]}))
        panel = {"benchmark": "mmlu_pro", "harness": "inspect", "item_ids": [7, 9, 11]}
        self.assertEqual(escalate._texts(self.private, "m", panel), {7: ("ANSWER: C", "first the units"), 9: ("plain", "")})
        (self.private / "harness/a.json").write_text("not a log")
        self.assertEqual(escalate._texts(self.private, "m", panel), {}, "a log that cannot be read shows nothing, and nothing is made up")

    def test_a_single_turn_tool_request_is_read_from_its_one_exchange(self):
        reply = {"role": "assistant", "content": [{"type": "reasoning", "reasoning": "which tool"}, {"type": "text", "text": ""}], "tool_calls": [{"function": "f", "arguments": {}}]}
        event = {"event": "model", "call": {"request": {"messages": [{"role": "user", "content": "q"}]}}, "output": {"choices": [{"message": reply, "stop_reason": "stop"}]}}
        (self.private / "harness/a.json").write_text(json.dumps({"samples": [{"id": "simple_1", "events": [event], "output": {"choices": [{"message": reply}]}}]}))
        panel = {"benchmark": "bfcl_single_turn", "harness": "inspect", "item_ids": ["simple_1"]}
        self.assertEqual(escalate._texts(self.private, "m", panel), {"simple_1": ("", "which tool")})


class EscalationTests(Lane):
    def test_only_what_ran_out_is_asked_again_and_the_report_adds_the_rungs_up(self):
        report = self.run_lane(self.request())
        steps = report["escalation"]
        self.assertEqual((report["state"], steps["escalates"], steps["limits"]), ("complete", True, [256, 512, 1024]))
        self.assertEqual(report["identity"]["escalation"], {"first_tokens": 256, "factor": 2, "ceiling_tokens": 1024, "limits": [256, 512, 1024], "escalates": True})
        self.assertEqual(report["identity"]["limits"]["output_tokens_per_item"], 256)
        rungs = steps["rungs"]
        self.assertEqual([[rung[name] for name in ("limit", "context_tokens", "at_once", "state", "asked", "ended", "ran_out", "without_a_reply", "output_tokens", "server_starts")] for rung in rungs], [
            [256, 4096, 1, "complete", 4, 1, 3, 0, 100 + 3 * 256, 1], [512, 4352, 1, "complete", 3, 1, 2, 0, 300 + 2 * 512, 1], [1024, 4864, 1, "complete", 2, 1, 1, 0, 600 + 1024, 1]])
        self.assertEqual((steps["not_ended_at_the_ceiling"], steps["output_tokens"], steps["output_tokens_asked_again"], steps["server_starts"]),
                         (1, 868 + 1324 + 1624, 3 * 256 + 2 * 512, 3))
        self.assertEqual(steps["generation_seconds"], round(sum(rung["generation_seconds"] for rung in rungs), 3))
        self.assertGreaterEqual(steps["wall_seconds"], steps["generation_seconds"])
        # Each item: the limit at which its reply ended, every limit it was asked with, and whether a re-ask went on with the same reply.
        self.assertEqual([(item["item_id"], item["reply_limit"], item["asked_at"], item["continued"], item["hit_token_cap"], item["output_tokens"]) for item in report["items"]], [
            ("1", 256, [256], None, False, 100), ("2", 512, [256, 512], True, False, 300), ("3", 1024, [256, 512, 1024], True, False, 600), ("5", 1024, [256, 512, 1024], True, True, 1024)])
        self.assertEqual((steps["re_asks"], steps["re_asks_expected"], steps["re_asks_checked"]), ("continued", "continued", {"replies_asked_again": 5, "began_with_the_earlier_reply": 5}))
        # The score is the harness's grade of each item's final reply. The stand-in harness passes the first item of whatever it is asked.
        summary = report["summary"]
        self.assertEqual([item["scores"]["prompt_level_loose"] for item in report["items"]], [1.0, 1.0, 1.0, 0.0])
        self.assertEqual((summary["scores"]["prompt_level_loose"]["passed"], summary["hit_token_cap"], summary["output_tokens"], summary["scheduled"]), (3, 1, 100 + 300 + 600 + 1024, 4))
        self.assertEqual([rung["scores_up_to_here"]["prompt_level_loose"]["passed"] for rung in rungs], [2, 2, 3], "what the run would have scored had it stopped after each rung")
        self.assertEqual(rungs[-1]["scores_up_to_here"], summary["scores"])
        self.assertEqual((report["observed"]["output_tokens_per_item_limit"], report["observed"]["cut_off"], report["observed"]["finished"]), (1024, 1, 3))
        (caveat,) = report["caveats"]
        self.assertEqual((caveat["caveat"], caveat["items"], caveat["of"]), ("replies_not_ended_at_the_ceiling", 1, 4))
        self.assertIn("1 of 4 replies had not ended at the ceiling of 1024 tokens", caveat["words"])
        # Each rung is a run of the lane in its own folder, over the items it asked, with the context of its limit.
        second = self.rung(512)
        self.assertEqual((second["state"], [item["item_id"] for item in second["items"]], second["identity"]["limits"]["output_tokens_per_item"], second["identity"]["server"]["context_tokens"]),
                         ("complete", ["2", "3", "5"], 512, 4352))
        self.assertEqual(second["identity"]["rung"], {"limit": 512, "of": [256, 512, 1024], "asks": ["2", "3", "5"]})
        self.assertEqual((second["reported_server"]["context_tokens_per_slot"], second["identity"]["generation"]["max_tokens"]), (4352, 512))
        self.assertEqual(self.rung(256)["identity"]["panel_sha256"], lane._digest(self.panel), "the first rung asks the panel itself")
        self.assertNotEqual(second["identity"]["panel_sha256"], lane._digest(self.panel))
        self.assertEqual([attempt["rung"] for attempt in report["attempts"]], [256, 512, 1024])
        self.assertEqual(sorted(report["native_logs"]), sorted("rungs/%d/private/harness/%s/stand-in/ifbench_default.jsonl" % (limit, kind) for limit in (256, 512, 1024) for kind in ("predictions", "reviews")))
        # What the server was asked: the limit of each rung and nothing else that differs, with the same seed.
        asked = [json.loads(line) for line in Path(self.request()["model"]["path"] + ".requests").read_text().splitlines()]
        self.assertEqual([(body["messages"][0]["content"], body["max_tokens"]) for body in asked], [
            ("question 1", 256), ("question 2", 256), ("question 3", 256), ("question 5", 256), ("question 2", 512), ("question 3", 512), ("question 5", 512), ("question 3", 1024), ("question 5", 1024)])
        self.assertEqual(len({lane._digest({name: value for name, value in body.items() if name not in ("messages", "max_tokens")}) for body in asked}), 1)
        self.assertEqual(lane._load(self.out / "report.json"), report)
        self.assertEqual((lane._load(self.out / "run.json")["state"], lane._load(self.out / "run.json")["identity_sha256"]), ("complete", report["identity_sha256"]))
        with self.assertRaisesRegex(lane.HarnessError, "already complete"):
            self.run_lane(self.request(), resume=True)

    def test_without_a_ceiling_the_run_and_its_report_are_as_before(self):
        plain = make_request(self.work, needs=NEEDS)
        report = self.run_lane(plain)
        self.assertEqual(sorted(report), ["attempts", "evidence_tier", "experimental", "identity", "identity_sha256", "items", "model_label", "native_logs", "observed", "publishable",
                                          "report_version", "reported_server", "requested_server", "state", "summary", "thinking"])
        self.assertEqual(sorted(report["identity"]), ["generation", "harness", "limits", "model", "panel_id", "panel_sha256", "port", "protocol", "request_version", "runner", "sampler", "server"])
        self.assertEqual(sorted(report["items"][0]), ["empty_answer", "finish_reason", "hit_token_cap", "inline_think_tag", "input_tokens", "item_id", "model_reply", "output_tokens",
                                                      "reasoning_characters", "reply_sha256", "scores", "seconds", "status"])
        self.assertEqual((report["summary"]["hit_token_cap"], report["summary"]["output_tokens"], len(report["attempts"])), (3, 100 + 3 * 256, 1), "asked once, and three replies ran out")
        self.assertFalse((self.out / "rungs").exists())
        self.assertEqual(report["identity"]["runner"]["lane_sha256"], lane._digest([lane._sha256_file(Path(module.__file__)) for module in (lane, lane.inspect_log)]),
                         "the code of escalation is no part of a run that does not ask for it")
        # The first rung of an escalating run asks exactly what this run asked, and reads the same replies.
        self.out = self.work / "steps"
        first = (self.run_lane(self.request()), self.rung(256))[1]
        for mine, theirs in zip(first["items"], report["items"]):
            self.assertEqual({name: value for name, value in mine.items() if name != "seconds"}, {name: value for name, value in theirs.items() if name != "seconds"})
        self.assertEqual(first["summary"]["scores"], report["summary"]["scores"])

    def test_nothing_runs_out_so_one_rung_and_one_server_start_are_all(self):
        report = self.run_lane(self.request(needs=[["question", 100]]))
        steps = report["escalation"]
        self.assertEqual((report["state"], [rung["state"] for rung in steps["rungs"]], steps["server_starts"]), ("complete", ["complete", "not_needed", "not_needed"], 1))
        self.assertEqual((steps["re_asks"], steps["re_asks_checked"], steps["not_ended_at_the_ceiling"], steps["output_tokens_asked_again"]), ("none", {"replies_asked_again": 0, "began_with_the_earlier_reply": 0}, 0, 0))
        self.assertEqual([(item["reply_limit"], item["asked_at"], item["continued"]) for item in report["items"]], [(256, [256], None)] * 4)
        self.assertEqual(sorted(path.name for path in (self.out / "rungs").iterdir()), ["256"])
        self.assertNotIn("caveats", report)
        self.assertEqual(sorted(steps["rungs"][1]), ["at_once", "context_tokens", "limit", "state"])

    def test_a_later_limits_number_is_chosen_below_what_memory_holds_by_the_callers_own_measurement(self):
        chosen = []

        def settle(ceiling, why, request):
            chosen.append((ceiling, request["server"]["context_tokens"], request["limits"]["output_tokens_per_item"]))
            return 2, {**why, "used": 2, "because": "fastest_measured"}
        self.assertEqual(self.run_lane({**self.request(), "concurrency": 4}, settle=settle)["state"], "complete")
        self.assertEqual(chosen, [(4, 4096 + 256, 512), (4, 4096 + 768, 1024)])
        identity = self.rung(512, "run.json")["identity"]
        self.assertEqual((identity["concurrency"], identity["rung"]["at_once"]["because"]), (2, "fastest_measured"))

    def test_several_at_once_on_the_first_rung_makes_every_re_ask_another_draw(self):
        request = {**self.request(), "concurrency": 2}
        report = self.run_lane(request)
        steps = report["escalation"]
        # The stand-in's replies do go on with the same text. With several at once nothing promises that, so the run does not claim it.
        self.assertEqual((steps["re_asks"], steps["re_asks_expected"], steps["re_asks_why"], steps["re_asks_checked"]),
                         ("asked_again", "asked_again", escalate.WHY["several_at_once"], {"replies_asked_again": 5, "began_with_the_earlier_reply": 5}))
        # Nothing is known of this machine's memory (no NVIDIA card, a stand-in server), so every rung asks as many at once as the first.
        self.assertEqual([rung["at_once"] for rung in steps["rungs"]], [2, 2, 2])
        self.assertEqual([rung.get("at_once_chosen") for rung in steps["rungs"]], [None] + [{"asked": 2, "used": 2, "because": escalate.AS_ASKED}] * 2)
        self.assertEqual([(self.rung(limit)["identity"].get("concurrency"), self.rung(limit)["reported_server"]["slots"], self.rung(limit)["reported_server"]["context_tokens_per_slot"])
                          for limit in (256, 512, 1024)], [(2, 2, 4096), (2, 2, 4096 + 256), (2, 2, 4096 + 768)])
        self.assertNotIn("re_asks_did_not_continue", [caveat["caveat"] for caveat in report["caveats"]])
        self.assertEqual(report["state"], "complete")
        self.assertTrue(self.rescore()["harness_regrade_identical"])  # the report is what the rungs' folders say, how many at once included

    def test_a_larger_limit_asks_fewer_at_once_where_the_cards_do_not_hold_as_many(self):
        # 1,000 MiB free, 100 for the model, and a megabyte of cache for every 8 tokens: the first re-ask's context of 4,352 fits once, not twice.
        with mock.patch.object(escalate, "free_gpu_mib", return_value=1700.0), mock.patch.object(escalate, "memory_seen", return_value={"cache_mib_per_token": 0.125, "other_mib": 100.0}):
            report = self.run_lane({**self.request(), "concurrency": 2})
        steps = report["escalation"]
        self.assertEqual([rung["at_once"] for rung in steps["rungs"]], [2, 1, 1])
        self.assertEqual(steps["rungs"][1]["at_once_chosen"], {"asked": 2, "used": 1, "because": escalate.BY_MEMORY,
                                                             "memory": {"free_mib": 1700, "model_and_buffers_mib": 100, "each_mib": 544}})
        self.assertEqual([self.rung(limit)["reported_server"]["slots"] for limit in (256, 512, 1024)], [2, 1, 1])
        self.assertEqual(self.rung(512, "run.json")["identity"]["rung"]["at_once"]["used"], 1)  # a rung's own record says it, so a continued rung keeps it
        self.assertEqual((report["state"], steps["re_asks"]), ("complete", "asked_again"))
        self.assertTrue(self.rescore()["harness_regrade_identical"])

    def test_a_larger_limit_goes_by_a_macs_memory_only_where_the_run_says_so(self):
        seen = {"cache_mib_per_token": 0.125, "other_mib": 100.0, "working_set_mib": 9000.0, "processor_mib": 0.0}
        with mock.patch.object(escalate, "free_mac_mib", return_value=1700.0), mock.patch.object(escalate, "free_gpu_mib", return_value=None), mock.patch.object(escalate, "memory_seen", return_value=seen):
            report = self.run_lane({**self.request(), "concurrency": 2}, by_this_macs_memory=True)
            self.assertEqual([rung["at_once"] for rung in report["escalation"]["rungs"]], [2, 1, 1])
            self.assertEqual(report["escalation"]["rungs"][1]["at_once_chosen"], {"asked": 2, "used": 1, "because": escalate.BY_MEMORY, "chosen_by": "this_macs_free_memory", "memory": {
                "free_mib": 1700, "model_and_buffers_mib": 100, "each_mib": 544, "working_set_mib": 9000}})
            self.assertTrue(self.rescore()["harness_regrade_identical"])
            self.out = self.work / "by-hand"  # a number given by hand: every limit asks that many
            self.assertEqual([rung["at_once"] for rung in self.run_lane({**self.request(), "concurrency": 2})["escalation"]["rungs"]], [2, 2, 2])

    def gate(self, room):
        """The memory gate for a run at two at once. `room(at_once, context)` says how many may start. What was asked for and what was started, in order."""
        asked = []

        def ask(at_once, context, begun):
            fits = room(at_once, context)
            asked.append((at_once, context, begun))
            if not fits:
                raise lane.NoRoom("too little")
            return lane.Go(fits, context, mock.Mock(side_effect=AssertionError("it was just read")), ask, {"memory": {"free_mib": 1}} if fits < at_once else None)
        return ask(2, 4096, False), asked

    def test_a_later_limit_is_not_started_without_room_and_goes_on_from_the_earlier_ones(self):
        go, asked = self.gate(lambda _at_once, context: 0 if context > 4096 + 256 else 2)
        with lane.every_start_needs_an_answer(), self.assertRaisesRegex(lane.NoRoom, "^too little$"):
            self.run_lane({**self.request(), "concurrency": 2}, go=go)
        self.assertEqual(asked, [(2, 4096, False), (2, 4096 + 256, False), (2, 4096 + 768, False)])
        self.assertEqual(sorted(path.name for path in (self.out / "rungs").iterdir()), ["256", "512"])
        kept = (self.out / "rungs/512/report.json").read_bytes()
        with lane.every_start_needs_an_answer():
            report = self.run_lane({**self.request(), "concurrency": 2}, resume=True, go=self.gate(lambda at_once, _context: at_once)[0])
        self.assertEqual((report["state"], [rung["at_once"] for rung in report["escalation"]["rungs"]], (self.out / "rungs/512/report.json").read_bytes()), ("complete", [2, 2, 2], kept))

    def test_a_later_limit_is_started_with_as_many_as_there_is_room_for_and_says_so(self):
        go, _ = self.gate(lambda at_once, context: 1 if context > 4096 + 256 else at_once)
        with lane.every_start_needs_an_answer():
            report = self.run_lane({**self.request(), "concurrency": 2}, go=go)
        self.assertEqual([(rung["at_once"], (rung.get("at_once_chosen") or {}).get("capped")) for rung in report["escalation"]["rungs"]],
                         [(2, None), (2, None), (1, {"from": 2, "to": 1, "because": "less_memory_was_free_at_the_start"})])
        self.assertEqual(self.rung(1024)["reported_server"]["slots"], 1)

    def test_the_lane_starts_no_server_of_an_index_run_without_an_answer_for_it(self):
        for go, words in ((None, "without a look at the memory"), (lane.Go(1, 4096, None), "looked at for 1 at once"), (lane.Go(2, 512, None), "with 512 tokens each")):
            self.out = self.work / ("refused-%s" % words[-9:].strip())
            with lane.every_start_needs_an_answer(), self.assertRaisesRegex(lane.NotCleared, words):
                self.run_lane({**self.request(), "concurrency": 2}, go=go)
            self.assertFalse(index_asked(self.out))

    def test_a_server_that_cannot_load_for_as_many_is_tried_with_one_fewer_and_the_report_says_so(self):
        real, tried = lane._run_locked, []

        def no_room_for_two(request, folder, *rest, **more):
            tried.append((request["limits"]["output_tokens_per_item"], request.get("concurrency", 1)))
            if request["limits"]["output_tokens_per_item"] == 1024 and request.get("concurrency", 1) > 1:
                folder.joinpath("run.json").write_text(json.dumps({"identity": {}, "state": "incomplete", "attempts": [{"outcome": "refused: " + escalate.NO_ROOM}]}))
                raise lane.HarnessError(escalate.NO_ROOM + "; see private/server.log")
            return real(request, folder, *rest, **more)

        with mock.patch.object(lane, "_run_locked", side_effect=no_room_for_two):
            report = self.run_lane({**self.request(), "concurrency": 2})
        self.assertEqual(tried, [(256, 2), (512, 2), (1024, 2), (1024, 1)])
        steps = report["escalation"]
        self.assertEqual([rung["at_once"] for rung in steps["rungs"]], [2, 2, 1])
        self.assertEqual(steps["rungs"][2]["at_once_chosen"], {"asked": 2, "used": 1, "because": escalate.COULD_NOT_LOAD})
        self.assertEqual(report["state"], "complete")
        self.assertTrue(self.rescore()["harness_regrade_identical"])

    def test_a_server_that_cannot_load_for_one_ends_the_run_as_before(self):
        def no_room(request, folder, *rest, **more):
            if request["limits"]["output_tokens_per_item"] > 256:
                raise lane.HarnessError(escalate.NO_ROOM + "; see private/server.log")
            return lane_run(request, folder, *rest, **more)

        lane_run = lane._run_locked
        with mock.patch.object(lane, "_run_locked", side_effect=no_room), self.assertRaisesRegex(lane.HarnessError, escalate.NO_ROOM):
            self.run_lane(self.request())  # one at a time: there is no fewer to try

    def test_named_limits_leave_a_step_out_and_only_those_are_asked(self):
        request = self.request()
        request["escalation"] = {"ceiling_tokens": 1024, "limits": [256, 1024]}
        report = self.run_lane(request)
        steps = report["escalation"]
        self.assertEqual((steps["limits"], [rung["limit"] for rung in steps["rungs"]], [rung["asked"] for rung in steps["rungs"]], [rung["ran_out"] for rung in steps["rungs"]]),
                         ([256, 1024], [256, 1024], [4, 3], [3, 1]))
        self.assertFalse((self.out / "rungs" / "512").exists())
        self.assertEqual((report["identity"]["escalation"]["ladder"], report["identity"]["escalation"]["factor"], steps["not_ended_at_the_ceiling"], steps["re_asks"]),
                         ([256, 1024], None, 1, "continued"))
        self.assertEqual([item["asked_at"] for item in report["items"]], [[256], [256, 1024], [256, 1024], [256, 1024]])
        self.assertEqual(self.rescore()["escalation"], {"rungs_regraded": [256, 1024]})

    def test_one_at_a_time_every_rung_asks_one_at_a_time_and_nothing_is_decided(self):
        report = self.run_lane(self.request())
        self.assertEqual([(rung["at_once"], "at_once_chosen" in rung) for rung in report["escalation"]["rungs"]], [(1, False)] * 3)
        self.assertEqual([("concurrency" in self.rung(limit)["identity"], "at_once" in self.rung(limit)["identity"]["rung"]) for limit in (256, 512, 1024)], [(False, False)] * 3)
        self.assertEqual(report["escalation"]["re_asks"], "continued")

    def test_one_at_a_time_a_re_ask_that_does_not_go_on_with_the_reply_is_never_called_continued(self):
        report = self.run_lane(self.request(draws_again=True))
        steps = report["escalation"]
        self.assertEqual((steps["re_asks"], steps["re_asks_expected"], steps["re_asks_checked"]), ("asked_again", "continued", {"replies_asked_again": 5, "began_with_the_earlier_reply": 0}))
        self.assertEqual([item["continued"] for item in report["items"]], [None, False, False, False])
        caveat = next(caveat for caveat in report["caveats"] if caveat["caveat"] == "re_asks_did_not_continue")
        self.assertEqual((caveat["items"], caveat["of"]), (5, 5))
        self.assertEqual((report["state"], report["summary"]["scores"]["prompt_level_loose"]["passed"]), ("complete", 3), "the score stands: it is the grade of each final reply")

    def test_a_reply_that_cannot_be_read_again_is_not_counted_as_continued(self):
        report = self.run_lane(self.request())
        log = self.out / "rungs/256/private/harness/predictions/stand-in/ifbench_default.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        rows[1]["model_output"]["choices"][0]["message"]["content"] = ""  # the thinking of the cut-off reply to question 2 is gone
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        made = escalate.assemble(report["identity"], self.panel, self.out)
        self.assertEqual((made["section"]["re_asks"], made["section"]["re_asks_checked"]), ("asked_again", {"replies_asked_again": 5, "began_with_the_earlier_reply": 4}))
        self.assertEqual([item["continued"] for item in made["items"]], [None, False, True, True])

    def test_a_model_that_never_stops_ends_at_the_ceiling_and_at_the_runs_budget(self):
        never = [["question", None]]
        report = self.run_lane(self.request(needs=never))
        steps = report["escalation"]
        self.assertEqual((report["state"], steps["not_ended_at_the_ceiling"], [rung["ran_out"] for rung in steps["rungs"]], steps["output_tokens"]), ("complete", 4, [4, 4, 4], 4 * (256 + 512 + 1024)))
        self.assertEqual((report["summary"]["hit_token_cap"], [item["reply_limit"] for item in report["items"]], report["observed"]["finished"]), (4, [1024] * 4, 0))
        self.assertEqual(report["caveats"][0]["items"], 4)
        # The same model under a budget that the tail does not fit in: the run stops inside a rung, without a score, and can be continued.
        self.out = self.work / "budget"
        request = self.request(needs=never, delay=0.3)  # slow enough for the budget to be looked at between two replies
        request["limits"]["total_output_tokens"] = 4 * 256 + 600
        stopped = self.run_lane(request)
        steps = stopped["escalation"]
        self.assertEqual((stopped["state"], stopped["summary"]["scores"], steps["stopped_by"], [rung["state"] for rung in steps["rungs"]]),
                         ("incomplete", None, "output_token_limit", ["complete", "incomplete", "not_asked_yet"]))
        self.assertEqual((steps["not_ended_at_the_ceiling"], [item["reply_limit"] for item in stopped["items"]]), (None, [256] * 4), "an unfinished rung's replies are no final replies")
        self.assertLessEqual(steps["output_tokens"], request["limits"]["total_output_tokens"] + 512, "one reply can pass the budget, as on every run of the lane")
        # Continued under the same budget, nothing more is asked.
        again = self.run_lane(request, resume=True)
        self.assertEqual((again["state"], again["escalation"]["stopped_by"], len(again["attempts"]), again["escalation"]["output_tokens"]),
                         ("incomplete", "output_token_limit", len(stopped["attempts"]), steps["output_tokens"]))
        # With a larger budget it goes on where it stopped. Nothing else may change.
        with self.assertRaisesRegex(lane.HarnessError, "the earlier run used a different escalation"):
            self.run_lane({**request, "escalation": {"ceiling_tokens": 2048}}, resume=True)
        request["limits"]["total_output_tokens"] = 100000
        done = self.run_lane(request, resume=True)
        self.assertEqual((done["state"], done["escalation"]["not_ended_at_the_ceiling"], [rung["state"] for rung in done["escalation"]["rungs"]]), ("complete", 4, ["complete"] * 3))
        self.assertEqual((done["identity"]["limits"]["total_output_tokens"], done["escalation"]["output_tokens"]), (100000, 4 * (256 + 512 + 1024)))
        self.assertEqual([item["output_tokens"] for item in done["items"]], [1024] * 4)
        self.assertEqual(self.rescore()["harness_regrade_identical"], True)

    def test_the_wall_time_of_the_whole_run_counts_on_every_rung(self):
        request = self.request()
        first = self.run_lane(request)
        self.assertEqual(first["state"], "complete")
        # The same run, whose time is used up once the first rung is done: the second rung is not started, and the run can be continued.
        self.out = self.work / "short"
        used_up = lambda output, limits, but=None: (120.0 if but is None and (output / "rungs/256/report.json").is_file() else 0.0, 0)  # noqa: E731
        with mock.patch.object(escalate, "_spent", side_effect=used_up):
            stopped = self.run_lane(request)
        self.assertEqual((stopped["state"], stopped["escalation"]["stopped_by"], [rung["state"] for rung in stopped["escalation"]["rungs"]], stopped["summary"]["scores"]),
                         ("incomplete", "wall_time_limit", ["complete", "not_asked_yet", "not_asked_yet"], None))
        done = self.run_lane(request, resume=True)
        self.assertEqual((done["state"], [item["reply_limit"] for item in done["items"]]), ("complete", [256, 512, 1024, 1024]))
        # What a rung is handed: the run's budget less what the other rungs used.
        handed = []
        real = lane._run_locked
        self.out = self.work / "handed"
        with mock.patch.object(lane, "_run_locked", side_effect=lambda *given, **more: (handed.append(more["rung"]["left"]), real(*given, **more))[1]):
            self.run_lane(request)
        walls = [sum(attempt["wall_seconds"] for attempt in self.rung(limit, "run.json")["attempts"]) for limit in (256, 512, 1024)]
        self.assertEqual([left["total_output_tokens"] for left in handed], [100000, 100000 - 868, 100000 - 868 - 1324])
        self.assertEqual([round(left["wall_seconds"], 3) for left in handed], [120, round(120 - walls[0], 3), round(120 - walls[0] - walls[1], 3)])

    def test_a_stop_inside_a_rung_is_continued_there_and_ends_with_the_same_replies(self):
        whole = self.run_lane(self.request())
        self.out = self.work / "stopped"
        request = self.request(delay=0.4)
        saved = self.out / "rungs/512/private/harness/predictions/stand-in/ifbench_default.jsonl"

        def press():
            for _ in range(1200):
                if saved.is_file() and saved.read_bytes().count(b"\n") >= 1:
                    return os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.05)

        threading.Thread(target=press, daemon=True).start()
        first = self.run_lane(request)
        steps = first["escalation"]
        self.assertEqual((first["state"], steps["stopped_by"], [rung["state"] for rung in steps["rungs"]], first["summary"]["scores"]),
                         ("incomplete", "interrupted", ["complete", "incomplete", "not_asked_yet"], None))
        self.assertEqual([item["reply_limit"] for item in first["items"]], [256] * 4)
        with self.assertRaisesRegex(lane.HarnessError, "--resume"):
            self.run_lane(request)
        second = self.run_lane(request, resume=True)
        self.assertEqual((second["state"], [attempt["rung"] for attempt in second["attempts"]], [attempt["outcome"] for attempt in second["attempts"]]),
                         ("complete", [256, 512, 512, 1024], ["finished", "interrupted", "finished", "finished"]))
        self.assertGreaterEqual(second["attempts"][2]["items_already_answered"], 1, "what the stopped rung had saved was not asked again")
        same = ("item_id", "reply_limit", "asked_at", "continued", "output_tokens", "scores", "reply_sha256", "hit_token_cap")
        self.assertEqual([[item[name] for name in same] for item in second["items"]], [[item[name] for name in same] for item in whole["items"]])
        self.assertEqual((second["escalation"]["re_asks"], second["escalation"]["rungs"][1]["server_starts"]), ("continued", 2))
        self.assertTrue(self.rescore()["harness_regrade_identical"])

    def test_a_stop_while_the_first_rung_is_made_ready_asks_nothing_and_is_continued(self):
        """As while the model's file is read, which takes a while: the whole run has heard it, and the rung's own part has not begun."""
        request, real = self.request(), lane.check_files
        for number in (signal.SIGTERM, signal.SIGINT):
            def told(checked):
                os.kill(os.getpid(), number)
                time.sleep(0.05)
                real(checked)

            with mock.patch.object(lane, "check_files", told), self.assertRaisesRegex(lane.HarnessError, "^interrupted"):
                self.run_lane(request, resume=(self.out / "run.json").is_file())
            self.assertFalse(index.asked_before(self.out))
        self.assertEqual(self.run_lane(request, resume=True)["state"], "complete")

    def test_a_stop_between_two_rungs_is_continued_with_the_next_rung(self):
        request, real, calls = self.request(), lane._run_locked, []

        def once(*given, **more):
            calls.append(more["rung"]["names"]["limit"])
            report = real(*given, **more)
            if len(calls) == 1:  # Ctrl-C just after the first rung has ended
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.2)
            return report

        with mock.patch.object(lane, "_run_locked", side_effect=once):
            first = self.run_lane(request)
        self.assertEqual((calls, first["state"], first["escalation"]["stopped_by"], [rung["state"] for rung in first["escalation"]["rungs"]]),
                         ([256], "incomplete", "interrupted", ["complete", "not_asked_yet", "not_asked_yet"]))
        second = self.run_lane(request, resume=True)
        self.assertEqual((second["state"], [attempt["rung"] for attempt in second["attempts"]], [item["reply_limit"] for item in second["items"]]),
                         ("complete", [256, 512, 1024], [256, 512, 1024, 1024]))

    def test_a_folder_that_a_kill_left_after_a_rung_is_known_as_asked_and_goes_on_from_there(self):
        """The run's own run.json names no attempt until the run ends, so what a kill leaves is a copy of the folder from before that."""
        request, real, left = {**self.request(), "concurrency": 2}, lane._run_locked, self.work / "killed"

        def copied(*given, **more):
            report = real(*given, **more)
            if not left.exists():
                shutil.copytree(self.out, left)
            return report

        with mock.patch.object(lane, "_run_locked", side_effect=copied):
            self.run_lane(request)
        self.assertEqual((lane._load(left / "run.json")["attempts"], len(lane._load(left / "rungs/256/run.json")["attempts"])), ([], 1))
        self.assertEqual((index.asked_before(left), index.settled_limits(left), index.settled_slots(left), index.settled_on_card(left)), (True, [256, 512, 1024], 2, False))
        self.out = left
        report = self.run_lane(request, resume=True)
        self.assertEqual((report["state"], [attempt["rung"] for attempt in report["attempts"]]), ("complete", [256, 512, 1024]), "the first limit is not asked again")

    def test_a_regrade_grades_every_rung_again_and_compares_the_final_replies(self):
        report = self.run_lane(self.request())
        again = self.rescore()
        self.assertEqual((again["harness_regrade_identical"], again["authors_scorer_identical"], again["items"], again["model_server_used"], again["escalation"]),
                         (True, True, 4, False, {"rungs_regraded": [256, 512, 1024]}))
        self.assertEqual(again["metrics"]["prompt_level_loose"], {"run": 3, "harness_regrade_mismatches": [], "authors_scorer": 3, "authors_scorer_mismatches": []})
        self.assertEqual((again["report_sha256"], lane._load(self.out / "rescore.json")), (lane._digest(report), again))
        self.assertTrue(all((self.out / "rungs" / str(limit) / "rescore.json").is_file() for limit in (256, 512, 1024)))

        def regraded(changed):
            """A regrade in which the harness gives other grades to these (rung, place in the rung) replies."""
            def grades(home, private, *rest):
                found = saved_grades(home, private, *rest)
                return [{name: 1.0 - value for name, value in grade.items()} if (int(private.parent.name), place) in changed else grade for place, grade in enumerate(found)]
            with mock.patch.object(lane, "_regrade_evalscope", side_effect=grades), mock.patch.object(lane, "_authors_grades", side_effect=saved_authors_grades):
                return lane.rescore(self.out, self.work / "cache")

        # Another grade for a reply that was then asked again changes no score, and is not held against the run.
        self.assertTrue(regraded({(256, 1), (512, 2)})["harness_regrade_identical"])
        # Another grade for a final reply is the finding. Question 3's final reply is the first of the last rung.
        other = regraded({(1024, 0)})
        self.assertEqual((other["harness_regrade_identical"], other["metrics"]["prompt_level_loose"]["harness_regrade_mismatches"], other["metrics"]["prompt_level_loose"]["run"]), (False, ["3"], 3))

    def test_a_regrade_refuses_a_report_or_a_rung_that_is_not_what_the_run_left(self):
        report = self.run_lane(self.request())
        path = self.out / "report.json"

        def refused(words, kind=lane.REGRADE_CONTRADICTED):
            with self.assertRaisesRegex(lane.RescoreError, words) as error:
                self.rescore()
            self.assertEqual(error.exception.kind, kind)
            self.assertEqual(lane.failed_regrade(self.out, lane._load(path))["kind"], kind)

        for change in (lambda edited: edited["items"][3].update(hit_token_cap=False), lambda edited: edited["items"][1].update(reply_limit=256),
                       lambda edited: edited["escalation"].update(re_asks="none"), lambda edited: edited["escalation"]["rungs"][0].update(ran_out=0),
                       lambda edited: edited["escalation"].update(not_ended_at_the_ceiling=0), lambda edited: edited.pop("caveats"),
                       lambda edited: edited["summary"]["scores"]["prompt_level_loose"].update(passed=4)):
            edited = json.loads(json.dumps(report))
            change(edited)
            path.write_text(json.dumps(edited))
            refused("does not say what the folders of its rungs say")
        path.write_text(json.dumps(report))
        # A rung's own files are checked by the lane's regrade of that rung.
        log = self.out / "rungs/1024/private/harness/reviews/stand-in/ifbench_default.jsonl"
        before = log.read_text()
        log.write_text(before.replace("1.0", "0.0"))
        refused("saved log changed since the run")
        log.write_text(before)
        # A rung's report that was changed is another report than the one the run added up.
        rung = self.out / "rungs/512/report.json"
        kept = rung.read_text()
        changed = json.loads(kept)
        changed["items"][0]["scores"]["prompt_level_loose"] = 0.0
        rung.write_text(json.dumps(changed))
        refused("does not say what the folders of its rungs say")
        rung.write_text(kept)
        # A rung that asked other items than those that ran out before it does not belong to this run.
        first = self.out / "rungs/256/report.json"
        kept = first.read_text()
        changed = json.loads(kept)
        changed["items"][0].update(hit_token_cap=True)
        first.write_text(json.dumps(changed))
        refused("did not ask exactly the items whose reply ran out on the rung before it")
        first.write_text(kept)
        (self.out / "run.json").write_text(json.dumps({**lane._load(self.out / "run.json"), "state": "incomplete"}))
        refused("run.json holds other settings, or does not say that the run was completed")
        (self.out / "run.json").write_text(json.dumps({**lane._load(self.out / "run.json"), "state": "complete"}))
        self.assertTrue(self.rescore()["harness_regrade_identical"])
        self.assertIsNone(lane.failed_regrade(self.out, report))

    def test_a_benchmark_of_many_replies_keeps_its_fixed_limit_and_its_report_says_so(self):
        with mock.patch.object(escalate, "ESCALATES", ()), mock.patch.dict(lane.MULTI_TIMING, {}), mock.patch.object(lane, "MANY_REPLIES", {"ifbench"}):
            report = self.run_lane(self.request())
            self.assertEqual(report["escalation"], {"escalates": False, "limits": [256], "why": escalate.MANY_REPLIES})
            self.assertEqual(report["identity"]["escalation"], {"first_tokens": 256, "factor": 2, "ceiling_tokens": 1024, "limits": [256], "escalates": False})
            self.assertEqual((report["state"], report["summary"]["hit_token_cap"], len(report["attempts"]), "reply_limit" in report["items"][0]), ("complete", 3, 1, False))
            self.assertFalse((self.out / "rungs").exists())
            again = self.rescore()
            self.assertEqual((again["harness_regrade_identical"], "escalation" in again), (True, False))
            with self.assertRaisesRegex(lane.HarnessError, "already complete"):
                self.run_lane(self.request(), resume=True)

    def test_an_escalated_run_is_not_compared_question_by_question_yet(self):
        report = self.run_lane(self.request())
        again = self.rescore()
        with self.assertRaisesRegex(lane.HarnessError, "escalating reply limits, or one rung of it, cannot be compared question by question yet"):
            compare.check_parity(report, again)
        with self.assertRaisesRegex(lane.HarnessError, "cannot be compared question by question yet"):
            compare.check_parity(self.rung(256), lane._load(self.out / "rungs/256/rescore.json"))

    def test_the_command_line_runs_shows_and_continues_an_escalated_run(self):
        request = self.request()
        request["limits"]["total_output_tokens"] = 1000  # enough for the first rung, which writes 868
        asked = self.work / "request.json"
        asked.write_text(json.dumps(request))
        printed = io.StringIO()
        with mock.patch.object(lane, "default_cache", return_value=self.work / "cache"), contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["public-benchmark", "run", "--request-file", str(asked), "--output", str(self.out)]), 3, "no score yet: --resume continues it")
            shown = json.loads(printed.getvalue())
            self.assertEqual((shown["state"], shown["escalation"]["stopped_by"], shown["escalation"]["limits"]), ("incomplete", "output_token_limit", [256, 512, 1024]))
            request["limits"]["total_output_tokens"] = 100000
            asked.write_text(json.dumps(request))
            printed.seek(0)
            printed.truncate()
            self.assertEqual(cli.main(["public-benchmark", "run", "--request-file", str(asked), "--output", str(self.out), "--resume"]), 0)
            shown = json.loads(printed.getvalue())
            self.assertEqual((shown["state"], shown["escalation"]["re_asks"], shown["escalation"]["not_ended_at_the_ceiling"]), ("complete", "continued", 1))

    def test_a_refused_first_rung_leaves_no_report_and_a_folder_that_can_be_started_again(self):
        request = self.request()
        request["server"]["gpu_layers"] = 99
        with mock.patch.object(lane, "readiness_problem", return_value="memory pressure is elevated or unknown (level 2)"), self.assertRaisesRegex(lane.HarnessError, "not started"):
            self.run_lane(request)
        self.assertFalse((self.out / "report.json").exists())
        self.assertEqual(lane._load(self.out / "run.json")["state"], "incomplete")
        self.assertEqual(self.run_lane(request, resume=True)["state"], "complete")


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealHarnessTests(unittest.TestCase):
    """The rungs with the real, pinned harnesses and the stand-in server, whose replies depend on the limit. No model runs.

    Opt-in, as test_public_harness_real.py is: `infergrade public-benchmark prepare --harness inspect --panel gpqa-diamond-198-v1`
    (and `--harness evalscope` for the IFBench test), then INFERGRADE_TEST_PUBLIC_HARNESS=1. A test whose harness or data is
    not prepared is skipped, or fails with INFERGRADE_TEST_PUBLIC_HARNESS_REQUIRED=1, as in the Linux job that prepares them.
    """

    # By a word of the question: one that never ends, one that ends within the third limit, one within the second, and the rest within the first.
    NEEDS = [["energy", None], ["mass", 600], ["reaction", 300], ["", 100]]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.cache, self.out = lane.default_cache(), self.work / "out"
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def prepared(self, panel):
        spec = lane.harness_pins(lane.load_pins(), panel["harness"])
        home = lane.harness_home(spec, self.cache)
        try:
            lane._verified(home, spec, panel, self.cache)
            if panel["harness"] == "evalscope":
                lane.read_rows(home, panel)
        except lane.HarnessError as error:
            problem = "the harness or this panel's data is not prepared (%s)" % error
            if os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS_REQUIRED") == "1":
                self.fail(problem)
            self.skipTest(problem)

    def request(self, panel, **behavior):
        return {**make_request(self.work, **{"needs": self.NEEDS, **behavior}), "panel": panel, "escalation": {"ceiling_tokens": 1024}}

    def requests(self, request):
        return [json.loads(line) for line in Path(request["model"]["path"] + ".requests").read_text().splitlines()]

    def check(self, panel, request, report):
        """What has to hold for any escalated run of this stand-in model, whatever the questions are."""
        steps, rungs = report["escalation"], report["escalation"]["rungs"]
        self.assertEqual((report["state"], [rung["state"] for rung in rungs]), ("complete", ["complete"] * 3), report["attempts"])
        self.assertEqual([item["item_id"] for item in report["items"]], panel["item_ids"])
        # Each rung asked exactly what ran out before it, and every kind of reply is there.
        self.assertEqual([rung["asked"] for rung in rungs], [len(panel["item_ids"]), rungs[0]["ran_out"], rungs[1]["ran_out"]])
        self.assertTrue(all(rung["ended"] > 0 and rung["ran_out"] > 0 and rung["without_a_reply"] == 0 for rung in rungs), rungs)
        self.assertEqual((steps["not_ended_at_the_ceiling"], report["summary"]["hit_token_cap"]), (rungs[2]["ran_out"], rungs[2]["ran_out"]))
        # The reply of each item is the one that the stand-in model gives at the limit where it first has room.
        wanted = {None: (1024, True, 1024), 600: (1024, False, 600), 300: (512, False, 300), 100: (256, False, 100)}
        sent = {digest: place for place, digest in enumerate(panel["sent_sha256"])} if isinstance(panel.get("sent_sha256", [None])[0], str) else None
        for item in report["items"]:
            self.assertIn((item["reply_limit"], item["hit_token_cap"], item["output_tokens"]), wanted.values(), item)
            self.assertEqual(item["asked_at"], [256, 512, 1024][:[256, 512, 1024].index(item["reply_limit"]) + 1])
            self.assertEqual(item["continued"], None if item["reply_limit"] == 256 else True)
        # The real harness kept the thinking of every reply, and each re-asked reply was read from its log and begins with the one before it.
        again = rungs[1]["asked"] + rungs[2]["asked"]
        self.assertEqual((steps["re_asks"], steps["re_asks_checked"]), ("continued", {"replies_asked_again": again, "began_with_the_earlier_reply": again}))
        # What reached the server: each rung's limit with each of its questions, and nothing else that differs.
        bodies = self.requests(request)
        self.assertEqual(sorted({body["max_tokens"] for body in bodies}), [256, 512, 1024])
        for limit, rung in zip((256, 512, 1024), rungs):
            self.assertEqual(len({lane._digest(body["messages"]) for body in bodies if body["max_tokens"] == limit}), rung["asked"])
        self.assertEqual(len({lane._digest({name: value for name, value in body.items() if name not in ("messages", "max_tokens")}) for body in bodies}), 1)
        if sent is not None:
            self.assertLessEqual({hashlib.sha256(body["messages"][0]["content"].encode()).hexdigest() for body in bodies}, set(sent))
        return again

    def test_gpqa_diamond_escalates_through_the_real_inspect_and_every_rung_is_regraded(self):
        panel = lane.load_panel("gpqa-diamond-50-v1")
        self.prepared(panel)
        request = self.request("gpqa-diamond-50-v1", answers="letters", delay=0.05)
        stopped = threading.Event()

        def interrupt():  # once, inside the second rung
            while not stopped.wait(0.05):
                done = self.out / "rungs/512/private/harness"
                if lane.inspect_log.progress(done)[0] >= 2:
                    return os.kill(os.getpid(), signal.SIGINT)

        watcher = threading.Thread(target=interrupt, daemon=True)
        watcher.start()
        try:
            first = lane.run(request, self.out, self.cache, poll_seconds=0.1)
        finally:
            stopped.set()
            watcher.join()
        self.assertEqual((first["state"], first["escalation"]["stopped_by"], [rung["state"] for rung in first["escalation"]["rungs"]]),
                         ("incomplete", "interrupted", ["complete", "incomplete", "not_asked_yet"]))
        report = lane.run(request, self.out, self.cache, resume=True, poll_seconds=0.1)
        self.check(panel, request, report)
        self.assertEqual([attempt["rung"] for attempt in report["attempts"]], [256, 512, 512, 1024])
        self.assertGreaterEqual(report["attempts"][2]["items_already_answered"], 2)
        # Each rung's own identity: the items it asked, the context of its limit, and the questions as the harness took them from the archive.
        second = lane._load(self.out / "rungs/512/report.json")
        self.assertEqual((second["identity"]["rung"]["asks"], second["identity"]["server"]["context_tokens"], second["identity"]["harness"]["questions_sha256"]),
                         ([item["item_id"] for item in second["items"]], 4352, panel["dataset"]["member_sha256"]))
        self.assertEqual(lane._load(lane.inspect_log.latest_log(self.out / "rungs/1024/private/harness"))["eval"]["config"]["epochs"], 1)
        regraded = lane.rescore(self.out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["authors_scorer_identical"], regraded["escalation"]), (True, None, {"rungs_regraded": [256, 512, 1024]}))
        self.assertTrue(0 < regraded["metrics"]["correct"]["run"] < 50, regraded)
        self.assertEqual(regraded["metrics"]["correct"]["run"], report["summary"]["scores"]["correct"]["passed"])
        with self.assertRaisesRegex(lane.HarnessError, "cannot be compared question by question yet"):
            compare.load(self.out)

    def test_a_re_ask_that_draws_another_reply_is_found_in_the_real_logs(self):
        panel = lane.load_panel("mmlu-pro-28-v1")
        self.prepared(panel)
        request = {**self.request("mmlu-pro-28-v1", answers="letters", draws_again=True), "concurrency": 2}
        request["escalation"] = {"ceiling_tokens": 512}
        report = lane.run(request, self.out, self.cache, poll_seconds=0.1)
        steps = report["escalation"]
        self.assertEqual((report["state"], steps["re_asks"], steps["re_asks_expected"], steps["re_asks_checked"]["began_with_the_earlier_reply"], [rung["at_once"] for rung in steps["rungs"]]),
                         ("complete", "asked_again", "asked_again", 0, [2, 2]))  # nothing is known of the memory, so as many as at first
        self.assertGreater(steps["re_asks_checked"]["replies_asked_again"], 0)
        self.assertTrue(lane.rescore(self.out, self.cache)["harness_regrade_identical"])

    def test_ifbench_escalates_through_the_real_evalscope_and_the_authors_scorer_grades_the_final_replies(self):
        panel = lane.load_panel("ifbench-30-v1")
        self.prepared(panel)
        request = self.request("ifbench-30-v1", needs=[], needs_spread=[100, 300, 600, None])  # by each question's digest, as its words say little
        report = lane.run(request, self.out, self.cache, poll_seconds=0.1)
        self.check(panel, request, report)
        regraded = lane.rescore(self.out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["authors_scorer_identical"], regraded["escalation"]), (True, True, {"rungs_regraded": [256, 512, 1024]}))

    # Fixed replies to named questions, for the pinned scorers: [reply, tokens that it needs, its grades]. The letters are what
    # models replied on 25 December 2026. Under limits of 256 and 512, one that needs 300 is asked again and one that never ends stays cut off.
    CONTROLS = {
        "gpqa_diamond": ("gpqa-diamond-50-v1", {
            "recafnH3RRnMBXEb1": ["ANSWER: D", 100, {"correct": 1.0}], "recZdZxsN0AxDx0pB": ["ANSWER: D", 100, {"correct": 0.0}],
            "reccVBrYdwsB84fGy": ["ANSWER: D", 300, {"correct": 1.0}], "recclFbsjbaiVVnnV": ["ANSWER: B", None, {"correct": 0.0}]}),
        "mmlu_pro": ("mmlu-pro-compare-batch-1-v1", {
            6065: ["ANSWER: B", 100, {"correct": 1.0}], 1305: ["ANSWER: E", 100, {"correct": 0.0}],
            3566: ["ANSWER: F", 300, {"correct": 1.0}], 10278: ["ANSWER: E", None, {"correct": 0.0}]}),
        "ifbench": ("ifbench-30-v1", {
            # Five words, each a given number of times. Lines that each begin further in. Every 29th word in Japanese, which holds here only without the title.
            "3": ["cloud" + " rhythm" * 2 + " fish" * 3 + " puzzle" * 5 + " dawn" * 7, 100, {"prompt_level_loose": 1.0, "prompt_level_strict": 1.0}],
            "75": ["one\ntwo\nthree\nfour", 100, {"prompt_level_loose": 0.0, "prompt_level_strict": 0.0}],
            "48": ["Title\n" + "word " * 28 + "\u5f7c", 100, {"prompt_level_loose": 1.0, "prompt_level_strict": 0.0}],
            "35": ["Every mark: one, two; three. Four! Five? Six?!", 300, {"prompt_level_loose": 1.0, "prompt_level_strict": 1.0}],  # every punctuation mark
            "169": ["One. Two. Six.", None, {"prompt_level_loose": 0.0, "prompt_level_strict": 0.0}]})}

    def test_named_right_and_wrong_replies_get_their_grades_from_the_pinned_scorers_and_reach_the_index(self):
        rows = []
        for name, _ in self.CONTROLS.values():
            self.prepared(lane.load_panel(name))
        for component, (name, controls) in self.CONTROLS.items():
            with self.subTest(component):
                panel, metrics = lane.load_panel(name), lane.METRICS[lane.load_panel(name)["benchmark"]]
                if panel["harness"] == "evalscope":
                    home = lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache)
                    sent = [hashlib.sha256(row["prompt"].encode()).hexdigest() for row in lane.read_rows(home, panel)]
                else:
                    sent = panel["sent_sha256"]
                asked = {item: sent[panel["item_ids"].index(item)] for item in controls}
                work = self.work / component
                work.mkdir()
                request = {**make_request(work, replies=[[asked[item], reply] for item, (reply, _, _) in controls.items()],
                                          needs=[*([asked[item], tokens] for item, (_, tokens, _) in controls.items()), ["", 100]]), "panel": name, "escalation": {"ceiling_tokens": 512}}
                report = lane.run(request, work / "out", self.cache, poll_seconds=0.1)
                self.assertEqual((report["state"], [rung["asked"] for rung in report["escalation"]["rungs"]]), ("complete", [len(sent), 2]), report["attempts"])
                items = {item["item_id"]: item for item in report["items"]}
                self.assertEqual({item: items[item]["scores"] for item in controls}, {item: grades for item, (_, _, grades) in controls.items()})
                self.assertEqual({item: (items[item]["reply_limit"], items[item]["hit_token_cap"]) for item in controls},
                                 {item: (256 if tokens == 100 else 512, tokens is None) for item, (_, tokens, _) in controls.items()})
                # Every other question got an empty reply. It is wrong and stays in the denominator.
                self.assertEqual({tuple(item["scores"].values()) for item in report["items"] if item["item_id"] not in controls}, {(0.0,) * len(metrics)})
                for metric in metrics:
                    passed, score = int(sum(grades[metric] for _, _, grades in controls.values())), report["summary"]["scores"][metric]
                    self.assertEqual((score["passed"], score["rate"], report["summary"]["graded"]), (passed, passed / len(sent), len(sent)))
                regraded = lane.rescore(work / "out", self.cache)
                self.assertEqual((regraded["harness_regrade_identical"], regraded["authors_scorer_identical"]), (True, True if component == "ifbench" else None))
                rows.append(index.component_result(component, name, work / "out", {}))
        # 2 of 50 and 2 of 50 in one category, 3 of 30 by the loose grade in the other: (4 + 10) / 2. By the strict grade it would be 5.3.
        found = index.index_of(rows)
        self.assertEqual((found["value"], found["verified"], {name: one["value"] for name, one in found["categories"].items()}),
                         (7.0, True, {"reasoning_and_knowledge": 4.0, "context_and_instructions": 10.0}), rows)


class RequiredHarnessTests(unittest.TestCase):
    """The named control above with an empty cache: a skip by default, and a failure where the harness is required."""

    def outcome(self, **required):
        case = RealHarnessTests("test_named_right_and_wrong_replies_get_their_grades_from_the_pinned_scorers_and_reach_the_index")
        result = unittest.TestResult()
        with tempfile.TemporaryDirectory() as empty, mock.patch.dict(os.environ, {"INFERGRADE_HARNESS_CACHE_DIR": empty}), \
                mock.patch.object(RealHarnessTests, "__unittest_skip__", False, create=True):  # as if it was opted in to
            os.environ.pop("INFERGRADE_TEST_PUBLIC_HARNESS_REQUIRED", None)
            os.environ.update(required)
            case.run(result)
        self.assertEqual((result.testsRun, result.errors), (1, []))
        return [why for _, why in result.skipped], [why for _, why in result.failures]

    def test_an_unprepared_harness_skips_the_named_control(self):
        skipped, failed = self.outcome()
        self.assertEqual((len(skipped), failed), (1, []))
        self.assertIn("not prepared", skipped[0])

    def test_an_unprepared_harness_fails_the_named_control_where_it_is_required(self):
        skipped, failed = self.outcome(INFERGRADE_TEST_PUBLIC_HARNESS_REQUIRED="1")
        self.assertEqual((skipped, len(failed)), ([], 1))
        self.assertIn("not prepared", failed[0])


if __name__ == "__main__":
    unittest.main()
