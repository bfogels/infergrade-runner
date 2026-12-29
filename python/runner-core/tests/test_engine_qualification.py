"""The gate for new llama.cpp builds, tried on stand-in builds that each have one fault.

No model runs. Speed and graded answers are invented here, except in the opt-in tests, which
use the real AIPerf and Inspect (INFERGRADE_TEST_PUBLIC_HARNESS=1) against the stand-in server.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import cli
from infergrade import endpoint_performance as perf
from infergrade import engine_qualification as gate
from infergrade import public_harness as lane
import test_public_harness_compare as compare_tests
from test_public_harness import FAKE_SERVER
import own_python

ON_GPU = ["CPU_Mapped model 20", "MTL0_Mapped model 1000", "MTL0 KV 100", "MTL0 compute 80", "CPU compute 10"]
GOOD = {"thinks": "if_asked", "renders": "whole", "buffers": ON_GPU, "gpu": "MTL0 (Test GPU)"}
QUESTIONS = {"short-%d" % n: [{"role": "user", "content": "question %d about one two three four five" % n}] for n in range(6)}
QUESTIONS.update({"long-%d" % n: [{"role": "user", "content": "passage %d" % n}, {"role": "assistant", "content": "yes"}, {"role": "user", "content": "question %d about six seven eight nine ten" % n}]
                  for n in range(2)})
NO_LOSS = {"problem": None, "budget_specific": False, "items": 350, "passed": {"comparator": 200.0, "candidate": 200.0}, "verdict": "no_damage_beyond_margin", "change_detected": None}
STEADY = (1.0, 1.004, 0.998, 1.002, 0.996, 1.001)
REQUESTS = gate.load_data()["requests"]


def timed_rows(pace, count=15):
    return [{"request": n, "outcome": "answered", "first_token_ms": 100.0 * pace, "total_ms": (100.0 + 20 * 100 + n) * pace, "tokens": 101, "prompt_tokens": 40 + n,
             "finish_reason": "stop", "streamed": {"content": "said", "reasoning": ""}} for n in range(count)]


OWN = {"short-%d" % n: {"error": None, "content": "said", "reasoning": "", "tokens": 101, "finish": "stop"} for n in range(15)}  # the same without streaming


def slowdown(in_use, candidate, *answers):
    return gate.pair_slowdown(in_use, candidate, answers or (OWN, OWN))


def two_looks(rng, spread, slowdowns):
    """One made-up qualification of speed: "pass", "fail" or "unproven", and after how many pairs. Each measure varies by itself."""
    drawn = [[math.log(slow) + rng.gauss(0, spread) for _ in range(12)] for slow in slowdowns]
    for pairs, threshold in gate.RULES["speed_looks"]:
        sides = [gate.speed_side(logs[:pairs], threshold)[0] for logs in drawn]
        if "open" not in sides or "slower" in sides:
            return "fail" if "slower" in sides else "pass", pairs
    return "unproven", pairs


def long_rows(pace, extra=0):
    """Two conversations of three questions. The follow-ups reuse their prompt and tell nothing about reading."""
    return [{"request": n, "kind": perf.KINDS[n % 3], "outcome": "answered", "first_token_ms": (100.0 if n % 3 == 1 else 6000.0 + n) * pace, "total_ms": 7000.0 * pace, "tokens": 32,
             "prompt_tokens": 2700 + n + extra, "reused_prompt_tokens": 2500 if n % 3 == 1 else 0, "finish_reason": "length", "inline_thinking": False, "separate_thinking": False} for n in range(6)]


def reports(short=None, long=None, pace=1.0):
    return {name: {"levels": [{"requests": rows}]} for name, rows in (("short", short or timed_rows(pace)), ("long", long or long_rows(pace)))}


class GateCase(unittest.TestCase):
    """Two stand-in builds and one stand-in model. Every fault lives in a build, never in the model."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.model = self.work / "model.gguf"
        self.model.write_text(json.dumps(GOOD))
        self.sentinel = {**gate.load_data()["sentinels"][0], "family": "stand-in", "sha256": lane._sha256_file(self.model), "size_bytes": self.model.stat().st_size}
        self.timed = []
        data = {**gate.load_data(), "sentinels": [self.sentinel, {**self.sentinel, "family": "other", "sha256": "0" * 64}]}
        for where, name, value in ((gate, "load_data", mock.Mock(return_value=data)), (gate, "questions", mock.Mock(return_value=QUESTIONS)), (gate, "SETTLE_SECONDS", 0),
                                   (lane, "competing_benchmark", mock.Mock(return_value=False)), (lane, "readiness_problem", mock.Mock(return_value=None)),
                                   (perf, "run", self.fake_speed), (time, "sleep", lambda seconds, sleep=time.sleep: sleep(min(seconds, 0.05)))):  # the lane looks twice a second
            patcher = mock.patch.object(where, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        fewer = mock.patch.dict(gate.RULES, speed_short={"requests": 6, "tokens": 128})
        fewer.start()
        self.addCleanup(fewer.stop)
        quiet = mock.patch.dict(os.environ, INFERGRADE_HARNESS_CACHE_DIR=str(self.work / "cache"))
        quiet.start()
        os.environ.pop("LD_LIBRARY_PATH", None)  # CI sets it for its Python, and the gate refuses it. The patch puts it back
        self.addCleanup(quiet.stop)
        (self.work / "cache").mkdir()

    def fake_speed(self, request, output, cache):
        """A finished AIPerf report. A build's "pace" makes every request that much longer, and "reads" only its long prompts."""
        length, role = output.name, output.parent.name
        self.timed += [role] if length == "short" else []
        behavior = json.loads((Path(request["server"]["binary"]).parent / "build.json").read_text())
        pace = behavior.get("pace", 1.0) * STEADY[len(self.timed) // 2 % len(STEADY)] ** (len(self.timed) % 2)
        rows = timed_rows(pace, 6) if length == "short" else long_rows(pace * behavior.get("reads", 1.0), extra=len(self.timed) % 2)
        own = json.loads((output.parents[4] / (role + ".json")).read_text())["answers"]
        raw = output / "private/load-1/profile_export_raw.jsonl"
        raw.parent.mkdir(parents=True)
        with raw.open("w") as handle:
            for row in rows if length == "short" else ():
                said = own["short-%d" % row["request"]]
                text = {"leaks": "<think>hm</think>" + said["content"], "garbled": "####", "short": said["content"][:9]}.get(behavior.get("streams"), said["content"])
                row.update(tokens=17 if behavior.get("streams") == "short" else said["tokens"], finish_reason=said["finish"])
                handle.write(json.dumps({"metadata": {"benchmark_phase": "profiling", "session_num": row["request"]},
                                         "responses": [{"packets": [{"value": json.dumps({"choices": [{"delta": {"content": part}}]})} for part in (text[:4], text[4:])] + [{"value": "[DONE]"}]}]}) + "\n")
        for row in rows if length == "long" else ():
            row.update({"inline_thinking": behavior.get("long_streams") == "leaks", "tokens": 20 if behavior.get("long_streams") == "short" else 32})
            if behavior.get("forgets") and row["kind"] == "follow_up":
                row.update(reused_prompt_tokens=0 if behavior["forgets"] == "says so" else 2500, first_token_ms=6000.0)
        for row in rows[:behavior.get("drops", 0)]:
            row["outcome"] = "failed"
        self.assertEqual((request["workload"] == perf.DOCUMENTS, request["load"]["requests_per_level"]), (length == "long", len(rows)))
        return {"state": "complete", "stopped_by": None, "levels": [{"peak_pressure_level": 1, "requests": rows}]}

    def build(self, name, **behavior):
        folder = self.work / name
        folder.mkdir()
        binary = folder / "llama-server"
        binary.write_text("#!%s\n" % own_python.LINE + FAKE_SERVER.read_text())
        binary.chmod(0o755)
        (folder / "libllama.so").write_text(name)
        (folder / "build.json").write_text(json.dumps({"build": "b1-%s" % name, **behavior}))
        return binary

    def qualify(self, candidate, platform="metal", in_use=None, output="out", **options):
        builds = {"in_use": in_use or self.work / "old" / "llama-server", "candidate": candidate}
        if not builds["in_use"].exists():
            self.build("old")
        return gate.qualify(self.sentinel, self.model, builds, platform, self.work / output, self.work / "cache", **options)

    def assertRejected(self, record, check, words):
        self.assertEqual((record["outcome"], [name for name, found in record["checks"].items() if found["status"] == "fail"]), ("rejected", [check]), record["why"])
        self.assertIn(words, record["checks"][check]["why"])


class BuildTests(GateCase):
    def test_an_identical_build_qualifies_for_its_exact_files_only(self):
        new = self.build("new")
        record = self.qualify(new)
        self.assertEqual((record["outcome"], record["why"], {found["status"] for found in record["checks"].values()}), ("qualified", [], {"pass"}))
        self.assertEqual({length: found["same"] for length, found in record["checks"]["answers"]["in_use_against_itself"].items()}, {"short": 6, "long": 2})
        self.assertEqual(record["notes"], [gate.NOTE], "a reader of the record alone must learn how far to trust it")
        self.assertEqual(self.timed, ["in_use", "candidate", "candidate", "in_use"] * 3, "the order must alternate")
        text = (self.work / "out/metal-stand-in/record.json").read_text()
        for private in (str(self.work), "question 1", "Istanbul"):
            self.assertNotIn(private, text)
        files = {name: gate.build_files(self.work / name / "llama-server", name) for name in ("old", "new")}
        stands = gate.standing([json.loads(text)], files["new"], files["old"], "metal")
        self.assertEqual({family: found["outcome"] for family, found in stands.items()}, {"stand-in": "qualified", "other": "not_proven"})
        for candidate, in_use, platform in ((files["old"], files["new"], "metal"), (files["new"], files["new"], "metal"), (files["new"], files["old"], "cuda")):
            self.assertEqual(gate.standing([json.loads(text)], candidate, in_use, platform)["stand-in"]["outcome"], "not_proven")
        (self.work / "new/libllama.so").write_text("rebuilt")  # the same llama-server with another library is another build
        self.assertEqual(gate.standing([json.loads(text)], gate.build_files(new, "new"), files["old"], "metal")["stand-in"]["outcome"], "not_proven")

    def test_a_slower_build_is_rejected(self):
        self.assertRejected(self.qualify(self.build("new", pace=1.12)), "speed", "more than 5% slower")
        self.assertRejected(self.qualify(self.build("reader", reads=1.12), output="reader"), "speed", "more than 5% slower at reading long prompts")

    def test_wrong_short_answers_are_settled_by_grades_and_a_loss_rejects(self):
        new = self.build("new", wrong="short")
        record = self.qualify(new)
        self.assertEqual((record["outcome"], len(record["checks"]["answers"]["candidate_against_in_use"]["short"]["parted_clearly"])), ("not_proven", 6))
        self.assertIn("--graded", record["checks"]["answers"]["why"])
        worse = {**NO_LOSS, "passed": {"comparator": 200.0, "candidate": 120.0}, "verdict": "damage_beyond_margin", "change_detected": "loss"}
        with mock.patch.object(gate, "_grade", return_value=worse) as graded:
            record = self.qualify(new, graded=True, resume=True)
        self.assertEqual((graded.call_count, len(self.timed)), (1, 12), "a later --graded must not repeat what is done")
        self.assertRejected(record, "answers", "fewer graded questions")
        with mock.patch.object(gate, "_grade", return_value=NO_LOSS):
            record = self.qualify(new, graded=True, output="fine")
        self.assertEqual((record["outcome"], len(record["notes"])), ("qualified", 2), "a difference that grades cleared stays visible")

    def test_grades_never_clear_what_they_do_not_cover(self):
        """The graded panel sends one short message, without tools, history or thinking."""
        for name, behavior, check in (("long-answers", {"wrong": "long"}, "answers"), ("long-drift", {"long_drift": 0.012}, "answers"), ("thinking-answers", {"wrong": "thinking"}, "thinking"),
                                      ("other-prompt", {"ending": "<|reply|>"}, "template"), ("other-arguments", {"argument": "####"}, "tools"), ("everything", {"wrong": True}, "answers")):
            with self.subTest(name), mock.patch.object(gate, "_grade", return_value=NO_LOSS) as graded:
                record = self.qualify(self.build(name, **behavior), graded=True, output=name)
                self.assertEqual((record["outcome"], record["checks"][check]["status"], graded.call_count), ("not_proven", "unproven", 0), record["why"])
                self.assertIn("no graded panel covers", record["checks"][check]["why"])

    def test_a_flip_at_a_near_tie_is_noise_but_a_general_drift_is_not(self):
        record = self.qualify(self.build("new", flips="late"))
        self.assertEqual((record["outcome"], record["checks"]["answers"]["candidate_against_in_use"]["short"]["parted_at_a_near_tie"]), ("qualified", 6), record["why"])
        record = self.qualify(self.build("drifting", drift=0.05), output="drift")
        self.assertEqual((record["outcome"], record["checks"]["answers"]["candidate_against_in_use"]["short"]["same"]), ("not_proven", 6), "equal words do not hide moved probabilities")
        record = self.qualify(self.build("early", flips="early"), output="early")
        self.assertEqual(record["outcome"], "not_proven", "answers that part at once were hardly compared")
        self.assertLess(record["checks"]["answers"]["candidate_against_in_use"]["long"]["compared_share"], 0.5)

    def test_a_template_that_drops_anything_is_rejected(self):
        for how, where in (("broken", "system_and_history"), ("no_calls", "tool_answered"), ("no_parameters", "tools_offered")):
            with self.subTest(how):
                record = self.qualify(self.build(how, renders=how), output=how)
                self.assertRejected(record, "template", "part of a conversation")
                self.assertIn(where + ", thinking off", record["checks"]["template"]["lost"])

    def test_broken_tool_calls_are_rejected(self):
        for how, seen in (("text", "call left in the text"), ("cut", "unusable call")):
            with self.subTest(how):
                record = self.qualify(self.build(how, calls=how), output=how)
                self.assertRejected(record, "tools", "breaks tool calls")
                self.assertEqual(record["checks"]["tools"]["candidate"]["weather"], seen)
        self.assertEqual(self.timed, [], "a rejected build must not cost a speed test")

    def test_a_quiet_fallback_to_the_cpu_is_rejected(self):
        on_cpu = ["CPU_Mapped model 1020", "CPU KV 100", "CPU compute 90"]
        for name, behavior in (("no-gpu", {"no_gpu": True, "buffers": on_cpu, "gpu": None}), ("claims-gpu", {"buffers": on_cpu}), ("partly", {"offloaded": 6}),
                               ("cells", {"buffers": ON_GPU[:2] + ["CPU KV 100"] + ON_GPU[3:]}), ("compute", {"buffers": ON_GPU[:3] + ["CPU compute 90"]})):
            with self.subTest(name):
                self.assertRejected(self.qualify(self.build(name, **behavior), output=name), "device", "on the CPU")

    def test_what_the_new_build_does_not_say_is_not_proven(self):
        for name, behavior, check, words in (("silent", {"no_gpu": True, "buffers": []}, "device", "where the model's weights are"), ("no-cache-line", {"buffers": ON_GPU[:2] + ON_GPU[3:]}, "memory", "does not report its KV memory"),
                                             ("no-gpu-compute", {"buffers": ON_GPU[:3] + ON_GPU[4:]}, "device", "where its compute memory is"), ("no-gpu-name", {"gpu": None}, "device", "does not name its GPU"),
                                             ("cpu-compute-grows", {"buffers": ON_GPU[:4] + ["CPU compute 60"]}, "device", "compute memory on the CPU grew from 10 to 60 MiB"),
                                             ("new-kind", {"buffers": ON_GPU[:2] + ["MTL0 KV 50", "CPU swa 50"] + ON_GPU[3:]}, "memory", "reports swa memory"), ("other-gpu", {"gpu": "MTL0 (Other GPU)"}, "device", "not run on the same GPU"), ("same-name", {"build": "b1-old"}, "load", "both builds call themselves b1-old")):
            with self.subTest(name):
                record = self.qualify(self.build(name, **behavior), output=name)
                self.assertEqual((record["outcome"], record["checks"][check]["status"]), ("not_proven", "unproven"), record["why"])
                self.assertIn(words, record["checks"][check]["why"])

    def test_requests_that_fail_at_first_are_never_unseen(self):
        record = self.qualify(self.build("new", fails_first=True))
        self.assertEqual((record["outcome"], record["checks"]["answers"]["failed_first"], record["checks"]["tools"]["failed_first"]), ("not_proven", [0, 8], [0, 3]))
        self.assertIn("8 requests failed and worked only on the second try", record["checks"]["answers"]["why"])
        both = self.qualify(self.build("also", fails_first=True), in_use=self.build("shaky", fails_first=True), output="both")
        self.assertEqual((both["outcome"], both["checks"]["answers"]["failed_first"]), ("qualified", [8, 8]), "what the build in use does too is not held against the new one")

    def test_what_is_streamed_is_looked_at_and_not_only_timed(self):
        for name, behavior, words in (("leaks", {"streams": "leaks"}, "not the same when they are streamed"), ("garbled", {"streams": "garbled"}, "not the same when they are streamed"),
                                      ("cut", {"streams": "short"}, "6 replies of the new build are not the same"), ("long-leaks", {"long_streams": "leaks"}, "thinking comes back differently"),
                                      ("long-cut", {"long_streams": "short"}, "end sooner"), ("forgets", {"forgets": "says so"}, "reuses less of the earlier conversation"),
                                      ("claims", {"forgets": "quietly"}, "follow-up questions take 59.9 times as long")):
            with self.subTest(name):
                record = self.qualify(self.build(name, **behavior), output=name)
                self.assertEqual((record["outcome"], record["checks"]["speed"]["status"]), ("not_proven", "unproven"))
                self.assertIn(words, record["checks"]["speed"]["why"])

    def test_speed_that_is_still_open_gets_six_more_pairs_once(self):
        wobbly = [1.0, 1.09, 0.95, 1.09, 0.95, 1.07] + [1.0] * 6
        real = gate.pair_slowdown
        for later, outcome in ((wobbly, "qualified"), (wobbly[:6] * 2, "not_proven")):
            drawn = iter(later)

            def pair(*arguments, drawn=drawn):
                return {**real(*arguments), **dict.fromkeys(gate.MEASURES, next(drawn))}
            self.timed.clear()
            with self.subTest(outcome), mock.patch.object(gate, "pair_slowdown", pair):
                record = self.qualify(self.build("new-" + outcome), output=outcome)
                self.assertEqual((record["outcome"], record["checks"]["speed"]["pairs"], len(self.timed)), (outcome, 12, 24), record["why"])
        self.timed.clear()
        with mock.patch.object(gate, "pair_slowdown", lambda *arguments, drawn=iter(wobbly): {**real(*arguments), **dict.fromkeys(gate.MEASURES, next(drawn))}):
            record = self.qualify(self.build("open", wrong="long"), output="open")
        self.assertEqual((record["outcome"], len(self.timed)), ("not_proven", 12), "six more pairs could not change this outcome")

    def test_a_baseline_says_something_about_the_machine_only(self):
        old = self.build("old")
        record = self.qualify(old)
        self.assertEqual((record["outcome"], record["why"]), ("baseline_steady", []))
        self.assertFalse(gate.readable(record), "it must never count for a build")
        shaky = self.build("shaky", fails_first=True, pace=1.0)
        with mock.patch.object(gate, "pair_slowdown", lambda *arguments: {**dict.fromkeys((*gate.MEASURES, *gate.GUARDS), 1.0 + 0.3 * (len(self.timed) % 4 == 0)), "problem": None, "asked": 1, "left_out": 0,
                                                                            "failed": [0, 0], "long_replies_shorter": [0, 0]}):
            record = self.qualify(shaky, in_use=shaky, output="shaky")
        self.assertEqual(record["outcome"], "baseline_not_steady")

    def test_a_timed_request_that_fails_is_not_left_out_quietly(self):
        record = self.qualify(self.build("new", drops=1))
        self.assertEqual((record["outcome"], record["checks"]["speed"]["why"]), ("not_proven", "the new build failed 2 timed requests that the build in use answered"))
        self.assertEqual(self.timed, ["in_use", "candidate"], "measuring again would hide it")

    def test_metal_never_passes_as_cuda_and_a_gpu_build_never_as_cpu(self):
        for platform, words in (("cuda", "not a cuda result"), ("cpu", "not a cpu result")):
            record = self.qualify(self.build("new-" + platform), platform, output=platform)
            self.assertEqual((record["outcome"], record["checks"]["device"]["status"]), ("not_proven", "unproven"))
            self.assertIn(words, record["checks"]["device"]["why"])
        record = self.qualify(self.build("vulkan", buffers=["Vulkan0" + line[4:] if line.startswith("MTL0 ") else line.replace("MTL0_Mapped", "Vulkan0") for line in ON_GPU]), output="vulkan")
        self.assertEqual((record["outcome"], record["checks"]["device"]["why"]), ("not_proven", "a build uses Vulkan0, so this is not a metal result; use metal builds"))

    def test_a_crash_on_load_is_tried_twice_then_rejected(self):
        record = self.qualify(self.build("new", crash=True))
        self.assertRejected(record, "load", "it exited while loading the model, 2 times")
        self.assertEqual(len(list((self.work / "out/metal-stand-in/private/sessions/candidate").iterdir())), 2)
        self.assertEqual([found["status"] for name, found in record["checks"].items() if name != "load"], ["not_run"] * 8)
        self.assertRejected(self.qualify(self.build("dies", dies_on_answer=True), output="dies"), "load", "stopped while answering")

    def test_nothing_is_proven_if_the_build_in_use_cannot_open_the_model(self):
        record = self.qualify(self.build("new"), in_use=self.build("ancient", crash=True))
        self.assertEqual(record["outcome"], "not_proven")
        self.assertIn("the new build opens it", record["why"][0])

    def test_more_memory_is_rejected(self):
        record = self.qualify(self.build("new", buffers=ON_GPU[:3] + ["MTL0 compute 180", "CPU compute 10"]))
        self.assertRejected(record, "memory", "8.5% more memory")

    def test_thinking_must_stay_apart_and_switchable(self):
        self.assertRejected(self.qualify(self.build("new", leaks=True)), "thinking", "apart from the answer")
        self.assertRejected(self.qualify(self.build("stuck", switch=False), output="stuck"), "thinking", "no longer changes the prompt")
        record = self.qualify(self.build("always", thinks=True), output="always")
        self.assertRejected(record, "thinking", "although thinking is off")
        self.assertEqual(record["checks"]["thinking"]["off_with_thinking"], [0, 8])

    def test_a_server_without_probabilities_proves_nothing(self):
        record = self.qualify(self.build("new", no_logprobs=True))
        self.assertEqual((record["outcome"], record["checks"]["answers"]["status"]), ("not_proven", "unproven"))

    def test_one_crash_does_not_reject_and_does_not_pass(self):
        real, calls = gate.session, []

        def flaky(request, folder, *rest):
            calls.append(folder.parent.name)
            return {"state": "did not load", "why": "it exited"} if calls.count("candidate") == 1 and calls[-1] == "candidate" else real(request, folder, *rest)
        with mock.patch.object(gate, "session", flaky):
            record = self.qualify(self.build("new"))
        self.assertEqual((record["outcome"], record["checks"]["load"]["why"]), ("not_proven", "it worked only on the second try: it exited"))


class RunTests(GateCase):
    def command(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["engine-qualification", *map(str, arguments)])
        return code, out.getvalue(), err.getvalue()

    def arguments(self, action="run", *more):
        return (action, "--candidate", self.work / "new/llama-server", "--in-use", self.work / "old/llama-server", "--platform", "metal", *more)

    def test_a_stopped_run_proves_nothing_and_goes_on_where_it_was(self):
        self.build("old"), self.build("new")
        run = self.arguments("run", "--model", "stand-in=%s" % self.model, "--output", self.work / "out")
        real, held = gate.session, []

        def counted(request, folder, *rest):
            held.append(folder.parent.name)
            if held == ["in_use", "candidate"]:
                raise gate.Stopped("interrupted")
            return real(request, folder, *rest)
        with mock.patch.object(gate, "session", counted):
            code, out, err = self.command(*run)
            self.assertEqual((code, out, "--resume" in err), (3, "", True))
            self.assertFalse((self.work / "out/metal-stand-in/record.json").exists())
            self.assertEqual(self.command(*run)[0], 2, "an earlier run must not be overwritten")
            code, out, err = self.command(*run, "--resume")
        self.assertEqual((code, json.loads(out)["families"]["stand-in"]["outcome"], json.loads(out)["note"]), (0, "qualified", gate.NOTE), err)
        self.assertEqual(held, ["in_use", "candidate", "candidate", "in_use_again"])
        show = self.arguments("show", "--records", self.work / "out")
        code, out, _ = self.command(*show)
        shown = json.loads(out)
        self.assertEqual((code, shown["note"], shown["families"]["stand-in"]["outcome"], shown["families"]["other"]["why"]), (5, gate.NOTE, "qualified", ["no valid record"]))
        self.assertEqual([self.command(*show, "--family", family)[0] for family in ("stand-in", "other", "nobody")], [0, 5, 2], "0 only if everything shown is qualified")
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-serial"):
            self.assertIn("visible GPUs", json.loads(self.command(*run, "--resume")[1])["families"]["stand-in"]["why"][0])
        (self.work / "new/libllama.so").write_text("other")
        self.assertIn("other files", json.loads(self.command(*run, "--resume")[1])["families"]["stand-in"]["why"][0])

    def test_a_run_that_was_given_up_counts_against_the_build(self):
        self.build("old"), self.build("new")
        run = self.arguments("run", "--model", "stand-in=%s" % self.model, "--output")
        with mock.patch.object(perf, "run", side_effect=gate.Stopped("interrupted")):
            self.assertEqual(self.command(*run, self.work / "records/bad-day")[0], 3)
        self.assertEqual(self.command(*run, self.work / "records/good-day")[0], 0)
        show = self.arguments("show", "--records", self.work / "records", "--family", "stand-in")
        code, out, _ = self.command(*show)
        found = json.loads(out)["families"]["stand-in"]
        self.assertEqual((code, found["outcome"], found["unfinished"], found["against"][0]["outcome"]), (5, "not_proven", 1, "unfinished"))
        self.assertEqual(self.command(*run, self.work / "records/bad-day", "--resume")[0], 0)
        self.assertEqual(self.command(*show)[0], 0, "finishing it settles the matter")

    def test_a_gpu_serial_does_not_enter_the_record(self):
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-1234-serial"):
            record = self.qualify(self.build("new"))
        self.assertRegex(record["identity"]["machine"]["visible_gpus_sha256"], "^[0-9a-f]{64}$")
        self.assertNotIn("1234-serial", "".join(path.read_text() for path in (self.work / "out/metal-stand-in").glob("*.json")))

    def test_the_baseline_command(self):
        self.build("old")
        arguments = ("--platform", "metal", "--in-use", self.work / "old/llama-server", "--model", "stand-in=%s" % self.model, "--output", self.work / "base")
        code, out, _ = self.command("baseline", *arguments)
        self.assertEqual((code, json.loads(out)["families"]["stand-in"]["outcome"]), (0, "baseline_steady"))
        self.assertIn("use `baseline`", self.command("run", "--candidate", self.work / "old/llama-server", *arguments)[2])

    def test_ctrl_c_ends_a_waiting_request_and_its_server(self):
        new, started = self.build("new", delay=30), time.monotonic()
        timer = threading.Timer(2, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises((gate.Stopped, KeyboardInterrupt)):
            self.qualify(new)
        self.assertLess(time.monotonic() - started, 20, "it must not wait for the answer")
        self.assertNotIn(str(self.work), subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout)

    def test_a_half_measured_pair_is_measured_again_as_a_whole(self):
        new, real = self.build("new"), perf.run

        def stopped(request, output, cache):
            report = real(request, output, cache)
            return dict(report, stopped_by="interrupted", state="incomplete") if len(self.timed) == 4 and output.name == "long" else report
        with mock.patch.object(perf, "run", stopped), self.assertRaises(gate.Stopped):
            self.qualify(new)
        record = self.qualify(new, resume=True)
        self.assertEqual((record["outcome"], record["checks"]["speed"]["tries_thrown_away"]), ("qualified", 1))
        self.assertEqual(self.timed, ["in_use", "candidate", "candidate", "in_use"] + ["candidate", "in_use", "in_use", "candidate"] * 2 + ["candidate", "in_use"])

    def test_a_busy_machine_stops_the_run_and_blames_no_build(self):
        new = self.build("new")
        with mock.patch.object(lane, "readiness_problem", return_value="memory pressure is elevated"), self.assertRaisesRegex(gate.Stopped, "not ready"):
            self.qualify(new)
        answers = iter([None, None, "memory pressure is elevated"])  # calm before both loads, then pressure when the new build fails
        with mock.patch.object(lane, "readiness_problem", side_effect=lambda *_: next(answers)), self.assertRaisesRegex(gate.Stopped, "a server failed while"):
            self.qualify(self.build("crashing", crash=True), output="pressure")
        for trouble in (RuntimeError("Another public benchmark run is active."), lane.HarnessError("not started: memory pressure")):
            with self.subTest(str(trouble)), mock.patch.object(perf, "run", side_effect=trouble), self.assertRaises(gate.Stopped):
                self.qualify(new, resume=True)
        pressed = {"state": "complete", "stopped_by": None, "levels": [{"peak_pressure_level": 2, "requests": timed_rows(1.0)}]}
        with mock.patch.object(perf, "run", return_value=pressed), self.assertRaisesRegex(gate.Stopped, "pressure rose"):
            self.qualify(new, resume=True)
        self.assertFalse(list(self.work.rglob("record.json")))

    def test_a_missing_file_is_not_proven_and_the_other_families_still_run(self):
        self.build("old"), self.build("new")
        code, out, _ = self.command(*self.arguments("run", "--model", "other=%s" % (self.work / "gone.gguf"), "--model", "stand-in=%s" % self.model, "--output", self.work / "out"))
        found = json.loads(out)["families"]
        self.assertEqual((code, found["other"]["outcome"], found["stand-in"]["outcome"]), (2, "not_proven", "qualified"))
        self.assertIn("missing or is not the pinned", found["other"]["why"][0])

    def test_wrong_paths_and_names_are_refused(self):
        old, new = self.build("old"), self.build("new")
        (self.work / "copy").mkdir()
        for name in ("llama-server", "libllama.so"):
            (self.work / "copy" / name).write_bytes((self.work / "old" / name).read_bytes())
        with self.assertRaisesRegex(lane.HarnessError, "the same build"):
            self.qualify(self.work / "copy/llama-server")
        self.assertTrue(old.is_file())
        (self.work / "new/libllama.so").unlink()
        with self.assertRaisesRegex(lane.HarnessError, "no libraries beside"):
            self.qualify(new)
        for models in (["nobody=x"], ["stand-in"], ["stand-in=a", "stand-in=b"]):
            with self.subTest(models), self.assertRaises(lane.HarnessError):
                gate._chosen(models)
        with mock.patch.dict(os.environ, LD_LIBRARY_PATH="/old/build"), self.assertRaisesRegex(lane.HarnessError, "LD_LIBRARY_PATH"):
            self.qualify(new)
        with mock.patch("infergrade.runtimes.managed_llama_cpp_binary_path", return_value=None), self.assertRaisesRegex(lane.HarnessError, "--in-use"):
            gate._in_use(None)

    def test_only_the_build_in_use_gets_a_second_try_at_a_pair(self):
        real = perf.run
        for role, tries in (("in_use", 2), ("candidate", 1)):
            new = self.build("new-" + role)

            def broken(request, output, cache, role=role, failed=[]):  # noqa: B006 - remembers within one subtest
                if output.parent.name == role and role not in failed:
                    failed.append(role)
                    raise lane.HarnessError("the server exited while loading the model")
                return real(request, output, cache)
            with self.subTest(role), mock.patch.object(perf, "run", broken):
                record = self.qualify(new, output=role)
                self.assertEqual(record["outcome"], "qualified" if tries == 2 else "not_proven")
                self.assertEqual(len(list((self.work / role / "metal-stand-in/private/speed/pair-1").iterdir())), tries)

    def test_files_that_change_during_the_run_leave_no_record(self):
        new, real = self.build("new"), gate._measure_pair

        def meddled(*arguments):
            (self.work / "new/libllama.so").write_text("updated meanwhile")
            return real(*arguments)
        with mock.patch.object(gate, "_measure_pair", meddled), self.assertRaisesRegex(lane.HarnessError, "changed during the run"):
            self.qualify(new)
        self.assertFalse(list(self.work.rglob("record.json")))


class RuleTests(unittest.TestCase):
    def reply(self, ids, logprobs=None, others=None, **more):
        return {"error": None, "content": "x", "reasoning": "", "calls": [], "finish": "stop", "tokens": len(ids), "ids": ids, "logprobs": logprobs or [-0.1] * len(ids),
                "others": others or [{} for _ in ids], **more}

    def test_only_a_full_set_of_passes_qualifies(self):
        passes = {name: {"status": "pass"} for name in gate.CHECKS}
        self.assertEqual(gate.outcome(passes), "qualified")
        for status in ("not_run", "unproven", "graded", None):
            self.assertEqual(gate.outcome({**passes, "speed": {"status": status}}), "not_proven")
        self.assertEqual(gate.outcome({name: passes[name] for name in gate.CHECKS[1:]}), "not_proven")
        self.assertEqual(gate.outcome({**passes, "speed": {"status": "not_run"}, "load": {"status": "fail"}}), "rejected")
        self.assertEqual({found["status"] for found in gate.judge({}, "metal", REQUESTS).values()}, {"not_run"})

    def test_where_answers_part_decides_what_is_noise(self):
        half = math.log(0.5)
        one = {"q": self.reply([1, 2, 3], [-0.1, -0.2, -0.6], [{}, {}, {"3": -0.6, "4": -0.7}])}
        for label, other, noise in (("near tie in both", self.reply([1, 2, 4], [-0.1, -0.2, -0.6], [{}, {}, {"4": -0.6, "3": -0.7}]), True),
                                    ("the new build is sure of its token", self.reply([1, 2, 4], [-0.1, -0.2, -0.1], [{}, {}, {"4": -0.1, "3": -0.1 + half - 0.01}]), False),
                                    ("the old choice is not even listed", self.reply([1, 2, 4], [-0.1, -0.2, -0.6], [{}, {}, {"4": -0.6}]), False),
                                    ("one just stops", self.reply([1, 2], [-0.1, -0.2]), False), ("nothing comes back", self.reply([]), False),
                                    ("same tokens, other text", self.reply([1, 2, 3], [-0.1, -0.2, -0.6], content="y"), False),
                                    ("same tokens, moved odds", self.reply([1, 2, 3], [-0.12, -0.22, -0.62]), False), ("a repeat", copy.deepcopy(one["q"]), True)):
            with self.subTest(label):
                self.assertEqual(gate.is_noise(gate.compare_answers(one, {"q": other})), noise)
        self.assertFalse(gate.is_noise(gate.compare_answers(one, {})))

    def test_many_good_answers_cannot_hide_a_few_bad_ones(self):
        plain = {"short-%d" % n: self.reply([1] * 256) for n in range(30)}
        asked = {**plain, **{"long-%d" % n: self.reply([2] * 256) for n in range(4)}}
        step = lambda answers: {"state": "finished", "answers": answers}  # noqa: E731
        self.assertEqual(gate.check_answers(step(asked), step(asked), step(asked))["status"], "pass")
        moved = {**asked, **{"long-%d" % n: self.reply([2] * 256, [-0.18] * 256) for n in range(4)}}  # 0.08 each, 0.0094 over all tokens
        self.assertEqual(gate.check_answers(step(asked), step(moved), step(asked))["status"], "unproven")
        reworded = {**asked, "short-7": self.reply([1] * 256, content="y")}
        self.assertEqual(gate.check_answers(step(asked), step(reworded), step(asked))["status"], "unproven", "grades cannot clear text that differs for the same tokens")
        one_moved = {**asked, "short-7": self.reply([1] * 256, [-0.18] * 256)}
        self.assertEqual(gate.check_answers(step(asked), step(one_moved), step(asked))["status"], "graded")
        tie = [{"1": -0.7, "2": -0.7, "9": -0.7}] * 256
        early = [{name: self.reply([start, *reply["ids"][1:]], [-0.7] * 256, tie) for name, reply in asked.items()} for start in (1, 9)]
        early = [{name: {**reply, "ids": [2 if start == 1 and name.startswith("long") else start, *reply["ids"][1:]]} for name, reply in answers.items()} for start, answers in zip((1, 9), early)]
        self.assertEqual(gate.compare_answers(*early)["parted_at_a_near_tie"], 34)
        self.assertEqual(gate.check_answers(step(early[0]), step(early[1]), step(early[0]))["status"], "unproven", "nothing was compared after the first token")
        self.assertEqual(gate.check_answers(step(plain), step(plain), step(plain))["status"], "unproven", "no long question was asked")

    def test_a_build_in_use_that_does_not_repeat_itself_cannot_excuse_the_new_one(self):
        one, other = ({"%s-0" % length: self.reply(ids) for length in ("short", "long")} for ids in ([1, 2], [3, 4]))
        half = {**one, "short-0": other["short-0"]}
        step = lambda answers: {"state": "finished", "answers": answers}  # noqa: E731
        self.assertEqual([gate.check_answers(step(one), step(one), step(again))["status"] for again in (one, half, other)], ["pass", "graded", "unproven"])
        self.assertEqual(gate.check_answers(step(one), step(one), None)["status"], "not_run")
        silent = {"q": self.reply([1, 2], content="")}
        self.assertEqual(gate.check_answers(step(silent), step(silent), step(silent))["status"], "unproven")
        failed = gate.check_answers(step(one), step({**one, "long-0": {"error": "HTTP 500"}}), step(one))
        self.assertEqual((failed["status"], failed["why"]), ("fail", "it fails on 1 of 2 questions that the build in use answers"))

    def test_tool_calls(self):
        weather, _, required = REQUESTS["tools"]
        call = lambda name, given, **more: {"error": None, "content": "", "reasoning": "", "finish": "tool_calls", **more, "calls": [{"function": {"name": name, "arguments": given}}]}  # noqa: E731
        right = call("get_current_weather", '{"location": "Istanbul"}')
        words, text = ({"error": None, "content": said, "reasoning": "", "finish": "stop", "calls": []} for said in ("Sunny.", 'get_current_weather("Istanbul")'))
        for reply, expected in ((right, "call"), (call("get_current_weather", {"location": "x"}), "call"), (call("get_current_weather", "{}"), "unusable call"), (call("other", "{}"), "unusable call"),
                                (call("get_current_weather", '{"loc'), "unusable call"), (call("get_current_weather", '"location"'), "unusable call"), (words, "no call"), (text, "call left in the text"), ({"error": "HTTP 500"}, "error")):
            self.assertEqual(gate.tool_outcome(weather, reply), expected)
        python = call("python", '{"code": "1"}')
        step = lambda one, two: {"tools": {"weather": one, "hello_world": python, "required": two}}  # noqa: E731
        good = step(right, python)
        for after, status in ((good, "pass"), (step(words, python), "unproven"), (step(text, python), "fail"), (step(right, words), "fail"),
                              (step(call("get_current_weather", {"location": "Istanbul"}), python), "pass"), (step(call("get_current_weather", '{"location": "Ankara"}'), python), "unproven"),
                              (step(call("get_current_weather", '{"location": "Istanbul"}', finish="stop"), python), "unproven")):
            self.assertEqual(gate.check_tools(good, after, REQUESTS)["status"], status)
        self.assertEqual(gate.check_tools(step(words, python), good, REQUESTS)["status"], "unproven", "calling where the old build used words is another behavior")
        self.assertEqual(gate.check_tools(step(text, python), good, REQUESTS)["status"], "pass", "a repaired call is not a fault")
        for broken in (text, call("get_current_weather", '{"loc'), {"error": "HTTP 500"}):
            self.assertIn("broken tool call", gate.check_tools(step(words, python), step(broken, python), REQUESTS)["why"])
        broken = {"tools": dict.fromkeys(("weather", "hello_world", "required"), words)}
        self.assertEqual(gate.check_tools(broken, good, REQUESTS)["status"], "unproven", "a build in use that calls nothing proves nothing")
        self.assertEqual(required["tool_choice"], "required")

    def test_memory_lines_of_a_real_server(self):
        log = ("0.00.121.904 I load_tensors:   CPU_Mapped model buffer size =    35.16 MiB\n0.00.121.904 I load_tensors:  MTL0_Mapped model buffer size =   636.18 MiB\n"
               "0.00.123.1 I llama_kv_cache:       MTL0 KV buffer size =     8.00 MiB\n0.00.123.2 I llama_kv_cache:       MTL0 KV buffer size =     4.00 MiB\n"
               "0.00.130.526 I sched_reserve:       MTL0 compute buffer size =    90.50 MiB\n0.00.130.6 I sched_reserve:       MTL0 compute buffer size =    70.50 MiB\n"
               "0.00.130.7 I llama_context: n_ctx         = 768\n")
        self.assertEqual(gate.memory_by_kind(log), {"model": {"CPU": 35.16, "MTL0": 636.18}, "KV": {"MTL0": 12.0}, "compute": {"MTL0": 70.5}})
        self.assertEqual([platform for platform, named in gate.PLATFORMS.items() if named.match("CUDA_Host")], ["cpu"], "pinned host memory is not a GPU")

    def test_equal_cards_with_other_addresses_are_not_the_same_gpu(self):
        step = lambda address: {"memory": {"model": {"CUDA0": 9.0}}, "server": {"gpu_layers_offloaded": 9, "gpu_layers_total": 9}, "gpu": ["CUDA0 (RTX) (0000:%s)" % address]}  # noqa: E731
        self.assertEqual([gate.check_device(step("01"), step(other), "cuda")["status"] for other in ("01", "02")], ["pass", "unproven"])
        self.assertEqual(gate.check_device(step("01"), step("02"), "cuda")["gpu"], [["RTX"], ["RTX"]], "a record names the card, not its address")
        silent = {**step("01"), "gpu": []}
        self.assertEqual(gate.check_device(silent, silent, "cuda")["why"], "the server does not name its GPU")

    def test_memory_that_shrinks_is_not_memory_that_moved(self):
        step = lambda **sizes: {"memory": {"model": {"MTL0": 1000.0}, "compute": {"MTL0": 80.0, "CPU": 10.0, **sizes}}, "server": {"gpu_layers_offloaded": 9, "gpu_layers_total": 9}, "gpu": ["MTL0 (M)"]}  # noqa: E731
        self.assertEqual([gate.check_device(step(), step(MTL0=size, CPU=rest), "metal")["status"] for size, rest in ((40.0, 10.0), (40.0, 50.0), (80.0, 20.0), (80.0, 30.0))], ["pass", "fail", "pass", "unproven"])

    def test_losing_the_thinking_switch_is_a_fault(self):
        thought = self.reply([1], content="109", reasoning="hm")
        step = lambda switch: {"server": {"thinking_switch": switch}, "thinking": {"sum": thought}, "answers": {"q": dict(thought, reasoning="")}}  # noqa: E731
        self.assertEqual([gate.check_thinking(step(True), step(now))["status"] for now in (True, False, None)], ["pass", "fail", "unproven"])
        cut = step(True)
        cut["thinking"] = {"sum": dict(thought, finish="length", content="")}
        self.assertEqual(gate.check_thinking(step(True), cut)["status"], "unproven", "the end of thinking was never seen")
        leaky = step(True)
        leaky["answers"] = {"q": dict(thought, reasoning="", content="<think>hm</think>109")}
        self.assertEqual(gate.check_thinking(step(True), leaky)["newly_leaked"], 1)
        self.assertEqual([gate.check_thinking(*both)["status"] for both in ((step(True), leaky), (leaky, step(True)), (leaky, leaky))], ["fail", "pass", "pass"],
                         "the same tokens with thinking now in the answer is a fault; a leak the build in use has too is not new")

    def test_thinking_is_compared_at_its_start_and_has_to_end(self):
        def step(*replies):
            return {"server": {"thinking_switch": True}, "thinking": dict(zip("ab", replies)), "answers": {"q": self.reply([1], content="109")}}
        thought = [self.reply([n] * 600, content="109", reasoning="hm") for n in (1, 2)]
        late = self.reply([1] * 300 + [9] * 300, content="109", reasoning="hmm")
        early = self.reply([1] * 200 + [9] * 400, content="109", reasoning="hmm")
        endless = self.reply([2] * 600, content="", reasoning="hm", finish="length")
        self.assertEqual([gate.check_thinking(step(*thought), step(other, thought[1]))["status"] for other in (thought[0], late, early)], ["pass", "pass", "unproven"])
        found = gate.check_thinking(step(*thought), step(thought[0], endless))
        self.assertEqual((found["status"], "does not finish" in found["why"]), ("unproven", True))

    def test_every_question_with_thinking_on_counts(self):
        def step(one, two):
            replies = {"separate": self.reply([1], content="109", reasoning="hm"), "mixed in": self.reply([1], content="<think>hm</think>109"), "none": self.reply([1], content="109")}
            return {"server": {"thinking_switch": True}, "thinking": {"a": replies[one], "b": replies[two]}, "answers": {"q": replies["none"]}}
        for before, after, status in ((("separate", "none"), ("separate", "mixed in"), "fail"), (("separate", "separate"), ("separate", "none"), "fail"), (("separate", "mixed in"), ("separate", "none"), "unproven"),
                                      (("separate", "none"), ("separate", "none"), "pass")):
            self.assertEqual(gate.check_thinking(step(*before), step(*after))["status"], status, (before, after))
        self.assertIn("shows no thinking", gate.check_thinking(step("separate", "mixed in"), step("separate", "none"))["why"])


class SpeedTests(unittest.TestCase):
    def pairs(self, *slowdowns, **other):
        return [{"problem": None, "tries": 1, "left_out": 0, "failed": [0, 0], "long_replies_shorter": [0, 0], **dict.fromkeys(gate.GUARDS, 1.0), **dict.fromkeys(gate.MEASURES, value), **other} for value in slowdowns]

    def test_the_whole_interval_decides(self):
        for label, slowdowns, status in (("equal", (1.0, 1.01, 0.99, 1.0, 1.01, 0.99), "pass"), ("faster", (0.5, 0.51, 0.49, 0.5, 0.5, 0.5), "pass"), ("slower", (1.1, 1.11, 1.09, 1.1, 1.12, 1.1), "fail"),
                                         ("at the limit", (1.05, 1.06, 1.04, 1.05, 1.05, 1.05), "unproven"), ("too noisy", (0.8, 1.3, 0.9, 1.2, 1.0, 0.9), "unproven"), ("too few", (1.0, 1.0, 1.0), "unproven"), ("between the looks", (1.0,) * 9, "unproven"), ("twelve", (1.0,) * 12, "pass"), ("none", (), "not_run")):
            with self.subTest(label):
                self.assertEqual(gate.check_speed(self.pairs(*slowdowns))["status"], status)
        self.assertEqual(gate.check_speed(self.pairs(*[1.0] * 6, first_token=1.2))["why"], "it is more than 5% slower at the first token")
        self.assertEqual(gate.check_speed(self.pairs(*[1.0] * 5) + [{"problem": "client_failed", "tries": 2}])["status"], "unproven")

    def test_questions_that_were_not_timed_twice_do_not_count(self):
        good = reports()
        found = slowdown(good, reports(pace=1.1))
        self.assertEqual((found["problem"], found["asked"], found["left_out"], [round(found[name], 6) for name in gate.MEASURES]), (None, 19, 0, [1.1, 1.1, 1.1]))

        def changed(rows, count, **change):
            return [{**row, **change} if n < count else row for n, row in enumerate(rows)]
        brief = {name: {**own, "tokens": 3} if name in ("short-0", "short-1", "short-2") else own for name, own in OWN.items()}
        short = slowdown(good, reports(short=changed(timed_rows(1.0), 3, tokens=3)), OWN, brief)
        self.assertEqual((short["problem"], short["left_out"]), (None, 3), "what was left out is always shown")
        self.assertIn("6 of 19", slowdown(good, reports(short=changed(timed_rows(1.0), 6, prompt_tokens=99)))["problem"])
        for failing in (reports(short=changed(timed_rows(1.0), 1, outcome="failed")), reports(long=changed(long_rows(1.0), 2, outcome="no_answer"))):
            self.assertIn("the new build failed", slowdown(good, failing)["problem"])
        self.assertIsNone(slowdown(reports(short=changed(timed_rows(1.0), 1, outcome="failed")), good)["problem"], "a failure of the build in use is not held against the new one")
        crossed = slowdown(reports(short=changed(timed_rows(1.0), 1, outcome="failed")), reports(long=changed(long_rows(1.0), 1, outcome="failed")))
        self.assertEqual((crossed["failed"], "failed 1 timed" in crossed["problem"]), ([1, 1], True), "equal counts are not the same questions")
        for other in (reports(short=changed(timed_rows(1.0), 15, prompt_tokens=99)), reports(long=long_rows(1.0, extra=300)), reports(long=changed(long_rows(1.0), 6, reused_prompt_tokens=2690))):
            self.assertIsNotNone(slowdown(good, other)["problem"], "another prompt is another task")

    def test_a_slowdown_in_few_questions_or_after_long_prompts_is_not_hidden(self):
        rows = timed_rows(1.0)
        for row in rows[:7]:
            row.update(total_ms=row["total_ms"] * 2 - 100, first_token_ms=200.0)
        found = slowdown(reports(), reports(short=rows))
        self.assertEqual((round(found["per_token"], 6), round(found["first_token"], 6)), (1.0, 1.0), "the middle value does not see it")
        self.assertGreater(found["summed_writing"], 1.4)
        long = [{**row, "total_ms": row["first_token_ms"] + (row["total_ms"] - row["first_token_ms"]) * 5} for row in long_rows(1.0)]
        self.assertAlmostEqual(slowdown(reports(), reports(long=long))["long_writing"], 5.0)
        for name, words in (("summed_writing", "all short questions together, writing takes over 10% longer"), ("long_writing", "writing after a long prompt takes over 10% longer")):
            self.assertEqual(gate.check_speed(self.pairs(*[1.0] * 6, **{name: 1.3}))["why"], words)

    def test_a_harmless_flip_does_not_look_like_a_streaming_fault(self):
        """The new build answers one question with other words, streamed or not."""
        other = {**OWN, "short-3": {**OWN["short-3"], "content": "put otherwise", "tokens": 90}}
        rows = timed_rows(1.0)
        rows[3].update(tokens=90, streamed={"content": "put otherwise", "reasoning": ""})
        self.assertIsNone(slowdown(reports(), reports(short=rows), OWN, other)["problem"])
        self.assertIn("1 replies of the new build are not the same", slowdown(reports(), reports(short=rows))["problem"])
        self.assertIn("could not be checked", slowdown(reports(), reports(), {}, OWN)["problem"], "without a control nothing was checked")

    def test_a_long_answer_is_streamed_up_to_the_shorter_limit(self):
        pieces = ["one", " two"] + [" x"] * 126 + [" three"] * 128
        own = {"error": None, "content": "".join(pieces), "reasoning": "", "tokens": 256, "finish": "length", "texts": pieces}
        row = {"tokens": 128, "finish_reason": "length", "streamed": {"content": "".join(pieces[:128]), "reasoning": ""}}
        self.assertFalse(gate._same_streamed(row, {**own, "texts": None}), "without each token's text nothing is checked")
        self.assertFalse(gate._same_streamed(row, {**own, "reasoning": "hm"}), "thinking makes the cut unknown")
        for change, same in (({}, True), ({"streamed": {"content": "one two", "reasoning": ""}}, False), ({"streamed": {"content": "word " * 128, "reasoning": ""}}, False), ({"finish_reason": "stop"}, False), ({"tokens": 90}, False), ({"inline_thinking": True}, False), ({"streamed": {"content": "one too", "reasoning": ""}}, False), ({"streamed": {"content": "one two", "reasoning": "hm"}}, False)):
            self.assertEqual(gate._same_streamed({**row, **change}, own), same, change)

    def test_the_documented_chances_are_what_two_looks_give(self):
        # Spread between pairs in %: a good build passes after six pairs, or after up to twelve; one exactly 5% slower at one
        # thing passes; and the real slowdown in % that twelve pairs reject 4 times in 5.
        rows = {2: (0.99, 1.00, 0.04, 6.9), 3: (0.69, 1.00, 0.04, 7.8), 4: (0.30, 0.92, 0.03, 8.8), 5: (0.12, 0.66, 0.02, 9.8), 8: (0.01, 0.12, 0.01, 12.7)}
        rng, limit, runs = random.Random(1), 1 + gate.RULES["speed_tolerance"], 1500
        for spread, (first, ever, slow, rejected) in rows.items():
            good = [two_looks(rng, spread / 100, (1.0, 1.0, 1.0)) for _ in range(runs)]
            bad = [two_looks(rng, spread / 100, (limit, 1.0, 1.0)) for _ in range(runs)]
            self.assertAlmostEqual(sum(one == ("pass", 6) for one in good) / runs, first, delta=0.05, msg=spread)
            self.assertAlmostEqual(sum(one[0] == "pass" for one in good) / runs, ever, delta=0.05, msg=spread)
            self.assertAlmostEqual(sum(one[0] == "pass" for one in bad) / runs, slow, delta=0.02, msg=spread)
            self.assertLess(slow, 0.051)
            self.assertAlmostEqual(100 * (gate.rejected_from(spread / 100, *gate.RULES["speed_looks"][1]) - 1), rejected, delta=0.051)
        for pairs, threshold in gate.RULES["speed_looks"]:
            self.assertAlmostEqual(gate.chance_above(threshold, pairs, 0), 0.025, delta=0.0005)


class GradedTests(unittest.TestCase):
    made, seal = compare_tests.CompareTests.made, compare_tests.CompareTests.seal
    BUILDS = {role: {"binary_sha256": first * 64, "libraries_sha256": second * 64} for role, first, second in (("in_use", "1", "2"), ("candidate", "3", "4"))}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def compare(self, wrong, in_use_wrong=range(100), name="candidate", **options):
        server = lambda role: {"server": {"binary_sha256": self.BUILDS[role]["binary_sha256"], "beside_binary_sha256": self.BUILDS[role]["libraries_sha256"], "context_tokens": 8192}}  # noqa: E731
        folders = {"in_use": self.made("in_use", in_use_wrong, identity=server("in_use"), server={"build": "b1"}),
                   "candidate": self.made(name, wrong, **{"identity": server("candidate"), "server": {"build": "b2", "chat_template_sha256": "u"}, **options})}
        return gate.compare_graded(folders, self.BUILDS)

    def settled(self, graded):
        return gate.settle({"status": "graded", "why": "its answers differ"}, graded)["status"]

    def test_grades_decide_what_a_difference_means(self):
        for label, wrong, in_use, status in (("as good", range(100), range(100), "pass"), ("better", range(50), range(100), "pass"), ("a collapse", range(200), range(100), "fail"),
                                             ("unresolved", list(range(80)) + list(range(100, 135)), range(100), "unproven"), ("a small but certain loss", range(108), range(100), "unproven"),
                                             ("guessing in both", range(320), range(320), "unproven")):
            with self.subTest(label):
                self.assertEqual(self.settled({"problem": None, **self.compare(wrong, in_use)}), status)
        self.assertEqual([self.settled(graded) for graded in (None, {"problem": "client failed"})], ["unproven", "unproven"])

    def test_the_record_keeps_how_often_the_method_is_wrong(self):
        for wrong, status in ((100, "pass"), (126, "fail")):
            graded = self.compare(range(wrong))
            self.assertEqual(self.settled(graded), status)
            whole = gate.paired.compare(graded["gains"], graded["losses"], graded["items"], gate.RULES["graded_margin"])
            self.assertEqual(graded["items_for_equivalence"], whole["items_for_equivalence"])
            self.assertEqual(graded["method_check"]["worst_error"], gate.paired.worst_errors(350, 0.05))
            # A record from before these fields existed settles in the same way.
            self.assertEqual(self.settled({key: value for key, value in graded.items() if key not in ("method_check", "items_for_equivalence")}), status)

    def test_only_the_build_may_differ(self):
        with self.assertRaisesRegex(lane.HarnessError, "another build"):
            self.compare(range(100), identity={"server": {"binary_sha256": "9" * 64, "beside_binary_sha256": "4" * 64, "context_tokens": 8192}})
        with self.assertRaisesRegex(lane.HarnessError, "gpu_layers"):
            self.compare(range(100), server={"build": "b2", "gpu_layers_offloaded": 4})
        with self.assertRaisesRegex(lane.HarnessError, "different model files"):
            self.compare(range(100), model="b")

    def test_a_pass_that_depends_on_cut_off_answers_cannot_qualify_a_build(self):
        cut = [{"hit_token_cap": True, "finish_reason": "max_tokens", "output_tokens": 4096}] * 35
        same = self.compare(range(100), items=cut)
        self.assertEqual(same["verdict"], "no_damage_beyond_margin")
        self.assertEqual(self.settled(same), "unproven")
        self.assertTrue(same["budget_specific"])
        check = same["cut_off_check"]
        self.assertEqual(check["cut_off_in_either"], 35)
        self.assertEqual(check["cut_off_counted_as_lost"]["verdict"], "damage_beyond_margin")
        self.assertEqual(check["cut_off_counted_as_won"]["change_detected"], "gain")
        control = self.compare(range(100))
        self.assertFalse(control["budget_specific"])
        self.assertEqual(self.settled(control), "pass")
        del control["budget_specific"]
        self.assertEqual(self.settled(control), "unproven")

    def test_a_weak_run_settles_nothing(self):
        cut = [{"hit_token_cap": True, "finish_reason": "max_tokens", "output_tokens": 4096}] * 60
        self.assertEqual(self.settled({"problem": None, **self.compare(range(100), items=cut)}), "unproven")


class RecordTests(unittest.TestCase):
    def record(self, status="pass", **identity):
        sentinel = gate.load_data()["sentinels"][0]
        known = {"platform": "metal", "family": sentinel["family"], "model": {"sha256": sentinel["sha256"]}, "in_use": {"a": 1}, "candidate": {"a": 2}, "rules": gate.RULES,
                 "requests_sha256": lane._digest(REQUESTS), **identity}
        checks = {name: {"status": status, "why": None} for name in gate.CHECKS}
        return {"record_version": gate.RECORD_VERSION, "identity": known, "identity_sha256": lane._digest(known), "checks": checks, "outcome": gate.outcome(checks), "why": []}

    def stand(self, *records):
        return gate.standing([json.loads(json.dumps(record)) for record in records], {"a": 2}, {"a": 1}, "metal")[gate.load_data()["sentinels"][0]["family"]]

    def stands(self, *records):
        return self.stand(*records)["outcome"]

    def test_a_record_counts_only_for_what_it_tested(self):
        self.assertEqual((self.stands(self.record()), self.stands(self.record("fail")), self.stands()), ("qualified", "rejected", "not_proven"))
        for label, change in (("model", {"model": {"sha256": "0" * 64}}), ("platform", {"platform": "cpu"}), ("build", {"candidate": {"a": 3}}), ("in use", {"in_use": {"a": 3}}),
                              ("rules", {"rules": {**gate.RULES, "speed_tolerance": 0.5}}), ("requests", {"requests_sha256": "0"})):
            with self.subTest(label):
                self.assertEqual(self.stands(self.record(**change)), "not_proven")

    def test_edited_and_contradicting_records_prove_nothing(self):
        for edit in (lambda r: r.update(outcome="qualified"), lambda r: r["checks"].pop("speed"), lambda r: r["identity"].update(family="x"), lambda r: r.clear()):
            record = self.record("unproven")
            edit(record)
            self.assertEqual(self.stands(record), "not_proven")

    def test_trying_again_never_undoes_a_run(self):
        crashed = {**self.record("unproven"), "why": ["load: it worked only on the second try: it exited"]}
        for earlier in (self.record("fail"), crashed):
            found = self.stand(earlier, *[self.record()] * 5)
            self.assertEqual((found["outcome"], found["records"], [one["why"] for one in found["against"]]), ("not_proven", 6, [earlier["why"]]))
            self.assertIn("does not undo", found["why"][0])
        self.assertEqual((self.stands(crashed, self.record("fail")), self.stands(self.record(), self.record())), ("rejected", "qualified"))
        old = {**self.record("fail"), "record_version": "infergrade.engine_qualification_record.experimental_v1"}
        self.assertEqual((self.stands(old), self.stand(old, self.record())["set_aside"]), ("not_proven", 1), "a record under other rules counts for nothing, but shows")


class SentinelTests(unittest.TestCase):
    def test_every_sentinel_is_one_pinned_public_file(self):
        sentinels = gate.load_data()["sentinels"]
        for key in ("family", "architecture", "sha256"):
            self.assertEqual(len({one[key] for one in sentinels}), len(sentinels), key)
        for one in sentinels:
            self.assertRegex(one["revision"] + one["sha256"], "^[0-9a-f]{104}$")
            self.assertRegex(one["family"], lane._LABEL)
            self.assertGreaterEqual(one["released"], "2026-05")
            self.assertTrue(one["reason"] and one["license"] and one["file"].endswith(".gguf") and "-of-0" not in one["file"])
            self.assertLess(one["size_bytes"], one["fits_memory_gb"] * 1e9)
        self.assertGreaterEqual(sum(one["fits_memory_gb"] <= 16 for one in sentinels), 5)
        policy = lane._load(gate.runner_root() / "runtime/llama_cpp_release_policy.json")
        pinned = {row.get("artifact"): row.get("sha256") for row in policy["model_canaries"]}
        self.assertTrue(all(pinned.get("hf://%s/%s" % (one["repository"], one["file"]), one["sha256"]) == one["sha256"] for one in sentinels), "one file, one digest")

    def test_the_pinned_release_is_read_not_repeated(self):
        release = lane._load(gate.runner_root() / "runtime/llama_cpp_native_releases.json")["binary_release"]
        self.assertEqual([gate._pinned(build) for build in (release + "-abc123", "b1-abc", None)], [True, False, False])


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealHarnessTests(GateCase):
    """The real clients against two stand-in builds. The figures say nothing about a model."""
    BUSY = [[round(0.02 * n, 3), "content", "word "] for n in range(1, 21)]

    def setUp(self):
        self.cache = lane.default_cache()
        self.real_run, self.real_questions = perf.run, gate.questions
        super().setUp()

    def requests(self, **behavior):
        binaries = {"in_use": self.build("old", stream=self.BUSY), "candidate": self.build("new", **behavior)}
        builds = {role: gate.build_files(path, role) for role, path in binaries.items()}
        return {role: gate.server_request(self.sentinel, self.model, binaries[role], builds[role], "metal") for role in binaries}, builds

    def test_a_slower_stream_shows_in_a_real_pair(self):
        requests, _ = self.requests(stream=[[round(1.5 * when, 3), kind, text] for when, kind, text in self.BUSY])
        said = {"short-%d" % n: {"error": None, "content": ("word " * 20).strip(), "reasoning": "", "tokens": 20, "finish": "stop"} for n in range(4)}
        with mock.patch.object(perf, "run", self.real_run), mock.patch.dict(gate.RULES, speed_short={"requests": 4, "tokens": 64}, speed_long={"requests": 3, "tokens": 32}):
            pair = gate._measure_pair(1, requests, [said, said], self.work, self.cache, lambda line: None)
        self.assertEqual((pair["problem"], pair["asked"], pair["left_out"], pair["order"]), (None, 6, 0, ["in_use", "candidate"]), pair)
        self.assertAlmostEqual(pair["per_token"], 1.5, delta=0.12)
        self.assertGreater(pair["reading"], 1.1)

    def test_the_public_questions_are_there(self):
        asked = self.real_questions(self.cache)
        self.assertEqual((len(asked), [message["role"] for message in asked["long-0"]]), (34, ["user", "assistant", "user", "assistant", "user"]))
        self.assertGreater(min(len(asked["long-%d" % n][0]["content"]) for n in range(4)), 2000)

    def test_both_builds_are_graded_and_compared(self):
        requests, builds = self.requests(answers="mmlu", wrong=True)
        with mock.patch.dict(gate.RULES, graded_panel="mmlu-pro-28-v1"):
            graded = gate._grade(requests, builds, self.work, self.cache, lambda line: None)
        self.assertEqual((graded["problem"], graded["items"]), (None, 28), graded)
        self.assertEqual(gate.settle({"status": "graded", "why": "x"}, graded)["status"], "unproven", "a stand-in that guesses cannot show that nothing was lost")


if __name__ == "__main__":
    unittest.main()
