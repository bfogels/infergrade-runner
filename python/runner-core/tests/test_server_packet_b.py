"""Acceptance rules, limits, resuming, forecast and archive of server packet B. No download, GPU or model.

The last class is opt-in, like test_public_harness_real. It sends the packet's own requests
through the real harnesses to a stand-in server.
"""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("server_packet_b", ROOT / "scripts/server_packet_b.py")
packet = importlib.util.module_from_spec(SPEC)
with mock.patch.object(sys, "path", list(sys.path)):
    SPEC.loader.exec_module(packet)

first, lane, agent = packet.first, packet.lane, packet.agent
COMMIT, SERVER = "c" * 40, "5" * 64
MEASURED = [name for name in packet.STEPS if "scicode" not in name]
GPU = {"name": "NVIDIA GeForce RTX 4090", "memory.free": "24000"}


def seen(accelerator, context):
    layers = 42 if accelerator == "cuda" else None
    return {"build": "b13368-7b923e60", "chat_template_sha256": "t", "context_tokens_per_slot": context, "slots": 1, "thinking_switch": True,
            "served_model_sha256": "m", "gpu_layers_offloaded": layers, "gpu_layers_total": layers}


def asked_by(name, accelerator):
    """The request as a report repeats it: without the two local paths."""
    request = packet.request_for(name, {"server": "/s", "server_sha256": SERVER}, accelerator, Path("/w"))
    del request["model"]["path"], request["server"]["binary"]
    return request


def text_report(name, accelerator="cuda", change=lambda report: None, seconds=lambda n: 10.0 + n / 10, tokens=lambda n: 20):
    """A report as the lane writes it. `change` edits it before the totals are made, so the totals agree with the edit."""
    asked, request = packet.settings(name, accelerator), asked_by(name, accelerator)
    panel = lane.load_panel(asked["panel"])
    metrics, on = lane.METRICS[panel["benchmark"]], name.endswith("native")
    harness = {"lock_sha256": lane.load_pins()["harnesses"][panel["harness"]]["lock_sha256"]}
    identity = lane._identity({**request, "model": {**request["model"], "path": "/m"}}, panel, harness, 5000)
    identity["server"]["beside_binary_sha256"] = "b"
    content = [{"type": "reasoning", "reasoning": "x"}, {"type": "text", "text": "reply"}] if on else "reply"
    items = [lane._item(item, content, "stop", 100, tokens(n), seconds(n), None, dict.fromkeys(metrics, float(n % 2)), metrics, 10**6) for n, item in enumerate(panel["item_ids"])]
    if "strata" in panel:
        items = [{**item, "stratum": stratum, "grading_note": None} for item, stratum in zip(items, panel["strata"])]
    server = seen(accelerator, asked["context_tokens"])
    started_with = lane.server_command({"model": {**request["model"], "path": "<model>"}, "server": {**request["server"], "binary": "<llama-server>"}}, 5000)
    made = {**dict.fromkeys(packet.text_fields()), "report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": identity,
            "reported_server": server, "items": items, "experimental": True, "publishable": False, "model_label": request["model"]["label"], "requested_server": {"arguments": started_with},
            "attempts": [{"outcome": "finished", "wall_seconds": 850.0, "server": server, "server_logged": {"generations": len(items), "output_tokens": 10**6}}], "thinking": {"requested": "on" if on else "off"}}
    change(made)
    made["summary"] = lane.summarize(items, metrics) if made["items"] == [] else lane.summarize(made["items"], metrics)
    made["thinking"]["verdict"] = lane.reasoning_verdict(made["reported_server"], made["summary"])
    if "observed" in made and made["items"]:
        made["observed"] = lane.public_harness_evidence.observed(made["items"], metrics, lane._CONTINUOUS, asked["limits"]["output_tokens_per_item"])
    made["identity_sha256"] = lane._digest(made["identity"])
    return made


def regrade_of(report, **change):
    """As `rescore` writes it."""
    ifbench = report["identity"]["panel_id"].startswith("ifbench")
    grades = {key: {"run": value["passed"], "harness_regrade_mismatches": [], **({"authors_scorer": value["passed"], "authors_scorer_mismatches": []} if ifbench else {})}
              for key, value in (report["summary"]["scores"] or {}).items()}
    return {"rescore_version": lane.RESCORE_VERSION, "identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report), "items": len(report["items"]), "model_server_used": False,
            "metrics": grades, "authors_scorer_commit": lane.load_pins()["scorers"]["ifbench"]["commit"] if ifbench else None, "harness_regrade_identical": True,
            "authors_scorer_identical": True if ifbench else None, **change}


def agent_report(name="strong-agent-native", accelerator="cuda", change=lambda report: None, seconds=lambda n: 300.0 + 10 * n, set_aside=()):
    asked, pins = packet.settings(name, accelerator), agent.load_tasks()
    tasks = agent.chosen_tasks(pins, asked["tasks"])
    identity = {"request": asked_by(name, accelerator), "tasks_sha256": lane._digest(pins), "guard_sha256": lane._sha256_file(lane._resources() / "agent_tasks/network-guard.yaml"),
                "harness": {"lock_sha256": lane.load_pins()["harnesses"]["harbor"]["lock_sha256"]}, "runner": {"code_sha256": [lane._sha256_file(Path(m.__file__)) for m in (agent, lane)]}}
    trials = [{"task": task["name"], "trial": 0, "status": "graded", "passed": n % 3 == 0, "ending": "finished", "input_tokens": 9000, "output_tokens": 5000, "turns": 2, "unreadable_replies": 0,
               "agent_seconds": seconds(n), "setup_seconds": 10.0, "test_seconds": 20.0, "server_output_tokens": 6000} for n, task in enumerate(tasks)]
    made = {**dict.fromkeys(packet.AGENT_FIELDS), "report_version": agent.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": identity,
            "reported_server": {**seen(accelerator, asked["context_tokens"]), "context_tokens_for_the_agent": asked["context_tokens"]}, "docker": {"emulated": False, "architecture": "x86_64"}, "trials": trials, "experimental": True, "publishable": False,
            "benchmark": pins["benchmark"], "machine": {"gpus": ["RTX 4090, 580.1"] * 2, "visible_gpus": packet.SETUPS[name.split("-")[0]]["gpus"] if accelerator == "cuda" else None},
            "set_aside": list(set_aside), "wall_seconds": sum(30.0 + (seconds(n) or 0) for n in range(len(tasks))) + 12 * len(tasks)}
    change(made)
    counted = [{**row, "passed": bool(row["passed"])} for row in made["trials"]]
    made["summary"] = {**agent.summarize(counted, len(tasks), made["set_aside"]), "interrupted_tries": 0, "unlogged_tokens_at_most": 0}
    made["identity_sha256"] = lane._digest(made["identity"])
    return made


def report_for(name, accelerator="cuda", **options):
    return (agent_report if "-agent-" in name else text_report)(name, accelerator, **options)


def placed(name, accelerator="cuda"):
    """The weights per GPU that the server log shows, and the memory nvidia-smi saw."""
    if accelerator != "cuda":
        return {"CPU": 900.0}, {}
    return ({"CPU": 13000.0, "CUDA0": 12000.0, "CUDA1": 11000.0}, {"0": 14000, "1": 13000}) if name.startswith("strong") else ({"CUDA0": 2400.0}, {"0": 5000, "1": 3})


def edit(*path, to):
    def change(report):
        for key in path[:-1]:
            report = report[key]
        report[path[-1]] = to
    return change


@unittest.skipIf(os.name == "nt", "Linux packet, tested on POSIX")
class PacketCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name).resolve() / "packet"
        self.ran, self.shown = [], ""

    def leave(self, name, accelerator, report, regrade=None, place=None):
        """What a finished or broken-off step leaves on disk."""
        devices, added = place or placed(name, accelerator)
        (self.out / name / "private").mkdir(parents=True, exist_ok=True)
        (self.out / name / "private/server.log").write_text("".join("load_tensors: %12s model buffer size = %.2f MiB\n" % entry for entry in devices.items()))
        (self.out / (name + ".gpu.json")).write_text(json.dumps(added))
        (self.out / name / "report.json").write_text(json.dumps(report))
        if "-agent-" not in name and report["state"] == "complete":
            (self.out / name / "rescore.json").write_text(json.dumps(regrade or regrade_of(report)))

    @contextlib.contextmanager
    def stand_ins(self, accelerator="cuda", reports=None, during=lambda name, clock: None, places=None, commit=COMMIT):
        """Everything but the packet's own logic. `looked` and `fetched` count what would touch the machine and the network."""
        def measure(work, name, found, acc, clock):
            self.ran.append(name)
            during(name, clock)
            self.leave(name, acc, (reports or {}).get(name) or report_for(name, acc), place=(places or {}).get(name))

        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()) as shown:
            for patch in (mock.patch.object(first, "command_output", side_effect=lambda *command: commit if "rev-parse" in command else ""),
                          mock.patch.object(packet, "inventory_problem", return_value=None), mock.patch.object(packet, "measure", side_effect=measure)):
                stack.enter_context(patch)
            self.looked = stack.enter_context(mock.patch.object(first, "inventory", return_value={"accelerator": accelerator, "gpus": [GPU, GPU]}))
            self.fetched = stack.enter_context(mock.patch.object(packet, "assets", return_value={"server": "/s", "server_sha256": SERVER, "received_bytes": 5}))
            try:
                yield
            finally:
                self.shown = shown.getvalue()

    def run_packet(self, accelerator="cuda", reports=None, during=lambda name, clock: None, places=None, commit=COMMIT, **options):
        with self.stand_ins(accelerator, reports, during, places, commit):
            return packet.run(self.out, accelerator, **options)

    def command(self, *arguments):
        """The same through the command line, as the owner types it. Returns the exit code and what is on record."""
        self.ran.clear()
        with self.stand_ins():
            code = packet.main(["run", "--output", str(self.out), *arguments])
        return code, self.saved()

    def saved(self, **change):
        """What is on record, after changing it."""
        saved = {**json.loads((self.out / "packet.json").read_text()), **change}
        (self.out / "packet.json").write_text(json.dumps(saved))
        return saved

    def verdict(self, commit=None):
        return packet.verify(self.out / "packet-b.tar.gz", commit)


class PacketTests(PacketCase):
    def test_a_good_packet_passes_and_verifies_offline(self):
        self.assertTrue(self.run_packet()["passed"])
        found = self.verdict(COMMIT)
        self.assertEqual((found["passed"], found["consistent_with_two_gpu_cuda"], found["measured"], found["problems"]), (True, True, MEASURED, {}))
        self.assertEqual(found["skipped"], dict.fromkeys(("small-scicode-native", "strong-scicode-native"), packet.UNAVAILABLE))
        self.assertIn("hours", found["forecast"]["strong"]["agent_tasks_30"])
        with self.assertRaisesRegex(packet.PacketError, "expected commit"):
            self.verdict("d" * 40)

    def test_the_limits_are_shown_before_anything_starts(self):
        self.run_packet(skip=["bbeh"])
        before = self.shown.split("inventory ...")[0]
        for text in ("strong-agent-native", "GPU-hours", "stops after 10 hours", "Downloads: 41 GB", "Free disk needed: 78 GB", "small-bbeh-native        skipped: left out", "skipped: " + packet.UNAVAILABLE):
            self.assertIn(text, before)

    def test_a_cpu_rehearsal_never_counts_as_cuda_evidence(self):
        self.assertTrue(self.run_packet("cpu")["rehearsal"])
        found = self.verdict()
        self.assertEqual((found["passed"], found["consistent_with_two_gpu_cuda"]), (True, False))
        self.assertEqual(list(found["forecast"]), ["withheld"])

    def test_small_steps_alone_say_nothing_about_two_gpus(self):
        self.run_packet(skip=["strong"])
        found = self.verdict()
        self.assertEqual((found["passed"], found["consistent_with_two_gpu_cuda"]), (True, False))

    def problem(self, name, report=None, regrade=None, place=None, accelerator="cuda"):
        report = report or report_for(name)
        devices, added = place or placed(name)
        return packet.checked(name, {"devices": devices, "gpu_memory_added_mb": added}, {"report.json": report, "rescore.json": regrade or ("-agent-" not in name and regrade_of(report))}.get,
                              accelerator, SERVER) or "accepted"

    def test_each_weak_text_result_is_refused(self):
        name = "strong-ifbench-native"
        for change, message in (
                (edit("state", to="incomplete"), "incomplete"), (edit("evidence_tier", to="community_observation"), "not managed"), (edit("simulated", to=True), "expected fields"),
                (edit("report_version", to="older"), "not the run"), (edit("identity", "protocol", to="paired_v1"), "not the run"), (edit("identity", "sampler", to=None), "not the run"),
                (edit("identity", "limits", "output_tokens_per_item", to=99), "not the run"), (edit("identity", "model", "sha256", to="x"), "not the run"),
                (edit("identity", "server", "binary_sha256", to="x"), "not the run"), (edit("identity", "server", "gpu_layers", to=0), "not the run"),
                (edit("identity", "generation", "temperature", to=0.0), "not the run"), (edit("identity", "panel_sha256", to="x"), "not the run"),
                (edit("identity", "runner", "lane_sha256", to="x"), "another version"), (edit("identity", "harness", "lock_sha256", to="x"), "another version"),
                (edit("reported_server", "build", to="fake"), "own report"), (edit("reported_server", "gpu_layers_offloaded", to=41), "every layer"),
                (edit("reported_server", "context_tokens_per_slot", to=4096), "own report"), (edit("reported_server", to=None), "own report"),
                (edit("items", to=[]), "not every question"), (lambda report: report["items"].reverse(), "not every question"), (edit("items", 3, "status", to="ungraded"), "not every question"),
                (edit("items", 3, "output_tokens", to=0), "no valid measurements"), (edit("items", 3, "output_tokens", to=40000), "no valid measurements"),
                (edit("items", 3, "seconds", to=-1.0), "no valid measurements"), (edit("items", 3, "finish_reason", to="error"), "no valid measurements"),
                (edit("items", 3, "finish_reason", to="max_tokens"), "contradict"), (edit("items", 3, "hit_token_cap", to=True), "contradict"),
                (edit("items", 3, "scores", "prompt_level_loose", to=0.3), "contradict"), (lambda report: report["items"][3]["scores"].update(other=1.0), "contradict"),
                (edit("items", 3, "reply_sha256", to=hashlib.sha256(b"").hexdigest()), "contradict"), (edit("items", 3, "empty_answer", to=0), "contradict"),
                (edit("publishable", to=True), "not the run"), (edit("model_label", to="other"), "not the run"), (edit("requested_server", "arguments", to=["-ngl", "0"]), "not the run"),
                (edit("attempts", 0, "server_logged", "output_tokens", to=5), "does not account for every reply"), (edit("attempts", 0, "server_logged", "generations", to=29), "does not account for every reply"),
                (edit("attempts", 0, "server", to={"build": "b1"}), "does not account for every reply"),
                (edit("items", 3, "seconds", to=9000.0), "times do not add up"), (edit("attempts", 0, "outcome", to="killed"), "times do not add up"),
                (edit("attempts", 0, "wall_seconds", to=99999.0), "times do not add up"), (edit("attempts", to=None), "missing required parts")):
            with self.subTest(message=message):
                self.assertIn(message, self.problem(name, text_report(name, change=change)))
        report = text_report(name)
        for key, value in (("graded", 1), ("output_tokens", 5), ("hit_token_cap", 4)):
            self.assertIn("summary does not match", self.problem(name, {**report, "summary": {**report["summary"], key: value}}))
        for thinking in ({"requested": "on", "verdict": "none_observed_switch_present"}, {"requested": "off", "verdict": "thinking_observed"}):
            self.assertIn("summary does not match", self.problem(name, {**report, "thinking": thinking}))
        for change in ({"harness_regrade_identical": False}, {"authors_scorer_identical": None}, {"items": 29}, {"report_sha256": "x"}, {"identity_sha256": "x"}, {"metrics": {}},
                       {"model_server_used": True}, {"rescore_version": "older"}, {"authors_scorer_commit": "x"}):
            self.assertIn("regrade is missing or disagrees", self.problem(name, report, regrade_of(report, **change)))
        for key, value in (("run", 1), ("harness_regrade_mismatches", ["1"]), ("authors_scorer", 1), ("authors_scorer_mismatches", ["1"])):
            for metric in report["summary"]["scores"]:  # a list of differences beside "identical" is as bad as another count
                regrade = regrade_of(report)
                regrade["metrics"][metric][key] = value
                self.assertIn("regrade is missing or disagrees", self.problem(name, report, regrade))
        mmlu = "small-mmlu-native"
        self.assertIn("contradict", self.problem(mmlu, text_report(mmlu, change=edit("items", 0, "stratum", to="other"))))
        self.assertIn("regrade is missing", self.problem(name, report, {"none": 1}))
        self.assertIn("not the run", self.problem(name, text_report("strong-ifbench-standard")), "the two modes never stand in for each other")
        self.assertIn("not the run", self.problem(name, text_report("small-ifbench-native")), "nor do the two models")
        self.assertIn("not the run", self.problem(name, text_report(name, "cpu")), "nor a rehearsal")

    def test_the_lane_of_this_checkout_decides_whether_observed_is_there(self):
        """Pull request 832 adds it to the lane. This describes whichever lane is here, and the report never gets a say."""
        name = "small-mmlu-native"
        report = text_report(name)
        self.assertEqual(self.problem(name, report), "accepted")
        self.assertEqual("observed" in report, hasattr(lane, "public_harness_evidence"))
        if "observed" not in report:
            self.assertIn("expected fields", self.problem(name, {**report, "observed": {}}))
            return
        self.assertIn("expected fields", self.problem(name, {key: value for key, value in report.items() if key != "observed"}))
        for observed in (None, {}, {**report["observed"], "finished": 1}, {**report["observed"], "observed_version": "x"}):
            self.assertIn("lengths and times", self.problem(name, {**report, "observed": observed}))

    def test_the_lane_names_its_own_code_for_each_panel(self):
        """A copy of that list in the packet would refuse good runs as soon as a panel gets an adapter of its own."""
        real, name = lane._identity, "small-mmlu-native"

        def with_adapter(request, panel, harness, port):
            made = real(request, panel, harness, port)
            if panel["benchmark"] == "mmlu_pro":
                made["runner"]["lane_sha256"] = "a" * 64
            return made

        older = {step: text_report(step) for step in (name, "small-bbeh-native")}
        with mock.patch.object(lane, "_identity", with_adapter):
            self.assertIn("another version", self.problem(name, older[name]))
            self.assertEqual((self.problem(name, text_report(name)), self.problem("small-bbeh-native", older["small-bbeh-native"])), ("accepted", "accepted"))

    def test_each_weak_agent_result_is_refused(self):
        name = "strong-agent-native"
        for change, message in (
                (edit("state", to="incomplete"), "a task has no grade"), (edit("evidence_tier", to="community_observation"), "not managed"), (edit("extra", to=1), "expected fields"),
                (edit("identity", "request", "tasks", to="log-summary-date-ranges"), "not the run"), (edit("identity", "request", "limits", "turns_per_task", to=200), "not the run"),
                (edit("identity", "request", "limits", "time_multiplier", to=2), "not the run"), (edit("identity", "tasks_sha256", to="x"), "not the run"),
                (edit("identity", "request", "protocol", to="paired_v1"), "not the run"), (edit("identity", "request", "server", "binary_sha256", to="x"), "not the run"),
                (edit("identity", "guard_sha256", to="x"), "another version"), (edit("identity", "runner", "code_sha256", to=["x", "y"]), "another version"),
                (edit("identity", "harness", "lock_sha256", to="x"), "another version"), (edit("reported_server", "gpu_layers_offloaded", to=3), "every layer"),
                (edit("docker", "emulated", to=True), "x86_64"), (edit("docker", "architecture", to="aarch64"), "x86_64"), (edit("machine", "visible_gpus", to="0"), "other GPUs"),
                (edit("trials", 0, "server_output_tokens", to=0), "contradict"), (edit("trials", 0, "server_output_tokens", to=4999), "contradict"),
                (edit("trials", 0, "output_tokens", to=6001), "contradict"), (edit("trials", 0, "unreadable_replies", to=-1), "contradict"), (edit("stopped_by", to="wall_time_limit"), "not the run"),
                (edit("set_aside", to=[{"task": "path-tracing", "trial": 0, "status": "graded", "passed": False, "agent_seconds": 1.0}]), "should have counted"),
                (edit("set_aside", to=[{"task": "elsewhere", "trial": 0, "status": "ungraded", "passed": None, "agent_seconds": 1.0}]), "should have counted"),
                (edit("set_aside", to=[{"task": "path-tracing", "trial": 0, "status": "ungraded", "passed": None, "agent_seconds": 1.0}] * 2), "should have counted"), (lambda report: report["trials"].pop(), "not every task"), (edit("trials", 2, "task", to="path-tracing"), "not every task"),
                (edit("trials", 2, "status", to="ungraded"), "not every task"), (edit("trials", 2, "passed", to=None), "contradict"), (edit("trials", 2, "ending", to="error:X"), "contradict"),
                (edit("trials", 2, "server_output_tokens", to=None), "no valid measurements"), (edit("trials", 2, "turns", to=101), "no valid measurements"),
                (edit("trials", 2, "agent_seconds", to=-5.0), "no valid measurements"), (edit("trials", 2, "agent_seconds", to=10.0**6), "times do not add up"),
                (edit("trials", 2, "server_output_tokens", to=5_000_000), "more output tokens"), (edit("wall_seconds", to=10.0**6), "times do not add up")):
            with self.subTest(message=message):
                self.assertIn(message, self.problem(name, agent_report(name, change=change)))
        report = agent_report(name)
        self.assertIn("summary does not match", self.problem(name, {**report, "summary": {**report["summary"], "passed": 12}}))
        for change in (edit("trials", 0, "output_tokens", to=None), lambda made: made["trials"][0].update(ending="out_of_time", server_output_tokens=0, output_tokens=0),
                       edit("set_aside", to=[{"task": "path-tracing", "trial": 0, "status": "ungraded", "passed": None, "agent_seconds": 1.0}])):
            self.assertEqual(self.problem(name, agent_report(name, change=change)), "accepted", "unusual, but it can happen")
        self.assertIn("not the run", self.problem(name, agent_report("small-agent-native")))

    def test_only_the_expected_gpus_count(self):
        for name, place, message in (
                ("small-mmlu-native", ({"CPU": 2400.0}, {}), "no GPU"), ("small-mmlu-native", ({"CUDA0": 2400.0}, {"0": 30}), "weights on GPU 0"),
                ("strong-mmlu-native", ({"CUDA0": 23000.0}, {"0": 24000}), "expected ['CUDA0', 'CUDA1']"), ("strong-mmlu-native", ({"CUDA0": 12000.0, "CUDA1": 11000.0}, {"0": 13000, "1": 400}), "weights on GPU 1"),
                ("strong-agent-native", ({"CUDA0": 12000.0, "CPU": 11000.0}, {"0": 13000}), "expected"), ("small-agent-native", placed("strong"), "expected ['CUDA0']")):
            with self.subTest(name=name, message=message):
                self.assertIn(message, self.problem(name, place=place))
        for name in MEASURED:
            self.assertEqual(self.problem(name), "accepted")
            self.assertEqual(packet.checked(name, {}, {}.get, "cuda", SERVER), "it left no report")

    def test_a_model_that_keeps_thinking_is_a_finding_and_not_a_failure(self):
        def think(report):
            report["items"][0]["reasoning_characters"] = 50
        name = "small-mmlu-standard"
        self.run_packet(reports={name: text_report(name, change=think)})
        found = self.verdict()
        self.assertTrue(found["passed"])
        self.assertEqual(found["cost"][name]["thinking"], {"requested": "off", "verdict": "thinking_observed"})
        self.assertIn("kept thinking", found["forecast"]["small"]["matched_comparison"]["standard"]["withheld"])

    def test_one_failed_step_leaves_the_others_and_is_reported(self):
        broken = text_report("strong-bbeh-native", change=edit("attempts", 0, "outcome", to="wall_time_limit"))
        broken["state"] = "incomplete"
        outcome = self.run_packet(reports={"strong-bbeh-native": broken}, force_failure="small-mmlu-standard")
        self.assertEqual((outcome["passed"], len(self.ran)), (False, len(MEASURED) - 1))
        found = self.verdict()
        self.assertEqual(found["problems"], {"small-mmlu-standard": "failure forced for a test", "strong-bbeh-native": "the run is incomplete (wall_time_limit)"})
        self.assertEqual((found["passed"], found["consistent_with_two_gpu_cuda"], len(found["measured"])), (False, False, len(MEASURED) - 2))
        self.assertEqual(found["forecast"]["small"]["matched_comparison"]["standard"], {"withheld": "small-mmlu-standard was not measured"})
        self.assertNotIn("strong-bbeh-native", found["cost"])
        self.ran.clear()
        self.assertTrue(self.run_packet()["passed"], "the same command finishes what failed")
        self.assertEqual(self.ran, ["small-mmlu-standard", "strong-bbeh-native"])

    def test_nothing_is_measured_without_a_fit_machine_or_the_files(self):
        for step in ("inventory", "assets"):
            outcome = self.run_packet(force_failure=step)
            self.assertEqual((outcome["problem"], self.ran), (step + ": failure forced for a test", []))
            found = self.verdict()
            self.assertEqual((found["passed"], found["problems"]["packet"], found["measured"]), (False, step + ": failure forced for a test", []))

    def test_a_killed_packet_continues_without_repeating_finished_steps(self):
        def kill(name, _clock):
            if name == "small-ifbench-native":
                raise SystemExit  # nothing in the packet catches it, as with a kill
        with self.assertRaises(SystemExit):
            self.run_packet(during=kill)
        saved = json.loads((self.out / "packet.json").read_text())
        self.assertEqual((saved["running"]["name"], saved["passed"]), ("small-ifbench-native", False))
        saved["running"]["seconds"] = 1800.0  # killed half an hour in; that time was used
        (self.out / "packet.json").write_text(json.dumps(saved))
        with self.assertRaisesRegex(packet.PacketError, "another version"):
            self.run_packet(commit="d" * 40)
        self.ran.clear()
        outcome = self.run_packet()
        self.assertEqual((outcome["passed"], self.ran), (True, MEASURED[MEASURED.index("small-ifbench-native"):]))
        self.assertTrue(1800 <= outcome["spent_seconds"] < 1830, outcome["spent_seconds"])
        self.assertTrue(self.verdict(COMMIT)["passed"])
        self.ran.clear()
        self.assertTrue(self.run_packet()["passed"])
        self.assertEqual(self.ran, [])
        self.assertTrue(self.verdict(COMMIT)["passed"], "a finished packet can always write its archive again")

    def test_ctrl_c_ends_the_packet_and_still_leaves_an_archive(self):
        def stop(name, _clock):
            if name == "strong-mmlu-standard":
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(5)
        outcome = self.run_packet(during=stop)
        self.assertEqual((outcome["passed"], self.ran[-1]), (False, "strong-mmlu-standard"))
        found = self.verdict()
        self.assertEqual((found["problems"]["strong-mmlu-standard"], found["problems"]["strong-agent-native"]), ("stopped by the owner", "did not run"))

    def test_leaving_steps_out_is_recorded_and_cannot_hide_a_failure(self):
        self.run_packet(skip=["agent", "strong-bbeh-native"], force_failure="small-ifbench-standard")
        self.assertFalse([name for name in self.ran if "agent" in name or name == "strong-bbeh-native"])
        self.ran.clear()
        outcome = self.run_packet(skip=["ifbench", "agent"])
        self.assertEqual(self.ran, ["strong-bbeh-native"])
        self.assertEqual((outcome["passed"], outcome["steps"]["small-ifbench-standard"]["problem"]), (False, "failure forced for a test"))
        self.assertEqual(outcome["steps"]["strong-ifbench-native"]["problem"], None, "measured earlier, so kept")
        self.assertEqual(self.verdict()["skipped"]["strong-agent-native"], "left out by the owner")
        self.assertTrue(self.run_packet()["passed"], "a step left out earlier can be added later")

    def test_the_total_time_binds_across_runs_and_can_be_raised(self):
        self.run_packet(skip=["native"])
        saved = json.loads((self.out / "packet.json").read_text())
        saved["spent_seconds"] = packet.HOURS * 3600 - 5000.0  # room for the two short native panels, not for BBEH
        (self.out / "packet.json").write_text(json.dumps(saved))
        self.ran.clear()
        outcome = self.run_packet()
        self.assertEqual(self.ran, ["small-ifbench-native", "small-mmlu-native", "strong-ifbench-native", "strong-mmlu-native", "strong-agent-native", "small-agent-native"])
        self.assertIn("not started: only 83 minutes", outcome["steps"]["small-bbeh-native"]["problem"])
        self.assertFalse(self.verdict()["passed"])
        saved = (self.out / "packet.json").read_text()
        self.assertTrue(self.run_packet(skip=["bbeh"])["passed"], "a step that never began may still be left out")
        (self.out / "packet.json").write_text(saved)
        self.ran.clear()
        self.assertTrue(self.run_packet(hours=14)["passed"])
        self.assertEqual((self.ran, self.verdict()["passed"]), (["small-bbeh-native", "strong-bbeh-native"], True))

    def test_the_hours_given_are_the_total_and_left_out_they_stay(self):
        self.assertEqual(self.command("--hours", "14", "--skip", "native")[1]["hours"], 14)
        for used, arguments, total, started in (
                (3600, ["--hours", "1"], 1, []),  # one hour is used, so a total of one hour leaves nothing
                (2400, ["--hours", "2"], 2, ["small-ifbench-native"]),  # 80 minutes are left, which is enough for one short panel
                (7200, [], 2, []),  # left out: stays at two, and does not go back up to ten
                (2400, [], 2, ["small-ifbench-native"]),
                (3600, ["--hours", "18"], 18, [name for name in MEASURED if "native" in name])):
            with self.subTest(arguments=arguments, used=used):
                before = self.saved(spent_seconds=float(used), steps={name: record for name, record in self.saved()["steps"].items() if "native" not in name})

                def slow(name, _clock):  # the first step takes the rest of a short total
                    if total == 2:
                        packet_time[0] += 3000
                packet_time, clock = [0.0], time.monotonic
                self.ran.clear()
                with self.stand_ins(during=slow), mock.patch.object(packet.time, "monotonic", side_effect=lambda: clock() + packet_time[0]):
                    code = packet.main(["run", "--output", str(self.out), *arguments])
                after = self.saved()
                self.assertEqual((after["hours"], self.ran), (total, started))
                self.assertEqual((self.looked.called, self.fetched.called), (bool(started), bool(started)), "no time, no work, not even a look at the machine")
                self.assertEqual({name: after["steps"][name] for name in before["steps"]}, before["steps"], "what was measured stays")
                found = self.verdict(COMMIT)
                self.assertEqual((code, found["passed"], len(found["measured"])), (0 if total == 18 else 3, total == 18, 6 + len(started)))
                self.assertNotIn("time", found["problems"])

    def test_without_time_a_packet_keeps_its_archive_and_its_reasons(self):
        def stop(name, _clock):
            if name == "strong-agent-native":
                raise first.PacketError("what went wrong")
        self.run_packet(during=stop, skip=["small-agent-native"])
        self.saved(spent_seconds=36000.0)
        evidence = {name: data for name, data in self.archived().items() if "report" in name}
        for arguments, total in (([], 10), (["--hours", "10"], 10), (["--hours", "3"], 3), ([], 3)):
            code, after = self.command(*arguments)
            self.assertEqual((code, self.ran, self.looked.called, self.fetched.called, after["hours"], after["spent_seconds"]), (3, [], False, False, total, 36000.0))
            self.assertIn("Nothing is started", self.shown)
            self.assertEqual(after["steps"]["strong-agent-native"]["problem"], "what went wrong", "a step keeps its own reason")
            self.assertEqual({name: data for name, data in self.archived().items() if "report" in name}, evidence)
            found = self.verdict()
            self.assertEqual((len(found["measured"]), "time" in found["problems"]), (len(MEASURED) - 2, False), "ten hours were used while ten were allowed")

    def test_a_step_killed_in_the_middle_cannot_be_left_out_unseen(self):
        def kill(name, _clock):
            if name == "strong-mmlu-native":
                (self.out / name).mkdir()
                raise SystemExit
        with self.assertRaises(SystemExit):
            self.run_packet(during=kill)
        outcome = self.run_packet(skip=["strong-mmlu-native"])
        self.assertEqual((outcome["passed"], outcome["steps"]["strong-mmlu-native"]["problem"]), (False, "started, and left out before it was finished"))

    def test_a_step_that_broke_off_needs_only_the_rest_of_its_time(self):
        """Asking for its whole limit again would refuse a panel that has ten minutes to go."""
        self.run_packet(skip=["native"])
        saved = json.loads((self.out / "packet.json").read_text())
        saved["spent_seconds"] = packet.HOURS * 3600 - 2000.0
        (self.out / "packet.json").write_text(json.dumps(saved))
        for name, lane_record in (("small-ifbench-native", {"state": "incomplete", "attempts": [{"wall_seconds": 1500.0}, {"wall_seconds": 1300.0}]}),  # 800 of 3,600 left
                                  ("small-mmlu-native", {"state": "incomplete", "attempts": [{"wall_seconds": 1500.0}]}),  # 2,100 left
                                  ("strong-ifbench-native", {"state": "complete", "attempts": [{"wall_seconds": 900.0}]}),  # only the regrade
                                  ("strong-agent-native", {"complete": False, "attempts": 2, "wall_seconds": 17500.0})):  # 500 of 18,000 left
            (self.out / name).mkdir()
            (self.out / name / "run.json").write_text(json.dumps(lane_record))
        (self.out / "strong-ifbench-native/report.json").write_text("{}")
        self.ran.clear()
        outcome = self.run_packet()
        self.assertEqual(self.ran, ["small-ifbench-native", "strong-ifbench-native", "strong-agent-native"])
        self.assertIn("not started", outcome["steps"]["small-mmlu-native"]["problem"])

    def test_no_step_is_refused_in_a_packet_that_has_barely_begun(self):
        after_the_slowest_download = packet.HOURS * 3600 - packet.LIMITS["download_seconds"] - 300
        for name in MEASURED:
            self.assertLess(packet.seconds_needed(name, "cuda"), after_the_slowest_download / 2, name)
            self.assertLessEqual(packet.seconds_needed(name, "cpu"), 1800, "a rehearsal has one hour for everything")

    def test_a_step_out_of_time_is_stopped_in_order(self):
        outcome, asked = [], []

        def slow(name, clock):
            if name == "strong-mmlu-native":  # a lane that answers a kill signal by finishing its report
                before = signal.signal(signal.SIGTERM, lambda *_args: asked.append("stop"))
                while not asked:
                    time.sleep(0.05)
                signal.signal(signal.SIGTERM, before)
                outcome.append(clock["timed_out"])
                raise first.StageTimeout("")
        with mock.patch.object(packet, "step_seconds", side_effect=lambda name, acc, used=0: 1 if name == "strong-mmlu-native" else 600):
            found = self.run_packet(during=slow)
        self.assertEqual((outcome, found["steps"]["strong-mmlu-native"]["problem"]), ([True], "the step took longer than its 1 seconds"))
        self.assertEqual(self.ran[-1], "small-agent-native", "the next steps still run")
        self.assertEqual(signal.getsignal(signal.SIGALRM), signal.SIG_DFL)

    def test_a_lane_that_will_not_stop_is_stopped_by_force(self):
        started = time.monotonic()
        with mock.patch.object(packet, "GRACE", 1), self.assertRaises(first.StageTimeout), packet.step_clock(1):
            signal.signal(signal.SIGTERM, lambda *_args: None)
            time.sleep(20)
        self.assertLess(time.monotonic() - started, 5)

    def test_text_from_other_programs_is_never_sent_back(self):
        def fault(name, _clock):
            if name == "small-ifbench-standard":
                lane._offline([sys.executable, "-c", "import sys; sys.exit('REPLY-TEXT: hf_FAKE /srv/alice/x')"], os.environ, self.out, "the harness could not regrade the saved replies")
            if name == "small-mmlu-standard":
                raise KeyError("REPLY-TEXT")
        steps = self.run_packet(during=fault)["steps"]
        self.assertEqual([steps[name]["problem"] for name in MEASURED[:2]], ["the harness could not regrade the saved replies", "unexpected KeyError"])
        self.assertIn("REPLY-TEXT", (self.out / "problems.txt").read_text())
        for data in self.archived().values():
            self.assertNotIn(b"REPLY-TEXT", data)
        with self.assertRaisesRegex(packet.PacketError, "local path"):
            self.run_packet(reports={"small-ifbench-standard": text_report("small-ifbench-standard", change=edit("model_label", to=str(self.out)))})

    def archived(self):
        with tarfile.open(self.out / "packet-b.tar.gz") as bundle:
            return {member.name[len("packet-b/"):]: bundle.extractfile(member).read() for member in bundle.getmembers()}

    def sealed(self, files, seal=True):
        """An archive with these files, with fresh digests as an attentive forger would make them."""
        if seal:
            files = {name: data for name, data in files.items() if name != "SHA256SUMS"}
            files["SHA256SUMS"] = "".join("%s  %s\n" % (hashlib.sha256(data).hexdigest(), name) for name, data in files.items()).encode()
        target = self.out / "edited.tar.gz"
        with tarfile.open(target, "w:gz") as bundle:
            for name, data in files.items():
                info = tarfile.TarInfo("packet-b/" + name)
                info.size = len(data)
                bundle.addfile(info, io.BytesIO(data))
        return target

    def test_edited_archives_are_refused(self):
        self.run_packet()
        files = self.archived()

        def changed(change, name=None):
            """Edit the summary, or one report together with every digest that covers it."""
            edited, summary = dict(files), json.loads(files["packet.json"])
            if name:
                report = json.loads(edited[name + "/report.json"])
                change(report)
                edited[name + "/report.json"] = json.dumps(report).encode()
                summary["steps"][name]["report_sha256"] = hashlib.sha256(edited[name + "/report.json"]).hexdigest()
            else:
                change(summary)
            edited["packet.json"] = json.dumps(summary).encode()
            return self.sealed(edited)

        with self.assertRaisesRegex(packet.PacketError, "does not match its digests"):
            packet.verify(self.sealed({**files, "packet.json": files["packet.json"].replace(b'"passed": true', b'"passed": false')}, seal=False))
        with self.assertRaisesRegex(packet.PacketError, "unexpected entry"):
            packet.verify(self.sealed({**files, "private/server.log": b"x"}))
        with self.assertRaisesRegex(packet.PacketError, "differs from the packet summary"):
            packet.verify(self.sealed({**files, "strong-mmlu-native/report.json": files["small-mmlu-native/report.json"]}))
        with self.assertRaisesRegex(packet.PacketError, "differs from the packet summary"):
            packet.verify(self.sealed({name: data for name, data in files.items() if name != "strong-agent-native/report.json"}))
        for change, message in (
                (edit("accelerator", to="cpu"), "not a packet B archive"), (edit("limits", "hours", to=99), "not a packet B archive"), (edit("hours", to=99), "not a packet B archive"), (edit("highest_hours", to=99), "not a packet B archive"), (edit("highest_hours", to=9), "not a packet B archive"),
                (edit("packet_version", to="x"), "not a packet B archive"), (edit("commit", to=None), "expected commit"), (edit("spent_seconds", to=10.0**6), "does not follow"),
                (edit("cost", "strong-agent-native", "passed", to=12), "does not follow"), (edit("forecast", "strong", "agent_tasks_30", "hours", "expected", to=0.1), "does not follow"),
                (edit("steps", "strong-mmlu-native", "devices", to={"CPU": 1.0}), "does not follow"), (edit("steps", "strong-mmlu-native", "skipped", to="left out by the owner"), "cannot be right"),
                (edit("steps", "small-scicode-native", "skipped", to="left out by the owner"), "cannot be right"), (edit("steps", "strong-mmlu-native", to=None), "missing required parts"), (edit("steps", to=[]), "missing required parts"),
                (edit("assets", "server_sha256", to="6" * 64), "does not follow"), (edit("problem", to="x"), "does not follow"), (edit("inventory", "gpus", to=[GPU]), "does not follow"), (edit("inventory", to=None), "does not follow"),
                (edit("inventory", "accelerator", to="cpu"), "does not follow"), (edit("assets", "runtime_id", to="x"), "does not follow"),
                (edit("assets", "received_bytes", to=62 * 10**9), "does not follow")):
            with self.subTest(message=message), self.assertRaisesRegex(packet.PacketError, message):
                packet.verify(changed(change))
        for name, change in (("small-mmlu-native", edit("items", 0, "seconds", to=1.0)), ("small-mmlu-native", edit("items", 0, "scores", "correct", to=1.0)),
                             ("strong-agent-native", edit("trials", 1, "passed", to=True)), ("strong-agent-native", edit("trials", 1, "agent_seconds", to=1.0))):
            with self.subTest(name=name), self.assertRaisesRegex(packet.PacketError, "does not follow"):
                packet.verify(changed(change, name))
        damaged = self.out / "damaged.tar.gz"
        damaged.write_bytes((self.out / "packet-b.tar.gz").read_bytes()[:400])
        with self.assertRaisesRegex(packet.PacketError, "damaged"):
            packet.verify(damaged)

    def test_no_commit_no_run_and_one_run_at_a_time(self):
        with self.assertRaisesRegex(packet.PacketError, "cannot name this checkout"):
            self.run_packet(commit="")
        with mock.patch.object(first, "command_output", side_effect=lambda *command: COMMIT if "rev-parse" in command else " M scripts/x.py"), self.assertRaisesRegex(packet.PacketError, "local changes"):
            packet.run(self.out, "cuda")
        self.out.mkdir()
        with packet.file_lock(self.out / ".lock"), self.assertRaisesRegex(RuntimeError, "already running"):
            self.run_packet()


class StepTests(PacketCase):
    """One step and the files it needs, with the lanes replaced."""

    def measure(self, name, reports, accelerator="cuda", timed_out=False):
        """Run a step whose lane returns these reports in turn. Returns what each call was asked."""
        asked, reports = [], list(reports)

        def lane_run(request, folder, _cache, resume=False, say=None):
            report = reports.pop(0)
            asked.append((resume, os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_DEVICE_ORDER")))
            (folder / "private").mkdir(parents=True, exist_ok=True)
            (folder / "run.json").write_text(json.dumps({"state": report["state"], "complete": report["state"] == "complete"}))
            (folder / "report.json").write_text(json.dumps(report))
            return report

        self.out.mkdir(exist_ok=True)
        regrades = []
        with mock.patch.object(lane, "run", lane_run), mock.patch.object(agent, "run", lane_run), mock.patch.object(lane, "rescore", side_effect=lambda folder, _cache: regrades.append(folder.name)), \
                mock.patch.object(packet, "PAUSE", 0), mock.patch.object(first, "command_output", return_value="0, 900\n1, 7\n"), contextlib.redirect_stdout(io.StringIO()):
            packet.measure(self.out, name, {"server": "/s", "server_sha256": SERVER}, accelerator, {"timed_out": timed_out})
        return asked, regrades

    def broken(self, ending, ungraded=0, used_up=0):
        return {"state": "incomplete", "stopped_by": ending, "summary": {"ungraded": ungraded, "tries_used_up": used_up}}

    def test_every_request_is_valid_and_goes_to_the_right_gpus(self):
        for name in MEASURED:
            for accelerator in ("cuda", "cpu"):
                request = packet.request_for(name, {"server": "/s", "server_sha256": SERVER}, accelerator, Path("/w"))
                (agent if "-agent-" in name else lane).validate_request(copy.deepcopy(request))
        for name, gpus in (("small-mmlu-native", "0"), ("strong-mmlu-native", "0,1"), ("strong-agent-native", "0,1")):
            self.assertEqual(self.measure(name, [{"state": "complete", "stopped_by": None}])[0], [(False, gpus, "PCI_BUS_ID")])
        self.assertEqual(self.measure("small-ifbench-native", [{"state": "complete", "stopped_by": None}], "cpu")[0], [(False, None, None)])
        self.assertNotIn("sampler", packet.request_for("small-mmlu-standard", {"server": "/s", "server_sha256": SERVER}, "cuda", Path("/w")))

    def test_what_broke_off_is_continued_at_most_twice_and_a_limit_never(self):
        name, done = "strong-agent-native", {"state": "complete", "stopped_by": None}
        for reports, calls in (([self.broken("a_task_image_could_not_be_fetched"), done], 2), ([self.broken("server_exited")] * 3, 3), ([self.broken(None, 1, 0), self.broken(None, 1, 1)], 2),
                               ([self.broken("wall_time_limit")], 1), ([self.broken("output_token_limit")], 1), ([self.broken("output_tokens_unknown")], 1)):
            with self.subTest(calls=calls):
                first.set_aside(self.out / name)
                asked, _ = self.measure(name, reports)
                self.assertEqual([resume for resume, *_rest in asked], [False] + [True] * (calls - 1))
        self.assertEqual(packet.LIMITS["continued_at_most"], 2)

    def test_a_stop_is_the_owners_unless_the_time_ran_out(self):
        with self.assertRaises(packet.OwnerStop):
            self.measure("strong-agent-native", [self.broken("interrupted")])
        with self.assertRaises(first.StageTimeout):
            self.measure("strong-agent-native", [self.broken("interrupted")], timed_out=True)
        asked, _ = self.measure("strong-agent-native", [{"state": "complete", "stopped_by": None}])
        self.assertTrue(asked[0][0], "the next run continues in the same folder")

    def test_an_answered_panel_is_only_regraded_and_leftovers_move_aside(self):
        name = "small-mmlu-native"
        (self.out / name).mkdir(parents=True)
        (self.out / name / "leftover").write_text("killed before the lane recorded anything")
        self.assertEqual(self.measure(name, [{"state": "complete", "attempts": [{"outcome": "finished"}]}]), ([(False, "0", "PCI_BUS_ID")], [name]))
        self.assertTrue((self.out / (name + ".unfinished-1") / "leftover").is_file())
        self.assertEqual(self.measure(name, []), ([], [name]), "complete, but not regraded yet")
        (self.out / name / "rescore.json").write_text("{}")
        self.assertEqual(self.measure(name, []), ([], []))

    def test_the_memory_seen_before_a_kill_is_kept(self):
        self.out.mkdir()
        path, used = self.out / "x.gpu.json", [0]
        with mock.patch.object(first, "command_output", side_effect=lambda *_command: "0, %d\n1, 7\n" % used[0]):
            with packet.Watch(path, fresh=True) as watch:
                used[0] = 12000
                watch._sample()
            used[0] = 0
            with packet.Watch(path, fresh=False):
                pass
            self.assertEqual(json.loads(path.read_text()), {"0": 12000, "1": 0})
            with packet.Watch(path, fresh=True):
                pass
            self.assertEqual(json.loads(path.read_text()), {"0": 0, "1": 0})

    def test_a_broken_download_continues_and_a_wrong_one_is_refused(self):
        self.out.mkdir()
        content, target, asked = b"0123456789" * 1000, self.out / "model.gguf", []
        digest = hashlib.sha256(content).hexdigest()

        class Answer(io.BytesIO):
            status = 200

        def serve(request, timeout, stop_at=(4000, None), honest=True, data=content):
            start = int((request.get_header("Range") or "bytes=0-")[6:-1])
            asked.append(start)
            answer = Answer(data[start if honest else 0:stop_at[min(len(asked), len(stop_at)) - 1]])
            answer.status = 206 if start and honest else 200
            return answer

        for options, starts in (({}, [0, 4000]), ({"honest": False}, [0, 4000])):  # a server may ignore the range and send everything
            asked.clear()
            for leftover in self.out.iterdir():
                leftover.unlink()
            with mock.patch.object(packet.urllib.request, "urlopen", side_effect=lambda request, timeout: serve(request, timeout, **options)), mock.patch.object(packet.time, "sleep"):  # noqa: B023
                packet.fetch("https://example.invalid/x", target, digest, len(content), time.monotonic() + 60)
                packet.fetch("https://example.invalid/x", target, digest, len(content), time.monotonic() + 60)
            self.assertEqual((target.read_bytes(), asked), (content, starts))
        for data, late, message in ((content[:-1] + b"x", 60, "not the pinned file"), (content + b"x", 60, "larger or slower"), (content, -1, "larger or slower"), (content[:-1], 60, "did not finish")):
            asked.clear()
            for leftover in self.out.iterdir():
                leftover.unlink()
            with self.subTest(message=message), mock.patch.object(packet.urllib.request, "urlopen", side_effect=lambda request, timeout: serve(request, timeout, (None,), data=data)), \
                    mock.patch.object(packet.time, "sleep"), self.assertRaisesRegex(packet.PacketError, message):  # noqa: B023
                packet.fetch("https://example.invalid/x", target, digest, len(content), time.monotonic() + late)
            self.assertFalse(target.exists())

    def test_what_is_received_is_limited_over_all_tries_and_runs(self):
        self.out.mkdir()
        content, target = b"0123456789" * 100, self.out / "model.gguf"
        digest, sent = hashlib.sha256(content).hexdigest(), []

        class Answer(io.BytesIO):
            def read(self, size=-1):
                block = super().read(size)
                sent.append(len(block))
                return block

        def serve(parts, honest):
            def answer(request, timeout):
                start = int((request.get_header("Range") or "bytes=0-")[6:-1]) if honest else 0
                made = Answer(content[start:start + parts] if honest else content[:parts])
                made.status = 206 if start else 200
                return made
            return mock.patch.object(packet.urllib.request, "urlopen", side_effect=answer)

        def fetch():
            packet.fetch("https://example.invalid/x", target, digest, len(content), time.monotonic() + 60)

        with mock.patch.object(packet.time, "sleep"):
            with serve(400, honest=False), self.assertRaisesRegex(packet.PacketError, "more traffic than this packet allows"):
                fetch()  # ignores every range request and always breaks off at 400 of 1,000 bytes
            self.assertLessEqual(sum(sent), 1500)
            used = sum(sent)
            with serve(1000, honest=False), self.assertRaisesRegex(packet.PacketError, "more traffic"):
                fetch()  # a new run does not start counting again
            self.assertEqual((sum(sent), int((self.out / "model.gguf.received").read_text())), (used, used))
            (self.out / "model.gguf.received").unlink()
            target.with_suffix(".partial").unlink()
            sent.clear()
            with serve(300, honest=True):
                fetch()  # an honest server that keeps breaking off costs nothing extra
            self.assertEqual((target.read_bytes(), sum(sent)), (content, 1000))
        traffic = packet.Traffic(self.out / "big.gguf", 10**9)
        next(traffic.blocks(mock.Mock(read=lambda size: b"x" * size)))
        self.assertEqual(int((self.out / "big.gguf.received").read_text()), 1 << 20, "closed in order: exactly what came")
        reading = packet.Traffic(self.out / "kill.gguf", 10**9).blocks(mock.Mock(read=lambda size: b"x" * size))
        next(reading)
        self.assertEqual(int((self.out / "kill.gguf.received").read_text()), packet.Traffic.AHEAD, "a kill now would have it booked already")
        reading.close()

    def test_a_machine_that_would_fail_at_night_is_refused_first(self):
        self.out.mkdir()
        good = {"architecture": "x86_64", "cpus": 16, "memory_mb": 64000, "version": "29", "emulated": False}

        def problem(free=(24000, 24000), skip=(), docker=good, root="/", disk=500):
            with contextlib.ExitStack() as stack:
                for target, name, options in ((first, "inventory_problem", {"return_value": None}), (agent, "check_docker", {"side_effect": docker} if isinstance(docker, Exception) else {"return_value": docker}),
                                              (agent, "docker", {"return_value": root}), (lane, "_python_for", {"return_value": "python3"}), (lane, "default_cache", {"return_value": self.out / "cache"}),
                                              (packet.shutil, "disk_usage", {"return_value": mock.Mock(free=disk * 1e9)})):
                    stack.enter_context(mock.patch.object(target, name, **options))
                return packet.inventory_problem({"gpus": [dict(GPU, **{"memory.free": str(value)}) for value in free]}, self.out, "cuda", skip)

        self.assertIsNone(problem())
        self.assertIn("strong model needs 18000 MB free on GPU 0,1", problem(free=(24000, 9000)))
        self.assertIsNone(problem(free=(24000, 9000), skip=["strong"]))
        self.assertIn("--skip small", problem(free=(5000, 24000), skip=["strong"]))
        for docker, message in ((FileNotFoundError(2, "no docker", "/srv/x"), "Docker does not answer"), (lane.HarnessError("docker info failed"), "docker info failed"), ({**good, "emulated": True}, "itself")):
            self.assertIn(message, problem(docker=docker))
            self.assertIn("--skip agent", problem(docker=docker))
            self.assertIsNone(problem(docker=docker, skip=["agent"]))
        self.assertIn("less than 78 GB", problem(disk=70))
        self.assertIsNone(problem(disk=70, skip=["strong"]))
        self.assertIn("every step is left out", problem(skip=["small", "strong"]))


class LaneTests(PacketCase):
    def test_a_report_the_lane_really_wrote_is_accepted_and_every_edit_of_it_refused(self):
        """Only the lane's own code can show that its reports and the packet's rules have drifted apart. Server and harness are stand-ins."""
        from test_public_harness import FAKE_HARNESS, make_request
        name, pins = "small-ifbench-standard", lane.load_pins()
        panel, work = lane.load_panel("ifbench-30-v1"), self.out.parent
        python, fake = work / "home/venv/bin/python", make_request(work, build="b13368-7b923e60", tokens=20)
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_HARNESS % sys.executable)
        python.chmod(0o755)
        (self.out / "assets").mkdir(parents=True)
        (self.out / "assets/model.gguf").write_bytes((work / "model.gguf").read_bytes())
        model = {"label": "stand-in", "file": "model.gguf", "sha256": fake["model"]["sha256"]}
        found = {"server": fake["server"]["binary"], "server_sha256": fake["server"]["binary_sha256"]}

        def authors(_home, private, *_args):  # the stand-in harness comes without the authors' script
            rows = [json.loads(line) for line in (private / "harness/reviews/stand-in/ifbench_default.jsonl").read_text().splitlines()]
            return {metric: [row["sample_score"]["score"]["value"][metric] for row in rows] for metric in lane.METRICS["ifbench"]}

        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for patch in (mock.patch.dict(packet.REHEARSAL, model=model), mock.patch.dict(os.environ, INFERGRADE_HARNESS_CACHE_DIR=str(work / "cache")),
                          mock.patch.object(lane, "harness_home", return_value=work / "home"), mock.patch.object(lane, "readiness_problem", return_value=None),
                          mock.patch.object(lane, "verify_prepared", return_value={"name": "evalscope", "lock_sha256": pins["harnesses"]["evalscope"]["lock_sha256"]}),
                          mock.patch.object(lane, "read_rows", return_value=[{"key": item, "prompt": "ask %s" % item} for item in panel["item_ids"]]),
                          mock.patch.object(lane, "competing_benchmark", return_value=False), mock.patch.object(lane, "_authors_grades", side_effect=authors)):
                stack.enter_context(patch)
            packet.measure(self.out, name, found, "cpu", {"timed_out": False})
            judge_every_edit(self, self.out, name, found["server_sha256"])


def judge_every_edit(case, out, name, server_sha256):
    """The report in this folder is accepted. Without any one field, with one more, or with a changed `observed` it is not."""
    report, regrade = (json.loads((out / name / file).read_text()) for file in ("report.json", "rescore.json"))

    def judged(edited):  # with a fitting digest, so that only the rules themselves can catch the edit
        return packet.checked(name, packet.evidence(out, name), {"report.json": edited, "rescore.json": {**regrade, "report_sha256": lane._digest(edited)}}.get, "cpu", server_sha256)

    case.assertIsNone(judged(report))
    case.assertEqual(set(report), packet.text_fields(), "what the lane really writes, not what a fixture was told")
    for key in report:
        case.assertIn("expected fields", judged({k: v for k, v in report.items() if k != key}))
    case.assertIn("expected fields", judged({**report, "extra": 1}))
    if "observed" in report:
        case.assertIn("lengths and times", judged({**report, "observed": {**report["observed"], "finished": report["observed"]["finished"] + 1}}))


class ForecastTests(unittest.TestCase):
    def test_the_thirty_tasks_are_the_measured_twelve_and_eighteen_like_them(self):
        pins = agent.load_tasks()
        self.assertLessEqual(set(pins["sample_12"]), set(pins["sample_30"]))
        found = packet.forecast_agent("strong-agent-native", agent_report(seconds=lambda n: 570.0))  # 600 s per task, and 12 s each beside them
        self.assertEqual(found["hours"], {"expected": 5.1, "low": 5.1, "high": 5.1})
        self.assertEqual((found["gpu_hours"]["expected"], found["output_tokens"]["expected"]), (10.2, 180000.0))
        self.assertEqual(found["hours_if_every_task_used_all_its_time"], round((44700 + 30 * 42) / 3600, 2))
        uneven = packet.forecast_agent("small-agent-native", agent_report("small-agent-native", seconds=lambda n: 3000.0 if n == 3 else 60.0))["hours"]
        self.assertTrue(uneven["low"] < uneven["expected"] < uneven["high"])
        self.assertGreaterEqual(uneven["low"], round((3000 + 11 * 60 + 12 * 42) / 3600, 2), "never below what was already spent")

    def test_a_matched_comparison_is_a_thousand_questions_in_four_runs(self):
        found = packet.forecast_matched("strong-mmlu-native", text_report("strong-mmlu-native", seconds=lambda n: 36.0, tokens=lambda n: 2000))
        self.assertEqual((found["questions"], found["runs"], found["hours"]["expected"], found["gpu_hours"]["expected"], found["output_tokens"]["expected"]), (1000, 4, 40.0, 80.0, 8_000_000.0))

    def test_what_is_not_known_is_withheld(self):
        name = "small-mmlu-standard"
        missing = text_report(name, change=edit("items", 4, "seconds", to=None))
        self.assertEqual(packet.forecast_matched(name, missing), {"withheld": "the time of 1 questions is not known"})
        found = packet.cost(name, missing)
        self.assertEqual((found["seconds_per_question"]["missing"], found["seconds_per_question"]["total"], found["seconds_per_correct_and_finished"]), (1, None, None))
        self.assertEqual(packet.spread([1.0, 2.0, None, None]), {"median": None, "p95": None, "total": None, "missing": 2})
        self.assertEqual(packet.spread([3.0, None, 1.0]), {"median": 3.0, "p95": None, "total": None, "missing": 1}, "a lost time never makes the rest look faster")

        def cut(report):
            for item in report["items"][:4]:
                item["hit_token_cap"] = True
        self.assertIn("cut off", packet.forecast_matched(name, text_report(name, change=cut))["withheld"])
        self.assertEqual(packet.cost(name, text_report(name, change=cut))["correct_and_finished"], 12, "14 are correct, and 2 of those were cut off")
        timeless = agent_report(change=edit("trials", 5, "test_seconds", to=None))
        self.assertEqual(packet.forecast_agent("strong-agent-native", timeless), {"withheld": "the time of 1 tasks is not known"})
        nothing = packet.forecast({}, "cuda")
        self.assertEqual(nothing["strong"]["agent_tasks_30"], {"withheld": "strong-agent-native was not measured"})
        self.assertIn("withheld", nothing["small"]["matched_comparison"]["agent_tasks"])

    def test_files_are_pinned_and_fit_the_limits(self):
        for model in packet.MODELS.values():
            self.assertRegex(model["url"], r"^https://huggingface\.co/[\w.-]+/[\w.-]+/resolve/[0-9a-f]{40}/" + model["file"].replace(".", r"\.") + "$")
            self.assertRegex(model["sha256"], r"^[0-9a-f]{64}$")
            self.assertNotRegex(model["file"], r"-of-\d+")
        self.assertLess(packet.needed_bytes("cuda", [])[0], packet.LIMITS["download_bytes"])
        self.assertEqual(sorted(packet.models_needed("cuda", ["strong"])), [packet.MODELS["small"]["file"]])
        self.assertEqual(sorted(packet.models_needed("cpu", [])), [first.MODEL["file"]])


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealHarnessTests(PacketCase):
    def test_the_packets_own_requests_pass_through_the_real_harnesses(self):
        """Real lanes, real regrades, stand-in server: what they write must satisfy the acceptance rules."""
        from test_public_harness import make_request
        work = self.out.parent
        fake = make_request(work, build="b13368-fake", tokens=20, thinks=True)
        model = {"label": "stand-in", "file": "model.gguf", "sha256": fake["model"]["sha256"], "size_bytes": 1, "url": ""}
        (self.out / "assets").mkdir(parents=True)
        (self.out / "assets/model.gguf").write_bytes((work / "model.gguf").read_bytes())
        found = {"server": fake["server"]["binary"], "server_sha256": fake["server"]["binary_sha256"]}
        with mock.patch.dict(packet.REHEARSAL, model=model), mock.patch.object(lane, "readiness_problem", return_value=None), mock.patch.object(lane, "competing_benchmark", return_value=False), \
                contextlib.redirect_stdout(io.StringIO()):
            for name in ("small-ifbench-standard", "strong-ifbench-native", "strong-mmlu-native"):
                packet.measure(self.out, name, found, "cpu", {"timed_out": False})
                judge_every_edit(self, self.out, name, found["server_sha256"])
                load = lambda file: json.loads((self.out / name / file).read_text())  # noqa: E731, B023
                self.assertEqual(packet.cost(name, load("report.json"))["seconds_per_question"]["missing"], 0)
                self.assertEqual(packet.checked(name, packet.evidence(self.out, name), load, "cuda", found["server_sha256"]), "the server log shows model weights on no GPU, expected %s" % (
                    ["CUDA0"] if name.startswith("small") else ["CUDA0", "CUDA1"]))


if __name__ == "__main__":
    unittest.main()
