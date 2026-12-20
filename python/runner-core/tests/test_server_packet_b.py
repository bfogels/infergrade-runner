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
import shlex
import shutil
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
MEASURED, FIRST = list(packet.STEPS), list(packet.FIRST_NIGHT)
GPU = {"name": "NVIDIA GeForce RTX 4090", "memory.free": "24000", "driver_version": "580.1"}
MODEL_LAYERS = packet.SETUPS["strong"]["weights_mb"]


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
    made = {**dict.fromkeys(first.PANEL_FIELDS), "report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": identity,
            "reported_server": server, "items": items, "experimental": True, "publishable": False, "model_label": request["model"]["label"], "requested_server": {"arguments": started_with},
            "attempts": [{"outcome": "finished", "wall_seconds": 850.0, "server": server, "server_logged": {"generations": len(items), "output_tokens": 10**6}}], "thinking": {"requested": "on" if on else "off"}}
    change(made)
    made["summary"] = lane.summarize(items, metrics) if made["items"] == [] else lane.summarize(made["items"], metrics)
    made["thinking"]["verdict"] = lane.reasoning_verdict(made["reported_server"], made["summary"])
    if made["items"]:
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
            "reported_server": {**seen(accelerator, asked["context_tokens"]), "context_tokens_for_the_agent": asked["context_tokens"]}, "docker": {"emulated": False, "architecture": "x86_64"}, "traffic": {"bytes": 3 * 10**9, "longest_gap_seconds": 1.2}, "trials": trials, "experimental": True, "publishable": False,
            "benchmark": pins["benchmark"], "machine": {"gpus": ["NVIDIA GeForce RTX 4090, 580.1"] * 2, "visible_gpus": packet.SETUPS[name.split("-")[0]]["gpus"] if accelerator == "cuda" else None},
            "set_aside": list(set_aside), "wall_seconds": sum(30.0 + (seconds(n) or 0) for n in range(len(tasks))) + 12 * len(tasks)}
    change(made)
    made["trials"] = [row for row in made["trials"] if row]
    counted = [{**row, "passed": bool(row["passed"])} for row in made["trials"]]
    unfinished = sum(row.get("ending") != "finished" for row in [*counted, *made["set_aside"]])
    made["summary"] = {**agent.summarize(counted, len(tasks), made["set_aside"]), "interrupted_tries": 0,
                       "unlogged_tokens_at_most": unfinished * asked["limits"]["output_tokens_per_reply"]}
    made["identity_sha256"] = lane._digest(made["identity"])
    return made


def report_for(name, accelerator="cuda", **options):
    return (agent_report if "-agent-" in name else text_report)(name, accelerator, **options)


def placed(name, accelerator="cuda"):
    """The weights per GPU that the server log shows, and the memory nvidia-smi saw."""
    if accelerator != "cuda":
        return {"CPU": 900.0}, {}
    return ({"CPU": 272.8, "CUDA0": 10400.0, "CUDA1": 10100.0}, {"0": 12000, "1": 12000}) if name.startswith("strong") else ({"CUDA0": 2400.0}, {"0": 5000, "1": 3})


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
    def stand_ins(self, accelerator="cuda", reports=None, during=lambda name, clock: None, places=None, commit=COMMIT,
                  fetched=lambda setup: None):
        """Everything but the packet's own logic. `self.ran` lists what would touch the machine or the network, in order."""
        def measure(work, name, found, acc, clock):
            self.ran.append(name)
            during(name, clock)
            self.leave(name, acc, (reports or {}).get(name) or report_for(name, acc), place=(places or {}).get(name))

        def look(_accelerator):
            self.ran.append("inventory")
            return {"accelerator": accelerator, "gpus": [GPU, GPU]}

        def tools(*_args):
            self.ran.append("tools")
            return {"server": "/s", "server_sha256": SERVER, "speed": 300.0}

        def model(_work, setup, _accelerator, speed):
            self.ran.append(setup + "-model")
            fetched(setup)
            return speed

        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()) as shown:
            for patch in (mock.patch.object(first, "command_output", side_effect=lambda *command: commit if "rev-parse" in command else ""),
                          mock.patch.object(first, "inventory", side_effect=look), mock.patch.object(packet, "inventory_problem", return_value=None),
                          mock.patch.object(packet, "fetch_tools", side_effect=tools), mock.patch.object(packet, "fetch_model", side_effect=model),
                          mock.patch.object(packet, "measure", side_effect=measure)):
                stack.enter_context(patch)
            try:
                yield
            finally:
                self.shown = shown.getvalue()

    def run_packet(self, accelerator="cuda", reports=None, during=lambda name, clock: None, places=None, commit=COMMIT,
                   fetched=lambda setup: None, **options):
        with self.stand_ins(accelerator, reports, during, places, commit, fetched):
            return packet.run(self.out, accelerator, **options)

    def command(self, *arguments, **stand_ins):
        """The same through the command line, as the owner types it. Returns the exit code and what is on record."""
        self.ran.clear()
        with self.stand_ins(**stand_ins):
            code = packet.main(["run", "--output", str(self.out), *arguments])
        return code, self.saved()

    def steps_run(self):
        return [name for name in self.ran if name in packet.STEPS]

    def saved(self, **change):
        """What is on record, after changing it."""
        saved = {**json.loads((self.out / "packet.json").read_text()), **change}
        (self.out / "packet.json").write_text(json.dumps(saved))
        return saved

    def verdict(self, commit=None):
        return packet.verify(self.out / "packet-b.tar.gz", commit)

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

    def problem(self, name, report=None, regrade=None, place=None, accelerator="cuda"):
        report = report or report_for(name)
        devices, added = place or placed(name)
        files = {"report.json": report, "rescore.json": regrade or ("-agent-" not in name and regrade_of(report))}
        whole = {"accelerator": accelerator, "server_sha256": SERVER, "inventory": {"gpus": [GPU, GPU]}}
        return packet.checked(name, {"devices": devices, "gpu_memory_added_mb": added}, files.get, whole) or "accepted"


class PacketTests(PacketCase):
    def test_the_first_night_passes_and_verifies_offline_after_every_order_rule(self):
        self.assertTrue(self.run_packet()["passed"])
        self.assertEqual(self.ran, ["inventory", "tools", "small-model", *FIRST[:3], "strong-model", *FIRST[3:]], "tools first, each model just before its steps")
        self.assertEqual(FIRST[-1], "strong-agent-native", "the main purpose comes before everything long")
        found = self.verdict(COMMIT)
        self.assertEqual((found["passed"], found["consistent_with_two_gpu_cuda"], found["measured"], found["problems"]), (True, True, FIRST, {}))
        self.assertEqual(found["skipped"], dict.fromkeys(packet.SECOND_NIGHT, packet.LATER))
        self.assertIn("hours", found["forecast"]["strong"])
        self.assertEqual(found["forecast"]["small"], {"withheld": "small-agent-native was not measured"})
        with self.assertRaisesRegex(packet.PacketError, "expected commit"):
            self.verdict("d" * 40)

    def test_the_second_night_goes_on_with_the_command_the_first_one_prints(self):
        code, _ = self.command()
        self.assertEqual(code, 0)
        closing = self.shown[self.shown.index("planned steps are measured"):]
        self.assertNotIn("passed", closing)
        line = next(line.strip() for line in closing.splitlines() if "--second-night" in line)
        words = shlex.split(line)
        self.assertEqual((words[0], Path(words[1]).name, words[2:]), ("python3", "server_packet_b.py", ["run", "--output", str(self.out), "--second-night", "--hours", "20"]))
        self.assertEqual(self.command(*words[5:])[0], 0)
        self.assertEqual(self.steps_run(), list(packet.SECOND_NIGHT))
        self.assertEqual((self.verdict()["measured"], self.command()[0], self.ran), (MEASURED, 0, []), "asked for once, it stays part of the plan")

    def test_the_first_night_fits_even_if_every_step_takes_its_whole_limit(self):
        limits = packet.LIMITS
        download = packet.needed_bytes("cuda", FIRST)[0] * 8 / (packet.NEEDED_MBIT * 1e6)
        whole = limits["inventory_seconds"] + limits["tools_seconds"] + download + sum(packet.step_seconds(name, "cuda") for name in FIRST)
        self.assertLessEqual(whole, packet.HOURS * 3600)
        for name in MEASURED:
            self.assertLess(packet.seconds_needed(name, "cuda"), packet.HOURS * 3600 / 2)
            self.assertLessEqual(packet.seconds_needed(name, "cpu"), 1200, "a rehearsal has one hour for everything")
            if name.endswith("native") and "-agent-" not in name:  # thinking replies can all be as long as allowed and still end in time
                asked = packet.settings(name, "cuda")["limits"]
                self.assertLess(asked["total_output_tokens"] / asked["wall_seconds"], 145 if name.startswith("small") else 95)

    def test_the_limits_are_shown_before_anything_starts(self):
        self.run_packet(skip=["bbeh"])
        before = self.shown.split("inventory ...")[0]
        for text in ("strong-agent-native", "GPU-hours", "stops after 10 hours", "(25 GB if", "Free disk needed: 62 GB", "40 Mbit/s (25 GB in 84 minutes)",
                     "TRAFFIC: at most 66 GB in all", "20 GB for the agent steps", "small-bbeh-standard       " + packet.LEFT_OUT, "small-mmlu-native         " + packet.LATER):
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

    def test_each_weak_text_result_is_refused(self):
        name = "strong-ifbench-native"
        for change, message in (
                (edit("state", to="incomplete"), "incomplete"), (edit("evidence_tier", to="community_observation"), "not managed"),
                (edit("simulated", to=True), "expected fields"), (edit("report_version", to="older"), "not the run"),
                (edit("identity", "protocol", to="paired_v1"), "not the run"), (edit("identity", "sampler", to=None), "not the run"),
                (edit("identity", "limits", "output_tokens_per_item", to=99), "not the run"), (edit("identity", "model", "sha256", to="x"), "not the run"),
                (edit("identity", "server", "binary_sha256", to="x"), "not the run"), (edit("identity", "server", "gpu_layers", to=0), "not the run"),
                (edit("identity", "generation", "temperature", to=0.0), "not the run"), (edit("identity", "panel_sha256", to="x"), "not the run"),
                (edit("identity", "runner", "lane_sha256", to="x"), "another version"), (edit("identity", "harness", "lock_sha256", to="x"), "another version"),
                (edit("reported_server", "build", to="fake"), "own report"), (edit("reported_server", "gpu_layers_offloaded", to=41), "every layer"),
                (edit("reported_server", "context_tokens_per_slot", to=4096), "own report"), (edit("reported_server", to=None), "own report"),
                (edit("items", to=[]), "not every question"), (lambda report: report["items"].reverse(), "not every question"),
                (edit("items", 3, "status", to="ungraded"), "not every question"), (edit("items", 3, "output_tokens", to=0), "no valid measurements"),
                (edit("items", 3, "output_tokens", to=40000), "no valid measurements"), (edit("items", 3, "seconds", to=-1.0), "no valid measurements"),
                (edit("items", 3, "finish_reason", to="error"), "no valid measurements"), (edit("items", 3, "finish_reason", to="max_tokens"), "contradict"),
                (edit("items", 3, "hit_token_cap", to=True), "contradict"), (edit("items", 3, "scores", "prompt_level_loose", to=0.3), "contradict"),
                (edit("items", 3, "seconds", to=9000.0), "times do not add up"), (edit("attempts", 0, "outcome", to="killed"), "times do not add up"),
                (edit("attempts", 0, "wall_seconds", to=99999.0), "times do not add up"), (edit("attempts", to=None), "missing required parts")):
            with self.subTest(message=message):
                self.assertIn(message, self.problem(name, text_report(name, change=change)))
        report = text_report(name)
        for key, value in (("graded", 1), ("output_tokens", 5), ("hit_token_cap", 4)):
            self.assertIn("summary does not match", self.problem(name, {**report, "summary": {**report["summary"], key: value}}))
        for thinking in ({"requested": "on", "verdict": "none_observed_switch_present"}, {"requested": "off", "verdict": "thinking_observed"}):
            self.assertIn("summary does not match", self.problem(name, {**report, "thinking": thinking}))
        for observed in (None, {}, {**report["observed"], "finished": 1}, {**report["observed"], "observed_version": "x"}):
            self.assertIn("lengths and times", self.problem(name, {**report, "observed": observed}))
        for change in ({"harness_regrade_identical": False}, {"authors_scorer_identical": None}, {"items": 29}, {"report_sha256": "x"}, {"identity_sha256": "x"}):
            self.assertIn("regrade is missing or disagrees", self.problem(name, report, regrade_of(report, **change)))
        for key, value in (("run", 1), ("harness_regrade_mismatches", ["1"]), ("authors_scorer", 1), ("authors_scorer_mismatches", ["1"])):
            regrade = regrade_of(report)
            regrade["metrics"]["prompt_level_loose"][key] = value
            self.assertIn("regrade is missing or disagrees", self.problem(name, report, regrade))
        self.assertIn("regrade is missing", self.problem(name, report, {"none": 1}))
        self.assertIn("not the run", self.problem(name, text_report("strong-ifbench-standard")), "the two modes never stand in for each other")
        self.assertIn("not the run", self.problem(name, text_report("small-ifbench-native")), "nor do the two models")
        self.assertIn("not the run", self.problem(name, text_report(name, "cpu")), "nor a rehearsal")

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

    def test_an_interrupted_try_keeps_its_grade_but_does_not_support_a_cost_forecast(self):
        name = "strong-agent-native"
        report = agent_report(name)
        summary = agent.summarize(report["trials"], len(report["trials"]), interrupted_tries=1)
        summary.update(interrupted_tries=1, unlogged_tokens_at_most=packet.AGENT["output_tokens_per_reply"])
        report["summary"] = summary
        self.assertEqual(self.problem(name, report), "accepted")
        cost = packet.cost(name, report)
        self.assertEqual(cost["passed"], summary["passed"])
        for key in ("seconds_per_task", "output_tokens_per_task"):
            self.assertTrue(cost[key]["partial"])
            self.assertIsNone(cost[key]["total"])
        self.assertIn("withheld", packet.forecast_agent(name, report))
        summary["time_per_task"] = agent_report(name)["summary"]["time_per_task"]
        self.assertIn("summary does not match", self.problem(name, report))

    def test_a_recorded_retry_counts_once_against_cost_forecast_and_budget(self):
        name = "strong-agent-native"
        first = dict(agent_report(name)["trials"][0], status="ungraded", passed=None, ending="no_result", agent_seconds=100.0)
        allowance = packet.AGENT["output_tokens_per_reply"]

        def retried(**changes):
            report = agent_report(name, set_aside=[{**first, **changes}])
            report["wall_seconds"] += 130.0
            return report

        report = retried()
        self.assertEqual(self.problem(name, report), "accepted")
        self.assertEqual(report["summary"]["server_output_tokens"], 78000)
        cost = packet.cost(name, report)
        self.assertEqual((cost["seconds_per_task"]["total"], cost["output_tokens_per_task"]["total"]), (4750.0, 78000))
        forecast = packet.forecast_agent(name, report)
        self.assertEqual(forecast["hours"]["expected"], round(report["wall_seconds"] * 30 / 12 / 3600, 2))
        self.assertEqual(forecast["output_tokens"]["expected"], 195000)

        left = packet.AGENT["total_output_tokens"] - 72000 - allowance
        boundary = retried(server_output_tokens=left)
        self.assertEqual(self.problem(name, boundary), "accepted")
        boundary["summary"]["unlogged_tokens_at_most"] = 0
        self.assertIn("unfinished", self.problem(name, boundary))
        missing_usage = retried()
        del missing_usage["set_aside"][0]["server_output_tokens"]
        self.assertIn("measurements", self.problem(name, missing_usage))
        self.assertIn("more output tokens", self.problem(name, retried(server_output_tokens=left + 1)))
        for change in ({"server_output_tokens": None}, {"server_output_tokens": -1}, {"server_output_tokens": True},
                       {"server_output_tokens": 1}, {"agent_seconds": -1}, {"turns": -1}, {"passed": False}):
            with self.subTest(change=change):
                self.assertIn("measurements", self.problem(name, retried(**change)))
        self.assertIn("times do not add up", self.problem(name, retried(agent_seconds=1000.0)))
        missing = retried(test_seconds=None)
        self.assertEqual(self.problem(name, missing), "accepted")
        self.assertIsNone(packet.cost(name, missing)["seconds_per_task"]["total"])
        self.assertIn("withheld", packet.forecast_agent(name, missing))

    def test_each_weak_agent_result_is_refused(self):
        name = "strong-agent-native"
        other = agent_report(name, change=edit("machine", "gpus", to=["NVIDIA GeForce RTX 3090, 580.1"] * 2))
        self.assertIn("other GPUs than the inventory", self.problem(name, other))
        updated = agent_report(name, change=edit("machine", "gpus", to=["NVIDIA GeForce RTX 4090, 590.2"] * 2))
        self.assertEqual(self.problem(name, updated), "accepted", "a new driver between two nights is no other machine")
        for change, message in (
                (edit("state", to="incomplete"), "these have none"), (edit("evidence_tier", to="community_observation"), "not managed"), (edit("extra", to=1), "expected fields"),
                (edit("identity", "request", "tasks", to="log-summary-date-ranges"), "not the run"), (edit("identity", "request", "limits", "turns_per_task", to=200), "not the run"),
                (edit("identity", "request", "limits", "time_multiplier", to=2), "not the run"), (edit("identity", "tasks_sha256", to="x"), "not the run"),
                (edit("identity", "request", "protocol", to="paired_v1"), "not the run"), (edit("identity", "request", "server", "binary_sha256", to="x"), "not the run"),
                (edit("identity", "guard_sha256", to="x"), "another version"), (edit("identity", "runner", "code_sha256", to=["x", "y"]), "another version"),
                (edit("identity", "harness", "lock_sha256", to="x"), "another version"), (edit("reported_server", "gpu_layers_offloaded", to=3), "every layer"),
                (edit("docker", "emulated", to=True), "x86_64"), (edit("traffic", to=None), "missing required parts"), (edit("traffic", "bytes", to=0), "traffic was not counted"),
                (edit("traffic", "bytes", to=21 * 10**9), "more than allowed"), (edit("docker", "architecture", to="aarch64"), "x86_64"), (edit("machine", "visible_gpus", to="0"), "other GPUs"),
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
                       edit("set_aside", to=[{"task": "path-tracing", "trial": 0, "status": "ungraded", "passed": None, "ending": "no_result", "agent_seconds": 1.0, "server_output_tokens": 0}])):
            self.assertEqual(self.problem(name, agent_report(name, change=change)), "accepted", "unusual, but it can happen")
        self.assertIn("not the run", self.problem(name, agent_report("small-agent-native")))

    def test_the_model_itself_has_to_be_on_the_expected_gpus(self):
        """WD-043: the server saying "all layers" beside a megabyte on each card is no evidence."""
        for name, place, message in (
                ("small-mmlu-native", ({"CPU": 2400.0}, {}), "no GPU"), ("small-mmlu-native", ({"CUDA0": 2400.0}, {"0": 30}), "weights on GPU 0"),
                ("small-mmlu-native", ({"CUDA0": 1.0, "CPU": 2400.0}, {"0": 1}), "only 1 MiB"),
                ("strong-mmlu-native", ({"CUDA0": 20600.0}, {"0": 22000}), "expected ['CUDA0', 'CUDA1']"),
                ("strong-mmlu-native", ({"CUDA0": 1.0, "CUDA1": 1.0, "CPU": 35000.0}, {"0": 1, "1": 1}), "only 2 MiB"),
                ("strong-agent-native", ({"CUDA0": 1.0, "CUDA1": 1.0, "CPU": 35000.0}, {"0": 1, "1": 1}), "only 2 MiB"),
                ("strong-mmlu-native", ({"CUDA0": 20000.0, "CUDA1": 600.0}, {"0": 21000, "1": 900}), "with 4800 on each"),
                ("strong-mmlu-native", ({"CUDA0": 9000.0, "CUDA1": 9000.0, "CPU": 2500.0}, {"0": 10000, "1": 10000}), "expected at least 19500"),
                ("strong-mmlu-native", ({"CUDA0": 10400.0, "CUDA1": 10100.0}, {"0": 12000, "1": 400}), "weights on GPU 1"),
                ("small-agent-native", placed("strong"), "expected ['CUDA0']")):
            with self.subTest(name=name, message=message):
                self.assertIn(message, self.problem(name, place=place))
        for name in MEASURED:
            self.assertEqual(self.problem(name), "accepted")

    def test_a_model_that_keeps_thinking_is_a_finding_and_not_a_failure(self):
        def think(report):
            report["items"][0]["reasoning_characters"] = 50
        name = "small-mmlu-standard"
        self.run_packet(reports={name: text_report(name, change=think)})
        found = self.verdict()
        self.assertTrue(found["passed"])
        self.assertEqual(found["cost"][name]["thinking"], {"requested": "off", "verdict": "thinking_observed"})

    def test_one_failed_step_leaves_the_others_and_says_how_far_it_came(self):
        broken = text_report("strong-bbeh-standard", change=edit("attempts", 0, "outcome", to="wall_time_limit"))
        broken["state"] = "incomplete"
        for item in broken["items"][31:]:
            del item["output_tokens"]
        outcome = self.run_packet(reports={"strong-bbeh-standard": broken}, force_failure="small-mmlu-standard")
        self.assertEqual((outcome["passed"], len(self.steps_run())), (False, len(FIRST) - 1))
        found = self.verdict()
        self.assertEqual(found["problems"], {"small-mmlu-standard": "failure forced for a test",
                                             "strong-bbeh-standard": "the run is incomplete (wall_time_limit); 31 of 46 questions were answered"})
        self.assertEqual((found["passed"], found["consistent_with_two_gpu_cuda"], len(found["measured"])), (False, False, len(FIRST) - 2))
        self.assertNotIn("strong-bbeh-standard", found["cost"])
        self.ran.clear()
        self.assertTrue(self.run_packet()["passed"], "the same command finishes what failed")
        self.assertEqual(self.steps_run(), ["small-mmlu-standard", "strong-bbeh-standard"])

    def test_a_missing_model_costs_only_its_own_steps(self):
        def fetched(setup):
            if setup == "strong":
                raise packet.PacketError("a download was too slow: model.gguf at 3 Mbit/s; the next run continues it")
        code, saved = self.command(fetched=fetched)
        self.assertEqual((code, self.steps_run(), self.ran.count("strong-model")), (3, FIRST[:3], 1), "asked for once, not before each of its steps")
        for name in FIRST[3:]:
            self.assertEqual(saved["steps"][name]["problem"], "not started: its model is not here (a download was too slow: model.gguf at 3 Mbit/s; the next run continues it)")
        self.assertEqual(self.verdict()["measured"], FIRST[:3])
        self.assertIn("3 of 7 planned steps are measured", self.shown)
        self.assertEqual((self.command()[0], self.steps_run()), (0, FIRST[3:]))

    def test_nothing_is_measured_without_a_fit_machine_or_the_tools(self):
        for step in ("inventory", "tools"):
            outcome = self.run_packet(force_failure=step)
            self.assertEqual((outcome["problem"], self.steps_run()), (step + ": failure forced for a test", []))
            found = self.verdict()
            self.assertEqual((found["passed"], found["problems"]["packet"], found["measured"]), (False, step + ": failure forced for a test", []))

    def test_a_kill_costs_one_step_and_there_is_an_archive_all_the_same(self):
        name = "strong-mmlu-standard"

        def kill(step, _clock):
            if step == name:
                raise SystemExit  # nothing in the packet catches it, as with a kill or a reboot
        with self.assertRaises(SystemExit):
            self.run_packet(during=kill)
        found = self.verdict(COMMIT)  # before anything else is run
        self.assertEqual((found["measured"], found["problems"][name], list(found["cost"])), (FIRST[:4], "did not run", FIRST[:4]))
        self.assertEqual(self.saved()["running"]["name"], name)
        self.saved(running={"name": name, "seconds": 1800.0})  # killed half an hour in; that time was used
        with self.assertRaisesRegex(packet.PacketError, "another version"):
            self.run_packet(commit="d" * 40)
        self.ran.clear()
        outcome = self.run_packet()
        self.assertEqual((outcome["passed"], self.steps_run()), (True, FIRST[4:]))
        self.assertTrue(1800 <= outcome["spent_seconds"] < 1830, outcome["spent_seconds"])
        self.ran.clear()
        self.assertTrue(self.run_packet()["passed"])
        self.assertEqual((self.ran, self.verdict(COMMIT)["passed"]), ([], True), "a finished packet can always write its archive again")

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
        self.run_packet(skip=["agent", "strong-bbeh-standard"], force_failure="small-ifbench-standard")
        self.assertFalse([name for name in self.ran if "agent" in name or name == "strong-bbeh-standard"])
        code, outcome = self.command("--skip", "ifbench", "agent")
        self.assertEqual((code, self.steps_run()), (0, ["strong-bbeh-standard"]))
        self.assertEqual((outcome["passed"], outcome["steps"]["small-ifbench-standard"]["problem"]), (False, "failure forced for a test"))
        self.assertEqual(outcome["steps"]["strong-ifbench-standard"]["problem"], None, "measured earlier, so kept")
        self.assertEqual(self.verdict()["skipped"]["strong-agent-native"], packet.LEFT_OUT)
        self.assertTrue(self.run_packet()["passed"], "a step left out earlier can be added later")

    def test_a_step_killed_in_the_middle_cannot_be_left_out_unseen(self):
        def kill(name, _clock):
            if name == "strong-mmlu-standard":
                (self.out / name).mkdir()
                raise SystemExit
        with self.assertRaises(SystemExit):
            self.run_packet(during=kill)
        outcome = self.run_packet(skip=["strong-mmlu-standard"])
        self.assertEqual((outcome["passed"], outcome["steps"]["strong-mmlu-standard"]["problem"]), (False, "started, and left out before it was finished"))

    def test_used_up_hours_end_with_a_command_that_really_goes_on(self):
        def out_of_time(name, clock):
            if name == "strong-agent-native":
                clock["timed_out"] = True
                raise first.StageTimeout("")
        self.command(during=out_of_time)
        self.saved(spent_seconds=36000.0)
        reports = {name: data for name, data in self.archived().items() if "report" in name}
        for arguments in ([], ["--hours", "10"]):  # what the owner would try first
            code, after = self.command(*arguments)
            self.assertEqual((code, self.ran, after["hours"], after["spent_seconds"]), (3, [], 10, 36000.0), "no time, no work, not even a look at the machine")
            self.assertIn("same command would do nothing", self.shown)
            self.assertEqual({name: data for name, data in self.archived().items() if "report" in name}, reports)
            self.assertEqual(len(self.verdict()["measured"]), len(FIRST) - 1)
        line = next(line.strip() for line in self.shown.splitlines() if line.startswith("  python3 "))
        self.assertTrue(line.endswith("--hours 20"), line)
        self.assertEqual(self.command(*shlex.split(line)[5:])[0], 0)
        self.assertEqual(self.steps_run(), ["strong-agent-native"])
        with contextlib.redirect_stderr(io.StringIO()) as refused:
            before = (self.out / "packet.json").read_bytes()
            self.assertEqual(self.command("--hours", "12")[0], 2)
        self.assertIn("can raise that, not lower it", refused.getvalue())
        self.assertEqual((self.ran, (self.out / "packet.json").read_bytes()), ([], json.dumps(json.loads(before)).encode()), "refused before anything changed")

    def test_a_step_that_broke_off_needs_only_the_rest_of_its_time(self):
        """Asking for its whole limit again would refuse a panel that has ten minutes to go."""
        self.run_packet()
        self.saved(spent_seconds=packet.HOURS * 3600 - 2000.0)
        for name, lane_record in (("small-ifbench-native", {"state": "incomplete", "attempts": [{"wall_seconds": 3500.0}, {"wall_seconds": 2400.0}]}),  # 1,300 of 7,200 left
                                  ("small-mmlu-native", {"state": "incomplete", "attempts": [{"wall_seconds": 1500.0}]}),
                                  ("strong-ifbench-native", {"state": "complete", "attempts": [{"wall_seconds": 900.0}]}),  # only the regrade
                                  ("small-agent-native", {"complete": False, "attempts": 2, "wall_seconds": 17500.0})):  # 500 of 18,000 left
            (self.out / name).mkdir()
            (self.out / name / "run.json").write_text(json.dumps(lane_record))
        (self.out / "strong-ifbench-native/report.json").write_text("{}")
        self.ran.clear()
        outcome = self.run_packet(second_night=True)
        self.assertEqual(self.steps_run(), ["small-ifbench-native", "strong-ifbench-native", "small-agent-native"])
        self.assertIn("not started", outcome["steps"]["small-mmlu-native"]["problem"])

    def test_a_step_out_of_time_is_stopped_in_order(self):
        outcome, asked, name = [], [], "strong-mmlu-standard"

        def slow(step, clock):
            if step == name:  # a lane that answers a kill signal by finishing its report
                before = signal.signal(signal.SIGTERM, lambda *_args: asked.append("stop"))
                while not asked:
                    time.sleep(0.05)
                signal.signal(signal.SIGTERM, before)
                outcome.append(clock["timed_out"])
                raise first.StageTimeout("")
        with mock.patch.object(packet, "step_seconds", side_effect=lambda step, acc, used=0: 1 if step == name else 600):
            found = self.run_packet(during=slow)
        self.assertEqual((outcome, found["steps"][name]["problem"]), ([True], "the step used its whole limit of 0 minutes"))
        self.assertEqual(self.ran[-1], "strong-agent-native", "the next steps still run")
        self.assertEqual(signal.getsignal(signal.SIGALRM), signal.SIG_DFL)

    def test_a_step_stopped_for_its_traffic_keeps_its_finished_tasks_and_fails_none(self):
        name = "strong-agent-native"

        def stopped(report):
            report["trials"][4:] = []
            report.update(state="incomplete", stopped_by="traffic_limit", wall_seconds=3000.0, traffic={"bytes": 20_300_000_000, "longest_gap_seconds": 1.4})
        outcome = self.run_packet(reports={name: agent_report(name, change=stopped)})
        self.assertTrue(outcome["steps"][name]["problem"].startswith("the run is incomplete (traffic_limit); 4 of 12 tasks have a grade"))
        row = self.verdict()["cost"][name]
        self.assertEqual((row["tasks"], row["cut_off_after"], row["traffic_gb"], row["passed"]), (4, "4 of 12 tasks", 20.3, None))
        self.assertFalse(packet.may_continue(agent_report(name, change=stopped)), "a limit is never continued by itself")

    def test_an_agent_step_that_was_cut_off_still_gives_its_measured_cost(self):
        name = "strong-agent-native"

        def five(report):
            report["trials"][5:] = []
            report.update(state="incomplete", stopped_by="server_exited", wall_seconds=4000.0)
        self.run_packet(reports={name: agent_report(name, change=five)})
        found = self.verdict()
        names = agent.load_tasks()["sample_12"]
        self.assertEqual(found["problems"][name], "the run is incomplete (server_exited); 5 of 12 tasks have a grade, these have none: " + ", ".join(names[5:]))
        self.assertEqual((found["passed"], found["cost"][name]["cut_off_after"], found["cost"][name]["tasks"]), (False, "5 of 12 tasks", 5))
        forecast = found["forecast"]["strong"]
        self.assertEqual((forecast["partial"], forecast["from_tasks"]), (True, 5))
        self.assertTrue(0 < forecast["hours"]["low"] < forecast["hours"]["expected"] < forecast["hours"]["high"])
        for change, place in ((edit("trials", 1, "server_output_tokens", to=0), None), (edit("identity", "tasks_sha256", to="x"), None), (lambda report: None, ({"CPU": 35000.0}, {}))):
            with self.subTest(place=place):  # a part has to meet every rule a whole step has to meet
                weak = agent_report(name, change=lambda report: (five(report), change(report)))  # noqa: B023
                self.saved(steps={}, spent_seconds=0.0)
                self.run_packet(reports={name: weak}, places={name: place} if place else None)
                self.assertEqual((self.verdict()["forecast"]["strong"], name in self.verdict()["cost"]), ({"withheld": name + " was not measured"}, False))

    def test_a_partial_forecast_counts_retries_and_checks_the_ungraded_attempt(self):
        name = "strong-agent-native"
        first = dict(agent_report(name)["trials"][0], status="ungraded", passed=None, ending="no_result", agent_seconds=100.0)

        def six(report):
            report["trials"][6:] = []
            report["trials"][-1].update(status="ungraded", passed=None, ending="no_result")
            report.update(state="incomplete", stopped_by="server_exited", wall_seconds=4000.0)

        report = agent_report(name, change=six, set_aside=[first])
        self.run_packet(reports={name: report})
        result = self.verdict()
        self.assertFalse(result["passed"])
        cost, projected = result["cost"][name], result["forecast"]["strong"]
        self.assertEqual((cost["tasks"], projected["from_tasks"]), (5, 5))
        self.assertEqual(cost["output_tokens_per_task"]["total"], 36000)
        self.assertEqual(cost["seconds_per_task"]["total"], 1880.0)
        self.assertEqual(projected["output_tokens"]["expected"], 216000)
        self.assertEqual(projected["hours"]["expected"], round(1880 * 6 / 3600, 2))
        report["summary"]["interrupted_tries"] = 1
        self.assertIn("withheld", packet.forecast_finished(name, report))
        report["trials"][-1]["server_output_tokens"] = -1
        self.assertIn("no valid measurements", packet.agent_problem(name, report, "cuda", SERVER, cut_off=True))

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

    def test_edited_archives_are_refused(self):
        self.run_packet(second_night=True)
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
                (edit("accelerator", to="cpu"), "not a packet B archive"), (edit("limits", "hours", to=99), "not a packet B archive"), (edit("hours", to=99), "not a packet B archive"),
                (edit("packet_version", to="x"), "not a packet B archive"), (edit("commit", to=None), "expected commit"), (edit("spent_seconds", to=10.0**6), "does not follow"),
                (edit("cost", "strong-agent-native", "passed", to=12), "does not follow"), (edit("forecast", "strong", "hours", "expected", to=0.1), "does not follow"),
                (edit("steps", "strong-mmlu-native", "devices", to={"CPU": 1.0}), "does not follow"), (edit("steps", "strong-mmlu-native", "skipped", to="left out by the owner"), "cannot be right"),
                (edit("steps", "strong-mmlu-native", to=None), "missing required parts"), (edit("steps", to=[]), "missing required parts"),
                (edit("server_sha256", to="6" * 64), "does not follow"), (edit("problem", to="x"), "does not follow"), (edit("inventory", "gpus", to=[GPU]), "does not follow"), (edit("inventory", to=None), "does not follow"),
                (edit("inventory", "accelerator", to="cpu"), "does not follow"), (edit("inventory", "gpus", to=[{**GPU, "name": "other"}] * 2), "does not follow"),
                (edit("received_bytes", "files", to=62 * 10**9), "does not follow"), (edit("received_bytes", "tools", to=9 * 10**9), "does not follow")):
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

    def test_what_broke_off_is_continued_at_most_twice_in_all_and_a_limit_never(self):
        name, done = "strong-agent-native", {"state": "complete", "stopped_by": None}
        for reports, calls in (([self.broken("a_task_image_could_not_be_fetched"), done], 2), ([self.broken("server_exited")] * 3, 3), ([self.broken(None, 1, 0), self.broken(None, 1, 1)], 2),
                               ([self.broken("wall_time_limit")], 1), ([self.broken("output_token_limit")], 1), ([self.broken("output_tokens_unknown")], 1)):
            with self.subTest(calls=calls):
                shutil.rmtree(self.out, ignore_errors=True)
                asked, _ = self.measure(name, reports)
                self.assertEqual([resume for resume, *_rest in asked], [False] + [True] * (calls - 1))
        shutil.rmtree(self.out)
        self.measure(name, [self.broken("server_exited")] * 3)
        self.assertEqual(len(self.measure(name, [self.broken("server_exited")])[0]), 1, "another run of the command tries once, and does not count from zero again")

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
        for data, late, message in ((content[:-1] + b"x", 60, "not the pinned file"), (content + b"x", 60, "larger than allowed"), (content, -1, "too slow"), (content[:-1], 60, "brought nothing for 20 tries")):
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

    def test_a_connection_that_keeps_breaking_but_brings_something_is_not_given_up(self):
        self.out.mkdir()
        content, target, waits = os.urandom(3000), self.out / "model.gguf", []

        def answer(request, timeout):
            start = int((request.get_header("Range") or "bytes=0-")[6:-1])
            made = io.BytesIO(content[start:start + 50])  # sixty pieces, far more than the tries allowed without progress
            made.status = 206 if start else 200
            return made
        with mock.patch.object(packet.urllib.request, "urlopen", side_effect=answer), mock.patch.object(packet.time, "sleep", side_effect=waits.append):
            packet.fetch("https://example.invalid/x", target, hashlib.sha256(content).hexdigest(), 3000, time.monotonic() + 60)
        self.assertEqual((target.read_bytes() == content, len(waits), max(waits)), (True, 59, 1))

    def test_installing_the_tools_again_and_again_has_a_limit_too(self):
        self.out.mkdir()
        cache = self.out / "cache"

        def install(*_args, **_options):
            cache.mkdir(exist_ok=True)
            (cache / "tool").write_bytes(b"x" * 1000)
            return cache
        with mock.patch.object(lane, "default_cache", return_value=cache), mock.patch.object(lane, "prepare", side_effect=install), \
                mock.patch.object(packet, "fetch", return_value=None), mock.patch.object(first, "unpack_server", side_effect=lambda archive, _folder: archive):
            (self.out / "assets").mkdir()
            (self.out / "assets" / (packet.runtime_for("cuda")["runtime_id"] + ".tar.gz")).write_text("x")
            for _ in range(2):  # the second time everything is here
                packet.fetch_tools(self.out, "cuda", ["small-mmlu-standard"])
                self.assertEqual(packet.received_bytes(self.out)["tools"], 1000)
            with mock.patch.object(lane, "prepare", side_effect=lane.HarnessError("installing the locked harness failed")):
                for _ in range(5):
                    with self.assertRaises(lane.HarnessError):
                        packet.fetch_tools(self.out, "cuda", ["small-mmlu-standard"])
                with self.assertRaisesRegex(packet.PacketError, "tried too often"):
                    packet.fetch_tools(self.out, "cuda", ["small-mmlu-standard"])
            self.assertLessEqual(packet.received_bytes(self.out)["tools"], packet.LIMITS["tools_traffic_gb"] * 10**9)

    def test_a_slow_connection_is_named_before_the_long_download(self):
        self.out.mkdir()
        for speed, warned in ((300.0, False), (10.0, True)):
            with mock.patch.object(packet, "fetch", return_value=speed), contextlib.redirect_stdout(io.StringIO()) as shown:
                self.assertEqual(packet.fetch_model(self.out, "strong", "cuda", speed), speed)
            self.assertIn("21.7 GB, about %d minutes at the measured %d Mbit/s" % (10 if speed == 300 else 290, speed), shown.getvalue())
            self.assertEqual("TOO SLOW" in shown.getvalue(), warned)

    def test_a_machine_that_would_fail_at_night_is_refused_first(self):
        self.out.mkdir()
        good = {"architecture": "x86_64", "cpus": 16, "memory_mb": 64000, "version": "29", "emulated": False}

        def problem(free=(24000, 24000), skip=(), docker=good, disk=500, python="python3.12"):
            with contextlib.ExitStack() as stack:
                for target, name, options in ((first, "inventory_problem", {"return_value": None}), (agent, "check_docker", {"side_effect": docker} if isinstance(docker, Exception) else {"return_value": docker}),
                                              (agent, "docker", {"return_value": "/"}), (lane, "_python_for", {"side_effect": python} if isinstance(python, Exception) else {"return_value": python}),
                                              (lane, "default_cache", {"return_value": self.out / "cache"}), (packet.shutil, "disk_usage", {"return_value": mock.Mock(free=disk * 1e9)})):
                    stack.enter_context(mock.patch.object(target, name, **options))
                return packet.inventory_problem({"gpus": [dict(GPU, **{"memory.free": str(value)}) for value in free]}, self.out, "cuda", packet.planned(skip))

        self.assertIsNone(problem())
        self.assertIn("strong model needs 18000 MB free on GPU 0,1", problem(free=(24000, 9000)))
        self.assertIsNone(problem(free=(24000, 9000), skip=["strong"]))
        self.assertIn("--skip small", problem(free=(5000, 24000), skip=["strong"]))
        for options, message in (({"docker": FileNotFoundError(2, "no docker", "/srv/x")}, "Docker does not answer"), ({"docker": lane.HarnessError("docker info failed")}, "docker info failed"),
                                 ({"docker": {**good, "emulated": True}}, "itself"), ({"python": lane.HarnessError("pass one with --python")}, "neither python3.12 nor python3.13")):
            self.assertIn(message, problem(**options))
            self.assertNotIn("--python", problem(**options), "this command has no such option")
            self.assertIn("--skip agent", problem(**options))
            self.assertIsNone(problem(**options, skip=["agent"]))
        self.assertIn("less than 63 GB", problem(disk=60))
        self.assertIsNone(problem(disk=60, skip=["strong"]))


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
        return packet.checked(name, packet.evidence(out, name), {"report.json": edited, "rescore.json": {**regrade, "report_sha256": lane._digest(edited)}}.get,
                              {"accelerator": "cpu", "server_sha256": server_sha256})

    case.assertIsNone(judged(report))
    case.assertEqual(set(report), first.PANEL_FIELDS, "what the lane really writes, not what a fixture was told")
    for key in report:
        case.assertIn("expected fields", judged({k: v for k, v in report.items() if k != key}))
    case.assertIn("expected fields", judged({**report, "extra": 1}))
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

    def test_what_is_not_known_is_withheld(self):
        name = "small-mmlu-standard"
        missing = text_report(name, change=edit("items", 4, "seconds", to=None))
        found = packet.cost(name, missing)
        self.assertEqual((found["seconds_per_question"]["missing"], found["seconds_per_question"]["total"], found["seconds_per_correct_and_finished"]), (1, None, None))
        self.assertEqual(packet.spread([1.0, 2.0, None, None]), {"median": None, "p95": None, "total": None, "missing": 2})
        self.assertEqual(packet.spread([3.0, None, 1.0]), {"median": 3.0, "p95": None, "total": None, "missing": 1}, "a lost time never makes the rest look faster")

        def cut(report):
            for item in report["items"][:4]:
                item.update(hit_token_cap=True, finish_reason="max_tokens")
        self.assertEqual(packet.cost(name, text_report(name, change=cut))["correct_and_finished"], 12, "14 are correct, and 2 of those were cut off")
        timeless = agent_report(change=edit("trials", 5, "test_seconds", to=None))
        self.assertEqual(packet.forecast_agent("strong-agent-native", timeless), {"withheld": "the time of 1 tasks is not known"})
        self.assertIn("too few", packet.forecast_finished("strong-agent-native", {**agent_report(), "trials": agent_report()["trials"][:2]})["withheld"])
        self.assertEqual(packet.forecast({}, {}, "cuda")["strong"], {"withheld": "strong-agent-native was not measured"})

    def test_files_are_pinned(self):
        for model in packet.MODELS.values():
            self.assertRegex(model["url"], r"^https://huggingface\.co/[\w.-]+/[\w.-]+/resolve/[0-9a-f]{40}/" + model["file"].replace(".", r"\.") + "$")
            self.assertRegex(model["sha256"], r"^[0-9a-f]{64}$")
            self.assertNotRegex(model["file"], r"-of-\d+")
        self.assertEqual(packet.needed_bytes("cpu", MEASURED)[0], first.MODEL["size_bytes"] + packet.runtime_for("cpu")["archive"]["size_bytes"], "a rehearsal fetches its one model once")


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
                self.assertEqual(packet.checked(name, packet.evidence(self.out, name), load, {"accelerator": "cuda", "server_sha256": found["server_sha256"]}), "the server log shows model weights on no GPU, expected %s" % (
                    ["CUDA0"] if name.startswith("small") else ["CUDA0", "CUDA1"]))


if __name__ == "__main__":
    unittest.main()
