"""Acceptance rules, limits, resuming, forecast and archive of server packet B. No download, GPU or model.

The last class is opt-in, like test_public_harness_real. It sends the packet's own requests
through the real harnesses to a stand-in server.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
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
import own_python

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("server_packet_b", ROOT / "scripts/server_packet_b.py")
packet = importlib.util.module_from_spec(SPEC)
with mock.patch.object(sys, "path", list(sys.path)):
    SPEC.loader.exec_module(packet)

first, lane, agent, agent_protocol = packet.first, packet.lane, packet.agent, packet.agent_protocol
COMMIT, SERVER = "c" * 40, "5" * 64
MEASURED, FIRST = list(packet.STEPS), list(packet.FIRST_NIGHT)
GPU = {"name": "NVIDIA GeForce RTX 4090", "memory.free": "24000", "driver_version": "580.1"}
MODEL_LAYERS = packet.SETUPS["strong"]["weights_mb"]


def seen(accelerator, context):
    layers = 42 if accelerator == "cuda" else None
    return {"build": "b13368-7b923e60", "chat_template_sha256": "t", "context_tokens_per_slot": context, "slots": 1, "thinking_switch": True,
            "served_model_sha256": "m", "gpu_layers_offloaded": layers, "gpu_layers_total": layers}


def checked_harness(name):
    """What the lane writes of a harness after it has compared every file of it."""
    pin = lane.load_pins()["harnesses"][name]
    return {"name": name, "packages": [{"name": package["name"], "version": package["version"], "files_verified": 7} for package in pin["packages"]], "lock_sha256": pin["lock_sha256"]}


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
    harness = checked_harness(panel["harness"])
    identity = lane._identity({**request, "model": {**request["model"], "path": "/m"}}, panel, harness, 5000)
    identity["server"]["beside_binary_sha256"] = lane._digest([])
    content = [{"type": "reasoning", "reasoning": "x"}, {"type": "text", "text": "reply"}] if on else "reply"
    items = [lane._item(item, content, "stop", 100, tokens(n), seconds(n), None, dict.fromkeys(metrics, float(n % 2)), metrics, 10**6) for n, item in enumerate(panel["item_ids"])]
    if "strata" in panel:
        items = [{**item, "stratum": stratum, "grading_note": None} for item, stratum in zip(items, panel["strata"])]
    server = seen(accelerator, asked["context_tokens"])
    started_with = lane.server_command({"model": {**request["model"], "path": "<model>"}, "server": {**request["server"], "binary": "<llama-server>"}}, 5000)
    made = {**dict.fromkeys(first.PANEL_FIELDS), "report_version": lane.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": identity,
            "reported_server": server, "items": items, "experimental": True, "publishable": False, "model_label": request["model"]["label"], "requested_server": {"arguments": started_with},
            "attempts": [{"outcome": "finished", "wall_seconds": 850.0, "server": server,
                          "server_logged": {"generations": len(items), "output_tokens": sum(item["output_tokens"] for item in items)}}],
            "thinking": {"requested": "on" if on else "off"}}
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


GOOD_CHECK = {"passed": True, "problem": None, "prompt_tokens": 60012,
              "replies": [{"tokens": 40, "finish": "stop", "one_character": False, "empty": False}] * 3}


def traffic_record(name, accelerator, moved=3 * 10**9, rated=None):
    """As the lane writes it, on a card rated 1 Gbit/s, or at the rehearsal's stated speed."""
    rated = rated or packet.settings(name, accelerator)["limits"].get("assumed_mbit") or 1000
    allowance = packet.settings(name, accelerator)["limits"]["traffic_gb"] * 10**9
    return {"bytes": moved, "longest_gap_seconds": 0.8, "rated_mbit": rated, "stop_at_bytes": allowance - agent.overshoot_bytes(rated)}


def test_counts(passed):
    return {"tests": 4, "passed": 4 if passed else 3, "failed": 0 if passed else 1, "skipped": 0, "pending": 0, "other": 0}


test_counts.__test__ = False


def agent_report(name="strong-agent-native", accelerator="cuda", change=lambda report: None, seconds=lambda n: 300.0 + 10 * n, set_aside=()):
    asked, pins = packet.settings(name, accelerator), agent.load_tasks()
    tasks = agent.chosen_tasks(pins, asked["tasks"])
    identity = {"request": asked_by(name, accelerator), "tasks_sha256": lane._digest(pins), "guard_sha256": lane._sha256_file(lane._resources() / "agent_tasks/network-guard.yaml"),
                "harness": checked_harness("harbor"), "runner": {"version": agent.__version__, "code_sha256": agent.code_digests()}}
    trials = [{"task": task["name"], "trial": 0, "status": "graded", "passed": n % 3 == 0, "ending": "finished", "input_tokens": 9000, "output_tokens": 5000, "turns": 2, "unreadable_replies": 0, "agent_started": True, "context_summaries": 0,
               "agent_seconds": seconds(n), "setup_seconds": 10.0, "test_seconds": 20.0, "server_output_tokens": 6000} for n, task in enumerate(tasks)]
    made = {**dict.fromkeys(packet.AGENT_FIELDS), "agent": dict(agent.TERMINUS), "report_version": agent.REPORT_VERSION, "state": "complete", "evidence_tier": "managed_local_run", "identity": identity,
            "reported_server": {**seen(accelerator, asked["context_tokens"]), "context_tokens_for_the_agent": asked["context_tokens"]}, "docker": {"emulated": False, "architecture": "x86_64"}, "traffic": traffic_record(name, accelerator), "trials": trials, "experimental": True, "publishable": False,
            "benchmark": pins["benchmark"], "machine": {"gpus": ["NVIDIA GeForce RTX 4090, 580.1"] * 2, "visible_gpus": packet.SETUPS[name.split("-")[0]]["gpus"] if accelerator == "cuda" else None},
            "set_aside": list(set_aside), "attempts": None, "wall_seconds": sum(30.0 + (seconds(n) or 0) for n in range(len(tasks))) + 12 * len(tasks)}
    change(made)
    made["trials"] = [row for row in made["trials"] if row]
    if made["attempts"] is None:  # every try that was set aside took a start of its own, but for one whose grade was not proven
        made["attempts"] = 1 + sum("unproven" not in row for row in made["set_aside"])
    for row in made["trials"]:
        if row["status"] == "graded":  # the lane takes these from the same facts as the grade and the ending
            for key, value in (("harbor_wrote", int(bool(row["passed"]))), ("agent_out_of_time", row["ending"] == "out_of_time")):
                row.setdefault(key, value)
    for row in (*made["trials"], *made["set_aside"]):
        if row["status"] == "graded":
            row.setdefault("test_counts", test_counts(row["passed"]))
            row.setdefault("test_rows", row["test_counts"])
        elif row.get("ending") != agent.NO_PASS_SHOWN:  # a try made from a graded one has no listing that was read
            row.pop("test_counts", None)
            row.pop("test_rows", None)
    counted = [{**row, "passed": bool(row["passed"])} for row in made["trials"]]
    unfinished = sum(row.get("ending") != "finished" for row in [*counted, *made["set_aside"]])
    made["summary"] = {**agent.summarize(counted, len(tasks), made["set_aside"]), "interrupted_tries": 0,
                       "unlogged_tokens_at_most": unfinished * asked["limits"]["output_tokens_per_reply"]}
    count_the_log(made["summary"], asked["limits"])
    made["identity_sha256"] = lane._digest(made["identity"])
    write_the_conditions(made)
    return made


# What the lane leaves of a try that the model never answered. Only such a try is ever set aside and run once more.
UNANSWERED = {"status": "ungraded", "passed": None, "ending": "error:RuntimeError", "harbor_wrote": None, "agent_out_of_time": None, "agent_started": True, "input_tokens": 0, "output_tokens": 0, "turns": 0, "server_output_tokens": 0}


def interrupted(report, task, seconds, tokens, reason="wall_time_limit", name="strong-agent-native"):
    """Add an interrupted try as the lane writes it: charged as a set-aside row, and counted in the summary."""
    limits = packet.settings(name, "cuda")["limits"]
    report["set_aside"].append(agent.interrupted_row(task, 0, seconds, tokens, reason))
    report["attempts"] += 1
    report["wall_seconds"] += seconds
    counted = [{**row, "passed": bool(row["passed"])} for row in report["trials"]]
    unfinished = sum(row.get("ending") != "finished" for row in [*counted, *report["set_aside"]])
    tries = sum(bool(row.get("interrupted")) for row in report["set_aside"])
    summary = agent.summarize(counted, 12, report["set_aside"], interrupted_tries=tries)
    if report["state"] != "complete":
        summary.update(passed=None, passed_in_time=None, rate=None, wilson_95=None)
    report["summary"] = {**summary, "interrupted_tries": tries, "unlogged_tokens_at_most": unfinished * limits["output_tokens_per_reply"]}
    count_the_log(report["summary"], limits)
    write_the_conditions(report)
    return report


def write_the_conditions(report):
    """As the lane does it, after everything else of the report is there."""
    pins, request = agent.load_tasks(), report["identity"]["request"]
    report["protocol"] = agent_protocol.record(request, report["agent"], agent.chosen_tasks(pins, request["tasks"]), pins, report["identity"], report["reported_server"],
                                               report["trials"], report["set_aside"], agent.MAX_TRIES, report["summary"], False, report["machine"], report["docker"])


def count_the_log(summary, limits, short=False):
    """The log's own total, equal to the tries' total, and what follows for the token limit. `short`: an agent counted more than the log."""
    logged = summary["server_output_tokens"]
    over, reserved = logged is not None and logged > limits["total_output_tokens"], summary["unlogged_tokens_at_most"]
    summary.update(server_log_output_tokens=logged, token_limit_kept=False if over else True if logged is not None and not short and logged + reserved <= limits["total_output_tokens"] else None)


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

    def leave(self, name, accelerator, report, regrade=None, place=None, checkpoint=False):
        """What a finished or broken-off step leaves on disk."""
        devices, added = place or placed(name, accelerator)
        (self.out / name / "private").mkdir(parents=True, exist_ok=True)
        (self.out / name / "private/server.log").write_text("llama_model_loader: loaded meta data\n" + "".join("load_tensors: %12s model buffer size = %.2f MiB\n" % entry for entry in devices.items()))
        (self.out / (name + ".gpu.json")).write_text(json.dumps(added))
        (self.out / name / "report.json").write_text(json.dumps(report))
        # The lane's own checkpoint, as it writes it beside every report. A test that plants files by hand leaves it out.
        if not checkpoint:
            pass
        elif "-agent-" in name:
            saved = {"complete": report["state"] == "complete", "attempts": report.get("attempts") or 1, "wall_seconds": report["wall_seconds"]}
        else:
            saved = {"state": report["state"], "attempts": report["attempts"]}
        if checkpoint:
            (self.out / name / "run.json").write_text(json.dumps(saved))
        if "-agent-" not in name and report["state"] == "complete":
            (self.out / name / "rescore.json").write_text(json.dumps(regrade or regrade_of(report)))

    @contextlib.contextmanager
    def stand_ins(self, accelerator="cuda", reports=None, during=lambda name, clock: None, places=None, commit=COMMIT,
                  fetched=lambda setup: None, checked=None, rated=1000):
        """Everything but the packet's own logic. `self.ran` lists what would touch the machine or the network, in order."""
        elapsed = 0.0
        timer = mock.Mock(wraps=time)
        timer.monotonic.side_effect = lambda: time.monotonic() + elapsed

        def measure(work, name, found, acc, clock):
            nonlocal elapsed
            self.ran.append(name)
            during(name, clock)
            report = (reports or {}).get(name) or report_for(name, acc)
            used = packet.used_seconds(work / name)  # what the step had used before this attempt
            if used == math.inf:
                return  # the lane had finished: the real step only regrades, in moments
            self.leave(name, acc, report, place=(places or {}).get(name), checkpoint=True)
            # Simulate time passing while the real packet clock wraps the stand-in.
            # CPU rehearsals have one task and a 900s lane limit.
            elapsed += max(0.0, (5000 if acc == "cuda" and "-agent-" in name else 900) - (0.0 if used == math.inf else used))

        def look(_accelerator):
            self.ran.append("inventory")
            return {"accelerator": accelerator, "gpus": [GPU, GPU]}

        def tools(*_args):
            self.ran.append("tools")
            return {"server": str(self.out / "runtime" / "llama-server"), "server_sha256": SERVER, "speed": 300.0}

        def model(_work, setup, _accelerator, speed):
            self.ran.append(setup + "-model")
            fetched(setup)
            return speed

        def check(_work, setup, _found, _accelerator):
            self.ran.append(setup + "-check")
            return copy.deepcopy(checked or GOOD_CHECK)

        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()) as shown:
            for patch in (mock.patch.object(packet, "time", timer), mock.patch.object(first, "command_output", side_effect=lambda *command: commit if "rev-parse" in command else ""),
                          mock.patch.object(first, "inventory", side_effect=look), mock.patch.object(packet, "inventory_problem", return_value=None),
                          mock.patch.object(packet, "fetch_tools", side_effect=tools), mock.patch.object(packet, "fetch_model", side_effect=model),
                          mock.patch.object(packet, "measure", side_effect=measure), mock.patch.object(packet, "check_model", side_effect=check),
                          mock.patch.object(agent, "rated_mbit", **({"side_effect": rated} if isinstance(rated, Exception) else {"return_value": rated}))):
                stack.enter_context(patch)
            try:
                yield
            finally:
                self.shown = shown.getvalue()

    def run_packet(self, accelerator="cuda", reports=None, during=lambda name, clock: None, places=None, commit=COMMIT,
                   fetched=lambda setup: None, **options):
        with self.stand_ins(accelerator, reports, during, places, commit, fetched):
            # The full-plan fixtures exercise both agent steps under explicit supervision.
            options.setdefault("attended", accelerator == "cuda")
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
    def test_one_command_runs_the_agent_tasks_and_names_the_command_for_what_was_left_out(self):
        code, first = self.command("--skip", "bbeh")
        self.assertEqual((code, self.steps_run()), (0, [name for name in FIRST if "bbeh" not in name]), "agent tasks are part of the night")
        closing = self.shown[self.shown.index("planned steps are measured"):]
        line = closing.splitlines()[closing.splitlines().index(next(line for line in closing.splitlines() if line.startswith("Left out as asked"))) + 1]
        self.assertNotIn("--skip", line)
        self.assertEqual(self.command(*shlex.split(line)[5:])[0], 0)
        self.assertEqual(self.steps_run(), ["small-bbeh-standard", "strong-bbeh-standard"])
        self.assertNotIn("--attended", self.shown)

    def test_a_strong_model_that_fails_its_check_loses_only_its_own_steps(self):
        failed = {"passed": False, "problem": "a reply was a run of one repeated character", "prompt_tokens": 60012, "replies": []}
        code, saved = self.command(checked=failed)
        self.assertEqual((code, self.steps_run()), (3, FIRST[:3]))
        for name in FIRST[3:]:
            self.assertEqual(saved["steps"][name]["problem"], "not started: its model is not ready "
                             "(the model failed its check before its steps: a reply was a run of one repeated character)")
        self.assertEqual(saved["checks"]["strong"], failed)

    def test_a_failed_agent_step_is_tried_again_by_the_same_command(self):
        self.command("--force-failure", "strong-agent-native")
        self.assertTrue(self.saved()["steps"]["strong-agent-native"]["problem"])
        self.assertIn("strong-agent-native", self.verdict()["problems"])
        code, after = self.command()
        self.assertEqual((code, self.steps_run(), after["passed"]), (0, ["strong-agent-native"], True))

    def test_the_first_night_passes_and_verifies_offline_after_every_order_rule(self):
        self.assertTrue(self.run_packet()["passed"])
        self.assertEqual(self.ran, ["inventory", "tools", "small-model", *FIRST[:3], "strong-model", "strong-check", *FIRST[3:]],
                         "tools first, each model just before its steps, and the strong one checked before its long steps")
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
        whole = limits["inventory_seconds"] + limits["tools_seconds"] + packet.CHECK["seconds"] + download + sum(packet.step_seconds(name, "cuda") for name in FIRST)
        self.assertLessEqual(whole, packet.HOURS * 3600)
        for name in MEASURED:
            self.assertLess(packet.seconds_needed(name, "cuda"), packet.HOURS * 3600 / 2)
            # A rehearsal has one hour for everything. Its agent step needs more than the task's own limits, so that a
            # slow machine grades the task "out of time" instead of cutting the step off.
            self.assertLessEqual(packet.seconds_needed(name, "cpu"), 2400 if "-agent-" in name else 1200)
            if "-agent-" in name:
                self.assertGreater(packet.settings(name, "cpu")["limits"]["wall_seconds"], 900 + 900 + 120)
            if name.endswith("native") and "-agent-" not in name:  # thinking replies can all be as long as allowed and still end in time
                asked = packet.settings(name, "cuda")["limits"]
                items = packet.settings(name, "cuda")["items"]
                self.assertLess(items * asked["output_tokens_per_item"] / asked["wall_seconds"], 145 if name.startswith("small") else 95)

    def test_advertised_disk_space_passes_preflight_in_a_fresh_folder(self):
        self.out.mkdir()
        for accelerator in ("cuda", "cpu"):
            for skip in ([], ["small"], ["strong"], ["agent"]):
                for attended in (False, True):
                    with self.subTest(accelerator=accelerator, skip=skip, attended=attended):
                        limits = packet.describe_limits(accelerator, skip, packet.HOURS, False, attended)
                        line = next(row for row in limits.splitlines() if row.startswith("Free disk needed"))
                        shown = int(line.split()[-2])
                        steps = packet.planned(skip, False, attended or accelerator == "cpu")
                        free = mock.Mock(free=shown * 10**9)
                        with mock.patch.object(lane, "default_cache", return_value=self.out / "cache"), \
                                mock.patch.object(packet.shutil, "disk_usage", return_value=free):
                            self.assertIsNone(packet.disk_problem(self.out, accelerator, steps))
                            free.free -= 10**9
                            self.assertIn("disk", packet.disk_problem(self.out, accelerator, steps))

    def test_the_limits_are_shown_before_anything_starts(self):
        self.run_packet(skip=["bbeh"])
        before = self.shown.split("inventory ...")[0]
        for text in ("strong-agent-native", "GPU-hours", "stops after 10 hours", "(25 GB if", "Free disk needed: 63 GB", "45 Mbit/s (25 GB in 74 minutes)",
                     "at most 20 GB of task traffic per agent step", "stops at 18.50 GB", "installed before the night", "small-bbeh-standard       " + packet.LEFT_OUT, "small-mmlu-native         " + packet.LATER):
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

    def test_text_requires_an_offline_regrade_and_observed_replies(self):
        name = "strong-ifbench-native"
        report = text_report(name)
        for key, value in (("rescore_version", "other"), ("authors_scorer_commit", "0" * 40), ("model_server_used", True), ("evidence_class", "replayed")):
            with self.subTest(key=key):
                self.assertIn("regrade", self.problem(name, report, regrade_of(report, **{key: value})) or "")
        simulated = text_report(name, change=lambda r: r["attempts"][0].update(simulated=True))
        self.assertIn("regrade", self.problem(name, simulated, regrade_of(simulated)) or "")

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
                (edit("reported_server", "engine", to="vllm"), "own report"), (edit("experimental", to=False), "private"),
                (edit("reported_server", "slots", to=True), "own report"),
                (edit("reported_server", "gpu_layers_total", to=42.0), "every layer"),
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
        report = agent_report(name, change=edit("attempts", to=2))
        summary = agent.summarize(report["trials"], len(report["trials"]), interrupted_tries=1)
        summary.update(interrupted_tries=1, unlogged_tokens_at_most=packet.AGENT["output_tokens_per_reply"])
        count_the_log(summary, packet.AGENT)
        report["summary"] = summary
        write_the_conditions(report)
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
        first = dict(agent_report(name)["trials"][0], **UNANSWERED, agent_seconds=100.0)
        allowance = packet.AGENT["output_tokens_per_reply"]

        def retried(**changes):
            report = agent_report(name, set_aside=[{**first, **changes}])
            report["wall_seconds"] += 130.0
            return report

        report = retried()
        self.assertEqual(self.problem(name, report), "accepted")
        self.assertEqual(report["summary"]["server_output_tokens"], 72000)
        cost = packet.cost(name, report)
        self.assertEqual((cost["seconds_per_task"]["total"], cost["output_tokens_per_task"]["total"]), (4750.0, 72000))
        forecast = packet.forecast_agent(name, report)
        self.assertEqual(forecast["hours"]["expected"], round(report["wall_seconds"] * 30 / 12 / 3600, 2))
        self.assertEqual(forecast["output_tokens"]["expected"], 180000)

        left = packet.AGENT["total_output_tokens"] - 72000 - allowance

        def cut(tokens):  # an interrupted try is the one kind of try beside a grade that can hold an answer
            return interrupted(agent_report(name, change=edit("attempts", to=2)), first["task"], 130.0, tokens)
        boundary = cut(left)
        self.assertEqual(self.problem(name, boundary), "accepted")
        boundary["summary"]["unlogged_tokens_at_most"] = 0
        self.assertIn("unfinished", self.problem(name, boundary))
        missing_usage = retried()
        del missing_usage["set_aside"][0]["server_output_tokens"]
        self.assertIn("should have counted", self.problem(name, missing_usage))
        self.assertIn("more output tokens", self.problem(name, cut(left + 1)))
        for answered in ({"server_output_tokens": 6000}, {"output_tokens": 5000, "server_output_tokens": 5000}, {"agent_out_of_time": True}, {"ending": agent.AFTER_ITS_WORK, "server_output_tokens": 1},
                         {"ending": "tests_did_not_start", "harbor_wrote": 0, "turns": 5}, {"ending": "out_of_time", "agent_out_of_time": True, "never_asked": True, "turns": 3}, {"input_tokens": 10}):
            with self.subTest(answered=answered):  # its task was answered twice, and the second answer took the place of the first
                self.assertEqual(self.problem(name, retried(**answered)), "a try was set aside that should have counted")
        for change in ({"server_output_tokens": None}, {"server_output_tokens": -1}, {"server_output_tokens": True},
                       {"output_tokens": 2, "server_output_tokens": 1}, {"unreadable_replies": -1}, {"harbor_wrote": 0.5}, {"ending": "no_result", "harbor_wrote": 1}, {"server_output_tokens_at_least": -1}, {"agent_seconds": -1}, {"turns": -1}, {"passed": False}):
            with self.subTest(change=change):
                self.assertRegex(self.problem(name, retried(**change)), "no valid measurements|set aside that should have counted")
        self.assertIn("times do not add up", self.problem(name, retried(agent_seconds=1000.0)))
        missing = retried(test_seconds=None)
        self.assertEqual(self.problem(name, missing), "accepted")
        self.assertIsNone(packet.cost(name, missing)["seconds_per_task"]["total"])
        self.assertIn("withheld", packet.forecast_agent(name, missing))

    def test_agent_settings_must_match_even_with_a_fresh_identity_digest(self):
        name = "strong-agent-native"
        for accelerator in ("cpu", "cuda"):
            context = packet.settings(name, accelerator)["context_tokens"]
            valid = agent_report(name, accelerator)
            self.assertEqual(self.problem(name, valid, accelerator=accelerator), "accepted")
            del valid["reported_server"]["context_tokens_for_the_agent"]
            write_the_conditions(valid)
            self.assertEqual(self.problem(name, valid, accelerator=accelerator), "accepted")
            for path, value in ((("experimental",), 1), (("publishable",), 0), (("identity", "request", "trials"), True),
                                (("identity", "request", "limits", "time_multiplier"), True),
                                (("identity", "request", "server", "context_tokens"), float(context)),
                                (("reported_server", "context_tokens_for_the_agent"), float(context)),
                                (("reported_server", "context_tokens_for_the_agent"), context // 2)):
                with self.subTest(accelerator=accelerator, path=path, value=value):
                    report = agent_report(name, accelerator, change=edit(*path, to=value))
                    self.assertEqual(report["identity_sha256"], lane._digest(report["identity"]))
                    reason = "agent's context" if path[0] == "reported_server" else "not the run"
                    self.assertIn(reason, self.problem(name, report, accelerator=accelerator))

    def test_partial_agent_costs_require_the_recorded_gpus_even_without_a_complete_step(self):
        name = "strong-agent-native"

        def partial(report):
            report["trials"][5:] = []
            report.update(state="incomplete", stopped_by="server_exited", wall_seconds=4000.0)

        for gpus in ([], ["another GPU, 580.1"] * 2, None):
            with self.subTest(gpus=gpus):
                self.out = Path(tempfile.mkdtemp(dir=self.out.parent))
                report = agent_report(name, change=lambda made: (partial(made), made["machine"].update(gpus=gpus)))  # noqa: B023 - called at once
                saved = self.run_packet(reports={name: report}, skip=["standard"])
                for result in (saved, self.verdict()):
                    self.assertNotIn(name, result["cost"])
                    self.assertIn("withheld", result["forecast"]["strong"])

        self.out = Path(tempfile.mkdtemp(dir=self.out.parent))
        report = agent_report(name, change=lambda made: (partial(made), made["machine"].update(gpus=[GPU["name"] + ", 590.2"] * 2)))
        self.run_packet(reports={name: report}, skip=["standard"])
        verdict = self.verdict()
        self.assertEqual(verdict["measured"], [])
        self.assertEqual(verdict["forecast"]["strong"]["from_tasks"], 5)
        files = self.archived()
        saved = json.loads(files["packet.json"])
        saved["inventory"]["gpus"][0]["name"] = "another GPU"
        with self.assertRaisesRegex(packet.PacketError, "does not follow"):
            packet.verify(self.sealed({**files, "packet.json": json.dumps(saved).encode()}))

        self.ran.clear()
        with mock.patch.dict(GPU, name="another GPU"):
            refused = self.run_packet(attended=False)
        self.assertEqual(self.ran, ["inventory"])
        self.assertIn("GPU", refused["problem"])
        self.assertEqual(self.archived()[name + "/report.json"], files[name + "/report.json"])
        self.assertEqual(self.verdict()["cost"], verdict["cost"])
        self.ran.clear()
        with mock.patch.dict(GPU, driver_version="590.2"):
            self.run_packet(attended=False)
        self.assertEqual(self.steps_run(), FIRST)
        self.assertIn("hours", self.verdict()["forecast"]["strong"], "the step ran again, whole this time")

    def test_an_agent_context_mismatch_also_withholds_partial_costs(self):
        name = "strong-agent-native"
        devices, added = placed(name)
        record = {"devices": devices, "gpu_memory_added_mb": added}

        def interrupted(report):
            del report["trials"][5:]
            report.update(state="incomplete", stopped_by="server_exited")

        report = agent_report(name, change=interrupted)
        self.assertIsNotNone(packet.finished_tasks(name, record, report, "cuda", SERVER))
        report["reported_server"]["context_tokens_for_the_agent"] = 8192
        self.assertIsNone(packet.finished_tasks(name, record, report, "cuda", SERVER))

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
                (edit("reported_server", "engine", to=None), "own report"),
                (edit("reported_server", "gpu_layers_offloaded", to=42.0), "every layer"),
                (edit("docker", "emulated", to=True), "x86_64"), (edit("traffic", to=None), "missing required parts"), (edit("traffic", "bytes", to=0), "traffic was not counted"),
                (edit("traffic", "unknown", to=True), "traffic was not counted"), (edit("traffic", "pulling", to=True), "traffic was not counted"),
                (edit("traffic", "longest_gap_seconds", to=-1), "traffic was not counted"), (edit("traffic", "bytes", to=20 * 10**9), "more than allowed"),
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
            self.assertEqual(saved["steps"][name]["problem"], "not started: its model is not ready (a download was too slow: model.gguf at 3 Mbit/s; the next run continues it)")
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
        charged = outcome["spent_seconds"] - sum(step["seconds"] for step in outcome["steps"].values())
        self.assertTrue(1800 <= charged < 1830, charged)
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
        # The 34,000 s checkpoint cannot cover the 10,400 s first night plus 25,800 s of attempts.
        checkpoint, archive = self.out / "packet.json", self.out / "packet-b.tar.gz"
        before = checkpoint.read_bytes(), archive.read_bytes()
        with self.assertRaisesRegex(packet.PacketError, "packet time"):
            self.run_packet(second_night=True)
        self.assertEqual(self.ran, [])
        self.assertEqual((checkpoint.read_bytes(), archive.read_bytes()), before)
        # Cover all prior work while keeping exactly 2,000 seconds to finish.
        hours = packet.HOURS + 1
        self.saved(hours=hours, spent_seconds=hours * 3600 - 2000.0)
        outcome = self.run_packet(second_night=True)
        self.assertEqual(self.steps_run(), ["small-ifbench-native", "strong-ifbench-native", "small-agent-native"])
        self.assertIn("not started", outcome["steps"]["small-mmlu-native"]["problem"])

    def test_invalid_resume_budget_cannot_start_preparation_or_block_other_panels(self):
        checkpoint = packet.start_packet(self.out, "cuda", COMMIT, None)
        first_name, second = FIRST[:2]
        folder = self.out / first_name
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({"state": "incomplete", "attempts": [{"wall_seconds": -100}]}))
        (self.out / (second + ".continued")).write_text("-1")
        # Without the folder clock no step has a trustworthy time allowance.
        with self.assertRaisesRegex(packet.PacketError, "packet.json"):
            self.run_packet(attended=False, skip=["strong", "bbeh"])
        self.assertEqual(self.ran, [])
        self.assertFalse((self.out / "packet.json").exists())
        self.assertFalse((self.out / "packet-b.tar.gz").exists())

        # With the clock restored, damaged steps still cannot block other panels.
        (self.out / "packet.json").write_text(json.dumps(checkpoint))
        code, saved = self.command("--skip", "strong", "bbeh")
        self.assertEqual((code, self.ran), (3, []))
        self.assertNotIn("To go on", self.shown)
        for name in (first_name, second):
            self.assertIn("checkpoint", saved["steps"][name]["problem"])
        self.assertEqual(self.verdict()["measured"], [])
        code, saved = self.command()
        self.assertEqual(code, 3)
        self.assertEqual(self.steps_run(), FIRST[2:])
        self.assertEqual(self.verdict()["measured"], FIRST[2:])
        self.assertFalse(saved["passed"])

    def test_preparation_checks_both_deadlines_before_rounding_the_charge(self):
        for left, most, elapsed, expected in ((10, 5, 5, None), (10, 5, 5.01, "step"), (5, 10, 5.01, "packet")):
            with self.subTest(left=left, most=most, elapsed=elapsed):
                state = packet.start_packet(self.out, "cuda", COMMIT, 1)
                state["spent_seconds"] = 3600 - left
                night = packet.Night(self.out, state, (), None)
                with mock.patch.object(packet, "time") as timer, mock.patch.object(night, "save"), \
                        mock.patch.object(packet, "step_clock", return_value=contextlib.nullcontext({"timed_out": False})), \
                        mock.patch.object(first, "heartbeat", return_value=contextlib.nullcontext()), contextlib.redirect_stdout(io.StringIO()):
                    timer.monotonic.side_effect = [100, 100 + elapsed]
                    problem = night.prepare("tools", most, lambda: None)
                if expected:
                    self.assertIn(expected, problem)
                else:
                    self.assertIsNone(problem)
                self.assertEqual(state["spent_seconds"], 3600 - left + 5)

    def test_a_late_return_cannot_be_measured_even_on_resume(self):
        alarm, delayed, before_regrade = FIRST[:3]
        normal_limit = packet.step_seconds

        def step_limit(name, accelerator, used=0):
            # The stand-in takes 900s. Simulate the alarm arriving too late to interrupt it.
            return 899 if name == delayed else normal_limit(name, accelerator, used)

        def during(name, clock):
            if name == alarm:
                clock["timed_out"] = True  # The lane finished its report during shutdown.
            if name == before_regrade:
                folder = self.out / name
                folder.mkdir()
                (folder / "run.json").write_text(json.dumps({"state": "complete"}))
                (folder / "report.json").write_text(json.dumps(text_report(name)))
                clock["timed_out"] = True
                raise first.StageTimeout("")

        with mock.patch.object(packet, "step_seconds", step_limit):
            code, saved = self.command(during=during)
        self.assertEqual(code, 3)
        self.assertGreaterEqual(saved["spent_seconds"], 1800)
        self.assertEqual(self.steps_run()[3:], FIRST[3:], "unrelated steps still get their own time")
        verdict = self.verdict()
        for name in (alarm, delayed, before_regrade):
            self.assertIn("time limit", saved["steps"][name]["problem"])
            self.assertNotIn(name, verdict["measured"])
            self.assertNotIn(name, verdict["cost"])
        self.assertFalse(verdict["passed"])
        self.assertNotIn("To go on", self.shown)
        code, resumed = self.command()
        self.assertEqual((code, self.ran), (3, []))
        self.assertEqual(resumed["steps"], saved["steps"])
        self.assertEqual(self.verdict()["measured"], verdict["measured"])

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
        normal_limit = packet.step_seconds
        with mock.patch.object(packet, "step_seconds", side_effect=lambda step, acc, used=0: 1 if step == name else normal_limit(step, acc, used)):
            found = self.run_packet(during=slow)
        self.assertEqual((outcome, found["steps"][name]["problem"]), ([True], "the step used its whole limit of 0 minutes"))
        self.assertEqual(self.ran[-1], "strong-agent-native", "the next steps still run")
        self.assertEqual(signal.getsignal(signal.SIGALRM), signal.SIG_DFL)

    def test_a_step_stopped_for_its_traffic_keeps_its_finished_tasks_and_fails_none(self):
        name = "strong-agent-native"

        def stopped(report):
            report["trials"][4:] = []
            report.update(state="incomplete", stopped_by="traffic_limit", wall_seconds=3000.0, traffic=traffic_record(name, "cuda", moved=18_600_000_000))
        outcome = self.run_packet(reports={name: agent_report(name, change=stopped)})
        self.assertTrue(outcome["steps"][name]["problem"].startswith("the run is incomplete (traffic_limit); 4 of 12 tasks have a grade"))
        row = self.verdict()["cost"][name]
        self.assertEqual((row["tasks"], row["cut_off_after"], row["traffic_gb"], row["passed"]), (4, "4 of 12 tasks", 18.6, None))
        self.assertFalse(packet.may_continue(agent_report(name, change=stopped)), "a limit is never continued by itself")

    def test_unknown_traffic_never_supports_a_partial_forecast(self):
        name = "strong-agent-native"

        def stopped(report):
            report["trials"][4:] = []
            report.update(state="incomplete", stopped_by="traffic_cannot_be_counted", wall_seconds=3000.0)
        result = self.run_packet(reports={name: agent_report(name, change=stopped)})
        self.assertFalse(result["passed"])
        self.assertNotIn(name, self.verdict()["cost"])
        self.assertIn("withheld", self.verdict()["forecast"]["strong"])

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
        files = self.archived()
        saved = json.loads(files["packet.json"])
        saved["spent_seconds"] -= saved["steps"][name]["seconds"]
        saved["steps"][name]["seconds"] = 0
        with self.assertRaisesRegex(packet.PacketError, "time"):
            packet.verify(self.sealed({**files, "packet.json": json.dumps(saved).encode()}))
        self.assertTrue(0 < forecast["hours"]["low"] < forecast["hours"]["expected"] < forecast["hours"]["high"])
        for change, place in ((edit("trials", 1, "server_output_tokens", to=0), None), (edit("identity", "tasks_sha256", to="x"), None), (lambda report: None, ({"CPU": 35000.0}, {}))):
            with self.subTest(place=place):  # a part has to meet every rule a whole step has to meet
                weak = agent_report(name, change=lambda report: (five(report), change(report)))  # noqa: B023
                # Each independent case needs a fresh folder. Resetting only packet.json
                # would discard work still recorded in the preceding case's archive.
                self.out = Path(tempfile.mkdtemp(dir=self.out.parent))
                self.run_packet(reports={name: weak}, places={name: place} if place else None)
                self.assertEqual((self.verdict()["forecast"]["strong"], name in self.verdict()["cost"]), ({"withheld": name + " was not measured"}, False))

    def test_a_partial_forecast_counts_retries_and_checks_the_ungraded_attempt(self):
        name = "strong-agent-native"
        first = dict(agent_report(name)["trials"][0], **UNANSWERED, agent_seconds=100.0)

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
        self.assertEqual(cost["output_tokens_per_task"]["total"], 30000)
        self.assertEqual(cost["seconds_per_task"]["total"], 1880.0)
        ungraded = report["trials"][-1]  # the sixth try has no grade, but its spend is known and charged once
        self.assertEqual(projected["output_tokens"]["expected"], 180000 + ungraded["server_output_tokens"])
        extra = ungraded["setup_seconds"] + ungraded["agent_seconds"] + ungraded["test_seconds"]
        self.assertEqual(projected["hours"]["expected"], round((1880 * 6 + extra) / 3600, 2))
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

    def test_an_invalid_checkpoint_cannot_refund_time_on_resume(self):
        self.run_packet()
        for spent, running in ((-1, None), (False, None), (2000, -400), (2000, True)):
            self.saved(spent_seconds=spent, running=None if running is None else {"name": FIRST[0], "seconds": running})
            self.ran.clear()
            with self.subTest(spent=spent, running=running), self.assertRaisesRegex(packet.PacketError, "packet time"):
                self.run_packet()
            self.assertEqual(self.ran, [])

    def test_lost_packet_clock_cannot_restart_a_step_even_before_the_first_archive(self):
        root = self.out
        for relative in (FIRST[0] + "/report.json", FIRST[1] + "/rescore.json", "small-agent-native/run.json",
                         "strong-agent-native.gpu.json", "strong-mmlu-native.continued", FIRST[0] + ".unfinished-1/run.json"):
            with self.subTest(relative=relative):
                self.out = root / relative.replace("/", "-")
                path = self.out / relative
                path.parent.mkdir(parents=True)
                path.write_text("1")
                with self.assertRaisesRegex(packet.PacketError, "packet.json"):
                    self.run_packet(attended=False)
                self.assertEqual(self.ran, [])
                self.assertEqual(path.read_text(), "1")
                self.assertFalse((self.out / "packet.json").exists())
                self.assertFalse((self.out / "packet-b.tar.gz").exists())

    def test_resume_checks_measured_files_before_another_night(self):
        saved = self.run_packet(attended=False)
        checkpoint = self.out / "packet.json"
        archive = self.out / "packet-b.tar.gz"
        name = FIRST[0]
        for filename in ("report.json", "rescore.json"):
            path = self.out / name / filename
            original = path.read_bytes()
            # Even an edit that leaves the elapsed time intact breaks the recorded digest.
            path.write_bytes(original + b" ")
            before = checkpoint.read_bytes(), archive.read_bytes()
            self.ran.clear()
            with self.subTest(filename=filename):
                with self.assertRaisesRegex(packet.PacketError, "differs"):
                    self.run_packet(attended=False, second_night=True)
                self.assertEqual(self.ran, [])
                self.assertEqual((checkpoint.read_bytes(), archive.read_bytes()), before)
            path.write_bytes(original)

        prior_archive = archive.read_bytes()
        checkpoint.unlink()
        with self.assertRaisesRegex(packet.PacketError, "packet.json"):
            self.run_packet(attended=False, second_night=True)
        self.assertFalse(checkpoint.exists())
        self.assertEqual(self.ran, [])
        self.assertEqual(archive.read_bytes(), prior_archive)
        checkpoint.write_text(json.dumps(saved))
        self.assertTrue(self.run_packet(attended=False, second_night=True)["passed"])
        self.assertTrue(self.verdict()["passed"])

    def test_restoring_older_transfer_counters_cannot_undo_a_completed_download(self):
        assets = self.out / "assets"
        assets.mkdir(parents=True)
        model = packet.model_for("small", "cuda")["file"]
        counter = assets / (model + ".received")
        other = assets / "unrelated.received"
        counter.write_text("700")
        other.write_text("300")
        self.run_packet(attended=False)
        checkpoint = self.out / "packet.json"
        earlier = checkpoint.read_bytes()
        counter.write_text("800")
        self.assertTrue(self.run_packet(attended=False)["passed"])
        archive = self.out / "packet-b.tar.gz"
        original = archive.read_bytes()
        counter.write_text("700")
        checkpoint.write_bytes(earlier)
        self.ran.clear()
        for total in (300, 400):
            other.write_text(str(total))
            with self.subTest(other=total), self.assertRaisesRegex(packet.PacketError, "transfer"):
                self.run_packet(attended=False)
            self.assertEqual(self.ran, [])
            self.assertEqual(archive.read_bytes(), original)

    def test_resume_cannot_lose_paid_transfers_or_offset_them_against_other_counters(self):
        assets = self.out / "assets"
        assets.mkdir(parents=True)
        files, tools = assets / "model.gguf.received", assets / packet.TOOLS_COUNTER
        files.write_text("700")
        tools.write_text("300")
        first = self.run_packet(attended=False)
        self.assertEqual(first["received_bytes"], {"files": 700, "tools": 300})
        for left, right in ((None, 1000), (699, 301), (701, 299), (1000, None), (10**12, 300), (700, 10**12), (1000, -1)):
            for path, value in ((files, left), (tools, right)):
                if value is None:
                    path.unlink()
                else:
                    path.write_text(str(value))
            self.saved(**first)
            self.ran.clear()
            with self.subTest(files=left, tools=right):
                with self.assertRaisesRegex(packet.PacketError, "transfer"):
                    self.run_packet(attended=False, second_night=True)
                self.assertEqual(self.ran, [])
                self.assertEqual(self.saved(), first)
        # A kill can leave a reservation ahead of the last checkpoint.
        tools.write_text("300")
        again = self.run_packet(attended=False, second_night=True)
        self.assertEqual(again["received_bytes"], {"files": 1000, "tools": 300})
        self.assertTrue(self.verdict()["passed"])

    def test_one_pinned_download_cannot_replace_anothers_reservation(self):
        for accelerator in ("cpu", "cuda"):
            folder = self.out / accelerator
            assets = folder / "assets"
            assets.mkdir(parents=True)
            model = packet.model_for("small", accelerator)["file"]
            runtime = packet.runtime_for(accelerator)["runtime_id"] + ".tar.gz"
            paths = [assets / (name + ".received") for name in (model, runtime)]
            for path, count in zip(paths, (700, 300)):
                path.write_text(str(count))
            first = packet.start_packet(folder, accelerator, COMMIT, None)
            saved = folder / "packet.json"
            saved.write_text(json.dumps(first))
            for left, right in ((None, 1000), (699, 301), (701, 299), (1000, None)):
                for path, count in zip(paths, (left, right)):
                    if count is None:
                        path.unlink()
                    else:
                        path.write_text(str(count))
                with self.subTest(accelerator=accelerator, model=left, runtime=right):
                    with self.assertRaisesRegex(packet.PacketError, "transfer"):
                        packet.start_packet(folder, accelerator, COMMIT, None)
                    self.assertEqual(json.loads(saved.read_text()), first)
            paths[1].write_text("400")
            resumed = packet.start_packet(folder, accelerator, COMMIT, None)
            self.assertEqual(resumed["received_bytes"]["files"], 1400)

    def test_pinned_traffic_survives_publication_and_old_aggregate_packets(self):
        assets = self.out / "assets"
        model = packet.model_for("small", "cuda")["file"]

        def downloaded(_setup):
            assets.mkdir(exist_ok=True)
            (assets / (model + ".received")).write_text("700")
            (assets / "unrelated.received").write_text("300")

        saved = self.run_packet(attended=False, fetched=downloaded)
        files = self.archived()
        pinned = saved["pinned_file_bytes"]
        self.assertEqual(pinned[model], 700)
        self.assertNotIn("unrelated", pinned)
        self.assertEqual(saved["received_bytes"]["files"], 1000)
        self.assertTrue(self.verdict()["passed"])
        self.ran.clear()
        invalid = [{**pinned, model: n} for n in (-1, True, 700.0, 1001)]
        for bad in (None, {}, {**pinned, "other": 0}, *invalid):
            with self.subTest(bad=bad):
                edited = self.saved(pinned_file_bytes=bad)
                archive = self.sealed({**files, "packet.json": json.dumps(edited).encode()})
                with self.assertRaisesRegex(packet.PacketError, "transfer"):
                    packet.verify(archive)
                with self.assertRaisesRegex(packet.PacketError, "transfer"):
                    self.run_packet(attended=False)
                self.assertEqual(self.ran, [])

        # A runtime can exceed its own limit and still fit within the total for all files.
        runtime = packet.runtime_for("cuda")
        excess = int(runtime["archive"]["size_bytes"] * packet.LIMITS["received_per_file"]) + 1
        counts = {**pinned, runtime["runtime_id"] + ".tar.gz": excess}
        edited = self.saved(received_bytes={"files": sum(counts.values()), "tools": 0}, pinned_file_bytes=counts)
        with self.assertRaisesRegex(packet.PacketError, "pinned file transfer"):
            packet.verify(self.sealed({**files, "packet.json": json.dumps(edited).encode()}))

        saved.pop("pinned_file_bytes")
        old = json.dumps(saved)
        self.assertTrue(packet.verify(self.sealed({**files, "packet.json": old.encode()}))["passed"])
        (self.out / "packet.json").write_text(old)
        self.assertEqual(self.run_packet(attended=False)["pinned_file_bytes"], pinned)
        self.assertEqual(self.ran, [])

    def test_one_bad_counter_cannot_be_hidden_in_a_positive_total(self):
        assets = self.out / "assets"
        assets.mkdir(parents=True)
        (assets / "first.received").write_text("700")
        for value in ("-1", "false", "1.0", "damaged"):
            (assets / "second.received").write_text(value)
            with self.subTest(value=value), self.assertRaisesRegex(packet.PacketError, "transfer counter"):
                packet.received_bytes(self.out)

    def test_existing_counters_are_checked_even_before_the_first_checkpoint(self):
        assets = self.out / "assets"
        assets.mkdir(parents=True)
        files = int(packet.needed_bytes("cuda", packet.STEPS)[0] * packet.LIMITS["received_per_file"])
        tools = packet.LIMITS["tools_traffic_gb"] * 10**9
        for transferred, installed in ((files + 1, tools), (files, tools + 1), (files, tools)):
            (assets / "runtime.received").write_text(str(transferred))
            (assets / packet.TOOLS_COUNTER).write_text(str(installed))
            if (transferred, installed) == (files, tools):
                self.assertTrue(self.run_packet(attended=False)["passed"])
                self.assertTrue(self.verdict()["passed"])
            else:
                with self.assertRaisesRegex(packet.PacketError, "transfer limit"):
                    self.run_packet(attended=False)
                self.assertEqual(self.ran, [])
                self.assertFalse((self.out / "packet.json").exists())

    def test_each_pinned_file_has_its_own_limit_before_work_starts(self):
        for accelerator in ("cpu", "cuda"):
            runtime = packet.runtime_for(accelerator)
            pins = {runtime["runtime_id"] + ".tar.gz": runtime["archive"]["size_bytes"]}
            for setup in ("small", "strong"):
                model = packet.model_for(setup, accelerator)
                pins[model["file"]] = model["size_bytes"]
            for name, size in pins.items():
                with self.subTest(accelerator=accelerator, name=name):
                    folder = self.out / accelerator / name
                    assets = folder / "assets"
                    assets.mkdir(parents=True)
                    counter = assets / (name + ".received")
                    limit = int(size * packet.LIMITS["received_per_file"])
                    counter.write_text(str(limit + 1))
                    with self.assertRaisesRegex(packet.PacketError, "transfer counter"):
                        packet.start_packet(folder, accelerator, COMMIT, None)
                    counter.write_text(str(limit))
                    result = packet.start_packet(folder, accelerator, COMMIT, None)
                    self.assertEqual(result["received_bytes"]["files"], limit)

    def test_over_budget_transfers_stop_the_packet_and_leave_a_checkable_archive(self):
        def overrun(_setup):
            assets = self.out / "assets"
            assets.mkdir(exist_ok=True)
            (assets / "runtime.received").write_text(str(10**12))
            raise packet.PacketError("a download was too slow")

        outcome = self.run_packet(attended=False, fetched=overrun)
        self.assertEqual(self.ran, ["inventory", "tools", "small-model"])
        self.assertFalse(outcome["passed"])
        verdict = self.verdict()
        self.assertFalse(verdict["passed"])
        self.assertIn("a download was too slow", verdict["problems"][FIRST[0]])
        self.assertIn("more was downloaded", verdict["problems"]["traffic"])

    def test_transfer_counts_must_be_whole_bytes_in_the_checkpoint_and_archive(self):
        self.run_packet(attended=False)
        files = self.archived()
        self.ran.clear()
        for kind in ("files", "tools"):
            for count in (-1, False, 1.0, 0.5):
                totals = {"files": 0, "tools": 0, kind: count}
                summary = self.saved(received_bytes=totals)
                archive = self.sealed({**files, "packet.json": json.dumps(summary).encode()})
                with self.subTest(kind=kind, count=count, source="archive"), self.assertRaisesRegex(packet.PacketError, "transfer"):
                    packet.verify(archive)
                with self.subTest(kind=kind, count=count, source="resume"), self.assertRaisesRegex(packet.PacketError, "transfer"):
                    self.run_packet(attended=False, second_night=True)
        self.assertEqual(self.ran, [])

    def test_a_lane_outlasting_the_packet_clock_stops_the_live_run(self):
        name = "small-ifbench-standard"
        report = text_report(name, change=edit("attempts", 0, "wall_seconds", to=904.0))
        outcome = self.run_packet(reports={name: report})
        self.assertFalse(outcome["passed"])
        self.assertEqual(self.steps_run(), [name])
        self.assertIn("packet time", outcome["problem"])
        self.assertEqual(outcome["cost"], {})
        self.assertIn("withheld", outcome["forecast"])

    def test_a_partial_cost_report_must_still_have_a_valid_clock_and_inventory_on_retry(self):
        name = "strong-agent-native"

        def partial(report):
            report["trials"][5:] = []
            report.update(state="incomplete", stopped_by="server_exited", wall_seconds=4000.0)

        first = self.run_packet(reports={name: agent_report(name, change=partial)}, skip=["standard"])
        self.assertIn(name, first["cost"])
        checkpoint, archive = self.out / "packet.json", self.out / "packet-b.tar.gz"
        original = checkpoint.read_bytes(), archive.read_bytes()
        report = self.out / name / "report.json"
        saved = report.read_bytes()
        wrong = json.loads(saved)
        wrong["machine"]["gpus"] = ["another GPU, 580.1"] * 2
        self.ran.clear()
        for data in (b"{", b"[1]", b'{"missing":true}', json.dumps(wrong).encode()):
            with self.subTest(data=data[:20]):
                report.write_bytes(data)
                with self.assertRaises(packet.PacketError):
                    self.run_packet()
                self.assertEqual(self.ran, [])
                self.assertEqual(report.read_bytes(), data)
                self.assertEqual((checkpoint.read_bytes(), archive.read_bytes()), original)
        report.write_bytes(saved)
        self.assertTrue(self.run_packet()["passed"])
        self.assertTrue(self.verdict()["passed"])

    def test_a_failed_step_receipt_cannot_cover_a_newer_unpaid_report(self):
        name = "strong-bbeh-standard"
        broken = text_report(name, change=edit("attempts", 0, "outcome", to="wall_time_limit"))
        broken["state"] = "incomplete"
        initial = self.run_packet(reports={name: broken}, attended=False)
        self.assertTrue(initial["steps"][name]["problem"])
        self.assertNotIn(name, initial["cost"])
        checkpoint, archive = self.out / "packet.json", self.out / "packet-b.tar.gz"
        original = checkpoint.read_bytes(), archive.read_bytes()
        newer = text_report(name)
        newer["attempts"].insert(0, broken["attempts"][0])
        self.leave(name, "cuda", newer)
        report = self.out / name / "report.json"
        replacement = report.read_bytes()
        self.ran.clear()
        for data in (replacement, b"{", b"null", b"{}", b'{"attempts":[]}', b'{"attempts":{}}'):
            with self.subTest(data=data[:12]):
                report.write_bytes(data)
                with self.assertRaisesRegex(packet.PacketError, "packet time"):
                    self.run_packet(attended=False)
                self.assertEqual(self.ran, [])
                self.assertEqual((checkpoint.read_bytes(), archive.read_bytes()), original)
                self.assertEqual(report.read_bytes(), data)

        # 900 s already charged, plus 800 s covers both 850 s attempts.
        report.write_bytes(replacement)
        self.saved(spent_seconds=initial["spent_seconds"] + 800)
        self.assertTrue(self.run_packet(attended=False)["passed"])
        self.assertEqual(self.steps_run(), [name])
        self.assertTrue(self.verdict()["passed"])

    def test_partial_lane_clocks_survive_an_older_packet_and_a_changed_running_marker(self):
        first = self.run_packet(attended=False)
        archive = self.out / "packet-b.tar.gz"
        original = archive.read_bytes()
        panel, agent = "small-ifbench-native", "small-agent-native"
        for name, state in ((panel, {"state": "incomplete", "attempts": [{"wall_seconds": 100}, {"wall_seconds": 200}]}),
                            (agent, {"complete": False, "attempts": 1, "wall_seconds": 300})):
            (self.out / name).mkdir()
            (self.out / name / "run.json").write_text(json.dumps(state))
        self.ran.clear()
        for running in (None, {"name": "inventory", "seconds": 0.0}):
            # Both lanes need time. A different heartbeat cannot make one free.
            self.saved(spent_seconds=first["spent_seconds"] + 300, running=running)
            checkpoint = self.out / "packet.json"
            saved = checkpoint.read_bytes()
            with self.subTest(running=running):
                with self.assertRaisesRegex(packet.PacketError, "packet time"):
                    self.run_packet(second_night=True)
                self.assertEqual(self.ran, [])
                self.assertEqual(checkpoint.read_bytes(), saved)
                self.assertEqual(archive.read_bytes(), original)

        self.saved(spent_seconds=first["spent_seconds"] + 600, running=None)
        self.assertTrue(self.run_packet(second_night=True)["passed"])
        self.assertTrue(self.verdict()["passed"])

    def test_interrupted_work_must_fit_the_packet_clock_before_another_step(self):
        def killed(name, _clock):
            report = report_for(name, "cuda")
            self.leave(name, "cuda", report)
            raise SystemExit

        with self.assertRaises(SystemExit):
            self.run_packet(during=killed)
        first = self.saved()
        name = first["running"]["name"]
        report = json.loads((self.out / name / "report.json").read_text())
        self.ran.clear()
        for source in ("report.json", "run.json"):
            if source == "run.json":
                (self.out / name / "report.json").unlink()
                (self.out / name / source).write_text(json.dumps({"state": "incomplete", "attempts": report["attempts"]}))
            self.saved(**first)
            with self.subTest(source=source), self.assertRaisesRegex(packet.PacketError, "packet time"):
                self.run_packet()
            self.assertEqual(self.ran, [])
        self.saved(running={"name": name, "seconds": 850.0})
        self.assertTrue(self.run_packet()["passed"])
        self.assertTrue(self.verdict()["passed"])

    def test_resume_does_not_bypass_the_cli_hour_limit(self):
        self.run_packet()
        self.ran.clear()
        for limit in (True, 0, 10.5, packet.MOST_HOURS + 1):
            self.saved(hours=limit)
            with self.subTest(limit=limit), self.assertRaisesRegex(packet.PacketError, "whole hours"):
                self.run_packet(second_night=True)
            self.assertEqual(self.ran, [])

    def test_earlier_packet_must_cover_work_already_saved_on_the_second_night(self):
        self.run_packet(attended=False)
        checkpoint = self.out / "packet.json"
        first = checkpoint.read_bytes()
        self.assertTrue(self.run_packet(attended=False, second_night=True)["passed"])
        latest = checkpoint.read_bytes()
        archive = self.out / "packet-b.tar.gz"
        original = archive.read_bytes()
        self.ran.clear()

        # Restoring one older file must not rewind time or overwrite a later
        # archive. Neither retaining only the clock nor only the steps suffices.
        old, new = json.loads(first), json.loads(latest)
        clock_only = json.dumps({**old, "spent_seconds": new["spent_seconds"]}).encode()
        steps_only = json.dumps({**new, "spent_seconds": old["spent_seconds"]}).encode()
        for restored, extend in ((first, False), (first, True), (clock_only, True), (steps_only, True)):
            checkpoint.write_bytes(restored)
            with self.subTest(second_night=extend, seconds=json.loads(restored)["spent_seconds"]):
                with self.assertRaisesRegex(packet.PacketError, "archive"):
                    self.run_packet(attended=False, second_night=extend)
                self.assertEqual(self.ran, [])
                self.assertEqual(checkpoint.read_bytes(), restored)
                self.assertEqual(archive.read_bytes(), original)

        # Even if no archive survived, the second-night reports remain.
        archive.unlink()
        for restored in (first, json.dumps({**old, "steps": {}, "cost": {}}).encode()):
            checkpoint.write_bytes(restored)
            with self.assertRaisesRegex(packet.PacketError, "packet time"):
                self.run_packet(attended=False, second_night=True)
            self.assertEqual(self.ran, [])
            self.assertEqual(checkpoint.read_bytes(), restored)
            self.assertFalse(archive.exists())

        checkpoint.write_bytes(latest)
        self.assertTrue(self.run_packet(attended=False)["passed"])
        self.assertEqual(self.ran, [])
        self.assertTrue(self.verdict()["passed"])

    def test_resume_checks_elapsed_work_before_starting_the_next_night(self):
        first = self.run_packet()
        self.ran.clear()
        for zero_steps in (False, True):
            if zero_steps:
                for record in first["steps"].values():
                    record["seconds"] = 0
            self.saved(steps=first["steps"], spent_seconds=0)
            with self.subTest(zero_steps=zero_steps), self.assertRaises(packet.PacketError):
                self.run_packet(second_night=True)
            self.assertEqual(self.ran, [])

    def test_the_packet_clock_covers_its_measured_work_even_after_a_kill(self):
        self.run_packet()
        files = self.archived()

        def verdict(value, spent):
            saved = json.loads(files["packet.json"])
            for record in saved["steps"].values():
                record["seconds"] = value
            saved["spent_seconds"] = spent
            return packet.verify(self.sealed({**files, "packet.json": json.dumps(saved).encode()}))

        # Killed work is charged to the packet before its step record is saved.
        self.assertTrue(verdict(0, 30000)["passed"])
        for step, total in ((0, 0), (1, 20), (-1, 30000), (True, 30000), (0, True), (-100, -100)):
            with self.subTest(step=step, total=total), self.assertRaises(packet.PacketError):
                verdict(step, total)

    def test_incomplete_or_mistyped_status_records_cannot_resume_or_verify(self):
        self.run_packet(attended=False)
        checkpoint = self.out / "packet.json"
        archive = self.out / "packet-b.tar.gz"
        original, saved, files = checkpoint.read_bytes(), archive.read_bytes(), self.archived()
        self.ran.clear()
        for step, key, value in (
                (False, "spent_seconds", None), (False, "inventory", None), (False, "server_sha256", None),
                (False, "cost", None), (False, "cost", []), (False, "problem", None), (False, "problem", False),
                (True, "seconds", None), (True, "problem", None), (True, "skipped", None),
                (True, "problem", False), (True, "problem", []), (True, "skipped", False), (True, "skipped", "")):
            with self.subTest(step=step, key=key, value=value):
                edited = json.loads(original)
                record = edited["steps"][FIRST[0]] if step else edited
                if value is None:
                    del record[key]
                else:
                    record[key] = value
                data = json.dumps(edited).encode()
                checkpoint.write_bytes(data)
                with self.assertRaises(packet.PacketError):
                    self.run_packet(attended=False, second_night=True)
                self.assertEqual(self.ran, [])
                self.assertEqual(checkpoint.read_bytes(), data)
                self.assertEqual(archive.read_bytes(), saved)
                with self.assertRaises(packet.PacketError):
                    packet.verify(self.sealed({**files, "packet.json": data}))
        checkpoint.write_bytes(original)
        self.assertTrue(self.run_packet(attended=False)["passed"])
        self.assertEqual(self.ran, [])

    def test_invalid_running_markers_cannot_start_more_work_or_pass_verification(self):
        saved = self.run_packet(attended=False)
        checkpoint = self.out / "packet.json"
        archive = self.out / "packet-b.tar.gz"
        original, files = archive.read_bytes(), self.archived()
        self.ran.clear()
        for marker in (False, {}, [], {"name": "tools"}, {"seconds": 10}, {"name": "unknown", "seconds": 10},
                       {"name": [], "seconds": 10}, {"name": "inventory", "seconds": 999999}, None):
            with self.subTest(marker=marker):
                edited = {**saved, "running": marker}
                if marker is None:
                    del edited["running"]
                data = json.dumps(edited).encode()
                checkpoint.write_bytes(data)
                with self.assertRaises(packet.PacketError):
                    self.run_packet(attended=False, second_night=True)
                self.assertEqual(self.ran, [])
                self.assertEqual(checkpoint.read_bytes(), data)
                self.assertEqual(archive.read_bytes(), original)
                with self.assertRaises(packet.PacketError):
                    packet.verify(self.sealed({**files, "packet.json": data}))

    def test_a_live_heartbeat_is_charged_on_resume_but_never_a_finished_archive(self):
        saved = self.run_packet(attended=False)
        files = self.archived()
        for name in ("inventory", "tools", "small-model", "strong-model", packet.SECOND_NIGHT[0]):
            with self.subTest(name=name):
                state = self.saved(running={"name": name, "seconds": 30}, second_night=True)
                resumed = packet.start_packet(self.out, "cuda", COMMIT, None)
                self.assertIsNone(resumed["running"])
                self.assertEqual(resumed["spent_seconds"], saved["spent_seconds"] + 30 + first.HEARTBEAT)
                with self.assertRaises(packet.PacketError):
                    packet.verify(self.sealed({**files, "packet.json": json.dumps(state).encode()}))

    def test_text_only_rebuild_requires_an_inventory_for_the_measured_steps(self):
        saved = self.run_packet(attended=False)
        checkpoint = self.out / "packet.json"
        archive = self.out / "packet-b.tar.gz"
        original, files = archive.read_bytes(), self.archived()
        self.ran.clear()
        invalid = [None, {"accelerator": "cpu", "gpus": [GPU, GPU]}]
        for cards in ([GPU], [GPU, {}], [GPU, {"name": " "}], [GPU, {"name": 1}], [GPU, None]):
            invalid.append({"accelerator": "cuda", "gpus": cards})
        for inventory in invalid:
            with self.subTest(inventory=inventory):
                data = json.dumps({**saved, "inventory": inventory}).encode()
                checkpoint.write_bytes(data)
                with self.assertRaises(packet.PacketError):
                    self.run_packet(attended=False)
                self.assertEqual(self.ran, [])
                self.assertEqual(checkpoint.read_bytes(), data)
                self.assertEqual(archive.read_bytes(), original)
                with self.assertRaises(packet.PacketError):
                    packet.verify(self.sealed({**files, "packet.json": data}))

    def test_a_checkpoint_cannot_relabel_the_gpus_in_an_existing_text_archive(self):
        first = self.run_packet(attended=False)
        archive = self.out / "packet-b.tar.gz"
        original = archive.read_bytes()
        self.ran.clear()
        self.saved(inventory={**first["inventory"], "gpus": [GPU, {**GPU, "name": "other GPU"}]})
        with self.assertRaisesRegex(packet.PacketError, "GPU"):
            self.run_packet(attended=False)
        self.assertEqual(self.ran, [])
        self.assertEqual(archive.read_bytes(), original)

        self.saved(inventory={**first["inventory"], "gpus": [GPU, {**GPU, "driver_version": "581.1"}]})
        self.assertTrue(self.run_packet(attended=False)["passed"])
        self.assertEqual(self.ran, [])
        self.assertTrue(self.verdict()["passed"])

    def test_a_kill_after_a_second_night_report_keeps_the_retry_archive_verifiable(self):
        name = packet.SECOND_NIGHT[0]
        initial = self.run_packet(attended=False)
        self.assertEqual(initial["steps"][name]["skipped"], packet.LATER)

        def killed(step, _clock):
            self.assertEqual(step, name)
            report = report_for(step)
            self.leave(step, "cuda", report)
            (self.out / step / "run.json").write_text(json.dumps({"state": "complete", "attempts": report["attempts"]}))
            self.saved(running={"name": step, "seconds": 850.0})
            raise SystemExit

        with self.assertRaises(SystemExit):
            self.run_packet(attended=False, second_night=True, during=killed)
        files = {name + "/" + file: (self.out / name / file).read_bytes() for file in ("report.json", "rescore.json")}
        for stage in ("inventory", "tools"):
            self.ran.clear()
            stopped = self.run_packet(attended=False, force_failure=stage)
            self.assertEqual(self.steps_run(), [])
            self.assertIn(stage, stopped["problem"])
            self.assertAlmostEqual(stopped["spent_seconds"] - initial["spent_seconds"], 850.0 + first.HEARTBEAT, delta=1.0)
            verdict = self.verdict()
            self.assertFalse(verdict["passed"])
            self.assertIn("interrupted", verdict["problems"][name])
            self.assertNotIn(name, verdict["cost"])
            self.assertNotIn(name, verdict["measured"])
            self.assertGreaterEqual(stopped["steps"][name]["seconds"], 850.0)
            archived = self.archived()
            self.assertEqual({path: archived[path] for path in files}, files)
        self.assertTrue(self.run_packet(attended=False)["passed"])
        self.assertTrue(self.verdict()["passed"])

    def test_first_lane_checkpoint_pins_the_gpus_before_the_packet_records_a_step(self):
        root, name = self.out, FIRST[0]

        def stop_after_checkpoint(step, _clock):
            self.assertEqual(step, name)
            report = report_for(name)
            if complete:
                self.leave(name, "cuda", report)
            else:
                (self.out / name).mkdir()
            state = {"state": "complete" if complete else "incomplete", "attempts": report["attempts"]}
            (self.out / name / "run.json").write_text(json.dumps(state))
            self.saved(running={"name": name, "seconds": 850.0})
            raise SystemExit

        for complete in (False, True):
            with self.subTest(complete=complete):
                self.out = root / str(complete)
                with self.assertRaises(SystemExit):
                    self.run_packet(attended=False, during=stop_after_checkpoint)
                original = self.saved()
                self.assertEqual(original["steps"], {})
                files = {path: path.read_bytes() for path in (self.out / name).glob("*.json")}
                for skip in ([], [name]):  # Leaving out one panel must not relabel it for a later retry.
                    self.ran.clear()
                    with mock.patch.dict(GPU, name="other GPU"):
                        refused = self.run_packet(attended=False, skip=skip)
                    self.assertEqual(self.ran, ["inventory"])
                    self.assertIn("GPU", refused["problem"])
                    self.assertEqual(refused["inventory"], original["inventory"])
                    self.assertEqual({path: path.read_bytes() for path in files}, files)
                    self.assertFalse(self.verdict()["passed"])
                with mock.patch.dict(GPU, driver_version="581.1"):
                    self.assertTrue(self.run_packet(attended=False)["passed"])
                self.assertTrue(self.verdict()["passed"])

    def test_unattended_text_measurements_keep_their_original_gpus(self):
        refused = self.run_packet(attended=False, force_failure="inventory")
        self.assertFalse(refused["passed"])
        first = self.run_packet(attended=False)
        self.assertTrue(first["passed"])
        reports = {name: data for name, data in self.archived().items() if name.endswith("/report.json")}
        self.assertEqual(len(reports), 7)
        self.ran.clear()
        with mock.patch.dict(GPU, name="other GPU"):
            refused = self.run_packet(attended=False, second_night=True)
        self.assertEqual(self.ran, ["inventory"])
        self.assertFalse(refused["passed"])
        self.assertIn("GPU", refused["problem"])
        self.assertEqual(refused["inventory"], first["inventory"])
        self.assertEqual({name: data for name, data in self.archived().items() if name.endswith("/report.json")}, reports)
        self.assertFalse(self.verdict()["passed"])
        self.ran.clear()
        with mock.patch.dict(GPU, driver_version="581.1"):
            self.assertTrue(self.run_packet(attended=False)["passed"])
        self.assertEqual(self.steps_run(), list(packet.SECOND_NIGHT))
        self.assertTrue(self.verdict()["passed"])

    def test_new_inventory_must_still_describe_agents_measured_on_the_first_night(self):
        self.assertTrue(self.run_packet(attended=True)["passed"])
        self.ran.clear()
        with mock.patch.dict(GPU, name="other GPU"):
            refused = self.run_packet(attended=False, second_night=True)
        self.assertEqual(self.ran, ["inventory"])
        self.assertFalse(refused["passed"])
        self.assertIn("GPU", refused["problem"])
        self.assertEqual(refused["inventory"]["gpus"], [GPU, GPU])
        verdict = self.verdict()
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["measured"], FIRST)

        self.ran.clear()
        with mock.patch.dict(GPU, driver_version="581.1"):
            recovered = self.run_packet(attended=False)
            self.assertEqual(recovered["inventory"]["gpus"][0]["driver_version"], "581.1")
        self.assertEqual(self.steps_run(), list(packet.SECOND_NIGHT))
        self.assertTrue(recovered["passed"])
        self.assertTrue(self.verdict()["passed"])

    def test_adjacent_libraries_cannot_change_between_nights_even_with_the_same_binary(self):
        first = self.run_packet(attended=False)
        self.assertTrue(first["passed"])
        # Older checkpoints had the digest in the reports alone.
        first.pop("server_libraries_sha256", None)
        (self.out / "packet.json").write_text(json.dumps(first))
        library = self.out / "runtime" / "libggml.so.0"
        library.parent.mkdir()
        library.write_bytes(b"different libraries")
        self.ran.clear()
        stopped = self.run_packet(attended=False, second_night=True)
        self.assertEqual(self.ran, ["inventory", "tools"])
        self.assertIn("libraries", stopped["problem"])
        self.assertFalse(self.verdict()["passed"])
        self.assertEqual(self.verdict()["measured"], FIRST)
        library.unlink()
        self.assertTrue(self.run_packet(attended=False)["passed"])
        self.assertTrue(self.verdict()["passed"])

    def test_a_second_library_digest_cannot_enter_text_or_agent_costs(self):
        panel, task = FIRST[1], FIRST[-1]
        different = "d" * 64
        reports = {panel: text_report(panel, change=edit("identity", "server", "beside_binary_sha256", to=different)),
                   task: agent_report(task, change=edit("identity", "beside_binary_sha256", to=different))}
        for name in reports:
            # Each in its own folder: a lane that finished is never asked again in the same one.
            self.out = Path(tempfile.mkdtemp(dir=self.out.parent))
            self.ran.clear()
            saved = self.run_packet(reports={name: reports[name]})
            self.assertFalse(saved["passed"])
            self.assertEqual(self.steps_run()[-1], name)
            verdict = self.verdict()
            self.assertIn("libraries", verdict["problems"][name])
            self.assertNotIn(name, verdict["cost"])
        self.out = Path(tempfile.mkdtemp(dir=self.out.parent))
        self.assertTrue(self.run_packet()["passed"])
        # Only the original writers know this digest. A consistent archive
        # without a packet-level copy still verifies. Reseal every dependent
        # digest to ensure that only the comparison across lanes catches drift.
        files = self.archived()
        old = json.loads(files["packet.json"])
        old.pop("server_libraries_sha256", None)
        files["packet.json"] = json.dumps(old).encode()
        self.assertTrue(packet.verify(self.sealed(files))["passed"])
        for name, report in reports.items():
            changed, summary = dict(files), json.loads(files["packet.json"])
            for field, value in (("report", report), ("rescore", regrade_of(report) if name == panel else None)):
                if value is not None:
                    data = json.dumps(value).encode()
                    changed[name + "/" + field + ".json"] = data
                    summary["steps"][name][field + "_sha256"] = hashlib.sha256(data).hexdigest()
            changed["packet.json"] = json.dumps(summary).encode()
            with self.subTest(name=name), self.assertRaisesRegex(packet.PacketError, "libraries"):
                packet.verify(self.sealed(changed))

    def test_an_explicit_library_digest_must_be_valid_even_on_partial_tasks(self):
        name = FIRST[-1]
        for digest in (None, False, "", "x" * 64, ["b"]):
            report = agent_report(name, change=edit("identity", "beside_binary_sha256", to=digest))
            with self.subTest(digest=digest):
                self.assertIn("libraries", self.problem(name, report))

        def partial(report):
            report["trials"][5:] = []
            report.update(state="incomplete", stopped_by="server_exited", wall_seconds=4000.0)
            report["identity"]["beside_binary_sha256"] = "d" * 64

        self.run_packet(skip=["standard"], reports={name: agent_report(name, change=partial)})
        verdict = self.verdict()
        self.assertNotIn(name, verdict["cost"])
        self.assertIn("withheld", verdict["forecast"]["strong"])

    def test_resume_keeps_the_first_runtime_across_nights(self):
        self.assertTrue(self.run_packet(attended=False)["passed"])
        self.ran.clear()
        with mock.patch.object(sys.modules[__name__], "SERVER", "6" * 64):
            result = self.run_packet(attended=False, second_night=True)
        self.assertEqual(self.ran, ["inventory", "tools"])
        self.assertEqual(result["server_sha256"], SERVER)
        self.assertIn("server binary", result["problem"])
        self.assertFalse(result["passed"])
        self.assertFalse(self.verdict()["passed"])

        self.ran.clear()
        with mock.patch.dict(GPU, driver_version="581.1"):
            self.assertTrue(self.run_packet(attended=False)["passed"])
        self.assertEqual(self.steps_run(), list(packet.SECOND_NIGHT))
        self.assertTrue(self.verdict()["passed"])

    def test_reused_steps_must_still_match_the_saved_runtime_and_devices(self):
        saved = self.run_packet(attended=False)
        archive = self.out / "packet-b.tar.gz"
        original = archive.read_bytes()
        steps = copy.deepcopy(saved["steps"])
        steps[FIRST[0]]["devices"] = {"CPU": 1.0}
        self.ran.clear()
        for change in ({"server_sha256": "6" * 64}, {"steps": steps}):
            with self.subTest(change=next(iter(change))):
                self.saved(**{**saved, **change})
                checkpoint = (self.out / "packet.json").read_bytes()
                with self.assertRaisesRegex(packet.PacketError, "retained step"):
                    self.run_packet(attended=False)
                self.assertEqual(self.ran, [])
                self.assertEqual((self.out / "packet.json").read_bytes(), checkpoint)
                self.assertEqual(archive.read_bytes(), original)

    def test_text_flags_cannot_authorize_a_second_night_or_attended_agents(self):
        for options in ({"attended": "false"}, {"second_night": "false", "attended": False}):
            with self.subTest(options=options):
                with self.assertRaises(packet.PacketError):
                    self.run_packet(**options)
                self.assertEqual(self.ran, [])
                self.assertFalse((self.out / "packet.json").exists())

    def test_only_boolean_packet_flags_can_authorize_work_or_report_success(self):
        saved = self.run_packet(attended=False)
        self.assertTrue(saved["passed"])
        self.assertIs(saved["second_night"], False)
        checkpoint = self.out / "packet.json"
        archive = self.out / "packet-b.tar.gz"
        original, bundle, files = checkpoint.read_bytes(), archive.read_bytes(), self.archived()
        self.ran.clear()
        invalid = [json.dumps({**saved, **change}).encode() for change in (
            {"second_night": "false"}, {"second_night": 1}, {"second_night": 0},
            {"passed": 1}, {"rehearsal": 0}, {"rehearsal": True})]
        invalid.append(json.dumps({key: value for key, value in saved.items() if key != "passed"}).encode())
        for i, data in enumerate(invalid + [b"[]", b"{"]):
            with self.subTest(case=i, path="verify"), self.assertRaises(packet.PacketError):
                packet.verify(self.sealed({**files, "packet.json": data}))
            with self.subTest(case=i, path="resume"):
                checkpoint.write_bytes(data)
                with self.assertRaises(packet.PacketError):
                    self.run_packet(attended=False)
                self.assertEqual(self.ran, [])
                self.assertEqual(checkpoint.read_bytes(), data)
                self.assertEqual(archive.read_bytes(), bundle)
        checkpoint.write_bytes(original)
        self.assertTrue(self.run_packet(attended=False)["passed"])
        self.assertEqual(self.ran, [])

    def test_malformed_checksum_rows_give_a_packet_error(self):
        self.run_packet(attended=False)
        with self.assertRaises(packet.PacketError):
            packet.verify(self.sealed({**self.archived(), "SHA256SUMS": b"bad row"}, seal=False))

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

    def test_only_valid_lane_clocks_can_reduce_the_remaining_budget(self):
        for name in ("small-ifbench-standard", "strong-agent-native"):
            folder = self.out / name
            folder.mkdir(parents=True)
            for value in (-100, True, False, "1", None, float("nan"), float("inf"), 0, 1.5):
                saved = ({"complete": False, "attempts": 1, "wall_seconds": value} if "-agent-" in name else
                         {"state": "incomplete", "attempts": [{"wall_seconds": 100}, {"wall_seconds": value}]})
                (folder / "run.json").write_text(json.dumps(saved))
                with self.subTest(name=name, value=value):
                    if type(value) in (int, float) and value in (0, 1.5):
                        self.assertEqual(packet.used_seconds(folder), value if "-agent-" in name else 100 + value)
                    else:
                        with self.assertRaises(packet.PacketError):
                            packet.used_seconds(folder)

    def test_invalid_continuation_records_do_not_start_the_lane(self):
        name = "small-ifbench-standard"
        self.out.mkdir()
        counter = self.out / (name + ".continued")
        for raw in ("-3", "3", "1.0", "true", "null", '"1"', ""):
            counter.write_text(raw)
            with self.subTest(raw=raw), mock.patch.object(packet, "Watch") as watch:
                with self.assertRaisesRegex(packet.PacketError, "continuation"):
                    self.measure(name, [{"state": "complete", "attempts": [{"outcome": "finished"}]}])
                watch.assert_not_called()
                self.assertEqual(counter.read_text(), raw)

    def test_a_retry_is_booked_before_starting_it(self):
        name = "strong-agent-native"
        self.out.mkdir()
        counter = self.out / (name + ".continued")
        counter.write_text("1")  # previous plain integer format
        reports = [self.broken("server_exited")] * 3
        with mock.patch.object(packet, "Watch", return_value=contextlib.nullcontext()), \
                mock.patch.object(packet, "write_json_atomic", side_effect=OSError("no space")), self.assertRaises(OSError):
            self.measure(name, reports)
        self.assertEqual(counter.read_text(), "1")
        self.assertEqual(len(self.measure(name, reports)[0]), 2)
        self.assertEqual(json.loads(counter.read_text()), 2)
        self.assertEqual(len(self.measure(name, reports)[0]), 1)

    def test_a_timeout_cannot_start_a_retry_or_regrade(self):
        with self.assertRaises(first.StageTimeout):
            self.measure("strong-agent-native", [self.broken("server_exited"), {"state": "complete", "stopped_by": None}], timed_out=True)
        self.assertFalse((self.out / "strong-agent-native.continued").exists())
        with self.assertRaises(first.StageTimeout):
            self.measure("small-ifbench-standard", [{"state": "complete", "attempts": [{"outcome": "finished"}]}], timed_out=True)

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

    def test_retry_disk_space_counts_only_models_needed_by_the_remaining_steps(self):
        folder = self.out / "assets"
        folder.mkdir(parents=True)
        small = dict(packet.MODELS["small"], size_bytes=12)
        final = folder / small["file"]
        partial = final.with_suffix(".partial")
        wanted = ["small-ifbench-standard"]
        reserve = packet.LIMITS["free_disk_gb"]["tools"] * 10**9
        available = mock.Mock(free=reserve + 7)
        with mock.patch.dict(packet.MODELS, small=small), mock.patch.dict(packet.REHEARSAL, model=small), \
                mock.patch.object(lane, "default_cache", return_value=self.out / "cache"), \
                mock.patch.object(packet.shutil, "disk_usage", return_value=available):
            (folder / packet.MODELS["strong"]["file"]).write_bytes(b"x" * 24)
            (folder / "leftover").write_bytes(b"x" * 100)
            self.assertIn("disk", packet.disk_problem(self.out, "cuda", wanted))
            final.write_bytes(b"x" * 9)  # A truncated final file is not a range checkpoint.
            self.assertIn("disk", packet.disk_problem(self.out, "cuda", wanted))
            partial.write_bytes(b"x" * 6)
            self.assertIsNone(packet.disk_problem(self.out, "cuda", wanted))
            self.assertIsNone(packet.disk_problem(self.out, "cpu", wanted + ["strong-mmlu-standard"]))
            available.free = reserve + 4
            self.assertIn("disk", packet.disk_problem(self.out, "cuda", wanted))
            final.write_bytes(b"x" * 12)
            self.assertIsNone(packet.disk_problem(self.out, "cuda", wanted))
            available.free = reserve - 1
            self.assertIn("disk", packet.disk_problem(self.out, "cuda", wanted))

    def test_invalid_cached_file_cannot_start_a_replacement_that_will_not_fit(self):
        self.out.mkdir()
        target = self.out / "model.gguf"
        target.write_bytes(b"broken")
        digest = hashlib.sha256(b"pinned").hexdigest()
        with mock.patch.object(packet.shutil, "disk_usage", return_value=mock.Mock(free=5)), \
                mock.patch.object(packet.urllib.request, "urlopen", side_effect=AssertionError("unexpected transfer")) as get:
            with self.assertRaisesRegex(packet.PacketError, "disk"):
                packet.fetch("https://example.invalid/pin", target, digest, 6, time.monotonic() + 60)
            self.assertEqual(target.read_bytes(), b"broken")
            self.assertFalse(target.with_suffix(".partial").exists())
            target.write_bytes(b"pinned")
            self.assertIsNone(packet.fetch("https://example.invalid/pin", target, digest, 6, time.monotonic() + 60))
            get.assert_not_called()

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

    def test_a_valid_cached_file_does_not_excuse_invalid_transfer_records(self):
        self.out.mkdir()
        target = self.out / "model.gguf"
        target.write_bytes(b"data")
        counter = self.out / "model.gguf.received"
        args = ("https://example.invalid/x", target, hashlib.sha256(b"data").hexdigest(), 4, time.monotonic() + 60)
        with mock.patch.object(packet.urllib.request, "urlopen", side_effect=AssertionError("unexpected fetch")):
            self.assertIsNone(packet.fetch(*args))  # preinstalled
            counter.write_text("6")
            self.assertIsNone(packet.fetch(*args))
            counter.write_text("7")
            with self.assertRaisesRegex(packet.PacketError, "transfer counter"):
                packet.fetch(*args)
            counter.write_text("0")
            target.with_suffix(".partial").write_bytes(b"x")
            with self.assertRaisesRegex(packet.PacketError, "transfer counter"):
                packet.fetch(*args)

    def test_an_oversize_partial_cannot_start_another_request(self):
        self.out.mkdir()
        target = self.out / "model.gguf"
        (self.out / "model.gguf.received").write_text("6")
        target.with_suffix(".partial").write_bytes(b"extra")
        with mock.patch.object(packet.urllib.request, "urlopen", side_effect=AssertionError("unexpected fetch")):
            with self.assertRaisesRegex(packet.PacketError, "partial"):
                packet.fetch("https://example.invalid/x", target, "digest", 4, time.monotonic() + 60)

    def test_a_failed_read_cannot_refund_bytes_or_fetch_again_without_room(self):
        self.out.mkdir()
        target = self.out / "file.gguf"
        interrupted = mock.Mock(read=mock.Mock(side_effect=OSError("read failed")))
        with self.assertRaises(OSError):
            next(packet.Traffic(target, 1000).blocks(interrupted))
        self.assertEqual(packet.Traffic(target, 1000).used, 1500)
        with mock.patch.object(packet.urllib.request, "urlopen", side_effect=AssertionError("unexpected fetch")), self.assertRaises(packet.PacketError):
            packet.fetch("https://example.invalid/x", target, "digest", 1000, time.monotonic() + 60)

    def test_no_read_if_its_reservation_cannot_be_saved(self):
        self.out.mkdir()
        traffic = packet.Traffic(self.out / "file.gguf", 1000)
        response = mock.Mock(read=mock.Mock(side_effect=AssertionError("unbooked read")))
        with mock.patch.object(packet, "write_json_atomic", side_effect=OSError("disk full")), self.assertRaises(packet.PacketError):
            next(traffic.blocks(response))
        self.assertEqual(traffic.booked, 0)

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

    def test_unattended_tools_must_already_verify_and_cannot_install(self):
        with mock.patch.object(lane, "default_cache", return_value=self.out / "cache"), \
                mock.patch.object(lane, "prepare", side_effect=AssertionError("unbounded install")), \
                mock.patch.object(packet, "fetch", side_effect=AssertionError("unexpected download")):
            with self.assertRaisesRegex(packet.PacketError, "must be installed before the night") as refused:
                packet.fetch_tools(self.out, "cuda", ["small-mmlu-standard", "strong-agent-native"])
            message = str(refused.exception)
            self.assertIn("evalscope, inspect, harbor", message)
            for command in ("python3 -m infergrade.cli public-benchmark prepare", "python3 -m infergrade.cli agent-tasks prepare"):
                self.assertIn(command, message, "the refusal names both preparation commands")
            self.assertEqual(packet.received_bytes(self.out)["tools"], 0)

    def test_preinstalled_tools_reach_only_the_pinned_file_download(self):
        with mock.patch.object(lane, "default_cache", return_value=self.out / "cache"), \
                mock.patch.object(lane, "prepare", side_effect=AssertionError("unbounded install")), \
                mock.patch.object(lane, "verify_prepared") as verified, \
                mock.patch.object(packet, "fetch", side_effect=packet.PacketError("pinned archive")) as fetch:
            with self.assertRaisesRegex(packet.PacketError, "pinned archive"):
                packet.fetch_tools(self.out, "cuda", ["small-mmlu-standard"])
            self.assertEqual([call.args[1] for call in verified.call_args_list],
                             [lane.harness_pins(lane.load_pins(), name) for name in ("evalscope", "inspect")])
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(fetch.call_args.args[2], packet.runtime_for("cuda")["archive"]["sha256"])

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
                packet.fetch_tools(self.out, "cuda", ["small-mmlu-standard"], attended=True)
                self.assertEqual(packet.received_bytes(self.out)["tools"], 1000)
            with mock.patch.object(lane, "prepare", side_effect=lane.HarnessError("installing the locked harness failed")):
                for _ in range(5):
                    with self.assertRaises(lane.HarnessError):
                        packet.fetch_tools(self.out, "cuda", ["small-mmlu-standard"], attended=True)
                with self.assertRaisesRegex(packet.PacketError, "tried too often"):
                    packet.fetch_tools(self.out, "cuda", ["small-mmlu-standard"], attended=True)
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
                return packet.inventory_problem({"gpus": [dict(GPU, **{"memory.free": str(value)}) for value in free]}, self.out, "cuda", packet.planned(skip, attended=True))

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
        name = "small-ifbench-standard"
        panel, work = lane.load_panel("ifbench-30-v1"), self.out.parent
        python, fake = work / "home/venv/bin/python", make_request(work, build="b13368-7b923e60", tokens=20)
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_HARNESS % own_python.LINE)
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
                          mock.patch.object(lane, "verify_prepared", return_value=checked_harness("evalscope")),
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


class InterruptionTests(PacketCase):
    def test_a_try_stopped_by_the_time_limit_is_charged_and_the_forecast_stays(self):
        """Nine graded tasks and one try cut off by the 5-hour limit, as the lane really writes it."""
        name = "strong-agent-native"

        def nine(report):
            report["trials"][9:] = []
            report.update(state="incomplete", stopped_by="wall_time_limit")
        report = interrupted(agent_report(name, change=nine), agent.chosen_tasks(agent.load_tasks(), "sample_12")[9]["name"], 1800.0, 40000)
        self.assertEqual((report["summary"]["interrupted_tries"], report["summary"]["server_output_tokens"]), (1, 9 * 6000 + 40000), "its tokens are charged")
        part = packet.finished_tasks(name, {"devices": placed(name)[0], "gpu_memory_added_mb": placed(name)[1]}, report, "cuda", SERVER)
        self.assertIsNotNone(part, packet.agent_problem(name, report, "cuda", SERVER, cut_off=True))
        found = packet.forecast_finished(name, part)
        without = packet.forecast_finished(name, {**part, "set_aside": [{**row, "agent_seconds": 0.0} for row in part["set_aside"]]})
        self.assertEqual((found["from"], found["from_tasks"]), ("a part", 9))
        doubled = packet.forecast_finished(name, {**part, "set_aside": [{**row, "server_output_tokens": 2 * row["server_output_tokens"]} for row in part["set_aside"]]})
        self.assertGreater(doubled["output_tokens"]["expected"], found["output_tokens"]["expected"], "the cut try's tokens are part of what is known")
        self.assertAlmostEqual(found["hours"]["expected"] - without["hours"]["expected"], 0.5, places=2)
        self.assertIsNone(packet.cost(name, part)["seconds_per_task"].get("partial"))

    def test_an_interruption_in_a_task_that_later_passed_is_charged_to_it(self):
        name, task = "strong-agent-native", agent.chosen_tasks(agent.load_tasks(), "sample_12")[2]["name"]
        report = interrupted(agent_report(name), task, 600.0, 7000, reason="killed")
        report["attempts"] = 1
        self.assertIn("shape the lane does not write", self.problem(name, report), "an interruption ends its attempt")
        report["attempts"] = 2  # the later grade came from the next attempt
        self.assertEqual(self.problem(name, report), "accepted")
        times, tokens = packet.task_costs(report)
        self.assertEqual((times[2], tokens[2]), (round(320.0 + 30.0 + 600.0, 1), 13000))
        self.assertIn("hours", packet.forecast_agent(name, report))
        twice = interrupted(interrupted(agent_report(name), task, 60.0, 0), task, 60.0, 0)
        twice["attempts"] = 3
        self.assertEqual(self.problem(name, twice), "accepted", "a task may be interrupted more than once")

    def test_every_server_start_must_put_the_model_on_both_cards(self):
        """After a crash, a second start with everything on one card must not borrow the first start's second card."""
        name = "strong-mmlu-standard"
        self.out.mkdir()
        log = self.out / "server.log"
        log.write_text("llama_model_loader: loaded meta data\nload_tensors:   CUDA0 model buffer size = 10400.00 MiB\n"
                       "load_tensors:   CUDA1 model buffer size = 10100.00 MiB\n"
                       "llama_model_loader: loaded meta data\nload_tensors:   CUDA0 model buffer size = 20500.00 MiB\n")
        starts = packet.devices_by_start(log)
        self.assertEqual(len(starts), 2)
        self.assertIn("expected ['CUDA0', 'CUDA1']", self.problem(name, place=(starts, {"0": 22000, "1": 12000})))
        self.assertEqual(self.problem(name, place=(starts[:1], {"0": 12000, "1": 12000})), "accepted")
        self.assertIn("no model load", self.problem(name, place=([], {"0": 12000, "1": 12000})))

    def test_a_panel_has_room_for_replies_lost_in_killed_attempts_and_keeps_its_checkpoint_when_it_has_none(self):
        asked = packet.settings("strong-mmlu-standard", "cpu")["limits"]
        self.assertEqual(asked["total_output_tokens"], (28 + packet.LOST_REPLIES) * 24, "696 logged against 672 once made a good rehearsal unusable")
        name = "small-mmlu-standard"
        folder = self.out / name
        seen = []

        def lane_run(request, where, _cache, resume=False, say=None):
            seen.append(resume)
            (where / "run.json").write_text(json.dumps({"state": "complete", "attempts": [{"wall_seconds": 1.0}]}))
            (where / "report.json").write_text("{}")
            return {"state": "complete", "attempts": [{"outcome": "finished"}]}
        for broken, resumed in ((packet.LOST_REPLIES, [True]), (packet.LOST_REPLIES + 1, [])):
            with self.subTest(broken=broken):
                folder.mkdir(parents=True, exist_ok=True)
                saved = json.dumps({"state": "incomplete", "attempts": [{"wall_seconds": 10.0}] * broken})
                (folder / "run.json").write_text(saved)
                seen.clear()
                with mock.patch.object(lane, "run", lane_run), mock.patch.object(lane, "rescore"), contextlib.redirect_stdout(io.StringIO()):
                    if resumed:
                        packet.measure(self.out, name, {"server": "/s", "server_sha256": SERVER}, "cuda", {"timed_out": False})
                    else:
                        with self.assertRaisesRegex(packet.PacketError, "reserve for replies lost"):
                            packet.measure(self.out, name, {"server": "/s", "server_sha256": SERVER}, "cuda", {"timed_out": False})
                        self.assertEqual((folder / "run.json").read_text(), saved, "the checkpoint stays as it is, never a fresh full allowance")
                self.assertEqual(seen, resumed)
                self.assertFalse((self.out / (name + ".unfinished-1")).exists())


class ModelCheckTests(PacketCase):
    def check(self, replies, alive=True):
        """The check against a stand-in server that answers with these (text, finish) pairs."""
        self.out.mkdir(exist_ok=True)
        answers = iter(replies)

        def answer(url, payload=None, timeout=10):
            if url.endswith("/tokenize"):
                return {"tokens": [0] * (len(payload["content"]) // 3)}
            text, finish = next(answers)
            return {"choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": {"prompt_tokens": 60100, "completion_tokens": 40}}

        process = mock.Mock(poll=lambda: None if alive else 1)
        with mock.patch.object(lane, "leashed", return_value=contextlib.nullcontext(process)), mock.patch.object(lane, "_wait_ready"), \
                mock.patch.object(lane, "_free_port", return_value=5000), mock.patch.object(lane, "_http_json", side_effect=answer):
            return packet.check_model(self.out, "strong", {"server": "/s"}, "cuda")

    def test_a_working_model_passes_and_nothing_is_graded(self):
        seen = self.check([("The largest is 29999.", "stop"), ("The sea is wide.", "stop"), ("A prime has two divisors.", "length")])
        self.assertEqual((seen["passed"], seen["prompt_tokens"], [reply["finish"] for reply in seen["replies"]]), (True, 60100, ["stop", "stop", "length"]))
        self.assertNotIn("29999", json.dumps(seen), "no reply text is kept")

    def test_a_broken_answer_cannot_pass_the_check_or_build_a_huge_prompt(self):
        for replies, expected in (([("", "stop")] * 3, "empty"), ([("ok", "error")] * 3, "did not end normally")):
            with self.subTest(expected=expected):
                seen = self.check(replies)
                self.assertEqual((seen["passed"], expected in seen["problem"]), (False, True))
        built = []

        def answer(url, payload=None, timeout=10):
            built.append(len(payload["content"]) if payload else 0)
            if url.endswith("/tokenize"):
                return {"tokens": []}  # a malformed answer: no tokens at all
            raise AssertionError("no question may be asked")
        with mock.patch.object(lane, "leashed", return_value=contextlib.nullcontext(mock.Mock(poll=lambda: None))), mock.patch.object(lane, "_wait_ready"), \
                mock.patch.object(lane, "_free_port", return_value=5000), mock.patch.object(lane, "_http_json", side_effect=answer):
            self.out.mkdir(exist_ok=True)
            seen = packet.check_model(self.out, "strong", {"server": "/s"}, "cuda")
        self.assertEqual((seen["passed"], len(built)), (False, 1), "refused after the first count, before any larger text")
        self.assertLess(built[0], 200_000)
        for record in ({**GOOD_CHECK, "prompt_tokens": 1}, {k: v for k, v in GOOD_CHECK.items() if k != "replies"},
                       {**GOOD_CHECK, "replies": [{**GOOD_CHECK["replies"][0], "tokens": None}] * 3}):
            self.assertIsNotNone(packet.check_problem(record, "cuda"))
        self.assertIsNone(packet.check_problem(GOOD_CHECK, "cuda"))

    def test_what_issue_34998_describes_is_noticed(self):
        """Looping replies are cut off at the limit, and broken kernels write one character again and again."""
        for replies, problem in (([("////////////////////", "stop"), ("ok", "stop"), ("ok", "stop")], "one repeated character"),
                                 ([("the the the the", "length")] * 3, "every reply was cut off"),
                                 ([("ok", "stop")] * 3, "the server stopped")):
            with self.subTest(problem=problem):
                seen = self.check(replies, alive=problem != "the server stopped")
                self.assertEqual((seen["passed"], problem in seen["problem"]), (False, True))
        self.assertEqual((packet.one_character("/ / /\n/ / / / /"), packet.one_character("aaab aaaa"), packet.one_character("....")), (True, False, False))


class HonestLimitTests(PacketCase):
    def test_agent_traffic_records_must_show_a_kept_and_honest_stop(self):
        name = "strong-agent-native"
        good = traffic_record(name, "cuda")
        self.assertEqual(self.problem(name, agent_report(name)), "accepted")
        for change in ({"longest_gap_seconds": 1.5}, {"longest_cut_seconds": 6.0}, {"stop_at_bytes": 20 * 10**9}, {"rated_mbit": 100},
                       {"bytes": good["stop_at_bytes"]}, {"rated_mbit": 0}, {"extra": 1}, {"rated_mbit": 25000, "stop_at_bytes": 20 * 10**9 - 37_500_000_000}):
            with self.subTest(change=change):
                report = agent_report(name, change=lambda made: made.update(traffic={**good, **change}))  # noqa: B023
                self.assertIn("traffic was not counted", self.problem(name, report))
        report = agent_report(name, change=lambda made: made.update(traffic={k: v for k, v in good.items() if k != "stop_at_bytes"}))
        self.assertNotEqual(self.problem(name, report), "accepted")

    def test_a_cut_off_step_whose_traffic_contradicts_its_bound_gives_no_forecast(self):
        name = "strong-agent-native"
        for moved, accepted in ((18_600_000_000, True), (20_000_000_001, False), (10**15, False)):
            with self.subTest(moved=moved):
                def nine(report):
                    report["trials"][9:] = []
                    report.update(state="incomplete", stopped_by="traffic_limit", traffic=traffic_record(name, "cuda", moved=moved))  # noqa: B023
                part = packet.finished_tasks(name, dict(devices=placed(name)[0], gpu_memory_added_mb=placed(name)[1]), agent_report(name, change=nine), "cuda", SERVER)
                self.assertEqual(bool(part), accepted)
        self.assertEqual((packet.settings(name, "cpu")["limits"]["traffic_gb"], packet.agent_stop(name, "cpu")), (5, (4_850_000_000, 150_000_000)),
                         "the rehearsal keeps 5 GB, at the speed it states")

    def test_too_fast_a_network_card_leaves_the_agent_steps_out_with_the_reason(self):
        with mock.patch.object(agent, "rated_mbit", return_value=10000):
            stop, beyond = packet.agent_stop("strong-agent-native", "cuda")
            self.assertEqual((stop, beyond), (5 * 10**9, 15 * 10**9))
        code, saved = self.command(rated=10000)
        self.assertIn("rated 10000 Mbit/s", saved["steps"]["strong-agent-native"]["problem"])
        self.assertNotIn("strong-agent-native", self.steps_run())
        closing = self.shown[self.shown.index("planned steps are measured"):]
        self.assertIn("strong-agent-native cannot run on this machine, and no command here changes that", closing)
        self.assertNotIn("To go on", closing, "the same command would do nothing for it")
        self.assertNotIn("cannot safely resume", closing)
        with mock.patch.object(agent, "rated_mbit", return_value=10000):
            shown = packet.describe_limits("cuda", [], packet.HOURS, False)
        self.assertIn("AGENT TASKS WILL NOT RUN HERE", shown)
        self.assertNotIn("stops at", shown)

    def test_cards_that_cannot_be_listed_leave_the_agent_steps_out_and_stop_nothing_else(self):
        """Without a listing of the cards there is no rated speed, and so no bound on what passes after a stop."""
        unlisted = lane.HarnessError("this machine's network cards cannot be listed (PermissionError)")
        code, saved = self.command(rated=unlisted)
        self.assertIn("cannot be listed", saved["steps"]["strong-agent-native"]["problem"])
        self.assertTrue(saved["steps"]["strong-agent-native"]["problem"].startswith(packet.NOT_STARTED))
        self.assertNotIn("strong-agent-native", self.steps_run())
        self.assertEqual([name for name in self.steps_run() if "-agent-" in name], [])
        self.assertEqual([name for name in packet.FIRST_NIGHT if "-agent-" not in name and name not in self.steps_run()], [], "the text panels are measured all the same")
        self.assertIn("the agent steps will not start", self.shown)
        with mock.patch.object(agent, "rated_mbit", side_effect=unlisted):
            shown = packet.describe_limits("cuda", [], packet.HOURS, False)
            with self.assertRaisesRegex(lane.HarnessError, "cannot be listed"):
                packet.agent_stop("strong-agent-native", "cuda")
        self.assertIn("AGENT TASKS WILL NOT RUN HERE: this machine's network cards cannot be listed", shown)
        self.assertNotIn("stops at", shown)

    def test_the_shown_overshoot_is_rounded_up_and_counts_both_directions(self):
        text = packet.overshoot_text(1000)
        self.assertIn("at most 1.5 GB", text)
        self.assertEqual(agent.overshoot_bytes(1000), 2 * 6 * 125_000_000)
        self.assertIn("at most 1.6 GB", packet.overshoot_text(1001), "1.5015 GB is shown as 1.6, never as 1.5")

    def test_two_generating_attempts_need_two_model_loads_in_the_log(self):
        name = "strong-mmlu-standard"

        def twice(report):
            report["attempts"].insert(0, {"outcome": "killed", "wall_seconds": 0.0, "server_logged": {"generations": 1, "output_tokens": 20}})
        report = text_report(name, change=twice)
        one = [placed(name)[0]]
        found = packet.step_problem(name, {"devices": one, "gpu_memory_added_mb": placed(name)[1]}, report, regrade_of(report), "cuda", SERVER)
        self.assertEqual(found, "the server log shows fewer model loads than attempts that generated replies")

    def test_a_measured_strong_step_needs_its_passed_check_offline_and_on_resume(self):
        self.run_packet()
        files = self.archived()
        for what in ("missing", "failed", "one_token", "no_replies", "string", "empty_reply"):
            with self.subTest(what=what):
                saved = json.loads(files["packet.json"])
                if what == "missing":
                    del saved["checks"]
                elif what == "failed":
                    saved["checks"]["strong"].update(passed=False, problem="the server stopped")
                elif what == "one_token":
                    saved["checks"]["strong"]["prompt_tokens"] = 1
                elif what == "no_replies":
                    saved["checks"]["strong"]["replies"] = []
                elif what == "string":
                    saved["checks"] = "invalid"
                else:
                    saved["checks"]["strong"]["replies"][0] = {**saved["checks"]["strong"]["replies"][0], "empty": True}
                with self.assertRaisesRegex(packet.PacketError, "does not follow"):
                    packet.verify(self.sealed({**files, "packet.json": json.dumps(saved).encode()}))
                (self.out / "packet.json").write_text(json.dumps({**saved, "passed": True}))
                with self.assertRaisesRegex(packet.PacketError, "no valid check"):
                    with self.stand_ins():
                        packet.run(self.out, "cuda")
        (self.out / "packet.json").write_bytes(files["packet.json"])
        self.ran.clear()
        self.assertTrue(self.run_packet()["passed"], "the recorded check carries over to later runs")

    def test_small_steps_alone_need_no_check(self):
        saved = self.run_packet(skip=["strong"])
        self.assertEqual((saved["passed"], saved["checks"]), (True, {}))
        self.assertTrue(self.verdict()["passed"])


class UnmatchedTryTests(PacketCase):
    def five(self, where, seconds=900.0):
        name = "strong-agent-native"
        sixth = dict(agent_report(name)["trials"][5], status="ungraded", passed=None, ending="error:RuntimeError", agent_out_of_time=None, server_output_tokens=30000, agent_seconds=seconds)
        silent = {**sixth, **UNANSWERED}

        def partial(report):
            report["trials"][5:] = [sixth] if where == "trial" else []
            report.update(state="incomplete", stopped_by="server_exited", wall_seconds=2300.0 + (930.0 if where in ("trial", "retry") else 0))
        report = agent_report(name, change=partial, set_aside=[silent] if where == "retry" else [])
        if where == "interrupted":
            report = interrupted(report, sixth["task"], 930.0, 30000)
        part = packet.finished_tasks(name, {"devices": placed(name)[0], "gpu_memory_added_mb": placed(name)[1]}, report, "cuda", SERVER)
        return packet.forecast_finished(name, part)

    def test_every_try_without_a_grade_is_charged_once(self):
        base = self.five("none")
        for where, tokens in (("trial", 30000), ("interrupted", 30000), ("retry", 0)):
            with self.subTest(where=where):
                found = self.five(where)
                self.assertEqual(found["output_tokens"]["expected"] - base["output_tokens"]["expected"], tokens)
                self.assertAlmostEqual(found["hours"]["expected"] - base["hours"]["expected"], (900 + 30) / 3600, delta=0.011)
        self.assertEqual(self.five("retry", seconds=None), {"withheld": "a try without a grade has no known time or token count"})


class NoNetworkTests(PacketCase):
    def test_a_try_without_a_network_is_accepted_only_if_nobody_worked_in_it(self):
        """bridge113: a first try that failed in setup before any network existed is an ordinary try. With agent work
        or server tokens in it, it had a network that was never counted."""
        name = "strong-agent-native"
        task = agent_report(name)["trials"][0]["task"]
        setup = {"task": task, "trial": 0, "status": "ungraded", "passed": None, "ending": "error:RuntimeError", "input_tokens": None, "output_tokens": None,
                 "turns": None, "context_summaries": None, "agent_seconds": None, "setup_seconds": None, "test_seconds": None, "unreadable_replies": 0,
                 "server_output_tokens": 0, "no_network_seen": True}
        self.assertEqual(self.problem(name, agent_report(name, set_aside=[setup])), "accepted")
        self.assertEqual(self.problem(name, agent_report(name, set_aside=[{**setup, "no_network_seen": False}])), "accepted")
        for change in ({"server_output_tokens": 5}, {"agent_seconds": 9.0}, {"turns": 1, "server_output_tokens": 0}, {"input_tokens": 10}, {"no_network_seen": 1},
                       {"setup_seconds": 50.0}):
            with self.subTest(change=change):
                self.assertEqual(self.problem(name, agent_report(name, set_aside=[{**setup, **change}])), "its traffic was not counted, or was more than allowed")
        for tokens, verdict in ((0, "accepted"), (5, "its traffic was not counted, or was more than allowed")):
            with self.subTest("interrupted", tokens=tokens):  # its time is the Runner's own clock, not the agent's
                stopped = interrupted(agent_report(name, change=edit("attempts", to=2)), task, 30.0, tokens)
                stopped["set_aside"][-1]["no_network_seen"] = True
                self.assertEqual(self.problem(name, stopped), verdict)


class TailBoundTests(PacketCase):
    def test_recorded_network_ends_must_fit_the_tries_and_the_traffic(self):
        name = "strong-agent-native"
        for tails, attempts, accepted in ((None, 1, True), (1.0, 1, True), (12 * 5.005, 3, True), (20.0, 1, False),
                                         (12 * 5.005 + 0.1, 3, False), (100000.0, 3, False)):
            with self.subTest(tails=tails, attempts=attempts):
                def edit(report):
                    report["attempts"] = attempts  # noqa: B023
                    if tails is not None:  # noqa: B023
                        report["traffic"]["tails_seconds"] = tails  # noqa: B023
                self.assertEqual(self.problem(name, agent_report(name, change=edit)) == "accepted", accepted)


class RecordTypeTests(PacketCase):
    def test_attempts_must_be_a_positive_whole_number(self):
        name = "strong-agent-native"
        for attempts, accepted in ((1, False), (2, True), (None, False), (0, False), (False, False), (-1, False), ("1", False), ([], False), (1.5, False)):
            for cut in (False, True):
                with self.subTest(attempts=attempts, cut=cut):
                    def edit(report):
                        if cut:  # noqa: B023
                            report["trials"][9:] = []
                            report.update(state="incomplete", stopped_by="wall_time_limit")
                        report["attempts"] = attempts  # noqa: B023
                        report["traffic"]["tails_seconds"] = 20  # more than 3 GB at 1 Gbit/s could carry: only one attempt can show it
                    report = agent_report(name, change=edit)
                    record = {"devices": placed(name)[0], "gpu_memory_added_mb": placed(name)[1]}
                    found = packet.finished_tasks(name, record, report, "cuda", SERVER) is not None if cut else self.problem(name, report) == "accepted"
                    self.assertEqual(found, accepted)

    def test_try_flags_counts_and_numbers_are_what_they_say(self):
        name = "strong-agent-native"
        for flag, count, accepted in ((True, 3, True), (True, 0, False), ("false", 3, False), (1, 3, False)):
            with self.subTest(flag=flag, count=count):
                def edit(report):
                    report["attempts"] = 4
                    for _ in range(3):
                        row = agent.interrupted_row(report["trials"][0]["task"], 0, 1.0, 10, "stop")
                        row["interrupted"] = flag  # noqa: B023
                        report["set_aside"].append(row)
                report = agent_report(name, change=edit)
                report["summary"]["interrupted_tries"] = count
                write_the_conditions(report)
                self.assertEqual(self.problem(name, report) == "accepted", accepted, self.problem(name, report))
        for trial in (False, 0.0):
            report = agent_report(name, change=lambda made: made["trials"][0].update(trial=trial))  # noqa: B023
            self.assertIn("whole numbers", self.problem(name, report))


class UnprovenShapeTests(PacketCase):
    def report(self, shape, cut=True):
        name = "strong-agent-native"

        def change(report):
            if cut:
                report["trials"][5:] = []
                report.update(state="incomplete", stopped_by="server_log_does_not_account_for_every_reply")
            row = report["trials"][0]
            if shape == "lane":  # as the lane writes it: the sixth try, kept aside with its grade
                sixth = dict(agent_report(name)["trials"][5], output_tokens=7000)
                report["set_aside"].append(agent.unproven_row(sixth, sixth["task"], 0, 6000, "server_log_does_not_account_for_every_reply"))
            if shape == "on_trial":
                row["unproven"] = "server_log_does_not_account_for_every_reply"
            if shape == "interrupted_graded":
                row["interrupted"] = True
            if shape == "on_retry":
                old = agent.interrupted_row(row["task"], 0, 1.0, 10, "stop")
                old["unproven"] = "a_graded_try_was_not_proven"
                report["set_aside"].append(old)
                report["attempts"] = 2
            if shape == "finished_interruption":
                old = agent.interrupted_row(row["task"], 0, 1.0, 10, "stop")
                old["ending"] = "finished"
                report["set_aside"].append(old)
                report["attempts"] = 2
            if shape == "same_attempt":
                report["set_aside"].append(agent.interrupted_row(row["task"], 0, 1.0, 10, "stop"))
            if shape == "unknown_reason":
                sixth = agent_report(name)["trials"][5]
                report["set_aside"].append({**sixth, "unproven": "made_up"})
        made = agent_report(name, change=change)
        made["summary"] = {**made["summary"], "interrupted_tries": sum(bool(row.get("interrupted")) for row in made["set_aside"]),
                           **{key: value for key, value in agent.summarize(
                               [{**row, "passed": bool(row["passed"])} if row["status"] == "graded" else row for row in made["trials"]],
                               12, made["set_aside"]).items() if key in ("run_again", "server_output_tokens", "output_tokens", "input_tokens", "turns")}}
        made["summary"]["unlogged_tokens_at_most"] = sum(row.get("ending") != "finished" for row in [*made["trials"], *made["set_aside"]]) * 16384
        count_the_log(made["summary"], packet.settings(name, "cuda")["limits"], short=shape == "lane")
        return name, made

    def test_the_lanes_unproven_row_keeps_the_proven_tasks_cost(self):
        name, report = self.report("lane")
        self.assertIsNone(packet.agent_problem(name, report, "cuda", SERVER, cut_off=True))
        part = packet.finished_tasks(name, {"devices": placed(name)[0], "gpu_memory_added_mb": placed(name)[1]}, report, "cuda", SERVER)
        self.assertEqual(len(part["trials"]), 5)
        found = packet.forecast_finished(name, part)
        self.assertEqual(found["from_tasks"], 5)
        for passed, wrote, counted, sound in ((False, 0, False, True), (True, 1, True, True), (True, 0, False, False), (True, None, True, False), (False, 1, True, False), (None, 0, False, False), (True, 1, False, False), (1, 1, True, False), (0, 0, False, False)):
            with self.subTest(passed=passed, wrote=wrote, counted=counted):
                name, report = self.report("lane")
                report["set_aside"][-1].update(passed=passed, harbor_wrote=wrote, test_counts=test_counts(counted), test_rows=test_counts(counted))
                self.assertIs(packet.agent_problem(name, report, "cuda", SERVER, cut_off=True) is None, sound)
        row = self.report("lane")[1]["set_aside"][-1]
        self.assertEqual([packet.unproven_is_sound({**row, "passed": passed}, 100) for passed in (row["passed"], int(row["passed"]))], [True, False], "a number is no grade")
        name, whole = self.report("lane", cut=False)
        self.assertIsNotNone(packet.agent_problem(name, whole, "cuda", SERVER), "only a cut-off step can hold one")

    def test_every_other_shape_of_an_unproven_or_interrupted_try_is_refused(self):
        for shape in ("on_trial", "interrupted_graded", "on_retry", "finished_interruption", "same_attempt", "unknown_reason"):
            for cut in (False, True):
                with self.subTest(shape=shape, cut=cut):
                    name, report = self.report(shape, cut)
                    self.assertIsNotNone(packet.agent_problem(name, report, "cuda", SERVER, cut_off=cut))
        name, retried = self.report("finished_interruption")
        retried["set_aside"][-1]["ending"] = "interrupted:stop"
        retried["summary"]["unlogged_tokens_at_most"] += 16384
        write_the_conditions(retried)
        self.assertIsNone(packet.agent_problem(name, retried, "cuda", SERVER, cut_off=True), "a real interruption in an earlier attempt")


class LostCheckpointTests(PacketCase):
    def test_a_step_whose_checkpoint_is_lost_beside_its_evidence_is_never_started_afresh(self):
        for name in ("strong-agent-native", "small-ifbench-standard"):
            for left, refused in (("nothing", False), ("leftover", False), ("report", True), ("server_log", True), ("trial", True)):
                with self.subTest(name=name, left=left):
                    folder = Path(tempfile.mkdtemp(dir=self.out.parent)) / name
                    (folder / "private").mkdir(parents=True)
                    if left == "leftover":
                        (folder / "leftover").write_text("no trial")
                    if left == "report":
                        (folder / "report.json").write_text(json.dumps(report_for(name)))
                    if left == "server_log":
                        (folder / "private/server.log").write_text("llama_model_loader: loaded meta data\n")
                    if left == "trial":
                        (folder / "private/task-0/job").mkdir(parents=True)
                    if refused:
                        with self.assertRaisesRegex(packet.PacketError, "run.json is missing beside"):
                            packet.saved_state(folder)
                    else:
                        self.assertIsNone(packet.saved_state(folder))
        folder = Path(tempfile.mkdtemp(dir=self.out.parent))
        (folder / "private/task-0/job").mkdir(parents=True)
        (folder / "private").chmod(0o100)  # a listing that fails: never taken as "nothing there"
        try:
            with self.assertRaisesRegex(packet.PacketError, "cannot list"):
                packet.saved_state(folder)
        finally:
            (folder / "private").chmod(0o700)
        for saved in ({"state": "running"}, {"complete": "yes"}, {}, None, []):
            (folder / "run.json").write_text(json.dumps(saved))
            with self.assertRaisesRegex(packet.PacketError, "no checkpoint state"):
                packet.saved_state(folder)


    def test_one_entry_that_cannot_be_judged_never_makes_a_step_look_empty(self):
        """listing105: an unrelated file goes away between its listing and its stat, in the first or a later listing of
        an intact step. The step is not moved aside and started afresh."""
        name, done, real = "strong-agent-native", {"state": "complete", "stopped_by": None}, os.scandir
        for which in (1, 2):
            with self.subTest(listing=which):
                shutil.rmtree(self.out, ignore_errors=True)
                folder = self.out / name
                (folder / "private/task-0/job/trial-0").mkdir(parents=True)
                (folder / "private/task-0/job/trial-0/result.json").write_text('{"verifier_result": {"rewards": {"reward": 1}}}')
                (folder / "private/server.log").write_text("one reply")
                (folder / "run.json").write_text(json.dumps({"complete": False, "attempts": 1, "wall_seconds": 100}))
                (folder / "report.json").write_text('{"state": "incomplete"}')
                (folder / "disposable.tmp").touch()
                listings = []

                @contextlib.contextmanager
                def listed(at):
                    with real(at) as entries:
                        if at == folder:  # noqa: B023
                            listings.append(1)

                        def live():
                            for entry in entries:
                                if at == folder and entry.name == "disposable.tmp" and len(listings) == which:  # noqa: B023
                                    (folder / "disposable.tmp").rename(self.out / "gone")  # noqa: B023
                                yield entry
                        yield live()
                step = StepTests("measure")
                step.out = self.out
                with mock.patch.object(packet.os, "scandir", listed), self.assertRaisesRegex(packet.PacketError, "cannot list"):
                    step.measure(name, [step.broken("server_exited"), done])
                self.assertEqual((len(listings), (self.out / "gone").exists()), (which, True), "the entry went away in that listing")
                self.assertFalse((self.out / (name + ".unfinished-1")).exists(), "the intact step stays where it is")
                self.assertTrue((folder / "run.json").is_file())

    def test_a_link_is_refused_and_never_followed_or_skipped(self):
        """listing105: an attempt that is a link, as the only evidence, must not pass for "nothing there"."""
        name = "strong-agent-native"
        elsewhere = self.out.parent / "elsewhere"
        (elsewhere / "task-0/job/trial-0").mkdir(parents=True)
        (elsewhere / "run.json").write_text(json.dumps({"complete": False, "attempts": 1, "wall_seconds": 100}))
        folder = self.out / name
        (folder / "private").mkdir(parents=True)
        (folder / "private/task-0").symlink_to(elsewhere / "task-0", target_is_directory=True)
        with self.assertRaisesRegex(packet.PacketError, "is a link"):
            packet.saved_state(folder)
        step = StepTests("measure")
        step.out = self.out
        with self.assertRaisesRegex(packet.PacketError, "is a link"):
            step.measure(name, [{"state": "complete", "stopped_by": None}])
        self.assertFalse((self.out / (name + ".unfinished-1")).exists())
        (folder / "private/task-0").unlink()
        self.assertIsNone(packet.saved_state(folder), "without the link nothing of the step is there")
        (folder / "run.json").symlink_to(elsewhere / "run.json")
        with self.assertRaisesRegex(packet.PacketError, "not a regular file"):
            packet.saved_state(folder)
        shutil.rmtree(folder)
        folder.symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaisesRegex(packet.PacketError, "not a folder"):
            packet.saved_state(folder)

    def test_the_checkpoint_is_read_once_per_round(self):
        """What decides to go on also decides how: two reads could disagree."""
        name, done = "strong-agent-native", {"state": "complete", "stopped_by": None}
        step = StepTests("measure")
        step.out = self.out
        with mock.patch.object(packet, "saved_state", wraps=packet.saved_state) as read:
            asked, _ = step.measure(name, [step.broken("server_exited"), done])
        self.assertEqual(([resume for resume, *_rest in asked], read.call_count), ([False, True], 2))


class UnknownSpendTests(PacketCase):
    def test_the_server_logs_own_total_counts_against_the_token_budget(self):
        """whole103: 4,000,001 logged against a budget of 4,000,000, with the tries' total far below it."""
        name = "strong-agent-native"
        cap = packet.settings(name, "cuda")["limits"]["total_output_tokens"]
        for logged, unlogged, verdict in ((cap, 0, "accepted"), (cap + 1, 0, "more output tokens were used than allowed"),
                                          (cap - 100, 100, "accepted"), (cap - 100, 101, "more output tokens were used than allowed"),
                                          (None, 0, "the server log's own token total is not known")):
            with self.subTest(logged=logged, unlogged=unlogged):
                whole = agent_report(name)
                whole["summary"].update(server_log_output_tokens=logged, unlogged_tokens_at_most=unlogged)
                self.assertEqual(self.problem(name, whole), verdict)
        cut = agent_report(name, change=lambda report: (report["trials"].__delitem__(slice(5, None)), report.update(state="incomplete", stopped_by="server_exited", wall_seconds=4000.0)))
        cut["summary"]["server_log_output_tokens"] = cap + 1
        record = {"devices": placed(name)[0], "gpu_memory_added_mb": placed(name)[1]}
        self.assertIsNone(packet.finished_tasks(name, record, cut, "cuda", SERVER), "nor do the finished tasks of a cut-off step count then")

    def lanes_own_report(self, name="strong-agent-native", stop_after=None):
        """The lane's own code runs the packet's own request and writes the report. Harbor, Docker and the model are stand-ins."""
        import test_agent_tasks as lane_tests
        case = lane_tests.AccountingTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        request, tasks = packet.request_for(name, {"server": str(case.work / "llama-server"), "server_sha256": SERVER}, "cuda", case.work), agent.chosen_tasks(agent.load_tasks(), "sample_12")
        (case.work / "llama-server").touch()
        real, done = case.trial_into, []

        def answered(job, **ending):
            log = case.work / "out/private/server.log"
            settings = {("temp" if key == "temperature" else key): value for key, value in lane.sampler(agent._as_panel(request)).items()}
            log.write_text((log.read_text() if log.exists() else "") + "sampler chain: logits -> top-k -> top-p -> temp-ext -> dist\nsampler params: %s |\nslot print_timing: id 0 | eval time = 1.0 ms / 5 tokens\n" % ", ".join("%s = %s" % item for item in settings.items()))
            real(job, **{**ending, "digest": tasks[len(done)]["digest"]})
            done.append(job)

        def counted(traffic):
            traffic.bridge, traffic.counted, traffic.looked, traffic.gone = case.work, (0, 0), 0.0, True
        with contextlib.ExitStack() as stack:
            for target, attribute, options in (
                    (case, "trial_into", {"new": answered}), (lane, "check_files", {}), (lane, "machine_sample", {"side_effect": lambda: {"system": "Linux", "pressure_level": 0 if stop_after is None or len(done) < stop_after else 4}}),
                    (agent, "image_bytes", {"return_value": 10**8}), (agent.Traffic, "new_task", {"new": counted}), (agent, "rated_mbit", {"return_value": 1000})):
                stack.enter_context(mock.patch.object(target, attribute, **options))
            _ran, (report,) = case.whole_runs(request, [], 1, seen=[{**seen("cuda", packet.settings(name, "cuda")["context_tokens"]), "vllm": None}], docker={"emulated": False, "architecture": "x86_64"},
                                             machines={"gpus": ["NVIDIA GeForce RTX 4090, 580.1"] * 2, "visible_gpus": packet.SETUPS[name.split("-")[0]]["gpus"]}, prepared=checked_harness("harbor"))
        return json.loads((case.work / "out/report.json").read_text()), report

    def test_the_packet_accepts_what_the_lane_really_writes(self):
        """The lane's report gained fields once, and the packet then refused every agent step. No test had the two meet."""
        saved, report = self.lanes_own_report()
        self.assertEqual(saved, json.loads(json.dumps(report)))
        self.assertEqual((saved["state"], saved["stopped_by"], saved["summary"]["graded"], saved["summary"]["token_limit_kept"]), ("complete", None, 12, True))
        self.assertEqual(self.problem("strong-agent-native", saved), "its times do not add up", "the stand-in reports 90 seconds a task and takes none")
        saved["wall_seconds"] = 2000.0  # the one value that is not the lane's
        self.assertEqual(self.problem("strong-agent-native", saved), "accepted")
        self.assertEqual((set(saved), set(saved["summary"])), (packet.AGENT_FIELDS, set(agent_report()["summary"])), "the fixture has the same fields")

    def test_the_finished_tasks_of_a_stopped_lane_are_read_too(self):
        name = "strong-agent-native"
        saved, _report = self.lanes_own_report(name, stop_after=5)
        self.assertEqual((saved["state"], saved["stopped_by"]), ("incomplete", "memory_pressure_critical"))
        record = {"devices": placed(name)[0], "gpu_memory_added_mb": placed(name)[1]}
        saved["wall_seconds"] = 2000.0  # as above
        self.assertEqual(len(packet.finished_tasks(name, record, saved, "cuda", SERVER)["trials"]), saved["summary"]["graded"])
        saved["protocol"]["harness"]["retries"] = 99
        self.assertIsNone(packet.finished_tasks(name, record, saved, "cuda", SERVER))

    def test_other_conditions_than_the_packets_are_refused(self):
        """WD-308: the record of the conditions was in the report, and nobody read it."""
        name = "strong-agent-native"
        record = {"devices": placed(name)[0], "gpu_memory_added_mb": placed(name)[1]}

        def cut(report):
            del report["trials"][5:]
            report.update(state="incomplete", stopped_by="server_exited", wall_seconds=4000.0)
        pi = {"name": "pi", "version": "1.10.0", "shown_model_name": "m"}
        for path, value in ((("protocol",), None), (("protocol",), {}), (("protocol", "rehearsal"), True), (("protocol", "agent", "name"), "pi"), (("protocol", "agent", "version_seen"), None), (("protocol", "benchmark", "tasks"), []),
                            (("protocol", "benchmark", "commit"), "0" * 40), (("protocol", "harness", "retries"), 99), (("protocol", "load", "another_benchmark_at_the_start"), True), (("protocol", "load", "another_benchmark_at_the_start"), None),
                            (("protocol", "network", "private_addresses"), "allowed"), (("protocol", "retries", "ended_tries_per_trial_at_most"), 3), (("protocol", "retries", "tries_started"), 13), (("protocol", "context", "reply_limit_asked"), 1),
                            (("protocol", "sampler", "seen_in_the_servers_log"), None), (("protocol", "turns", "taken"), None), (("protocol", "something_new"), 1), (("agent",), pi), (("agent",), None)):
            with self.subTest(path=path, value=value):
                whole, part = agent_report(name), agent_report(name, change=cut)
                self.assertEqual((self.problem(name, whole), len(packet.finished_tasks(name, record, part, "cuda", SERVER)["trials"])), ("accepted", 5))
                for report in (whole, part):
                    edit(*path, to=value)(report)
                self.assertIn("record of the conditions" if path[0] == "protocol" else "not the run the packet asks for", self.problem(name, whole))
                self.assertIsNone(packet.finished_tasks(name, record, part, "cuda", SERVER))
        rehearsed = agent_report(name, change=edit("identity", "rehearsal", to=True))
        self.assertTrue(rehearsed["protocol"]["rehearsal"])
        self.assertIn("record of the conditions", self.problem(name, rehearsed))
        unseen = agent_report(name, change=lambda report: [row.pop("agent_started") for row in report["trials"]])
        self.assertIn("no valid measurements", self.problem(name, unseen))

        def nobody(report):
            report["trials"][:] = [{**report["trials"][0], **UNANSWERED, "agent_started": None}]
            report.update(state="incomplete", stopped_by="server_exited")
        nameless = agent_report(name, change=nobody)
        self.assertIn("nothing shows which agent ran", packet.agent_problem(name, nameless, "cuda", SERVER, cut_off=True))

        def silent(report):
            for row in report["trials"]:
                row.update(ending="out_of_time", passed=False, server_output_tokens=0, output_tokens=None, input_tokens=None, turns=1)
        unread = agent_report(name, change=silent)  # every task ran out of time before the log could show a sampler
        self.assertIsNone(unread["protocol"]["sampler"]["seen_in_the_servers_log"])
        self.assertIn("nothing shows which agent ran, or with which sampler", self.problem(name, unread))

    def test_a_harness_that_was_not_checked_or_is_not_the_pinned_one_is_refused(self):
        """WD-308: with the right lock digest, a report could name another version, no package or no checked file."""
        for name in ("strong-agent-native", "strong-ifbench-native", "strong-mmlu-native"):
            package, said = report_for(name)["identity"]["harness"]["packages"][0], lambda report: report["identity"]["harness"]  # noqa: E731
            for label, change in (("another version", lambda one: one["packages"].__setitem__(0, {**package, "version": "0.0.1"})), ("another package", lambda one: one["packages"].__setitem__(0, {**package, "name": "x"})),  # noqa: B023
                                  ("no packages", lambda one: one.update(packages=[])), ("a package more", lambda one: one["packages"].append(package)), ("not a list", lambda one: one.update(packages=None)),  # noqa: B023
                                  ("no file", lambda one: one["packages"][0].update(files_verified=0)), ("a flag as a number", lambda one: one["packages"][0].update(files_verified=True)), ("no number", lambda one: one["packages"][0].pop("files_verified")),
                                  ("another name", lambda one: one.update(name="other")), ("a field more", lambda one: one.update(note="x")), ("another lock", lambda one: one.update(lock_sha256="x"))):
                with self.subTest(name=name, label=label):
                    self.assertIn("another version of the code or the harness", self.problem(name, report_for(name, change=lambda report: change(said(report)))))  # noqa: B023
            for path in (("runner", "version"), ("runner", "code_sha256" if "-agent-" in name else "lane_sha256")):
                self.assertIn("another version of the code or the harness", self.problem(name, report_for(name, change=edit("identity", *path, to="0.0.1"))))

    def test_a_task_that_contradicts_itself_or_shows_another_agent_is_refused(self):
        name, wrong = "strong-agent-native", "no valid measurements"
        for change, said in (({"harbor_wrote": 0}, wrong), ({"harbor_wrote": True}, wrong), ({"harbor_wrote": None}, wrong), ({"agent_started": None}, wrong), ({"agent_started": 1}, wrong), ({"agent_out_of_time": True}, wrong), ({"agent_out_of_time": None}, wrong),
                             ({"tests_lost_to": "package_lock"}, wrong), ({"never_asked": True}, wrong), ({"unreadable_replies": -1}, wrong), ({"unreadable_replies": None}, "accepted"),
                             ({"harbor_wrote": 1.0}, "accepted"), ({"context_summaries": None}, "accepted"), ({"context_summaries": -1}, "a shape the lane does not write"),
                             *(({key: None}, "a shape the lane does not write") for key in ("gate", "failed_replies", "last_stop_reason", "last_reply_empty", "late_replies", "tests_began_at"))):
            with self.subTest(change=change):
                self.assertIn(said, self.problem(name, agent_report(name, change=lambda report: report["trials"][0].update(change))))  # noqa: B023

    def test_a_grade_that_its_tests_do_not_bear_out_is_refused(self):
        """WD-321. The lane gives none, and shows the try with what Harbor wrote and what the tests listed."""
        name, listed = "strong-agent-native", test_counts(True)
        for counts, said in ((listed, "accepted"), ({**listed, "tests": 5, "skipped": 1}, "accepted"), (None, "contradict"), ({"tests": 4}, "contradict"), ({**listed, "tests": 0, "passed": 0}, "contradict"),
                             ({**listed, "passed": 3, "failed": 1}, "contradict"), ({**listed, "passed": 0, "skipped": 4}, "contradict"), ({**listed, "tests": -1}, "contradict"), ({**listed, "passed": True}, "contradict")):
            with self.subTest(passed=counts):
                self.assertIn(said, self.problem(name, agent_report(name, change=edit("trials", 0, "test_counts", to=counts))))
        # Beside a 0 the counts prove nothing, but each is still a number or unknown.
        failed = test_counts(False)
        for counts, rows, said in ((dict.fromkeys(listed, 0), None, "accepted"), ({**dict.fromkeys(listed), "tests": 0}, None, "accepted"), (dict.fromkeys(listed), None, "contradict"), (failed, failed, "accepted"),
                                   ({**failed, "failed": -1}, failed, "contradict"), ({**failed, "failed": "1"}, failed, "contradict"), ({**failed, "failed": True}, failed, "contradict"),
                                   (failed, {**failed, "failed": -1}, "contradict"), (failed, {**failed, "failed": None}, "contradict"), (failed, {**failed, "failed": 1.0}, "contradict")):
            with self.subTest(failed=counts, rows=rows):
                report = agent_report(name, change=edit("trials", 1, "test_counts", to=counts))
                report["trials"][1]["test_rows"] = rows
                self.assertIn(said, self.problem(name, report))
        for rows in (test_counts(False), {**listed, "tests": 5}, {**listed, "passed": -4}, {"tests": 4}, None, "x"):
            with self.subTest(rows=rows):
                self.assertIn("contradict", self.problem(name, agent_report(name, change=edit("trials", 0, "test_rows", to=rows))))
        report = agent_report(name)
        del report["trials"][1]["test_rows"]
        self.assertIn("contradict", self.problem(name, report))

        def withheld(added=(), **changed):
            def cut(made):
                made["trials"][5:] = [{**made["trials"][5], "status": "ungraded", "passed": None, "ending": agent.NO_PASS_SHOWN, "harbor_wrote": 1, "agent_out_of_time": False,
                                       "test_counts": dict.fromkeys(listed, 0), "test_rows": dict.fromkeys(listed, 0), **changed}]
                made.update(state="incomplete", stopped_by="server_exited", wall_seconds=2300.0)
            made = agent_report(name, change=cut)
            made["trials"][5].update(added)  # afterwards, because the fixture leaves counts away where the lane writes none
            return packet.agent_problem(name, made, "cuda", SERVER, cut_off=True)
        self.assertIsNone(withheld())
        for ending in ("tests_did_not_start", "error:VerifierTimeoutError"):  # the lane writes no counts beside these
            late = None if ending.startswith("error") else False
            for added in ({}, {"test_counts": listed}, {"test_rows": listed}, {"test_counts": None}):
                with self.subTest(ending=ending, added=added):
                    self.assertIs(withheld(added, ending=ending, harbor_wrote=0, agent_out_of_time=late) is None, not added)
        self.assertIsNone(withheld(agent_out_of_time=True))
        self.assertIsNone(withheld(test_counts=listed), "the counts name a pass and the rows do not")
        for wrong in ({"test_counts": listed, "test_rows": listed}, {"harbor_wrote": 0}, {"harbor_wrote": None}, {"test_counts": None}):
            with self.subTest(withheld=wrong):
                self.assertIsNotNone(withheld(**wrong))

    def test_a_deadline_that_ran_on_without_the_agent_is_no_grade(self):
        """The lane gives none, and the packet accepts none. Harbor's own tolerance is 30 seconds."""
        name = "strong-agent-native"
        (task, *_), limits = agent.chosen_tasks(agent.load_tasks(), packet.settings(name, "cuda")["tasks"]), packet.settings(name, "cuda")["limits"]
        most = task["agent_seconds"] * limits["time_multiplier"] + agent.SLEEP_ALLOWED
        for ending, seconds, sound in (("out_of_time", most - 0.000001, True), ("out_of_time", most, False), ("finished", most, True)):
            with self.subTest(ending=ending, seconds=seconds):
                def late(made):
                    made["trials"][0].update(ending=ending, agent_seconds=seconds)  # noqa: B023
                    made["wall_seconds"] += seconds  # noqa: B023
                self.assertEqual(self.problem(name, agent_report(name, change=late)) == "accepted", sound)
        for changed, sound in (({}, True), ({"harbor_wrote": 1}, True), ({"agent_out_of_time": False}, False), ({"harbor_wrote": None}, False),
                               ({"agent_seconds": 1000.0}, False), ({"harbors_clock_seconds": None}, False), ({"harbors_clock_seconds": 29}, False)):
            with self.subTest(changed=changed):
                def cut(made):
                    made["trials"][5:] = [{**made["trials"][5], "status": "ungraded", "passed": None, "ending": agent.TIME_RAN_ON, "harbor_wrote": 0, "agent_out_of_time": True, "agent_seconds": None, "harbors_clock_seconds": 30000.0, **changed}]  # noqa: B023
                    made.update(state="incomplete", stopped_by="server_exited", wall_seconds=4000.0)
                self.assertIs(packet.agent_problem(name, agent_report(name, change=cut), "cuda", SERVER, cut_off=True) is None, sound)

    def test_a_step_with_unread_requests_gives_no_partial_evidence(self):
        """WD-327. The lane names no totals then, and nothing can be forecast from it."""
        name = "strong-agent-native"

        def cut(made):
            made["trials"][5:] = []
            made.update(state="incomplete", stopped_by="server_log_could_not_be_read")
        report = agent_report(name, change=cut)
        self.assertIsNone(packet.agent_problem(name, report, "cuda", SERVER, cut_off=True))
        report["summary"].update(output_tokens=None, unlogged_tokens_at_most=None, token_limit_kept=None)
        self.assertEqual(packet.agent_problem(name, report, "cuda", SERVER, cut_off=True), "the summary does not match its tasks")

    def test_a_task_has_no_more_tries_than_there_were_starts(self):
        name = "strong-agent-native"
        first = agent_report(name)["trials"][0]
        failed = {**first, "status": "ungraded", "passed": None, "ending": "error:RuntimeError", "agent_out_of_time": None, **UNANSWERED}
        for starts, said in ((3, "accepted"), (2, "in a shape the lane does not write")):
            report = interrupted(agent_report(name, set_aside=[failed]), first["task"], 60.0, 60)
            report["attempts"] = starts
            report["wall_seconds"] += 1000.0
            with self.subTest(starts=starts):
                self.assertIn(said, self.problem(name, report))

    def test_a_deadline_and_an_error_exclude_each_other(self):
        name = "strong-agent-native"
        first = agent_report(name)["trials"][0]
        failed = {**first, "status": "ungraded", "passed": None, "ending": "error:RuntimeError", "agent_out_of_time": None, **UNANSWERED}

        def said(**changed):
            report = agent_report(name, set_aside=[{**failed, **changed}])
            report["wall_seconds"] += 1000.0
            return self.problem(name, report)
        self.assertEqual(said(), "accepted")
        for wrong in ({"agent_out_of_time": False}, {"agent_out_of_time": True, "never_asked": True}, {"ending": "no_result", "agent_out_of_time": True, "never_asked": True},
                      {"ending": packet.agent.NO_REPLY, "agent_out_of_time": True, "never_asked": True}):
            with self.subTest(wrong=wrong):
                self.assertIn("contradict", said(**wrong))
        self.assertIn("contradict", self.problem(name, agent_report(name, change=edit("trials", 0, "requests_begun", to=0))), "a grade for a task that nobody asked")

    def test_failed_pulls_that_cannot_have_happened_are_refused(self):
        name = "strong-agent-native"
        own = {packet.agent._pinned(task) for task in packet.agent.chosen_tasks(packet.agent.load_tasks(), packet.settings(name, "cuda")["tasks"])}
        image, held = sorted(own)[0], packet.agent.PULL_AHEAD

        def problem(failed, moved, starts):
            def cut(made):
                made["trials"][5:] = []
                made.update(state="incomplete", stopped_by="a_task_image_could_not_be_fetched", wall_seconds=2300.0)
                made["traffic"].update(bytes=moved, failed_pulls=failed)
            report = agent_report(name, change=cut)
            report["attempts"] = starts
            return packet.agent_problem(name, report, "cuda", SERVER, cut_off=True)
        for good in (({image: 1}, held, 1), ({image: 1, packet.agent.guard_image(): 1}, 2 * held, 2)):
            self.assertIsNone(problem(*good), good)
        for wrong in (({"banana": 1}, held, 1), ({image: 1}, held - 1, 1), ({image: 2}, 2 * held, 1), ({image: 0}, held, 1), ({}, held, 1)):
            with self.subTest(wrong=wrong):
                self.assertIn("traffic", problem(*wrong) or "")

    def test_a_try_without_a_grade_that_contradicts_itself_is_refused(self):
        name, wrong = "strong-agent-native", "ungraded try has no valid"
        first = dict(UNANSWERED, task=agent_report(name)["trials"][0]["task"], trial=0, agent_seconds=5.0, setup_seconds=1.0, test_seconds=1.0)
        late = {"ending": "out_of_time", "agent_out_of_time": True, "never_asked": True}
        for change, said in (({}, "accepted"), ({"harbor_wrote": 1}, "accepted"), (late, "accepted"), ({**late, "turns": 1, "requests_begun": 0}, "accepted"),
                             ({"turns": 1, "replies_without_an_end": 1}, "accepted"), ({"ending": agent.AFTER_ITS_WORK, "agent_out_of_time": None}, "accepted"), ({"ending": "error"}, "accepted"),
                             ({"ending": "out_of_time", "agent_out_of_time": False}, wrong), ({"ending": "out_of_time", "agent_out_of_time": True}, "should have counted"), ({"ending": "finished"}, "should have counted"),
                             ({"ending": "banana"}, wrong), ({"ending": "error:a b"}, wrong), ({**late, "never_asked": 1}, wrong), ({**late, "replies_without_an_end": 1}, "should have counted"), ({**late, "turns": 1, "requests_begun": 0, "replies_without_an_end": 1}, wrong), ({"turns": 0, "replies_without_an_end": 1}, "should have counted"), ({**late, "turns": 1}, "should have counted"), ({"never_asked": True}, wrong), ({"requests_begun": 0}, wrong),
                             ({"requests_begun": 1, **late}, wrong), ({"tests_lost_to": "x", "ending": "tests_did_not_start"}, wrong), ({"tests_lost_to": "package_lock"}, wrong),
                             ({"agent_started": False}, wrong), ({"agent_started": False, "turns": None, "agent_seconds": None}, "accepted"), ({"replies_without_an_end": 0}, "allowance"), ({"turns": 1, "replies_without_an_end": 2}, "allowance")):
            with self.subTest(change=change):
                self.assertIn(said, self.problem(name, agent_report(name, set_aside=[{**first, **change}])))
        # Its tests were over, so the lane never runs such a task again.
        for more in ({}, {"agent_out_of_time": None}, {"agent_started": False, "turns": None, "agent_seconds": None}):
            for counts in (test_counts(False), dict.fromkeys(test_counts(True), 0)):
                with self.subTest(no_pass=more, counts=counts):
                    shown = {**first, "ending": agent.NO_PASS_SHOWN, "harbor_wrote": 1, "agent_out_of_time": False, "test_counts": counts, "test_rows": counts, **more}
                    self.assertEqual(self.problem(name, agent_report(name, set_aside=[shown])), "a try was set aside that should have counted")
        for change, said in (({}, "accepted"), ({"turns_at_least": 3}, "accepted"), ({"harbor_wrote": 1}, wrong), ({"agent_out_of_time": True}, wrong), ({"never_asked": True}, wrong), ({"tests_lost_to": "package_lock"}, wrong)):
            with self.subTest(interrupted=change):
                report = interrupted(agent_report(name), first["task"], 60.0, 0)
                report["set_aside"][0].update(change)
                report["summary"]["turns_at_least"] += change.get("turns_at_least", 0)
                self.assertIn(said, self.problem(name, report))

    def test_counts_over_a_whole_run_that_the_lane_cannot_write_are_refused(self):
        name, shape = "strong-agent-native", "a shape the lane does not write"
        again = dict(UNANSWERED, task=agent_report(name)["trials"][0]["task"], trial=0, agent_seconds=5.0, setup_seconds=1.0, test_seconds=1.0)
        self.assertIn(shape, self.problem(name, agent_report(name, set_aside=[again], change=edit("attempts", to=1))), "nothing is run again within one start")
        report = interrupted(interrupted(agent_report(name), again["task"], 60.0, 0), again["task"], 60.0, 0)
        self.assertEqual(self.problem(name, report), "accepted")
        report["attempts"] = 2
        self.assertIn(shape, self.problem(name, report), "a start leaves one interrupted try at most, and the last one finished the run")
        report = agent_report(name)
        report["summary"]["server_log_output_tokens"] -= 1
        self.assertIn("summary does not match", self.problem(name, report), "each try was counted from that same log")

    def test_an_agent_that_received_more_than_the_log_shows(self):
        """The run stands within its limit, and no token total or forecast is made of it. Over the limit it does not stand."""
        name = "strong-agent-native"
        for received, said in ((70, "accepted"), (packet.AGENT["total_output_tokens"], "more output tokens")):
            report = interrupted(agent_report(name), agent_report(name)["trials"][0]["task"], 60.0, 60)
            report["set_aside"][0]["output_tokens_at_least"] = received
            report["summary"]["output_tokens_at_least"] += received
            report["summary"]["token_limit_kept"] = None if said == "accepted" else False
            with self.subTest(received=received):
                self.assertIn(said, self.problem(name, report))
        report["set_aside"][0]["output_tokens_at_least"] = 70
        cost = packet.cost(name, report)
        self.assertEqual((cost["output_tokens_per_task"]["total"], cost["seconds_per_task"]["total"] is None), (None, False))
        self.assertIn("than the server's log shows", packet.forecast_agent(name, report)["withheld"])
        # A step that was cut off: a try without a grade does not take the graded tasks with it, and its tokens are still no total.
        for received in (50, 5):
            def cut(made, received=received):
                made["trials"][5:] = [dict(made["trials"][5], status="ungraded", passed=None, ending="error:VerifierTimeoutError", agent_out_of_time=None,
                                           output_tokens=received, server_output_tokens=5)]
                made.update(state="incomplete", stopped_by="server_exited", wall_seconds=2300.0)
            report = agent_report(name, change=cut)
            report["summary"]["token_limit_kept"] = True if received == 5 else None
            part = packet.finished_tasks(name, {"devices": placed(name)[0], "gpu_memory_added_mb": placed(name)[1]}, report, "cuda", SERVER)
            with self.subTest(cut_off=received):
                self.assertEqual((len(part["trials"]), packet.log_is_short(part)), (5, received == 50))
                found = packet.forecast_finished(name, part)
                self.assertEqual((found["output_tokens"] is None, found["hours"]["expected"] > 0), (received == 50, True))

    def test_a_run_that_was_stopped_right_after_its_last_grade_has_no_score_and_is_still_read(self):
        name = "strong-agent-native"
        report = agent_report(name, change=lambda made: made.update(state="incomplete", stopped_by="wall_time_limit"))
        self.assertIsNotNone(report["summary"]["rate"])
        self.assertIsNotNone(packet.agent_problem(name, report, "cuda", SERVER, cut_off=True), "the lane writes no score for it")
        report["summary"].update(passed=None, passed_in_time=None, rate=None, wilson_95=None)
        self.assertIsNone(packet.agent_problem(name, report, "cuda", SERVER, cut_off=True))

    def test_an_agent_step_does_not_start_if_the_running_programs_cannot_be_listed(self):
        """Its report would say that nobody knows whether another server ran, and that is refused after hours of work."""
        work, spent = self.out.parent / "steps", []
        work.mkdir()
        with mock.patch.object(lane, "competing_benchmark", return_value=None), mock.patch.object(agent, "run", side_effect=lambda *_args, **_more: spent.append(1)), \
                self.assertRaisesRegex(packet.PacketError, r"running programs \(ps\)"):
            packet.measure(work, "strong-agent-native", {"server": "x", "server_sha256": SERVER, **{setup: "x" for setup in packet.SETUPS}}, "cuda", {"timed_out": False})
        self.assertEqual(spent, [])

    def test_what_a_report_says_of_its_token_limit_follows_from_its_counts(self):
        name = "strong-agent-native"
        for kept in (False, None, 1):
            wrong = agent_report(name)
            wrong["summary"]["token_limit_kept"] = kept
            self.assertIn("summary does not match", self.problem(name, wrong))

    def test_a_stop_with_unknown_spend_or_a_differing_log_total_gives_no_cost(self):
        name = "strong-agent-native"
        record = {"devices": placed(name)[0], "gpu_memory_added_mb": placed(name)[1]}
        for reason, kept in (("server_exited", True), ("memory_pressure_critical", True), ("server_log_could_not_be_read", False),
                             ("output_tokens_unknown", False), ("a_trial_could_not_be_read", False)):
            with self.subTest(reason=reason):
                def cut(report):
                    del report["trials"][5:]
                    report.update(state="incomplete", stopped_by=reason, wall_seconds=4000.0)  # noqa: B023
                self.assertEqual(packet.finished_tasks(name, record, agent_report(name, change=cut), "cuda", SERVER) is not None, kept)
        whole = agent_report(name)
        whole["summary"]["server_log_output_tokens"] = whole["summary"]["server_output_tokens"]
        self.assertEqual(self.problem(name, whole), "accepted")
        self.assertIn("hours", packet.forecast_agent(name, whole))
        whole["summary"]["server_log_output_tokens"] += 19
        self.assertEqual(self.problem(name, whole), "accepted", "the report stands; only its cost figures go")
        self.assertIn("withheld", packet.forecast_agent(name, whole))
        self.assertIsNone(packet.cost(name, whole)["output_tokens_per_task"]["total"])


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
                self.assertEqual(packet.checked(name, packet.evidence(self.out, name), load, {"accelerator": "cuda", "server_sha256": found["server_sha256"]}), "the server log shows no model load", "the stand-in server loads no weights, so it cannot pass as a GPU")


if __name__ == "__main__":
    unittest.main()
