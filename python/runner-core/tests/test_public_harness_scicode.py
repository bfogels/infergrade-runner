"""SciCode in the public benchmark lane, without Docker and without the harness.

test_public_harness_scicode_real.py builds the container and runs the real harness in it.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from infergrade import cli
from infergrade import public_harness as lane
from infergrade import public_harness_compare as compare
from infergrade import public_harness_scicode as scicode
import own_python

# Answers the few Docker commands Runner itself sends, and writes each one down.
FAKE_DOCKER = r'''#!%s
import json, os, sys
from pathlib import Path
state = Path(sys.argv[0]).with_name("docker.json")
now = json.loads(state.read_text())
now["calls"].append(sys.argv[1:])
state.write_text(json.dumps(now))
words = sys.argv[1:]
if now.get("down"): sys.exit("Cannot connect to the Docker daemon")
if words[:2] == ["image", "inspect"]:
    if not now["image"]: sys.exit("No such image")
    print(now["image"] + (" amd64" if "Architecture" in words[3] else ""))
elif words[0] == "info": print(json.dumps({"NCPU": now.get("cpus", 4), "MemTotal": now.get("memory", 16 * 2**30)}))
elif words[0] == "context": print("unix:///var/run/docker.sock")
elif words[0] == "ps" and now.get("stuck"): sys.exit("timeout")
elif words[0] == "ps": print("\n".join(now.get("running", [])))
elif words[0] == "run": print("c" * 64)
'''


def record(number, steps=2, untested=()):
    return {"problem_id": number, "required_dependencies": "import numpy as np", "sub_steps": [
        {"step_number": "%s.%d" % (number, n + 1), "function_header": "def f%d():" % n, "test_cases": [] if n in untested else ["assert f%d() == target" % n]}
        for n in range(steps)]}


def tested(step, says=scicode._LOADED + "\n", code="def f(): pass"):
    """One test run as Inspect logs it: the command quoted for a shell, and what it printed."""
    words = ["python", "-c", code + "\nfrom process_data import process_hdf5_to_tuple\ntargets = process_hdf5_to_tuple('%s', 1)" % step]
    return {"event": "sandbox", "action": "exec", "cmd": " ".join(map(shlex.quote, words)), "output": says, "result": 0}


def sample(number, grades=(1.0, 1.0), untested=(), **changes):
    """A finished problem as Inspect logs it. Long texts sit in `attachments`, as in the real log."""
    meta = record(number, len(grades), untested)
    messages, events, attachments = [{"role": "system", "content": "rules"}, {"role": "user", "content": number}], [], {}
    for n in range(len(grades)):
        reply = "```python\ndef f%d(): return %d\n```" % (n, n)
        attachments["h%d" % n] = reply
        messages += [{"role": "user", "content": "step %d" % n}, {"role": "assistant", "content": reply, "id": "m%d" % n}]
        events.append({"event": "model", "output": {"choices": [{"message": {"id": "m%d" % n, "content": "attachment://h%d" % n}, "stop_reason": "stop"}],
                                                    "usage": {"input_tokens": 10 * (n + 1), "output_tokens": 20 + n}, "time": 0.5}})
    value = {"%s.%d" % (number, n + 1): grade for n, grade in enumerate(grades)}
    events += [{"event": "sandbox", "action": "write_file", "file": "test_data.h5"}] + [tested(step) for step in value]
    return dict({"id": number, "input": number, "target": "", "metadata": meta, "messages": messages, "events": events, "attachments": attachments,
                 "output": events[len(grades) - 1]["output"], "model_usage": {"m": {"output_tokens": sum(20 + n for n in range(len(grades)))}}, "total_time": 9.5,
                 "scores": {"verify": {"value": value, "explanation": "The following code was executed:\n"}}}, **changes)


def panel_of(samples):
    return {"panel_id": "scicode-6-v1", "benchmark": "scicode", "harness": "inspect", "task": "inspect_evals/scicode", "task_args": scicode.TASK_ARGS,
            "item_ids": [s["id"] for s in samples], "item_sha256": [scicode.record_digest(s) for s in samples], "sent_sha256": [scicode.sent_digest(s["messages"]) for s in samples]}


def log_of(samples, **evaluation):
    used = {"sandbox": {"type": "docker", "config": str(scicode._resources() / "compose.yaml")},
            "task_args": {"provide_scientific_background": True, "timeout": 300, "include_dev_set": False}}
    values = [list(s["scores"]["verify"]["value"].values()) for s in samples if s["scores"]]
    return {"status": "success", "eval": dict(used, **evaluation), "samples": samples, "results": {"scores": [{"metrics": {
        "total_subproblems_solved": {"value": sum(map(sum, values))}, "total_main_problems_solved": {"value": sum(min(v) == 1 for v in values)}}}]}}


class DefinitionTests(unittest.TestCase):
    def test_the_container_is_built_from_fixed_parts_only(self):
        folder = scicode._resources()
        build, lock = (folder / "Dockerfile").read_text(), (folder / "requirements.lock.txt").read_text()
        self.assertEqual(re.findall(r"(?m)^FROM .*$", build), ["FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf"])
        self.assertIn("--no-deps --only-binary :all: --require-hashes -r /opt/scicode/requirements.lock.txt", build)
        self.assertNotRegex(build, r"(?m)^(ADD|# syntax)|https?://|apt")
        packages = dict(re.findall(r"(?m)^([\w.-]+)==([\w.]+) \\$", lock))
        self.assertEqual(len(packages), len(re.findall(r"(?m)^\S", lock)), "every package needs a version and hashes")
        self.assertLess(tuple(map(int, packages["scipy"].split("."))), (1, 14), "newer SciPy has no `simps`")
        self.assertLessEqual({"numpy", "scipy", "sympy", "h5py", "matplotlib"}, set(packages))
        pins = scicode.load_pins()
        self.assertEqual(set(pins["contents_sha256"]), {"amd64", "arm64"})
        for url in [pin["url"] for pin in pins["data"].values()] + [pins["authors_modules"]["base_url"]]:
            self.assertRegex(url, r"^https://(raw\.githubusercontent\.com/scicode-bench/SciCode|huggingface\.co/datasets/xantheocracy/scicode-mirror/resolve)/[0-9a-f]{40}/")

    def test_model_code_gets_nothing_from_this_machine(self):
        lines = [line.strip() for line in (scicode._resources() / "compose.yaml").read_text().splitlines()]
        for line in ("network_mode: none", "read_only: true", "cap_drop: [ALL]", 'security_opt: ["no-new-privileges:true"]', 'user: "65534:65534"', "pull_policy: never",
                     "cpus: %d" % scicode._CPUS, "mem_limit: 8g", "memswap_limit: 8g", "pids_limit: 512"):
            self.assertIn(line, lines)
        text = "\n".join(lines)
        for word in ("volumes", "privileged", "cap_add", "environment", "env_file", "secrets", "devices", "ports", "docker.sock", "unsafe"):
            self.assertNotIn(word, text)

    def test_a_changed_file_in_the_container_needs_new_pins(self):
        """If this fails, take new `contents_sha256` values for both processor types from the SciCode Container workflow first."""
        built_from = {
            "Dockerfile": "49982ff0e93f98c83e2589331ac0f25044155686fbd88de8b1bbaa3aed068587",
            "requirements.lock.txt": "d875554f6a77d5b55fac7943a2f51b518b0738d5da7dffda2d8eea80b66f923b",
            "sitecustomize.py": "338541b5c07ec2c094423703821e6463a20f490954635056bbb049f674dbab3c"}
        self.assertEqual({name: lane._sha256_file(scicode._resources() / name) for name in built_from}, built_from)
        self.assertEqual(scicode.load_pins()["contents_sha256"], {
            "amd64": "23c5d0c0fb158d4d7634834943d22017478e49d00691b3390b2b073273bf9ceb", "arm64": "f49b87c33a454e70ca8f47d0be10f64014de6b2ce312d2bf65a6f72eead454fd"})

    def test_the_sign_that_tests_were_reached_changes_no_ending(self):
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "process_data.py").write_text("x = 1")
            places = {"PYTHONPATH": "%s:%s" % (scicode._resources(), temporary), "PYTHONDONTWRITEBYTECODE": "1"}
            for code, status, said in (("from process_data import x", 0, True), ("exit()", 0, False), ("import unittest\nunittest.main(argv=['x', '-h'])", 0, False),
                                       ("import os\nos._exit(0)", 0, False), ("exit(3)", 3, False), ("from process_data import x\nassert False", 1, True),
                                       ("import os\nos.close(1)\nfrom process_data import x", 0, False)):
                with self.subTest(code):
                    done = subprocess.run([sys.executable, "-c", code], env=places, capture_output=True, text=True)
                    self.assertEqual((done.returncode, scicode._LOADED in done.stdout, scicode._LOADED in done.stderr), (status, said, False))

    def test_any_change_to_the_definition_gives_another_container(self):
        with tempfile.TemporaryDirectory() as temporary:
            for path in scicode._resources().iterdir():
                (Path(temporary) / path.name).write_bytes(path.read_bytes())
            with mock.patch.object(scicode, "_resources", return_value=Path(temporary)):
                before = scicode.image()
                self.assertEqual(before, "infergrade-scicode:" + scicode.definition_sha256()[:12])
                (Path(temporary) / "compose.yaml").write_text("services: {}")
                self.assertNotEqual(scicode.image(), before)

    def test_the_two_panels_follow_their_written_rules_and_never_overlap(self):
        six, rest = lane.load_panel("scicode-6-v1"), lane.load_panel("scicode-59-v1")
        every = six["item_ids"] + rest["item_ids"]
        self.assertEqual((len(six["item_ids"]), len(rest["item_ids"]), len(set(every)), sum(six["steps"] + rest["steps"])), (6, 59, 65, 291))

        def ranked(ids, salt):
            return sorted(ids, key=lambda item: hashlib.sha256((salt + ":" + item).encode()).hexdigest())

        self.assertEqual(six["item_ids"], ranked(every, "scicode-6-v1")[:6])
        self.assertEqual(rest["item_ids"], ranked(rest["item_ids"], "scicode-59-v1"))
        for panel in (six, rest):
            self.assertEqual(panel["task_args"], scicode.TASK_ARGS)
            self.assertEqual(panel["headline"], lane.METRICS["scicode"][0])
            self.assertEqual([len(set(panel[key])) for key in ("item_sha256", "sent_sha256")], [len(panel["item_ids"])] * 2)
            self.assertEqual({Path(file["path"]).name: file["sha256"] for file in panel["dataset"]["files"]},
                             {name: pin["sha256"] for name, pin in scicode.load_pins()["data"].items()})

    def test_a_smaller_panel_can_be_the_first_problems_of_the_larger_one(self):
        whole = lane.load_panel("scicode-59-v1")
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(lane, "_resources", return_value=Path(temporary)):
            (Path(temporary) / "panels").mkdir()
            for name, value in (("scicode-59-v1", whole), ("part", {"panel_id": "part", "first_of": "scicode-59-v1", "count": 12})):
                (Path(temporary) / "panels" / (name + ".json")).write_text(json.dumps(value))
            part = lane.load_panel("part")
        self.assertEqual([part[key] for key in ("item_ids", "steps", "sent_sha256")], [whole[key][:12] for key in ("item_ids", "steps", "sent_sha256")])


class LogTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.logs = Path(temporary.name)
        self.samples = [sample("7", (1.0, 0.0)), sample("9", (1.0, 1.0, 1.0))]
        self.panel = panel_of(self.samples[::-1])

    def ingest(self, *samples, cap=100, **evaluation):
        (self.logs / "2026-01-01_a.json").write_text(json.dumps(log_of(list(samples), **evaluation)))
        return lane.ingest(self.logs, "m", self.panel, [], cap)

    def test_each_problem_has_one_outcome_with_every_step(self):
        items = self.ingest(*self.samples)
        self.assertEqual([(i["item_id"], i["status"], i["scores"]) for i in items],
                         [("9", "graded", {"subproblems": 3, "main_problem": 1.0}), ("7", "graded", {"subproblems": 1, "main_problem": 0.0})])
        self.assertEqual([(s["item_id"], s["output_tokens"], s["seconds"], s["finish_reason"], s["scores"]) for s in items[1]["steps"]],
                         [("7.1", 20, 0.5, "stop", {"passed": 1.0}), ("7.2", 21, 0.5, "stop", {"passed": 0.0})])
        self.assertEqual((items[1]["output_tokens"], items[1]["input_tokens"], items[1]["seconds"]), (41, 30, 1.0))
        self.assertEqual((items[1]["reply_tokens"], "scicode" in lane.MANY_REPLIES), ([20, 21], True), "totals here are not about one reply")
        self.assertEqual(lane.progress(self.logs, "m", self.panel), (2, 104))
        scores = lane.summarize(items, lane.METRICS["scicode"])["scores"]
        self.assertEqual((scores["subproblems"]["passed"], scores["subproblems"]["steps"], scores["subproblems"]["rate"]), (4, 5, 0.8))
        self.assertEqual((scores["main_problem"]["passed"], scores["main_problem"]["rate"]), (1, 0.5))
        self.assertIsNone(scores["subproblems"]["interval_95_by_problem"], "two problems cannot carry an interval")

    def test_anything_incomplete_is_counted_and_never_scores(self):
        bad = self.samples[0]
        cut = copy.deepcopy(bad)
        cut["messages"], cut["scores"] = cut["messages"][:-2], {}
        lost = copy.deepcopy(bad)
        del lost["scores"]["verify"]["value"]["7.2"]
        no_count = copy.deepcopy(bad)
        no_count["events"][0]["output"]["usage"] = None
        overflow = copy.deepcopy(bad)
        overflow["events"][1]["output"]["choices"][0]["stop_reason"] = "model_length"
        for label, samples, expected in (("missing", [], "missing"), ("twice", [bad, bad], "duplicated"), ("stopped after one step", [cut], "ungraded"),
                                         ("container failed", [dict(bad, error={"message": "x"})], "ungraded"), ("a step without a grade", [lost], "ungraded"),
                                         ("no token count", [no_count], "ungraded"), ("the conversation did not fit", [overflow], "ungraded"),
                                         ("never tested", [dict(bad, scores={})], "ungraded")):
            with self.subTest(label):
                items = self.ingest(self.samples[1], *samples)
                self.assertEqual([item["status"] for item in items], ["graded", expected])
                summary = lane.summarize(items, lane.METRICS["scicode"])
                self.assertEqual((summary["scores"], summary[expected]), (None, 1))

    def test_other_questions_tests_and_replies_are_refused(self):
        def changed(edit):
            copied = copy.deepcopy(self.samples[0])
            edit(copied)
            return copied

        for message, edit in (
                ("pinned problem", lambda s: s["metadata"]["sub_steps"][0]["test_cases"].clear()),
                ("pinned problem", lambda s: s["metadata"].update(required_dependencies="")),
                ("as the benchmark asks", lambda s: s["messages"][0].update(content="rules, and be brief")),
                ("as the benchmark asks", lambda s: s["messages"][2].update(content="step 0, with a hint")),
                ("as the benchmark asks", lambda s: s["messages"].insert(2, {"role": "user", "content": "hint"})),
                ("did not give", lambda s: s["messages"][3].update(content="```python\ndef f0(): return target\n```")),
                ("did not give", lambda s: s["events"].pop(0))):
            with self.subTest(message), self.assertRaisesRegex(lane.HarnessError, message):
                self.ingest(changed(edit))
        with self.assertRaisesRegex(lane.HarnessError, "never scheduled"):
            self.ingest(sample("8"))

    def test_cut_and_empty_replies_show_on_the_problem(self):
        cut = copy.deepcopy(self.samples[0])
        cut["events"][0]["output"]["choices"][0]["stop_reason"] = "max_tokens"
        cut["attachments"]["h1"] = cut["messages"][5]["content"] = ""
        item = self.ingest(cut)[1]
        self.assertEqual((item["status"], item["hit_token_cap"], item["empty_answer"], item["finish_reason"]), ("graded", True, True, "max_tokens"))
        self.assertEqual([(s["hit_token_cap"], s["empty_answer"]) for s in item["steps"]], [(True, False), (False, True)])
        self.assertFalse(self.ingest(self.samples[0], cap=21)[1]["hit_token_cap"], "ended by itself at exactly the cap")
        self.assertTrue(self.ingest(cut, cap=21)[1]["hit_token_cap"])
        self.assertEqual(self.ingest(self.samples[0], cap=20)[1]["status"], "ungraded", "longer than its cap: the cap was ignored")

    def test_a_missing_reply_time_never_makes_a_problem_look_fast(self):
        def in_time(item, deadline=10):
            seen = lane.public_harness_evidence.observed([item], ("main_problem",), set(), 100, multi_timing=lane.MULTI_TIMING["scicode"])["metrics"]["main_problem"]
            return {row["seconds"]: row["items"] for row in seen["correct_and_finished_within_seconds"]}[deadline] == 1

        slow = copy.deepcopy(self.samples[1])
        slow["events"][0]["output"]["time"] = 12.0
        item = self.ingest(slow, self.samples[0])[0]
        self.assertEqual((item["seconds"], in_time(item), in_time(item, 30)), (13.0, False, True))
        for broken in (None, 0, 0.0, -12.0, math.nan, math.inf, "12", True):
            slow["events"][0]["output"]["time"] = broken
            with self.subTest(broken):
                items = self.ingest(slow, self.samples[0])
                # The other two replies took one second. That is not the time of the problem.
                self.assertEqual((items[0]["seconds"], in_time(items[0], 240), items[0]["steps"][0]["seconds"]), (None, False, None))
                self.assertEqual((items[0]["status"], items[0]["scores"]), ("graded", {"subproblems": 3, "main_problem": 1.0}), "grades do not depend on the clock")
                self.assertEqual(items[1]["seconds"], 1.0)
                summary = lane.summarize(items, lane.METRICS["scicode"])
                self.assertEqual((summary["generation_seconds"], summary["problems_without_response_time"], summary["scores"]["subproblems"]["passed"]), (None, 1, 4))
        del slow["events"][0]["output"]["time"]
        self.assertIsNone(self.ingest(slow)[0]["seconds"])

    def test_response_time_and_the_time_of_a_problem_are_kept_apart(self):
        items = self.ingest(*self.samples)
        self.assertEqual([(item["seconds"], item["problem_seconds"]) for item in items], [(1.5, 9.5), (1.0, 9.5)])
        summary = lane.summarize(items, lane.METRICS["scicode"])
        self.assertEqual((summary["generation_seconds"], summary["problem_seconds"], summary["problems_without_response_time"]), (2.5, 19.0, 0))
        self.assertEqual(set(summary["time_labels"]), {"generation_seconds", "problem_seconds"})
        unknown = copy.deepcopy(self.samples[0])
        del unknown["total_time"]
        summary = lane.summarize(self.ingest(self.samples[1], unknown), lane.METRICS["scicode"])
        self.assertEqual((summary["generation_seconds"], summary["problem_seconds"]), (2.5, None))

    def test_a_missing_token_count_leaves_no_total(self):
        short = copy.deepcopy(self.samples[0])
        short["events"][0]["output"]["usage"]["input_tokens"] = None
        items = self.ingest(self.samples[1], short)
        summary = lane.summarize(items, lane.METRICS["scicode"])
        self.assertEqual((items[1]["input_tokens"], items[1]["output_tokens"], items[1]["status"]), (None, 41, "graded"))
        self.assertEqual((summary["input_tokens"], summary["output_tokens"]), (None, 104))
        short["events"][0]["output"]["usage"]["output_tokens"] = None
        items = self.ingest(self.samples[1], short)
        summary = lane.summarize(items, lane.METRICS["scicode"])
        self.assertEqual((items[1]["output_tokens"], items[1]["status"], summary["output_tokens"], summary["scores"]), (None, "ungraded", None, None))

    def test_tests_stopped_by_the_clock_are_counted(self):
        slow = copy.deepcopy(self.samples[0])
        slow["scores"]["verify"]["explanation"] = "The following code was executed:\nexecution timed out\nexecution timed out"
        self.assertEqual([self.ingest(slow)[1]["tests_out_of_time"], self.ingest(self.samples[0])[1]["tests_out_of_time"]], [2, 0])

    def test_steps_the_authors_left_untested_are_named(self):
        free = sample("7", (1.0, 0.0), untested=(0,))
        self.panel = panel_of([free])
        got = lane.summarize(self.ingest(free), lane.METRICS["scicode"])["scores"]["subproblems"]
        self.assertEqual((got["passed"], got["steps_without_a_test"], got["passed_without_a_test"]), (1, 1, 1))

    def check(self, changed):
        items = self.ingest(changed, self.samples[0])
        scores = lane.summarize(items, lane.METRICS["scicode"])["scores"]
        self.assertEqual((scores["subproblems"]["passed"], scores["main_problem"]["passed"]), (4, 1), "the grades stay the harness's")
        return [step["in_doubt"] for step in items[0]["steps"]], scores["subproblems"], scores["main_problem"]

    def test_passed_steps_whose_tests_never_began_are_shown_beside_both_scores(self):
        """Step 1 ended the program. That passes every step of the problem, and so solves it."""
        for says in ("", "some output\n", None):
            early = copy.deepcopy(self.samples[1])
            for event in early["events"]:
                if event.get("action") == "exec":
                    event["output"] = says
            with self.subTest(says):
                doubts, steps, problems = self.check(early)
                self.assertEqual(doubts, [scicode.NO_SIGN] * 3)
                self.assertEqual({name: steps["infergrade_check"][name] for name in ("in_doubt", "passed_without_them", "rate_without_them")}, {"in_doubt": 3, "passed_without_them": 1, "rate_without_them": 0.2})
                self.assertEqual({name: problems["infergrade_check"][name] for name in ("in_doubt", "passed_without_them", "rate_without_them")}, {"in_doubt": 1, "passed_without_them": 0, "rate_without_them": 0.0})
                self.assertEqual(steps["infergrade_check"]["reasons"], {scicode.NO_SIGN: 3, scicode.EXIT_CALL: 0})
                self.assertIn("not part of the benchmark", steps["infergrade_check"]["note"])
                self.assertTrue(steps["scientific_background"] and problems["scientific_background"])
        gone = copy.deepcopy(self.samples[1])
        gone["events"] = [event for event in gone["events"] if event.get("action") != "exec"]
        self.assertEqual(self.check(gone)[0], [scicode.NO_SIGN] * 3, "no record is not a good sign")
        self.assertEqual(self.check(self.samples[1])[0], [None] * 3)

    def test_the_last_run_of_a_steps_own_tests_decides(self):
        twice = copy.deepcopy(self.samples[1])
        twice["events"] += [tested("9.2", says="")]  # the code quotes another step's line before its own
        twice["events"] += [tested("9.3", code="# targets = process_hdf5_to_tuple('9.1', 1)")]
        self.assertEqual(self.check(twice)[0], [None, scicode.NO_SIGN, None])
        stored = copy.deepcopy(self.samples[1])  # long texts sit in the attachments
        for number, event in enumerate(event for event in stored["events"] if event.get("action") == "exec"):
            stored["attachments"]["c%d" % number], event["cmd"] = event["cmd"], "attachment://c%d" % number
        self.assertEqual(self.check(stored)[0], [None] * 3)

    def test_an_exit_call_that_a_test_could_reach_is_a_doubt_too(self):
        def replying(place, text):
            changed = copy.deepcopy(self.samples[1])
            changed["attachments"]["h%d" % place] = changed["messages"][3 + 2 * place]["content"] = text
            return self.check(changed)[0]

        for text in ("def f(): raise SystemExit", "def f(): sys.exit()", "def f(): quit ()", "def f(): os._exit(0)", "def f(): unittest.main()", "def f(): os.kill(1, 9)"):
            with self.subTest(text):
                self.assertEqual(replying(1, text), [None, scicode.EXIT_CALL, scicode.EXIT_CALL], "later steps run this code too")
        for text in ("def exit_pupil(x): return x", "existence(1)", "wait_exited(2)", ""):
            with self.subTest(text):
                self.assertEqual(replying(0, text), [None] * 3)
        self.assertEqual(replying(0, "# light leaves at the exit (right)")[0], scicode.EXIT_CALL, "harmless, and flagged: better one too many")
        failed = copy.deepcopy(self.samples[0])  # its second step failed, so there is nothing to doubt
        failed["attachments"]["h1"] = failed["messages"][5]["content"] = "exit(1)"
        self.assertEqual([step["in_doubt"] for step in self.ingest(failed)[1]["steps"]], [None, None])

    def test_every_step_needs_its_own_generation_in_the_server_log(self):
        items = self.ingest(*self.samples)
        request = {"protocol": "paired_v1"}
        settings = [lane.sampler(request)]
        for lengths, expected in (([20, 21, 20, 21, 22], None), ([20, 21, 22, 62], "server_log_does_not_account_for_every_reply")):
            evidence = {"lengths": lengths, "samplers": settings, "sampler_chains": ["logits -> greedy"]}
            self.assertEqual(lane.evidence_problem(request, evidence, items), expected)

    def test_another_container_setting_or_count_is_noticed(self):
        for change, expected in (({}, None), ({"sandbox": {"type": "docker", "config": "Dockerfile"}}, "harness_used_other_settings"), ({"sandbox": {"type": "local"}}, "harness_used_other_settings"),
                                 ({"task_args": {"provide_scientific_background": False, "timeout": 300, "include_dev_set": False}}, "harness_used_other_settings")):
            items = self.ingest(*self.samples, **change)
            with self.subTest(change):
                self.assertEqual(scicode.log_problem(self.logs, items, True), expected)
                self.assertIsNone(scicode.log_problem(self.logs, items, False), "an unfinished run already has a reason")
        items[0]["scores"]["subproblems"] = 2
        self.ingest(*self.samples)
        self.assertEqual(scicode.log_problem(self.logs, items, True), "harness_counted_differently")

    def test_a_changed_adapter_is_another_run(self):
        request = {"protocol": "paired_v1", "model": {"label": "m"}, "server": {"mode": "attach"}, "limits": {"output_tokens_per_item": 9, "request_timeout_seconds": 5}}

        def code(benchmark):
            return lane._identity(request, dict(self.panel, benchmark=benchmark), {}, None)["runner"]["lane_sha256"]

        before, digest = {name: code(name) for name in ("scicode", "mmlu_pro")}, lane._sha256_file
        with mock.patch.object(lane, "_sha256_file", side_effect=lambda path: "edited" if path == Path(scicode.__file__) else digest(path)):
            self.assertNotEqual(code("scicode"), before["scicode"])
            self.assertEqual(code("mmlu_pro"), before["mmlu_pro"], "no line of the adapter runs for the other panels")

    def test_the_command_swaps_the_container_with_a_public_option(self):
        generation = lane.generation_config({"protocol": "paired_v1", "limits": {"output_tokens_per_item": 9, "request_timeout_seconds": 5}})
        command = scicode.command(Path("py"), self.panel, "m", generation, self.logs)
        self.assertEqual(command[command.index("--sandbox") + 1], "docker:%s" % (scicode._resources() / "compose.yaml"))
        self.assertEqual(command[command.index("--max-subprocesses") + 1], "1")
        self.assertEqual(command[command.index("--reasoning-history") + 1], "none")  # earlier thinking is not sent again
        self.assertIn("provide_scientific_background=true", command)
        self.assertFalse({"--system-message", "--solver", "--prompt", "--no-score", "--limit"} & set(command))
        self.ingest(self.samples[0])
        again = scicode.command(Path("py"), self.panel, "m", generation, self.logs)
        self.assertEqual((again[4], "--sandbox" in again, "--reasoning-history" in again), ("eval-retry", False, False))  # a retry takes both from the log

    def test_a_run_is_only_continued_in_our_closed_container(self):
        """Inspect takes a continued run's sandbox from the saved log, so that log is read before Inspect gets it."""
        generation = lane.generation_config({"protocol": "paired_v1", "limits": {"output_tokens_per_item": 9, "request_timeout_seconds": 5}})
        ours = str(scicode._resources() / "compose.yaml")
        self.assertIsNone(scicode.resume_problem(self.logs), "nothing is saved, so the run begins with our own option")
        self.ingest(self.samples[0])
        self.assertIsNone(scicode.resume_problem(self.logs))
        for label, named in (("missing", None), ("local", {"type": "local"}), ("no configuration", {"type": "docker"}), ("empty configuration", {"type": "docker", "config": None}),
                             ("another file", {"type": "docker", "config": "/tmp/compose.yaml"}), ("another kind", {"type": "k8s", "config": ours}), ("a name", "docker"),
                             ("more than ours", {"type": "docker", "config": ours, "user": "root"})):
            self.ingest(self.samples[0], sandbox=named)
            with self.subTest(label):
                self.assertIn("does not name the closed container", scicode.resume_problem(self.logs))
                with self.assertRaisesRegex(lane.HarnessError, "it is not continued; start a new folder"):
                    scicode.command(Path("py"), self.panel, "m", generation, self.logs)
        self.ingest(self.samples[0])
        with tempfile.TemporaryDirectory() as empty, mock.patch.object(scicode, "_resources", return_value=Path(empty)):  # the file itself is gone
            self.assertIsNotNone(scicode.resume_problem(self.logs))

    def test_the_lane_refuses_such_a_folder_before_anything_starts_and_leaves_it_as_it_is(self):
        asked = {"request_version": lane.REQUEST_VERSION, "panel": "scicode-6-v1", "protocol": "paired_v1", "model": {"label": "m"},
                 "server": {"mode": "attach", "url": "http://127.0.0.1:%d/v1" % lane._free_port(), "model_name": "m"},
                 "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 600000, "wall_seconds": 3600, "request_timeout_seconds": 600}}
        out = self.logs / "out"
        saved = out / "private/harness"
        saved.mkdir(parents=True)
        identity = lane._identity(lane.validate_request(asked), lane.load_panel("scicode-6-v1"), {"container": "ours"}, None)
        lane.write_json_atomic(str(out / "run.json"), {"identity": identity, "state": "incomplete", "attempts": []})

        def files():
            return {str(path.relative_to(out)): path.read_bytes() for path in sorted(out.rglob("*")) if path.is_file() and path.name != ".lock"}

        def resumed(harness):
            with mock.patch.object(lane, "_verified", return_value=harness), mock.patch.object(lane, "leashed", side_effect=AssertionError("started")), \
                    mock.patch.object(scicode, "bench", side_effect=AssertionError("started")), mock.patch.object(lane, "competing_benchmark", return_value=False), \
                    mock.patch.object(lane, "readiness_problem", return_value="went on"):
                lane.run(asked, out, self.logs / "cache", resume=True)

        for label, evaluation, harness, expected in (("missing", {"sandbox": None}, {"container": "ours"}, "does not name the closed container"),
                                                     ("changed", {"sandbox": {"type": "local"}}, {"container": "ours"}, "does not name the closed container"),
                                                     ("the container's definition changed", {}, {"container": "another"}, "used a different harness"),
                                                     ("as it was", {}, {"container": "ours"}, "not started: went on")):
            (saved / "2026-01-01_a.json").write_text(json.dumps(log_of([self.samples[0]], **evaluation)))
            before = files()
            with self.subTest(label):
                with self.assertRaisesRegex(lane.HarnessError, expected):
                    resumed(harness)
                self.assertEqual(files(), before)

    def test_saved_replies_answer_only_the_same_conversation(self):
        self.ingest(*self.samples)
        messages = self.samples[0]["messages"]
        with lane._replay(scicode._saved_replies(self.logs), scicode.sent_digest) as base:
            for place in (3, 5):
                got = lane._http_json(base + "/chat/completions", {"messages": messages[:place]})
                self.assertEqual(got["choices"][0]["message"]["content"], messages[place]["content"])
                self.assertEqual(got["usage"]["completion_tokens"], 20 + (place == 5))
            with self.assertRaises(OSError):
                lane._http_json(base + "/chat/completions", {"messages": messages[:2] + [{"role": "user", "content": "other"}]})


class IntervalTests(unittest.TestCase):
    def items(self, grades):
        return [{"item_id": str(n), "scores": {"subproblems": int(sum(steps)), "main_problem": float(all(steps))},
                 "steps": [{"scores": {"passed": step}, "tests": 1, "in_doubt": None} for step in steps]} for n, steps in enumerate(grades)]

    def test_whole_problems_are_resampled_never_steps(self):
        # 40 problems of 10 steps that all pass or all fail hold 40 facts, not 400.
        together = scicode.rate(self.items([[float(n % 2)] * 10 for n in range(40)]))
        apart = scicode.rate(self.items([[float(s < 4 + n % 3) for s in range(10)] for n in range(40)]))
        widths = [high - low for low, high in (together["interval_95_by_problem"], apart["interval_95_by_problem"])]
        self.assertGreater(widths[0], 0.3)
        self.assertLess(widths[1], 0.1)

    def test_a_comparison_groups_changes_by_problem(self):
        before, after = self.items([[1.0, 1.0], [0.0, 1.0]]), self.items([[1.0, 0.0], [1.0, 0.0]])
        self.assertEqual(scicode.step_changes(before, after), {"0": [0.0, -1.0], "1": [1.0, -1.0]})
        # A second seed adds to the same problems. It does not make new ones.
        self.assertEqual(scicode.step_changes(before + after, after + after), {"0": [0.0, -1.0, 0.0, 0.0], "1": [1.0, -1.0, 0.0, 0.0]})


class ReportTests(unittest.TestCase):
    """A finished and regraded run, as `compare` reads it."""

    def report(self, folder, grades, started, seed=1):
        panel = lane.load_panel("scicode-59-v1")
        rows = []
        for item_id, steps, passing in zip(panel["item_ids"], panel["steps"], grades):
            parts = [{"item_id": "%s.%d" % (item_id, n + 1), "scores": {"passed": float(passing)}, "tests": 1, "hit_token_cap": False, "in_doubt": None} for n in range(steps)]
            rows.append({"item_id": item_id, "status": "graded", "model_reply": True, "scores": {"subproblems": steps * passing, "main_problem": float(passing)}, "steps": parts,
                         "hit_token_cap": False, "empty_answer": False, "reasoning_characters": 1, "inline_think_tag": False, "input_tokens": 1, "output_tokens": 1, "seconds": 1.0, "problem_seconds": 2.0,
                         "reply_sha256": str(started), "reply_tokens": [1] * steps})
        identity = {"panel_id": panel["panel_id"], "panel_sha256": lane._digest(panel), "protocol": "reference_v1", "model": {"label": "m", "sha256": str(started % 2)},
                    "sampler": {"settings": {"temperature": 1.0}, "source": "https://huggingface.co/org/model/blob/" + "a" * 40 + "/README.md"},
                    "server": {"mode": "managed"}, "limits": {"output_tokens_per_item": 256, "request_timeout_seconds": 120}}
        identity["generation"] = lane.generation_config({**identity, "seed": seed})
        report = {"report_version": lane.REPORT_VERSION, "state": "complete", "identity": identity, "identity_sha256": lane._digest(identity), "items": rows,
                  "evidence_tier": "managed_local_run", "thinking": {"requested": "on"}, "attempts": [{"started_unix": started, "wall_seconds": 1.0}], "summary": lane.summarize(rows, lane.METRICS["scicode"])}
        counts = {name: int(sum(row["scores"][name] for row in rows)) for name in lane.METRICS["scicode"]}
        again = {"rescore_version": lane.RESCORE_VERSION, "model_server_used": False, "authors_scorer_commit": None,
                 "report_sha256": lane._digest(report), "identity_sha256": report["identity_sha256"], "items": len(rows), "harness_regrade_identical": True,
                 "authors_scorer_identical": None, "metrics": {name: {"run": count, "harness_regrade_mismatches": []} for name, count in counts.items()}}
        folder.mkdir()
        for name, value in (("report", report), ("rescore", again)):
            (folder / (name + ".json")).write_text(json.dumps(value))
        return folder

    def test_runs_with_and_without_background_are_never_compared(self):
        report = {"identity": {"model": {"sha256": "a"}, "harness": {"task_args": scicode.TASK_ARGS}}, "evidence_tier": "managed_local_run"}
        other = copy.deepcopy(report)
        self.assertIsNone(compare.unfair(report, other))
        other["identity"]["harness"]["task_args"]["provide_scientific_background"] = False
        self.assertIn("harness", compare.unfair(report, other))

    def test_a_comparison_shows_the_background_setting_and_what_is_in_doubt(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            shown = compare.run(self.report(work / "a", [1] * 40 + [0] * 19, 1), self.report(work / "b", [1] * 40 + [0] * 19, 2), 0.03, 0.05)["scicode"]
        self.assertTrue(shown["scientific_background"])
        self.assertEqual(shown["infergrade_check"]["passed_without_steps_in_doubt"]["candidate"], {"subproblems": sum(lane.load_panel("scicode-59-v1")["steps"][:40]), "main_problem": 40})

    def test_a_second_draw_adds_steps_but_no_new_problems(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            first = self.report(work / "a1", [1] * 59, 1)
            other = self.report(work / "b1", [0] + [1] * 58, 2)
            second = self.report(work / "a2", [0] * 59, 3, seed=2)
            again = self.report(work / "b2", [0] * 59, 4, seed=2)
            result = compare.run([first, second], [again, other], 0.03, 0.05)
            self.assertEqual((result["items"], result["items_per_side"], result["replies_per_side"]), (59, 118, 536))
            self.assertEqual(result["reply_counts"], {"comparator": 536, "candidate": 536})
            kept = result["scicode"]["infergrade_check"]["passed_without_steps_in_doubt"]
            self.assertEqual(kept["comparator"], {"subproblems": 268, "main_problem": 59})
            self.assertEqual(kept["candidate"], {"subproblems": 268 - lane.load_panel("scicode-59-v1")["steps"][0], "main_problem": 58})
            self.assertEqual(result["items_with_different_replies"], 118)
            self.assertNotIn("replies_that_differ", result)
            self.assertIn("model response", result["side_by_side"]["timing"])
            self.assertEqual(result["observed"]["comparator"]["timing"], result["side_by_side"]["timing"])
            steps = result["metrics"]["subproblems"]
            self.assertEqual((steps["groups"], steps["items"]), (59, 536))
            self.assertAlmostEqual(steps["difference"], -lane.load_panel("scicode-59-v1")["steps"][0] / 536)
            self.assertEqual(result["metrics"]["main_problem"]["groups"], 59)

    def test_a_second_seed_adds_steps_but_no_new_problems(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            one = [self.report(work / "a1", [1] * 59, 1), self.report(work / "a2", [0] * 59, 3, seed=2)]
            two = [self.report(work / "b2", [0] * 59, 4, seed=2), self.report(work / "b1", [0] + [1] * 58, 2)]
            steps = compare.run(one, two, 0.03, 0.05)["metrics"]
        self.assertEqual((steps["subproblems"]["groups"], steps["subproblems"]["items"], steps["main_problem"]["groups"]), (59, 536, 59))
        self.assertAlmostEqual(steps["subproblems"]["difference"], -lane.load_panel("scicode-59-v1")["steps"][0] / 536)

    def test_comparisons_use_problems_as_the_unit(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            one = self.report(work / "a", [1] * 40 + [0] * 19, 1)
            two = self.report(work / "b", [0] * 25 + [1] * 15 + [0] * 19, 2)
            result = compare.run(one, two, 0.03, 0.05)
            found, seen = result["metrics"], result["observed"]["comparator"]
            self.assertEqual((seen["curves"], seen["output_tokens_per_item_limit"], seen["output_tokens_per_reply_limit"]), (None, None, 256), "no curve from totals over many replies")
            self.assertEqual((seen["metrics"]["subproblems"], seen["metrics"]["main_problem"]["correct_and_finished_within_tokens"]), (None, None))
            self.assertIn("output tokens per reply", found["subproblems"]["budget_label"])
            self.assertIsNone(found["subproblems"]["answers"])
            self.assertEqual(seen["metrics"]["main_problem"]["seconds_per_correct_finished_answer"], 59 / 40)
            self.assertEqual(found["main_problem"]["answers"]["lost"], 25)
            lost = sum(lane.load_panel("scicode-59-v1")["steps"][:25])
            self.assertEqual((found["subproblems"]["groups"], found["subproblems"]["items"]), (59, 268))
            self.assertAlmostEqual(found["subproblems"]["difference"], -lost / 268)
            self.assertEqual((found["subproblems"]["verdict"], found["main_problem"]["losses"], found["main_problem"]["items"]), ("damage_beyond_margin", 25, 59))
            edited = json.loads((one / "report.json").read_text())
            edited["items"][0]["steps"][0]["scores"]["passed"] = 0.0
            (one / "report.json").write_text(json.dumps(edited))
            # The regrade in the folder is of the report as it was, so it says nothing about this one, which contradicts itself.
            with self.assertRaisesRegex(lane.HarnessError, "summary does not match its items"):
                compare.run(one, two, 0.03, 0.05)
            with self.assertRaisesRegex(lane.HarnessError, "regraded"):
                compare.load(one)


class BenchTests(unittest.TestCase):
    """What surrounds one start of the harness, with a stand-in for Docker."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.state = self.work / "bin/docker.json"
        self.state.parent.mkdir()
        tool = self.state.with_name("docker")
        tool.write_text(FAKE_DOCKER % own_python.LINE)
        tool.chmod(0o755)
        self.docker(image="sha256:abc")
        self.cache, self.private = self.work / "cache", self.work / "private"
        self.private.mkdir()
        pins = scicode.load_pins()
        self.files = {"problems_all.jsonl": b"from scicode.compare.cmp import cmp_tuple_or_list\n", "test_data.h5": b"numbers"}
        pins["data"] = {name: {"url": "https://example.invalid/" + name, "sha256": hashlib.sha256(body).hexdigest(), "size_bytes": len(body)} for name, body in self.files.items()}
        pins["contents_sha256"]["amd64"] = "c" * 64
        environment = {key: value for key, value in os.environ.items() if key != "DOCKER_HOST"}
        for patch in (mock.patch.object(scicode, "load_pins", return_value=pins), mock.patch.dict(os.environ, dict(environment, PATH="%s:%s" % (self.state.parent, os.environ["PATH"])), clear=True)):
            patch.start()
            self.addCleanup(patch.stop)

    def docker(self, **state):
        self.state.write_text(json.dumps(dict({"image": None, "calls": []}, **state)))

    def calls(self):
        return json.loads(self.state.read_text())["calls"]

    def prepare(self):
        def fetch(pin, target):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.files[target.name])

        self.cache.mkdir(exist_ok=True)
        with mock.patch.object(scicode, "_fetch", side_effect=fetch), mock.patch.object(scicode, "_context"):
            return scicode.prepare(self.cache, self.work / "harness")

    def test_every_start_gets_the_verified_problem_file_again(self):
        original = self.prepare() / "problems_all.jsonl"
        for _ in range(2):
            with scicode.bench(self.private, self.cache) as environment:
                data = Path(environment["INSPECT_EVALS_CACHE_DIR"]) / "scicode/data"
                self.assertEqual((data / "problems_all.jsonl").read_bytes(), self.files["problems_all.jsonl"])
                self.assertEqual((data / "test_data.h5").read_bytes(), b"numbers")
                (data / "problems_all.jsonl").write_text("edited, as the harness does")
        self.assertEqual(original.read_bytes(), self.files["problems_all.jsonl"])
        self.assertEqual((original.with_name("test_data.h5").read_bytes(), list(self.private.iterdir())), (b"numbers", []))

    def test_no_container_is_left_and_no_login_is_passed_on(self):
        self.prepare()
        self.docker(image="sha256:abc", running=["c1", "c2"])
        with self.assertRaises(KeyboardInterrupt), scicode.bench(self.private, self.cache) as environment:
            settings = json.loads((Path(environment["DOCKER_CONFIG"]) / "config.json").read_text())
            self.assertEqual(set(settings), {"cliPluginsExtraDirs"}, "no registry login may be in there")
            raise KeyboardInterrupt
        label = "label=infergrade.scicode=%s" % environment["INFERGRADE_SCICODE_RUN"]
        self.assertEqual([call for call in self.calls() if call[0] in ("ps", "rm")], [["ps", "-aq", "--filter", label], ["rm", "-f", "-v", "c1", "c2"]] * 2)
        with scicode.bench(self.work, self.cache) as other:
            self.assertNotEqual(other["INFERGRADE_SCICODE_RUN"], environment["INFERGRADE_SCICODE_RUN"], "another run's containers are not ours to remove")

    def test_a_killed_regrade_is_cleaned_up_by_the_next_one(self):
        self.prepare()
        names = set()
        for folder in ("rescore-a1", "rescore-b2"):  # a new random name each time
            (self.private / folder).mkdir()
            with scicode.bench(self.private / folder, self.cache, self.private) as environment:
                names.add(environment["INFERGRADE_SCICODE_RUN"])
        self.assertEqual(len(names), 1)

    def test_a_failed_clean_up_is_said_aloud(self):
        self.prepare()
        self.docker(image="sha256:abc", stuck=True)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), scicode.bench(self.private, self.cache):
            pass
        self.assertIn("a SciCode test container may still be running", errors.getvalue())

    def test_only_the_checked_container_is_used(self):
        with self.assertRaisesRegex(lane.HarnessError, "prepare --scicode"):
            scicode.verified(self.cache)
        home = self.prepare()
        self.assertEqual(scicode.verified(self.cache), {"task_args": scicode.TASK_ARGS, "generate": {"reasoning_history": "none"}, "container": {"definition_sha256": scicode.definition_sha256(), "contents_sha256": "c" * 64, "architecture": "amd64"}})
        for state, message in (({"image": "sha256:other"}, "replaced"), ({}, "not available"), ({"image": "sha256:abc", "down": True}, "not available"), ({"image": "sha256:abc", "cpus": 1}, "2 processors"),
                               ({"image": "sha256:abc", "memory": 8 * 2**30 - 1}, "8 GB of memory"), ({"image": "sha256:abc", "memory": None}, "8 GB of memory")):
            self.docker(**state)
            with self.subTest(message), self.assertRaisesRegex(lane.HarnessError, message):
                scicode.verified(self.cache)
        self.docker(image="sha256:abc")
        (home / "test_data.h5").write_bytes(b"")
        with self.assertRaisesRegex(lane.HarnessError, "data is missing"):
            scicode.verified(self.cache)

    def test_a_container_with_other_contents_is_refused(self):
        scicode.load_pins()["contents_sha256"]["amd64"] = "d" * 64
        with self.assertRaisesRegex(lane.HarnessError, "does not hold the pinned files \\(found c{64}\\)"):
            self.prepare()
        self.assertFalse((scicode.folder(self.cache) / "ready.json").exists())

    def test_the_command_line_names_the_harness_it_belongs_to(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(cli.main(["public-benchmark", "prepare", "--harness", "evalscope", "--scicode"]), 2)
        self.assertIn("belongs to the inspect harness", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
