"""BFCL multi-turn in the public benchmark lane: whole conversations, from a hand-made log and from the real harness.

The second half needs the prepared harness, as in test_public_harness_real.py. No model
runs: a stand-in server plays scripted tool calls, so no score here says anything about a model.
"""
import argparse
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import bfcl_audit
from infergrade import public_harness as lane
from infergrade import public_harness_bfcl as bfcl
from infergrade import public_harness_compare
from test_public_harness import make_request

PANEL = "bfcl-multi-turn-40-v1"
CAP = 100


def tool(name):
    return {"type": "function", "function": {"name": name}}


def talk(item="c1", turns=(("List the files.", [["ls", '{"a": true}']]), ("Now sort them.", [])), tools=("ls",), score=1, why="Correct", **change):
    """One finished conversation in Inspect's log format: per user turn the question and the calls made one by one."""
    pool, events, messages, history = [], [], [], []

    def say(reply, stop):
        pool[:] = [*history]
        events.append({"event": "model", "call": {"request": {"tools": [tool(name) for name in tools]}, "call_refs": [[0, len(history)]], "call_key": "messages",
                                                  "response": {"choices": [{"message": reply}]}}, "error": None,
                       "output": {"choices": [{"message": reply, "stop_reason": stop}], "usage": {"input_tokens": 10 * len(history), "output_tokens": 7}, "time": 0.5}})
        messages.append(reply)

    for question, calls in turns:
        history.append({"role": "user", "content": question})
        messages.append({"role": "user", "content": question})
        for name, arguments in calls:
            reply = {"role": "assistant", "content": "", "tool_calls": [{"id": "x%d" % len(history), "function": name, "arguments": json.loads(arguments)}]}
            say(reply, "tool_calls")
            history += [{"role": "assistant", "content": "", "tool_calls": [name]}, {"role": "tool", "content": "attachment://t"}]
            messages.append({"role": "tool", "content": "a.txt"})
        say({"role": "assistant", "content": "Done."}, "stop")
        history.append({"role": "assistant", "content": "Done."})
    sample = {"id": item, "input": [], "target": "[['ls(a=True)'], []]", "metadata": {"turns": [q for q, _ in turns], "model_execution_calls": []},
              "messages": messages, "events": events, "events_data": {"calls": pool}, "attachments": {"t": "a.txt"}, "total_time": 9.0,
              "output": events[-1]["output"], "model_usage": {"m": {"output_tokens": 7 * len(events)}},
              "scores": {"bfcl_scorer": {"value": score, "answer": "", "explanation": why}}}
    return {**sample, **change}


class ConversationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.logs = Path(temporary.name)
        good = [talk("c1"), talk("c2", turns=(("Start the engine.", [["start", "{}"], ["look", "{}"]]),), tools=("start", "look"))]
        self.panel = {"benchmark": bfcl.BENCHMARK, "harness": "inspect", "item_ids": ["c1", "c2"], "strata": ["multi_turn_base", "multi_turn_miss_func"],
                      "min_context_tokens": 32768, "item_sha256": [bfcl.item_digest(sample) for sample in good],
                      "sent_sha256": [bfcl.sent_digests(bfcl.exchanges(sample)) for sample in good]}
        self.good = good

    def ingest(self, *samples, name="2026-01-01_a.json"):
        (self.logs / name).write_text(json.dumps({"samples": samples, "eval": {"config": {"turn_limit": bfcl.TURN_LIMIT}}}))
        return lane.ingest(self.logs, "m", self.panel, [], CAP)

    def test_length_time_and_ending_cover_every_turn_and_call(self):
        first, second = self.ingest(*self.good)
        self.assertEqual((first["status"], first["scores"], first["stratum"]), ("graded", {"correct": 1.0}, "multi_turn_base"))
        self.assertEqual((first["user_turns"], first["replies"], first["tool_calls"], first["reply_tokens"]), (2, 3, 1, [7, 7, 7]))
        self.assertEqual((first["output_tokens"], first["response_seconds"], first["seconds"], first["finish_reason"]), (21, 1.5, 9.0, "stop"))
        self.assertEqual((second["user_turns"], second["replies"], second["tool_calls"], second["input_tokens"], second["largest_request_tokens"]), (1, 3, 2, 90, 50))
        self.assertEqual(lane.progress(self.logs, "m", self.panel), (2, 42))
        summary = lane.summarize([first, second], ("correct",))
        self.assertEqual((summary["scheduled"], summary["scores"]["correct"]["passed"], summary["output_tokens"]), (2, 2, 42))
        self.assertEqual(summary["conversations"]["by_category"]["multi_turn_miss_func"], {"scheduled": 1, "graded": 1, "passed": 1})
        self.assertEqual((summary["generation_seconds"], summary["conversations"]["model_response_seconds"], summary["conversations"]["elapsed_seconds_with_tool_calls"]), (3.0, 3.0, 18.0))
        self.assertNotIn("List the files", json.dumps([first, summary]))

    def timed(self, first_reply, elapsed):
        sample = talk("c1", total_time=elapsed)
        sample["events"][0]["output"]["time"] = first_reply
        return self.ingest(sample, self.good[1])

    def in_time(self, item, deadline=10):
        """How a deadline is judged: an unknown time is late."""
        return item["seconds"] is not None and item["seconds"] <= deadline

    def test_a_missing_time_never_turns_a_missed_deadline_into_a_met_one(self):
        slow = self.timed(12.0, 13.4)[0]
        self.assertEqual((slow["seconds"], slow["response_seconds"], self.in_time(slow)), (13.4, 13.0, False))
        for value in (None, 0, -1.0, float("nan"), float("inf"), True, "12"):
            for elapsed in (13.4, 9.0):
                with self.subTest(value=value, elapsed=elapsed):
                    items = self.timed(value, elapsed)
                    self.assertEqual((items[0]["seconds"], items[0]["response_seconds"], self.in_time(items[0])), (None, None, False))
                    self.assertEqual((items[0]["status"], items[0]["scores"]), ("graded", {"correct": 1.0}), "the grade does not depend on a clock")
                    summary = lane.summarize(items, ("correct",))
                    self.assertEqual((summary["generation_seconds"], summary["conversations"]["elapsed_seconds_with_tool_calls"], summary["conversations"]["without_known_time"]), (None, None, 1))
                    self.assertEqual(summary["scores"]["correct"]["passed"], 2)

    def test_time_per_task_includes_the_tools_and_needs_a_clock_that_adds_up(self):
        item = self.timed(0.5, 40.0)[0]
        self.assertEqual((item["response_seconds"], item["seconds"], self.in_time(item)), (1.5, 40.0, False), "quick replies do not make up for slow tools")
        for elapsed in (None, 0, float("nan"), 1.0):  # 1 second for replies that took 1.5
            item = self.timed(0.5, elapsed)[0]
            self.assertEqual((item["response_seconds"], item["seconds"], self.in_time(item), item["status"]), (1.5, None, False, "graded"))

    def test_an_unknown_token_count_makes_the_whole_count_unknown(self):
        for value in (None, 0, -5, True):
            sample = talk("c1")
            sample["events"][0]["output"]["usage"]["input_tokens"] = value
            items = self.ingest(sample, self.good[1])
            self.assertEqual((items[0]["input_tokens"], items[0]["largest_request_tokens"], items[0]["output_tokens"], items[0]["status"]), (None, None, 21, "graded"))
            self.assertEqual((lane.summarize(items, ("correct",))["input_tokens"], lane.summarize(items, ("correct",))["output_tokens"]), (None, 42))
            sample = talk("c1")
            sample["events"][0]["output"]["usage"]["output_tokens"] = value
            items = self.ingest(sample, self.good[1])
            # As everywhere in the lane, a reply without a length cannot be checked against its cap or the server's log.
            self.assertEqual((items[0]["output_tokens"], items[0]["status"]), (None, "ungraded"))
            self.assertIsNone(lane.summarize(items, ("correct",))["output_tokens"])

    def test_only_this_panels_items_get_this_panels_summary(self):
        items = self.ingest(*self.good)
        other = [dict(item, stratum="Physics") for item in items]
        self.assertNotIn("conversations", lane.summarize(other, ("correct",)))
        self.assertEqual(set(lane.load_panel(PANEL)["strata"]), set(bfcl.CATEGORIES))

    def test_a_long_middle_reply_is_seen_although_the_last_one_is_short(self):
        sample = talk("c1")
        sample["events"][0]["output"]["usage"]["output_tokens"] = CAP + 1
        self.assertEqual(self.ingest(sample)[0]["status"], "ungraded", "the cap was ignored in the first reply")
        sample["events"][0]["output"]["usage"]["output_tokens"] = CAP
        item = self.ingest(sample)[0]
        self.assertEqual((item["status"], item["hit_token_cap"], item["replies_cut_off"], item["output_tokens"]), ("graded", False, 0, CAP + 14),
                         "the server says this reply ended by itself, at exactly the limit")
        sample["events"][0]["output"]["choices"][0]["stop_reason"] = "max_tokens"
        item = self.ingest(sample)[0]
        self.assertEqual((item["status"], item["hit_token_cap"], item["replies_cut_off"], item["output_tokens"]), ("graded", True, 1, CAP + 14))
        sample["events"][0]["output"]["choices"][0]["stop_reason"] = "unknown"
        item = self.ingest(sample)[0]
        self.assertEqual((item["status"], item["hit_token_cap"], item["replies_cut_off"]), ("ungraded", True, 1), "no usable reason at the limit: counted as cut off")

    def test_anything_but_one_graded_conversation_never_scores(self):
        unfinished = talk("c1", turns=(("List the files.", [["ls", '{"a": true}']]),), metadata=self.good[0]["metadata"])
        server_error = copy.deepcopy(self.good[0])
        server_error["events"][-1]["error"] = "timeout"
        server_error["messages"].pop()
        no_usage = copy.deepcopy(self.good[0])
        no_usage["events"][1]["output"]["usage"] = None
        for label, samples, status in (
                ("missing", [], "missing"), ("twice", [self.good[0]] * 2, "duplicated"), ("no grade", [talk("c1", scores={})], "ungraded"),
                ("half a point", [talk("c1", score=0.5)], "ungraded"), ("a yes", [talk("c1", score=True)], "ungraded"),
                ("harness error", [talk("c1", error={"message": "zip() argument 2 is shorter"})], "ungraded"),
                ("server error", [server_error], "ungraded"), ("no token count in the middle", [no_usage], "ungraded"),
                ("stopped by another limit", [talk("c1", limit={"type": "time"})], "ungraded"), ("a turn was never asked", [unfinished], "ungraded")):
            with self.subTest(label):
                items = self.ingest(*samples, self.good[1])
                self.assertEqual([item["status"] for item in items], [status, "graded"])
                self.assertIsNone(lane.summarize(items, ("correct",))["scores"])

    def failing(self, position, recovers):
        """The request at `position` fails, as Inspect logs it: the same request again for every try."""
        sample = talk("c1")
        good = sample["events"][position]
        bad = {"event": "model", "call": dict(good["call"], response=None), "error": "Error code: 500 - Failed to parse input at pos 12",
               "output": {"choices": [{"message": {"role": "assistant", "content": ""}, "stop_reason": "stop"}]}}
        if recovers:
            sample["events"][position:position] = [bad, bad]
            return sample
        sample["events"][position:] = [bad] * 3
        replies = [n for n, message in enumerate(sample["messages"]) if message["role"] == "assistant"]
        return dict(sample, messages=sample["messages"][:replies[position]], error={"message": "InternalServerError"}, scores={})

    def test_a_failed_try_that_is_repeated_changes_nothing_but_a_count(self):
        for position in range(3):
            item = self.ingest(self.failing(position, True), self.good[1])[0]
            self.assertEqual((item["status"], item["scores"], item["failed_attempts"], item["gave_up"]), ("graded", {"correct": 1.0}, 2, False))
            self.assertEqual((item["replies"], item["reply_tokens"], item["response_seconds"], item["seconds"]), (3, [7, 7, 7], 1.5, 9.0))
            with bfcl.replay(self.logs / "2026-01-01_a.json"):
                pass

    def test_a_reply_that_keeps_failing_leaves_the_other_conversations_usable_and_names_the_reason(self):
        for position in range(3):
            items = self.ingest(self.failing(position, False), self.good[1])
            self.assertEqual([item["status"] for item in items], ["ungraded", "graded"])
            self.assertEqual((items[0]["finish_reason"], items[0]["failed_attempts"], items[0]["gave_up"], items[0]["did_not_fit"]), ("error", 3, True, False))
            self.assertEqual(bfcl.log_problem(self.logs, items, False), "the_server_kept_failing_on_one_reply")
            self.assertIsNone(lane.summarize(items, ("correct",))["scores"])
        unmarked = dict(self.failing(2, False), error=None, scores=talk("c1")["scores"])
        self.assertEqual(self.ingest(unmarked)[0]["status"], "ungraded", "a conversation whose last request failed has no outcome, whatever the log claims")

    def test_the_turn_limit_is_an_outcome_and_counts_as_cut_short(self):
        stopped = talk("c1", turns=(("List the files.", [["ls", '{"a": true}']]),), metadata=self.good[0]["metadata"], limit={"type": "turn"}, score=0, why="State mismatch\n x")
        item = self.ingest(stopped, self.good[1])[0]
        self.assertEqual((item["status"], item["scores"], item["finish_reason"], item["hit_token_cap"], item["grading_note"]),
                         ("graded", {"correct": 0.0}, "turn_limit", True, "state"))

    def test_changed_conversations_are_refused(self):
        changed_tools = talk("c1", tools=("ls", "rm"))
        added = talk("c1")
        added["events_data"]["calls"].insert(0, {"role": "system", "content": "Be brief."})
        for event in added["events"]:
            event["call"]["call_refs"] = [[0, event["call"]["call_refs"][0][1] + 1]]
        rewritten = talk("c1")
        rewritten["events_data"]["calls"] = rewritten["events_data"]["calls"] + [dict(rewritten["events_data"]["calls"][0], content="Other."), *rewritten["events_data"]["calls"][1:3]]
        rewritten["events"][1]["call"]["call_refs"] = [[len(rewritten["events_data"]["calls"]) - 3, len(rewritten["events_data"]["calls"])]]
        other_reply = talk("c1")
        other_reply["messages"][-1] = {"role": "assistant", "content": "Something else."}
        for label, sample, message in (
                ("other id", talk("c9"), "never scheduled"), ("other answer key", talk("c1", target="[]"), "not the pinned one"),
                ("other starting state", talk("c1", metadata={"turns": []}), "not the pinned one"),
                ("more tools", changed_tools, "as the benchmark asks"), ("a system message", added, "as the benchmark asks"),
                ("other question", talk("c1", turns=(("List all files.", [["ls", "{}"]]), ("Now sort them.", [])), metadata=self.good[0]["metadata"]), "as the benchmark asks"),
                ("history rewritten", rewritten, "history was changed"), ("grade for other replies", other_reply, "other replies")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                self.ingest(sample)

    def test_every_single_reply_needs_its_own_generation_in_the_server_log(self):
        items = self.ingest(*self.good)
        request = {"protocol": "paired_v1"}
        evidence = {"lengths": [7] * 6, "samplers": [lane.sampler(request)], "sampler_chains": ["logits -> greedy"]}
        self.assertIsNone(lane.evidence_problem(request, evidence, items))
        self.assertEqual(lane.evidence_problem(request, dict(evidence, lengths=[7] * 5), items), "server_log_does_not_account_for_every_reply")
        self.assertEqual(lane.evidence_problem(request, dict(evidence, lengths=[21, 21]), items), "server_log_does_not_account_for_every_reply")

    def test_the_reason_for_a_failure_and_the_limits_used_are_checked(self):
        items = self.ingest(*self.good)
        self.assertIsNone(bfcl.log_problem(self.logs, items, True))
        self.assertIsNone(bfcl.log_problem(self.logs / "empty", [], False), "a harness that failed early keeps its own reason")
        path = self.logs / "2026-01-01_a.json"
        for config in ({}, {"turn_limit": 5}, {"turn_limit": bfcl.TURN_LIMIT, "token_limit": 9}):
            path.write_text(json.dumps({"samples": self.good, "eval": {"config": config}}))
            self.assertEqual(bfcl.log_problem(self.logs, items, True), "harness_used_other_settings")
        refused = talk("c1", error={"message": "ModelGenerateError"})
        refused["events"][-1]["error"] = "Error code: 400 - request (40000 tokens) exceeds the available context size (32768 tokens)"
        refused["messages"].pop()
        full = self.ingest(refused)
        self.assertEqual(full[0]["status"], "ungraded")
        self.assertEqual(bfcl.log_problem(self.logs, full, False), "a_conversation_did_not_fit_the_context")

    def test_a_small_context_is_refused_before_the_first_question(self):
        self.assertIn("32768", bfcl.server_problem(self.panel, {"context_tokens_per_slot": 8192}))
        self.assertIsNone(bfcl.server_problem(self.panel, {"context_tokens_per_slot": 32768}))
        self.assertIsNone(bfcl.server_problem(self.panel, {"context_tokens_per_slot": None}))

    def test_replay_answers_only_exactly_the_saved_requests(self):
        self.ingest(*self.good)
        first = bfcl.exchanges(self.good[0])[1]
        with bfcl.replay(self.logs / "2026-01-01_a.json") as base:
            self.assertEqual(lane._http_json(base + "/chat/completions", {"messages": first["messages"], "tools": first["tools"]}), first["response"])
            for body in ({"messages": first["messages"], "tools": None}, {"messages": first["messages"][:-1], "tools": first["tools"]}):
                with self.assertRaises(OSError):
                    lane._http_json(base + "/chat/completions", body)
        twin = copy.deepcopy(self.good[0])
        twin["events"][0]["call"]["response"] = {"choices": []}
        self.ingest(*self.good)
        (self.logs / "b.json").write_text(json.dumps({"samples": [self.good[0], twin]}))
        with self.assertRaisesRegex(ValueError, "different replies"), bfcl.replay(self.logs / "b.json"):
            pass


class DiagnosticTests(unittest.TestCase):
    def test_aggregation_refuses_a_diagnostic_whatever_the_report_says_about_itself(self):
        plain, tools = ({"identity": {"panel_id": name}} for name in ("mmlu-pro-28-v1", PANEL))
        self.assertEqual(lane.headline_reports([plain]), [plain])
        for report in (tools, dict(tools, diagnostic=None), {"identity": {"panel_id": "super-gpqa-26-v1"}}):
            with self.assertRaisesRegex(lane.HarnessError, "weight 0"):
                lane.headline_reports([plain, report])
        self.assertEqual(len(lane.headline_reports([plain, tools], allow_diagnostic=True)), 2)

    def test_the_mark_is_printed_with_every_result(self):
        for panel, marked in ((PANEL, True), ("super-gpqa-26-v1", True), ("mmlu-pro-28-v1", False)):
            benchmark = lane.load_panel(panel)["benchmark"]
            report = {"state": "complete", "evidence_tier": "x", "thinking": {}, "summary": {}, "observed": None, **lane.diagnostic_mark(benchmark)}
            with tempfile.NamedTemporaryFile("w", suffix=".json") as file, mock.patch.object(lane, "run", return_value=report), contextlib.redirect_stdout(io.StringIO()) as out:
                file.write("{}")
                file.flush()
                self.assertEqual(lane.command(argparse.Namespace(harness_action="run", request_file=file.name, output="o", resume=False)), 0)
            self.assertEqual(json.loads(out.getvalue()).get("diagnostic", {}).get("headline_weight"), 0 if marked else None, panel)

    def test_a_changed_adapter_changes_this_panels_runs_and_no_others(self):
        request = {"protocol": "paired_v1", "model": {"label": "m"}, "server": {"mode": "attach"}, "limits": {"output_tokens_per_item": 1, "request_timeout_seconds": 5}}

        def code(panel):
            return lane._identity(request, lane.load_panel(panel), {}, None)["runner"]["lane_sha256"]

        before = code(PANEL), code("mmlu-pro-28-v1")
        self.assertEqual(before[1], lane._digest([lane._sha256_file(Path(module.__file__)) for module in (lane, lane.inspect_log)]), "the server packet computes it like this")
        with tempfile.TemporaryDirectory() as folder:
            changed = Path(folder) / "adapter.py"
            changed.write_text(Path(bfcl.__file__).read_text() + "# changed\n")
            with mock.patch.object(bfcl, "__file__", str(changed)):
                after = code(PANEL), code("mmlu-pro-28-v1")
        self.assertNotEqual(before[0], after[0])
        self.assertEqual(before[1], after[1])

    def test_the_panel_is_marked_as_many_replies_in_one_item(self):
        self.assertEqual(lane.MANY_REPLIES, {panel["benchmark"] for panel in lane.list_panels().values() if panel["benchmark"] in lane._OWN})
        self.assertIn(bfcl.BENCHMARK, lane.MANY_REPLIES)

    def test_the_panel_follows_its_written_rule(self):
        panel = lane.load_panel(PANEL)
        left_out, used, chosen = {item for items in panel["left_out"].values() for item in items}, set(), []
        for category in panel["task_args"]["categories"]:
            ranked = sorted(("%s_%d" % (category, number) for number in range(200)), key=lambda item: hashlib.sha256((PANEL + ":" + item).encode()).hexdigest())
            picked = []
            for item in ranked:
                number = item.rsplit("_", 1)[1]
                if item not in left_out and number not in used and len(picked) < 10:
                    picked.append(item)
                    used.add(number)
            chosen += picked
        self.assertEqual((panel["item_ids"], panel["task_args"]["categories"]), (chosen, sorted(panel["task_args"]["categories"])))
        self.assertEqual({panel["strata"].count(name) for name in panel["strata"]}, {10})
        self.assertFalse({"web_search", "memory"} & {word for name in panel["task_args"]["categories"] for word in ("web_search", "memory") if word in name})
        self.assertEqual(panel["dataset"]["revision"], lane.load_pins()["scorers"][bfcl.BENCHMARK]["commit"])


# With the real harness -----------------------------------------------------------------

def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def reference_plays(home, ids):
    """The benchmark's own reference calls for these conversations, as a script for the stand-in server."""
    data = home / "scorers" / bfcl.BENCHMARK / "data"
    names = {doc["name"]: list(doc["parameters"]["properties"]) for path in (data / "multi_turn_func_doc").glob("*.json") for doc in _lines(path)}

    def call(text):
        node = ast.parse(text.strip(), mode="eval").body
        arguments = dict(zip(names[node.func.id], map(ast.literal_eval, node.args)))
        return [node.func.id, {**arguments, **{word.arg: ast.literal_eval(word.value) for word in node.keywords}}]

    plays = {}
    for category in sorted({item.rsplit("_", 1)[0] for item in ids}):
        answers = {row["id"]: row["ground_truth"] for row in _lines(data / "possible_answer" / ("BFCL_v4_%s.json" % category))}
        for row in _lines(data / ("BFCL_v4_%s.json" % category)):
            if row["id"] in ids:
                plays[row["id"]] = (row["question"][0][0]["content"], [[call(text) for text in turn] for turn in answers[row["id"]]])
    return plays


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealHarnessTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.cache = lane.default_cache()
        self.home = lane.harness_home(lane.harness_pins(lane.load_pins(), "inspect"), self.cache)
        self.panel = lane.load_panel(PANEL)
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, plays, **behavior):
        request = dict(make_request(self.work, plays={question: turns for question, turns in plays.values()}, **behavior), panel=PANEL)
        request["server"] = dict(request["server"], context_tokens=32768)
        return request

    def sent(self, request):
        return _lines(Path(request["model"]["path"] + ".requests"))

    def direct(self, ids, plays, *options, cache=None, **behavior):
        """Plain Inspect, started by hand. Returns its log and what reached the server."""
        request, port = self.request(plays, **behavior), lane._free_port()
        requests = Path(request["model"]["path"] + ".requests")
        requests.unlink(missing_ok=True)
        folder = self.work / ("direct-%d" % time.monotonic_ns())
        folder.mkdir()
        environment = dict(os.environ, LOCAL_API_KEY="none", LOCAL_BASE_URL="http://127.0.0.1:%d/v1" % port,
                           **(cache or bfcl.environment(self.home, folder)))
        with lane.leashed(lane.server_command(request, port), lane._base_env({}), self.work / "direct.log", self.work):
            time.sleep(1)
            done = subprocess.run(
                [str(self.home / "venv/bin/inspect"), "eval", "inspect_evals/bfcl", "-T", "categories=" + json.dumps(self.panel["task_args"]["categories"]),
                 "--sample-id", ",".join(ids), "--model", "openai-api/local/stand-in", "--temperature", "0", "--seed", "1", "--max-tokens", "256", "--max-samples", "1",
                 "--max-connections", "1", "--extra-body", json.dumps(lane.generation_config(request)["extra_body"]), "--display", "none", "--log-format", "json",
                 "--log-dir", str(folder / "logs"), *options],
                env=environment, cwd=str(folder), capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        return lane._load(next((folder / "logs").glob("*.json"))), self.sent(request)

    def test_the_benchmarks_own_answers_pass_and_every_request_is_the_upstream_one(self):
        plays = reference_plays(self.home, self.panel["item_ids"])
        request = self.request(plays, thinks=True)
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("complete", "finished"))
        self.assertEqual(report["summary"]["scores"]["correct"]["passed"], 40, [item for item in report["items"] if item["scores"] != {"correct": 1.0}])
        self.assertEqual((report["diagnostic"]["headline_weight"], report["summary"]["conversations"]["ended"]), (0, {"stop": 40}))
        calls = {item: sum(map(len, turns)) for item, (_question, turns) in plays.items()}
        for item in report["items"]:
            turns = len(plays[item["item_id"]][1])
            self.assertEqual((item["tool_calls"], item["user_turns"], item["replies"]), (calls[item["item_id"]], turns, calls[item["item_id"]] + turns))
            self.assertEqual(item["output_tokens"], 60 * item["replies"])
            self.assertTrue(0 < item["response_seconds"] <= item["seconds"], item)
        self.assertEqual(report["summary"]["conversations"]["without_known_time"], 0)

        ours = self.sent(request)
        self.assertEqual(len(ours), report["summary"]["conversations"]["replies"])
        allowed = {"model", "messages", "tools", "tool_choice", "temperature", "seed", "max_tokens", "chat_template_kwargs", *lane.NEUTRAL, "repetition_penalty", "samplers"}
        self.assertLessEqual(set().union(*ours), allowed, "an unexpected request field")
        self.assertEqual({message["role"] for body in ours for message in body["messages"]}, {"user", "assistant", "tool"}, "no system message")
        # Thinking from every earlier reply goes back to the server in its own field, for the model's template to keep or drop.
        for body in ours:
            for message in body["messages"]:
                self.assertEqual(message.get("reasoning_content"), "hidden" if message["role"] == "assistant" else None)
                self.assertNotIn("<think>", str(message.get("content")))

        regraded = lane.rescore(self.work / "out", self.cache)
        self.assertTrue(regraded["harness_regrade_identical"] and regraded["metrics"]["correct"]["run"] == 40, regraded)
        self.assertEqual(regraded["diagnostic"], report["diagnostic"])
        seen = report["observed"]
        self.assertEqual((seen["metrics"]["correct"]["correct_and_finished"], seen["metrics"]["correct"]["correct_and_finished_within_tokens"], seen["curves"]), (40, None, None))
        self.assertEqual((seen["output_tokens_per_item_limit"], seen["output_tokens_per_reply_limit"]), (None, 256))
        self.assertEqual(public_harness_compare.load(self.work / "out"), report, "the comparison must accept a regraded run")

        _log, direct = self.direct(self.panel["item_ids"], plays, thinks=True)
        self.assertEqual([json.dumps(body, sort_keys=True) for body in direct], [json.dumps(body, sort_keys=True) for body in ours])

    def test_bad_conversations_interrupt_resume_and_regrade(self):
        plays = reference_plays(self.home, self.panel["item_ids"])
        target = self.work / "pwned"
        attack = "__import__('os').system('touch %s')" % target
        loop, refused, mute, hostile, wrong = ids = [self.panel["item_ids"][n] for n in (3, 5, 12, 20, 35)]
        plays[loop] = (plays[loop][0], [[["fake_tool", {}]] * 200])
        plays[refused] = (plays[refused][0], [[["ls", '{"a": tru'], ["ls", {"a": "no"}], ["nothing_like_it", {"x": 1}]]])
        plays[mute] = (plays[mute][0], [[[None, ""]]] * 9)
        plays[hostile] = (plays[hostile][0], [[["get_stock_info", attack], ["get_stock_info", {"symbol": attack}], ["get_stock_info", '!!python/object/apply:os.system ["touch %s"]' % target],
                                                ["echo", {"content": attack, "file_name": "$(touch %s)" % target}]]])
        plays[wrong] = (plays[wrong][0], [])
        request, out = self.request(plays, delay=0.02, fails_every=90), self.work / "out"

        requests, stopped = Path(request["model"]["path"] + ".requests"), threading.Event()

        def interrupt():
            while not stopped.wait(0.05):
                if requests.exists() and requests.read_bytes().count(b"\n") >= 150:
                    return os.kill(os.getpid(), signal.SIGINT)

        watcher = threading.Thread(target=interrupt, daemon=True)
        watcher.start()
        try:
            first = lane.run(request, out, self.cache, poll_seconds=0.1)
        finally:
            stopped.set()
            watcher.join()
        self.assertEqual((first["state"], first["attempts"][0]["outcome"], first["summary"]["scores"]), ("incomplete", "interrupted", None))
        kept = [item for item in first["items"] if item["status"] == "graded"]
        self.assertTrue(0 < len(kept) < 40, len(kept))
        self.assertIn(loop, [item["item_id"] for item in kept], "the stopped conversation must come before the interrupt for this test to mean anything")
        second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((second["state"], second["attempts"][1]["outcome"], second["attempts"][1]["items_already_answered"]), ("complete", "finished", len(kept)))
        items = {item["item_id"]: item for item in second["items"]}
        for before in kept:
            self.assertEqual(before, items[before["item_id"]], "a finished conversation must not be asked again")
        self.assertEqual([item["item_id"] for item in second["items"]], self.panel["item_ids"])
        # Only the conversation in flight was asked again, from its first turn.
        self.assertLessEqual(len(self.sent(request)) - second["summary"]["conversations"]["replies"], max(item["replies"] for item in second["items"]))

        self.assertEqual((items[loop]["finish_reason"], items[loop]["replies"], items[loop]["scores"]), ("turn_limit", bfcl.TURN_LIMIT, {"correct": 0.0}))
        self.assertEqual((items[refused]["refused_tool_calls"], items[refused]["scores"]), (3, {"correct": 0.0}))
        self.assertTrue(items[mute]["empty_answer"])
        self.assertEqual(second["summary"]["conversations"]["without_known_time"], 0, "retries and a resume must not break the clock")
        self.assertEqual({item["item_id"] for item in second["items"] if item["scores"] == {"correct": 0.0}}, set(ids))
        self.assertFalse(target.exists() or [path for path in out.rglob("pwned*")], "a tool argument was executed")
        regraded = lane.rescore(out, self.cache)
        self.assertTrue(regraded["harness_regrade_identical"] and regraded["metrics"]["correct"]["run"] == 35, regraded)

    def test_a_reply_that_keeps_failing_ends_the_run_with_a_reason_and_a_resume_finishes_it(self):
        plays = reference_plays(self.home, self.panel["item_ids"])
        stuck = self.panel["item_ids"][4]
        # The client sends a request three times, and Inspect makes three tries of that. The third message is a tool result.
        request, out = self.request(plays, breaks={"question": plays[stuck][0], "messages": 3, "times": 9}), self.work / "out"
        first = lane.run(request, out, self.cache, poll_seconds=0.1)
        self.assertEqual((first["state"], first["attempts"][0]["outcome"], first["summary"]["scores"]), ("incomplete", "the_server_kept_failing_on_one_reply", None))
        kept = {item["item_id"]: item for item in first["items"] if item["status"] == "graded"}
        # The harness may have begun the next conversation before it stopped. That one has no outcome either.
        self.assertEqual((len(kept) > 1, stuck in kept, [item["item_id"] for item in first["items"] if item.get("gave_up")]), (True, False, [stuck]))
        self.assertEqual(len(Path(request["model"]["path"] + ".broken").read_text()), 9)
        self.assertEqual((first["items"][4]["failed_attempts"], first["items"][4]["replies"]), (3, 1))
        self.assertEqual(lane._load(out / "report.json"), first)
        second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((second["state"], second["summary"]["scores"]["correct"]["passed"]), ("complete", 40))
        self.assertEqual({item["item_id"]: item for item in second["items"] if item["item_id"] in kept}, kept)
        self.assertTrue(lane.rescore(out, self.cache)["harness_regrade_identical"])

    def test_a_conversation_that_outgrows_the_context_gives_no_score_and_says_why(self):
        report = lane.run(self.request(reference_plays(self.home, self.panel["item_ids"]), fits=2500), self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, "a_conversation_did_not_fit_the_context"))

    def test_left_out_conversations_really_cannot_be_graded(self):
        wrong, ungradable = self.panel["left_out"].values()
        for category in self.panel["task_args"]["categories"]:  # one at a time, as the categories share their first questions
            ids = [item for item in wrong if item.startswith(category)]
            log, _sent = self.direct(ids, reference_plays(self.home, ids))
            self.assertEqual({sample["id"]: sample["scores"]["bfcl_scorer"]["value"] for sample in log["samples"]}, dict.fromkeys(ids, 0))
        log, _sent = self.direct(ungradable + self.panel["item_ids"], {}, "--turn-limit", "1", "--no-fail-on-error")
        self.assertEqual({sample["id"] for sample in log["samples"] if sample.get("error")}, set(ungradable))

    def test_an_audit_of_two_real_runs_shows_every_failure_and_leaves_the_runs_alone(self):
        runs = []
        for name in ("blinded-q4", "blinded-q8"):
            request = self.request({}, thinks=name == "blinded-q8")  # never calls a tool, so every conversation fails
            request["model"]["label"] = name
            runs.append(self.work / name)
            self.assertEqual(lane.run(request, runs[-1], self.cache, poll_seconds=0.2)["summary"]["scores"]["correct"]["passed"], 0)
            self.assertTrue(lane.rescore(runs[-1], self.cache)["harness_regrade_identical"])
        before = {path: path.read_bytes() for run in runs for path in run.rglob("*") if path.is_file()}
        drawn = bfcl_audit.draw(runs, self.work / "audit", 60)
        self.assertEqual((drawn["failed_conversations"], drawn["failed_by_category"]), (80, dict.fromkeys(self.panel["task_args"]["categories"], 20)))
        for case in drawn["cases"]:
            sheet = (self.work / "audit" / ("case-%s.md" % case["case"])).read_text()
            for part in ("## Why the checker failed it", "Expected calls:", "Turn 1 is done.", "## User turn 1 of"):
                self.assertIn(part, sheet)
            self.assertRegex(sheet, "    (State|Response) mismatch")
            self.assertNotRegex(sheet, "blinded|stand-in|openai-api")
        for case in drawn["cases"]:
            for reviewer in ("r1", "r2")[:case["reviews_needed"]]:
                bfcl_audit.record(self.work / "audit", reviewer, case["case"], "model_error", "It never called a tool.")
        result = bfcl_audit.report(self.work / "audit")
        self.assertEqual((result["state"], result["verdicts"]["model_error"], result["agreement"]["share"], result["headline_weight_now"]), ("complete", 60, 1.0, 0))
        self.assertEqual({path: path.read_bytes() for run in runs for path in run.rglob("*") if path.is_file()}, before)
        log = next((runs[0] / "private/harness").glob("*.json"))
        log.write_text(log.read_text() + " ")
        with self.assertRaisesRegex(lane.HarnessError, "changed since the run"):
            bfcl_audit.draw(runs, self.work / "other", 60)

    def test_the_prepared_files_are_what_the_harness_downloads_itself(self):
        theirs = self.work / "theirs"
        _log, _sent = self.direct(self.panel["item_ids"][:1], {}, cache={"INSPECT_EVALS_CACHE_DIR": str(theirs)})
        ours = Path(bfcl.environment(self.home, self.work)["INSPECT_EVALS_CACHE_DIR"])
        files = [path.relative_to(ours) for path in ours.rglob("*") if path.is_file()]
        self.assertEqual(len(files), 32)
        for name in files:
            self.assertEqual((ours / name).read_bytes(), (theirs / name).read_bytes(), name)

    def test_neither_the_simulated_tools_nor_the_harness_can_run_text_as_code(self):
        site = lane._site_packages(self.home)
        tools = [path for path in (self.home / "scorers" / bfcl.BENCHMARK / "eval_checker").rglob("*.py") if not path.name.startswith(("memory_", "web_search"))]
        harness = [site / "inspect_evals/bfcl" / name for name in ("solve/multi_turn_solver.py", "score/multi_turn_scorer.py", "utils/tool_parsing.py")] + [site / "inspect_ai/model/_call_tools.py"]
        self.assertEqual(len(tools), 10)
        for path in tools + harness:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func)
                    self.assertFalse(name in ("eval", "exec", "compile", "open", "__import__", "yaml.load") or name.startswith(("os.", "subprocess.", "importlib.", "pickle.")), "%s calls %s" % (path.name, name))
        # Web search and memory tools cannot even be loaded: what they import is not installed.
        self.assertFalse([name for name in ("html2text", "overrides", "rank_bm25", "faiss") if (site / name).exists()])


if __name__ == "__main__":
    sys.exit(unittest.main())
