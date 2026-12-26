"""tau2-bench in the public benchmark lane: conversations from a hand-made log, the lane's steps around a run, and the real harness.

The last part needs the prepared harness, as in test_public_harness_real.py. No model runs: one stand-in server
plays scripted tool calls as the agent and another plays the customer, so no score here says anything about a model.
"""
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zipfile

from infergrade import public_harness as lane
from infergrade import public_harness_compare
from infergrade import public_harness_tau2 as tau2
from test_public_harness import make_request

PANELS = ("tau2-retail-12-v1", "tau2-retail-36-v1", "tau2-retail-114-v1")  # each is the start of the next
SALT = "tau2-retail-v1"
CAP = 100
POLICY = "<instructions>Help the user.</instructions><policy>Be kind.</policy>"
TOOLS = [{"type": "function", "function": {"name": name}} for name in ("find_user", "cancel_order")]
BEGIN = "Begin the interaction."
OVERFLOW = "Error code: 400 - request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it"
ROUNDS = (("I want to cancel my order.", [["find_user", {"name": "Ann"}], ["cancel_order", {"order": 3}]], "It is cancelled."), ("Is it really?", [], "Yes."))
# What llama-server writes for one generation, as far as the lane reads it.
GENERATION = ("0.01 I slot launch_slot_: id  0 | task -1 | sampler chain: logits -> temp-ext -> greedy\n"
              "0.01 I slot launch_slot_: id  0 | task -1 | sampler params: \n"
              "\trepeat_last_n = 64, repeat_penalty = %.3f, frequency_penalty = 0.000, presence_penalty = 0.000\n"
              "\tdry_multiplier = 0.000, dry_base = 1.750, dry_allowed_length = 2, dry_penalty_last_n = 64\n"
              "\ttop_k = 50, top_p = 0.950, min_p = 0.050, xtc_probability = 0.000, xtc_threshold = 0.100, typical_p = 1.000, temp = 0.000\n"
              "\tmirostat = 0, mirostat_lr = 0.100, mirostat_ent = 5.000, adaptive_target = -1.000, adaptive_decay = 0.900\n"
              "0.01 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0\n"
              "0.02 I slot print_timing: id  0 | task 0 |        eval time =     121.52 ms / %5d tokens (   11.05 ms per token)\n")


def talk(item="7", rounds=ROUNDS, last="Thank you. ###STOP###", score="C", why="The retail database matches the expected state.", limit=None, **change):
    """One finished conversation in Inspect's log format.

    A round is the customer's message, the agent's calls made one by one, and its answer. An answer of None is a turn that the
    harness dropped after its calls, as it does when anything raises. An answer {"error": text} is a request that failed for good.
    """
    given = [{"id": "g0", "role": "system", "content": "You are a customer.\n<scenario>\nTask %s\n</scenario>\n" % item}, {"id": "g1", "role": "user", "content": BEGIN}]
    pool, events, count = [], [], [0]
    hears, messages = [{"role": message["role"], "content": message["content"]} for message in given], list(given)
    sent, kept = [{"role": "system", "content": "attachment://policy"}], [{"id": "s0", "role": "system", "content": POLICY}]

    def said(text, calls=()):
        count[0] += 1
        return {"id": "m%d" % count[0], "role": "assistant", "content": text,
                **({"tool_calls": [{"id": "x%d" % count[0], "function": name, "arguments": arguments} for name, arguments in calls]} if calls else {})}

    def ask(customer, history, reply=None, stop="stop", error=None):
        start = len(pool)
        pool.extend(copy.deepcopy(history))
        events.append({"event": "model", **({"role": "user"} if customer else {}), "error": error,
                       "call": {"request": {"tools": None if customer else TOOLS}, "call_refs": [[start, len(pool)]], "call_key": "messages",
                                "response": None if error else {"choices": [{"message": reply}]}},
                       "output": {"choices": [{"message": reply or {"id": "none", "role": "assistant", "content": ""}, "stop_reason": stop}],
                                  **({} if error else {"usage": {"input_tokens": 10 * len(history), "output_tokens": 7}, "time": 0.5})}})

    for words, calls, answer in rounds:
        reply = said(words)
        ask(True, hears, reply)
        hears.append({"role": "assistant", "content": words})
        messages.append(copy.deepcopy(reply))
        sent.append({"role": "user", "content": words})
        kept.append({"id": "u%d" % count[0], "role": "user", "content": words})
        turn, state = list(sent), list(kept)
        for name, arguments in calls:
            reply = said("", [[name, arguments]])
            ask(False, turn, reply, "tool_calls")
            events.append({"event": "tool", "function": name, "error": None})
            turn += [{"role": "assistant", "content": "", "tool_calls": [name]}, {"role": "tool", "content": "done"}]
            state += [copy.deepcopy(reply), {"id": "t%d" % count[0], "role": "tool", "content": "done"}]
        if isinstance(answer, dict):
            ask(False, turn, error=answer["error"])
        if not isinstance(answer, str):
            continue
        reply = said(answer)
        ask(False, turn, reply)
        sent[:], kept[:] = turn + [{"role": "assistant", "content": answer}], state + [copy.deepcopy(reply)]
        hears.append({"role": "user", "content": answer})
        messages.append({"id": "h%d" % count[0], "role": "user", "content": answer})
    if last is not None:
        reply = said(last)
        ask(True, hears, reply)
        messages.append(copy.deepcopy(reply))
    if limit:
        events.append({"event": "sample_limit", "type": limit, "limit": 200})
    sample = {"id": item, "input": given, "target": "Performs required actions.", "metadata": {"instance": "RetailAgent", "task": {"id": item}},
              "messages": messages, "events": events, "events_data": {"calls": pool, "messages": []}, "attachments": {"policy": POLICY},
              "store": {"StoredAgentState:RetailAgent:messages": kept, "RetailAgentTools:RetailTools:db": {"orders": "a database"}}, "total_time": 9.0,
              "output": {"completion": last or ""}, "scores": {"retail_scorer": {"value": score, "explanation": why}}}
    return {**sample, **change}


# Stands in for Inspect's own functions where no harness is prepared: it says what it was asked, and marks the conversations in
# the log as Inspect does.
MARK = r'''
import json, sys, zipfile
path, uuids = sys.argv[1], sys.argv[2:]
open(%r, "w").write(json.dumps([path, uuids]))
old = zipfile.ZipFile(path)
kept = {name: json.loads(old.read(name)) for name in old.namelist()}
old.close()
with zipfile.ZipFile(path, "w") as new:
    for name, sample in kept.items():
        new.writestr(name, json.dumps({**sample, **({"invalidation": {"author": "infergrade"}} if sample.get("uuid") in uuids else {})}))
'''


def header(generation, **config):
    """What Inspect says it used, for a run with the lane's settings."""
    return {"status": "success", "eval": {
        "model": "openai-api/local/stand-in", "config": {"turn_limit": tau2.TURN_LIMIT, **config},
        "model_generate_config": {**generation, **tau2.GENERATE, "max_connections": 1, "max_retries": 2},
        "model_roles": {"user": {"model": "openai-api/customer/customer", "config": {}, "base_url": "http://127.0.0.1:1/v1", "args": {}}}}}


def write_log(folder, samples, name="2026-01-01T00-00-00_tau2-retail_a.eval", head=None):
    """A log as Inspect lays it out, with a compression that every Python can read."""
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(folder / name, "w", zipfile.ZIP_DEFLATED) as log:
        for sample in samples:
            log.writestr("samples/%s_epoch_1.json" % sample["id"], json.dumps(sample))
        if head:
            log.writestr("header.json", json.dumps(head))
    return folder / name


class ConversationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.logs = Path(temporary.name) / "harness"
        reader = mock.patch.object(tau2, "_python", [Path(sys.executable)])  # the hand-made logs need no Zstandard
        reader.start()
        self.addCleanup(reader.stop)
        self.good = [talk("7"), talk("9", rounds=(("Where is my parcel?", [["find_user", {"name": "Bo"}]], "On its way."),))]
        found = [tau2.facts(sample) for sample in self.good]
        self.panel = {"panel_id": "hand-made", "benchmark": tau2.BENCHMARK, "harness": "inspect", "item_ids": ["7", "9"], "strata": ["database_changes", "database_stays"],
                      "min_context_tokens": 32768, "item_sha256": [one["item_sha256"] for one in found], "agent_sha256": found[0]["agent_sha256"][0]}

    def ingest(self, *samples, **head):
        write_log(self.logs, samples, **head)
        return lane.ingest(self.logs, "m", self.panel, [], CAP)

    def test_a_conversation_is_one_item_and_the_customers_tokens_are_kept_apart(self):
        first, second = self.ingest(*self.good)
        self.assertEqual((first["status"], first["scores"], first["finish_reason"], first["hit_token_cap"], first["stratum"]), ("graded", {"correct": 1.0}, "stop", False, "database_changes"))
        self.assertEqual((first["rounds"], first["replies"], first["tool_calls"], first["reply_tokens"], first["output_tokens"]), (3, 4, 2, [7, 7, 7, 7], 28))
        self.assertEqual((first["input_tokens"], first["largest_request_tokens"], first["seconds"], first["response_seconds"]), (20 + 40 + 60 + 80, 80, 9.0, 2.0))
        self.assertEqual(first["customer"], {"replies": 3, "reply_tokens": [7, 7, 7], "input_tokens": 20 + 40 + 60, "output_tokens": 21, "largest_request_tokens": 60, "response_seconds": 1.5,
                                             "replies_cut_off": 0, "replies_cut_by_the_context": 0, "reasoning_characters": 0, "failed_attempts": 0, "gave_up": False,
                                             "did_not_fit": False})
        self.assertEqual((second["replies"], second["customer"]["replies"], second["stratum"]), (2, 2, "database_stays"))
        self.assertNotIn("cancel", json.dumps([first, second]), "an item holds no question, reply or tool text")
        summary = lane.summarize([first, second], lane.METRICS[tau2.BENCHMARK])
        self.assertEqual((summary["output_tokens"], summary["scores"]["correct"]["passed"], summary["generation_seconds"]), (42, 2, 3.0), "the agent's alone")
        shown = summary["conversations"]
        self.assertEqual((shown["customer"]["output_tokens"], shown["customer"]["replies"], shown["rounds"], shown["replies"], shown["ended"]), (35, 5, 5, 6, {"stop": 2}))
        self.assertEqual(shown["by_category"], {"database_changes": {"scheduled": 1, "graded": 1, "passed": 1}, "database_stays": {"scheduled": 1, "graded": 1, "passed": 1}})
        self.assertEqual(lane.progress(self.logs, "m", self.panel), (2, 42))
        self.assertEqual(lane.native_logs(self.logs, "m", self.panel), [self.logs / "2026-01-01T00-00-00_tau2-retail_a.eval"])

    def test_the_harness_grade_and_its_reason_are_taken_as_they_are(self):
        for value, why, wanted, note in (("I", "The retail database does not match the expected state after performing the required actions.", 0.0, "database"),
                                         ("I", "The agent did not communicate the following required info: 10.", 0.0, "information"), ("C", "The agent communicated all required info.", 1.0, None)):
            item = self.ingest(talk("7", score=value, why=why))[0]
            self.assertEqual((item["status"], item["scores"], item["grading_note"]), ("graded", {"correct": wanted}, note))
        for scores in ({}, {"retail_scorer": {"value": "N", "explanation": ""}}, {"retail_scorer": {"value": 1, "explanation": ""}}, {"other": {"value": "C"}},
                       {"retail_scorer": {"value": "C"}, "other": {"value": "C"}}):
            item = self.ingest(talk("7", scores=scores))[0]
            self.assertEqual((item["status"], item["scores"], item["counted_as_failed"], item["no_outcome"], item["harness_grade"]),
                             ("graded", {"correct": 0.0}, "the_harness_gave_a_conversation_no_single_grade", None, None), scores)
            self.assertTrue(item["model_reply"], "the model did reply")
        self.assertEqual([self.ingest(talk("7", score=value))[0]["harness_grade"] for value in ("C", "I")], [1.0, 0.0])

    def test_every_ending_is_named_and_one_that_is_not_known_counts_as_not_passed(self):
        for last, wanted in (("Bye. ###STOP###", "stop"), ("###TRANSFER###", "transfer"), ("I do not know. ###OUT-OF-SCOPE###", "out_of_scope")):
            item = self.ingest(talk("7", last=last))[0]
            self.assertEqual((item["finish_reason"], item["status"], item["hit_token_cap"]), (wanted, "graded", False))
        # The lane's own limit on replies. The harness swallows it, grades the conversation as it stands, and drops the turn in which it struck.
        stopped = self.ingest(talk("7", rounds=(("Go on.", [["find_user", {"name": "Ann"}]] * 5, None),), last=None, limit="turn", score="I", why="The retail database does not match"))[0]
        self.assertEqual((stopped["finish_reason"], stopped["status"], stopped["scores"], stopped["hit_token_cap"], stopped["replies"], stopped["replies_dropped"]),
                         ("turn_limit", "graded", {"correct": 0.0}, True, 5, 5))
        # The harness's own 100 rounds, used up without a closing word.
        endless = self.ingest(talk("7", rounds=(("And then?", [], "Then nothing."),) * tau2.ROUNDS, last=None, score="I", why="The retail database does not match"))[0]
        self.assertEqual((endless["finish_reason"], endless["status"], endless["rounds"], endless["hit_token_cap"]), ("message_limit", "graded", 100, True))
        unknown = "a_conversation_ended_without_a_closing_word_or_a_known_limit"
        # A conversation that a limit stopped keeps the harness's grade, also when that is a pass: the task needed no change, and the
        # agent that never stopped calling changed nothing. The summary says how many passes are of that kind.
        looped = talk("9", rounds=(("Go on.", [["find_user", {"name": "Ann"}]] * 5, None),), last=None, limit="turn", score="C")
        panel = dict(self.panel, item_sha256=[self.panel["item_sha256"][0], tau2.facts(looped)["item_sha256"]])
        write_log(self.logs, [talk("7"), looped])
        items = lane.ingest(self.logs, "m", panel, [], CAP)
        shown = lane.summarize(items, ("correct",))
        self.assertEqual((items[1]["finish_reason"], items[1]["scores"], items[1]["hit_token_cap"], shown["scores"]["correct"]["passed"], shown["conversations"]["passed_on_a_limit"]),
                         ("turn_limit", {"correct": 1.0}, True, 2, 1))
        self.assertEqual(lane.summarize(self.ingest(*self.good), ("correct",))["conversations"]["passed_on_a_limit"], 0)
        # The harness passed each of these. Without a known ending that pass is not counted, and the item says both.
        for change, wanted in (({"last": None}, "unfinished"), ({"limit": "time"}, "stop"), ({"limit": "token"}, "stop")):
            item = self.ingest(talk("7", **change), self.good[1])[0]
            self.assertEqual((item["status"], item["scores"], item["model_reply"], item["finish_reason"], item["counted_as_failed"], item["no_outcome"], item["harness_grade"]),
                             ("graded", {"correct": 0.0}, True, wanted, unknown, None, 1.0), change)
        # One that ended in an error, or that Inspect was asked to run again, counts nowhere: a continued run asks it again.
        for change in ({"error": {"message": "boom"}}, {"invalidation": {"author": "infergrade", "reason": "a server failed"}}):
            item = self.ingest(talk("7", **change), self.good[1])[0]
            self.assertEqual((item["status"], item["scores"], item["model_reply"], item["finish_reason"], item["counted_as_failed"], item["no_outcome"]), ("ungraded", None, False, "error", None, None), change)
        # A conversation that ended in an error is asked again by a retry, so a log that holds nothing else holds nothing finished.
        self.assertEqual([item["status"] for item in self.ingest(talk("7", error={"message": "boom"}))], ["missing", "missing"])

    def test_a_request_that_was_too_long_counts_against_the_model_and_one_that_a_server_failed_on_leaves_no_grade(self):
        refused = (("I want to cancel my order.", [["find_user", {"name": "Ann"}]], {"error": OVERFLOW}), ("Hello? Are you there?", [], "Yes."))
        # The harness graded each as passed, with a turn that never happened.
        # Longer than the context: the model did not finish within the context it was given. Not passed, and the run keeps its score.
        item = self.ingest(talk("7", rounds=refused), self.good[1])[0]
        self.assertEqual((item["status"], item["scores"], item["model_reply"], item["gave_up"], item["did_not_fit"]), ("graded", {"correct": 0.0}, True, True, True))
        self.assertEqual((item["counted_as_failed"], item["no_outcome"], item["harness_grade"], item["grading_note"]), ("a_conversation_did_not_fit_the_context", None, 1.0, None))
        self.assertEqual((item["replies"], item["replies_dropped"], item["failed_attempts"], item["finish_reason"]), (2, 1, 1, "stop"), "the call before the failure was made and then dropped")
        items = lane.ingest(self.logs, "m", self.panel, [], CAP)
        self.assertEqual((tau2.failure(items), tau2.no_outcome(items), tau2.no_outcome(items, True), tau2.log_problem(self.logs, items, False)), (None,) * 4)
        summary = lane.summarize(items, ("correct",))
        shown = summary["conversations"]
        self.assertEqual((summary["scores"]["correct"]["passed"], summary["graded"], shown["with_a_request_that_failed_for_good"], shown["without_an_outcome"]), (1, 2, {"agent": 1, "customer": 0}, {}))
        self.assertEqual(shown["counted_as_not_passed"], {
            "outgrew_the_context": {"agent": 1, "customer": 0}, "came_to_nothing": {}, "conversations": 1, "passed_by_the_harness": 1, "passed_if_they_had_passed": 2, "rate_if_they_had_passed": 1.0,
            "in_words": "Of 2 conversations, 1 grew longer than the model's context. They count as not passed. The score is 1 of 2; had all of them passed, it would be 2 of 2."})
        # Any other failure of the server on that request is not the model's: no grade, no score, and the run ends under its name.
        reason = "the_server_kept_failing_on_one_reply"
        item = self.ingest(talk("7", rounds=(refused[0][:2] + ({"error": "Error code: 500 - busy"},), refused[1])), self.good[1])[0]
        self.assertEqual((item["status"], item["scores"], item["model_reply"], item["gave_up"], item["did_not_fit"], item["no_outcome"], item["counted_as_failed"]), ("ungraded", None, False, True, False, reason, None))
        items = lane.ingest(self.logs, "m", self.panel, [], CAP)
        self.assertEqual((tau2.failure(items), tau2.no_outcome(items), tau2.log_problem(self.logs, items, True), tau2.log_problem(self.logs, items, False)), (reason,) * 4)
        summary = lane.summarize(items, ("correct",))
        self.assertEqual((summary["scores"], summary["conversations"]["without_an_outcome"], summary["conversations"]["counted_as_not_passed"]["passed_if_they_had_passed"]), (None, {reason: 1}, None))
        # Both in one conversation: the server's failure decides, and a continued run asks the conversation again.
        both = (refused[0], ("Hello? Are you there?", [], {"error": "Error code: 500 - busy"}), ("Hello?", [], "Yes."))
        item = self.ingest(talk("7", rounds=both), self.good[1])[0]
        self.assertEqual((item["status"], item["no_outcome"], item["counted_as_failed"], item["did_not_fit"]), ("ungraded", reason, None, True))
        # The customer's server: its last request is refused, and the harness's 100 rounds go by.
        sample = talk("7", last=None)
        asked = [event for event in sample["events"] if event.get("role") == "user"][-1]
        sample["events"] += [{**copy.deepcopy(asked), "error": OVERFLOW, "output": {"choices": []}, "call": {**asked["call"], "call_refs": [[0, 3]], "response": None}}]
        item = self.ingest(sample)[0]
        self.assertEqual((item["status"], item["customer"]["gave_up"], item["customer"]["did_not_fit"], item["gave_up"]), ("graded", True, True, False))
        self.assertEqual((tau2.failure([item]), item["counted_as_failed"], item["scores"]), (None, "a_conversation_did_not_fit_the_customers_context", {"correct": 0.0}))
        self.assertEqual(lane.summarize(self.ingest(sample), ("correct",))["conversations"]["counted_as_not_passed"]["outgrew_the_context"], {"agent": 0, "customer": 1})
        sample["events"][-1]["error"] = "Connection error."
        self.assertEqual(tau2.failure(self.ingest(sample)), "the_customers_server_kept_failing_on_one_reply")

    def test_a_reply_that_the_server_could_not_read_is_the_models_failure_and_the_grade_stands(self):
        unread = "Error code: 500 - Failed to parse input at pos 12: <tool_call>\n<function=cancel_order"
        rounds = (("I want to cancel my order.", [["find_user", {"name": "Ann"}]], {"error": unread}), ("Hello? Are you there?", [], "Yes."))
        item = self.ingest(talk("7", rounds=rounds, score="I", why="The retail database does not match"), self.good[1])[0]
        self.assertEqual((item["status"], item["scores"], item["no_outcome"], item["gave_up"], item["did_not_fit"]), ("graded", {"correct": 0.0}, None, False, False))
        self.assertEqual((item["replies_the_server_could_not_read"], item["replies"], item["replies_dropped"], item["failed_attempts"]), (1, 2, 1, 1), "the call before it was made and then dropped")
        items = lane.ingest(self.logs, "m", self.panel, [], CAP)
        shown = lane.summarize(items, ("correct",))
        self.assertEqual((tau2.no_outcome(items), shown["scores"]["correct"]["passed"], shown["conversations"]["replies_the_server_could_not_read"],
                          shown["conversations"]["with_a_request_that_failed_for_good"]), (None, 1, 1, {"agent": 0, "customer": 0}))
        # What b13368 does with a broken call instead: status 200 and the arguments as far as they got. Inspect refuses the call and tells the model.
        sample = talk("7")
        next(event for event in sample["events"] if event["event"] == "tool")["error"] = {"type": "parsing", "message": "Error parsing the following tool call arguments"}
        [event for event in sample["events"] if event["event"] == "tool"][1]["error"] = {"type": "unknown", "message": "Order not found"}
        item = self.ingest(sample, self.good[1])[0]
        self.assertEqual((item["status"], item["refused_tool_calls"], item["tool_calls_not_json"], item["replies_the_server_could_not_read"]), ("graded", 2, 1, 0))
        self.assertEqual(lane.summarize([item], ("correct",))["conversations"]["tool_calls_not_json"], 1)
        # Exactly that failure and nothing wider: the status, and the first words of the server's message.
        for error in ("Error code: 500 - busy", "Error code: 400 - Failed to parse input at pos 12", "Error code: 500 - Failed to parse tools: x",
                      "Connection error.", "Error code: 500 - failed to parse input at pos 12", "x Error code: 500 - Failed to parse input at pos 12"):
            item = self.ingest(talk("7", rounds=(rounds[0][:2] + ({"error": error},), rounds[1])), self.good[1])[0]
            self.assertEqual((item["status"], item["gave_up"], item["replies_the_server_could_not_read"], item["no_outcome"]), ("ungraded", True, 0, "the_server_kept_failing_on_one_reply"), error)
        # The customer has no tools to call. A reply of its that the server cannot read is the customer's server failing.
        sample = talk("7", last=None)
        asked = [event for event in sample["events"] if event.get("role") == "user"][-1]
        sample["events"] += [{**copy.deepcopy(asked), "error": unread, "output": {"choices": []}, "call": {**asked["call"], "call_refs": [[0, 3]], "response": None}}]
        item = self.ingest(sample, self.good[1])[0]
        self.assertEqual((item["status"], item["customer"]["gave_up"], item["replies_the_server_could_not_read"], item["no_outcome"]),
                         ("ungraded", True, 0, "the_customers_server_kept_failing_on_one_reply"))

    def test_a_failed_try_that_is_sent_again_and_answered_changes_nothing_but_a_count(self):
        plain = self.ingest(*self.good)[0]
        # As Inspect logs it: the request is one event with its reply, and a count of the tries before it.
        sample = talk("7")
        for event in sample["events"]:
            if event["event"] == "model":
                event["retries"] = 1 if event.get("role") == "user" else 2
        again = self.ingest(sample, self.good[1])[0]
        self.assertEqual((again["failed_attempts"], again["customer"]["failed_attempts"], again["gave_up"], again["customer"]["gave_up"]), (8, 3, False, False))
        self.assertEqual({**again, "failed_attempts": 0, "customer": {**again["customer"], "failed_attempts": 0}}, plain)
        self.assertEqual((tau2.failure([again]), lane.summarize([again], ("correct",))["conversations"]["failed_attempts"]), (None, 8))
        # A request to the customer that failed every time: the harness asks the same again in its next round, where it is answered.
        sample = talk("7")
        place, asked = next((n, event) for n, event in enumerate(sample["events"]) if event.get("role") == "user")
        sample["events"].insert(place, {**copy.deepcopy(asked), "error": "busy", "retries": 2, "output": {"choices": []}})
        again = self.ingest(sample, self.good[1])[0]
        self.assertEqual((again["status"], again["customer"]["failed_attempts"], again["customer"]["gave_up"], again["failed_attempts"]), ("graded", 3, False, 0))

    def test_a_run_has_no_score_after_a_servers_failure_or_when_too_many_conversations_came_to_nothing(self):
        self.assertEqual((len(set(tau2.NO_OUTCOME)), tau2.OUTGREW + tau2.SERVER + tau2.OTHER), (9, tau2.NO_OUTCOME))
        self.assertEqual((len(tau2.OUTGREW), len(tau2.SERVER), len(tau2.OTHER)), (2, 2, 5))
        self.assertEqual((tau2.FINAL, set(tau2.FINAL) & set(tau2.NO_OUTCOME)), ((tau2.TOO_MANY,), set()), "only this ending cannot be continued, and it is no conversation's own name")
        passed, missing = {"scores": {"correct": 1.0}, "counted_as_failed": None, "no_outcome": None}, {"item_id": "x", "status": "missing", "scores": None}

        def counted(name):
            return {"scores": {"correct": 0.0}, "counted_as_failed": name, "no_outcome": None}

        # A server's failure names the run, the model's server before the customer's, whatever else happened and in whatever order.
        for place, name in enumerate(tau2.SERVER):
            items = [counted(tau2.OTHER[0]), passed, missing] + [{"scores": None, "no_outcome": later} for later in reversed(tau2.SERVER[place:])]
            self.assertEqual((tau2.failure(items), tau2.no_outcome(items), tau2.no_outcome(items, True)), (name,) * 3)
        # Conversations that came to nothing: one in twenty, and one on a smaller panel, and the run keeps its score. Every kind counts the same.
        for name in tau2.OTHER:
            for size, most in ((12, 1), (36, 1), (40, 2), (114, 5)):
                self.assertEqual([tau2.no_outcome([counted(name)] * count + [passed] * (size - count)) for count in (most, most + 1)], [None, tau2.TOO_MANY], (name, size))
            self.assertIsNone(tau2.failure([counted(name)] * 12))
        # Of two conversations, one is fewer than the limit while the run is under way and more than the score can carry at its end.
        self.assertEqual([tau2.no_outcome([counted(tau2.OTHER[0]), passed], finished) for finished in (False, True)], [None, tau2.TOO_MANY])
        # While a run is under way the conversations that are still to come count as scheduled.
        self.assertEqual([tau2.no_outcome([counted(tau2.OTHER[0])] * 5 + [passed] * 9 + [missing] * rest) for rest in (100, 85)], [None, tau2.TOO_MANY])
        # Once it has ended, they must also be fewer than half the width of the score's 95% interval, which is 4.0% of 114 conversations
        # at 109 passes and 9.0% at 60. Five are 4.4%.
        many = [counted(tau2.OTHER[1])] * 5
        self.assertEqual([tau2.no_outcome(many + [passed] * 109, finished) for finished in (False, True)], [None, tau2.TOO_MANY])
        self.assertEqual([tau2.no_outcome(many + [passed] * 60 + [{**passed, "scores": {"correct": 0.0}}] * 49, finished) for finished in (False, True)], [None, None])
        # A conversation that outgrew a context is the model's own result: no number of them takes the score away.
        for name in tau2.OUTGREW:
            self.assertEqual((tau2.no_outcome([counted(name)] * 50 + [passed] * 64, True), tau2.too_many([counted(name)] * 114, True)), (None, False))
        self.assertIsNone(tau2.no_outcome([passed]))
        graded = self.ingest(*self.good)
        shown = lane.summarize(graded, ("correct",))["conversations"]
        self.assertEqual(([item["no_outcome"] for item in graded], [item["counted_as_failed"] for item in graded], shown["without_an_outcome"]), ([None, None], [None, None], {}))
        self.assertEqual(shown["counted_as_not_passed"], {"outgrew_the_context": {"agent": 0, "customer": 0}, "came_to_nothing": {}, "conversations": 0, "passed_by_the_harness": 0,
                                                          "passed_if_they_had_passed": 2, "rate_if_they_had_passed": 1.0, "in_words": "Every conversation's result is the harness's own grade."})

    def test_a_failed_request_that_the_log_holds_no_request_for_is_counted_like_any_other(self):
        # Inspect logs such an event when a request fails before it is sent. It names nobody's instructions, so there is nothing to check it against.
        def failed(customer, error="Connection error."):
            return {"event": "model", **({"role": "user"} if customer else {}), "error": error, "call": None, "output": {"choices": []}}

        plain = self.ingest(*self.good)[0]
        for customer in (False, True):
            sample = talk("7")
            place = next(n for n, event in enumerate(sample["events"]) if event["event"] == "model" and (event.get("role") == "user") == customer)
            sample["events"].insert(place, failed(customer))  # then the request is sent, and answered
            item = self.ingest(sample, self.good[1])[0]
            side = item["customer"] if customer else item
            self.assertEqual((item["status"], side["failed_attempts"], side["gave_up"], tau2.no_outcome([item])), ("graded", 1, False, None), customer)
            self.assertEqual({**item, "failed_attempts": 0, "customer": {**item["customer"], "failed_attempts": 0}}, plain)
        # The agent's request fails, and the customer is asked before the agent is asked again: that turn never happened.
        sample = talk("7")
        place = next(n for n, event in enumerate(sample["events"]) if event["event"] == "model" and event.get("role") != "user")
        sample["events"].insert(place - 1, failed(False))
        item = self.ingest(sample, self.good[1])[0]
        self.assertEqual((item["status"], item["failed_attempts"], item["gave_up"], tau2.no_outcome([item])), ("ungraded", 1, True, "the_server_kept_failing_on_one_reply"))
        # The customer's last request fails and is never answered.
        sample = talk("7", last=None)
        sample["events"].append(failed(True, OVERFLOW))
        item = self.ingest(sample, self.good[1])[0]
        self.assertEqual((item["status"], item["customer"]["gave_up"], item["counted_as_failed"], tau2.failure([item])), ("graded", True, "a_conversation_did_not_fit_the_customers_context", None))

    def test_a_turn_that_the_harness_dropped_without_a_server_failing_stays_the_models(self):
        # An error inside a tool ends the agent's turn. Its replies are thrown away, and what its calls changed stays changed.
        rounds = (("I want to cancel my order.", [["find_user", {"name": "Ann"}], ["cancel_order", {"order": 3}]], None), ("Hello?", [], "It is cancelled."))
        item = self.ingest(talk("7", rounds=rounds, score="I", why="The retail database does not match"), self.good[1])[0]
        self.assertEqual((item["status"], item["scores"], item["replies"], item["replies_dropped"], item["tool_calls"], item["gave_up"]), ("graded", {"correct": 0.0}, 3, 2, 2, False))
        items = lane.ingest(self.logs, "m", self.panel, [], CAP)
        self.assertEqual((tau2.failure(items), lane.summarize(items, ("correct",))["conversations"]["replies_dropped"]), (None, 2))

    def test_a_conversation_without_a_reply_of_the_model_never_passes(self):
        # A customer that says its closing word at once. The harness passes such a conversation when the task needs no change.
        hasty = "the_customer_ended_a_conversation_before_the_agent_replied"
        item = self.ingest(talk("7", rounds=(), last="###STOP###"), self.good[1])[0]
        self.assertEqual((item["status"], item["scores"], item["model_reply"], item["replies"], item["finish_reason"], item["counted_as_failed"], item["harness_grade"]),
                         ("graded", {"correct": 0.0}, True, 0, "stop", hasty, 1.0))
        items = lane.ingest(self.logs, "m", self.panel, [], CAP)
        shown = lane.summarize(items, ("correct",))
        self.assertEqual((shown["scores"]["correct"]["passed"], shown["conversations"]["counted_as_not_passed"]["came_to_nothing"], shown["conversations"]["counted_as_not_passed"]["passed_by_the_harness"]), (1, {hasty: 1}, 1))
        self.assertEqual(shown["conversations"]["counted_as_not_passed"]["in_words"],
                         "Of 2 conversations, 1 came to nothing that can be trusted. They count as not passed. The score is 1 of 2; had all of them passed, it would be 2 of 2.")
        # One of two is too many for a score at the end. One of twelve is not: see the test of the limit.
        self.assertEqual((tau2.failure(items), tau2.no_outcome(items), tau2.log_problem(self.logs, items, True)), (None, None, tau2.TOO_MANY))

    def test_cut_off_empty_and_overlong_replies_are_seen_on_each_side(self):
        def change(sample, customer, place, **output):
            events = [event for event in sample["events"] if event["event"] == "model" and (event.get("role") == "user") == customer]
            choice = events[place]["output"]["choices"][0]
            choice.update({name: value for name, value in output.items() if name == "stop_reason"})
            events[place]["output"]["usage"].update({name: value for name, value in output.items() if name != "stop_reason"})
            return sample

        cut = self.ingest(change(talk("7"), False, 1, stop_reason="max_tokens", output_tokens=CAP))[0]
        self.assertEqual((cut["status"], cut["replies_cut_off"], cut["hit_token_cap"], cut["reply_tokens"]), ("graded", 1, True, [7, CAP, 7, 7]))
        whole = self.ingest(change(talk("7"), False, 1, output_tokens=CAP))[0]
        self.assertEqual((whole["replies_cut_off"], whole["hit_token_cap"]), (0, False), "a reply that ended by itself at exactly the limit is whole")
        for customer, output in ((False, {"output_tokens": CAP + 1}), (False, {"output_tokens": None}), (False, {"stop_reason": "content_filter"}), (False, {"stop_reason": "unknown"}),
                                 (True, {"output_tokens": tau2.REPLY_LIMIT + 1}), (True, {"output_tokens": 0}), (True, {"stop_reason": "tool_calls"}), (True, {"stop_reason": "unknown"})):
            items = self.ingest(change(talk("7"), customer, 0, **output), self.good[1])
            why = "a_reply_of_the_%s_has_no_known_ending_or_length" % ("customer" if customer else "agent")
            self.assertEqual((items[0]["status"], items[0]["scores"], items[0]["counted_as_failed"], items[0]["no_outcome"]), ("graded", {"correct": 0.0}, why, None), (customer, output))
            # Each has a name and counts as not passed: the harness holds the conversation as finished and would never ask it again.
            self.assertEqual((tau2.no_outcome(items), tau2.failure(items), tau2.log_problem(self.logs, items, True), tau2.log_problem(self.logs, items, False)), (None, None, tau2.TOO_MANY, None))
            shown = lane.summarize(items, ("correct",))["conversations"]
            self.assertEqual((shown["without_an_outcome"], shown["counted_as_not_passed"]["came_to_nothing"]), ({}, {why: 1}))
        rambling = self.ingest(change(talk("7"), True, 0, stop_reason="max_tokens", output_tokens=tau2.REPLY_LIMIT))[0]
        self.assertEqual((rambling["status"], rambling["customer"]["replies_cut_off"], rambling["replies_cut_off"], rambling["hit_token_cap"]), ("graded", 1, 0, False))
        unknown = self.ingest(change(talk("7"), False, 2, input_tokens=None))[0]
        self.assertEqual((unknown["status"], unknown["input_tokens"], unknown["largest_request_tokens"], unknown["output_tokens"]), ("graded", None, None, 28))
        silent = talk("7", rounds=(("Hello.", [], ""), ("Hello?", [], "Yes.")))
        self.assertTrue(self.ingest(silent)[0]["empty_answer"])

    def test_a_reply_that_the_context_cut_short_is_not_the_models_own_cut_off(self):
        # As llama-server b13368 does it: a request that fits with too little room is answered, and the reply ends where the context
        # does, with the finish reason of a reply that reached its limit. 625 tokens read and 143 written in a context of 768, with 512 asked for.
        def change(sample, customer, place, **output):
            events = [event for event in sample["events"] if event["event"] == "model" and (event.get("role") == "user") == customer]
            events[place]["output"]["choices"][0].update({name: value for name, value in output.items() if name == "stop_reason"})
            events[place]["output"]["usage"].update({name: value for name, value in output.items() if name != "stop_reason"})
            return sample

        agent, customer = "a_conversation_did_not_fit_the_context", "a_conversation_did_not_fit_the_customers_context"
        for who, output, why in ((False, {"stop_reason": "max_tokens", "output_tokens": 40}, agent), (True, {"stop_reason": "max_tokens", "output_tokens": 40}, customer),
                                 (False, {"stop_reason": "model_length"}, agent), (True, {"stop_reason": "model_length"}, customer)):
            items = self.ingest(change(talk("7"), who, 1, **output), self.good[1])
            side = items[0]["customer"] if who else items[0]
            self.assertEqual((items[0]["status"], items[0]["scores"], items[0]["model_reply"], items[0]["counted_as_failed"], items[0]["no_outcome"]), ("graded", {"correct": 0.0}, True, why, None), (who, output))
            self.assertEqual((side["did_not_fit"], side["replies_cut_by_the_context"], side["replies_cut_off"], side["gave_up"]), (True, 1, 0, False), "no request failed, and it is no cut-off of its own")
            # The run keeps its score, and goes on: nothing here ends it.
            self.assertEqual((tau2.failure(items), tau2.no_outcome(items, True), tau2.log_problem(self.logs, items, False)), (None,) * 3)
            shown = lane.summarize(items, ("correct",))
            self.assertEqual((shown["scores"]["correct"]["passed"], shown["conversations"]["counted_as_not_passed"]["outgrew_the_context"]), (1, {"agent": int(not who), "customer": int(who)}))
        self.assertTrue(self.ingest(change(talk("7"), False, 1, stop_reason="max_tokens", output_tokens=40))[0]["hit_token_cap"])
        # With the size of the context known, a request and its reply that fill it count too, however the reply ended. The agent's
        # longest request reads 80 tokens and its reply has 7, the customer's reads 60.
        for sizes, why in (({"agent": 87, "customer": 4096}, agent), ({"agent": 4096, "customer": 67}, customer), ({"agent": 88, "customer": 68}, None), ({}, None)):
            with mock.patch.dict(tau2._contexts, sizes, clear=True):
                items = self.ingest(talk("7"), self.good[1])
            self.assertEqual((items[0]["counted_as_failed"], items[0]["status"], items[0]["scores"]), (why, "graded", {"correct": 0.0 if why else 1.0}), sizes)
        # A run and a regrade tell the reader the two sizes when they verify the harness, and no other run's sizes stay behind.
        with mock.patch.object(tau2, "_python", []), mock.patch.dict(tau2._contexts, {"agent": 1}, clear=True):
            tau2.verified(Path("/h"), {"server": {"context_tokens": 32768}, "customer": {"context_tokens": 16384}})
            self.assertEqual((tau2._contexts, tau2._python), ({"agent": 32768, "customer": 16384}, [Path("/h/venv/bin/python")]))
            tau2.verified(Path("/h"))
            self.assertEqual(tau2._contexts, {"agent": None, "customer": None})

    def test_changed_conversations_are_refused(self):
        def other_task(sample):
            sample["metadata"]["task"]["evaluation_criteria"] = {"actions": []}

        def other_scenario(sample):
            sample["input"][0]["content"] += "You are rich."
            sample["messages"][0]["content"] += "You are rich."
            for message in sample["events_data"]["calls"]:
                if message["role"] == "system" and message["content"] != "attachment://policy":
                    message["content"] += "You are rich."

        def other_policy(sample):
            sample["attachments"]["policy"] = POLICY + " Refunds are free."

        def other_tools(sample):
            sample["events"][1]["call"]["request"]["tools"] = TOOLS[:1]

        def customer_given_a_tool(sample):
            sample["events"][0]["call"]["request"]["tools"] = TOOLS

        def customer_given_other_words(sample):
            sample["events_data"]["calls"][1]["content"] = "Begin, and be rude."

        def graded_on_another_answer(sample):
            next(message for message in sample["messages"][2:] if message["role"] == "user")["content"] = "It is cancelled, and here is 10."

        def graded_on_another_message_of_the_customer(sample):
            sample["messages"][2]["content"] = "Cancel everything."

        def begins_with_other_words(sample):
            sample["messages"][1] = {**sample["messages"][1], "content": "Begin, and be rude."}

        def agent_missed_two_messages(sample):
            store = sample["store"]["StoredAgentState:RetailAgent:messages"]
            store[:] = [message for message in store if message["role"] != "user" or message["content"] == "I want to cancel my order."]

        def agent_given_another_message(sample):
            next(message for message in sample["store"]["StoredAgentState:RetailAgent:messages"] if message["role"] == "user")["content"] = "Cancel everything."

        def agent_kept_another_call(sample):
            next(message for message in sample["store"]["StoredAgentState:RetailAgent:messages"] if message.get("tool_calls"))["tool_calls"][0]["arguments"] = {"name": "Bo"}

        # The customer speaks three times and the agent's two later turns are dropped, so the agent's side holds all three messages.
        ignored = talk("7", rounds=(("I want to cancel my order.", [], "Which one?"), ("The last one.", [], None), ("Hello?", [], None)), last="###STOP###")
        self.assertEqual(self.ingest(copy.deepcopy(ignored))[0]["status"], "graded")
        agent_missed_two_messages(ignored)
        with self.assertRaisesRegex(lane.HarnessError, "other messages than the customer's"):
            self.ingest(ignored)
        for change, wanted in ((other_task, "not the pinned one"), (other_scenario, "not the pinned one"), (other_policy, "not asked as the benchmark asks it"),
                               (begins_with_other_words, "does not begin with the task's own messages"),
                               (other_tools, "not asked as the benchmark asks it"), (customer_given_a_tool, "not asked as the benchmark asks it"),
                               (customer_given_other_words, "not asked as the benchmark asks it"), (graded_on_another_answer, "graded on other replies of the agent"),
                               (graded_on_another_message_of_the_customer, "graded on other replies of the customer"),
                               (agent_given_another_message, "other messages than the customer's"), (agent_kept_another_call, "other replies of the agent than the server gave")):
            sample = talk("7")
            change(sample)
            with self.assertRaisesRegex(lane.HarnessError, wanted, msg=change.__name__):
                self.ingest(sample)
        with self.assertRaisesRegex(lane.HarnessError, "never scheduled"):
            self.ingest(talk("8"))
        twice = write_log(self.logs, [talk("7")])
        with zipfile.ZipFile(twice, "a", zipfile.ZIP_DEFLATED) as log:
            log.writestr("samples/7_epoch_2.json", json.dumps(talk("7", last="Bye. ###STOP###")))
        self.assertEqual([item["status"] for item in lane.ingest(self.logs, "m", self.panel, [], CAP)], ["duplicated", "missing"])

    def test_a_conversation_that_a_continued_run_saved_again_under_its_name_counts_once(self):
        # Inspect's retry writes the conversation that was under way when the run stopped, marked as failed, and later the whole one.
        # Until then it must not end the continued run, whatever it looks like: it may hold no reply of the agent, or a request that was cut short.
        for rounds in ((), (("I want to cancel my order.", [], {"error": "Connection error."}),)):
            cancelled = self.ingest(talk("7", rounds=rounds, last=None if rounds else "I want to", error={"message": "cancelled"}, scores={}), self.good[1])
            self.assertEqual((cancelled[0]["status"], cancelled[0]["finish_reason"], tau2.no_outcome(cancelled), tau2.failure(cancelled)), ("ungraded", "error", None, None))
        # Stopped after its first round: Inspect saves the customer's side with the agent's answer in it, and nothing of the agent's side.
        # The two no longer agree, and that must not stop the reading: nothing is checked in a conversation that is asked again anyway.
        stopped = talk("7", rounds=ROUNDS[:1], last="Is it really?", error={"message": "CancelledError()"}, scores={})
        stopped["store"] = {}
        for change in ({}, {"metadata": {"instance": "RetailAgent", "task": {"id": "another"}}}, {"attachments": {"policy": "Another policy."}}):
            cancelled = self.ingest({**stopped, **change}, self.good[1])
            self.assertEqual((cancelled[0]["status"], cancelled[0]["scores"], cancelled[0]["finish_reason"], cancelled[0]["model_reply"], tau2.no_outcome(cancelled)),
                             ("ungraded", None, "error", False, None), change)
        self.assertEqual(lane.progress(self.logs, "m", self.panel)[0], 1, "it is not among the finished ones")
        with self.assertRaisesRegex(lane.HarnessError, "graded on other replies of the agent"):  # the same conversation without the error is refused
            self.ingest({**stopped, "error": None}, self.good[1])
        path = write_log(self.logs, [talk("7", rounds=ROUNDS[:1], last=None, error={"message": "cancelled"}, scores={}), self.good[1]])
        with self.assertWarns(UserWarning), zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as log:
            log.writestr("samples/7_epoch_1.json", json.dumps(self.good[0]))
        items = lane.ingest(self.logs, "m", self.panel, [], CAP)
        self.assertEqual([(item["status"], item["finish_reason"], item["replies"]) for item in items], [("graded", "stop", 4), ("graded", "stop", 2)])
        self.assertEqual(lane.progress(self.logs, "m", self.panel)[0], 2)

    def test_only_what_is_new_in_a_log_is_read_again_and_the_database_is_never_kept(self):
        self.ingest(self.good[0])
        with mock.patch.object(tau2, "facts", wraps=tau2.facts) as read:
            self.assertEqual([item["status"] for item in lane.ingest(self.logs, "m", self.panel, [], CAP)], ["graded", "missing"])
            self.assertEqual(read.call_count, 0, "an unchanged log is not opened again")
            self.assertEqual([item["status"] for item in self.ingest(*self.good)], ["graded", "graded"])
            self.assertEqual([call.args[0]["id"] for call in read.call_args_list], ["9"], "only the conversation that was added")
            self.assertEqual(list(read.call_args.args[0]["store"]), ["StoredAgentState:RetailAgent:messages"], "the shop's database stays in the file")
        # The log with the most finished conversations counts, and of two such the newer one: a retry begins by copying them.
        write_log(self.logs, [self.good[0]], name="2026-01-02T00-00-00_tau2-retail_b.eval")
        self.assertEqual(tau2.latest_log(self.logs).name, "2026-01-01T00-00-00_tau2-retail_a.eval")
        write_log(self.logs, self.good, name="2026-01-03T00-00-00_tau2-retail_c.eval", head={"status": "error"})
        self.assertEqual((tau2.latest_log(self.logs).name, tau2.newest_status(self.logs)), ("2026-01-03T00-00-00_tau2-retail_c.eval", "error"))
        (self.logs / "2026-01-04T00-00-00_tau2-retail_d.eval").write_bytes(b"not a zip file")
        self.assertEqual(tau2.latest_log(self.logs).name, "2026-01-03T00-00-00_tau2-retail_c.eval")

    def test_the_settings_the_limit_and_the_customers_sampler_are_checked_after_a_run(self):
        request = dict(make_request(self.logs.parent), panel="tau2-retail-12-v1")
        generation = lane.generation_config(request)

        def problems(log=GENERATION % (1.0, 7), head=None, **config):
            items = self.ingest(*self.good, head=head or header(generation, **config))
            (self.logs.parent / "customer.log").write_text(log * 5)
            return (tau2.settings_problem(tau2.latest_log(self.logs), "stand-in", generation, tau2.GENERATE), tau2.log_problem(self.logs, items, True))

        self.assertEqual(problems(), (None, None))
        for config in ({"turn_limit": 50}, {"turn_limit": None}, {"message_limit": 10}, {"time_limit": 60}, {"token_limit": 1000}):
            self.assertEqual(problems(**config), (None, "harness_used_other_settings"), config)
        other = header(generation)
        other["eval"]["model_roles"]["user"]["model"] = "openai-api/customer/another"
        self.assertEqual(problems(head=other)[1], "harness_used_other_settings")
        for name, value in (("config", {"temperature": 1.0}), ("args", {"api_key": "x"})):
            other = header(generation)
            other["eval"]["model_roles"]["user"][name] = value
            self.assertEqual(problems(head=other)[1], "harness_used_other_settings", name)
        other = header(generation)
        del other["eval"]["model_roles"]["user"]
        self.assertEqual(problems(head=other)[1], "harness_used_other_settings")
        for change in ({"reasoning_history": "all"}, {"temperature": 0.7}, {"max_tokens": 9}):
            other = header(generation)
            other["eval"]["model_generate_config"].update(change)
            self.assertEqual(problems(head=other)[0], "harness_used_other_settings", change)
        self.assertEqual(tau2.settings_problem(tau2.latest_log(self.logs), "another", generation, tau2.GENERATE), "harness_used_other_settings")
        # The customer's own server log: a generation for every reply, greedy, and with nothing of the model file's own sampler.
        self.assertEqual(problems(log=GENERATION % (1.1, 7))[1], "customers_server_used_another_sampler")
        self.assertEqual(problems(log=GENERATION % (1.0, 8))[1], "customers_server_log_does_not_account_for_every_reply")
        self.assertEqual(problems(log=(GENERATION % (1.0, 7)).replace("greedy", "dist"))[1], "customers_server_did_not_sample_greedily")

    def test_a_regrades_time_limit_grows_with_the_conversations_and_running_into_it_has_a_name(self):
        items = self.ingest(*self.good)
        self.assertEqual(tau2.regrade_seconds(items), 900 + 2 * 60 + 2 * (4 + 3 + 2 + 2))
        self.assertEqual(tau2.regrade_seconds(items[:1] + [{"item_id": "9", "status": "missing", "scores": None}]), 900 + 60 + 2 * 7)
        self.assertEqual(tau2.regrade_seconds([{**items[0], "replies_the_server_could_not_read": 2}]), 900 + 60 + 2 * 7 + 240)
        with self.assertRaisesRegex(lane.HarnessError, "^the harness could not regrade the saved replies: it was not done within 1 seconds, and was stopped$"):
            lane._offline([sys.executable, "-c", "import time; time.sleep(30)"], {}, self.logs.parent, "the harness could not regrade the saved replies", 1)

    def test_replay_answers_only_the_saved_requests_of_the_conversation_that_is_being_played(self):
        # Both conversations begin alike for the agent: the same instructions and the same first message. Their replies differ.
        one, two = talk("7", rounds=(("Hello.", [], "Hello, Ann."),)), talk("9", rounds=(("Hello.", [], "Hello, Bo."),))
        path = write_log(self.logs, [one, two])

        def ask(base, messages, tools=None):
            body = json.dumps({"model": "m", "messages": messages, "tools": tools}).encode()
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(base + "/chat/completions", body, {"Content-Type": "application/json"})) as response:
                return json.load(response)["choices"][0]["message"]["content"]

        def begin(item):
            return [{"role": "system", "content": "You are a customer.\n<scenario>\nTask %s\n</scenario>\n" % item}, {"role": "user", "content": BEGIN}]

        opening = [{"role": "system", "content": POLICY}, {"role": "user", "content": "Hello."}]
        with tau2.replay(path) as base:
            with self.assertRaises(urllib.error.HTTPError):
                ask(base, opening, TOOLS)  # no conversation has begun
            for item, wanted in (("9", "Hello, Bo."), ("7", "Hello, Ann."), ("9", "Hello, Bo.")):
                self.assertEqual((ask(base, begin(item)), ask(base, opening, TOOLS)), ("Hello.", wanted))
            for messages, tools in ((opening, TOOLS[:1]), (opening + [{"role": "user", "content": "And?"}], TOOLS), (begin("8"), None)):
                with self.assertRaises(urllib.error.HTTPError):
                    ask(base, messages, tools)
        with self.assertRaisesRegex(ValueError, "begin with the same request"):
            with tau2.replay(write_log(self.logs, [one, {**two, "input": one["input"], "events_data": one["events_data"]}])):
                pass
        # A reply that the server could not read: the regrade gets the server's own error again, for that request of that conversation only.
        unread = "Error code: 500 - Failed to parse input at pos 12: <tool_call>"
        dropped = talk("7", rounds=(("Hello.", [["find_user", {"name": "Ann"}]], {"error": unread}), ("Are you there?", [], "Yes.")))
        refused = opening + [{"role": "assistant", "content": "", "tool_calls": ["find_user"]}, {"role": "tool", "content": "done"}]
        with tau2.replay(write_log(self.logs, [dropped, two])) as base:
            self.assertEqual(ask(base, begin("7")), "Hello.")
            with self.assertRaises(urllib.error.HTTPError) as error:
                ask(base, refused, TOOLS)
            self.assertEqual((error.exception.code, json.load(error.exception)["error"]), (500, {"code": 500, "message": "Failed to parse input at pos 12: <tool_call>", "type": "server_error"}))
            self.assertEqual(ask(base, begin("9")), "Hello.")
            with self.assertRaises(urllib.error.HTTPError) as error:
                ask(base, refused, TOOLS)
            self.assertEqual(error.exception.code, 404)
        # The same for a request that was longer than the context, in the server's own words and under its own name for it. A failure
        # without a status, such as a lost connection, cannot be repeated: such a conversation has no grade to compare anyway.
        for error_text, wanted in ((OVERFLOW, (400, {"code": 400, "message": OVERFLOW.split(" - ", 1)[1], "type": "exceed_context_size_error"})), ("Connection error.", (404, None))):
            dropped = talk("7", rounds=(("Hello.", [["find_user", {"name": "Ann"}]], {"error": error_text}), ("Are you there?", [], "Yes.")))
            with tau2.replay(write_log(self.logs, [dropped, two])) as base:
                self.assertEqual(ask(base, begin("7")), "Hello.")
                with self.assertRaises(urllib.error.HTTPError) as error:
                    ask(base, refused, TOOLS)
                self.assertEqual((error.exception.code, json.load(error.exception).get("error") if wanted[1] else None), wanted)

    def test_before_a_run_is_continued_the_harness_is_asked_to_run_again_what_a_server_failed_in(self):
        busy = (("I want to cancel my order.", [["find_user", {"name": "Ann"}]], {"error": "Error code: 500 - busy"}), ("Hello?", [], "Yes."))
        long = (busy[0][:2] + ({"error": OVERFLOW},), busy[1])
        samples = [talk("7", rounds=busy, uuid="u-busy"), talk("9", uuid="u-fine"), talk("8", rounds=long, uuid="u-long"), talk("6", rounds=busy, uuid="u-stopped", error={"message": "cancelled"})]
        path, record = write_log(self.logs, samples), self.logs.parent / "asked.json"
        with mock.patch.object(tau2, "_AGAIN", MARK % str(record)):
            # Only the conversation in which a server failed for good. One that was too long counts as it is, and one that ended in an error is asked again anyway.
            self.assertEqual((tau2.ask_again(Path(sys.executable), path), json.loads(record.read_text())), (["7"], [str(path), ["u-busy"]]))
            # It now counts nowhere, like a conversation that ended in an error, and a second look finds nothing to mark.
            panel = dict(self.panel, item_ids=["7", "9", "8", "6"], strata=["database_changes"] * 4, item_sha256=[tau2.facts(sample)["item_sha256"] for sample in samples])
            items = lane.ingest(self.logs, "m", panel, [], CAP)
            self.assertEqual([(item["status"], item.get("no_outcome"), item.get("counted_as_failed")) for item in items],
                             [("ungraded", None, None), ("graded", None, None), ("graded", None, "a_conversation_did_not_fit_the_context"), ("ungraded", None, None)])
            self.assertEqual((tau2.failure(items), tau2.latest_log(self.logs), lane.progress(self.logs, "m", panel)[0]), (None, path, 2))
            record.unlink()
            self.assertEqual((tau2.ask_again(Path(sys.executable), path), record.exists()), ([], False))
        # The command of a continued run asks first, and says so when the harness cannot do it.
        write_log(self.logs, samples)
        with mock.patch.object(tau2, "ask_again", wraps=tau2.ask_again) as asked, mock.patch.object(tau2, "_AGAIN", "raise SystemExit('no such log')"):
            with self.assertRaisesRegex(lane.HarnessError, "could not mark a conversation to be asked again: no such log"):
                tau2.command(Path(sys.executable), self.panel, "m", {}, self.logs)
        self.assertEqual(asked.call_args.args, (Path(sys.executable), path))


class RequestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.request = dict(make_request(self.work), panel=PANELS[0])
        file = self.work / "customer.gguf"
        file.write_text("{}")
        self.request["customer"] = {"label": "customer-4b", "path": str(file), "sha256": hashlib.sha256(b"{}").hexdigest(), "context_tokens": 16384, "threads": 6}

    def test_a_customer_is_needed_here_and_refused_everywhere_else(self):
        checked = lane.validate_request(self.request)
        self.assertEqual(checked["customer"], self.request["customer"])
        self.assertIsNone(tau2.request_problem(checked, lane.load_panel(PANELS[0])))
        without = {name: value for name, value in self.request.items() if name != "customer"}
        self.assertRegex(tau2.request_problem(without, lane.load_panel(PANELS[0])), "needs a customer")
        self.assertEqual(tau2.request_problem(checked, lane.load_panel("mmlu-pro-28-v1")), "only tau2 panels take a customer")
        self.assertIsNone(tau2.request_problem(without, lane.load_panel("mmlu-pro-28-v1")))
        attached = {**checked, "server": {"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}}
        self.assertRegex(tau2.request_problem(attached, lane.load_panel(PANELS[0])), "managed server")
        with mock.patch.object(lane, "readiness_problem", return_value=None), mock.patch.object(lane, "competing_benchmark", return_value=False):
            for request, wanted in ((without, "needs a customer"), ({**self.request, "panel": "mmlu-pro-28-v1"}, "only tau2 panels take a customer"),
                                    ({**self.request, "concurrency": 2}, "one question at a time")):
                with self.assertRaisesRegex(lane.HarnessError, wanted):
                    lane.run(request, self.work / "out", self.work / "cache")
        self.assertFalse((self.work / "out" / "run.json").exists())

    def test_the_customers_block_is_checked_like_the_models(self):
        for change, wanted in (({"label": "a b"}, "customer.label"), ({"sha256": "ABC"}, "customer.sha256"), ({"context_tokens": 100}, "out of range"), ({"threads": 0}, "out of range"),
                               ({"threads": "6"}, "customer.threads must be int"), ({"gpu_layers": 99}, "unknown fields"), ({"path": "/m/customer-00001-of-00002.gguf"}, "split GGUF")):
            with self.assertRaisesRegex(lane.HarnessError, wanted):
                lane.validate_request({**self.request, "customer": {**self.request["customer"], **change}})
        with self.assertRaisesRegex(lane.HarnessError, "customer is missing: threads"):
            lane.validate_request({**self.request, "customer": {name: value for name, value in self.request["customer"].items() if name != "threads"}})
        lane.check_files(self.request)
        Path(self.request["customer"]["path"]).write_text("{ }")
        with self.assertRaisesRegex(lane.HarnessError, "customer's model is missing or is not the requested file"):
            lane.check_files(self.request)

    def test_the_customer_runs_on_processors_with_thinking_off_a_cache_and_a_reply_limit(self):
        words = tau2.server_command(self.request, 4321)
        value = {name: words[words.index(name) + 1] for name in words if name.startswith("-")}
        self.assertEqual((words[0], value["-m"], value["--port"], value["-c"], value["-np"]), (self.request["server"]["binary"], self.request["customer"]["path"], "4321", "16384", "1"))
        self.assertEqual((value["-ngl"], value["--threads"], value["--reasoning"], value["--predict"], value["--alias"]), ("0", "6", "off", str(tau2.REPLY_LIMIT), "customer"))
        self.assertNotIn("--no-cache-prompt", words, "the customer reads a growing conversation again with every reply")
        self.assertIn("--no-cache-prompt", lane.server_command(self.request, 1), "the model under test still reads everything anew")
        # Every sampler that a model file could bring is named and off, so that a temperature of 0 is all there is.
        self.assertEqual((value["--temp"], value["--repeat-penalty"], value["--presence-penalty"], value["--frequency-penalty"], value["--dry-multiplier"], value["--samplers"]),
                         ("0", "1.0", "0.0", "0.0", "0.0", "temperature"))
        self.assertEqual((value["--mirostat"], value["--xtc-probability"], value["--repeat-last-n"]), ("0", "0.0", "64"))
        # They are the ones whose values the lane then looks for in the customer's own log.
        named = {"repeat_penalty": "--repeat-penalty", "frequency_penalty": "--frequency-penalty", "presence_penalty": "--presence-penalty", "dry_multiplier": "--dry-multiplier",
                 "xtc_probability": "--xtc-probability", "mirostat": "--mirostat", "repeat_last_n": "--repeat-last-n"}
        self.assertEqual({name: float(value[named[name]]) for name in lane.NEUTRAL}, {name: float(off) for name, off in lane.NEUTRAL.items()})
        self.assertEqual((value["--cache-ram"], value["--fit"], value["--host"], "--jinja" in words), ("0", "off", "127.0.0.1", True))

    def started(self, seen=None, exits=False, port=None, **observed):
        """Start the customer with a stand-in for the process and for what its server says of itself. Returns what the run then holds."""
        said = {"build": "b1", "served_model_sha256": "1" * 64, "context_tokens_per_slot": 16384, "slots": 1, "chat_template_sha256": "2" * 64,
                "gpu_layers_offloaded": 0, "gpu_layers_total": 10, "thinking_switch": True, "prompt_without_switch": "same_as_off", **observed}
        process = mock.Mock(poll=mock.Mock(return_value=1 if exits else None))
        attempt, private, commands = {}, self.work / "private", []

        @contextlib.contextmanager
        def leashed(command, env, log, cwd):
            commands.append((command, env, log, cwd))
            yield process

        def wait(url, server):
            if exits:
                raise lane.HarnessError("the server exited while loading the model; see private/server.log")

        private.mkdir(exist_ok=True)
        (private / "tmp").mkdir(exist_ok=True)
        port = port or lane._free_port()
        with mock.patch.object(lane, "leashed", leashed), mock.patch.object(lane, "observe_server", return_value=said) as looked, \
                tau2.customer(self.request, lane.load_panel(PANELS[0]), port, private, attempt, wait) as running:
            held = (running.environment, running.problem.__self__.process is process, dict(attempt["customer"]), (private / "tmp").is_dir())
            self.assertEqual(looked.call_args.args[0], "http://127.0.0.1:%d/v1" % port)
        return held, attempt, commands, private, port

    def test_the_customers_server_has_to_be_what_was_asked_for_before_the_harness_starts(self):
        (environment, same, during, folder), attempt, commands, private, port = self.started()
        self.assertEqual(environment, {"CUSTOMER_BASE_URL": "http://127.0.0.1:%d/v1" % port, "CUSTOMER_API_KEY": "none", "TMPDIR": str(private / "tmp")})
        self.assertEqual((same, folder, during["server"]["context_tokens_per_slot"], during["server_log_start"], "server_logged" in during), (True, True, 16384, 0, False))
        (command, env, log, cwd), = commands
        self.assertEqual((command, log, cwd, env.get("HOME")), (tau2.server_command(self.request, port), private / "customer.log", private, str(private / "home")))
        # When the harness has ended: what the customer's log says of this start, and nothing left of the harness's temporary files.
        self.assertEqual((attempt["customer"]["server_logged"]["generations"], (private / "tmp").exists()), (0, False))
        for observed, wanted in (({"gpu_layers_offloaded": 3}, "put layers on the GPU"), ({"context_tokens_per_slot": 8192}, "did not confirm its context of 16384 tokens"),
                                 ({"context_tokens_per_slot": None}, "did not confirm"), ({"slots": 2}, "did not confirm"), ({"slots": None}, "did not confirm"),
                                 ({"chat_template_sha256": None}, "one slot and a chat template")):
            with self.assertRaisesRegex(lane.HarnessError, wanted, msg=observed):
                self.started(**observed)
            self.assertFalse((private / "tmp").exists(), "nothing stays behind when the customer cannot be used")
        with self.assertRaisesRegex(lane.HarnessError, "^the customer's server: the server exited while loading the model; see private/customer.log$"):
            self.started(exits=True)

    def test_a_taken_port_is_named_as_what_a_continued_run_cannot_do_without(self):
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen(1)
            port = other.getsockname()[1]
            with mock.patch.object(lane, "leashed") as leashed, self.assertRaisesRegex(lane.HarnessError, "another program is using port %d, which this run's customer needs.*Free the port and continue, or start again in a new folder" % port):
                self.started(port=port)
            leashed.assert_not_called()
            # Taken between the look and the start: the customer's server then ends at once, and the reason is the same.
            with mock.patch.object(tau2, "_taken", side_effect=[False, True]), self.assertRaisesRegex(lane.HarnessError, "another program is using port %d" % port):
                self.started(port=port, exits=True)
        self.assertFalse(tau2._taken(port))

    def test_a_customer_whose_server_is_gone_ends_the_run(self):
        private = self.work / "private"
        private.mkdir()
        gone, there = (tau2.Customer(mock.Mock(poll=mock.Mock(return_value=code)), "http://127.0.0.1:1/v1", private, lane.load_panel(PANELS[0]), CAP) for code in (-9, None))
        with mock.patch.object(tau2, "_python", [Path(sys.executable)]):
            self.assertEqual((gone.problem(), there.problem()), ("customer_server_exited", None))

    def test_a_runs_identity_covers_the_customer_its_servers_arguments_and_its_port(self):
        panel = lane.load_panel(PANELS[0])

        def identity(port=4321, **change):
            request = {**self.request, "customer": {**self.request["customer"], **change}}
            return lane._identity(request, panel, {}, 1234, port)

        plain = identity()
        self.assertEqual({name: plain["customer"][name] for name in ("label", "sha256", "context_tokens", "threads", "port")},
                         {**{name: value for name, value in self.request["customer"].items() if name != "path"}, "port": 4321})
        self.assertNotIn(str(self.work), json.dumps(plain["customer"]), "no path of this machine")
        self.assertEqual(plain["customer"]["arguments"][:3], ["<llama-server>", "-m", "<model>"])
        self.assertEqual(plain["customer"]["arguments"], ["<port>" if word == "4321" else word for word in tau2.server_command(
            {"customer": {**self.request["customer"], "path": "<model>"}, "server": {"binary": "<llama-server>"}}, 4321)])
        for change in ({"sha256": "1" * 64}, {"context_tokens": 8192}, {"threads": 4}, {"label": "another"}):
            self.assertNotEqual(lane._digest(identity(**change)), lane._digest(plain), change)
        self.assertNotEqual(lane._digest(identity(port=4322)), lane._digest(plain))
        self.assertEqual(lane._digest(identity(path="/elsewhere/customer.gguf")), lane._digest(plain), "the same file in another folder is the same customer")
        with mock.patch.object(tau2, "REPLY_LIMIT", 2048):
            self.assertNotEqual(lane._digest(identity()), lane._digest(plain), "the server's arguments are part of it")
        self.assertNotIn("customer", lane._identity({name: value for name, value in self.request.items() if name != "customer"}, lane.load_panel("mmlu-pro-28-v1"), {}, 1234))
        # A comparison of two model files takes runs with the same customer, on whatever ports, and no others.
        def report(port=4321, **change):
            return {"identity": {**identity(port, **change), "port": port - 1}, "evidence_tier": "managed_local_run"}

        self.assertIsNone(public_harness_compare.unfair(report(), report(5000)))
        for change in ({"sha256": "1" * 64}, {"context_tokens": 8192}, {"threads": 4}):
            self.assertEqual(public_harness_compare.unfair(report(), report(**change)), "the runs also differ in: customer", change)

    def test_the_harness_is_started_with_its_own_log_format_the_customer_and_the_lanes_three_options(self):
        logs = self.work / "harness"
        with mock.patch.object(tau2, "_python", [Path(sys.executable)]):
            words = lane.harness_command(self.work, self.request, lane.load_panel(PANELS[0]), "http://127.0.0.1:1/v1", self.work, logs)
            value = {name: words[place + 1] for place, name in enumerate(words[:-1]) if name.startswith("--")}
            self.assertEqual(words[1:7], ["-I", "-u", "-m", "inspect_ai", "eval", "inspect_evals/tau2_retail"])
            self.assertEqual((value["--model"], value["--model-role"], value["--log-format"], value["--reasoning-history"], value["--turn-limit"]),
                             ("openai-api/local/stand-in", "user=openai-api/customer/customer", "eval", "none", "200"))
            self.assertEqual((value["--max-samples"], value["--max-connections"], value["--sample-id"].split(","), words[words.index("-T") + 1]),
                             ("1", "1", lane.load_panel(PANELS[0])["item_ids"], "shuffle=false"))
            self.assertIn("--log-model-api", words)
            self.assertFalse({"--message-limit", "--time-limit", "--token-limit", "--working-limit"} & set(words), "no other limit")
            earlier = write_log(logs, [talk("7")])
            again = lane.harness_command(self.work, self.request, lane.load_panel(PANELS[0]), "http://127.0.0.1:1/v1", self.work, logs)
        self.assertEqual(again[1:7], ["-I", "-u", "-m", "inspect_ai", "eval-retry", str(earlier)])
        # The harness never deletes what it unpacks, so its temporary files go into a folder of the run's own.
        self.assertEqual(tau2.environment("http://127.0.0.1:9/v1", self.work), {"CUSTOMER_BASE_URL": "http://127.0.0.1:9/v1", "CUSTOMER_API_KEY": "none", "TMPDIR": str(self.work / "tmp")})
        self.assertTrue((self.work / "tmp").is_dir())
        with mock.patch.dict(os.environ, {"TMPDIR": "/somewhere/else"}):
            started = lane.harness_env(self.work, self.work, lane._inspect_env(self.work, lane.load_panel(PANELS[0]), "http://127.0.0.1:9/v1", self.work))
            other = lane.harness_env(self.work, self.work, lane._inspect_env(self.work, lane.load_panel("mmlu-pro-28-v1"), "http://127.0.0.1:9/v1", self.work))
        self.assertEqual((started["TMPDIR"], started["CUSTOMER_BASE_URL"], other["TMPDIR"], "CUSTOMER_BASE_URL" in other), (str(self.work / "tmp"), "http://127.0.0.1:9/v1", "/somewhere/else", False))
        self.assertRegex(tau2.server_problem(lane.load_panel(PANELS[0]), {"context_tokens_per_slot": 16384}), "at least 32768")
        self.assertIsNone(tau2.server_problem(lane.load_panel(PANELS[0]), {"context_tokens_per_slot": 32768}))

    def test_it_is_counted_many_replies_make_one_item_and_a_changed_adapter_changes_only_its_own_runs(self):
        self.assertNotIn(tau2.BENCHMARK, lane.DIAGNOSTIC)
        self.assertEqual((lane._OWN[tau2.BENCHMARK], tau2.BENCHMARK in lane.MANY_REPLIES, lane.METRICS[tau2.BENCHMARK]), (tau2, True, ("correct",)))
        request = {"protocol": "paired_v1", "model": {"label": "m"}, "server": {"mode": "attach"}, "limits": {"output_tokens_per_item": 1, "request_timeout_seconds": 5}}

        def code(panel):
            return lane._identity(request, lane.load_panel(panel), {}, None)["runner"]["lane_sha256"]

        before = code(PANELS[0]), code("mmlu-pro-28-v1"), code("bfcl-single-turn-40-v1")
        changed = self.work / "adapter.py"
        changed.write_text(Path(tau2.__file__).read_text() + "# changed\n")
        with mock.patch.object(tau2, "__file__", str(changed)):
            after = code(PANELS[0]), code("mmlu-pro-28-v1"), code("bfcl-single-turn-40-v1")
        self.assertNotEqual(before[0], after[0])
        self.assertEqual(before[1:], after[1:])

    def test_the_panels_follow_their_written_rule(self):
        small, middle, whole = (lane.load_panel(name) for name in PANELS)
        ranked = sorted(map(str, range(114)), key=lambda item: hashlib.sha256(("%s:%s" % (SALT, item)).encode()).hexdigest())
        self.assertEqual((whole["item_ids"], middle["item_ids"], small["item_ids"]), (ranked, ranked[:36], ranked[:12]))
        for panel in (small, middle, whole):
            count = len(panel["item_ids"])
            self.assertEqual((panel["benchmark"], panel["task"], panel["task_args"], panel["min_context_tokens"]), (tau2.BENCHMARK, "inspect_evals/tau2_retail", {"shuffle": False}, 32768))
            self.assertEqual((len(panel["strata"]), len(panel["item_sha256"]), len(set(panel["item_sha256"])), set(panel["strata"]) <= set(tau2.STRATA)), (count, count, count, True))
            self.assertEqual((panel["strata"], panel["item_sha256"], panel["agent_sha256"]), (whole["strata"][:count], whole["item_sha256"][:count], whole["agent_sha256"]))
        self.assertNotIn("left_out", whole, "the harness passes every task's own solution")
        self.assertEqual([tau2.report_fields(panel) for panel in (small, middle, whole)], [{"passes_when_nothing_is_done": floor} for floor in (0, 3, 7)], "a report says it beside the score")
        self.assertEqual([(panel["strata"].count("database_stays"), panel["passes_when_nothing_is_done"]) for panel in (small, middle, whole)], [(1, 0), (5, 3), (11, 7)])
        self.assertEqual(whole["dataset"]["rows"], 114)


# Stands in for Inspect where no harness is prepared. It makes as many requests to the two servers as the test's plan says, so
# that their logs hold a generation for every reply, and leaves the log that the test made by hand. The lane's reader of that log
# runs through the same file, as it does through the harness's own Python.
FAKE_INSPECT = r'''#!%s
import json, os, shutil, sys, time, urllib.request
from pathlib import Path
if sys.argv[1:3] == ["-I", "-c"]:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
assert sys.argv[1:5] == ["-I", "-u", "-m", "inspect_ai"] and sys.argv[5] in ("eval", "eval-retry"), sys.argv
here, arg = Path(sys.argv[0]).parent, lambda name: sys.argv[sys.argv.index(name) + 1]
started = [line for line in (here / "starts.jsonl").read_text().split("\n") if line] if (here / "starts.jsonl").exists() else []
plan = json.loads((here / "plan.json").read_text())[len(started)]
if sys.argv[5] == "eval":  # a retry takes its settings from the earlier log, and so from the first start
    (here / "generation.json").write_text(json.dumps(dict(temperature=float(arg("--temperature")), seed=int(arg("--seed")), max_tokens=int(arg("--max-tokens")), **json.loads(arg("--extra-body")))))
with (here / "starts.jsonl").open("a") as record:
    record.write(json.dumps({"argv": sys.argv[1:], "customer": os.environ.get("CUSTOMER_BASE_URL"), "tmp": os.environ.get("TMPDIR"), "tmp_is_there": os.path.isdir(os.environ.get("TMPDIR", ""))}) + "\n")
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def ask(base, body):
    try:
        opener.open(urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})).read()
    except OSError:
        pass
for _ in range(plan.get("agent", 0)):
    ask(os.environ["LOCAL_BASE_URL"], dict(model="m", messages=[{"role": "user", "content": "Hello."}], **json.loads((here / "generation.json").read_text())))
for _ in range(plan.get("customer", 0)):
    ask(os.environ["CUSTOMER_BASE_URL"], {"model": "customer", "messages": [{"role": "user", "content": "Hello."}], "temperature": 0.0})
logs = Path(arg("--log-dir"))
logs.mkdir(parents=True, exist_ok=True)
if plan.get("log"):
    shutil.copyfile(here / plan["log"], logs / plan["log"])
print("Error in user_simulator_agent loop: nothing", flush=True)
time.sleep(plan.get("sleep", 0))
sys.exit(plan.get("exit", 0))
'''


@unittest.skipIf(os.name == "nt", "the lane supports macOS and Linux")
class LaneTests(unittest.TestCase):
    """The lane's own steps around a tau2 run, with stand-ins for both servers and for Inspect. No harness is needed."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.home, self.out, self.cache = self.work / "home", self.work / "out", self.work / "cache"
        self.bin = self.home / "venv/bin"
        self.bin.mkdir(parents=True)
        (self.bin / "python").write_text(FAKE_INSPECT % sys.executable)
        (self.bin / "python").chmod(0o755)
        self.request = dict(make_request(self.work, tokens=7), panel="tau2-retail-12-v1")
        self.request["server"] = dict(self.request["server"], context_tokens=32768, gpu_layers=0)
        self.request["limits"] = dict(self.request["limits"], output_tokens_per_item=CAP)
        file = self.work / "customer.gguf"
        file.write_text(json.dumps({"tokens": 7}))
        self.request["customer"] = {"label": "stand-in-customer", "path": str(file), "sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "context_tokens": 16384, "threads": 2}
        self.good = [talk("7"), talk("9", rounds=(("Where is my parcel?", [["find_user", {"name": "Bo"}]], "On its way."),))]
        found = [tau2.facts(sample) for sample in self.good]
        self.panel = {"panel_id": "tau2-retail-12-v1", "benchmark": tau2.BENCHMARK, "harness": "inspect", "task": "inspect_evals/tau2_retail", "task_args": {"shuffle": False},
                      "min_context_tokens": 32768, "passes_when_nothing_is_done": 1, "item_ids": ["7", "9"], "strata": ["database_changes", "database_stays"],
                      "item_sha256": [one["item_sha256"] for one in found], "agent_sha256": found[0]["agent_sha256"][0]}
        for name, value in (("harness_home", self.home), ("load_panel", self.panel), ("readiness_problem", None), ("competing_benchmark", False), ("verify_prepared", {"name": "inspect"})):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ("_python", "_contexts"):  # a run tells the reader where the harness is and how large the contexts are. No other test may inherit that
            patcher = mock.patch.object(tau2, name, type(getattr(tau2, name))())
            patcher.start()
            self.addCleanup(patcher.stop)

    def plan(self, *starts, samples=None, head=True, **change):
        """What each start of the stand-in harness does. By default: one request for every reply of the two good conversations, and their log."""
        samples = self.good if samples is None else samples
        made = header(lane.generation_config(self.request))
        made["eval"].update(change.pop("eval", {}))
        made["eval"]["config"].update(change.pop("config", {}))
        made.update(change)
        log = write_log(self.bin, samples, name="2026-01-0%dT00-00-00_tau2-retail_a.eval" % (1 + len(list(self.bin.glob("*.eval")))), head=made if head else None)
        replies = [tau2.facts(sample) for sample in samples]
        start = {"agent": sum(len(one["agent"]["replies"]) for one in replies), "customer": sum(len(one["customer"]["replies"]) for one in replies), "log": log.name}
        (self.bin / "plan.json").write_text(json.dumps(list(starts) + [start]))
        return start

    def starts(self):
        return [json.loads(line) for line in (self.bin / "starts.jsonl").read_text().split("\n") if line]

    def run_lane(self, request=None, **options):
        return lane.run(request or self.request, self.out, self.cache, poll_seconds=0.05, **options)

    def test_a_run_starts_the_customer_for_the_harness_and_holds_what_it_did(self):
        self.plan()
        report = self.run_lane()
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["scores"]["correct"]["passed"]), ("complete", "finished", 2))
        self.assertEqual((report["passes_when_nothing_is_done"], report["summary"]["conversations"]["customer"]["replies"]), (1, 5))
        first, = self.starts()
        port, private = report["identity"]["customer"]["port"], self.out / "private"
        # The harness was told where the customer is and where its temporary files go, and that folder is gone again.
        self.assertEqual((first["customer"], first["tmp"], first["tmp_is_there"], (private / "tmp").exists()), ("http://127.0.0.1:%d/v1" % port, str(private / "tmp"), True, False))
        self.assertNotEqual(port, report["identity"]["port"])
        self.assertEqual(report["identity"]["harness"], {"name": "inspect", "generate": tau2.GENERATE, "turn_limit": tau2.TURN_LIMIT, "customer_reply_limit": tau2.REPLY_LIMIT})
        seen = report["attempts"][0]["customer"]
        self.assertEqual((seen["server"]["context_tokens_per_slot"], seen["server"]["slots"], seen["server_logged"]["generations"], seen["server_logged"]["sampler_chains"]),
                         (16384, 1, 5, ["logits -> temp-ext -> greedy"]))
        self.assertEqual((report["attempts"][0]["server_logged"]["generations"], list(report["native_logs"])), (6, ["harness/2026-01-01T00-00-00_tau2-retail_a.eval"]))
        self.assertIn("Error in user_simulator_agent loop", (private / "harness.log").read_text())
        # The reader was told the two context sizes of this run.
        self.assertEqual(tau2._contexts, {"agent": 32768, "customer": 16384})
        # A regrade plays the same harness against the endpoint that repeats saved replies, within a limit that grows with them.
        start = self.plan({})
        with mock.patch.object(lane, "_offline", wraps=lane._offline) as offline:
            regraded = lane.rescore(self.out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["metrics"]["correct"]["run"], offline.call_args.args[-1]), (True, 2, 900 + 2 * 60 + 2 * 11))
        again = self.starts()[-1]
        self.assertTrue(again["customer"].startswith("http://127.0.0.1:") and again["customer"] != first["customer"] and "/rescore-" in again["tmp"], again)
        self.assertEqual(list(private.glob("rescore-*")), [])
        (self.bin / "plan.json").write_text(json.dumps([{}, {}, {**start, "sleep": 30}]))
        with mock.patch.object(tau2, "regrade_seconds", return_value=0.3), self.assertRaisesRegex(lane.HarnessError, "could not regrade the saved replies: it was not done within 0 seconds, and was stopped"):
            lane.rescore(self.out, self.cache)

    def model_with(self, name, **behaviour):
        """The run's request with a stand-in model whose server behaves so."""
        file = self.work / (name + ".gguf")
        file.write_text(json.dumps({"tokens": 7, **behaviour}))
        return {**self.request, "model": {**self.request["model"], "path": str(file), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}}

    def sent_all(self):
        return {"eval": {"model_generate_config": {**lane.generation_config(self.request), "reasoning_history": "all"}}}

    def test_earlier_thinking_is_sent_back_where_the_server_says_that_the_template_keeps_it(self):
        for name, behaviour, sent, because in (
                ("keeps", {"caps": {"supports_preserve_reasoning": True}}, "all", "the_template_keeps_earlier_thinking"),
                ("drops", {"caps": {"supports_preserve_reasoning": False}}, "none", "the_template_does_not"),
                ("older", {"caps": {"supports_tools": True}}, "none", "the_server_did_not_say"),
                ("odd", {"caps": {"supports_preserve_reasoning": "yes"}}, "none", "the_server_did_not_say"),
                ("silent", {}, "none", "the_server_did_not_say")):
            for path in (*self.bin.glob("*.eval"), self.bin / "starts.jsonl"):
                path.unlink(missing_ok=True)
            self.out = self.work / name
            change = self.sent_all() if sent == "all" else {}
            self.plan(**change)
            report = self.run_lane(self.model_with(name, **behaviour))
            argv = self.starts()[0]["argv"]
            self.assertEqual((report["state"], argv[argv.index("--reasoning-history") + 1], report["reasoning_history"], report["identity"]["harness"]["generate"]),
                             ("complete", sent, {"sent": sent, "because": because}, {"reasoning_history": sent}), name)
            saved = lane._load(self.out / "run.json")
            self.assertEqual((saved["identity"], saved["identity_sha256"], lane._digest(saved["identity"])), (report["identity"], report["identity_sha256"], report["identity_sha256"]), name)
            # A regrade asks the harness in the same way, and finds a report that says otherwise.
            self.plan({}, **change)
            self.assertTrue(lane.rescore(self.out, self.cache)["harness_regrade_identical"], name)
            argv = self.starts()[-1]["argv"]
            self.assertEqual(argv[argv.index("--reasoning-history") + 1], sent, name)
        lane.write_json_atomic(str(self.out / "report.json"), {**report, "reasoning_history": {"sent": "all", "because": "the_template_keeps_earlier_thinking"}})
        with self.assertRaisesRegex(lane.HarnessError, "does not say what was sent of the model's earlier thinking"):
            lane.rescore(self.out, self.cache)
        # Read from the server that was started, and none where it cannot be read.
        self.assertIsNone(tau2.keeps_earlier_thinking("http://127.0.0.1:%d/v1" % lane._free_port()))
        self.assertEqual(tau2.GENERATE, {"reasoning_history": "none"})

    def test_a_log_that_was_not_made_with_what_the_run_sent_has_no_score(self):
        self.plan()  # the harness says that it left earlier thinking out
        report = self.run_lane(self.model_with("keeps", caps={"supports_preserve_reasoning": True}))
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("incomplete", "harness_used_other_settings"))

    def test_a_continued_run_keeps_what_it_sent_and_refuses_a_server_that_says_otherwise(self):
        request = self.model_with("keeps", caps={"supports_preserve_reasoning": True})
        first = self.plan(samples=self.good[:1], head=False)
        self.plan({**first, "exit": 1}, **self.sent_all())
        self.assertEqual(self.run_lane(request)["identity"]["harness"]["generate"], {"reasoning_history": "all"})
        with mock.patch.object(tau2, "keeps_earlier_thinking", return_value=False), self.assertRaisesRegex(lane.HarnessError, "says something else of the model's earlier thinking"):
            self.run_lane(request, resume=True)
        done = self.run_lane(request, resume=True)
        self.assertEqual((done["state"], done["reasoning_history"]["sent"]), ("complete", "all"))

    def test_a_server_with_less_context_than_the_panel_needs_is_refused_before_the_harness_starts(self):
        self.plan()
        small = {**self.request, "server": {**self.request["server"], "context_tokens": 16384}}
        with self.assertRaisesRegex(lane.HarnessError, "this panel needs a context of at least 32768 tokens"):
            self.run_lane(small)
        self.assertFalse((self.bin / "starts.jsonl").exists())
        self.assertEqual(lane._load(self.out / "run.json")["attempts"][0]["outcome"], "refused: this panel needs a context of at least 32768 tokens")

    def test_what_the_log_says_of_a_finished_run_decides_whether_it_has_a_score(self):
        unknown = tau2.TOO_MANY  # one of two conversations has a reply without a known ending
        odd = talk("9", rounds=(("Where is my parcel?", [["find_user", {"name": "Bo"}]], "On its way."),))
        next(event for event in odd["events"] if event["event"] == "model" and event.get("role") != "user")["output"]["choices"][0]["stop_reason"] = "content_filter"
        for name, change, wanted in (("status", {"status": "error"}, "harness_failed"), ("settings", {"eval": {"model": "openai-api/local/another"}}, "harness_used_other_settings"),
                                     ("thinking", {"eval": {"model_generate_config": {"temperature": 0.0}}}, "harness_used_other_settings"),
                                     ("limit", {"config": {"turn_limit": 50}}, "harness_used_other_settings"), ("reply", {"samples": [self.good[0], odd]}, unknown)):
            for path in (*self.bin.glob("*.eval"), self.bin / "starts.jsonl"):
                path.unlink(missing_ok=True)
            self.out = self.work / name
            self.plan(**change)
            report = self.run_lane()
            self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, wanted), name)
        # The customer's own server log has to show its replies too: here its server is asked once too few.
        for path in (*self.bin.glob("*.eval"), self.bin / "starts.jsonl"):
            path.unlink(missing_ok=True)
        self.out = self.work / "quiet"
        start = self.plan()
        (self.bin / "plan.json").write_text(json.dumps([{**start, "customer": start["customer"] - 1}]))
        report = self.run_lane()
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("incomplete", "customers_server_log_does_not_account_for_every_reply"))

    def test_a_conversation_that_outgrew_the_context_counts_as_not_passed_and_the_run_keeps_its_score(self):
        # One reply of the agent ends where the context does: cut off below its limit. The harness went on and passed the conversation.
        long = talk("9", rounds=(("Where is my parcel?", [["find_user", {"name": "Bo"}]], "On its way."),))
        next(event for event in long["events"] if event["event"] == "model" and event.get("role") != "user")["output"]["choices"][0]["stop_reason"] = "max_tokens"
        self.plan(samples=[self.good[0], long])
        report = self.run_lane()
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["scores"]["correct"]["passed"], report["summary"]["graded"]), ("complete", "finished", 1, 2))
        item = report["items"][1]
        self.assertEqual((item["status"], item["scores"], item["counted_as_failed"], item["harness_grade"], item["replies_cut_by_the_context"]),
                         ("graded", {"correct": 0.0}, "a_conversation_did_not_fit_the_context", 1.0, 1))
        counted = report["summary"]["conversations"]["counted_as_not_passed"]
        self.assertEqual((counted["outgrew_the_context"], counted["conversations"], counted["passed_if_they_had_passed"], counted["rate_if_they_had_passed"]), ({"agent": 1, "customer": 0}, 1, 2, 1.0))
        self.assertIn("1 grew longer than the model's context", counted["in_words"])
        # The floor in the report still has to be the panel's own, and a regrade still has to agree: here it sees the same replies.
        self.assertEqual(report["passes_when_nothing_is_done"], 1)
        self.plan({}, samples=[self.good[0], long])
        regraded = lane.rescore(self.out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["metrics"]["correct"]["run"]), (True, 1))

    def test_a_run_that_a_servers_failure_ended_is_continued_from_that_conversation(self):
        # The first start saves a conversation in which the model's server failed for good on one reply, and the run ends there.
        busy = talk("7", rounds=(("I want to cancel my order.", [["find_user", {"name": "Ann"}]], {"error": "Error code: 500 - busy"}), ("Hello?", [], "It is cancelled.")), uuid="u-busy")
        first = self.plan(samples=[busy], head=False)
        (self.bin / "plan.json").write_text(json.dumps([{**first, "sleep": 60}]))
        begun = self.run_lane()
        self.assertEqual((begun["state"], begun["attempts"][0]["outcome"], begun["summary"]["scores"], [item["status"] for item in begun["items"]]),
                         ("incomplete", "the_server_kept_failing_on_one_reply", None, ["ungraded", "missing"]))
        # Continued: the harness is asked to run that conversation again, and its retry leaves both whole.
        whole = self.plan({})
        with mock.patch.object(tau2, "_AGAIN", MARK % str(self.work / "asked.json")):
            done = self.run_lane(resume=True)
        self.assertEqual(json.loads((self.work / "asked.json").read_text()), [str(self.out / "private/harness" / first["log"]), ["u-busy"]])
        self.assertEqual((done["state"], done["attempts"][1]["outcome"]), ("complete", "finished"), done["summary"])
        self.assertEqual(done["summary"]["scores"]["correct"]["passed"], 2)
        self.assertEqual(self.starts()[1]["argv"][4:6], ["eval-retry", str(self.out / "private/harness" / first["log"])])
        self.assertEqual(whole["agent"], 6)

    def test_too_many_conversations_that_came_to_nothing_end_the_run_while_the_harness_goes_on(self):
        hasty = [talk(item, rounds=(), last="###STOP###") for item in ("7", "9")]
        self.plan(samples=hasty, head=False)
        (self.bin / "plan.json").write_text(json.dumps([{"customer": 2, "log": "2026-01-01T00-00-00_tau2-retail_a.eval", "sleep": 60}]))
        started = time.monotonic()
        report = self.run_lane()
        self.assertLess(time.monotonic() - started, 30, "the run did not wait for the harness")
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["scores"]), ("incomplete", tau2.TOO_MANY, None))
        self.assertEqual(report["summary"]["conversations"]["counted_as_not_passed"]["came_to_nothing"], {"the_customer_ended_a_conversation_before_the_agent_replied": 2})
        self.assertNotIn(str(self.work), subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout, "the harness and both servers are stopped")
        # The same when the customer's server goes away under the harness.
        Path(self.request["customer"]["path"]).write_text(json.dumps({"tokens": 7, "dies_on_answer": True}))
        gone = {**self.request, "customer": {**self.request["customer"], "sha256": hashlib.sha256(Path(self.request["customer"]["path"]).read_bytes()).hexdigest()}}
        (self.bin / "starts.jsonl").unlink()
        self.out = self.work / "gone"
        report = self.run_lane(gone)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("incomplete", "customer_server_exited"))

    def test_a_continued_run_starts_the_customer_on_the_port_of_its_first_start(self):
        # The first start leaves one conversation and ends badly. The second is Inspect's retry, which leaves both.
        first = self.plan(samples=self.good[:1], head=False)
        whole = self.plan({**first, "exit": 1})
        begun = self.run_lane()
        self.assertEqual((begun["state"], begun["attempts"][0]["outcome"], [item["status"] for item in begun["items"]]), ("incomplete", "harness_failed", ["graded", "missing"]))
        with self.assertRaisesRegex(lane.HarnessError, "different customer"):
            self.run_lane({**self.request, "customer": {**self.request["customer"], "context_tokens": 8192}}, resume=True)
        done = self.run_lane(resume=True)
        self.assertEqual((done["state"], done["attempts"][1]["outcome"], done["attempts"][1]["items_already_answered"]), ("complete", "finished", 1))
        one, two = self.starts()
        port = begun["identity"]["customer"]["port"]
        self.assertEqual((one["customer"], two["customer"], done["identity"]["customer"]["port"]), ("http://127.0.0.1:%d/v1" % port,) * 2 + (port,))
        self.assertEqual((one["argv"][4], two["argv"][4:6], "--log-model-api" in two["argv"]), ("eval", ["eval-retry", str(self.out / "private/harness" / first["log"])], True))
        self.assertEqual([attempt["customer"]["server_logged"]["generations"] for attempt in done["attempts"]], [first["customer"], whole["customer"]])
        # Another program on that port: the run says what it needs, and starts no harness.
        self.out = self.work / "taken"
        (self.bin / "starts.jsonl").unlink()
        self.plan()
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen(1)
            taken = other.getsockname()[1]
            with mock.patch.object(lane, "_free_port", side_effect=[lane._free_port(), taken]), self.assertRaisesRegex(lane.HarnessError, "another program is using port %d" % taken):
                self.run_lane()
        self.assertFalse((self.bin / "starts.jsonl").exists())


# With the real harness -----------------------------------------------------------------

def opening(task):
    """The stand-in customer's first message, which tells the stand-in agent which conversation this is."""
    return "This is conversation %s." % task["id"]


def scenario(task):
    """Texts by which the stand-in customer knows a task: the harness puts them into its instructions."""
    instructions = task["user_scenario"]["instructions"]
    return [instructions[name] for name in ("reason_for_call", "known_info", "unknown_info", "task_instructions") if instructions.get(name)]


def solution(task):
    """The task's own solution as one turn of the agent: its reference calls one by one, then the information it must give."""
    criteria = task["evaluation_criteria"]
    return [[action["name"], action["arguments"]] for action in criteria.get("actions") or []] + [[None, " ".join(criteria.get("communicate_info") or []) or "Done."]]


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealHarnessTests(unittest.TestCase):
    panel_id = PANELS[0]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.cache = lane.default_cache()
        self.home = lane.harness_home(lane.harness_pins(lane.load_pins(), "inspect"), self.cache)
        self.panel = lane.load_panel(self.panel_id)
        data = lane._site_packages(self.home) / "inspect_evals/tau2/data/domains/retail"
        base = lane._load(data / "split_tasks.json")["base"]
        self.tasks = {task["id"]: task for task in lane._load(data / "tasks.json") if task["id"] in base}
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, ids=None, agent=None, customer=None, behavior=None, customer_behavior=None):
        """Both stand-ins play the tasks' own solutions unless told otherwise. `agent` and `customer` replace the script of single tasks."""
        ids = self.panel["item_ids"] if ids is None else ids
        plays = {opening(self.tasks[item]): [solution(self.tasks[item])] for item in ids}
        plays.update({opening(self.tasks[item]): turns for item, turns in (agent or {}).items()})
        scripts = {item: [opening(self.tasks[item]), "###STOP###"] for item in ids}
        scripts.update(customer or {})
        request = dict(make_request(self.work, plays=plays, plays_by="first_user", **(behavior or {})), panel=self.panel_id)
        request["server"] = dict(request["server"], context_tokens=self.panel["min_context_tokens"], gpu_layers=0)
        file = self.work / "customer.gguf"
        file.write_text(json.dumps({"customer": [[scenario(self.tasks[item]), replies] for item, replies in scripts.items()], **(customer_behavior or {})}))
        request["customer"] = {"label": "stand-in-customer", "path": str(file), "sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "context_tokens": 16384, "threads": 2}
        return request

    def sent(self, request, who="model"):
        path = Path(request[who]["path"] + ".requests")
        return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()] if path.is_file() else []

    def direct(self, ids, request, *options):
        """Plain Inspect, started by hand with both stand-ins. Returns each conversation's grade and what reached the two servers."""
        ports, folder = [lane._free_port(), lane._free_port()], self.work / ("direct-%d" % time.monotonic_ns())
        folder.mkdir()
        for who in ("model", "customer"):
            Path(request[who]["path"] + ".requests").unlink(missing_ok=True)
        environment = dict(os.environ, LOCAL_API_KEY="none", LOCAL_BASE_URL="http://127.0.0.1:%d/v1" % ports[0], **tau2.environment("http://127.0.0.1:%d/v1" % ports[1], folder))
        with lane.leashed(lane.server_command(request, ports[0]), lane._base_env({}), self.work / "direct.log", self.work), \
                lane.leashed(tau2.server_command(request, ports[1]), lane._base_env({}), self.work / "direct-customer.log", self.work):
            time.sleep(1)
            done = subprocess.run(
                [str(self.home / "venv/bin/python"), "-I", "-B", "-m", "inspect_ai", "eval", "inspect_evals/tau2_retail", "-T", "shuffle=false", "--sample-id", ",".join(ids), "--model", "openai-api/local/stand-in",
                 "--model-role", "user=openai-api/customer/customer", "--temperature", "0", "--seed", "1", "--max-tokens", "256", "--max-samples", "1", "--max-connections", "1",
                 "--extra-body", json.dumps(lane.generation_config(request)["extra_body"]), "--display", "none", "--log-dir", str(folder / "logs"), *options],
                env=environment, cwd=str(folder), capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        with mock.patch.object(tau2, "_python", [self.home / "venv/bin/python"]):
            grades = {row["sample"]["id"]: row["sample"]["scores"]["retail_scorer"] for row in tau2._read(folder / "logs", {}) if "member" in row}
        return grades, self.sent(request), self.sent(request, "customer")

    def test_the_tasks_own_solutions_pass_and_every_request_is_the_upstream_one(self):
        request = self.request(behavior={"thinks": True})
        elsewhere = self.work / "elsewhere"  # where the harness's temporary files would go if the lane did not give it a folder
        elsewhere.mkdir()
        patcher = mock.patch.dict(os.environ, {"TMPDIR": str(elsewhere)})
        patcher.start()
        self.addCleanup(patcher.stop)
        # The lane asks this adapter about the log, and no other: about its status, the settings Inspect says it used, and the run as a whole.
        with mock.patch.object(tau2, "newest_status", wraps=tau2.newest_status) as status, mock.patch.object(tau2, "settings_problem", wraps=tau2.settings_problem) as settings, \
                mock.patch.object(tau2, "log_problem", wraps=tau2.log_problem) as whole:
            report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        logs = self.work / "out/private/harness"
        self.assertEqual((status.call_args.args, settings.call_args.args[1:], whole.call_args.args[0], whole.call_args.args[2]),
                         ((logs,), ("stand-in", lane.generation_config(request), tau2.GENERATE), logs, True))
        self.assertEqual(settings.call_args.args[0].parent, logs)
        self.assertEqual((list(elsewhere.iterdir()), (self.work / "out/private/tmp").exists()), ([], False), "the harness leaves two files of 2.8 MB for every conversation")
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("complete", "finished"))
        self.assertEqual(report["summary"]["scores"]["correct"]["passed"], 12, [item for item in report["items"] if item["scores"] != {"correct": 1.0}])
        self.assertNotIn("diagnostic", report)
        self.assertEqual((report["passes_when_nothing_is_done"], lane._load(self.work / "out/report.json")["passes_when_nothing_is_done"]), (0, 0), "the panel's floor is in the report")
        shown = report["summary"]["conversations"]
        self.assertEqual((shown["ended"], shown["replies_dropped"], shown["passed_without_a_tool_call"], shown["without_known_time"]), ({"stop": 12}, 0, 0, 0))
        self.assertEqual(shown["by_category"], {"database_changes": {"scheduled": 11, "graded": 11, "passed": 11}, "database_stays": {"scheduled": 1, "graded": 1, "passed": 1}})
        for item in report["items"]:
            steps = solution(self.tasks[item["item_id"]])
            self.assertEqual((item["replies"], item["tool_calls"], item["rounds"], item["customer"]["replies"]), (len(steps), len(steps) - 1, 2, 2))
            self.assertEqual((item["output_tokens"], item["customer"]["output_tokens"]), (60 * len(steps), 120), "the customer's tokens are not the model's")
            self.assertTrue(0 < item["response_seconds"] <= item["seconds"], item)
        self.assertEqual(report["summary"]["output_tokens"], sum(item["output_tokens"] for item in report["items"]))

        ours, theirs = self.sent(request), self.sent(request, "customer")
        self.assertEqual((len(ours), len(theirs)), (shown["replies"], shown["customer"]["replies"]))
        allowed = {"model", "messages", "tools", "tool_choice", "temperature", "seed", "max_tokens", "chat_template_kwargs", *lane.NEUTRAL, "repetition_penalty", "samplers"}
        self.assertLessEqual(set().union(*ours), allowed, "an unexpected request field")
        # The harness sends the customer a temperature of 0 and nothing else: no reply limit, no thinking switch, no sampler.
        self.assertEqual(({name for body in theirs for name in body}, {body["temperature"] for body in theirs}, {body["model"] for body in theirs}), ({"model", "messages", "temperature"}, {0.0}, {"customer"}))
        for body in ours:
            self.assertEqual((body["messages"][0]["role"], body["tool_choice"], len(body["tools"])), ("system", "auto", 15))
            for message in body["messages"]:  # earlier thinking is not sent again
                self.assertNotIn("reasoning_content", message)
                self.assertNotIn("<think>", str(message.get("content")))
        # The customer's server was started as the identity says, and its log accounts for its replies.
        seen = report["attempts"][0]["customer"]
        self.assertEqual((seen["server"]["context_tokens_per_slot"], seen["server"]["slots"], seen["server"]["gpu_layers_offloaded"]), (16384, 1, 0))
        self.assertEqual((seen["server_logged"]["generations"], seen["server_logged"]["sampler_chains"]), (24, ["logits -> temp-ext -> greedy"]))
        self.assertEqual(report["attempts"][0]["server_logged"]["generations"], shown["replies"])
        self.assertTrue((self.work / "out/private/customer.log").stat().st_size)

        # A regrade's time limit grows with what was saved, and a regrade that runs into it says so.
        with mock.patch.object(tau2, "regrade_seconds", return_value=0.05), self.assertRaisesRegex(lane.HarnessError, "could not regrade the saved replies: it was not done within 0 seconds"):
            lane.rescore(self.work / "out", self.cache)
        self.assertFalse((self.work / "out/rescore.json").exists())
        with mock.patch.object(lane, "_offline", wraps=lane._offline) as offline:
            regraded = lane.rescore(self.work / "out", self.cache)
        self.assertEqual(offline.call_args.args[-1], 900 + 12 * 60 + 2 * (shown["replies"] + shown["customer"]["replies"]))
        self.assertTrue(regraded["harness_regrade_identical"] and regraded["metrics"]["correct"]["run"] == 12 and not regraded["model_server_used"], regraded)
        self.assertEqual(([path.name for path in elsewhere.iterdir()], [path.name for path in (self.work / "out/private").glob("rescore-*")]), ([], []), "nor does a regrade")
        observed = report["observed"]
        self.assertEqual((observed["metrics"]["correct"]["correct_and_finished"], observed["metrics"]["correct"]["correct_and_finished_within_tokens"], observed["curves"]), (12, None, None))
        self.assertEqual((observed["output_tokens_per_item_limit"], observed["output_tokens_per_reply_limit"]), (None, 256))
        self.assertEqual(public_harness_compare.load(self.work / "out"), report, "the comparison must accept a regraded run")

        # What the lane adds changes nothing that a model is sent, except that earlier thinking is left out.
        grades, direct, direct_customer = self.direct(self.panel["item_ids"], request, "--reasoning-history", "none")
        self.assertEqual({value["value"] for value in grades.values()}, {"C"})
        self.assertEqual([json.dumps(body, sort_keys=True) for body in direct], [json.dumps(body, sort_keys=True) for body in ours])
        self.assertEqual([json.dumps(body, sort_keys=True) for body in direct_customer], [json.dumps(body, sort_keys=True) for body in theirs])
        _grades, default, _customer = self.direct(self.panel["item_ids"][:2], request)
        self.assertIn("hidden", {message.get("reasoning_content") for body in default for message in body["messages"]}, "the harness's default sends earlier thinking again")

    def test_wrong_and_stopped_conversations_keep_the_harness_grade_and_the_regrade_agrees(self):
        wrong, silent, idle, loop, clumsy = (self.panel["item_ids"][n] for n in (1, 4, 6, 9, 3))
        talks = next(item for item in self.panel["item_ids"] if self.tasks[item]["evaluation_criteria"]["communicate_info"] and item not in (wrong, silent, idle, loop, clumsy))
        first = solution(self.tasks[clumsy])[0]
        calls = solution(self.tasks[wrong])
        change = next(call for call in calls if call[0] and not call[0].startswith(("get_", "find_", "calculate")))
        agent = {wrong: [[call for call in calls if call is not change] + [[None, "Done."]]],  # leaves out the call that changes the order
                 silent: [solution(self.tasks[silent])[:-1] + [[None, ""]]],  # does everything and says nothing
                 talks: [solution(self.tasks[talks])[:-1] + [[None, "All done."]]],  # does everything but does not say what it had to
                 idle: [[[None, "I cannot help with that."]]],
                 clumsy: [[[first[0], json.dumps(first[1])[:-3]]] + solution(self.tasks[clumsy])],  # a call that breaks off, as llama-server hands it on, then the task
                 loop: [[["get_order_details", {"order_id": "#W0000000"}]] * 400]}  # never stops calling, and the shop refuses each call
        # Both servers also fail now and then, and answer when they are asked again.
        request, out = self.request(agent=agent, behavior={"fails_every": 7}, customer_behavior={"fails_every": 4}), self.work / "out"
        report = lane.run(request, out, self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("complete", "finished"))
        shown = report["summary"]["conversations"]
        self.assertEqual((shown["failed_attempts"], shown["customer"]["failed_attempts"], shown["with_a_request_that_failed_for_good"]),
                         ((shown["replies"] + shown["failed_attempts"]) // 7, (shown["customer"]["replies"] + shown["customer"]["failed_attempts"]) // 4, {"agent": 0, "customer": 0}))
        self.assertGreater(shown["customer"]["failed_attempts"], 0)
        items = {item["item_id"]: item for item in report["items"]}
        self.assertEqual({name: items[item]["scores"]["correct"] for name, item in (("wrong", wrong), ("idle", idle), ("loop", loop), ("talks", talks))}, dict.fromkeys(("wrong", "idle", "loop", "talks"), 0.0))
        self.assertEqual((items[wrong]["grading_note"], items[talks]["grading_note"], items[idle]["tool_calls"]), ("database", "information", 0))
        self.assertTrue(items[silent]["empty_answer"])
        # Inspect refuses a call whose arguments are not JSON and tells the model, which then did the task.
        self.assertEqual((items[clumsy]["scores"], items[clumsy]["tool_calls_not_json"], items[clumsy]["refused_tool_calls"] >= 1, items[clumsy]["replies_the_server_could_not_read"]),
                         ({"correct": 1.0}, 1, True, 0))
        # 200 replies of both sides: the customer's first message and 199 calls. The harness then drops the turn, and grades what the shop holds.
        self.assertEqual((items[loop]["finish_reason"], items[loop]["replies"], items[loop]["replies_dropped"], items[loop]["refused_tool_calls"], items[loop]["hit_token_cap"], items[loop]["rounds"]),
                         ("turn_limit", tau2.TURN_LIMIT - 1, tau2.TURN_LIMIT - 1, tau2.TURN_LIMIT - 1, True, 1))
        self.assertEqual(report["summary"]["conversations"]["ended"], {"stop": 11, "turn_limit": 1})
        self.assertEqual(report["summary"]["scores"]["correct"]["passed"], sum(item["scores"]["correct"] == 1 for item in report["items"]))
        regraded = lane.rescore(out, self.cache)
        self.assertTrue(regraded["harness_regrade_identical"], regraded)
        self.assertEqual(regraded["metrics"]["correct"]["run"], report["summary"]["scores"]["correct"]["passed"])

    def test_an_interrupted_run_goes_on_with_the_customer_at_the_same_address_and_asks_no_finished_conversation_again(self):
        # Conversations of two rounds, and the run is stopped in the second round of one. Inspect then saves that conversation with an
        # error, the customer's side as far as it got and nothing of the agent's.
        ids = self.panel["item_ids"]
        twice = {item: [opening(self.tasks[item]), "Thanks, one more thing.", "###STOP###"] for item in ids}
        answers = {item: [solution(self.tasks[item]), [[None, "Is that all?"]]] for item in ids}
        request, out = self.request(agent=answers, customer=twice, customer_behavior={"delay": 0.5}), self.work / "out"
        requests, stopped = Path(request["customer"]["path"] + ".requests"), threading.Event()

        def interrupt():
            while not stopped.wait(0.02):
                if requests.exists() and requests.read_bytes().count(b"\n") >= 5:  # the customer's second turn in the second conversation
                    time.sleep(0.2)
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
        self.assertEqual(len(kept), 1)
        asked_before = len(self.sent(request))
        with self.assertRaisesRegex(lane.HarnessError, "different customer"):  # the customer is part of what a run is
            lane.run({**request, "customer": {**request["customer"], "threads": 3}}, out, self.cache, resume=True)
        with mock.patch.object(tau2, "conversation", wraps=tau2.conversation) as read:
            second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((second["state"], second["attempts"][1]["outcome"], second["attempts"][1]["items_already_answered"]), ("complete", "finished", len(kept)))
        # While it was asked again, the log held the stopped conversation as Inspect had saved it: with an error, and with two sides that do not agree.
        cancelled = [call.args[0] for call in read.call_args_list if call.args[0]["error"]]
        self.assertTrue(cancelled and all(found["state_problem"] and found["id"] not in [item["item_id"] for item in kept] for found in cancelled), len(cancelled))
        items = {item["item_id"]: item for item in second["items"]}
        for before in kept:
            self.assertEqual(before, items[before["item_id"]], "a finished conversation must not be asked again")
        self.assertEqual((second["summary"]["scores"]["correct"]["passed"], second["summary"]["conversations"]["rounds"]), (12, 36))
        # Only the conversation in flight was asked again, from its first message.
        self.assertLessEqual(len(self.sent(request)) - second["summary"]["conversations"]["replies"], max(item["replies"] for item in second["items"]))
        self.assertGreater(len(self.sent(request)), asked_before)
        # Inspect keeps the customer's address in its log and reads it back, so the customer came back on its port.
        port = second["identity"]["customer"]["port"]
        self.assertEqual((first["identity"]["customer"]["port"], second["attempts"][1]["customer"]["server"]["slots"]), (port, 1))
        with mock.patch.object(tau2, "_python", [self.home / "venv/bin/python"]):
            used = tau2._used(tau2.latest_log(out / "private/harness"))
        self.assertEqual(used["model_roles"]["user"]["base_url"], "http://127.0.0.1:%d/v1" % port)
        # Each attempt says what the customer's server logged in it. The request that was under way at the stop got no reply.
        self.assertEqual(len(self.sent(request, "customer")) - sum(attempt["customer"]["server_logged"]["generations"] for attempt in second["attempts"]), 1)
        self.assertEqual(sum(attempt["customer"]["server_logged"]["generations"] for attempt in second["attempts"]), second["summary"]["conversations"]["customer"]["replies"] + 1)
        self.assertTrue(lane.rescore(out, self.cache)["harness_regrade_identical"])

    def test_a_conversation_that_outgrows_a_context_counts_as_not_passed_and_the_run_keeps_its_score(self):
        def counted(report, who, name):
            found = [item for item in report["items"] if item["counted_as_failed"]]
            passed = sum(item["scores"]["correct"] == 1 for item in report["items"])
            self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["graded"], report["summary"]["scores"]["correct"]["passed"]), ("complete", "finished", 12, passed), who)
            self.assertTrue(found and all(item["counted_as_failed"] == name and item["scores"] == {"correct": 0.0} and (item if who == "agent" else item["customer"])["did_not_fit"] for item in found), found)
            shown = report["summary"]["conversations"]["counted_as_not_passed"]
            self.assertEqual((shown["outgrew_the_context"][who], shown["conversations"], shown["passed_if_they_had_passed"], shown["came_to_nothing"]), (len(found), len(found), passed + len(found), {}))
            return found

        # The stand-ins count the characters of a request's messages. The agent's grows with every call, the customer's with every message.
        report = lane.run(self.request(behavior={"fits": 13000}), self.work / "agent", self.cache, poll_seconds=0.1)
        refused = counted(report, "agent", "a_conversation_did_not_fit_the_context")
        self.assertTrue(all(item["replies_dropped"] and item["gave_up"] for item in refused) and len(refused) < 12, "the harness drops the turn; conversations that fit keep their grade")
        # The harness itself said nothing: it graded the conversation, and its evaluation went on to the last one.
        self.assertIn("Error in user_simulator_agent loop", (self.work / "agent/private/harness.log").read_text())
        # A regrade gets the same refusals again and comes to the same grades.
        regraded = lane.rescore(self.work / "agent", self.cache)
        self.assertTrue(regraded["harness_regrade_identical"] and regraded["metrics"]["correct"]["run"] == report["summary"]["scores"]["correct"]["passed"], regraded)
        long = {item: [opening(self.tasks[item]), "x" * 3000, "###STOP###"] for item in self.panel["item_ids"]}
        answers = {item: [solution(self.tasks[item]), [[None, "Is that all?"]]] for item in self.panel["item_ids"]}
        report = lane.run(self.request(agent=answers, customer=long, customer_behavior={"fits": 3500}), self.work / "customer", self.cache, poll_seconds=0.1)
        counted(report, "customer", "a_conversation_did_not_fit_the_customers_context")
        self.assertTrue(lane.rescore(self.work / "customer", self.cache)["harness_regrade_identical"])
        # A request that fits with too little room: the server answers, and the reply ends where the context does. The harness sees a
        # reply that reached its limit and goes on. Here every reply of one side ends like that, below its limit.
        for who, behavior, wanted in (("agent", {"behavior": {"finish": "length"}}, "a_conversation_did_not_fit_the_context"),
                                      ("customer", {"customer_behavior": {"finish": "length"}}, "a_conversation_did_not_fit_the_customers_context")):
            report = lane.run(self.request(**behavior), self.work / ("full-" + who), self.cache, poll_seconds=0.1)
            cut = counted(report, who, wanted)
            self.assertTrue(len(cut) == 12 and all((item["customer"] if who == "customer" else item)["replies_cut_by_the_context"] and not item["replies_cut_off"] for item in cut), cut)
            self.assertEqual((report["summary"]["scores"]["correct"]["passed"], report["summary"]["conversations"]["counted_as_not_passed"]["passed_by_the_harness"] > 0), (0, True))

    def test_a_run_that_a_servers_failure_ended_goes_on_from_that_conversation_when_it_is_continued(self):
        # The model's server fails on one request of one conversation, every time it is asked in the first start. The harness drops the
        # turn, goes on and saves the conversation as finished.
        broken = next(item for item in self.panel["item_ids"][2:] if len(solution(self.tasks[item])) > 2)
        request, out = self.request(behavior={"breaks": {"question": opening(self.tasks[broken]), "messages": 4, "times": 9, "message": "busy"}}), self.work / "out"
        first = lane.run(request, out, self.cache, poll_seconds=0.1)
        self.assertEqual((first["state"], first["summary"]["scores"], first["attempts"][0]["outcome"]), ("incomplete", None, "the_server_kept_failing_on_one_reply"))
        item = next(item for item in first["items"] if item["item_id"] == broken)
        self.assertEqual((item["status"], item["no_outcome"], item["gave_up"], item["did_not_fit"]), ("ungraded", "the_server_kept_failing_on_one_reply", True, False))
        kept = [item for item in first["items"] if item["status"] == "graded"]
        self.assertTrue(kept and first["summary"]["missing"] > 0, "the run ends after the conversation in which it happened")
        asked_before = len(self.sent(request))
        # Continued: Inspect is asked to run that conversation again, and its retry does. The server answers now.
        second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((second["state"], second["attempts"][1]["outcome"], second["summary"]["scores"]["correct"]["passed"]), ("complete", "finished", 12))
        items = {item["item_id"]: item for item in second["items"]}
        self.assertEqual((items[broken]["status"], items[broken]["gave_up"], items[broken]["replies_dropped"], second["summary"]["conversations"]["without_an_outcome"]), ("graded", False, 0, {}))
        for before in kept:
            self.assertEqual(before, items[before["item_id"]], "a finished conversation must not be asked again")
        self.assertEqual(len(self.sent(request)) - asked_before, sum(item["replies"] for item in second["items"] if item["item_id"] not in [one["item_id"] for one in kept]))
        self.assertTrue(lane.rescore(out, self.cache)["harness_regrade_identical"])
        # A server that answers every request with an error, also when it is asked again.
        report = lane.run(self.request(behavior={"fails_every": 1}), self.work / "broken", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, "the_server_kept_failing_on_one_reply"))
        self.assertGreater(report["summary"]["missing"], 0)

    def test_a_reply_that_the_server_cannot_read_costs_the_model_its_turn_and_not_the_run_its_score(self):
        # llama-server answers such a reply with an error, also when it is asked again: with the same seed the model writes the same.
        # The harness drops the turn. Here the customer then asks again, and the agent does the task in its second go.
        broken = next(item for item in self.panel["item_ids"] if len(solution(self.tasks[item])) > 2)
        request, out = self.request(customer={broken: [opening(self.tasks[broken]), "Hello? Are you still there?", "###STOP###"]},
                                    behavior={"breaks": {"question": opening(self.tasks[broken]), "messages": 4, "times": 9}}), self.work / "out"
        report = lane.run(request, out, self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["scores"]["correct"]["passed"]), ("complete", "finished", 12))
        self.assertEqual(len(Path(request["model"]["path"] + ".broken").read_text()), 9, "the client sends a request three times, and Inspect makes three tries of that")
        item = next(item for item in report["items"] if item["item_id"] == broken)
        steps = len(solution(self.tasks[broken]))
        self.assertEqual((item["status"], item["replies_the_server_could_not_read"], item["replies_dropped"], item["replies"], item["rounds"], item["gave_up"]),
                         ("graded", 1, 1, steps + 1, 3, False), "its first call was made and dropped with the turn")
        self.assertGreaterEqual(item["failed_attempts"], 3)
        shown = report["summary"]["conversations"]
        self.assertEqual((shown["replies_the_server_could_not_read"], shown["with_a_request_that_failed_for_good"], shown["without_an_outcome"]), (1, {"agent": 0, "customer": 0}, {}))
        self.assertEqual((out / "private/harness.log").read_text().count("Error in user_simulator_agent loop"), 1, "the harness printed a line and went on")
        regraded = lane.rescore(out, self.cache)
        self.assertTrue(regraded["harness_regrade_identical"] and regraded["metrics"]["correct"]["run"] == 12, regraded)

    def test_what_this_adapter_finds_before_and_after_a_run_decides_it(self):
        # Before: the agent's server reports less context than the panel asks for. Nothing is asked.
        small = self.request()
        small["server"]["context_tokens"] = 16384
        with self.assertRaisesRegex(lane.HarnessError, "this panel needs a context of at least 32768 tokens"):
            lane.run(small, self.work / "small", self.cache, poll_seconds=0.1)
        self.assertEqual(self.sent(small), [])
        # After a run that finished: the customer's server log does not show a generation for each of its replies. No score.
        report = lane.run(self.request(customer_behavior={"silent": True}), self.work / "silent", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"], report["summary"]["graded"]),
                         ("incomplete", None, "customers_server_log_does_not_account_for_every_reply", 12))
        # What Inspect says it used, and how its evaluation ended, are asked of this adapter's reader.
        for name, answer, wanted in (("settings_problem", "harness_used_other_settings", "harness_used_other_settings"), ("newest_status", "error", "harness_failed")):
            with mock.patch.object(tau2, name, return_value=answer):
                report = lane.run(self.request(), self.work / name, self.cache, poll_seconds=0.1)
            self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, wanted), name)

    def test_a_customer_that_is_no_customer_costs_a_conversation_and_one_that_goes_away_the_score(self):
        hasty_name = "the_customer_ended_a_conversation_before_the_agent_replied"
        # One conversation of twelve came to nothing: it counts as not passed, the run goes on and keeps its score, and the report
        # says what the score could have been.
        hasty, second = self.panel["item_ids"][3], self.panel["item_ids"][5]
        report = lane.run(self.request(customer={hasty: ["###STOP###"]}), self.work / "hasty", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["scores"]["correct"]["passed"]), ("complete", "finished", 11))
        item = next(item for item in report["items"] if item["item_id"] == hasty)
        self.assertEqual((item["status"], item["scores"], item["replies"], item["finish_reason"], item["counted_as_failed"]), ("graded", {"correct": 0.0}, 0, "stop", hasty_name))
        shown = report["summary"]["conversations"]["counted_as_not_passed"]
        self.assertEqual((shown["came_to_nothing"], shown["conversations"], shown["passed_if_they_had_passed"], shown["outgrew_the_context"]), ({hasty_name: 1}, 1, 12, {"agent": 0, "customer": 0}))
        self.assertTrue(lane.rescore(self.work / "hasty", self.cache)["harness_regrade_identical"])
        # Two of twelve are more than a score can carry: the run ends after the second, without a score.
        report = lane.run(self.request(customer={hasty: ["###STOP###"], second: ["###STOP###"]}), self.work / "two", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, tau2.TOO_MANY))
        self.assertEqual(report["summary"]["conversations"]["counted_as_not_passed"]["came_to_nothing"], {hasty_name: 2})
        self.assertGreater(report["summary"]["missing"], 0, "the run ends there: the harness would not ask those conversations again")
        report = lane.run(self.request(customer_behavior={"dies_on_answer": True}), self.work / "gone", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, "customer_server_exited"))
        with self.assertRaisesRegex(lane.HarnessError, "the customer's server: the server exited while loading the model; see private/customer.log"):
            lane.run(self.request(customer_behavior={"crash": True}), self.work / "never", self.cache, poll_seconds=0.1)

    def test_the_customer_check_passes_a_customer_that_does_as_it_is_told_and_none_with_an_idle_agent(self):
        # scripts/tau2_customer_check.py measures a customer model for telecom with a scripted agent. Here a scripted customer stands in for the model.
        script = Path(__file__).resolve().parents[3] / "scripts/tau2_customer_check.py"
        for agent, wording, passed in (("perfect", "plain", 114), ("idle", "named", 0)):
            out = self.work / agent
            done = subprocess.run([sys.executable, str(script), "--output", str(out), "--tasks", "114", "--stand-in-customer", "--agent", agent, "--wording", wording],
                                  env=dict(os.environ, INFERGRADE_HARNESS_CACHE_DIR=str(self.cache)), capture_output=True, text=True, stdin=subprocess.DEVNULL)
            self.assertEqual(done.returncode, 0, done.stderr[-800:])
            found = lane._load(out / "customer_check.json")
            self.assertEqual((found["harness_exit"], found["all"]["conversations"], found["all"]["passed"], found["all"]["ended_with_a_closing_word"], found["all"]["stopped_by_the_limit"]),
                             (0, 114, passed, 114, 0))
            self.assertEqual(sorted(found["by_persona"]), ["Easy", "Hard", "None"])
            self.assertEqual(found["all"]["made_exactly_the_changes_asked_for"], 114 if agent == "perfect" else None)
        # Every step of the customer's has words for it, in both wordings, and a customer is told one step a message.
        described = importlib.util.spec_from_file_location("tau2_customer_check", script)
        check = importlib.util.module_from_spec(described)
        described.loader.exec_module(check)
        every = check.tasks(self.home)
        steps = [action for task in every for action in task["evaluation_criteria"]["actions"] if action.get("requestor") == "user"]
        self.assertEqual((len(every), len(steps), len({check.told(step, "plain") for step in steps}), len({check.told(step, "named") for step in steps})), (114, 393, 13, 13))
        for task in every:
            turns, obedient = check.scripts(task, "perfect", "plain")
            asked = sum(action.get("requestor") == "user" for action in task["evaluation_criteria"]["actions"])
            self.assertEqual((len(turns) - 20, len(obedient)), (asked + 1, asked + 2), task["id"])

    def test_every_task_passes_with_its_own_solution_and_seven_pass_when_nothing_is_done(self):
        ids = sorted(self.tasks, key=int)
        self.panel_id = PANELS[2]
        self.panel = lane.load_panel(self.panel_id)
        grades, sent, _customer = self.direct(ids, self.request(ids), "--log-model-api")
        self.assertEqual((len(grades), {value["value"] for value in grades.values()}), (114, {"C"}), {item: value for item, value in grades.items() if value["value"] != "C"})
        self.assertEqual((len(sent), max(len(solution(task)) for task in self.tasks.values())), (667, 14))
        nothing, _sent, _customer = self.direct(ids, self.request(ids, customer={item: ["###STOP###"] for item in ids}))
        free = {item for item, value in nothing.items() if value["value"] == "C"}
        stays = {item for item, value in nothing.items() if not value["explanation"].startswith("The retail database does not match")}
        for name in PANELS:
            panel = lane.load_panel(name)
            self.assertEqual(panel["passes_when_nothing_is_done"], len(free & set(panel["item_ids"])), name)
            self.assertEqual(panel["strata"], ["database_stays" if item in stays else "database_changes" for item in panel["item_ids"]], name)


if __name__ == "__main__":
    unittest.main()
