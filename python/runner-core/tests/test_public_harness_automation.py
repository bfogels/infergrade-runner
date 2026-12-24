"""AutomationBench in the public benchmark lane: tasks from hand-made harness files, the lane's steps around a run, and the real harness.

The last part needs the prepared harness (`infergrade public-benchmark prepare --harness automation`) and is skipped where it is
absent. No model runs: a stand-in server plays scripted tool calls, so no score here says anything about a model.
"""
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from infergrade import public_harness as lane
from infergrade import public_harness_automation as automation
from infergrade import public_harness_documents as documents
from infergrade import public_harness_vllm
from test_public_harness import make_request

ROOT = Path(__file__).resolve().parents[3]
PANELS = ("automation-bench-12-v1", "automation-bench-30-v1", "automation-bench-102-v1")  # each is the start of the next
CAP = 100
SYSTEM = "You are a workflow automation agent."
OVERFLOW = "ModelError() -> BadRequestError('Error code: 400 - request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it')"
# What llama-server writes for one generation, as far as the lane reads it.
GENERATION = ("0.01 I slot   operator(): id  0 | task 0 | new prompt, n_ctx_slot = 32768, n_keep = 0, task.n_tokens = %d\n"
              "0.01 I slot launch_slot_: id  0 | task -1 | sampler chain: logits -> temp-ext -> greedy\n"
              "0.02 I slot print_timing: id  0 | task 0 | prompt eval time =      68.03 ms /    15 tokens (    4.54 ms per token)\n"
              "0.02 I slot print_timing: id  0 | task 0 |        eval time =     121.52 ms / %5d tokens (   11.05 ms per token)\n")


def saved(task="sales.a", index=0, calls=(("api_search", {"query": "send"}), ("api_fetch", {"method": "POST", "url": "https://x"})), last="Done.",
          checks=((True, False), (False, False), (True, True)), error=None, endings=None, tokens=7, **change):
    """One finished task as EvalScope's adapter saves it: (its line of the predictions file, its line of the reviews file).

    `calls` are the model's replies that hold a call, one each, and `last` its closing words. `checks` are the benchmark's checks
    as (passed, left out of the score). The benchmark counts a reply's tokens and its ending when it runs the reply's calls, so
    the closing reply is in neither. `error` is the benchmark's own record of what ended the task early. A task that did not end
    with words ends with the calls of its last reply, which the benchmark made no more.
    """
    domain = task.split(".")[0]
    messages = [{"id": "s", "role": "system", "content": SYSTEM, "source": "input"}, {"id": "u", "role": "user", "content": "Do %s." % task, "source": "input"}]
    for number, (name, given) in enumerate(calls):
        messages += [{"id": "a%d" % number, "role": "assistant", "content": "", "source": "generate", "tool_calls": [{"id": "call-%d" % number, "function": {"name": name, "arguments": given}}]},
                     {"id": "t%d" % number, "role": "tool", "content": "private tool result", "source": "generate", "tool_call_id": "call-%d" % number}]
    if last is not None:
        messages.append({"id": "z", "role": "assistant", "content": last, "source": "generate"})
    elif calls:
        messages.pop()
    replies = len(calls) + (last is not None)
    scored = [passed for passed, left_out in checks if not left_out]
    partial = sum(scored) / len(scored) if scored else 0.0
    metrics = {"partial_credit": partial, "task_completed_correctly": float(partial == 1.0)}
    endings = ["tool_calls"] * len(calls) if endings is None else endings
    record = {"task": task, "metrics": metrics, "usage": {"input_tokens": 10 * len(endings), "output_tokens": tokens * len(endings)} if endings else {},
              "debug": {"finish_reasons": endings, "empty_responses": [], "errors": []} if endings else {},
              "assertion_results": [{"type": "check_%d" % number, "passed": passed, "excluded": left_out, "params": {"record": task, "number": number}}
                                    for number, (passed, left_out) in enumerate(checks)],
              "end_state": {"meta": {"schema_version": "0.1.0"}, "gmail": {"messages": ["a private end state"]}},
              "perf": {"model_time_s": 0.5 * replies, "model_calls": replies, "cached_input_tokens": 0, "reasoning_tokens": 0, "tool_time_s": 0.25 * len(calls), "tool_calls": len(calls)},
              "error": {"error": "ModelError", "error_chain_repr": error} if error else None}
    record.update(change)
    named = {"record_key": "%s:%d" % (domain, 40 + index), "domain": domain, "task": task, "official_example_id": 500 + index}
    answer = json.dumps({"task": task, "partial_credit": record["metrics"].get("partial_credit"), "task_completed_correctly": record["metrics"].get("task_completed_correctly"), "error": record["error"]})
    prediction = {"index": index, "model": "m", "model_output": {"model": "m", "choices": [{"message": {"role": "assistant", "content": answer}, "stop_reason": "stop"}],
                                                                 "usage": {"input_tokens": 10 * len(endings), "output_tokens": tokens * len(endings)}, "time": None, "metadata": record,
                                                                 "error": record["error"]}, "messages": messages, "metadata": named}
    value = {"pass_rate": record["metrics"].get("task_completed_correctly"), "partial_credit": record["metrics"].get("partial_credit"), "error_rate": float(bool(record["error"]))}
    review = {"index": index, "messages": copy.deepcopy(messages), "sample_score": {"score": {"value": value, "status": "success", "prediction": answer, "main_score_name": "pass_rate"},
                                                                                    "sample_id": index, "sample_metadata": dict(named)}}
    return prediction, review


def lengths_of(prediction, tokens=7):
    """The server's side of one task: every reply's request and length, the closing reply too."""
    return [(100 * (number + 1), tokens) for number in range(prediction["model_output"]["metadata"]["perf"]["model_calls"])]


class TaskTests(unittest.TestCase):
    """What the lane reads from the harness's own files, without the harness."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.work = self.out / "private/harness"
        self.names = ["%s.a" % domain for domain in automation.DOMAINS]
        found = [automation.facts(saved(name)[0]) for name in self.names]
        self.panel = {"panel_id": "hand-made", "benchmark": automation.BENCHMARK, "harness": automation.HARNESS, "item_ids": self.names, "strata": list(automation.DOMAINS),
                      "shuffle_seed": 42, "min_context_tokens": 32768, "passes_when_nothing_is_done": 0, "partial_credit_when_nothing_is_done": {"hr.a": 0.75},
                      "item_sha256": [one["item_sha256"] for one in found], "sent_sha256": [one["sent_sha256"] for one in found]}

    def write(self, tasks, logged=None, reviewed=True, attempts=({"server_log_start": 0, "items_already_answered": 0},), context=32768):
        """The harness's two files for each domain, the server's log and the run's own record. `logged` replaces the server's side of all tasks."""
        shutil.rmtree(self.out / "private", ignore_errors=True)
        (self.out / "private").mkdir(parents=True)
        for kind, part in (("predictions", 0), ("reviews", 1)):
            for pair in tasks if part == 0 or reviewed else ():
                path = self.work / kind / "m" / ("automation_bench_%s.jsonl" % pair[0]["metadata"]["domain"])
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(pair[part]) + "\n")
        made = [one for pair in tasks for one in lengths_of(pair[0])] if logged is None else logged
        (self.out / "private/server.log").write_text("".join(GENERATION % one for one in made))
        (self.out / "run.json").write_text(json.dumps({"identity": {"server": {"mode": "managed", "context_tokens": context}}, "attempts": list(attempts)}))

    def ingest(self, *tasks, **how):
        self.write(tasks, **how)
        return lane.ingest(self.work, "m", self.panel, [], CAP)

    def test_a_task_is_one_item_with_the_benchmarks_two_grades_and_the_servers_count_of_its_replies(self):
        first, second, *rest = self.ingest(saved("sales.a"), saved("marketing.a", calls=(), checks=((True, False), (True, False), (True, True))))
        self.assertEqual((first["item_id"], first["stratum"], first["status"], first["scores"], first["finish_reason"], first["hit_token_cap"], first["no_outcome"]),
                         ("sales.a", "sales", "graded", {"pass_rate": 0.0, "partial_credit": 0.5}, "stop", False, None))
        self.assertEqual(first["checks"], {"scored": 2, "passed": 1, "not_scored": 1}, "a check that held before the task began is left out by the benchmark")
        # Every reply has its length from the server's log. The benchmark's own count leaves out the closing reply.
        self.assertEqual((first["replies"], first["reply_tokens"], first["output_tokens"], first["input_tokens"], first["largest_request_tokens"]), (3, [7, 7, 7], 21, 600, 300))
        self.assertEqual(first["counted_by_the_benchmark"], {"replies": 2, "input_tokens": 20, "output_tokens": 14})
        self.assertEqual((first["tool_calls"], first["tool_calls_not_json"], first["response_seconds"], first["seconds"]), (2, 0, 1.5, 2.0))
        self.assertEqual((second["scores"], second["replies"], second["tool_calls"], second["counted_by_the_benchmark"]),
                         ({"pass_rate": 1.0, "partial_credit": 1.0}, 1, 0, {"replies": 0, "input_tokens": None, "output_tokens": None}))
        self.assertEqual([(item["status"], item["scores"]) for item in rest], [("missing", None)] * 4)
        text = json.dumps([first, second])
        for private in ("send", "https://x", "Done.", "private", SYSTEM):
            self.assertNotIn(private, text, "an item holds no question, reply, tool or state text")
        self.assertEqual(lane.progress(self.work, "m", self.panel), (2, 14), "as the benchmark counted them while the run went on")
        self.assertEqual(len(lane.native_logs(self.work, "m", self.panel)), 4)

    def test_every_ending_is_named_and_a_servers_failure_leaves_no_outcome(self):
        endless = tuple(("api_search", {"query": "more"}) for _ in range(automation.TURNS))
        context = "a_task_did_not_fit_the_context"
        for change, ended, status, why, caveat in (
                ({}, "stop", "graded", None, None),
                # The benchmark's own budget of 50 replies. It grades the task as it stands, and its closing reply is not in its count.
                ({"calls": endless, "last": None, "endings": ["tool_calls"] * 49}, "turn_limit", "graded", None, None),
                # llama-server's refusal of a request that is longer than its context, as the benchmark records it. The benchmark graded the
                # state that the task had reached, and that grade stands with a caveat.
                ({"last": None, "error": OVERFLOW}, "context", "graded", None, context),
                # A harness that recognises the refusal stops the task without an error. Then the task holds fewer replies than its budget.
                ({"last": None}, "context", "graded", None, context),
                ({"last": None, "error": "ModelError() -> APIConnectionError('Connection error.')"}, "error", "ungraded", "the_server_kept_failing_on_one_reply", None),
                ({"last": None, "error": "ModelError() -> InternalServerError('Error code: 500 - busy')"}, "error", "ungraded", "the_server_kept_failing_on_one_reply", None)):
            task = saved("sales.a", **change)
            item = self.ingest(task, saved("marketing.a"))[0]
            self.assertEqual((item["finish_reason"], item["status"], item["no_outcome"], item["model_reply"], item["caveat"]), (ended, status, why, why is None, caveat), change)
            self.assertEqual(item["scores"], {"pass_rate": 0.0, "partial_credit": 0.5} if status == "graded" else None, "the benchmark's own grade of the state as it stood")
            self.assertEqual(item["hit_token_cap"], ended in ("turn_limit", "context"), "more room could have let the task go on")
            items = lane.ingest(self.work, "m", self.panel, [], CAP)
            # Only a server's failure ends the run by its own name. Every other task without a grade is left to the lane's rule for such items.
            self.assertEqual((automation.no_outcome(items), automation.log_problem(self.work, items, True), automation.log_problem(self.work, items, False)), (why,) * 3)
            summary = lane.summarize(items, automation.METRICS)
            self.assertEqual(summary["tasks"]["ended"], {ended: 1, "stop": 1} if ended != "stop" else {"stop": 2})
            self.assertEqual(summary["tasks"].get("graded_where_the_context_ended"), 1 if caveat else None, "named only where there is one")

    def test_an_empty_or_unreadable_reply_is_the_models_failure_and_the_benchmarks_grade_stands(self):
        empty = "EmptyModelResponseError('Model returned no content, reasoning, and did not call any tools')"
        unread = "ModelError() -> InternalServerError('Error code: 500 - Failed to parse input at pos 12: <tool_call>')"
        for error, ended, generations in ((empty, "empty_reply", 3), (unread, "unreadable_reply", 2)):
            # The benchmark asked a third time. An empty reply was generated and then refused by the benchmark. An unreadable one never reached it.
            task = saved("sales.a", last=None, error=error, perf={"model_time_s": 1.0, "model_calls": generations, "tool_time_s": 0.5, "tool_calls": 2})
            item = self.ingest(task, logged=[(100, 7)] * generations)[0]
            self.assertEqual((item["status"], item["scores"], item["finish_reason"], item["no_outcome"], item["replies"]),
                             ("graded", {"pass_rate": 0.0, "partial_credit": 0.5}, ended, None, generations), error)
            self.assertEqual(item["empty_answer"], ended == "empty_reply")
            self.assertEqual(lane.summarize([item], automation.METRICS)["tasks"]["graded_after_an_error_of_the_model"], 1)

    def test_a_reply_that_was_cut_off_is_counted_whether_or_not_the_benchmark_kept_its_ending(self):
        # The second reply was cut off at the limit, and the server said so.
        item = self.ingest(saved("sales.a", endings=["tool_calls", "length"], usage={"input_tokens": 20, "output_tokens": 7 + CAP}), logged=[(100, 7), (200, CAP), (300, 7)])[0]
        self.assertEqual((item["replies_cut_off"], item["replies_cut_by_the_context"], item["hit_token_cap"], item["status"], item["no_outcome"]), (1, 0, True, "graded", None))
        # The closing reply is as long as the limit. The benchmark kept no ending for it, so its length decides.
        item = self.ingest(saved("sales.a"), logged=[(100, 7), (200, 7), (300, CAP)])[0]
        self.assertEqual((item["replies_cut_off"], item["hit_token_cap"], item["status"], item["scores"]), (1, True, "graded", {"pass_rate": 0.0, "partial_credit": 0.5}))
        # A reply that ended by itself at exactly the limit is whole.
        item = self.ingest(saved("sales.a", usage={"input_tokens": 20, "output_tokens": CAP + 7}), logged=[(100, CAP), (200, 7), (300, 7)])[0]
        self.assertEqual((item["replies_cut_off"], item["hit_token_cap"]), (0, False))
        # Cut off below the limit: the context was full. And a request that fills the context together with its reply.
        for change, logged in (({"endings": ["tool_calls", "length"], "usage": {"input_tokens": 20, "output_tokens": 47}}, [(100, 7), (200, 40), (300, 7)]),
                               ({}, [(100, 7), (200, 7), (32761, 7)])):
            item = self.ingest(saved("sales.a", **change), logged=logged)[0]
            self.assertEqual((item["replies_cut_by_the_context"], item["status"], item["no_outcome"], item["caveat"], item["hit_token_cap"]),
                             (1, "graded", None, "a_task_did_not_fit_the_context", True), "the benchmark went on and graded the task: its grade stands, with the caveat")
        # A reply longer than its limit means that the limit was ignored.
        item = self.ingest(saved("sales.a"), logged=[(100, 7), (200, 7), (300, CAP + 1)])[0]
        self.assertEqual((item["status"], item["no_outcome"]), ("ungraded", "a_task_ended_in_no_known_way"))

    def test_the_servers_log_has_to_account_for_every_reply_of_every_task(self):
        pair = [saved("sales.a"), saved("marketing.a", calls=(("api_search", {"query": "x"}),))]
        whole = [(100, 7), (200, 7), (300, 9), (100, 7), (200, 9)]  # each closing reply has another length than the benchmark's sum can show
        items = self.ingest(*pair, logged=whole)
        self.assertEqual([item.get("reply_tokens") for item in items[:2]], [[7, 7, 9], [7, 9]])
        self.assertEqual(lane.evidence_problem({"protocol": "paired_v1"}, {"lengths": [7, 7, 9, 7, 9], "samplers": [], "sampler_chains": []}, items), "server_used_another_sampler",
                         "the lane's own check goes on to the sampler: every length was found")
        for logged, accounted in ((whole[:4], [True, False]),        # a generation is missing at the end
                                  ([(100, 7), (200, 8), (300, 9), (100, 7), (200, 9)], [False, False]),  # a length is not what the benchmark counted
                                  ([(100, 8)] + whole, [False, False]),  # one more than the task had replies, so every later task is in doubt too
                                  (whole + [(100, 7), (200, 7)], [True, True])):  # what a task left behind that was under way when the run stopped
            items = self.ingest(*pair, logged=logged)
            self.assertEqual([item["no_outcome"] is None for item in items[:2]], accounted, logged)
            self.assertEqual([item["no_outcome"] for item in items[:2] if item["no_outcome"]], ["server_log_does_not_account_for_every_reply"] * accounted.count(False))
            self.assertEqual([item["model_reply"] for item in items[:2]], accounted)
            self.assertFalse(any(item["reply_tokens"] for item in items[:2] if item["no_outcome"]), "no length is taken from a log that does not fit")
        # A log without the lengths of the requests still accounts for the replies. Then nothing is said about what was read.
        self.write(pair)
        log = self.out / "private/server.log"
        log.write_text("".join(line for line in log.read_text().splitlines(True) if "new prompt" not in line))
        item = lane.ingest(self.work, "m", self.panel, [], CAP)[0]
        self.assertEqual((item["status"], item["reply_tokens"], item["input_tokens"], item["largest_request_tokens"]), ("graded", [7, 7, 7], None, None))
        # Without the run's own record or the server's log, no reply is accounted for.
        for missing in ("run.json", "private/server.log"):
            self.write(pair)
            (self.out / missing).unlink()
            self.assertEqual({item["no_outcome"] for item in lane.ingest(self.work, "m", self.panel, [], CAP)[:2]}, {"server_log_does_not_account_for_every_reply"})

    def test_each_attempt_is_read_from_its_own_part_of_the_log(self):
        tasks = [saved("sales.a"), saved("marketing.a"), saved("operations.a")]
        first = "".join(GENERATION % one for one in lengths_of(tasks[0][0]) + [(100, 8)])  # the second task was under way when the run was stopped
        second = "".join(GENERATION % one for task in tasks[1:] for one in lengths_of(task[0]))
        self.write(tasks, attempts=({"server_log_start": 0, "items_already_answered": 0}, {"server_log_start": len(first), "items_already_answered": 1}))
        (self.out / "private/server.log").write_text(first + second)
        items = lane.ingest(self.work, "m", self.panel, [], CAP)
        self.assertEqual([(item["status"], item["reply_tokens"]) for item in items[:3]], [("graded", [7, 7, 7])] * 3)
        # Read as one attempt, the generation that was left behind would be taken for a reply of the second task.
        self.write(tasks)
        (self.out / "private/server.log").write_text(first + second)
        self.assertEqual([item["no_outcome"] for item in lane.ingest(self.work, "m", self.panel, [], CAP)[:3]], [None] + ["server_log_does_not_account_for_every_reply"] * 2,
                         "its length is not what the benchmark counted for the second task, and after that nothing is taken")

    def test_a_saved_task_must_be_the_pinned_one_asked_and_graded_as_the_benchmark_does(self):
        other = saved("sales.a")
        other[0]["messages"][1]["content"] = other[1]["messages"][1]["content"] = "Do something else."
        checks = saved("sales.a", checks=((True, False), (False, False)))
        renamed = saved("sales.b")
        graded_elsewhere = saved("sales.a")
        graded_elsewhere[1]["sample_score"]["score"]["value"]["partial_credit"] = 1.0
        other_talk = saved("sales.a")
        other_talk[1]["messages"][-1]["content"] = "Something else was said."
        for task, problem in ((other, "not the pinned one"), (renamed, "not the pinned one"), (checks, "pinned checks"), (graded_elsewhere, "another record"), (other_talk, "another record")):
            with self.assertRaisesRegex(lane.HarnessError, problem):
                self.ingest(task)
        for task in (saved("sales.a", index=1), saved("sales.a", index=-1)):
            with self.assertRaisesRegex(lane.HarnessError, "never scheduled"):
                self.ingest(task)
        self.write([saved("sales.a")])
        shutil.copytree(self.work / "predictions/m", self.work / "predictions/n")
        with self.assertRaisesRegex(lane.HarnessError, "more than one model name"):
            lane.ingest(self.work, "m", self.panel, [], CAP)

    def test_a_task_that_was_saved_twice_or_not_yet_graded_has_no_score(self):
        items = self.ingest(saved("sales.a"), saved("sales.a"), saved("marketing.a"))
        self.assertEqual([item["status"] for item in items[:3]], ["duplicated", "ungraded", "missing"])
        self.assertEqual(items[1]["no_outcome"], "server_log_does_not_account_for_every_reply", "nothing in the log can be told apart beside a task that is there twice")
        # EvalScope saves a task at once and grades when its pass ends. Until then the task is answered and has no grade.
        items = self.ingest(saved("sales.a"), reviewed=False)
        self.assertEqual((items[0]["status"], items[0]["scores"], items[0]["model_reply"], items[0]["no_outcome"]), ("ungraded", None, True, None))
        self.assertIsNone(lane.summarize(items, automation.METRICS)["scores"])
        # A grade that is not one pass or fail with its share of the checks.
        for metrics in ({"partial_credit": 0.5}, {"partial_credit": 0.5, "task_completed_correctly": 1.0}, {"partial_credit": 1.5, "task_completed_correctly": 0.0}):
            item = self.ingest(saved("sales.a", metrics=metrics))[0]
            self.assertEqual((item["status"], item["no_outcome"]), ("ungraded", "the_harness_gave_a_task_no_single_grade"), metrics)
        item = self.ingest(saved("sales.a", end_state=None, assertion_results=[]))[0]
        self.assertEqual((item["status"], item["no_outcome"]), ("ungraded", "the_harness_gave_a_task_no_single_grade"), "nothing was graded without an end state")

    def test_the_summary_adds_up_whole_tasks_and_says_what_nothing_done_scores(self):
        left_out = (True, True)
        tasks = [saved(name, checks=checks) for name, checks in zip(self.names, [((True, False), (True, False), left_out), ((True, False), (False, False), left_out)]
                                                                    + [((False, False), (False, False), left_out)] * 4)]
        items = self.ingest(*tasks)
        self.assertTrue(automation.owns(items))
        self.assertFalse(automation.owns([{"item_id": "7", "stratum": "sales"}]) or automation.owns([]))
        summary = lane.summarize(items, lane.METRICS[automation.BENCHMARK])
        self.assertEqual((summary["scores"]["pass_rate"]["passed"], summary["scores"]["pass_rate"]["rate"], summary["scores"]["partial_credit"]), (1, 1 / 6, {"mean": 0.25}))
        shown = summary["tasks"]
        self.assertEqual((summary["output_tokens"], summary["input_tokens"], summary["generation_seconds"], shown["seconds_of_replies_and_tools"]), (6 * 21, 6 * 600, 9.0, 12.0))
        self.assertEqual((shown["replies"], shown["tool_calls"], shown["largest_request_tokens"], shown["with_some_credit"], shown["checks"]),
                         (18, 12, 300, 2, {"scored": 12, "passed": 3, "not_scored": 6}))
        self.assertEqual(shown["by_category"]["marketing"], {"scheduled": 1, "graded": 1, "passed": 0, "partial_credit": 0.5})
        self.assertEqual(automation.report_fields(self.panel), {"passes_when_nothing_is_done": 0, "partial_credit_when_nothing_is_done": 0.125})
        # The share of the checks is a fraction, so nothing is said about it as right or wrong. A task that stopped at the budget did not finish by itself.
        observed = lane.public_harness_evidence.observed(items, automation.METRICS, lane._NON_BINARY, CAP, multi_timing=lane.MULTI_TIMING[automation.BENCHMARK])
        self.assertEqual((observed["metrics"]["partial_credit"], observed["metrics"]["pass_rate"]["correct"], observed["output_tokens_per_item_limit"], observed["output_tokens_per_reply_limit"]),
                         (None, 1, None, CAP))
        # One unknown time leaves no total.
        tasks[0][0]["model_output"]["metadata"]["perf"]["model_time_s"] = None
        summary = lane.summarize(self.ingest(*tasks), automation.METRICS)
        self.assertEqual((summary["generation_seconds"], summary["tasks"]["without_known_time"]), (None, 1))

    def test_the_generations_of_a_real_log_are_read_in_order(self):
        real = (b"0.04.162.294 I slot   operator(): id  0 | task 0 | new prompt, n_ctx_slot = 8192, n_keep = 0, task.n_tokens = 172\n"
                b"0.04.162.307 I slot   operator(): id  0 | task 0 | cached n_tokens = 0, memory_seq_rm [0, end)\n"
                b"0.11.270.993 I slot print_timing: id  0 | task 0 | prompt eval time =     216.27 ms /   172 tokens (    1.26 ms per token,   795.32 tokens per second)\n"
                b"0.11.270.997 I slot print_timing: id  0 | task 0 |        eval time =    6892.43 ms /   654 tokens (   10.56 ms per token,    94.74 tokens per second)\n"
                b"0.11.270.997 I slot print_timing: id  0 | task 0 |       total time =    7108.69 ms /   826 tokens\n"
                b"0.11.271.016 I slot      release: id  0 | task 0 | stop processing: n_tokens = 825, truncated = 0\n"
                b"0.12.156.834 I slot print_timing: id  0 | task 657 |        eval time =     779.50 ms /    75 tokens (   10.53 ms per token,    94.93 tokens per second)\n")
        self.assertEqual(automation.generations(real), [(172, 654), (None, 75)], "a request's length belongs to the generation that follows it, and to no other")
        self.assertEqual([made for _request, made in automation.generations(real)], lane._server_evidence(self.write_log(real))["lengths"], "the lane's own reader finds the same generations")

    def write_log(self, data):
        path = self.out / "real.log"
        path.write_bytes(data)
        return path


class LaneTests(unittest.TestCase):
    """What the lane asks of the harness and refuses before a run, without the harness."""

    def setUp(self):
        self.panel = lane.load_panel(PANELS[0])
        self.request = {"request_version": lane.REQUEST_VERSION, "panel": PANELS[0], "protocol": "paired_v1", "model": {"label": "m", "path": "/m.gguf", "sha256": "0" * 64},
                        "server": {"mode": "managed", "binary": "/s", "binary_sha256": "0" * 64, "context_tokens": 65536, "gpu_layers": 99},
                        "limits": {"output_tokens_per_item": 4096, "total_output_tokens": 2000000, "wall_seconds": 3600, "request_timeout_seconds": 600}}

    def test_the_command_is_evalscopes_own_with_its_shuffle_and_no_prompt_of_ours(self):
        command = lane.harness_command(Path("/h"), self.request, self.panel, "http://127.0.0.1:1/v1", Path("/d"), Path("/w"))
        # Alone, and with UTF-8 for every text file: the benchmark names no encoding when it reads its API descriptions.
        self.assertEqual(command[:7], ["/h/venv/bin/python", "-I", "-X", "utf8", "-m", "evalscope.cli.cli", "eval"])
        self.assertEqual(lane._python_target(command[1:4] + command[4:6]), ["evalscope"], "another run still sees this one as a benchmark")
        options = dict(zip(command[7::2], command[8::2]))
        self.assertEqual(set(options), {"--model", "--model-id", "--eval-type", "--api-url", "--api-key", "--datasets", "--dataset-args", "--limit", "--seed", "--eval-batch-size",
                                        "--generation-config", "--work-dir"}, "only public options, and none that sets a prompt, a filter, a judge or a number of turns")
        self.assertEqual(command[-1], "--no-timestamp")
        self.assertEqual(json.loads(options["--dataset-args"]), {"automation_bench": {"subset_list": list(automation.DOMAINS), "shuffle": True, "extra_params": {"toolset": "api"}}})
        self.assertEqual((options["--datasets"], options["--limit"], options["--seed"], options["--eval-batch-size"], options["--model"], options["--api-key"]),
                         ("automation_bench", "2", "42", "1", "m", "none"))
        # The adapter passes extra_body on and leaves the seed out, so the seed travels in extra_body. Nothing else is changed.
        sent, asked = json.loads(options["--generation-config"]), lane.generation_config(self.request)
        self.assertEqual(sent, {**asked, "extra_body": {**asked["extra_body"], "seed": asked["seed"]}})
        seeded = dict(self.request, protocol="reference_v1", seed=7, sampler={"settings": {"temperature": 0.6}, "source": "https://huggingface.co/o/m/blob/" + "a" * 40 + "/README.md"})
        again = lane.harness_command(Path("/h"), seeded, self.panel, "u", Path("/d"), Path("/w"), reuse=True)
        self.assertEqual((json.loads(again[again.index("--generation-config") + 1])["extra_body"]["seed"], again[-2:]), (7, ["--use-cache", "/w"]))
        for name, limit in zip(PANELS, ("2", "5", "17")):
            command = lane.harness_command(Path("/h"), self.request, lane.load_panel(name), "u", Path("/d"), Path("/w"))
            self.assertEqual(command[command.index("--limit") + 1], limit)

    def test_only_a_managed_server_with_room_and_one_task_at_a_time(self):
        self.assertIsNone(automation.request_problem(self.request, self.panel))
        attached = dict(self.request, model={"label": "m"}, server={"mode": "attach", "url": "http://127.0.0.1:8000/v1", "model_name": "m"})
        self.assertIn("managed server", automation.request_problem(attached, self.panel))
        self.assertIsNone(automation.request_problem(attached, lane.load_panel("ifbench-30-v1")), "other panels are not its business")
        self.assertIn("32768", automation.server_problem(self.panel, {"context_tokens_per_slot": 16384}))
        self.assertIsNone(automation.server_problem(self.panel, {"context_tokens_per_slot": 32768}))
        self.assertIn("one question at a time", documents.with_load(dict(self.request, concurrency=2), self.panel)[1])
        self.assertIn("only document panels", documents.with_load(dict(self.request, prompt_cache=True), self.panel)[1])
        self.assertIn("one reply per item", public_harness_vllm.request_problem(dict(self.request, server={"context_tokens": 65536, "max_sessions": 1, "prefix_caching": False}), self.panel))
        self.assertIn(automation.BENCHMARK, lane.MANY_REPLIES)
        self.assertIn(automation.PARTIAL, lane._CONTINUOUS)
        self.assertNotIn(automation.BENCHMARK, lane.DIAGNOSTIC)

    def test_the_panels_are_nested_and_hold_the_same_number_of_tasks_of_every_domain(self):
        small, middle, whole = map(lane.load_panel, PANELS)
        self.assertEqual((small["item_ids"], middle["item_ids"]), (whole["item_ids"][:12], whole["item_ids"][:30]))
        for panel, each in ((small, 2), (middle, 5), (whole, 17)):
            self.assertEqual({domain: panel["strata"].count(domain) for domain in automation.DOMAINS}, dict.fromkeys(automation.DOMAINS, each))
            self.assertEqual(automation.per_domain(panel), each)
            # The list goes through the domains task by task, as EvalScope numbers the tasks of each domain.
            self.assertEqual(panel["strata"], list(automation.DOMAINS) * each)
            self.assertTrue(all(item.startswith(domain + ".") for item, domain in zip(panel["item_ids"], panel["strata"])))
            self.assertEqual([len(set(panel[key])) for key in ("item_ids", "item_sha256", "sent_sha256")], [len(panel["item_ids"])] * 3)
            self.assertEqual((panel["benchmark"], panel["harness"], panel["shuffle_seed"], panel["min_context_tokens"], panel["passes_when_nothing_is_done"]),
                             ("automation_bench", "automation", 42, 32768, 0))
            self.assertLessEqual(set(panel["partial_credit_when_nothing_is_done"]), set(panel["item_ids"]))
        self.assertEqual((small["partial_credit_when_nothing_is_done"], middle["partial_credit_when_nothing_is_done"], len(whole["partial_credit_when_nothing_is_done"])), ({}, {}, 2))
        self.assertEqual(whole["dataset"]["revision"], lane.load_pins()["scorers"][automation.BENCHMARK]["commit"])
        with self.assertRaisesRegex(lane.HarnessError, "same number of tasks of every domain"):
            automation.per_domain(dict(whole, item_ids=whole["item_ids"][:13]))

    def test_the_pins_name_one_commit_and_every_build_tool_is_locked(self):
        pins = lane.load_pins()
        spec, pin = lane.harness_pins(pins, automation.HARNESS), pins["scorers"][automation.BENCHMARK]
        lock = (lane._resources() / spec["lock_file"]).read_text()
        self.assertIn("automation-bench @ %s \\\n    --hash=sha256:%s\n" % (pin["archive"]["url"], pin["archive"]["sha256"]), lock, "the source archive is locked by its digest")
        self.assertTrue(pin["archive"]["url"].endswith("/%s.tar.gz" % pin["commit"]) and pin["commit"] in pin["base_url"])
        # The EvalScope adapter names this commit and this version of verifiers itself.
        self.assertEqual((pin["commit"], spec["packages"][1]), ("a321764ace3cfbe42289e6a13abef2f0f4f56fad", {"name": "verifiers", "version": "0.1.12.dev2", "files_sha256": spec["packages"][1]["files_sha256"]}))
        self.assertEqual(spec["packages"][0], pins["harnesses"]["evalscope"]["packages"][0], "the same published EvalScope as the other panels use")
        for tool in spec["build_tools"]:
            self.assertRegex(lane._lock_entry(lock, tool), r"\A%s==[\w.]+ \\\n    --hash=sha256:" % tool)
        self.assertEqual((spec["python_min"], spec["python_max"]), ([3, 13], [3, 13]), "the benchmark needs Python 3.13")
        # EvalScope loads editdistance when it starts, and no release of it has a file for Python 3.13. So it is built from source on
        # every system, with pdm-backend and Cython, which a machine with an empty package cache does not have unless they are named here.
        self.assertLessEqual({"hatchling", "setuptools", "pdm-backend", "cython"}, set(spec["build_tools"]))
        self.assertRegex(lock, r"(?m)^editdistance==0\.8\.1 ")
        # A harness of its own: nothing about it names or moves the environment of the EvalScope panels.
        before = lane.harness_home(lane.harness_pins(pins, "evalscope"), Path("/c"))
        changed = copy.deepcopy(pins)
        changed["harnesses"][automation.HARNESS]["lock_sha256"] = "changed"
        changed["scorers"][automation.BENCHMARK]["commit"] = "changed"
        self.assertEqual(lane.harness_home(lane.harness_pins(changed, "evalscope"), Path("/c")), before)
        self.assertNotEqual(lane.harness_home(lane.harness_pins(changed, automation.HARNESS), Path("/c")), lane.harness_home(spec, Path("/c")))

    def test_the_benchmark_is_built_with_locked_tools_before_anything_else_is_installed(self):
        # The benchmark is published as source and builds with hatchling. With no build isolation the tools have to be there first,
        # each from the lock by its digest. A harness that names none gets setuptools alone, as before.
        pins = lane.load_pins()
        for name, wanted in ((automation.HARNESS, ["setuptools", "hatchling", "packaging", "pathspec", "pluggy", "trove-classifiers", "pdm-backend", "cython"]), ("evalscope", ["setuptools"])):
            spec, steps = lane.harness_pins(pins, name), []
            with tempfile.TemporaryDirectory() as temporary, mock.patch.object(lane.subprocess, "run", side_effect=lambda step, **_how: steps.append(step) or mock.Mock(returncode=0)):
                lane._build_environment(Path(temporary), spec, sys.executable, lane._resources() / spec["lock_file"], {})
                tools = (Path(temporary) / "build-tools.txt").read_text()
            self.assertEqual([line.split("==")[0] for line in tools.splitlines() if "==" in line], wanted, name)
            self.assertTrue(all(line.startswith("    --hash=sha256:") for line in tools.splitlines() if "==" not in line))
            self.assertEqual(len(steps), 3, "the environment, the tools, then everything else")
            self.assertTrue(steps[1][-1].endswith("build-tools.txt") and "--require-hashes" in steps[1] and "--no-deps" in steps[1])
            self.assertTrue({"--no-build-isolation", "--require-hashes", "--no-deps"} <= set(steps[2]) and steps[2][-1].endswith(spec["lock_file"]))

    def test_a_modified_benchmark_package_or_a_missing_search_index_is_refused(self):
        pin = lane.load_pins()["scorers"][automation.BENCHMARK]
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            site = home / "venv/lib/python3.13/site-packages"
            (site / "automationbench/tools/api/schemas").mkdir(parents=True)
            (site / "automationbench/a.py").write_text("x")
            info = site / "automation_bench-1.0.5.dist-info"
            info.mkdir()

            def line(text):
                return "automationbench/a.py,sha256=%s,1\n" % base64.urlsafe_b64encode(hashlib.sha256(text).digest()).rstrip(b"=").decode()

            def pinned(**change):
                listing = hashlib.sha256(line(b"x").rsplit(",", 1)[0].encode() + b"\n").hexdigest()
                return mock.patch.object(automation, "_pin", return_value={**pin, "package": {**pin["package"], "files_sha256": listing}, **change})

            with pinned(), self.assertRaisesRegex(lane.HarnessError, "not installed"):
                automation.verified(home)
            (info / "RECORD").write_text(line(b"x"))
            with pinned(), self.assertRaisesRegex(lane.HarnessError, "search index"):
                automation.verified(home)
            index = site / "automationbench/tools/api/schemas/index.txt"
            index.write_text("an index")
            with pinned(), self.assertRaisesRegex(lane.HarnessError, "search index"):
                automation.verified(home)
            with pinned(search_index={**pin["search_index"], "sha256": hashlib.sha256(b"an index").hexdigest()}) as _pin:
                found = automation.verified(home)
                self.assertEqual(found, {"benchmark": {"name": "automation_bench", "version": "1.0.5", "commit": pin["commit"], "files_verified": 1},
                                         "toolset": "api", "turns": 50, "seed_sent_in": "extra_body"})
                (site / "automationbench/extra.py").write_text("")
                with self.assertRaisesRegex(lane.HarnessError, "unexpected files"):
                    automation.verified(home)
                (site / "automationbench/extra.py").unlink()
                (site / "automationbench/a.py").write_text("y")
                with self.assertRaisesRegex(lane.HarnessError, "was modified: automationbench/a.py"):
                    automation.verified(home)
                # Editing a file and its own checksum line together is caught too.
                (info / "RECORD").write_text(line(b"y"))
                with self.assertRaisesRegex(lane.HarnessError, "file list differs"):
                    automation.verified(home)


def prepared():
    """The prepared harness, or nothing. Looked for only when these tests are asked for, so that no other run touches the cache."""
    if os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") != "1":
        return None
    home = lane.harness_home(lane.harness_pins(lane.load_pins(), automation.HARNESS), lane.default_cache())
    return home if (home / "ready.json").is_file() else None


@unittest.skipUnless(prepared(), "needs the prepared AutomationBench harness: INFERGRADE_TEST_PUBLIC_HARNESS=1 and `prepare --harness automation`")
class RealHarnessTests(unittest.TestCase):
    panel_id = PANELS[0]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.cache, self.home = lane.default_cache(), prepared()
        self.panel = lane.load_panel(self.panel_id)
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, panel=None, **behavior):
        """A stand-in that does nothing at all unless it is given a script: it answers every task with a few words and no call."""
        behavior = {"plays": {}, "plays_by": "first_user", **behavior} if "plays" not in behavior and not behavior.pop("calls_without_end", False) else behavior
        request = dict(make_request(self.work, **behavior), panel=panel or self.panel_id)
        request["server"] = dict(request["server"], context_tokens=32768, gpu_layers=0)
        request["limits"] = dict(request["limits"], wall_seconds=900)
        return request

    def sent(self, request):
        path = Path(request["model"]["path"] + ".requests")
        return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()] if path.is_file() else []

    def test_the_panels_are_what_evalscopes_own_shuffle_gives_and_nothing_done_scores_what_they_say(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import capability_index_panels as drawn
        finally:
            sys.path.pop(0)
        for name, panel in drawn.automation().items():
            self.assertEqual(json.dumps(panel, indent=1, ensure_ascii=False) + "\n", (ROOT / "runtime/public_harness/panels" / (name + ".json")).read_text(encoding="utf-8"), name)
        # A model that makes no call, on all 102 tasks, through the lane.
        whole = lane.load_panel(PANELS[2])
        request = self.request(PANELS[2])
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["graded"]), ("complete", "finished", 102))
        self.assertEqual(report["summary"]["scores"]["pass_rate"]["passed"], whole["passes_when_nothing_is_done"], "no task passes when nothing is done")
        self.assertEqual({item["item_id"]: item["scores"]["partial_credit"] for item in report["items"] if item["scores"]["partial_credit"]}, whole["partial_credit_when_nothing_is_done"])
        self.assertEqual((report["passes_when_nothing_is_done"], round(report["partial_credit_when_nothing_is_done"], 6)), (0, round(report["summary"]["scores"]["partial_credit"]["mean"], 6)))
        self.assertEqual([item["item_id"] for item in report["items"]], whole["item_ids"])
        shown = report["summary"]["tasks"]
        self.assertEqual((shown["ended"], shown["replies"], shown["tool_calls"], shown["without_an_outcome"], shown["without_known_time"]), ({"stop": 102}, 102, 0, {}, 0))
        self.assertEqual({name: group["scheduled"] for name, group in shown["by_category"].items()}, dict.fromkeys(automation.DOMAINS, 17))
        # Every request is the benchmark's: its instructions and the task, its three tools, and the lane's sampler and limit. No prompt of ours.
        asked = self.sent(request)
        self.assertEqual(len(asked), 102)
        allowed = {"model", "messages", "tools", "n", "temperature", "seed", "max_completion_tokens", "chat_template_kwargs", *lane.NEUTRAL, "repetition_penalty", "samplers"}
        self.assertEqual(set().union(*asked), allowed)
        self.assertEqual({(body["seed"], body["temperature"], body["max_completion_tokens"], body["n"], json.dumps(body["chat_template_kwargs"])) for body in asked},
                         {(1, 0.0, 256, 1, '{"enable_thinking": false}')})
        self.assertEqual({tuple(tool["function"]["name"] for tool in body["tools"]) for body in asked}, {("api_search", "api_fetch", "base64_encode")})
        self.assertEqual([[message["role"] for message in body["messages"]] for body in asked], [["system", "user"]] * 102)
        self.assertEqual(len({body["messages"][0]["content"] for body in asked}), 1, "one text of instructions, the benchmark's own")
        self.assertEqual(sorted(automation._canonical([[message["role"], message["content"]] for message in body["messages"]]) for body in asked), sorted(whole["sent_sha256"]))
        again = lane.rescore(self.work / "out", self.cache)
        self.assertEqual((again["harness_regrade_identical"], again["authors_scorer_identical"], again["items"], again["model_server_used"]), (True, None, 102, False))
        self.assertNotIn("diagnostic", report)
        # The run left nothing behind in the prepared environment.
        automation.verified(self.home)

    def play(self):
        """A script for the panel's first task: a search, the creation of the channel that the task asks for, a look, a broken call, and a few words."""
        return [[["api_search", {"query": "slack create channel"}],
                 ["api_fetch", {"method": "POST", "url": "https://slack.com/api/conversations.create", "body": json.dumps({"name": "acct-pinnacle-financial-group"})}],
                 ["api_fetch", {"method": "GET", "url": "https://slack.com/api/conversations.list"}], ["no_such_tool", "{not json"], [None, "The channel exists now."]]]

    def first_task(self):
        """The first task's own request, read from the benchmark's package: the stand-in knows a task by it."""
        self.assertEqual(self.panel["item_ids"][0], "sales.slack_channel_for_new_account")
        done = subprocess.run([str(self.home / "venv/bin/python"), *automation.ISOLATED, "-c", "import json; from automationbench.domains import get_domain_dataset; "
                                    "print(json.dumps([dict(row)['prompt'][1]['content'] for row in get_domain_dataset('sales') if row['task'] == 'sales.slack_channel_for_new_account']))"],
                                   env=lane.harness_env(self.home, self.work), capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        return json.loads(done.stdout.strip().splitlines()[-1])[0]

    def test_calls_change_the_simulated_apps_and_the_grade_follows_from_the_saved_end_state(self):
        request = self.request(plays={self.first_task(): self.play()}, plays_by="first_user", tokens=9, thinks="always")
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("complete", "finished"))
        first, rest = report["items"][0], report["items"][1:]
        # One of the seven checks that count holds now: the channel exists. Four held before and are left out by the benchmark.
        self.assertEqual((first["scores"], first["checks"]), ({"pass_rate": 0.0, "partial_credit": 1 / 7}, {"scored": 7, "passed": 1, "not_scored": 4}))
        self.assertEqual((first["replies"], first["reply_tokens"], first["tool_calls"], first["tool_calls_not_json"], first["finish_reason"]), (5, [9] * 5, 4, 1, "stop"))
        self.assertEqual(first["counted_by_the_benchmark"], {"replies": 4, "input_tokens": 20, "output_tokens": 36}, "the benchmark leaves the closing reply out of its count")
        self.assertEqual((first["reasoning_characters"], first["hit_token_cap"], first["no_outcome"]), (5 * len("hidden"), False, None))
        self.assertTrue(0 < first["response_seconds"] <= first["seconds"], first)
        self.assertTrue(all(item["scores"] == {"pass_rate": 0.0, "partial_credit": 0.0} and item["replies"] == 1 for item in rest))
        self.assertEqual(report["summary"]["scores"]["partial_credit"], {"mean": 1 / 7 / 12})
        self.assertEqual(report["summary"]["output_tokens"], 9 * 16)
        asked = self.sent(request)
        # The model's earlier thinking goes back to the server with every later request. The harness has no option for that.
        self.assertEqual([sorted(message) for message in asked[4]["messages"] if message["role"] == "assistant"], [["content", "reasoning_content", "role", "tool_calls"]] * 4)
        # A call that names no tool or holds no JSON is answered with a message, and the task goes on.
        self.assertEqual(len(asked[4]["messages"]), 10)
        self.assertEqual(report["attempts"][0]["server_logged"]["generations"], 16)
        again = lane.rescore(self.work / "out", self.cache)
        self.assertEqual((again["harness_regrade_identical"], again["metrics"]["partial_credit"]["harness_regrade_mismatches"]), (True, []))
        # The regrade runs the benchmark's checks on the saved end state. Without the new channel in it, the task's grade is another.
        private = self.work / "changed"
        shutil.copytree(self.work / "out/private", private)
        path = private / "harness/predictions/stand-in/automation_bench_sales.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        slack = rows[0]["model_output"]["metadata"]["end_state"]["slack"]
        slack["channels"] = [channel for channel in slack["channels"] if channel["name"] != "acct-pinnacle-financial-group"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        scratch = self.work / "scratch"
        scratch.mkdir()
        grades = automation.regrade(self.home, private, scratch, self.panel)
        self.assertEqual((grades[0], grades[1:]), ({"pass_rate": 0.0, "partial_credit": 0.0}, [item["scores"] for item in rest]))

    def test_a_stopped_run_goes_on_and_asks_only_the_task_that_was_under_way_again(self):
        # Every task is 50 replies with a call each. The run is stopped in the third task.
        request, out = self.request(calls_without_end=True, tokens=5, delay=0.01), self.work / "out"
        requests, stopped = Path(request["model"]["path"] + ".requests"), threading.Event()

        def interrupt():
            while not stopped.wait(0.02):
                if requests.exists() and requests.read_bytes().count(b"\n") >= 120:
                    return os.kill(os.getpid(), signal.SIGINT)

        watcher = threading.Thread(target=interrupt, daemon=True)
        watcher.start()
        try:
            first = lane.run(request, out, self.cache, poll_seconds=0.1)
        finally:
            stopped.set()
            watcher.join()
        self.assertEqual((first["state"], first["attempts"][0]["outcome"], first["summary"]["scores"]), ("incomplete", "interrupted", None))
        kept = [item for item in first["items"] if item["status"] != "missing"]
        # EvalScope asks one domain after another, so both are tasks of the first domain. It grades when its pass ends, so neither has a grade yet.
        self.assertEqual([(item["item_id"].split(".")[0], item["status"], item["replies"], item["no_outcome"]) for item in kept], [("sales", "ungraded", 50, None)] * 2)
        asked_before = len(self.sent(request))
        with self.assertRaisesRegex(lane.HarnessError, "different"):
            lane.run({**request, "limits": {**request["limits"], "output_tokens_per_item": 128}}, out, self.cache, resume=True)
        second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((second["state"], second["attempts"][1]["outcome"], second["attempts"][1]["items_already_answered"]), ("complete", "finished", 2))
        items = {item["item_id"]: item for item in second["items"]}
        for before in kept:
            self.assertEqual({**before, "status": "graded", "scores": {"pass_rate": 0.0, "partial_credit": 0.0}}, items[before["item_id"]], "a finished task must not be asked again")
        self.assertEqual({(item["status"], item["replies"], item["finish_reason"], item["hit_token_cap"], item["output_tokens"]) for item in second["items"]}, {("graded", 50, "turn_limit", True, 250)})
        # Only the task under way was asked again, from its first message. What it had generated before stays in the first attempt's part of the log.
        left_over = asked_before - 100
        self.assertTrue(0 < left_over < 50, left_over)
        self.assertEqual(len(self.sent(request)), 600 + left_over)
        self.assertEqual([attempt["server_logged"]["generations"] for attempt in second["attempts"]][1], 500)
        self.assertTrue(lane.rescore(out, self.cache)["harness_regrade_identical"])

    def test_a_task_that_outgrows_the_context_ends_the_run_without_a_score(self):
        # The stand-in refuses a request whose messages are longer than this, in llama-server's own words.
        request = self.request(calls_without_end=True, tokens=5, fits=6000)
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["scores"]), ("incomplete", "a_task_did_not_fit_the_context", None))
        self.assertEqual(report["summary"]["tasks"]["without_an_outcome"], {"a_task_did_not_fit_the_context": 12})
        self.assertEqual({(item["status"], item["finish_reason"], item["model_reply"]) for item in report["items"]}, {("ungraded", "context", False)})
        self.assertTrue(all(0 < item["replies"] < 50 for item in report["items"]))
        with self.assertRaisesRegex(lane.HarnessError, "only a complete run"):
            lane.rescore(self.work / "out", self.cache)

    def test_replies_at_the_limit_and_empty_replies_are_counted_and_the_benchmarks_grade_stands(self):
        # Every reply is as long as the limit, and the server says that it was cut off. The benchmark keeps no ending of a closing reply.
        report = lane.run(self.request(tokens=256, finish="length"), self.work / "cut", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["hit_token_cap"], report["summary"]["tasks"]["replies_cut_off"], report["observed"]["cut_off"], report["observed"]["finished"]),
                         ("complete", 12, 12, 12, 0))
        # A reply without words, call or thinking: the benchmark ends the task there and grades what was done until then.
        play = [[["api_fetch", {"method": "POST", "url": "https://slack.com/api/conversations.create", "body": json.dumps({"name": "acct-pinnacle-financial-group"})}], [None, ""]]]
        report = lane.run(self.request(plays={self.first_task(): play}, plays_by="first_user", tokens=9), self.work / "empty", self.cache, poll_seconds=0.1)
        first = report["items"][0]
        self.assertEqual((report["state"], first["status"], first["scores"], first["finish_reason"], first["empty_answer"], first["replies"], first["reply_tokens"]),
                         ("complete", "graded", {"pass_rate": 0.0, "partial_credit": 1 / 7}, "empty_reply", True, 2, [9, 9]))
        self.assertEqual((report["summary"]["tasks"]["graded_after_an_error_of_the_model"], report["summary"]["empty_answers"]), (1, 1))
        self.assertTrue(lane.rescore(self.work / "empty", self.cache)["harness_regrade_identical"])


if __name__ == "__main__":
    unittest.main()
