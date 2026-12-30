"""LiveCodeBench in a sandbox, without the harness and without a sandbox: the relay, the kept replies and what a report says.

test_public_harness_sandbox_real.py runs both passes with the real EvalScope, in the real sandbox, on programs that the test wrote.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import ctypes
import errno
import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

from infergrade import public_harness as lane
from infergrade import public_harness_livecodebench as lcb
from infergrade import public_harness_sandbox as sandbox

QUESTION = [{"role": "system", "content": "Write a program."}, {"role": "user", "content": "### Question:\nq0"}]
ANSWER = {"id": "chatcmpl-1", "object": "chat.completion", "model": "m", "choices": [{"index": 0, "finish_reason": "stop", "message": {
    "role": "assistant", "content": "```python\nprint(1)\n```", "reasoning_content": "Let me think."}}], "usage": {"prompt_tokens": 9, "completion_tokens": 7, "total_tokens": 16}}
REAL_IDENTITY, REAL_SIGNAL, REAL_CHECK, REAL_OUTLIVED, REAL_RULES = sandbox._identity, sandbox._signal_exactly, sandbox._signals_are_exact, sandbox._outlived, sandbox._under_rules
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(base, body, path="/chat/completions"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with OPEN.open(urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json", "Authorization": "Bearer none"}), timeout=10) as answer:
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as error:
        with error:
            body = error.read()
            return error.code, json.loads(body) if body[:1] in (b"{", b"[") else None


class RelayTests(unittest.TestCase):
    """While the harness runs on the open machine, it must never hold a reply of the model's."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work, self.heard, self.says = Path(temporary.name), [], [(200, ANSWER)]
        test = self

        class Server(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                test.heard.append((self.path, dict(self.headers), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.answer(*(test.says.pop(0) if len(test.says) > 1 else test.says[0]))

            def do_GET(self):
                test.heard.append((self.path, dict(self.headers), None))
                self.answer(200, {"data": [{"id": "m"}]})

            def answer(self, code, payload):
                body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.upstream = "http://127.0.0.1:%d/v1" % self.server.server_address[1]
        self.kept = self.work / "replies.jsonl"

    def test_a_request_goes_on_unchanged_and_the_reply_comes_back_as_a_placeholder(self):
        asked = {"model": "m", "messages": QUESTION, "temperature": 0.0, "max_tokens": 256, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}}
        with sandbox.relay(self.upstream, self.kept, 30) as base:
            self.assertRegex(base, r"\Ahttp://127\.0\.0\.1:\d+/v1\Z")
            code, got = post(base, asked)
            self.assertEqual(OPEN.open(base + "/models", timeout=10).status, 200)
        self.assertEqual((code, self.heard[0][0], self.heard[0][2], self.heard[0][1]["Authorization"]), (200, "/v1/chat/completions", asked, "Bearer none"))
        self.assertEqual(self.heard[1][0], "/v1/models")
        # The harness gets the server's length, ending and id, and nothing the model wrote.
        self.assertEqual(got["choices"], [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": sandbox.PLACEHOLDER}}])
        self.assertEqual({name: got[name] for name in ("id", "model", "usage")}, {name: ANSWER[name] for name in ("id", "model", "usage")})
        self.assertNotIn("print(1)", json.dumps(got))
        self.assertNotIn("Let me think", json.dumps(got))
        (row,) = lane._jsonl(self.kept)
        self.assertEqual((row["response"], row["sent_sha256"], self.kept.stat().st_mode & 0o077), (ANSWER, lcb.sent_digest(QUESTION), 0))
        self.assertGreaterEqual(row["seconds"], 0)

    def test_answers_to_questions_asked_at_once_are_each_kept_for_their_own_question(self):
        questions = [[QUESTION[0], {"role": "user", "content": "### Question:\nq%d" % number}] for number in range(16)]
        arrived = threading.Barrier(16, timeout=30)  # no answer goes out before all sixteen questions are there

        class Server(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                said = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][-1]["content"]
                arrived.wait()
                body = json.dumps({**ANSWER, "id": said, "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "answer to " + said}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        class Together(http.server.ThreadingHTTPServer):
            request_queue_size = 128

        server = Together(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with sandbox.relay("http://127.0.0.1:%d/v1" % server.server_address[1], self.kept, 30) as base:
            threads = [threading.Thread(target=post, args=(base, {"messages": asked})) for asked in questions]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(60)
        kept = sandbox.kept_answers(self.kept)
        self.assertEqual({said: answer["response"]["choices"][0]["message"]["content"] for said, answer in kept.items()},
                         {lcb.sent_digest(asked): "answer to " + asked[-1]["content"] for asked in questions})

    def test_a_continued_run_hears_the_harness_at_the_same_address(self):
        """The harness goes on with saved replies only if its settings, the address among them, are the ones it started with."""
        with sandbox.relay(self.upstream, self.kept, 30) as first:
            pass
        with sandbox.relay(self.upstream, self.kept, 30) as second:
            self.assertEqual(second, first)
            with self.assertRaisesRegex(lane.HarnessError, "which this run must reuse, is taken"), sandbox.relay(self.upstream, self.kept, 30):
                pass
        self.assertEqual(json.loads((self.work / "relay.json").read_text()), {"port": int(first.split(":")[2].split("/")[0])})

    def test_an_answer_kept_after_a_killed_write_is_not_lost_in_the_half_line(self):
        """A review reproduced it: after a kill in the middle of a write, every continuation said that the relay never kept the reply."""
        with sandbox.relay(self.upstream, self.kept, 30) as base:
            post(base, {"messages": QUESTION})
        whole = self.kept.read_text()
        self.kept.write_text(whole + whole[:len(whole) // 2])  # killed in the middle of the second answer
        other = [QUESTION[0], {"role": "user", "content": "### Question:\nq1"}]
        with sandbox.relay(self.upstream, self.kept, 30) as base:
            post(base, {"messages": other})
        rows = lane._jsonl(self.kept)
        self.assertEqual([row["sent_sha256"] for row in rows], [lcb.sent_digest(QUESTION), lcb.sent_digest(other)])
        self.assertEqual(self.kept.read_text().count("\n"), 2)

    def test_nothing_the_model_wrote_reaches_the_harness_in_any_field_of_an_answer(self):
        """A review found three more places than the message: logprobs, a legacy text field and a server's own copy of the reply."""
        secret = "print('the model wrote this')"
        answer = {"id": "chatcmpl-9", "object": "chat.completion", "created": 1700000000, "model": "org/model-q4.gguf", "system_fingerprint": secret, "__verbose": {"content": secret},
                  "timings": {"predicted_n": 7, "note": secret}, secret: 1,
                  "choices": [{"index": 0, "finish_reason": "length", "text": secret, "logprobs": {"content": [{"token": secret, "logprob": -0.1, "top_logprobs": [{"token": secret}]}]},
                               "message": {"role": "assistant", "content": secret, "reasoning_content": secret, "refusal": secret, "tool_calls": [{"function": {"arguments": secret}}]}}],
                  "usage": {"prompt_tokens": 9, "completion_tokens": 7, "total_tokens": 16, "note": secret, "completion_tokens_details": {"reasoning_tokens": 2, "text": secret}}}
        self.says = [(200, answer)]
        with sandbox.relay(self.upstream, self.kept, 30) as base:
            code, got = post(base, {"messages": QUESTION})
        self.assertEqual((code, got), (200, {"id": "chatcmpl-9", "object": "chat.completion", "created": 1700000000, "model": "org/model-q4.gguf", "choices": [
            {"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": sandbox.PLACEHOLDER}}], "usage": {"prompt_tokens": 9, "completion_tokens": 7, "total_tokens": 16}}))
        self.assertEqual(lane._jsonl(self.kept)[0]["response"], answer)  # the kept answer is whole
        # Names that are no short names, and counts that are no counts, are left out and never passed on.
        odd = {"id": secret, "model": ["m"], "created": "now", "choices": [{"finish_reason": secret, "message": {"content": "x"}}], "usage": {"prompt_tokens": "9", "completion_tokens": 7.5}}
        self.assertEqual(sandbox._stand_in(odd), {"id": "", "object": "chat.completion", "created": 0, "model": "", "choices": [
            {"index": 0, "finish_reason": None, "message": {"role": "assistant", "content": sandbox.PLACEHOLDER}}]})

    def test_the_placeholder_holds_no_code_for_the_harness_to_run(self):
        lines = sandbox.PLACEHOLDER.split("\n")
        fences = [number for number, line in enumerate(lines) if "```" in line]  # as the harness looks for code: between the last two fence lines
        self.assertEqual((len(fences), "\n".join(lines[fences[-2] + 1:fences[-1]])), (2, ""))

    def test_what_is_no_whole_chat_answer_is_never_kept_and_never_replaced_by_guessing(self):
        with sandbox.relay(self.upstream, self.kept, 30) as base:
            for body, words in ((dict(messages=QUESTION, stream=True), "whole chat requests only"), (b"{not json", "whole chat requests only"), ({"prompt": "x"}, "whole chat requests only")):
                with self.subTest(body=body):
                    code, got = post(base, body)
                    self.assertEqual(code, 400)
                    self.assertIn(words, got["error"]["message"])
            # Another way to ask the model would bring its text to the harness as it is. Only chat goes on.
            for path in ("/completions", "/responses", "/embeddings", "/chat/completions/x"):
                with self.subTest(path=path):
                    code, got = post(base, {"prompt": "x", "messages": QUESTION}, path)
                    self.assertEqual((code, got["error"]["message"]), (404, "the relay passes on chat completions only"))
            self.assertEqual(self.heard, [])  # the model server never saw them
            self.says = [(500, {"error": {"message": "busy"}})]
            self.assertEqual(post(base, {"messages": QUESTION}), (500, {"error": {"message": "busy"}}))
            for broken in ({"choices": []}, {"choices": [{"text": "x"}]}, {"object": "list"}, b"not json"):
                self.says = [(200, broken)]
                with self.subTest(broken=broken):
                    self.assertEqual(post(base, {"messages": QUESTION})[0], 502)
            self.assertEqual(lane._jsonl(self.kept), [])
        with sandbox.relay("http://127.0.0.1:%d/v1" % lane._free_port(), self.kept, 1) as base:
            code, got = post(base, {"messages": QUESTION})
            self.assertEqual(code, 502)
            self.assertIn("did not answer the relay", got["error"]["message"])

    def test_a_question_that_was_asked_again_has_the_newer_answer(self):
        second = json.loads(json.dumps(ANSWER))
        second["choices"][0]["message"]["content"] = "second"
        self.says = [(200, ANSWER), (200, second)]
        other = [QUESTION[0], {"role": "user", "content": "### Question:\nq1"}]
        with sandbox.relay(self.upstream, self.kept, 30) as base:
            for asked in (QUESTION, other, QUESTION):
                post(base, {"messages": asked})
        with self.kept.open("a") as handle:
            handle.write('{"sent_sha256": "cut off in the midd')
        answers = sandbox.kept_answers(self.kept)
        self.assertEqual({said: answer["response"]["choices"][0]["message"]["content"] for said, answer in answers.items()},
                         {lcb.sent_digest(QUESTION): "second", lcb.sent_digest(other): "second"})

    def test_the_kept_answer_of_a_question_is_the_one_whose_id_the_harness_recorded(self):
        """With several places on the server, the answer to a question that the harness gave up on can arrive after the answer to its second try."""
        def answer(name, text):
            made = json.loads(json.dumps(ANSWER))
            made["id"], made["choices"][0]["message"]["content"] = name, text
            return made
        other = [QUESTION[0], {"role": "user", "content": "### Question:\nq1"}]
        self.says = [(200, answer("try-2", "recorded")), (200, answer("try-1", "arrived late")), (200, answer("only", "the other question"))]
        with sandbox.relay(self.upstream, self.kept, 30) as base:
            self.assertEqual([post(base, {"messages": asked})[1]["id"] for asked in (QUESTION, QUESTION, other)], ["try-2", "try-1", "only"])  # the harness is told each id
        panel = {"benchmark": "live_code_bench", "sent_sha256": [lcb.sent_digest(QUESTION), lcb.sent_digest(other)]}
        log = self.work / "collect/predictions/m/live_code_bench_v6.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text("".join(json.dumps(row) + "\n" for row in ({"index": 0, "model_output": {"id": "try-2"}}, {"index": 1, "model_output": {"id": ""}}, {"index": 7, "model_output": {"id": "x"}})))
        recorded = sandbox.recorded_ids(self.work / "collect", "m", panel)
        self.assertEqual(recorded, {lcb.sent_digest(QUESTION): "try-2"})

        def texts(answers):
            return {said: row["response"]["choices"][0]["message"]["content"] for said, row in answers.items()}
        self.assertEqual(texts(sandbox.kept_answers(self.kept)), {lcb.sent_digest(QUESTION): "arrived late", lcb.sent_digest(other): "the other question"})
        self.assertEqual(texts(sandbox.kept_answers(self.kept, recorded)), {lcb.sent_digest(QUESTION): "recorded", lcb.sent_digest(other): "the other question"})
        # An id that the relay never kept is no answer at all: the run stops rather than grade another reply.
        self.assertEqual(texts(sandbox.kept_answers(self.kept, {lcb.sent_digest(QUESTION): "unknown"})), {lcb.sent_digest(other): "the other question"})


class ItemTests(unittest.TestCase):
    """A report of a sandbox run: the first pass's record of each reply, the kept reply itself, and the second pass's grade."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.private = Path(temporary.name)
        self.questions = [[QUESTION[0], {"role": "user", "content": "### Question:\nq%d" % number}] for number in range(3)]
        self.panel = {"panel_id": "p", "benchmark": "live_code_bench", "harness": "evalscope", "item_ids": ["a", "b", "c"],
                      "strata": ["atcoder/easy", "leetcode/hard", "atcoder/hard"], "contest_dates": ["2025-01-04T00:00:00", "2025-02-08T18:30:00", "2025-02-09T00:00:00"],
                      "sent_sha256": [lcb.sent_digest(asked) for asked in self.questions]}
        self.rows = [{"question_id": name} for name in self.panel["item_ids"]]
        self.replies = ["```python\nprint(1)\n```", "", "```python\nclass Solution"]
        self.thinking = ["", "I cannot.", ""]
        self.tokens, self.stops = [7, 3, 10], ["stop", "stop", "length"]

    def entry(self, index, reply, passed, thinking="", seconds=0.5, code="", ended=-4, tokens=None, stop=None):
        content = [{"type": "reasoning", "reasoning": thinking}, {"type": "text", "text": reply}] if thinking else reply
        stop = {"length": "max_tokens"}.get(stop or self.stops[index], stop or self.stops[index])
        return {"index": index, "messages": self.questions[index] + [{"role": "assistant", "content": content}], "metadata": {},
                "model_output": {"usage": {"input_tokens": 9, "output_tokens": tokens or self.tokens[index]}, "time": seconds, "choices": [{"message": {"content": content}, "stop_reason": stop}]},
                "sample_score": {"sample_metadata": None, "score": {"status": "success", "value": {"acc": passed}, "extracted_prediction": code,
                                                                    "metadata": {"final_metadata": [[json.dumps({"error_code": ended} if ended else {"execution time": 0.1})]]}}}}

    def save(self, folder, entries, reviews=True):
        for kind in ("predictions", "reviews") if reviews else ("predictions",):
            (self.private / folder / kind / "m").mkdir(parents=True, exist_ok=True)
            (self.private / folder / kind / "m/live_code_bench_v6.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries))

    def keep(self, indexes=(0, 1, 2), **changed):
        with (self.private / "replies.jsonl").open("a") as handle:
            for index in indexes:
                message = {"role": "assistant", "content": changed.get("content", self.replies[index]), **({"reasoning_content": self.thinking[index]} if self.thinking[index] else {})}
                answer = {"choices": [{"finish_reason": self.stops[index], "message": message}], "usage": {"prompt_tokens": 9, "completion_tokens": changed.get("tokens", self.tokens[index])}}
                handle.write(json.dumps({"sent_sha256": self.panel["sent_sha256"][index], "seconds": 0.4, "response": answer}) + "\n")

    def first_pass(self, indexes=(0, 1, 2)):
        self.save("collect", [self.entry(index, sandbox.PLACEHOLDER, 0.0) for index in indexes])

    def alone(self, place, entry, **changed):
        """The logs of one problem's own sandbox: its harness knew one problem, which it numbered 0."""
        self.save("harness/%03d" % place, [{**entry, "index": 0, **changed}])

    def second_pass(self, **changed):
        for place, entry in enumerate((self.entry(0, changed.get("reply", self.replies[0]), 1.0, seconds=0.001, code="print(1)", ended=None),
                                       self.entry(1, self.replies[1], 0.0, self.thinking[1], seconds=0.001), self.entry(2, self.replies[2], 0.0, seconds=0.001))):
            self.alone(place, entry)

    def items(self):
        return sandbox.items(self.private, "m", self.panel, self.rows, 10)

    def test_before_the_second_pass_a_run_knows_every_reply_and_no_grade(self):
        self.first_pass((0, 1))
        self.keep((0, 1))
        items = self.items()
        self.assertEqual([(item["status"], item["scores"]) for item in items], [("ungraded", None), ("ungraded", None), ("missing", None)])
        # What the model replied, not the placeholder: an empty answer with thinking, and a real one.
        self.assertEqual([(item["empty_answer"], item["reasoning_characters"], item["reply_sha256"]) for item in items[:2]],
                         [(False, 0, hashlib.sha256(self.replies[0].encode()).hexdigest()), (True, 9, hashlib.sha256(b"").hexdigest())])
        self.assertFalse({"code_found", "program_ended", "grader_failed"} & set(items[0]))  # the harness's notes on a placeholder say nothing
        self.assertEqual((items[0]["platform"], items[2]["platform"]), ("atcoder", "atcoder"))
        summary = lane.summarize(items, lane.METRICS["live_code_bench"])
        self.assertEqual((summary["scores"], summary["ungraded"], summary["empty_answers"], summary["items_with_reasoning"], summary["output_tokens"]), (None, 2, 1, 1, 10))

    def test_the_grades_are_the_second_passes_and_the_times_the_first_passes(self):
        self.first_pass()
        self.keep()
        self.second_pass()
        items = self.items()
        self.assertEqual([(item["item_id"], item["status"], item["scores"]["acc"], item["seconds"], item["hit_token_cap"], item["code_found"]) for item in items],
                         [("a", "graded", 1.0, 0.5, False, True), ("b", "graded", 0.0, 0.5, False, False), ("c", "graded", 0.0, 0.5, True, False)])
        self.assertEqual((items[1]["empty_answer"], items[1]["reasoning_characters"], items[2]["program_ended"]), (True, 9, "runtime_error"))
        self.assertEqual(lane.summarize(items, lane.METRICS["live_code_bench"])["scores"]["acc"]["passed"], 1)
        self.assertEqual([path.relative_to(self.private).as_posix() for path in sandbox.kept_logs(self.private, "m", self.panel)],
                         ["collect/predictions/m/live_code_bench_v6.jsonl", "collect/reviews/m/live_code_bench_v6.jsonl", "replies.jsonl",
                          *["harness/%03d/%s/m/live_code_bench_v6.jsonl" % (place, kind) for place in range(3) for kind in ("predictions", "reviews")]])
        self.assertEqual(lane._logged(self.private, "m", self.panel, self.rows, 10), items)

    def test_a_grade_counts_only_for_the_reply_that_was_kept(self):
        self.first_pass()
        with self.assertRaisesRegex(lane.HarnessError, "a reply to item a that the relay never kept"):
            self.items()
        self.keep(tokens=8)
        with self.assertRaisesRegex(lane.HarnessError, "kept reply to item a is not the one the harness recorded"):
            self.items()
        (self.private / "replies.jsonl").unlink()
        self.keep()
        self.second_pass(reply="```python\nprint(2)\n```")
        with self.assertRaisesRegex(lane.HarnessError, "grading pass did not see the kept reply to item a"):
            self.items()
        shutil.rmtree(str(self.private / "harness"))
        self.alone(0, self.entry(0, self.replies[0], 1.0, code="print(1)", ended=None))  # a pass that tested one program only
        self.assertEqual([item["status"] for item in self.items()], ["graded", "ungraded", "ungraded"])

    def test_a_problems_logs_count_for_that_problem_only(self):
        """Each problem is tested in a sandbox of its own, and its logs are taken from there. Whatever a program wrote into them, they say nothing about another problem."""
        self.first_pass()
        self.keep()
        self.second_pass()
        whole = self.items()
        # The sandbox of problem b leaves a log that speaks of problem a, with a pass: by its place, or by its question.
        passed = self.entry(0, self.replies[0], 1.0, code="print(1)", ended=None)
        self.alone(1, passed, index=1)
        with self.assertRaisesRegex(lane.HarnessError, "recorded items that were never scheduled"):
            self.items()
        self.alone(1, passed)
        with self.assertRaisesRegex(lane.HarnessError, "saved reply 0 does not belong to pinned item b"):
            self.items()
        # Or two rows where one belongs: its own, and one more.
        own = self.entry(1, self.replies[1], 0.0, self.thinking[1], seconds=0.001)
        self.save("harness/001", [{**own, "index": 0}, {**own, "index": 0, "sample_score": passed["sample_score"]}])
        self.assertEqual([item["status"] for item in self.items()], ["graded", "ungraded", "graded"])
        # A problem whose sandbox gave nothing that could be taken has no grade. By the lane's rule one such problem counts as not right. The report says which, and why.
        shutil.rmtree(str(self.private / "harness/001"))
        (self.private / "harness" / sandbox.PROBLEMS).write_text(json.dumps({"001": "program_left_a_process_running"}))
        items = self.items()
        self.assertEqual([(item["status"], item.get("sandbox_problem")) for item in items], [("graded", None), ("ungraded", "program_left_a_process_running"), ("graded", None)])
        self.assertEqual((items[0], items[2]), (whole[0], whole[2]))
        summary = lane.summarize(items, lane.METRICS["live_code_bench"])
        self.assertEqual((summary["scores"]["acc"]["passed"], summary["scores"]["acc"]["rate"], summary["not_graded_in_the_sandbox"]), (1, 1 / 3, {"program_left_a_process_running": 1}))
        lost = summary["without_a_grade"]
        self.assertEqual((lost["items"], lost["kinds"], lost["counted_as_not_right"], lost["scores_if_all_were_right"]["acc"]["passed"]), (1, {"program_left_a_process_running": 1}, True, 2))
        self.assertIn("1 whose program left a process running, so nothing was read from its sandbox", lane.caveats(summary)[0]["words"])
        # Two of three are more than the rule allows: no score.
        (self.private / "harness" / sandbox.PROBLEMS).write_text(json.dumps({"001": "program_left_a_process_running", "002": "grading_failed"}))
        shutil.rmtree(str(self.private / "harness/002"))
        summary = lane.summarize(self.items(), lane.METRICS["live_code_bench"])
        self.assertEqual((summary["scores"], summary["without_a_grade"]["kinds"], summary["without_a_grade"]["counted_as_not_right"]),
                         (None, {"grading_failed": 1, "program_left_a_process_running": 1}, False))
        self.assertNotIn("not_graded_in_the_sandbox", lane.summarize(whole, lane.METRICS["live_code_bench"]))


    def test_a_program_that_the_grader_could_not_test_has_no_grade_and_only_a_whole_pass_of_them_is_the_graders_failure(self):
        """The harness records it as a wrong answer. In a sandbox of its own that is one problem's matter, until no program at all could be tested."""
        self.first_pass()
        self.keep()
        self.second_pass()

        def untested(place, code="print(1)"):
            entry = self.entry(place, self.replies[place], 0.0, self.thinking[place], seconds=0.001, code=code)
            entry["sample_score"]["score"]["metadata"] = {"error": "could not start a process"}
            self.alone(place, entry)
        untested(2)
        items = self.items()
        self.assertEqual([(item["status"], item["scores"], item.get("sandbox_problem")) for item in items],
                         [("graded", {"acc": 1.0}, None), ("graded", {"acc": 0.0}, None), ("ungraded", None, lcb.UNTESTED)])
        summary = lane.summarize(items, lane.METRICS["live_code_bench"])
        self.assertEqual((lcb.run_problem(items), summary["scores"]["acc"]["passed"], summary["without_a_grade"]["kinds"]), (None, 1, {lcb.UNTESTED: 1}))
        for place in (0, 1):
            untested(place)
        self.assertEqual(lcb.run_problem(self.items()), "the_grader_could_not_test_a_program")

    def test_a_regrade_says_which_problem_its_sandbox_could_not_grade_this_time(self):
        self.first_pass()
        self.keep()
        self.second_pass()
        scratch, identity = self.private / "again", {"limits": {"output_tokens_per_item": 10}}

        def second(home, private, panel, label, request, target, watch):
            shutil.copytree(str(self.private / "harness"), str(target))
            shutil.rmtree(str(target / "001"))
            (target / sandbox.PROBLEMS).write_text(json.dumps({"001": "sandbox_folder_over_limit"}))
        with mock.patch.object(sandbox, "grade", side_effect=second), mock.patch.object(lane, "read_rows", return_value=self.rows), mock.patch.object(lane, "_asked", return_value={}):
            again = sandbox.regrade(self.private, self.private, scratch, self.panel, "m", identity)
        self.assertEqual(again, [{"acc": 1.0}, {lane.NOT_REGRADABLE: "sandbox_folder_over_limit"}, {"acc": 0.0}])

    def test_every_reason_that_a_sandbox_can_give_has_words(self):
        source = Path(sandbox.__file__).read_text(encoding="utf-8")
        named = set(re.findall(r'return None, "(\w+)"', source)) | set(re.findall(r'full.append\("(\w+)"\)', source)) | set(re.findall(r'return "(grading_left_\w+)"', source))
        self.assertEqual({*named, lcb.UNTESTED}, set(lcb.NOT_GRADED))


class PlaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()

    def test_each_system_uses_its_own_sandbox_and_linux_a_container_where_its_own_is_refused(self):
        with mock.patch.dict(os.environ, clear=False) as environment:
            environment.pop(sandbox.CHOICE, None)
            with mock.patch.object(sandbox.platform, "system", return_value="Darwin"):
                self.assertEqual(sandbox.kind(), "macos_sandbox_exec")
            with mock.patch.object(sandbox.platform, "system", return_value="Linux"):
                with mock.patch.object(sandbox.confine_linux, "available", return_value=(True, "full")), mock.patch.object(sandbox.confine_linux, "landlock_abi", return_value=(4, "")):
                    self.assertEqual(sandbox.kind(), "linux_confine")
                    self.assertEqual(sandbox.verified(self.work, self.work), {"sandbox": {
                        "kind": "linux_confine", "instances": "one_per_problem", "definition_sha256": sandbox.definition_sha256(),
                        "confine_sha256": lane._sha256_file(Path(sandbox.confine_linux.__file__))}})
                # Linux 5.13 to 5.18: the kernel moves nothing between folders for a confined process, and a run's identity says what is done instead.
                with mock.patch.object(sandbox.confine_linux, "available", return_value=(True, "full")), mock.patch.object(sandbox.confine_linux, "landlock_abi", return_value=(1, "")):
                    self.assertEqual(sandbox.kind(), "linux_confine")
                    self.assertEqual(sandbox.verified(self.work, self.work), {"sandbox": {
                        "kind": "linux_confine", "instances": "one_per_problem", "definition_sha256": sandbox.definition_sha256(),
                        "confine_sha256": lane._sha256_file(Path(sandbox.confine_linux.__file__)), "moves_between_folders": "copied_where_the_kernel_refuses"}})
                with mock.patch.object(sandbox.confine_linux, "available", return_value=(False, "AppArmor gives a user namespace no privileges")):
                    self.assertEqual(sandbox.kind(), "docker")
                    # Without a container either, the refusal says why and names the container. It never tells anyone to weaken the machine.
                    with self.assertRaises(lane.HarnessError) as refused:
                        sandbox.verified(self.work, self.work)
                    for words in ("prepare --harness evalscope --livecodebench", "needs Docker", "refused its own sandbox (AppArmor gives a user namespace no privileges)",
                                  "The container is the way on such a machine, or not to measure coding there"):
                        self.assertIn(words, str(refused.exception))
                    for words in ("sysctl", "sudo", "apparmor_restrict", "kernel."):
                        self.assertNotIn(words, str(refused.exception) + sandbox.OWN_WAY)
                    with mock.patch.object(sandbox, "_docker", side_effect=lane.HarnessError("no Docker")), self.assertRaises(lane.HarnessError) as refused:
                        (sandbox.folder(self.work) / "x").parent.mkdir(parents=True)
                        lane.write_json_atomic(str(sandbox.folder(self.work) / "ready.json"), {"image_id": "i"})
                        sandbox.verified(self.work, self.work)
                    self.assertNotIn("sysctl", str(refused.exception))
                    shutil.rmtree(str(sandbox.folder(self.work)))
                # Where the machine's own sandbox works, `prepare --livecodebench` builds nothing, and says so.
                with mock.patch.object(sandbox.confine_linux, "available", return_value=(True, "full")), mock.patch("builtins.print") as said, \
                        mock.patch.object(sandbox, "_docker") as docker:
                    self.assertIsNone(sandbox.prepare(self.work, self.work))
                    self.assertFalse(docker.called)
                    for words in ("nothing to build", "this machine's own sandbox works (linux_confine)", "INFERGRADE_LIVECODEBENCH_SANDBOX=docker"):
                        self.assertIn(words, said.call_args.args[0])
            environment[sandbox.CHOICE] = "docker"
            with mock.patch.object(sandbox.platform, "system", return_value="Darwin"):
                self.assertEqual(sandbox.kind(), "docker")
            environment[sandbox.CHOICE] = "none"
            with self.assertRaisesRegex(lane.HarnessError, "can only be docker"):
                sandbox.kind()

    def test_the_macos_rules_allow_one_folder_one_port_and_what_the_harness_is_made_of(self):
        rules = sandbox.profile(self.work / "w", 4567, [Path("/cache/harness"), Path("/opt/python")])
        wanted = ['(deny default)', '(deny mach-lookup)', '(deny user-preference-write)', '(deny job-creation)', '(deny lsopen)', '(deny process-info*)',
                  '(allow process-info* (target same-sandbox))', '(allow signal (target same-sandbox))',
                  '(allow file-read* (subpath "/cache/harness"))', '(allow file-read* (subpath "/opt/python"))', '(allow file-write* (subpath "%s"))' % (self.work / "w"),
                  '(allow network* (local ip "localhost:4567"))', '(allow network-outbound (remote ip "localhost:4567"))']
        places = [rules.index(line) for line in wanted]
        self.assertEqual(places, sorted(places))  # a later rule wins, so every exception comes after its rule
        self.assertNotIn("@", rules)
        # Nothing is allowed that is not named: no rule opens everything, the home folder is not named at all, and one folder and one port are.
        self.assertNotIn("(allow default)", rules)
        self.assertNotIn("(allow file-read*)", rules)
        self.assertNotIn(str(Path.home()), rules)
        self.assertEqual((rules.count("(allow file-write*"), rules.count("localhost:"), rules.count("(allow mach")), (1, 2, 0))
        for name in ('a"b', "a\\b", "a\nb"):
            with self.subTest(name), self.assertRaisesRegex(lane.HarnessError, "quotes or backslashes"):
                sandbox.profile(self.work / name, 1, [])

    def test_the_container_has_no_network_no_root_and_one_folder_to_write_in(self):
        scratch, work = self.work / "ig-lcb-x", self.work / "ig-lcb-x/work"
        work.mkdir(parents=True)
        with mock.patch.object(sandbox, "_docker", return_value="unix:///docker.sock"), mock.patch.dict(os.environ, {"DOCKER_HOST": ""}), \
                mock.patch.object(sandbox.os, "getuid", return_value=1001), mock.patch.object(sandbox.os, "getgid", return_value=1002):
            place = sandbox._confined("docker", Path("/home"), self.work, scratch, work)
        words = place["before"]
        self.assertEqual(words[:3] + [words[-1]], ["docker", "run", "--rm", sandbox.image()])
        for option, value in (("--network", "none"), ("--user", "1001:1002"), ("--cap-drop", "ALL"), ("--security-opt", "no-new-privileges"), ("--pids-limit", "512"),
                              ("--memory", str(4 * 2**30)), ("--memory-swap", str(4 * 2**30)), ("--cpus", "2"), ("--pull", "never"), ("--workdir", "/work/cwd")):
            self.assertEqual(words[words.index(option) + 1], value, option)
        self.assertIn("--read-only", words)
        self.assertEqual([words[n + 1] for n, word in enumerate(words) if word == "--volume"],
                         ["%s:/work" % work, "%s:/data:ro" % (scratch / "dataset"), "%s:/replies.json:ro" % (scratch / "replies.json")])
        self.assertEqual(words[words.index("--label") + 1], "infergrade.livecodebench=" + hashlib.sha256(str(self.work).encode()).hexdigest()[:16])
        self.assertNotIn("--privileged", words)
        self.assertEqual((place["home"], place["dataset"], place["work"], place["replies"], place["port"], place["env"]["DOCKER_HOST"]),
                         (Path("/opt/evalscope"), Path("/data"), Path("/work"), Path("/replies.json"), 8000, "unix:///docker.sock"))
        self.assertEqual(json.loads((scratch / "docker/config.json").read_text()), {})  # none of the user's registry logins
        # Root's Runner tests the programs as nobody, who must still reach the rows and the kept answers.
        (scratch / "dataset/v6").mkdir(parents=True, mode=0o700)
        for name in ("dataset/v6/rows.parquet", "replies.json"):
            (scratch / name).write_text("x")
            (scratch / name).chmod(0o600)
        (work / "home").mkdir(mode=0o700)
        with mock.patch.object(sandbox, "_docker", return_value="x"), mock.patch.object(sandbox.os, "getuid", return_value=0):
            self.assertEqual((lambda found: found[found.index("--user") + 1])(sandbox._confined("docker", Path("/home"), self.work, scratch, work)["before"]), "65534:65534")
        self.assertEqual([(scratch / name).stat().st_mode & 0o777 for name in ("dataset", "dataset/v6", "dataset/v6/rows.parquet", "replies.json", "work", "work/home")],
                         [0o755, 0o755, 0o644, 0o644, 0o777, 0o777])

    def test_linux_own_sandbox_gets_one_folder_to_write_in_and_what_the_harness_is_made_of(self):
        scratch, work, home = self.work / "ig-lcb-x", self.work / "ig-lcb-x/work", self.work / "harness"
        (home / "venv/bin").mkdir(parents=True)
        (self.work / "python/bin").mkdir(parents=True)
        (self.work / "python/bin/python3").write_text("")
        (home / "venv/bin/python").symlink_to(self.work / "python/bin/python3")
        work.mkdir(parents=True)
        place = sandbox._confined("linux_confine", home, self.work, scratch, work)
        words = place["before"]
        self.assertEqual(words[:5] + words[-1:], [str(self.work / "python/bin/python3"), "-I", os.path.abspath(sandbox.confine_linux.__file__), "--level", "full", "--"])
        self.assertEqual([words[n + 1] for n, word in enumerate(words) if word == "--write"], [str(work)])
        self.assertEqual([words[n + 1] for n, word in enumerate(words) if word == "--read"],
                         [str(home), str(home / "venv"), str(self.work / "python"), str(home / "venv/bin"), str(lane._resources() / "livecodebench"), str(scratch)])
        self.assertEqual((words[words.index("--max-processes") + 1], words[words.index("--tmpfs-mb") + 1]), ("512", "1024"))
        # A clean environment, a home folder in the scratch folder, and the sandbox's own short /tmp.
        self.assertEqual((place["env"]["HOME"], place["env"]["TMPDIR"], place["cwd"], place["home"], place["port"]), (str(work / "home"), "/tmp", work / "cwd", home, 8000))
        self.assertFalse({"SECRET_TOKEN", "HF_TOKEN", "SSH_AUTH_SOCK"} & set(place["env"]))

    def test_every_folder_on_the_way_to_the_harness_python_is_given_to_the_sandbox(self):
        """uv reaches its Pythons through a folder that is a link to the real one. A sandbox that was given only the real folder could not start the harness."""
        pythons, home = self.work / "share/uv/python", self.work / "harness"
        (pythons / "cpython-3.12.9-linux-x86_64-gnu/bin").mkdir(parents=True)
        (pythons / "cpython-3.12.9-linux-x86_64-gnu/bin/python3.12").write_text("")
        (pythons / "cpython-3.12-linux-x86_64-gnu").symlink_to("cpython-3.12.9-linux-x86_64-gnu")
        (self.work / "packages/install-x/venv/bin").mkdir(parents=True)
        home.mkdir()
        (home / "venv").symlink_to("../packages/install-x/venv")
        (home / "venv/bin/python").symlink_to(pythons / "cpython-3.12-linux-x86_64-gnu/bin/python3.12")
        (home / "venv/pyvenv.cfg").write_text("home = %s\nimplementation = CPython\nuv = 0.13.13\n" % (pythons / "cpython-3.12-linux-x86_64-gnu/bin"))
        real, venv = pythons / "cpython-3.12.9-linux-x86_64-gnu", self.work / "packages/install-x/venv"
        self.assertEqual(sandbox._real_folders(home / "venv/bin/python"), [home, venv / "bin", pythons, real / "bin/python3.12"])
        self.assertEqual(sandbox.interpreter_folders(home), [home, venv / "bin", pythons, real])
        scratch, work = self.work / "ig-lcb-x", self.work / "ig-lcb-x/work"
        work.mkdir(parents=True)
        words = sandbox._confined("linux_confine", home, self.work, scratch, work)["before"]
        given = [words[n + 1] for n, word in enumerate(words) if word == "--read"]
        self.assertEqual(given, [str(home), str(venv), str(real), str(venv / "bin"), str(pythons), str(lane._resources() / "livecodebench"), str(scratch)])
        # macOS's rules resolve a link by its name alone, so they name no folder for the links' sake.
        self.assertEqual(sandbox._readable(home, scratch), [home, venv, real, lane._resources() / "livecodebench", scratch])
        # A link that sits in the home folder is no reason to show the home folder to the programs. The trial before the first question then says so.
        with mock.patch.object(Path, "home", return_value=pythons):
            self.assertEqual(sandbox.interpreter_folders(home), [home, venv / "bin", real])
        self.assertEqual(words[0], str(real / "bin/python3.12"))
        with mock.patch.object(sandbox.confine_linux, "SYSTEM_FOLDERS", (*sandbox.confine_linux.SYSTEM_FOLDERS, self.work.parts[1])):  # as if all of it were under /usr
            words = sandbox._confined("linux_confine", home, self.work, scratch, work)["before"]
            self.assertEqual([words[n + 1] for n, word in enumerate(words) if word == "--read" and words[n + 1].startswith(str(self.work))], [])
        (self.work / "ring-a").symlink_to("ring-b")
        (self.work / "ring-b").symlink_to("ring-a")
        with self.assertRaisesRegex(lane.HarnessError, "ring of links"):
            sandbox._real_folders(self.work / "ring-a/python")

    def test_the_sandbox_is_tried_before_anything_is_asked(self):
        """A review's point: a sandbox that cannot run the harness was found out after the model had answered every question."""
        panel = lane.load_panel("livecodebench-v6-30-v1")
        asked = {"request_version": lane.REQUEST_VERSION, "panel": panel["panel_id"], "protocol": "paired_v1", "model": {"label": "m"}, "model_code": "runs_in_a_sandbox",
                 "server": {"mode": "attach", "url": "http://127.0.0.1:%d/v1" % lane._free_port(), "model_name": "m"},
                 "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 600000, "wall_seconds": 3600, "request_timeout_seconds": 600}}
        out = self.work / "out"
        with mock.patch.object(lane, "_verified", return_value={}), mock.patch.object(lane, "read_rows", return_value=[{"question_id": name} for name in panel["item_ids"]]), \
                mock.patch.object(lane, "readiness_problem", return_value=None), mock.patch.object(lane, "competing_benchmark", return_value=False), \
                mock.patch.object(sandbox, "ready", side_effect=lane.HarnessError("the sandbox does not let the harness run programs")) as tried, \
                mock.patch.object(lane, "_wait_ready") as waited, mock.patch.object(lane, "leashed") as started, mock.patch.object(sandbox, "relay") as heard:
            with self.assertRaisesRegex(lane.HarnessError, "does not let the harness run programs"):
                lane.run(asked, out, self.work / "cache")
            self.assertEqual((tried.call_count, tried.call_args.args[1], waited.called, started.called, heard.called), (1, out / "private", False, False, False))
            self.assertFalse((out / "run.json").exists())

    def place(self, kind="linux_confine", copies=False):
        """How a pass would start something, without any sandbox: the words that `_try` builds on."""
        home = self.work / "harness"
        return {"kind": kind, "before": ["confine", "--"], "env": {}, "cwd": self.work, "home": home, "work": self.work / "w", "replies": self.work / "replies.json",
                "launcher": Path("/launcher.py"), "port": 8000, "copies": copies}

    def test_the_trial_saves_settings_exactly_as_the_harness_does_and_a_refusal_says_what_to_do(self):
        """The first run on Ubuntu 22.04's own kernel asked every LiveCodeBench question and then graded nothing: the harness moves its settings
        from a folder into the one above, and Landlock version 1 refuses that. The trial tried nothing of the kind."""
        python, started, configs = str(self.work / "harness/venv/bin/python"), [], str(self.work / "w/harness/configs")
        refusal = "OSError: [Errno 18] Invalid cross-device link: '/w/harness/configs/.task-config-x/task_config.yaml' -> '/w/harness/configs/task_config.yaml'"

        def run(words, **_named):
            started.append(words)
            return subprocess.CompletedProcess(words, int(len(started) == 2), "", "Traceback ...\n" + refusal if len(started) == 2 else "")
        with mock.patch.object(sandbox.subprocess, "run", side_effect=run), mock.patch.object(sandbox.confine_linux, "landlock_abi", return_value=(1, "")), \
                self.assertRaises(lane.HarnessError) as refused:
            sandbox._try(self.place())
        said = str(refused.exception)
        for words in ("does not let the harness save its settings the way it does before it tests a program", refusal, "This kernel reports Landlock version 1",
                      "The container is the way on such a machine", "prepare --harness evalscope --livecodebench", "INFERGRADE_LIVECODEBENCH_SANDBOX=docker"):
            self.assertIn(words, said)
        for words in ("sysctl", "sudo", "apparmor_restrict", "kernel."):  # never an instruction to change the machine
            self.assertNotIn(words, said)
        # First the benchmark's way of starting a program, as before. Then the settings, started as a pass starts the harness: in the sandbox, by the
        # launcher, and in the folder where the harness of that pass will save its own.
        self.assertEqual(started[0], ["confine", "--", python, "-I", "-c", sandbox._CANARY])
        self.assertEqual(started[1], ["confine", "--", python, "-I", "/launcher.py", str(self.work / "replies.json"), "8000", "--", python, "-I", "-c", sandbox._MOVE_TRIED, configs, "moved"])
        # Where the settings are copied, the trial saves its own by the same lines that the harness will be started by, and checks their limits too.
        del started[:]
        with mock.patch.object(sandbox.subprocess, "run", side_effect=lambda words, **_named: started.append(words) or subprocess.CompletedProcess(words, 0, "", "")):
            sandbox._try(self.place(copies=True))
        self.assertEqual(started[1][-4:], ["-c", sandbox._COPIES_INSTEAD + sandbox._MOVE_TRIED, configs, "copied"])
        self.assertEqual(sandbox._settings_folder(self.place()), self.work / "w/harness/configs")
        # Another sandbox that refuses it is told the same, without words about Linux.
        with mock.patch.object(sandbox.subprocess, "run", side_effect=[subprocess.CompletedProcess([], 0, "", ""), subprocess.CompletedProcess([], 1, "", "PermissionError")]), \
                self.assertRaises(lane.HarnessError) as refused:
            sandbox._try(self.place("macos_sandbox_exec"))
        self.assertIn("save its settings the way it does", str(refused.exception))
        self.assertNotIn("Landlock", str(refused.exception))
        # A sandbox in which nothing starts is refused as before, and the settings are not tried in it.
        del started[:]
        with mock.patch.object(sandbox.subprocess, "run", side_effect=lambda words, **_named: started.append(words) or subprocess.CompletedProcess(words, 1, "", "no")), \
                self.assertRaisesRegex(lane.HarnessError, "does not let the harness run programs"):
            sandbox._try(self.place())
        self.assertEqual(len(started), 1)

    def trial(self, lines, word):
        """The trial's own program on the open machine, in a pass's layout. (how it ended, what it said, what it left in the folder that a pass may write in)."""
        work = self.work / "w"
        work.mkdir(exist_ok=True)
        done = subprocess.run([sys.executable, "-I", "-c", lines, str(work / "harness/configs"), word], capture_output=True, text=True, timeout=60)
        return done.returncode, done.stderr.strip().splitlines()[-1:] if done.returncode else done.stderr, sorted(os.listdir(work))

    def test_the_trials_own_program_passes_where_all_is_well_and_leaves_nothing(self):
        # A kernel that moves files, without our lines and with them.
        for lines in (sandbox._MOVE_TRIED, sandbox._COPIES_INSTEAD + sandbox._MOVE_TRIED):
            self.assertEqual(self.trial(lines, "moved"), (0, "", []))
        # A kernel that moves nothing between folders (played by the test), with our lines: the settings are copied, and both limits of the copying hold.
        code, said, left = self.trial(OLD_KERNEL + sandbox._COPIES_INSTEAD + sandbox._MOVE_TRIED, "copied")
        self.assertEqual((code, left), (0, []), said)
        self.assertEqual(len(re.findall(r"(?m)^infergrade: the kernel refused to move the harness's settings \S+ into their folder \(EXDEV\), so they were copied there and the original removed$", said)), 1)

    def test_the_trials_own_program_fails_where_the_settings_cannot_be_saved_or_the_copying_does_more_than_that(self):
        # That kernel without our lines, which is what Runner 0.4.4 had.
        code, said, left = self.trial(OLD_KERNEL + sandbox._MOVE_TRIED, "moved")
        self.assertEqual((code, left), (1, []))
        self.assertIn("OSError: [Errno %d]" % errno.EXDEV, said[0])
        # Lines that copy whatever the kernel will not move: the first control finds them.
        self.assertEqual(self.trial(OLD_KERNEL + WIDE + sandbox._MOVE_TRIED, "copied"), (1, ["a move that is not of the harness's settings was not refused as the kernel refuses it"], []))
        # Lines that copy only the settings, but onto the settings that are there: the second control finds what a copy that fails halfway leaves.
        self.assertEqual(self.trial(OLD_KERNEL + ONTO_THE_TARGET + sandbox._MOVE_TRIED, "copied"), (1, ["a copy of the settings that failed halfway did not leave both files as they were"], []))

    def test_a_run_keeps_what_linux_own_sandbox_was_at_each_attempt(self):
        """The Landlock version that the kernel reported, and whether files were moved by the kernel or copied. Other sandboxes have nothing to say, and their runs keep their exact fields."""
        panel = lane.load_panel("livecodebench-v6-30-v1")
        asked = {"request_version": lane.REQUEST_VERSION, "panel": panel["panel_id"], "protocol": "paired_v1", "model": {"label": "m"}, "model_code": "runs_in_a_sandbox",
                 "server": {"mode": "attach", "url": "http://127.0.0.1:%d/v1" % lane._free_port(), "model_name": "m"},
                 "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 600000, "wall_seconds": 3600, "request_timeout_seconds": 600}}
        noted = {"kind": "linux_confine", "landlock_abi": 1, "moves_between_folders": "copied_where_the_kernel_refuses"}

        class Stop(Exception):
            pass
        for name, found in (("linux", noted), ("other", None)):
            out = self.work / name
            with mock.patch.object(lane, "_verified", return_value={}), mock.patch.object(lane, "read_rows", return_value=[{"question_id": item} for item in panel["item_ids"]]), \
                    mock.patch.object(lane, "readiness_problem", return_value=None), mock.patch.object(lane, "competing_benchmark", return_value=False), \
                    mock.patch.object(lane, "_write_dataset"), mock.patch.object(sandbox, "ready", return_value=found), mock.patch.object(sandbox, "relay", side_effect=Stop), \
                    mock.patch.object(lane, "observe_server", side_effect=Stop), mock.patch.object(lane, "_wait_ready", side_effect=Stop):
                with self.assertRaises(Stop):
                    lane.run(asked, out, self.work / "cache")
            (attempt,) = lane._load(out / "run.json")["attempts"]
            self.assertEqual(attempt.get("sandbox"), found)
            self.assertEqual("sandbox" in attempt, found is not None)
        # What `ready` gives back, from the kernel's own word. Nothing is started here.
        for abi, moves in ((1, "copied_where_the_kernel_refuses"), (2, "moved_by_the_kernel"), (8, "moved_by_the_kernel")):
            with mock.patch.object(sandbox, "kind", return_value="linux_confine"), mock.patch.object(sandbox, "_try") as tried, \
                    mock.patch.object(sandbox.confine_linux, "landlock_abi", return_value=(abi, "")):
                (self.work / ("private%d" % abi)).mkdir()
                (self.work / "harness/venv/bin").mkdir(parents=True, exist_ok=True)
                if not (self.work / "harness/venv/bin/python").exists():
                    (self.work / "harness/venv/bin/python").symlink_to(sys.executable)
                self.assertEqual(sandbox.ready(self.work / "harness", self.work / ("private%d" % abi)), {"kind": "linux_confine", "landlock_abi": abi, "moves_between_folders": moves})
                self.assertEqual(tried.call_args.args[0]["copies"], abi == 1)
                self.assertEqual(os.listdir(self.work / ("private%d" % abi)), [])

    def test_a_grading_pass_is_seen_as_a_running_benchmark_however_its_harness_is_started(self):
        """Where files are copied, the harness is started by `python -c`, which names no module. Its launcher is beside it all the time."""
        launcher = "/usr/bin/python3 -I /opt/runner/runtime/public_harness/livecodebench/replay_and_grade.py /p/replies.json 8000 -- /h/venv/bin/python -I -c import errno"
        for arguments in ("ARGS\n/h/venv/bin/python -I -m evalscope.cli.cli eval --model m\n", "ARGS\n%s\n" % launcher):
            with mock.patch.object(lane, "_output", side_effect=["COMM\npython3\n", arguments]):
                self.assertTrue(lane.competing_benchmark())
        with mock.patch.object(lane, "_output", side_effect=["COMM\npython3\n", "ARGS\n/h/venv/bin/python -I -c import errno, os\n"]):
            self.assertFalse(lane.competing_benchmark())

    def test_a_machine_without_a_sandbox_is_refused(self):
        with mock.patch.object(sandbox, "kind", return_value="macos_sandbox_exec"), mock.patch.object(sandbox, "SANDBOX_EXEC", str(self.work / "missing")), \
                self.assertRaisesRegex(lane.HarnessError, "which this Mac does not have"):
            sandbox.verified(self.work, self.work)
        with mock.patch.object(sandbox, "kind", return_value="docker"):
            with self.assertRaisesRegex(lane.HarnessError, "is not prepared; run `infergrade public-benchmark prepare --harness evalscope --livecodebench`. That needs Docker"):
                sandbox.verified(self.work, self.work)
            sandbox.folder(self.work).mkdir()
            lane.write_json_atomic(str(sandbox.folder(self.work) / "ready.json"), {"image_id": "sha256:a", "architecture": "amd64", "contents_sha256": "c"})
            with mock.patch.object(sandbox.subprocess, "run", side_effect=FileNotFoundError), self.assertRaisesRegex(lane.HarnessError, "start Docker or run"):
                sandbox.verified(self.work, self.work)
            with mock.patch.object(sandbox, "_docker", return_value="sha256:b"), self.assertRaisesRegex(lane.HarnessError, "was replaced"):
                sandbox.verified(self.work, self.work)
            with mock.patch.object(sandbox, "_docker", side_effect=["sha256:a", json.dumps({"NCPU": 8, "MemTotal": 2 * 2**30})]), self.assertRaisesRegex(lane.HarnessError, "needs 2 processors and 4 GB"):
                sandbox.verified(self.work, self.work)
            with mock.patch.object(sandbox, "_docker", side_effect=["sha256:a", json.dumps({"NCPU": 8, "MemTotal": 8 * 2**30})]):
                self.assertEqual(sandbox.verified(self.work, self.work), {"sandbox": {"kind": "docker", "instances": "one_per_problem", "definition_sha256": sandbox.definition_sha256(), "contents_sha256": "c", "architecture": "amd64"}})

    def test_the_sandbox_is_part_of_what_a_run_is(self):
        panel, spec = lane.load_panel("livecodebench-v6-30-v1"), {"name": "evalscope"}
        asked = {"model_code": "runs_in_a_sandbox"}
        with mock.patch.object(lane, "verify_prepared", return_value={"name": "evalscope"}), mock.patch.object(sandbox, "verified", return_value={"sandbox": {"kind": "x"}}) as checked:
            self.assertEqual(lane._verified(self.work, spec, panel, self.work, asked), {"name": "evalscope", "sandbox": {"kind": "x"}})
            self.assertEqual(lane._verified(self.work, spec, panel, self.work), {"name": "evalscope", "sandbox": {"kind": "x"}})  # whoever asks, and whatever they say
            self.assertEqual(lane._verified(self.work, spec, lane.load_panel("ifbench-30-v1"), self.work, {}), {"name": "evalscope"})
            self.assertEqual(checked.call_count, 2)
        with mock.patch.object(sandbox, "kind", return_value="macos_sandbox_exec"), mock.patch.object(sandbox, "SANDBOX_EXEC", sys.executable):  # any program: a Linux machine has not the Mac's
            found = sandbox.verified(self.work, self.work)["sandbox"]
        self.assertEqual((found["kind"], found["profile_sha256"]), ("macos_sandbox_exec", lane._sha256_file(lane._resources() / "livecodebench/macos.sb")))
        # A changed profile, recipe or launcher is another sandbox, and so is another lock.
        with mock.patch.object(lane, "_sha256_file", return_value="changed"):
            self.assertNotEqual(sandbox.definition_sha256(), found["definition_sha256"])
        request = {"request_version": lane.REQUEST_VERSION, "panel": panel["panel_id"], "protocol": "paired_v1", "model": {"label": "m"},
                   "server": {"mode": "attach", "url": "http://127.0.0.1:8000/v1", "model_name": "m"},
                   "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 600000, "wall_seconds": 3600, "request_timeout_seconds": 600}}
        def code():
            return lane._identity(lane.validate_request(dict(request, model_code="runs_in_a_sandbox")), panel, {}, None)["runner"]["lane_sha256"]
        before = code()
        with mock.patch.object(sandbox, "__file__", lcb.__file__):
            self.assertNotEqual(code(), before)  # the sandbox's own code is part of the run

    def test_managed_vllm_does_not_take_these_panels_yet(self):
        from infergrade import public_harness_vllm
        asked = {"protocol": "paired_v1", "server": {"mode": "managed_vllm"}, "limits": {"output_tokens_per_item": 2048}}
        self.assertIn("does not run LiveCodeBench yet", public_harness_vllm.request_problem(dict(asked, model_code="runs_in_a_sandbox"), lane.load_panel("livecodebench-v6-30-v1")))

    def test_only_the_two_logs_come_out_of_a_passs_folder_and_never_through_a_link(self):
        """The copy runs outside the sandbox, on a folder the programs could write in. A review made it follow links to a private file and to /dev/zero."""
        source, private = self.work / "work/harness", self.work / "private-file"
        private.write_text("PRIVATE")
        names = ["predictions/m/live_code_bench_v6.jsonl", "reviews/m/live_code_bench_v6.jsonl"]

        def fresh(**other):
            shutil.rmtree(str(self.work / "work"), ignore_errors=True)
            shutil.rmtree(str(self.work / "taken"), ignore_errors=True)
            for name in names:
                (source / name).parent.mkdir(parents=True)
                (source / name).write_text(other.get(name, '{"index": 0}\n'))
            return sandbox.take(source, self.work / "taken", "m", 1000)

        with mock.patch("builtins.print"):
            self.assertIsNone(fresh())
            self.assertEqual(sorted(path.relative_to(self.work / "taken").as_posix() for path in (self.work / "taken").rglob("*.jsonl")), names)
            # Whatever else the pass left is not taken: other files, other folders, links.
            (source / "configs").mkdir()
            (source / "configs/task_config.yaml").write_text("x")
            (source / "reviews/m/other.jsonl").symlink_to(private)
            self.assertIsNone(sandbox.take(source, self.work / "taken2", "m", 1000))
            self.assertEqual(len(list((self.work / "taken2").rglob("*.*"))), 2)

            def swapped(path, make):
                fresh()
                victim = source / path
                shutil.rmtree(str(victim)) if victim.is_dir() and not victim.is_symlink() else victim.unlink()
                make(victim)
                found = sandbox.take(source, self.work / "taken", "m", 1000)
                return found, "PRIVATE" in "".join(path.read_text() for path in (self.work / "taken").rglob("*") if path.is_file())

            elsewhere = self.work / "elsewhere"
            (elsewhere / "m").mkdir(parents=True)
            (elsewhere / "m/live_code_bench_v6.jsonl").write_text("PRIVATE")
            for label, path, make in (
                    ("the file is a link to a private file", names[1], lambda victim: victim.symlink_to(private)),
                    ("the file is a link to an endless device", names[0], lambda victim: victim.symlink_to("/dev/zero")),
                    ("the file is a second name of a private file", names[1], lambda victim: os.link(str(private), str(victim))),
                    ("its folder is a link", "reviews/m", lambda victim: victim.symlink_to(elsewhere / "m")),
                    ("the kind's folder is a link", "reviews", lambda victim: victim.symlink_to(elsewhere)),
                    ("the file is a folder", names[0], lambda victim: victim.mkdir()),
                    ("the file is a pipe that blocks a reader", names[0], lambda victim: os.mkfifo(str(victim))),
                    ("the file is too large", names[0], lambda victim: victim.write_text("x" * 1001)),
                    ("the file is not there", names[1], lambda victim: None)):
                with self.subTest(label):
                    self.assertEqual(swapped(path, make), ("grading_left_no_plain_logs", False))
            # The pass's folder itself can be swapped for a link as well.
            fresh()
            shutil.rmtree(str(source))
            (self.work / "real").mkdir()
            source.symlink_to(self.work / "real")
            self.assertEqual(sandbox.take(source, self.work / "taken", "m", 1000), "grading_left_no_plain_logs")

    def test_each_problems_row_is_written_alone_and_the_whole_panel_is_checked_against_its_pin(self):
        panel = {"benchmark": "live_code_bench", "item_ids": ["a", "b", "c"], "rows_sha256": "f" * 64, "dataset": {"file": "v6/test-00000-of-00001.parquet", "rows": 175}}
        folders = {0: self.work / "000", 2: self.work / "002"}
        for folder in folders.values():
            (folder / "dataset").mkdir(parents=True)
        for said, refused in (("175 " + "f" * 64, None), ("175 " + "e" * 64, "rows differ from the pinned rows"), ("174 " + "f" * 64, "rows differ from the pinned rows"), ("", "could not be read")):
            with self.subTest(said=said), mock.patch.object(sandbox.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=said)) as ran:
                if refused:
                    with self.assertRaisesRegex(lane.HarnessError, refused):
                        sandbox._write_parts(self.work, panel, folders)
                else:
                    sandbox._write_parts(self.work, panel, folders)
                command = ran.call_args.args[0]
                self.assertEqual((command[:4], command[5:7]), ([str(self.work / "venv/bin/python"), "-I", "-c", lcb.PARTS], ["question_id", json.dumps(["a", "b", "c"])]))
                self.assertEqual(json.loads(command[7]), {"0": str(self.work / "000/dataset/v6/test-00000-of-00001.parquet"), "2": str(self.work / "002/dataset/v6/test-00000-of-00001.parquet")})
        self.assertEqual((self.work / "000/dataset/README.md").read_text(), lcb.card())
        compile(lcb.PARTS, "PARTS", "exec")

    def test_only_what_a_grading_pass_left_behind_is_removed(self):
        private = self.work / "private"
        private.mkdir()
        ours, theirs = private / "ig-lcb-abc", self.work / "precious"
        for place in (ours, theirs):
            place.mkdir()
            lane.write_json_atomic(str(private / sandbox.PLACE), {"scratch": str(place)})
            self.assertEqual(sandbox.clean(private, "macos_sandbox_exec"), [])
            self.assertFalse((private / sandbox.PLACE).exists())
        self.assertEqual((ours.exists(), theirs.exists()), (False, True))
        self.assertEqual(sandbox.clean(private, "macos_sandbox_exec"), [])  # nothing to do
        # A program can lock what it wrote. The lock is ours to open, and the folder goes.
        (ours / "work/deep").mkdir(parents=True)
        (ours / "work/deep/file").write_text("x")
        (ours / "work/deep").chmod(0)
        (ours / "work").chmod(0o500)
        lane.write_json_atomic(str(private / sandbox.PLACE), {"scratch": [str(ours)]})
        self.assertEqual((sandbox.clean(private, "macos_sandbox_exec"), ours.exists()), ([], False))
        # A folder that will not go is not forgotten: it stays on record beside the next pass's folder, and goes when it can.
        ours.mkdir()
        lane.write_json_atomic(str(private / sandbox.PLACE), {"scratch": [str(ours)]})
        with mock.patch.object(sandbox, "_remove"), mock.patch("builtins.print") as said:
            self.assertEqual(sandbox.clean(private, "macos_sandbox_exec"), [str(ours)])
            self.assertIn(str(ours), said.call_args.args[0])
            self.assertEqual(lane._load(private / sandbox.PLACE), {"scratch": [str(ours)]})
            scratch = sandbox._pass_folder("linux_confine", private)
            self.assertEqual(lane._load(private / sandbox.PLACE), {"scratch": [str(ours), str(scratch)]})
        self.assertEqual((sandbox.clean(private, "macos_sandbox_exec"), ours.exists(), scratch.exists(), (private / sandbox.PLACE).exists()), ([], False, False, False))
        with mock.patch.object(sandbox, "_docker", side_effect=["c1 c2", ""]) as docker:
            sandbox.clean(private, "docker")
        self.assertEqual(docker.call_args_list[0].args[:4], ("ps", "-aq", "--filter", "label=infergrade.livecodebench=" + hashlib.sha256(str(private).encode()).hexdigest()[:16]))
        self.assertEqual(docker.call_args_list[1].args, ("rm", "-f", "-v", "c1", "c2"))

    def test_a_folder_that_the_programs_fill_ends_the_pass(self):
        """No sandbox here gives the writable folder a size of its own, so the lane looks at it while the pass runs."""
        work = self.work / "work"
        (work / "a/b").mkdir(parents=True)
        (work / "a/b/big").write_bytes(b"x" * 300_000)
        (work / "a/link").symlink_to("/usr")  # never followed
        (work / "a/sparse").write_bytes(b"")
        os.truncate(str(work / "a/sparse"), 10**9)  # a hole takes no room
        self.assertIsNone(sandbox.folder_problem(work, 10**6, 100))
        self.assertEqual(sandbox.folder_problem(work, 200_000, 100), "sandbox_folder_over_limit")
        self.assertEqual(sandbox.folder_problem(work, 10**6, 4), "sandbox_folder_over_limit")
        self.assertIsNone(sandbox.folder_problem(self.work / "gone"))


@unittest.skipUnless(sys.platform == "darwin" and os.access(sandbox.SANDBOX_EXEC, os.X_OK), "needs macOS's own sandbox")
class MacosRulesTests(unittest.TestCase):
    """What a program can do under the rules of one pass, tried with the system's own tools. No harness, and nothing a model wrote."""

    def setUp(self):
        self.scratch = Path(tempfile.mkdtemp(prefix="ig-lcb-test-", dir="/private/tmp")).resolve()
        self.addCleanup(shutil.rmtree, str(self.scratch), True)
        self.work, self.port = self.scratch / "work", lane._free_port()
        self.work.mkdir()
        (self.scratch / "note.txt").write_text("part of the pass")
        python = Path(os.path.realpath(sys.executable))
        (self.scratch / "rules.sb").write_text(sandbox.profile(self.work, self.port, [python.parents[1], self.scratch]))

    def inside(self, *words, timeout=120):
        return subprocess.run([sandbox.SANDBOX_EXEC, "-f", str(self.scratch / "rules.sb"), *words], cwd=str(self.work), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=timeout, env={"PATH": "/usr/bin:/bin", "HOME": str(self.work), "TMPDIR": str(self.work)})

    def python(self, code):
        return self.inside(sys.executable, "-I", "-c", code)

    def test_the_runners_way_of_starting_a_process_works(self):
        done = self.python(sandbox._CANARY)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])

    def test_one_folder_to_write_in_and_nothing_of_the_owner_to_read(self):
        outside = Path(tempfile.mkdtemp())  # the user's own temporary folder, like any private file outside the home folder
        self.addCleanup(shutil.rmtree, str(outside), True)
        (outside / "private.txt").write_text("private")
        tried = {"in the folder": "open('ok.txt', 'w').write('x')", "beside the folder": "open(%r, 'w').write('x')" % str(self.scratch / "beside.txt"),
                 "in /private/tmp": "open('/private/tmp/ig-lcb-test-outside-%d', 'w').write('x')" % os.getpid(), "in the home folder": "open(%r, 'w').write('x')" % str(Path.home() / "ig-lcb-test-outside"),
                 "read the pass's own file": "open(%r).read()" % str(self.scratch / "note.txt"), "read a system file": "open('/usr/share/dict/words').read(10)",
                 "read a private file": "open(%r).read()" % str(outside / "private.txt"), "list the home folder": "__import__('os').listdir(%r)" % str(Path.home()),
                 "list other volumes": "__import__('os').listdir('/Volumes')", "list temporary files": "__import__('os').listdir('/private/tmp')"}
        code = "import json\nfound = {}\nfor name, action in %r.items():\n    try:\n        exec(action); found[name] = 'ok'\n    except OSError as error:\n        found[name] = type(error).__name__\nprint(json.dumps(found))" % tried
        done = self.python(code)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        self.assertEqual(json.loads(done.stdout), {"in the folder": "ok", "beside the folder": "PermissionError", "in /private/tmp": "PermissionError", "in the home folder": "PermissionError",
                                                   "read the pass's own file": "ok", "read a system file": "ok", "read a private file": "PermissionError",
                                                   "list the home folder": "PermissionError", "list other volumes": "PermissionError", "list temporary files": "PermissionError"})
        self.assertFalse(any(path.exists() for path in (self.scratch / "beside.txt", Path("/private/tmp/ig-lcb-test-outside-%d" % os.getpid()), Path.home() / "ig-lcb-test-outside")))

    def test_no_network_but_the_one_loopback_port_and_no_signal_to_a_program_outside(self):
        with socket.create_server(("127.0.0.1", 0)) as listener:
            code = ("import json, os, socket\nfound = {}\n"
                    "def tried(name, action):\n    try:\n        action(); found[name] = 'ok'\n    except OSError as error:\n        found[name] = type(error).__name__\n"
                    "tried('another port', lambda: socket.create_connection(('127.0.0.1', %d), 3))\n"
                    "tried('listen elsewhere', lambda: socket.create_server(('127.0.0.1', 0)))\n"
                    "def own():\n    with socket.create_server(('127.0.0.1', %d)):\n        socket.create_connection(('127.0.0.1', %d), 3).close()\n"
                    "tried('its own port', own)\n"
                    "tried('signal outside', lambda: os.kill(%d, 0))\nprint(json.dumps(found))" % (listener.getsockname()[1], self.port, self.port, os.getpid()))
            done = self.python(code)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        self.assertEqual(json.loads(done.stdout), {"another port": "PermissionError", "listen elsewhere": "PermissionError", "its own port": "ok", "signal outside": "PermissionError"})

    def test_the_systems_services_do_nothing_for_a_program(self):
        """With rules that allow everything not named, the preferences service wrote and read outside the folder on a program's behalf."""
        domain, label, marker = "infergrade.livecodebench.test%d" % os.getpid(), "infergrade.livecodebench.test%d" % os.getpid(), self.scratch / "a-job-ran"
        written = Path.home() / "Library/Preferences" / (domain + ".plist")

        def forget():
            subprocess.run(["/usr/bin/defaults", "delete", domain], capture_output=True)
            subprocess.run(["/bin/launchctl", "remove", label], capture_output=True)
            if written.exists():
                written.unlink()
        self.addCleanup(forget)
        self.inside("/usr/bin/defaults", "write", domain, "key", "value")
        self.assertFalse(written.exists(), "the preferences service wrote for the program")
        self.assertEqual(subprocess.run(["/usr/bin/defaults", "read", domain], capture_output=True).returncode, 1)
        self.assertEqual(self.inside("/usr/bin/defaults", "read", "com.apple.finder").stdout, "")
        self.assertEqual(self.inside("/bin/launchctl", "print", "gui/%d" % os.getuid()).stdout, "")
        self.inside("/bin/launchctl", "submit", "-l", label, "--", "/usr/bin/touch", str(marker))
        time.sleep(1.5)
        self.assertNotIn(label, subprocess.run(["/bin/launchctl", "list"], capture_output=True, text=True).stdout)
        self.assertFalse(marker.exists(), "launchd ran a job for the program")
        self.assertNotIn("keychain", self.inside("/usr/bin/security", "list-keychains").stdout)
        if not subprocess.run(["/usr/bin/pgrep", "-x", "Calculator"], capture_output=True, text=True).stdout.split():  # never touch one the owner has open
            self.inside("/usr/bin/open", "-g", "-j", "-a", "Calculator")
            time.sleep(1.5)
            started = subprocess.run(["/usr/bin/pgrep", "-x", "Calculator"], capture_output=True, text=True).stdout.split()
            for pid in started:
                os.kill(int(pid), 15)
            self.assertEqual(started, [], "an application was opened for the program")


    def test_a_process_under_one_problems_rules_cannot_touch_another_problems_sandbox(self):
        """Each problem has rules of its own. What one program leaves running is outside every other problem's sandbox."""
        other = Path(tempfile.mkdtemp(prefix="ig-lcb-test-", dir="/private/tmp")).resolve()
        self.addCleanup(shutil.rmtree, str(other), True)
        (other / "work").mkdir()
        (other / "note.txt").write_text("the other problem's")
        (other / "rules.sb").write_text(sandbox.profile(other / "work", lane._free_port(), [Path(os.path.realpath(sys.executable)).parents[1], other]))
        there = subprocess.Popen([sandbox.SANDBOX_EXEC, "-f", str(other / "rules.sb"), "/bin/sleep", "30"], cwd=str(other / "work"))
        self.addCleanup(there.wait)
        self.addCleanup(there.kill)  # this test's own process, by its handle
        tried = {"signal it": "__import__('os').kill(%d, 0)" % there.pid, "write in its folder": "open(%r, 'w').close()" % str(other / "work/x"),
                 "read its files": "open(%r).read()" % str(other / "note.txt"), "list its folder": "__import__('os').listdir(%r)" % str(other)}
        code = "import json\nfound = {}\nfor name, action in %r.items():\n    try:\n        exec(action); found[name] = 'ok'\n    except OSError as error:\n        found[name] = type(error).__name__\nprint(json.dumps(found))" % tried
        done = self.python(code)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        self.assertEqual(json.loads(done.stdout), dict.fromkeys(tried, "PermissionError"))
        self.assertEqual((sandbox.programs_left(other / "work"), sandbox.programs_left(self.work)), ([there.pid], []))

    def test_a_process_that_a_program_put_in_a_session_of_its_own_is_found_after_the_pass(self):
        """Ending the harness's process group does not end it. It cannot leave the sandbox, and that is how it is found."""
        hides = ("import os\nchild = os.posix_spawn('/bin/sleep', ['sleep', '30'], {}, setsid=True)\nopen('child.txt', 'w').write(str(child))\n")
        started = subprocess.Popen([sandbox.SANDBOX_EXEC, "-f", str(self.scratch / "rules.sb"), sys.executable, "-I", "-c", hides], cwd=str(self.work), start_new_session=True)
        self.assertEqual(started.wait(30), 0)
        child = int((self.work / "child.txt").read_text())
        self.addCleanup(lambda: [os.kill(child, signal.SIGKILL) for _ in (1,) if child in sandbox.programs_left(self.work)])  # this test's own process, by its PID
        with self.assertRaises(ProcessLookupError):
            os.killpg(started.pid, signal.SIGKILL)  # the group is empty: the child is not in it
        self.assertEqual(sandbox.programs_left(self.work), [child])
        self.assertEqual(sandbox._outlived(self.work, 0.5), [child])
        # Another pass's folder does not count it, and neither does a process that is in no sandbox.
        other = self.scratch / "other"
        other.mkdir()
        self.assertEqual(sandbox.programs_left(other), [])
        os.kill(child, signal.SIGKILL)
        for _ in range(40):
            if not sandbox.programs_left(self.work):
                break
            time.sleep(0.1)
        self.assertEqual(sandbox.programs_left(self.work), [])


@unittest.skipUnless(sys.platform == "darwin" and os.access(sandbox.SANDBOX_EXEC, os.X_OK), "needs macOS's own sandbox")
class MacosPassTests(unittest.TestCase):
    """A whole grading pass in macOS's sandbox, with a stand-in for the harness that this test wrote."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        self.private, self.home = self.top / "private", self.top / "home"
        (self.home / "venv/bin").mkdir(parents=True)
        (self.home / "venv/bin/python").symlink_to(sys.executable)
        self.private.mkdir()
        self.panel = {"panel_id": "p", "benchmark": "live_code_bench", "item_ids": ["a"], "sent_sha256": ["0" * 64]}
        self.keep(self.panel)
        self.made = []
        real = tempfile.mkdtemp

        def made(**named):
            self.made.append(Path(real(**named)).resolve())
            return str(self.made[-1])
        for patcher in (mock.patch.object(sandbox, "kind", return_value=sandbox.MACOS), mock.patch.object(sandbox, "_write_parts"), mock.patch.object(sandbox.tempfile, "mkdtemp", side_effect=made)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def keep(self, panel):
        """An answer of the model server to each problem's question, as the first pass keeps them."""
        (self.private / sandbox.REPLIES).write_text("".join(json.dumps({"sent_sha256": said, "seconds": 1, "response": {"id": name, "choices": [{"message": {"content": "reply to " + name}}]}}) + "\n"
                                                              for name, said in zip(panel["item_ids"], panel["sent_sha256"])))

    def grade(self, harness, panel=None, watch=lambda process: process.wait(120) and None):
        """One pass in which `harness` is run where the real harness would be: by the pass's own launcher, inside the sandbox.

        `harness` is one program for every problem, or a program for each problem by its name.
        """
        def command(home, request, panel, base, dataset, work):
            self.assertNotIn("concurrency", request)  # however many were asked at once, programs are tested one at a time
            (name,) = panel["item_ids"]  # each start of the harness is given one problem
            return [sys.executable, "-I", "-c", harness if isinstance(harness, str) else harness[name], str(work), base, str(dataset)]
        with mock.patch.object(lane, "harness_command", side_effect=command), mock.patch.object(lane, "leashed", wraps=lane.leashed) as started, mock.patch("builtins.print"):
            reason = sandbox.grade(self.home, self.private, panel or self.panel, "m", {"concurrency": 16}, self.private / "harness", watch)
        return reason, started.call_args.args[0]

    WRITES = ("import os, sys\nfrom pathlib import Path\nwork = Path(sys.argv[1])\n"
              "for kind in ('predictions', 'reviews'):\n    (work / kind / 'm').mkdir(parents=True)\n    (work / kind / 'm' / 'live_code_bench_v6.jsonl').write_text('{\"index\": 0}\\n')\n")

    def test_the_pass_runs_in_the_sandbox_and_leaves_two_logs_and_nothing_else(self):
        reason, command = self.grade(self.WRITES + "print('asks', sys.argv[2])\n")
        self.assertIsNone(reason, (self.private / sandbox.LOG).read_text()[-600:])
        self.assertEqual((command[0], command[1], Path(command[2]).name), (sandbox.SANDBOX_EXEC, "-f", "rules.sb"))
        self.assertEqual(Path(command[5]).name, "replay_and_grade.py")
        self.assertEqual(sorted(path.relative_to(self.private / "harness").as_posix() for path in (self.private / "harness").rglob("*") if path.is_file()),
                         ["000/predictions/m/live_code_bench_v6.jsonl", "000/reviews/m/live_code_bench_v6.jsonl"])
        self.assertRegex((self.private / sandbox.LOG).read_text(), r"asks http://127\.0\.0\.1:\d+/v1")
        (scratch,) = self.made
        self.assertEqual((scratch.parent, scratch.exists(), (self.private / sandbox.PLACE).exists()), (Path("/private/tmp"), False, False))

    def test_the_trial_before_the_first_question_starts_the_harness_python_in_the_sandbox(self):
        sandbox.ready(self.home, self.private)
        (scratch,) = self.made
        self.assertEqual((scratch.exists(), (self.private / sandbox.PLACE).exists(), sandbox.programs_left(scratch / "work") if scratch.exists() else []), (False, False, []))
        # Rules under which the runner cannot start a process, or under which nothing starts at all, are refused here and not after the last reply.
        rules = sandbox.profile
        for broken, said in ((lambda *given: rules(*given).replace("(allow network* (local unix-socket", "(deny network* (local unix-socket"), "does not let the harness run programs"),
                             (lambda *given: "(version 1)\n(deny default)\n", "does not let the harness run programs")):
            with self.subTest(said=said), mock.patch.object(sandbox, "profile", side_effect=broken), self.assertRaisesRegex(lane.HarnessError, said):
                sandbox.ready(self.home, self.private)
            self.assertFalse(self.made[-1].exists())
        with mock.patch.object(sandbox, "programs_left", return_value=[]), self.assertRaisesRegex(lane.HarnessError, "leftovers could not be found"), \
                mock.patch.object(sandbox.time, "monotonic", side_effect=[0, 100, 200, 300]):
            sandbox.ready(self.home, self.private)

    def test_each_problem_has_a_sandbox_of_its_own_and_one_cannot_reach_another(self):
        """A review's point: with one sandbox for the whole pass, a program could rewrite another problem's grade, and it did.

        Three problems. The program of "a" leaves a process behind, which is ended, and looks for the others' folders. That of "b" behaves.
        That of "c" says what it finds of the others. Only "a" loses its grade.
        """
        panel = {"panel_id": "p", "benchmark": "live_code_bench", "item_ids": ["a", "b", "c"], "sent_sha256": ["%064d" % number for number in range(3)]}
        self.keep(panel)
        looks = ("import json\nplace = Path(sys.argv[1]).parents[1]\n"
                 "def tried(action):\n    try:\n        return action()\n    except OSError as error:\n        return type(error).__name__\n"
                 "found = {'own answers': sorted(json.load(open(place / 'replies.json'))), 'folders beside': tried(lambda: sorted(os.listdir(place.parent))),\n"
                 "         'each folder': [tried(lambda: sorted(os.listdir(place.parent / name))) for name in ('000', '001', '002')],\n"
                 "         'write in the second': tried(lambda: open(place.parent / '001' / 'work' / 'x', 'w').close())}\n"
                 "print('FOUND', json.dumps(found), flush=True)\n")
        hides = self.WRITES + looks + "child = os.posix_spawn('/bin/sleep', ['sleep', '60'], {}, setsid=True)\nprint('child', child, flush=True)\n"
        reason, _command = self.grade({"a": hides, "b": self.WRITES, "c": self.WRITES + looks}, panel)
        log = (self.private / sandbox.LOG).read_text()
        child = int(re.search(r"child (\d+)", log)[1])
        self.assertIsNone(reason, log[-600:])
        taken = sorted(path.relative_to(self.private / "harness").as_posix() for path in (self.private / "harness").rglob("*") if path.is_file())
        self.assertEqual(taken, ["001/predictions/m/live_code_bench_v6.jsonl", "001/reviews/m/live_code_bench_v6.jsonl",
                                 "002/predictions/m/live_code_bench_v6.jsonl", "002/reviews/m/live_code_bench_v6.jsonl", "not_graded.json"])
        self.assertEqual(lane._load(self.private / "harness/not_graded.json"), {"000": "program_left_a_process_running"})
        self.assertIn("the program of problem a started outlived its test: PID %d" % child, log)
        # Each sandbox held one answer, its own. The folders of the others could not be listed, read or written in, also while they existed.
        first, last = [json.loads(line.split("FOUND ", 1)[1]) for line in log.splitlines() if line.startswith("FOUND ")]
        sha = panel["sent_sha256"]
        own = ["dataset", "replies.json", "rules.sb", "work"]
        self.assertEqual(first, {"own answers": [sha[0]], "folders beside": "PermissionError", "each folder": [own, "PermissionError", "PermissionError"],
                                 "write in the second": "PermissionError"})
        # By the time of the last problem, the folders of the earlier ones are gone.
        self.assertEqual(last, {"own answers": [sha[2]], "folders beside": "PermissionError", "each folder": ["FileNotFoundError", "FileNotFoundError", own],
                                "write in the second": "FileNotFoundError"})
        (scratch,) = self.made
        self.assertEqual((scratch.exists(), sandbox.programs_left(scratch / "000/work")), (False, []))

    def test_a_pass_that_fills_its_folder_is_ended_and_has_no_grades(self):
        fills = self.WRITES + "import time\nwith open(work / 'big', 'wb') as big:\n    big.write(b'x' * 3_000_000)\ntime.sleep(60)\n"
        started = time.monotonic()
        real = sandbox.folder_problem
        with mock.patch.object(sandbox, "_LOOK_SECONDS", 0.2), mock.patch.object(sandbox, "folder_problem", side_effect=lambda work: real(work, 1_000_000)):
            reason, _command = self.grade(fills)
        self.assertEqual((reason, (self.private / "harness").exists(), self.made[-1].exists()), ("sandbox_folder_over_limit", False, False))
        self.assertLess(time.monotonic() - started, 40)

    def test_a_pass_whose_logs_are_links_or_whose_harness_failed_has_no_grades(self):
        note = self.top / "note.txt"
        note.write_text("PRIVATE")
        links = self.WRITES + "(work / 'reviews' / 'm' / 'live_code_bench_v6.jsonl').unlink()\nos.symlink(%r, work / 'reviews' / 'm' / 'live_code_bench_v6.jsonl')\n" % str(note)
        for harness, expected in ((links, "grading_left_no_plain_logs"), (self.WRITES + "sys.exit(3)\n", "grading_failed"), ("pass\n", "grading_left_no_plain_logs")):
            with self.subTest(expected=expected, harness=harness[-40:]):
                reason, _command = self.grade(harness)
                self.assertEqual((reason, (self.private / "harness").exists(), self.made[-1].exists()), (expected, False, False))

    def test_nothing_is_read_while_a_process_that_the_pass_started_is_still_alive(self):
        """A review's case: a child in a session of its own outlived the pass and could rewrite the finished grades while they were copied."""
        hides = self.WRITES + "child = os.posix_spawn('/bin/sleep', ['sleep', '60'], {}, setsid=True)\nprint('child', child, flush=True)\n"
        seen = []
        real = sandbox.programs_left

        def looked(work):
            seen.append(real(work))
            return seen[-1]
        with mock.patch.object(sandbox, "programs_left", side_effect=looked):
            reason, _command = self.grade(hides)
        child = int(re.search(r"child (\d+)", (self.private / sandbox.LOG).read_text())[1])
        self.assertEqual((reason, (self.private / "harness").exists()), ("program_left_a_process_running", False))
        self.assertEqual((seen[0], seen[-1]), ([child], []))  # it was there after the pass, and is gone before anything else happens
        self.assertIn("PID %d" % child, (self.private / sandbox.LOG).read_text())

    # Starts a process in a session of its own that holds none of the program's files, says its PID, and ends.
    LEAVES = WRITES + ("closed = [(os.POSIX_SPAWN_OPEN, fd, '/dev/null', os.O_RDWR, 0) for fd in (0, 1, 2)]\n"
                       "def leave(*words):\n    print('child', os.posix_spawn(words[0], words, {}, setsid=True, file_actions=closed), flush=True)\n")

    def sentinel(self):
        """A process that has nothing to do with the pass. It must be the same one afterwards."""
        other = subprocess.Popen(["/bin/sleep", "300"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)  # this test's own process, by its handle
        known = sandbox._identity(other.pid)
        self.assertIsNotNone(known)
        return other, known

    def signals(self):
        """Every process that Runner signals as a leftover during the test. The signals are really sent. No signal goes out by a bare PID or to a group."""
        sent = []

        def said(process):
            sent.append((process, REAL_SIGNAL(process)))
            return sent[-1][1]
        for place, name, instead in ((sandbox, "_signal_exactly", said), (sandbox, "_signals_are_exact", lambda: True), (sandbox.os, "kill", self.fail), (sandbox.os, "killpg", self.fail)):
            patcher = mock.patch.object(place, name, side_effect=instead)
            patcher.start()
            self.addCleanup(patcher.stop)
        return sent

    def test_what_a_program_left_running_is_ended_and_an_unrelated_process_is_not_touched(self):
        """The bounded control for a review: a detached child under the pass's rules, and a sentinel outside them."""
        panel = {"panel_id": "p", "benchmark": "live_code_bench", "item_ids": ["a", "b"], "sent_sha256": ["%064d" % number for number in range(2)]}
        self.keep(panel)
        self.assertTrue(sandbox._signals_are_exact())
        other, known = self.sentinel()
        sent = self.signals()
        reason, _command = self.grade({"a": self.LEAVES + "leave('/bin/sleep', '300')\n", "b": self.WRITES}, panel)
        log = (self.private / sandbox.LOG).read_text()
        child = int(re.search(r"child (\d+)", log)[1])
        self.assertIsNone(reason, log[-600:])
        ((ended, answer),) = sent  # one signal in all, to the child
        self.assertEqual((ended.pid, answer, sandbox._identity(child)), (child, 0, None))
        (scratch,) = self.made
        self.assertEqual(sandbox.programs_left(scratch / "000/work"), [])
        self.assertEqual((other.poll(), sandbox._identity(other.pid)), (None, known))
        # Its own problem has no grade although it was ended, and the other one has.
        self.assertEqual(lane._load(self.private / "harness/not_graded.json"), {"000": "program_left_a_process_running"})
        self.assertEqual([(self.private / "harness" / name).exists() for name in ("000", "001")], [False, True])

    def test_a_process_left_running_that_started_another_is_ended_with_it(self):
        starts = "import os, time\nos.posix_spawn('/bin/sleep', ['sleep', '300'], {}, setsid=True)\ntime.sleep(300)\n"
        sent = self.signals()
        reason, _command = self.grade(self.LEAVES + "leave(sys.executable, '-I', '-c', %r)\nimport time\ntime.sleep(1)\n" % starts)
        child = int(re.search(r"child (\d+)", (self.private / sandbox.LOG).read_text())[1])
        self.assertEqual(reason, "program_left_a_process_running")
        self.assertIn(child, [process.pid for process, _answer in sent])
        self.assertEqual((len({process.unique for process, _answer in sent}), [process for process, _answer in sent if sandbox._identity(process.pid) == process]), (2, []))
        self.assertEqual(sandbox.programs_left(self.made[-1] / "000/work"), [])

    def test_a_program_that_starts_a_new_process_for_each_that_ends_is_never_taken_for_gone(self):
        """Each process lives for well under a millisecond, for three seconds in all. Runner ends the last one or says that it cannot, and never that nothing is left."""
        chain = "import os, time\nend = time.monotonic() + %s\nwhile time.monotonic() < end:\n    if os.fork():\n        os._exit(0)\n"
        folder = self.top / "chain"
        (folder / "work").mkdir(parents=True)
        (folder / "rules.sb").write_text(sandbox.profile(folder / "work", lane._free_port(), [Path(os.path.realpath(sys.executable)).parents[1], folder]))
        subprocess.run([sandbox.SANDBOX_EXEC, "-f", str(folder / "rules.sb"), sys.executable, "-I", "-c", chain % 3], cwd=str(folder / "work"), stdin=subprocess.DEVNULL, start_new_session=True, timeout=60)
        self.signals()
        left = sandbox._anything_left(folder / "work")
        self.assertTrue(left)
        _seen, alive = sandbox._end_leftovers(folder / "work", left)
        if not alive:
            self.assertEqual(sandbox._anything_left(folder / "work"), [])
        until = time.monotonic() + 20
        while sandbox._anything_left(folder / "work") and time.monotonic() < until:
            time.sleep(0.1)
        self.assertEqual(sandbox._anything_left(folder / "work"), [])  # it ended by itself, so the test leaves nothing

    def test_a_pass_that_is_interrupted_ends_what_its_program_left_running_first(self):
        """Once by the lane's own stop, which comes back as a reason, and once by an exception."""
        def stops(process):
            process.wait(120)
            return "interrupted"

        def breaks(process):
            process.wait(120)
            raise KeyboardInterrupt
        other, known = self.sentinel()
        for watch in (stops, breaks):
            with self.subTest(watch=watch.__name__):
                (self.private / sandbox.LOG).unlink(missing_ok=True)
                with self.assertRaises(KeyboardInterrupt) if watch is breaks else contextlib.nullcontext():
                    self.assertEqual(self.grade(self.LEAVES + "leave('/bin/sleep', '300')\n", watch=watch)[0], "interrupted")
                child = int(re.search(r"child (\d+)", (self.private / sandbox.LOG).read_text())[1])
                self.assertIn("outlived its test: PID %d." % child, (self.private / sandbox.LOG).read_text())  # so it was there
                self.assertEqual((sandbox.programs_left(self.made[-1] / "000/work"), self.made[-1].exists()), ([], False))
                self.assertIsNone(sandbox._identity(child))
        self.assertEqual((other.poll(), sandbox._identity(other.pid)), (None, known))

    def test_a_signal_reaches_only_the_process_that_was_identified(self):
        """The control for a replacement after the last look: the right PID with another version, at a live process. The kernel refuses it."""
        with mock.patch.object(sandbox.os, "kill", side_effect=self.fail), mock.patch.object(sandbox.os, "killpg", side_effect=self.fail):
            other, known = self.sentinel()
            for version in (known.version + 1, known.version - 1, known.version ^ 1, 0):
                replaced = known._replace(version=version)  # what Runner would hold if this process had taken the PID a moment ago
                self.assertEqual(sandbox._signal_exactly(replaced), errno.ESRCH)
                self.assertFalse(sandbox._end_exactly(replaced, lambda pid: True))  # every look before the signal said yes
            time.sleep(0.2)
            self.assertEqual((other.poll(), sandbox._identity(other.pid)), (None, known))

            # The right one ends exactly its process, and once that has ended the same words reach nothing.
            target, its = self.sentinel()
            self.assertEqual((sandbox._signal_exactly(its), target.wait(10)), (0, -signal.SIGKILL))
            self.assertEqual((sandbox._signal_exactly(its), sandbox._identity(its.pid)), (errno.ESRCH, None))
            self.assertEqual((other.poll(), sandbox._identity(other.pid)), (None, known))

            # A process that runs another program in its place since is the same process with a new version: refused, and found again by the next look.
            changes = subprocess.Popen(["/bin/sh", "-c", "read go; exec /bin/sleep 300"], stdin=subprocess.PIPE)
            before = sandbox._identity(changes.pid)
            changes.stdin.close()
            until = time.monotonic() + 10
            while sandbox._identity(changes.pid).version == before.version and time.monotonic() < until:
                time.sleep(0.02)
            after = sandbox._identity(changes.pid)
            self.assertEqual((after.unique, after.start, after.version != before.version), (before.unique, before.start, True))
            self.assertEqual((sandbox._signal_exactly(before), changes.poll()), (errno.ESRCH, None))
            self.assertEqual((sandbox._signal_exactly(after), changes.wait(10)), (0, -signal.SIGKILL))

    def test_the_system_says_which_process_a_pid_is(self):
        other, known = self.sentinel()
        listed = subprocess.run(["/bin/ps", "-o", "lstart=", "-p", str(other.pid)], capture_output=True, text=True, env={"LC_ALL": "C"}).stdout.strip()
        self.assertEqual(time.strftime("%a %b %e %H:%M:%S %Y", time.localtime(known.start[0])).split(), listed.split())
        self.assertNotEqual(sandbox._identity(os.getpid()).unique, known.unique)
        ends = subprocess.Popen(["/usr/bin/true"])
        until = time.monotonic() + 10
        while sandbox._identity(ends.pid) and time.monotonic() < until:
            time.sleep(0.02)
        self.assertIsNone(sandbox._identity(ends.pid))  # it has ended and nobody collected it yet: it runs nothing
        ends.wait()
        self.assertIsNone(sandbox._identity(ends.pid))


def process(pid, version):
    return sandbox._Process(pid, version, 1000 * pid + version, (1, version))


class LeftoverTests(unittest.TestCase):
    """When Runner may signal a process that a problem's program left running, and what happens when it cannot. No process here is real, so this runs anywhere."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.private = Path(temporary.name).resolve() / "private"
        self.private.mkdir()
        self.waits = None  # what waiting for a regrade's test raises
        self.running, self.others, self.sent, self.dies = {}, set(), [], True  # PID -> version; PIDs that are not under the problem's rules
        real = tempfile.mkdtemp
        self.patch(_under_rules=lambda work: lambda pid: pid in self.running and pid not in self.others,
                   programs_left=lambda work: sorted(pid for pid in self.running if pid not in self.others), _LOOKS=2,
                   _outlived=lambda work: sandbox.programs_left(work), _identity=self.identity, _signal_exactly=self.signal, _signals_are_exact=lambda: True,
                   _ROUND_SECONDS=0.1, _TEARDOWN_SECONDS=0.5)
        for name in ("kill", "killpg"):  # nothing in this path may signal by a bare PID or a group
            patcher = mock.patch.object(sandbox.os, name, side_effect=self.fail)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(sandbox.tempfile, "mkdtemp", side_effect=lambda **named: real(prefix=named["prefix"], dir=str(self.private)))
        patcher.start()
        self.addCleanup(patcher.stop)

    def patch(self, **named):
        for name, value in named.items():
            patcher = mock.patch.object(sandbox, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def identity(self, pid):
        return process(pid, self.running[pid]) if pid in self.running else None

    def signal(self, target):
        """As the kernel does it: only a process that has this PID with this version now."""
        if self.running.get(target.pid) != target.version:
            return errno.ESRCH
        self.sent.append(target.pid)
        if self.dies:
            del self.running[target.pid]
        return 0

    def grade(self, watch=lambda process: None, leaves=None, regrade=False):
        """A pass of three problems with no harness. `leaves` runs when a problem's test begins, with its number. `regrade`: as `rescore` starts it."""
        panel = {"panel_id": "p", "benchmark": "live_code_bench", "item_ids": ["a", "b", "c"], "sent_sha256": ["%064d" % number for number in range(3)]}
        (self.private / sandbox.REPLIES).write_text("".join(json.dumps({"sent_sha256": said, "seconds": 1, "response": {"id": said, "choices": [{"message": {"content": "x"}}]}}) + "\n" for said in panel["sent_sha256"]))
        self.tested = []

        @contextlib.contextmanager
        def leashed(*_given):
            self.tested.append(len(self.tested))
            (leaves or (lambda number: self.running.update({500: 1}) if not number else None))(self.tested[-1])
            yield mock.Mock(returncode=0, wait=mock.Mock(side_effect=self.waits))
        inside = {"before": [], "env": {}, "cwd": self.private, "home": self.private, "dataset": self.private, "work": self.private, "replies": "r", "launcher": "l", "port": 1}
        with mock.patch.object(sandbox, "kind", return_value=sandbox.MACOS), mock.patch.object(sandbox, "_write_parts"), mock.patch.object(sandbox, "_confined", return_value=inside), \
                mock.patch.object(sandbox, "_try"), mock.patch.object(lane, "harness_command", return_value=[]), mock.patch.object(lane, "leashed", side_effect=leashed), \
                mock.patch.object(sandbox, "take", side_effect=lambda source, target, *_given: target.mkdir(parents=True)), mock.patch("builtins.print"), \
                mock.patch.object(lane, "read_rows", return_value=[]), mock.patch.object(lane, "_asked", return_value={}), mock.patch.object(lcb, "regrade_seconds", return_value=1):
            if regrade:
                return sandbox.regrade(self.private, self.private, self.private / "again", panel, "m", {"limits": {"output_tokens_per_item": 10}})
            return sandbox.grade(self.private, self.private, panel, "m", {}, self.private / "harness", watch)

    def test_a_process_that_is_the_one_that_was_found_is_ended_and_its_problem_has_no_grade(self):
        self.assertIsNone(self.grade())
        self.assertEqual((self.sent, self.running, self.tested), ([500], {}, [0, 1, 2]))
        self.assertEqual(lane._load(self.private / "harness/not_graded.json"), {"000": "program_left_a_process_running"})

    def test_a_pid_that_goes_to_another_process_after_the_last_look_is_not_signalled(self):
        self.running = {500: 1}

        def owned(pid):  # the found process ends right after this look, and its PID goes to a new one
            self.running[pid] = 2
            return True
        self.assertFalse(sandbox._end_exactly(process(500, 1), owned))
        self.assertEqual((self.sent, self.running), ([], {500: 2}))
        # The same in a whole teardown: the new process is outside the rules, so nothing is left and it was not touched.
        self.running = {500: 1}

        def replaced(pid):
            found = self.identity(pid)
            self.running[pid] = 2
            return found
        self.patch(_identity=replaced, _under_rules=lambda work: lambda pid: True, programs_left=lambda work: [])
        self.assertEqual((sandbox._end_leftovers(self.private, [500]), self.sent, self.running), (([500], []), [], {500: 2}))

    def test_a_process_that_is_not_under_the_problems_rules_is_not_signalled(self):
        self.running, self.others = {500: 1}, {500}
        self.assertFalse(sandbox._end_exactly(process(500, 1), sandbox._under_rules(self.private)))
        # It was found, it is still there, and no look finds it under the rules: it is not signalled, and nobody may say that it ended.
        self.assertEqual((sandbox._end_leftovers(self.private, [500]), self.sent), (([500], [500]), []))
        for pid in (1, 0, -1, -500):  # what a signal would take for a group, for everything, or for launchd
            self.running[pid] = 1
            self.assertFalse(sandbox._end_exactly(process(pid, 1), lambda pid: True))
        self.assertEqual(self.sent, [])

    def test_a_process_that_a_leftover_started_meanwhile_is_ended_in_the_next_round(self):
        def signals(target):
            answer = self.signal(target)
            if target.pid == 500:
                self.running[501] = 3
            return answer
        self.patch(_signal_exactly=signals)
        self.assertIsNone(self.grade())
        self.assertEqual((self.sent, self.running), ([500, 501], {}))
        self.assertIn("PID 500, 501.", (self.private / sandbox.LOG).read_text())

    def stops(self, pid, regrade=False):
        """The pass ends with a sentence that names the PID, tests nothing else and leaves no grades. No caller takes it for a benchmark that cannot be asked."""
        with self.assertRaises(lane.CleanupUnconfirmed) as stopped:
            self.grade(regrade=regrade)
        said = str(stopped.exception)
        self.assertEqual((stopped.exception.pids, isinstance(stopped.exception, lane.HarnessError)), ([pid], False))
        self.assertRegex(said, r"LiveCodeBench stopped here and has no score, because the program of problem a left 1 process\(es\) running .* PID %d$" % pid)
        self.assertEqual((self.tested, (self.private / "harness").exists()), ([0], False))
        self.assertIn(said, (self.private / sandbox.LOG).read_text())

    def test_a_process_that_the_system_does_not_identify_is_not_signalled_and_stops_the_pass(self):
        self.patch(_identity=mock.Mock(side_effect=OSError("not said")))
        self.stops(500)
        self.assertEqual(self.sent, [])
        self.stops(500, regrade=True)
        # Also where the next look finds nothing: the system still does not say that it ended.
        self.running = {}
        self.assertEqual(sandbox._end_leftovers(self.private, [500]), ([500], [500]))

    def test_a_pass_that_has_to_stop_keeps_no_grade_of_the_problems_before(self):
        self.dies = False
        with self.assertRaisesRegex(lane.CleanupUnconfirmed, "the program of problem b left"):
            self.grade(leaves=lambda number: self.running.update({500: 1}) if number == 1 else None)
        self.assertEqual((self.tested, (self.private / "harness").exists()), ([0, 1], False))

    def test_a_process_that_was_signalled_counts_until_the_system_says_that_it_ended(self):
        """A review's two cases: the signal was taken, and no look finds the process under the rules any more. That is no word on whether it ended."""
        for case in ("the same process is still there", "the system does not say which process it is"):
            with self.subTest(case=case):
                self.running, self.others, self.sent = {}, set(), []

                def signals(target):
                    self.sent.append(target.pid)
                    self.others.add(target.pid)  # no look finds it from here on
                    return 0

                def identity(pid, unread=case.startswith("the system")):
                    if unread and pid in self.others:
                        raise OSError("not said")
                    return self.identity(pid)
                self.patch(_signal_exactly=signals, _identity=identity)
                self.stops(500)
                self.assertEqual(self.sent, [500])  # once: a process that is not found any more is not signalled again
                self.assertNotIn("None of them runs any more", (self.private / sandbox.LOG).read_text())
        # When the system does say so, or gives the PID to another process, the pass goes on.
        for later in ({}, {500: 2}):
            with self.subTest(later=later):
                self.running, self.others, self.sent = {}, set(), []

                def ends(target, later=later):
                    self.sent.append(target.pid)
                    self.others.add(500)
                    self.running = dict(later)
                    return 0
                self.patch(_signal_exactly=ends, _identity=self.identity)
                self.assertIsNone(self.grade())
                self.assertEqual((self.tested, self.sent, self.running), ([0, 1, 2], [500], later))

    def test_a_process_that_is_not_found_again_before_it_ended_is_still_waited_for(self):
        """Also in the seconds that a process on its way out gets: one look that finds nothing after one that found it says nothing."""
        self.running, looks = {500: 1}, iter([[500], [], [], [], []])
        self.patch(programs_left=lambda work: next(looks, []))
        self.assertEqual(REAL_OUTLIVED(self.private, 0.3), [500])
        looks = iter([[500]])
        self.running = {}
        self.assertEqual(REAL_OUTLIVED(self.private, 0.3), [])

    def test_a_look_that_fails_stops_the_pass(self):
        failing = mock.Mock(side_effect=lane.HarnessError("cannot tell whether programs of a pass are still running (OSError)"))
        self.patch(_outlived=failing)
        for regrade in (False, True):
            with self.subTest(regrade=regrade), self.assertRaisesRegex(lane.CleanupUnconfirmed, "has no score, because Runner cannot tell whether .* after the program of problem a was tested") as stopped:
                self.grade(regrade=regrade)
            self.assertEqual((stopped.exception.pids, self.tested), ([], [0]))
        # An answer that the system's own check does not have is a look that failed, and not a process outside the rules.
        for answer in (-1, 2):
            with mock.patch.object(sandbox.ctypes, "CDLL", return_value=mock.Mock(sandbox_check=mock.Mock(return_value=answer))), self.assertRaisesRegex(lane.HarnessError, "cannot tell"):
                REAL_RULES(self.private / "work")(500)

    def test_no_program_is_started_on_a_system_without_the_exact_signal(self):
        """A review's case: the first program had run before Runner found out. On a run, on a continued one, in a regrade, and before the first question."""
        self.patch(_signals_are_exact=lambda: False)
        for regrade in (False, True):
            with self.subTest(regrade=regrade), mock.patch.object(sandbox.subprocess, "run") as tried, self.assertRaisesRegex(lane.HarnessError, "no program that a model wrote is started"):
                self.grade(regrade=regrade)
            self.assertEqual((self.tested, self.running, tried.called), ([], {}, False))
        with mock.patch.object(sandbox, "kind", return_value=sandbox.MACOS), mock.patch.object(sandbox, "_try") as tried, mock.patch.object(sandbox.subprocess, "Popen") as started, \
                self.assertRaisesRegex(lane.HarnessError, "no program that a model wrote is started"):
            sandbox.ready(self.private, self.private)
        self.assertEqual((tried.called, started.called), (False, False))
        # Linux's own sandbox and the container need no such signal.
        for kind in (sandbox.LINUX, sandbox.DOCKER):
            with mock.patch.object(sandbox, "kind", return_value=kind), mock.patch.object(sandbox, "_need_exact_signals") as needed, mock.patch.object(sandbox, "clean"), \
                    mock.patch.object(sandbox, "_pass_folder", side_effect=lane.HarnessError("far enough")), self.assertRaisesRegex(lane.HarnessError, "far enough"):
                sandbox.ready(self.private, self.private)
            self.assertFalse(needed.called)

    def test_a_run_and_a_continued_run_ask_nothing_on_a_system_without_the_exact_signal(self):
        panel = lane.load_panel("livecodebench-v6-30-v1")
        asked = {"request_version": lane.REQUEST_VERSION, "panel": panel["panel_id"], "protocol": "paired_v1", "model": {"label": "m"}, "model_code": "runs_in_a_sandbox",
                 "server": {"mode": "attach", "url": "http://127.0.0.1:%d/v1" % lane._free_port(), "model_name": "m"},
                 "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 600000, "wall_seconds": 3600, "request_timeout_seconds": 600}}
        out, unsettled = self.private / "out", lane.CleanupUnconfirmed("a program may still run: PID 500", [500])
        with mock.patch.object(lane, "_verified", return_value={}), mock.patch.object(lane, "read_rows", return_value=[{"question_id": name} for name in panel["item_ids"]]), \
                mock.patch.object(lane, "readiness_problem", return_value=None), mock.patch.object(lane, "competing_benchmark", return_value=False), \
                mock.patch.object(lane, "_write_dataset"), mock.patch.object(sandbox, "kind", return_value=sandbox.MACOS), \
                mock.patch.object(lane, "leashed") as started, mock.patch.object(sandbox, "relay") as heard, mock.patch.object(lane, "_wait_ready", side_effect=unsettled) as waited:
            with mock.patch.object(sandbox, "ready", return_value=None), self.assertRaises(lane.CleanupUnconfirmed):  # as if it had come from the pass
                lane.run(asked, out, self.private / "cache")
            # The record says why the run ended, and holds nothing that counts as an end for good.
            record = lane._load(out / "run.json")
            self.assertEqual((record["state"], record["attempts"][-1]["outcome"], (out / "report.json").exists()), ("incomplete", "refused: a program may still run: PID 500", False))
            self.patch(_signals_are_exact=lambda: False)
            for place, resume in ((out, True), (self.private / "new", False)):
                with self.subTest(resume=resume), self.assertRaisesRegex(lane.HarnessError, "no program that a model wrote is started"):
                    lane.run(asked, place, self.private / "cache", resume=resume)
            self.assertEqual((waited.call_count, started.called, heard.called), (1, False, False))

    def test_a_system_without_the_exact_signal_is_told_from_one_that_has_it(self):
        """Neither where the call is missing nor where it takes a wrong version for the right one is there a weaker way."""
        sleeping = mock.Mock(pid=500, poll=mock.Mock(return_value=None), wait=mock.Mock(return_value=-signal.SIGKILL))
        without = mock.Mock(spec=["proc_pidinfo"])
        for signals, exact in ((REAL_SIGNAL, False), (lambda target: 0, False), (lambda target: errno.EPERM, False), (lambda target: errno.ESRCH if target.version != 1 else 0, True)):
            with self.subTest(exact=exact), mock.patch.object(sandbox, "_libproc", return_value=without), mock.patch.object(sandbox.subprocess, "Popen", return_value=sleeping), \
                    mock.patch.object(sandbox, "_signal_exactly", side_effect=signals), mock.patch.object(sandbox, "_identity", return_value=process(500, 1)):
                self.assertEqual(REAL_CHECK(), exact)
        # Where the call fails after it was tried, nothing is signalled another way.
        self.patch(_signal_exactly=mock.Mock(side_effect=OSError("this system has no proc_signal_with_audittoken")))
        self.stops(500)
        self.assertEqual((self.sent, self.running), ([], {500: 1}))

    def test_a_process_that_does_not_end_stops_the_pass_within_the_bound(self):
        self.dies = False
        began = time.monotonic()
        self.stops(500)
        self.assertLess(time.monotonic() - began, 5)
        self.assertTrue(1 < len(self.sent) <= sandbox._ROUNDS, self.sent)
        # And one that is replaced by another as fast as it is ended: the number of rounds is the bound.
        self.dies, self.sent, self.running, following = True, [], {600: 1}, iter(range(601, 700))

        def signals(target):
            answer = self.signal(target)
            self.running[next(following)] = 1
            return answer
        self.patch(_signal_exactly=signals)
        seen, alive = sandbox._end_leftovers(self.private, [600])
        self.assertEqual((len(self.sent), alive, len(seen)), (sandbox._ROUNDS, [600 + sandbox._ROUNDS], sandbox._ROUNDS + 1))

    def test_a_search_that_fails_in_the_middle_counts_as_not_ended(self):
        self.running = {500: 1}
        self.patch(programs_left=mock.Mock(side_effect=lane.HarnessError("cannot tell")))
        self.assertEqual(sandbox._end_leftovers(self.private, [500]), ([500], [500]))

    def test_an_interrupted_problem_is_cleared_too(self):
        self.assertEqual(self.grade(lambda process: "interrupted"), "interrupted")
        self.assertEqual((self.sent, self.running, self.tested), ([500], {}, [0]))
        for error in (KeyboardInterrupt, SystemExit, OSError):
            with self.subTest(error=error.__name__):
                self.sent, self.running = [], {}
                with self.assertRaises(error):
                    self.grade(mock.Mock(side_effect=error))
                self.assertEqual((self.sent, self.running, self.tested), ([500], {}, [0]))
        # Ctrl-C while Runner is ending the process: it is ended all the same, and the Ctrl-C still counts.
        self.sent, self.running = [], {}
        with mock.patch.object(sandbox, "_end_leftovers", side_effect=[KeyboardInterrupt, mock.DEFAULT], wraps=sandbox._end_leftovers), self.assertRaises(KeyboardInterrupt):
            self.grade()
        self.assertEqual((self.sent, self.running), ([500], {}))
        # And where it cannot be ended, that takes the place of the Ctrl-C or the stop: whoever called has to stop for more than this benchmark.
        self.dies = False
        for watch in (lambda process: "interrupted", mock.Mock(side_effect=KeyboardInterrupt), mock.Mock(side_effect=OSError)):
            self.running = {}
            with self.assertRaisesRegex(lane.CleanupUnconfirmed, "yours to check and end: PID 500"):
                self.grade(watch)
        self.running, self.waits = {}, KeyboardInterrupt
        with self.assertRaisesRegex(lane.CleanupUnconfirmed, "PID 500"):
            self.grade(regrade=True)
        # So does a second Ctrl-C during that cleanup, which leaves nobody who knows.
        with mock.patch.object(sandbox, "_outlived", side_effect=KeyboardInterrupt), self.assertRaisesRegex(lane.CleanupUnconfirmed, "stopped again .* problem a left anything running"):
            self.grade(mock.Mock(side_effect=KeyboardInterrupt))

    def test_a_system_that_does_not_answer_gives_no_identity(self):
        for size, number, expected in ((0, errno.ESRCH, None), (0, errno.EPERM, OSError), (136, 0, OSError), (192, 0, OSError)):  # the last one names no process
            def ask(*_given, size=size, number=number):
                ctypes.set_errno(number)
                return size
            with self.subTest(size=size, number=number), mock.patch.object(sandbox.ctypes, "CDLL", return_value=mock.Mock(proc_pidinfo=mock.Mock(side_effect=ask))):
                with self.assertRaises(OSError) if expected else contextlib.nullcontext():
                    self.assertIsNone(REAL_IDENTITY(500))
        at = {name: getattr(sandbox._ProcessInfo, name).offset for name in ("pid", "start_tvsec", "start_tvusec", "unique", "version")}
        self.assertEqual((ctypes.sizeof(sandbox._ProcessInfo), at), (192, {"pid": 12, "start_tvsec": 120, "start_tvusec": 128, "unique": 152, "version": 168}))

    def test_sigterm_ends_a_regrade_by_way_of_its_cleanup(self):
        before = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, before)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        with self.assertRaises(SystemExit) as ended, sandbox._sigterm_unwinds():
            signal.raise_signal(signal.SIGTERM)
        self.assertEqual((ended.exception.code, signal.getsignal(signal.SIGTERM)), (143, signal.SIG_DFL))
        mine = mock.Mock()
        signal.signal(signal.SIGTERM, mine)
        with sandbox._sigterm_unwinds():
            self.assertIs(signal.getsignal(signal.SIGTERM), mine)  # whoever takes the signal already keeps it


# As Landlock version 1 answers a confined process: a file or folder can get another name in its folder, and nothing can be moved or linked into another folder.
OLD_KERNEL = """
import errno, os
def _as_landlock_1(real):
    def move(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        whole = [os.path.dirname(os.path.abspath(os.fsdecode(path))) for path in (src, dst)]
        if os.path.lexists(src) and os.path.isdir(whole[1]) and not os.path.samefile(*whole):
            raise OSError(errno.EXDEV, os.strerror(errno.EXDEV), os.fsdecode(src), None, os.fsdecode(dst))
        return real(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
    return move
os.rename, os.replace = _as_landlock_1(os.rename), _as_landlock_1(os.replace)
"""
# Two ways of copying that the trial has to find. The first copies whatever the kernel will not move, which is what the first version of the
# lines did. The second copies only the settings, but writes them straight onto the settings that are there.
WIDE = """
import errno, os, shutil
def _wide(plain):
    def move(src, dst, **named):
        try:
            return plain(src, dst, **named)
        except OSError as refused:
            if refused.errno != errno.EXDEV:
                raise
        shutil.copyfile(src, str(dst) + ".part")
        plain(str(dst) + ".part", dst)
        os.unlink(src)
    return move
os.rename, os.replace = _wide(os.rename), _wide(os.replace)
"""
ONTO_THE_TARGET = """
import errno, os, shutil
def _onto(plain):
    def move(src, dst, **named):
        try:
            return plain(src, dst, **named)
        except OSError as refused:
            if refused.errno != errno.EXDEV or os.path.basename(src) != "task_config.yaml" or os.path.basename(os.path.dirname(dst)) != "configs":
                raise
        shutil.copyfile(src, dst)
        os.unlink(src)
    return move
os.rename, os.replace = _onto(os.rename), _onto(os.replace)
"""
# A stand-in for the harness that this test wrote. It saves its settings as EvalScope 1.16.0 does (config.py, dump_yaml): in a temporary folder inside
# `configs`, and then moved into `configs`. It moves another file between two other folders, which is nothing that the lane has to make work. It starts a
# process as the benchmark's runner starts a program's, and leaves the two logs that a pass takes.
STAND_IN = """
import errno, json, multiprocessing, os, sys, tempfile
from pathlib import Path


def of_the_kernel(found):
    found.append(type(os.replace).__name__ == "builtin_function_or_method")


if __name__ == "__main__":
    work = Path(sys.argv[1])
    configs = work / "configs"
    configs.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix=".task-config-", dir=str(configs)) as temporary:
        Path(temporary, "task_config.yaml").write_text("settings")
        os.replace(os.path.join(temporary, "task_config.yaml"), os.path.join(str(configs), "task_config.yaml"))
    for folder in ("one", "two"):
        (work / "other" / folder).mkdir(parents=True)
    (work / "other/one/summary.txt").write_text("a summary")
    try:
        os.replace(str(work / "other/one/summary.txt"), str(work / "other/two/summary.txt"))
        other = "moved"
    except OSError as error:
        other = errno.errorcode.get(error.errno)
    context = multiprocessing.get_context("spawn")
    manager = context.Manager()
    found = manager.list()
    process = context.Process(target=of_the_kernel, args=(found,))
    process.start()
    process.join(60)
    row = {"index": 0, "settings": (configs / "task_config.yaml").read_text(), "left": sorted(os.listdir(str(configs))), "own_move_is_the_kernels": type(os.replace).__name__ == "builtin_function_or_method",
           "another_move": [other, sorted(str(path.relative_to(work / "other")) for path in (work / "other").rglob("*.txt"))],
           "a_program_s_move_is_the_kernels": list(found), "argv": [Path(sys.argv[0]).name, *sys.argv[2:]], "name": __name__, "spec": __spec__.name, "package": __package__,
           "path": sys.path, "isolated": sys.flags.isolated, "main": sys.modules["__main__"].__spec__.name}
    for kind in ("predictions", "reviews"):
        (work / kind / "m").mkdir(parents=True)
        (work / kind / "m" / "live_code_bench_v6.jsonl").write_text(json.dumps(row) + "\\n")
"""


def harness_with_a_stand_in(home):
    """A harness's home whose environment is a real one of this Python, with the stand-in as a module in it: what `python -I -m` can run, as it runs EvalScope."""
    import venv
    venv.create(str(home / "venv"), symlinks=True, with_pip=False)
    (site,) = (home / "venv/lib").glob("python3*/site-packages")
    (site / "ig_stand_in.py").write_text(STAND_IN)
    return [str(home / "venv/bin/python"), "-I", "-m", "ig_stand_in"]


def everything(top):
    """Every file, folder and link below `top`, with what a file holds, what a link names, and a file's mode and time: to see that nothing changed."""
    found = {}
    for path in sorted(Path(top).rglob("*")):
        held = os.lstat(path)
        found[str(path.relative_to(top))] = ("link", os.readlink(path)) if path.is_symlink() else ("folder",) if path.is_dir() else (
            "file", path.read_text(), stat.S_IMODE(held.st_mode), int(held.st_mtime), held.st_ino)
    return found


class CopiesInsteadTests(unittest.TestCase):
    """The lines that start the harness where the kernel moves nothing between folders (Landlock version 1), with that kernel's answers played by the test.

    They copy one thing: the harness's settings, from their temporary folder into the pass's own settings folder. Every other refusal stays the kernel's.
    """

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve() / "work"
        self.configs = self.work / "harness/configs"
        self.configs.mkdir(parents=True)

    def settings(self, text="new settings", folder=".task-config-ab12", inside=None):
        """New settings where the harness writes them: in a temporary folder inside `configs`."""
        place = (inside or self.configs) / folder
        place.mkdir(parents=True, exist_ok=True)
        (place / "task_config.yaml").write_text(text)
        return place / "task_config.yaml"

    def inside(self, body, kernel=OLD_KERNEL, before=""):
        """Run `body` after the lines, in a process that was told the pass's settings folder as the harness's process is. (what it noted, what the lines said)."""
        done = subprocess.run([sys.executable, "-I", "-c", kernel + before + sandbox._COPIES_INSTEAD + "import json\nfrom pathlib import Path\nresults = {}\n"
                               "def attempt(action, *given, **named):\n    try:\n        action(*given, **named)\n    except BaseException as error:\n"
                               "        return type(error).__name__ + (':' + errno.errorcode.get(error.errno, '') if isinstance(error, OSError) else '')\n    return 'done'\n"
                               + body + "\nprint(json.dumps(results))\n", str(self.configs)], cwd=str(self.work), capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        return json.loads(done.stdout), done.stderr.splitlines()

    SAID = "infergrade: the kernel refused to move the harness's settings %s into their folder (EXDEV), so they were copied there and the original removed"

    def test_the_harness_settings_are_copied_into_their_folder_whole_and_the_original_removed(self):
        new = self.settings()
        os.chmod(new, 0o640)
        os.utime(new, (1000000000, 1000000000))
        (self.configs / "task_config.yaml").write_text("the settings that were there")
        results, said = self.inside("results['settings'] = attempt(os.replace, %r, %r)\n" % (str(new), str(self.configs / "task_config.yaml")))
        self.assertEqual(results, {"settings": "done"})
        found = os.stat(self.configs / "task_config.yaml")
        self.assertEqual(((self.configs / "task_config.yaml").read_text(), stat.S_IMODE(found.st_mode), int(found.st_mtime)), ("new settings", 0o640, 1000000000))
        # Nothing else is there: the original is gone, and no copy under another name.
        self.assertEqual(sorted(str(path.relative_to(self.work)) for path in self.work.rglob("*")), ["harness", "harness/configs", "harness/configs/.task-config-ab12", "harness/configs/task_config.yaml"])
        self.assertEqual(said, [self.SAID % new])
        # However the same move is written: with `os.rename`, with names in bytes or as paths, from another folder, or through a link to the pass's folder.
        (self.work.parent / "link").symlink_to(self.work)
        through = self.work.parent / "link/harness/configs"
        for number, move in enumerate(("os.rename(%r, %r)" % (str(self.settings("1", ".task-config-1")), str(self.configs / "task_config.yaml")),
                                       "os.replace(%r, %r)" % (os.fsencode(self.settings("2", ".task-config-2")), os.fsencode(self.configs / "task_config.yaml")),
                                       "os.replace(Path(%r), Path(%r))" % (str(self.settings("3", ".task-config-3")), str(self.configs / "task_config.yaml")),
                                       "(os.chdir(%r), os.replace('.task-config-4/task_config.yaml', 'task_config.yaml'))" % str(self.settings("4", ".task-config-4").parent.parent),
                                       "os.replace(%r, %r)" % (str(through / self.settings("5", ".task-config-5").parent.name / "task_config.yaml"), str(through / "task_config.yaml"))), 1):
            with self.subTest(move=move):
                results, said = self.inside("results['settings'] = attempt(lambda: %s)\n" % move)
                self.assertEqual((results, (self.configs / "task_config.yaml").read_text(), len(said)), ({"settings": "done"}, str(number), 1), said)
                self.assertEqual(sorted(path.name for path in self.configs.iterdir() if path.name.startswith(".copied")) + sorted(path.name for path in (self.configs / (".task-config-%d" % number)).iterdir()), [])

    def test_every_other_move_is_refused_as_the_kernel_refuses_it_and_nothing_is_copied_or_removed(self):
        """Two reviews' point: the first version of the lines copied whatever the kernel would not move, among it a row of grades onto another one."""
        outside = self.work.parent / "outside"
        for folder in ("one", "two", "harness/reviews/.new", "harness/logs/.task-config-ab12", "harness/configs/.task-config-ab12", "harness/configs/staging", "harness/configs/.task-config-deep/deeper",
                       "harness/configs/.task-config-folder/task_config.yaml", "elsewhere/configs"):
            (self.work / folder).mkdir(parents=True)
        outside.mkdir()
        for name, text in (("one/summary.txt", "a summary"), ("harness/reviews/.new/row.jsonl", "a new row"), ("harness/reviews/row.jsonl", "the row that is there"),
                           ("harness/logs/.task-config-ab12/task_config.yaml", "settings of something else"), ("harness/logs/task_config.yaml", "the log's own"),
                           ("harness/configs/.task-config-ab12/other.yaml", "another file"), ("harness/configs/.task-config-ab12/task_config.yaml", "new settings"),
                           ("harness/configs/staging/task_config.yaml", "from a folder of another name"), ("harness/configs/.task-config-deep/deeper/task_config.yaml", "from too deep"),
                           ("elsewhere/configs/task_config.yaml", "settings of another pass"), ("../outside/task_config.yaml", "from outside")):
            (self.work / name).write_text(text)
        (self.configs / ".task-config-link").symlink_to(outside)  # a link where the temporary folder would be
        (self.configs / ".task-config-file").mkdir()
        (self.configs / ".task-config-file/task_config.yaml").symlink_to(outside / "task_config.yaml")  # a link where the settings would be
        configs = "harness/configs/"
        moves = {"between two other folders": ("one/summary.txt", "two/summary.txt"),
                 "a row onto the row that is there": ("harness/reviews/.new/row.jsonl", "harness/reviews/row.jsonl"),
                 "the same names in another folder": ("harness/logs/.task-config-ab12/task_config.yaml", "harness/logs/task_config.yaml"),
                 "another file from the temporary folder": (configs + ".task-config-ab12/other.yaml", configs + "other.yaml"),
                 "the settings under another name": (configs + ".task-config-ab12/task_config.yaml", configs + "settings.yaml"),
                 "the settings into another folder": (configs + ".task-config-ab12/task_config.yaml", "harness/logs/task_config.yaml"),
                 "the settings into another pass's folder": (configs + ".task-config-ab12/task_config.yaml", "elsewhere/configs/task_config.yaml"),
                 "from a folder of another name": (configs + "staging/task_config.yaml", configs + "task_config.yaml"),
                 "from a folder below the temporary one": (configs + ".task-config-deep/deeper/task_config.yaml", configs + "task_config.yaml"),
                 "from outside the settings folder": ("elsewhere/configs/task_config.yaml", configs + "task_config.yaml"),
                 "through a link in place of the temporary folder": (configs + ".task-config-link/task_config.yaml", configs + "task_config.yaml"),
                 "a link in place of the settings": (configs + ".task-config-file/task_config.yaml", configs + "task_config.yaml"),
                 "a folder in place of the settings": (configs + ".task-config-folder/task_config.yaml", configs + "task_config.yaml"),
                 "a whole folder": (configs + ".task-config-ab12", "one/.task-config-ab12")}
        before = everything(self.work.parent)
        results, said = self.inside("moves = %r\nfor name, (source, target) in moves.items():\n    results[name] = attempt(os.replace, source, target)\n"
                                    "here = os.open('.', os.O_RDONLY)\n"
                                    "results['named beside an open folder'] = attempt(os.replace, %r, %r, src_dir_fd=here, dst_dir_fd=here)\n"
                                    "results['in one folder'] = attempt(os.rename, 'one/summary.txt', 'one/renamed.txt'); os.rename('one/renamed.txt', 'one/summary.txt')\n"
                                    % (moves, str(self.configs / ".task-config-ab12/task_config.yaml"), str(self.configs / "task_config.yaml")))
        self.assertEqual(results, {**{name: "OSError:EXDEV" for name in moves}, "named beside an open folder": "OSError:EXDEV", "in one folder": "done"})
        self.assertEqual(everything(self.work.parent), before)  # every file where it was and as it was, and nothing new
        self.assertEqual(said, [])
        # Where the settings that are there are a folder or a link, the kernel's refusal stands too.
        for kind in ("folder", "link"):
            target = self.configs / "task_config.yaml"
            target.mkdir() if kind == "folder" else target.symlink_to(outside / "task_config.yaml")
            before = everything(self.work.parent)
            results, said = self.inside("results['onto'] = attempt(os.replace, %r, %r)\n" % (str(self.configs / ".task-config-ab12/task_config.yaml"), str(target)))
            self.assertEqual((results, said, everything(self.work.parent)), ({"onto": "OSError:EXDEV"}, [], before), kind)
            target.rmdir() if kind == "folder" else target.unlink()

    def test_a_copy_that_fails_leaves_the_settings_that_were_there_and_the_new_ones_as_they_were(self):
        new, target = self.settings("new settings " * 8192), self.configs / "task_config.yaml"
        target.write_text("the settings that were there")
        move = "attempt(os.replace, %r, %r)" % (str(new), str(target))
        before = everything(self.work)
        # Halfway: the copy may not grow past 4096 bytes, and the new settings are longer.
        results, said = self.inside("import resource\nsoft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)\nresource.setrlimit(resource.RLIMIT_FSIZE, (4096, hard))\n"
                                    "results['halfway'] = %s\nresource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))\n" % move)
        self.assertEqual((results, said, everything(self.work)), ({"halfway": "OSError:EFBIG"}, [], before))
        # The copy is whole, and cannot be moved onto the settings that are there.
        results, said = self.inside("results['not put in place'] = %s\n" % move, before=(
            "def _no_place(real):\n    def move(src, dst, **named):\n        if os.path.basename(os.fsdecode(src)).startswith('.copied-'):\n            raise PermissionError(errno.EACCES, 'no', src)\n"
            "        return real(src, dst, **named)\n    return move\nos.rename, os.replace = _no_place(os.rename), _no_place(os.replace)\n"))
        self.assertEqual((results, said, everything(self.work)), ({"not put in place": "PermissionError:EACCES"}, [], before))
        # The new settings are gone when the copy is about to read them: the settings that were there stay, and nothing else is left.
        results, said = self.inside("results['gone'] = %s\n" % move, before=(
            "def _gone(real):\n    def opened(path, flags, *given, **named):\n        if os.fsdecode(path) == %r:\n            os.unlink(path)\n        return real(path, flags, *given, **named)\n"
            "    return opened\nos.open = _gone(os.open)\n" % str(new)))
        self.assertEqual((results, said), ({"gone": "FileNotFoundError:ENOENT"}, []))
        self.assertEqual(everything(self.work), {name: found for name, found in before.items() if name != str(new.relative_to(self.work))})

    def test_settings_that_are_in_place_stay_there_if_the_original_cannot_be_removed(self):
        """The one failure after which things are not as they were: the new settings are in place, whole, and the error is raised."""
        new, target = self.settings(), self.configs / "task_config.yaml"
        target.write_text("the settings that were there")
        results, said = self.inside("results['kept'] = attempt(os.replace, %r, %r)\n" % (str(new), str(target)), before=(
            "def _kept(real):\n    def unlink(path, **named):\n        if os.fsdecode(path) == %r:\n            raise PermissionError(errno.EPERM, 'no', path)\n        return real(path, **named)\n"
            "    return unlink\nos.unlink = _kept(os.unlink)\n" % str(new)))
        self.assertEqual((results, said, target.read_text(), new.read_text(), sorted(path.name for path in self.configs.iterdir())),
                         ({"kept": "PermissionError:EPERM"}, [], "new settings", "new settings", [".task-config-ab12", "task_config.yaml"]))

    def test_on_a_kernel_that_moves_files_the_lines_change_nothing(self):
        new = self.settings()
        (self.work / "one").mkdir()
        (self.work / "two").mkdir()
        (self.work / "one/summary.txt").write_text("a summary")
        before = os.stat(new).st_ino
        results, said = self.inside("results['settings'] = attempt(os.replace, %r, %r)\nresults['another'] = attempt(os.rename, 'one/summary.txt', 'two/summary.txt')\n"
                                    "results['a folder'] = attempt(os.rename, 'one', 'two/one')\n" % (str(new), str(self.configs / "task_config.yaml")), kernel="")
        self.assertEqual((results, said, os.stat(self.configs / "task_config.yaml").st_ino), ({"settings": "done", "another": "done", "a folder": "done"}, [], before))  # the same file, moved and not copied

    def test_only_the_lanes_own_way_of_starting_the_harness_is_taken_and_the_lines_are_told_the_pass_s_settings_folder(self):
        python, configs = "/h/venv/bin/python", Path("/w/harness/configs")
        self.assertEqual(sandbox._start_copying([python, "-I", "-m", "evalscope.cli.cli", "eval", "--model", "m"], configs),
                         [python, "-I", "-c", sandbox._COPIES_INSTEAD + sandbox._THEN_THE_HARNESS, "/w/harness/configs", "evalscope.cli.cli", "eval", "--model", "m"])
        for other in ([python, "-I", "-c", "pass"], [python, "-m", "evalscope.cli.cli"], [python, "-I", "-m"], [python, "script.py"]):
            with self.assertRaisesRegex(lane.HarnessError, "not started as a Python module"):
                sandbox._start_copying(other, configs)
        # The real command of a LiveCodeBench pass is of that form, and the folder that the lines are told is `configs` in the working folder that the command names.
        panel = lcb.part(lane.load_panel("livecodebench-v6-30-v1"), 0)
        request = {"protocol": "paired_v1", "model": {"label": "m"}, "server": {"model_name": "m"}, "limits": {"output_tokens_per_item": 256, "request_timeout_seconds": 30}}
        place = {"work": Path("/w")}
        command = lane.harness_command(Path("/h"), request, panel, "http://127.0.0.1:8000/v1", Path("/d"), place["work"] / "harness")
        started = sandbox._start_copying(command, sandbox._settings_folder(place))
        self.assertEqual((started[4], started[5:]), (os.path.join(command[command.index("--work-dir") + 1], "configs"), command[3:]))
        # The names that the lines look for are the ones EvalScope 1.16.0 uses (config.py, dump_yaml), and the lines are the same for every pass.
        self.assertEqual((sandbox._SETTINGS, sandbox._TEMPORARY), ("task_config.yaml", ".task-config-"))
        self.assertNotIn("/w/harness", sandbox._COPIES_INSTEAD)

    def test_the_harness_started_by_these_lines_is_the_main_program_as_python_m_starts_it(self):
        """What a program sees of how it was started, and what a process sees that it starts afresh, as the benchmark's runner starts a program's: that one has the kernel's own way of moving."""
        try:
            command = harness_with_a_stand_in(self.work.parent)
        except Exception as error:  # a Python without the means to make an environment
            self.skipTest("cannot make a Python environment here: %s" % error)
        seen = []
        for name, words in (("plain", command), ("copying", sandbox._start_copying(command, self.work.parent / "copying/configs"))):
            done = subprocess.run([*words, str(self.work.parent / name), "http://127.0.0.1:8000/v1"], cwd=str(self.work), capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr[-800:])
            seen.append(json.loads((self.work.parent / name / "reviews/m/live_code_bench_v6.jsonl").read_text()))
        plain, copying = seen
        self.assertEqual((plain["own_move_is_the_kernels"], copying["own_move_is_the_kernels"]), (True, False))
        self.assertEqual({key: value for key, value in copying.items() if key != "own_move_is_the_kernels"}, {key: value for key, value in plain.items() if key != "own_move_is_the_kernels"})
        self.assertEqual((plain["name"], plain["spec"], plain["main"], plain["argv"], plain["isolated"], plain["a_program_s_move_is_the_kernels"], plain["settings"], plain["left"], plain["another_move"]),
                         ("__main__", "ig_stand_in", "ig_stand_in", ["ig_stand_in.py", "http://127.0.0.1:8000/v1"], 1, [True], "settings", ["task_config.yaml"], ["moved", ["two/summary.txt"]]))


@unittest.skipUnless(sys.platform.startswith("linux"), "needs Linux's own sandbox: user namespaces and Landlock")
class LinuxPassTests(unittest.TestCase):
    """A whole grading pass in Linux's own sandbox, the real one at its full level, with a stand-in for the harness that this test wrote.

    Once with this kernel's own Landlock, and once held to the rights of Landlock version 1, which is what Linux 5.13 to 5.18 has (Ubuntu 22.04
    as shipped): a kernel answers a set of rules without the right to move between folders as version 1 answers every set. Skipped where the
    machine refuses the full level, as Ubuntu 23.10 and later do as shipped, and the inside of an ordinary container. With
    INFERGRADE_CONFINE_EXPECT=full, as test_confine_linux.py takes it, a machine that refuses the full level fails these tests.
    """

    @classmethod
    def setUpClass(cls):
        works, why = sandbox.confine_linux.available()
        if not works and os.environ.get("INFERGRADE_CONFINE_EXPECT") == "full":
            raise AssertionError("the full level of Linux's own sandbox must work here: %s" % why)
        if not works:
            raise unittest.SkipTest("the full level of Linux's own sandbox does not work on this machine: %s" % why)
        cls.abi = sandbox.confine_linux.landlock_abi()[0]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        self.private, self.home = self.top / "private", self.top / "home"
        self.private.mkdir()
        self.home.mkdir()
        try:
            self.command = harness_with_a_stand_in(self.home)
        except Exception as error:
            self.skipTest("cannot make a Python environment here: %s" % error)
        self.panel = {"panel_id": "p", "benchmark": "live_code_bench", "item_ids": ["a", "b"], "sent_sha256": ["0" * 64, "1" * 64]}
        (self.private / sandbox.REPLIES).write_text("".join(json.dumps({"sent_sha256": said, "seconds": 1, "response": {"id": name, "choices": [{"message": {"content": "reply to " + name}}]}}) + "\n"
                                                              for name, said in zip(self.panel["item_ids"], self.panel["sent_sha256"])))
        for patcher in (mock.patch.object(sandbox, "kind", return_value=sandbox.LINUX), mock.patch.object(sandbox, "_write_parts")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def as_version_1(self):
        """Hold the sandbox to the rights of Landlock version 1, for the test's own process and for the wrapper that it starts."""
        wrapper, real = self.top / "as_version_1.py", sandbox.confine_linux.command_prefix
        wrapper.write_text("import sys\nsys.path.insert(0, %r)\nimport confine_linux\nreal = confine_linux.landlock_abi\n"
                           "confine_linux.landlock_abi = lambda: (min(real()[0], 1), real()[1])\nsys.exit(confine_linux.main())\n" % str(Path(sandbox.confine_linux.__file__).parent))

        def prefix(*given, **named):
            words = real(*given, **named)
            self.assertEqual(words[2], os.path.abspath(sandbox.confine_linux.__file__))
            return [*words[:2], str(wrapper), *words[3:]]
        for patcher in (mock.patch.object(sandbox.confine_linux, "command_prefix", side_effect=prefix), mock.patch.object(sandbox.confine_linux, "landlock_abi", return_value=(1, ""))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def grade(self):
        def command(home, request, panel, base, dataset, work):
            return [*self.command, str(work), base]
        with mock.patch.object(lane, "harness_command", side_effect=command), mock.patch.object(lane, "leashed", wraps=lane.leashed) as started, mock.patch("builtins.print"):
            reason = sandbox.grade(self.home, self.private, self.panel, "m", {}, self.private / "harness", lambda process: process.wait(300) and None)
        log = (self.private / sandbox.LOG).read_text() if (self.private / sandbox.LOG).exists() else ""
        rows = [json.loads(path.read_text()) for path in sorted((self.private / "harness").glob("*/reviews/m/live_code_bench_v6.jsonl"))]
        return reason, started.call_args.args[0], log, rows

    COPIED = r"infergrade: the kernel refused to move the harness's settings \S+/work/harness/configs/\.task-config-\w+/task_config\.yaml into their folder \(EXDEV\), so they were copied there and the original removed"

    def test_a_pass_on_this_kernel(self):
        copies = self.abi == 1  # a machine with Linux 5.13 to 5.18 is the real thing
        moves = "copied_where_the_kernel_refuses" if copies else "moved_by_the_kernel"
        self.assertEqual(sandbox.ready(self.home, self.private), {"kind": "linux_confine", "landlock_abi": self.abi, "moves_between_folders": moves})
        self.assertEqual(sandbox.verified(self.top, self.home)["sandbox"].get("moves_between_folders"), "copied_where_the_kernel_refuses" if copies else None)
        reason, command, log, rows = self.grade()
        self.assertIsNone(reason, log[-1200:])
        another = ["EXDEV", ["one/summary.txt"]] if copies else ["moved", ["two/summary.txt"]]  # a move that is not of the settings is the kernel's to make or to refuse
        self.assertEqual([(row["settings"], row["left"], row["own_move_is_the_kernels"], row["another_move"], row["a_program_s_move_is_the_kernels"], row["name"], row["spec"]) for row in rows],
                         [("settings", ["task_config.yaml"], not copies, another, [True], "__main__", "ig_stand_in")] * 2)
        self.assertEqual((len(re.findall(self.COPIED, log)), command[command.index("--", command.index("--") + 1) + 2:][:2] == ["-I", "-m"]), (2 if copies else 0, not copies))
        self.assertEqual(sorted(os.listdir(self.private)), ["grading.log", "harness", "replies.jsonl"])

    def test_a_pass_where_the_kernel_moves_nothing_between_folders(self):
        """Ubuntu 22.04 as shipped. The trial before the first LiveCodeBench question passes, the harness saves its settings, and each copy is in the pass's log."""
        self.as_version_1()
        self.assertEqual(sandbox.ready(self.home, self.private), {"kind": "linux_confine", "landlock_abi": 1, "moves_between_folders": "copied_where_the_kernel_refuses"})
        self.assertEqual(sandbox.verified(self.top, self.home)["sandbox"]["moves_between_folders"], "copied_where_the_kernel_refuses")
        reason, command, log, rows = self.grade()
        self.assertIsNone(reason, log[-1200:])
        # The harness's settings were copied into place. Its other move between two folders was refused by the kernel, and the file is where it was. The process that
        # it started afresh, as the benchmark's runner starts a program's, has the kernel's own way and nothing of ours.
        self.assertEqual([(row["settings"], row["left"], row["own_move_is_the_kernels"], row["another_move"], row["a_program_s_move_is_the_kernels"], row["name"], row["spec"], row["isolated"]) for row in rows],
                         [("settings", ["task_config.yaml"], False, ["EXDEV", ["one/summary.txt"]], [True], "__main__", "ig_stand_in", 1)] * 2)
        self.assertEqual((len(re.findall(self.COPIED, log)), log.count("infergrade:")), (2, 2))  # one copy for each problem, and nothing else was copied
        self.assertNotIn("Invalid cross-device link", log)
        self.assertEqual(sorted(os.listdir(self.private)), ["grading.log", "harness", "replies.jsonl"])

    def test_without_the_copying_that_kernel_fails_every_problem_and_the_trial_says_so_before_any_livecodebench_question(self):
        """What Runner 0.4.4 did there: every LiveCodeBench question was asked, and then no problem had a grade."""
        self.as_version_1()
        with mock.patch.object(sandbox, "_copies", return_value=False):
            reason, _command, log, rows = None, None, "", []
            with mock.patch.object(sandbox, "_try"):  # as before the trial saved any settings
                reason, _command, log, rows = self.grade()
            self.assertEqual((reason, rows), ("grading_failed", []))
            self.assertEqual(log.count("OSError: [Errno 18] Invalid cross-device link"), 2)
            # Now the trial finds it, and names the kernel's word and the other way.
            with self.assertRaises(lane.HarnessError) as refused:
                sandbox.ready(self.home, self.private)
            for words in ("does not let the harness save its settings the way it does", "Invalid cross-device link", "This kernel reports Landlock version 1", "INFERGRADE_LIVECODEBENCH_SANDBOX=docker"):
                self.assertIn(words, str(refused.exception))
        self.assertEqual(sorted(os.listdir(self.private)), ["grading.log", "replies.jsonl"])

    def test_the_trial_refuses_copying_that_does_more_than_save_the_settings_or_that_harms_them(self):
        """In the real sandbox held to version 1: lines that copy whatever the kernel will not move, and lines that write onto the settings that are there."""
        self.as_version_1()
        for lines, said in ((WIDE, "a move that is not of the harness's settings was not refused as the kernel refuses it"),
                            (ONTO_THE_TARGET, "a copy of the settings that failed halfway did not leave both files as they were")):
            with self.subTest(said=said), mock.patch.object(sandbox, "_COPIES_INSTEAD", lines), self.assertRaises(lane.HarnessError) as refused:
                sandbox.ready(self.home, self.private)
            self.assertIn(said, str(refused.exception))
            self.assertIn("INFERGRADE_LIVECODEBENCH_SANDBOX=docker", str(refused.exception))
            self.assertEqual(sorted(os.listdir(self.private)), ["replies.jsonl"])


class RepeatingServerTests(unittest.TestCase):
    """The file that runs inside the sandbox, beside the harness."""

    def setUp(self):
        self.path = lane._resources() / "livecodebench/replay_and_grade.py"
        spec = importlib.util.spec_from_file_location("replay_and_grade", self.path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_it_names_a_question_as_the_lane_does(self):
        for messages in (QUESTION, QUESTION + [{"role": "assistant", "content": "x"}], [{"role": "user", "content": [{"type": "text", "text": "ä\u2028"}]}]):
            self.assertEqual(self.module.digest(messages), lcb.sent_digest(messages))

    def test_it_repeats_a_kept_answer_word_for_word_and_knows_no_other_question(self):
        server = self.module.server({lcb.sent_digest(QUESTION): ANSWER}, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = "http://127.0.0.1:%d/v1" % server.server_address[1]
        self.assertEqual(post(base, {"model": "m", "messages": QUESTION, "max_tokens": 5}), (200, ANSWER))
        for body in ({"messages": [QUESTION[0], {"role": "user", "content": "another"}]}, {"messages": "x"}, b"not json"):
            with self.subTest(body=body):
                self.assertEqual(post(base, body)[0], 404)

    def test_it_runs_the_command_beside_the_server_and_ends_as_the_command_does(self):
        with tempfile.TemporaryDirectory() as folder:
            replies, port = Path(folder) / "replies.json", lane._free_port()
            replies.write_text(json.dumps({lcb.sent_digest(QUESTION): ANSWER}))
            asks = ("import json,sys,urllib.request as u\n"
                    "o=u.build_opener(u.ProxyHandler({}))\n"
                    "r=json.load(o.open(u.Request('http://127.0.0.1:%d/v1/chat/completions',json.dumps({'messages':%r}).encode(),{'Content-Type':'application/json'})))\n"
                    "sys.exit(7 if r['usage']['completion_tokens']==7 else 1)" % (port, QUESTION))
            done = subprocess.run([sys.executable, "-I", str(self.path), str(replies), str(port), "--", sys.executable, "-I", "-c", asks], capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 7, done.stderr)
            usage = subprocess.run([sys.executable, "-I", str(self.path), str(replies)], capture_output=True, text=True, timeout=60)
            self.assertEqual(usage.returncode, 1)
        source = self.path.read_text()
        self.assertNotIn("infergrade", [line.split()[1].split(".")[0] for line in source.splitlines() if line.startswith(("import ", "from "))])
