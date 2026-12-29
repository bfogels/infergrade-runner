"""Accounting and timing rules, then real AIPerf against a stand-in server (opt-in).

Opt-in tests need `infergrade public-benchmark prepare` and INFERGRADE_TEST_PUBLIC_HARNESS=1.
No model runs, so no time here says anything about a model.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from infergrade import endpoint_performance as perf
from infergrade import public_harness as lane
from test_public_harness import make_request

REQUEST = {"workload": "short-chat-30-v1", "model": {"label": "m"}, "server": {}, "load": {"requests_per_level": 0}, "reply": {"max_tokens": 64, "thinking": False}, "limits": {"request_timeout_seconds": 5}}


def performance_request(work, requests=6, levels=(1, 2), target=2000, thinking=False, **behavior):
    lane_request = make_request(work, **behavior)
    return {"request_version": perf.REQUEST_VERSION, "workload": "short-chat-30-v1", "model": lane_request["model"],
            "server": lane_request["server"], "load": {"concurrency": list(levels), "requests_per_level": requests},
            "reply": {"max_tokens": 64, "thinking": thinking}, "first_answer_target_ms": target,
            "limits": {"wall_seconds": 60, "request_timeout_seconds": 20}}


def document_request(work, **options):
    request = performance_request(work, **options)
    return dict(request, workload=perf.DOCUMENTS, server=dict(request["server"], context_tokens=8192))


class ValidationTests(unittest.TestCase):
    def test_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            good = performance_request(Path(temporary))
            perf.validate_request(good)
            for path, value in ((("load", "concurrency"), [2, 1]), (("load", "concurrency"), []), (("load", "concurrency"), [1, 99]),
                                (("load", "requests_per_level"), 1), (("load", "extra"), 1), (("reply", "thinking"), "yes"),
                                (("workload",), "mine"), (("first_answer_target_ms",), 0), (("limits", "wall_seconds"), 1),
                                (("server", "gpu_layers"), -1), (("simulate",), True),
                                (("server",), {"mode": "attach", "url": "http://127.0.0.1:8000", "model_name": "m"})):
                request = copy.deepcopy(good)
                node = request
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.subTest(path=path, value=value), self.assertRaises(lane.HarnessError):
                    perf.validate_request(request)

    def test_a_run_starts_beside_another_model_server_only_when_told(self):
        """On a shared machine every run was refused, though the benchmark lane it builds on can start beside others."""
        class Reached(Exception):
            pass

        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            request = performance_request(work, requests=2, levels=(1,))
            sample = {"system": "Linux", "pressure_level": None}
            with mock.patch.object(lane, "verify_prepared", return_value={}), mock.patch.object(lane, "machine_sample", return_value=sample), \
                    mock.patch.object(lane, "competing_benchmark", return_value=True), mock.patch.object(lane, "read_rows", side_effect=Reached):
                with self.assertRaisesRegex(lane.HarnessError, "not started: another local model server or benchmark is running"):
                    perf.run(request, work / "alone", work / "cache")
                with self.assertRaises(Reached):  # past the check, at the first thing that needs the prepared harness
                    perf.run(request, work / "beside", work / "cache", beside_others=True)
                # Memory pressure is no other run: it still refuses.
                with mock.patch.object(lane, "machine_sample", return_value={"system": "Darwin", "pressure_level": 2}), \
                        self.assertRaisesRegex(lane.HarnessError, "memory pressure"):
                    perf.run(request, work / "pressed", work / "cache", beside_others=True)

    def test_document_requests_come_in_threes(self):
        with tempfile.TemporaryDirectory() as temporary:
            good = document_request(Path(temporary), requests=12, levels=(1, 4))
            perf.validate_request(good)
            for requests in (13, 9, 93):  # not whole conversations, fewer conversations than the load, more than there are
                with self.subTest(requests=requests), self.assertRaisesRegex(lane.HarnessError, "multiple of 3"):
                    perf.validate_request(dict(good, load=dict(good["load"], requests_per_level=requests)))
            with self.assertRaisesRegex(lane.HarnessError, "6144 plus"):
                perf.validate_request(dict(good, server=dict(good["server"], context_tokens=6144 + 63)))

    def test_requests_carry_the_plain_greedy_sampler(self):
        body = perf.request_body({"workload": "short-chat-30-v1", "reply": {"max_tokens": 9, "thinking": True}})
        self.assertEqual((body["temperature"], body["max_tokens"], body["repeat_penalty"], body["samplers"]), (0.0, 9, 1.0, ["temperature"]))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertNotEqual(body.get("cache_prompt"), True)
        self.assertTrue(perf.request_body({"workload": perf.DOCUMENTS, "reply": {"max_tokens": 9, "thinking": False}})["cache_prompt"])


class DocumentTests(unittest.TestCase):
    SPEC = {"conversation_ids": ["a", "b"]}

    def dataset(self, speakers=("user", "agent", "user", "agent", "user")):
        said = [{"speaker": who, "text": "%s%d" % (who, n)} for n, who in enumerate(speakers)]
        return [{"conversation_id": chat, "turn": str(turn), "contexts": [{"text": "%s-doc%d-%d" % (chat, turn, n)} for n in range(2)], "input": said[:2 * turn - 1]}
                for chat in "ab" for turn in (1, 2, 3)]

    def test_a_follow_up_extends_the_first_request_and_fresh_documents_do_not(self):
        chats = perf.conversations(self.SPEC, self.dataset(), 2, "salt")
        first, follow_up, fresh = chats[0]
        mark = first[0]["content"].split("\n\n")[0]
        self.assertRegex(mark, "^[0-9a-f]{16}$")
        self.assertEqual(first, [{"role": "user", "content": mark + "\n\na-doc1-0\n\na-doc1-1\n\nuser0"}])
        self.assertEqual(follow_up, first + [{"role": "assistant", "content": "agent1"}, {"role": "user", "content": "user2"}])
        self.assertEqual([part["role"] for part in fresh], ["user", "assistant", "user", "assistant", "user"])
        self.assertIn("a-doc3-0\n\na-doc3-1\n\nuser0", fresh[0]["content"])
        marks = {messages[0]["content"][:16] for salt in ("salt", "other") for chat in perf.conversations(self.SPEC, self.dataset(), 2, salt) for messages in chat}
        self.assertEqual(len(marks), 8, "another conversation, other documents or another level must never share a beginning")
        self.assertEqual(len(perf.conversations(self.SPEC, self.dataset(), 1, "salt")), 1)
        with self.assertRaisesRegex(lane.HarnessError, "unexpected shape"):
            perf.conversations(self.SPEC, self.dataset(("user", "user", "agent", "agent", "user")), 2, "salt")

    def test_requests_are_found_by_conversation_and_turn_not_by_sending_order(self):
        def read(*places):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "x.jsonl"
                path.write_text("".join(json.dumps({"metadata": {"benchmark_phase": "profiling", "session_num": n, "conversation_id": chat, "turn_index": turn}}) + "\n"
                                        for n, (chat, turn) in enumerate(places)))
                return {number: row["metadata"]["session_num"] for number, row in perf._by_request(path, 6, 3).items()}
        self.assertEqual(read(("chat-1", 0), ("chat-0", 0), ("chat-1", 1), ("chat-0", 2)), {3: 0, 0: 1, 4: 2, 2: 3})
        for bad in ([("chat-0", 1)] * 2, [("chat-2", 0)], [("chat-0", 3)], [("chat-0", None)], [(None, 0)], [("mine", 0)]):
            with self.subTest(bad=bad), self.assertRaisesRegex(lane.HarnessError, "twice, or one that was never scheduled"):
                read(*bad)

    def test_a_long_level_shows_a_server_that_slows_down(self):
        rows = [{"request": n, "kind": perf.KINDS[n % 3], "outcome": "answered", "finish_reason": "stop", "first_answer_ms": 500.0 if n < 180 else 3000.0, "total_ms": 4000.0,
                 "started_ns": 10**18 + n * 10**9, "ended_ns": 10**18 + n * 10**9 + 4 * 10**9} for n in range(270)]
        rounds = perf.by_round(rows, 2000, False)
        self.assertEqual([(part["scheduled"], part["on_time"], part["first_answer_ms"]["p95"]) for part in rounds], [(90, 90, 500.0), (90, 90, 500.0), (90, 0, 3000.0)])
        self.assertEqual((rounds[1]["started_ns"], rounds[1]["ended_ns"]), (rows[90]["started_ns"], rows[179]["ended_ns"]))
        self.assertIsNone(perf.by_round(rows[:90], 2000, False))
        self.assertIsNone(perf.by_round([{**row, "kind": None} for row in rows], 2000, False))

    def test_the_rule_for_a_slower_last_round(self):
        def part(p50, p95, finished=1000.0, share=1.0):
            return {"first_answer_ms": {"p50": p50, "p95": p95}, "finished_ms": {"p50": finished, "p95": finished}, "on_time_share": share}

        self.assertIsNone(perf.slower_at_the_end([part(100, 200)]))
        self.assertIsNone(perf.slower_at_the_end([part(100, 200), part(150, 400, 1500, 0.95)]))  # at every limit, not over it
        for last, said in ((part(151, 200), "median first answer 151 ms"), (part(100, 401), "95th percentile"), (part(100, 200, 1501), "median finished reply"),
                           (part(100, 200, share=0.94), "94% on time, against 100%"), ({**part(100, 200), "first_answer_ms": None}, "no first answer")):
            with self.subTest(said=said):
                self.assertIn(said, perf.slower_at_the_end([part(100, 200), part(100, 200), last]))

    def test_failed_requests_and_one_kind_slowing_down_are_named(self):
        def level(rows):
            return perf.by_round(rows, None, False)

        good = [{"request": n, "kind": perf.KINDS[n % 3], "outcome": "answered", "finish_reason": "stop", "first_answer_ms": 30.0, "total_ms": 400.0,
                 "started_ns": 10**9 * n + 1, "ended_ns": 10**9 * (n + 1)} for n in range(270)]
        self.assertIsNone(perf.slower_at_the_end(level(good)))
        failing = [dict(row, outcome="failed", first_answer_ms=None) if row["request"] >= 180 and row["request"] % 3 != 0 else row for row in good]
        said = perf.slower_at_the_end(level(failing))
        self.assertIn("30 of 90 answered, against 90 of 90", said)
        self.assertIn("median first answer has none", said)
        lost_reuse = [dict(row, first_answer_ms=1400.0, total_ms=1800.0) if row["request"] >= 180 and row["kind"] == "follow_up" else row for row in good]
        self.assertIn("median first answer of follow-up questions 1400 ms, against 30 ms in the first", perf.slower_at_the_end(level(lost_reuse)))
        self.assertNotIn("median first answer 1400", perf.slower_at_the_end(level(lost_reuse)))  # the level's own median hides it

    def test_a_prompt_the_server_counted_far_shorter_is_named(self):
        known = perf.known_lengths(perf.DOCUMENTS)["lengths"]
        self.assertEqual(len(known), 90)
        rows = [{"request": n, "outcome": "answered", "prompt_tokens": known[n] + 40} for n in range(6)]
        self.assertEqual(perf.shortened_prompts(rows, perf.DOCUMENTS), 0)
        rows[4]["prompt_tokens"] = int(0.79 * known[4])
        self.assertEqual(perf.shortened_prompts(rows, perf.DOCUMENTS), 1)
        contracts = perf.known_lengths("contract-chat-30-8k-v1")["lengths"]
        wordy = [{"request": n, "outcome": "answered", "prompt_tokens": int(1.2 * contracts[n])} for n in range(90)]
        self.assertEqual(perf.shortened_prompts(wordy, "contract-chat-30-8k-v1"), 0)
        wordy[7]["prompt_tokens"] = int(0.85 * 1.2 * contracts[7])  # a wordier tokenizer would hide this cut from a fixed limit
        self.assertEqual(perf.shortened_prompts(wordy, "contract-chat-30-8k-v1"), 1)
        rows[1]["prompt_tokens"] = None
        self.assertIsNone(perf.shortened_prompts(rows, perf.DOCUMENTS))
        self.assertIsNone(perf.shortened_prompts(rows, "short-chat-30-v1"))
        long = [{"request": n, "outcome": "answered", "prompt_tokens": 10} for n in range(180)]
        self.assertEqual(perf.shortened_prompts(long, "contract-chat-30-4k-v1"), 180)

    def test_each_kind_of_question_is_reported_on_its_own(self):
        rows = [{"request": n, "kind": perf.KINDS[n % 3], "outcome": "answered", "first_answer_ms": 100.0 * (n % 3 + 1), "total_ms": 1000.0, "tokens": 5, "prompt_tokens": 100,
                 "reused_prompt_tokens": 90 if n % 3 == 1 else 0, "separate_thinking": False, "finish_reason": "stop"} for n in range(6)]
        rows[5].update(outcome="failed", first_answer_ms=None)
        found = perf.by_kind(rows, 250, False)
        self.assertEqual([(kind, part["scheduled"], part["first_answer_ms"]["p50"], part["on_time"], part["reused_prompt_tokens"]) for kind, part in found.items()],
                         [("first", 2, 100.0, 2, 0), ("follow_up", 2, 200.0, 2, 180), ("fresh", 2, 300.0, 0, 0)])
        self.assertEqual((found["fresh"]["finished_ms"], found["fresh"]["first_answer_ms"]["p95"]), ({"p50": 1000.0, "p95": None}, None), "a failed request is a miss, not a gap")
        self.assertIsNone(perf.by_kind([{"outcome": "answered"}], None, False))
        self.assertEqual(perf.unexpected_reuse(rows), 0, "a follow-up may reuse, the others may not")
        rows[0]["reused_prompt_tokens"], rows[2]["reused_prompt_tokens"], rows[1]["reused_prompt_tokens"] = 26, 25, None
        self.assertEqual(perf.unexpected_reuse(rows), 1)
        rows[3]["reused_prompt_tokens"] = None
        self.assertIsNone(perf.unexpected_reuse(rows), "a server that does not report reuse was not checked")
        self.assertIsNone(perf.unexpected_reuse([{"kind": "first", "outcome": "missing"}]))


class AccountingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def rows(self, *requests, scheduled=None, duplicate=False):
        """Each request: (events, overrides). Events are (milliseconds, field, text)."""
        request = dict(REQUEST, load={"requests_per_level": scheduled or len(requests)})
        records, raws = [], []
        for number, (events, extra) in enumerate(requests):
            if events is None:
                continue
            meta = {"session_num": number, "x_request_id": "id-%d" % number, "benchmark_phase": "profiling", "request_start_ns": 1 + number * 10 ** 9,
                    "request_end_ns": 1 + number * 10 ** 9 + extra.get("seconds", 1) * 10 ** 9}
            answers = [ms for ms, field, text in events if field == "content" and text]
            metrics = {"request_latency": {"value": 1000.0}}
            if answers:
                metrics["time_to_first_output_token"] = {"value": answers[0] + extra.get("drift", 0)}
            records.append({"metadata": dict(meta, was_cancelled=extra.get("cancelled", False)), "metrics": metrics, "error": extra.get("error")})
            last = {"choices": [{"delta": {}, "finish_reason": extra.get("finish", "stop")}], "usage": extra.get("usage", {"completion_tokens": 2})}
            payload = {"model": "m", **perf.request_body(request), "messages": [{"role": "user", "content": "q%d" % (number % 3)}], **extra.get("payload", {})}
            if extra.get("raw", True):
                raws.append({"metadata": dict(meta, x_request_id=extra.get("raw_id", "id-%d" % number)), "start_perf_ns": 0, "status": extra.get("status", 200), "payload": payload,
                             "responses": [{"perf_ns": ms * 10 ** 6, "packets": [{"value": json.dumps({"choices": [{"delta": {field: text}}]})}]}
                                           for ms, field, text in events] + [{"perf_ns": 1, "packets": [{"value": json.dumps(last)}, {"value": "[DONE]"}]}]})
        records += records[:1] if duplicate else []
        (self.folder / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(records)))
        (self.folder / "profile_export_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raws))
        return perf.account(self.folder, request, [[{"role": "user", "content": "q%d" % n}] for n in range(3)])

    ANSWER = [(0, "content", ""), (200, "content", "Blue")]

    def test_every_request_gets_one_outcome(self):
        rows = self.rows((self.ANSWER, {}), ([(300, "reasoning_content", "hm"), (3000, "content", "Blue")], {}),
                         ([(300, "reasoning_content", "hm")], {}), ([], {}), (self.ANSWER, {"error": {"type": "x"}}),
                         (self.ANSWER, {"status": 500}), (self.ANSWER, {"cancelled": True}), ([(200, "content", "  ")], {}),
                         (self.ANSWER, {"drift": 100}), (None, {}), (self.ANSWER, {"finish": None}), (self.ANSWER, {"finish": "content_filter"}),
                         (self.ANSWER, {"usage": {"completion_tokens": 65}}), (self.ANSWER, {"error": {"type": "x"}, "raw": False}))
        self.assertEqual([row["outcome"] for row in rows], ["answered", "answered", "no_answer", "no_answer", "failed", "failed",
                                                            "failed", "no_answer", "timing_disagrees", "missing", "failed",
                                                            "failed", "failed", "failed"])
        self.assertEqual([row["first_answer_ms"] for row in rows][:3], [200, 3000, None])
        self.assertTrue(rows[1]["separate_thinking"])

    def test_error_or_conflicting_finish_cannot_become_a_fast_answer(self):
        context = {"code": 400, "message": "maximum context length exceeded"}
        error = {"code": 500, "message": "generation failed"}
        literal_text = {"choices": [{"delta": {"content": "an error in the example"}}]}
        cases = [
            ({"error": error}, False, False),
            ({"error": error, "choices": [{"delta": {"content": "failed"}}]}, False, False),
            ({"error": context}, False, True),
            ({"choices": [{"error": context}]}, False, True),
            ({"choices": [{"error": error}]}, False, False),
            (literal_text, True, False),
            ({"choices": [], "usage": {"completion_tokens": 2}}, True, False),
            ({"error": None}, True, False),
        ]
        for finish in ("stop", "length", "error", "content_filter", None):
            cases.append(({"choices": [{"finish_reason": finish}]}, finish in ("stop", None), False))
        for event, allowed, too_long in cases:
            for position in (0, 1):  # before or after the normal stop
                # The literal example counts as ordinary text only before the stop.
                valid = allowed and (position == 0 or event != literal_text)
                with self.subTest(event=event, position=position):
                    def edit(raw, measured):
                        raw["responses"][-1]["packets"].insert(position, {"value": json.dumps(event)})
                    rows = self._edited_stream(edit)
                    self.assertEqual(rows[0]["outcome"], "answered" if valid else "failed")
                    self.assertEqual(rows[0]["first_answer_ms"], 200 if valid else None)
                    self.assertIs(rows[0].get("context_too_small", False), too_long)
                    summary = perf.summarize(rows, 2000)
                    self.assertEqual((summary["scheduled"], summary["on_time"]), (2, 2 if valid else 1))

    def _edited_stream(self, edit):
        self.rows((self.ANSWER, {}), (self.ANSWER, {}))
        paths = [self.folder / name for name in ("profile_export_raw.jsonl", "profile_export.jsonl")]
        raw, measured = [lane._jsonl(path) for path in paths]
        edit(raw[0], measured[-1])  # the fixture writes client records in reverse order
        for path, records in zip(paths, (raw, measured)):
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return perf.account(self.folder, dict(REQUEST, load={"requests_per_level": 2}), [r["payload"]["messages"] for r in raw])

    def test_cancellation_and_overflow_in_either_export_are_misses(self):
        for source in (0, 1):
            for key in ("was_cancelled", "context_overflow_skip"):
                for value in (True, False):
                    with self.subTest(source=source, key=key, value=value):
                        def edit(raw, measured):
                            (raw, measured)[source]["metadata"][key] = value
                        row = self._edited_stream(edit)[0]
                        self.assertEqual(row["outcome"], "failed" if value else "answered")
                        self.assertIs(row.get("context_too_small", False), value and key == "context_overflow_skip")

    def test_named_error_packet_does_not_need_a_json_error_wrapper(self):
        def edit(raw, measured):
            raw["responses"][-1]["packets"].insert(0, {"name": "error", "value": "server unavailable"})
        self.assertEqual(self._edited_stream(edit)[0]["outcome"], "failed")

    def test_sse_error_event_overrides_a_normal_stop(self):
        for event in ("error", "message"):
            with self.subTest(event=event):
                def edit(raw, measured):
                    raw["responses"][-1]["packets"][:0] = [
                        {"name": "event", "value": event},
                        {"name": "data", "value": json.dumps({"message": "overloaded", "code": 503})},
                    ]
                rows = self._edited_stream(edit)
                self.assertEqual(rows[0]["outcome"], "failed" if event == "error" else "answered")
                self.assertEqual(perf.summarize(rows, 2000)["on_time"], 1 if event == "error" else 2)

    def test_context_error_is_not_hidden_by_cancellation_or_a_second_error(self):
        context = {"code": 400, "message": "maximum context length exceeded"}
        for where in ("raw", "response", "packet", "event"):
            def edit(raw, measured):
                measured["metadata"]["was_cancelled"] = True
                response = raw["responses"][-1]
                packet = {"value": json.dumps({"error": {"code": 500}})}
                response["packets"].append(packet)
                if where == "event":
                    packet["value"] = json.dumps({"error": context})
                else:
                    {"raw": raw, "response": response, "packet": packet}[where]["error"] = context
            with self.subTest(where=where):
                row = self._edited_stream(edit)[0]
                self.assertEqual(row["outcome"], "failed")
                self.assertIs(row.get("context_too_small"), True)

    def test_a_stream_cannot_supply_a_missing_answer_or_finish_after_it_ends(self):
        done = {"name": "data", "value": "[DONE]"}
        stop = {"value": json.dumps({"choices": [{"finish_reason": "stop"}]})}
        for early in (done, {"value": "[DONE]"}, stop):
            with self.subTest(early=early):
                def edit(raw, measured):
                    raw["responses"][1]["packets"].insert(0, early)  # before the first visible text
                first, other = self._edited_stream(edit)
                self.assertEqual((first["outcome"], first["first_answer_ms"], other["outcome"]), ("failed", None, "answered"))

        def late_stop(raw, measured):
            raw["responses"][-1]["packets"].insert(0, done)

        def late_text(raw, measured):
            raw["responses"][-1]["packets"].append(raw["responses"][1]["packets"][0])

        for edit in (late_stop, late_text):
            with self.subTest(edit=edit.__name__):
                self.assertEqual(self._edited_stream(edit)[0]["outcome"], "failed")

    def test_a_finished_answer_cannot_resume_before_the_usage_trailer(self):
        for finish, tokens in (("stop", 2), ("length", 64)):
            for done in (True, False):
                for delta in ({"content": "more"}, {"reasoning": "more"}, {"reasoning_content": "more"},
                              {"tool_calls": [{"index": 0}]}, {"function_call": {"name": "tool"}}, {"content": ""}, {}):
                    def edit(raw, measured):
                        events = [{"choices": [{"finish_reason": finish}]}, {"choices": [{"delta": delta}]},
                                  {"choices": [], "usage": {"completion_tokens": tokens}}]
                        raw["responses"][-1:] = [{"perf_ns": i * 10**6, "packets": [{"name": "data", "value": json.dumps(event)}]}
                                                for i, event in enumerate(events, 300)]
                        if done:
                            raw["responses"][-1]["packets"].append({"name": "data", "value": "[DONE]"})

                    with self.subTest(finish=finish, done=done, delta=delta):
                        first, other = self._edited_stream(edit)
                        expected = ("answered", 200) if delta in ({}, {"content": ""}) else ("failed", None)
                        self.assertEqual((first["outcome"], first["first_answer_ms"]), expected)
                        self.assertEqual(other["outcome"], "answered")

    def test_final_text_can_include_the_finish_with_usage_in_a_separate_chunk(self):
        def edit(raw, measured):
            text = raw["responses"][1]["packets"][0]
            event = json.loads(text["value"])
            event["choices"][0]["finish_reason"] = "stop"
            text["value"] = json.dumps(event)
            raw["responses"][-1]["packets"] = [{"value": json.dumps({"choices": [], "usage": {"completion_tokens": 2}})}]

        row = self._edited_stream(edit)[0]
        self.assertEqual((row["outcome"], row["first_answer_ms"], row["tokens"]), ("answered", 200, 2))

    def test_a_repeated_length_finish_still_uses_the_recorded_cap(self):
        for tokens in (2, 64):
            def edit(raw, measured):
                packets = raw["responses"][-1]["packets"]
                finish = {"choices": [{"finish_reason": "length"}], "usage": {"completion_tokens": tokens}}
                packets[:1] = [{"value": json.dumps(finish)}] * 2
            row = self._edited_stream(edit)[0]
            self.assertEqual(row["outcome"], "answered" if tokens == 64 else "failed")
            self.assertEqual(row.get("cut_off_early", False), tokens < 64)

    def test_context_error_from_the_client_stops_only_some_short_workloads(self):
        from infergrade import endpoint_compare
        from test_endpoint_compare import report

        error = {"code": 400, "message": "maximum context length exceeded"}
        rows = self.rows((self.ANSWER, {}), ([], {"error": error}))
        self.assertTrue(rows[1]["context_too_small"])
        self.assertEqual(rows[1]["outcome"], "failed")
        for engine in ("llama.cpp", "vllm"):
            made = report(rows, engine)
            made["request"]["workload"] = REQUEST["workload"]
            made["request"]["body"] = perf.request_body(REQUEST)
            made["levels"][0]["unexpected_reuse"] = None
            if engine == "llama.cpp":
                endpoint_compare.check(made)
            else:
                with self.assertRaisesRegex(lane.HarnessError, "context error"):
                    endpoint_compare.check(made)

    def test_a_two_second_target_fails_an_answer_at_three_seconds(self):
        summary = perf.summarize(self.rows((self.ANSWER, {}), ([(300, "reasoning_content", "hm"), (3000, "content", "Blue")], {})), 2000)
        self.assertEqual((summary["on_time"], summary["on_time_share"], summary["first_answer_ms"]), (1, 0.5, {"p50": 200, "p95": 3000}))

    def test_requests_without_an_answer_are_misses_not_gaps(self):
        summary = perf.summarize(self.rows((self.ANSWER, {}), ([(300, "reasoning_content", "hm")], {}), (self.ANSWER, {"status": 500})), 2000)
        self.assertEqual((summary["on_time"], summary["scheduled"]), (1, 3))
        self.assertEqual(summary["first_answer_ms"], {"p50": None, "p95": None})

    def test_a_reply_cut_off_by_a_full_context_is_a_failure_not_a_fast_answer(self):
        rows = self.rows((self.ANSWER, {"finish": "length", "usage": {"completion_tokens": 2}}), (self.ANSWER, {"finish": "length", "usage": {"completion_tokens": 64}}),
                         (self.ANSWER, {"finish": "length", "usage": {}}), (self.ANSWER, {}), (self.ANSWER, {"usage": {}}))
        summary = perf.summarize(rows, 2000)
        self.assertEqual([row["outcome"] for row in rows], ["failed", "answered", "failed", "answered", "answered"])
        self.assertEqual((summary["cut_off_early"], summary["hit_token_cap"], summary["finished"], summary["finished_ms"]), (2, 1, 2, {"p50": None, "p95": None}))
        self.assertEqual(perf.summarize(rows[3:], 2000)["finished_ms"], {"p50": 1000.0, "p95": 1000.0})

    def test_timing_is_withheld_when_it_cannot_be_trusted(self):
        for request in (([(300, "content", "<think>hm</think>"), (3000, "content", "Blue")], {}), ([(24, "content", "[THINK]hm[/THINK] Blue")], {}),
                        (self.ANSWER, {"drift": 50}), (None, {})):
            summary = perf.summarize(self.rows((self.ANSWER, {}), request), 2000)
            self.assertIsNotNone(summary["withheld"])
            self.assertIsNone(summary["first_answer_ms"])
            self.assertNotIn("on_time", summary)

    def test_blank_lines_are_not_the_first_answer(self):
        rows = self.rows(([(20, "content", "\n\n"), (300, "reasoning_content", "hm"), (3000, "content", "Blue")], {}),
                         ([(20, "content", "\n\n"), (40, "content", "Blue")], {}))
        summary = perf.summarize(rows, 2000, thinking=False)
        self.assertEqual(([row["first_answer_ms"] for row in rows], summary["on_time"], summary["withheld"]), ([3000, 40], 1, None))

    def test_untagged_thinking_is_not_taken_for_an_answer(self):
        """Thinking was requested, the server reports none, and the text may be all thinking."""
        rows = self.rows((self.ANSWER, {"finish": "length", "usage": {"completion_tokens": 64}}))
        self.assertIsNone(perf.summarize(rows, 2000)["withheld"])
        self.assertIn("not reported separately", perf.summarize(rows, 2000, thinking=True)["withheld"])
        self.assertEqual(perf.summarize(rows, 2000)["hit_token_cap"], 1)

    def test_a_timeout_lasts_until_the_client_gave_up(self):
        timeout = {"error": {"type": "TimeoutError"}, "seconds": 0}
        summary = perf.summarize(self.rows((self.ANSWER, {}), (self.ANSWER, timeout)), 2000)
        self.assertEqual(summary["seconds_to_drain"], 6.0)  # second request starts at 1 s and waits 5 s
        self.assertAlmostEqual(summary["on_time_per_second"], 1 / 6)
        gateway = {"error": {"type": "HTTPError", "code": 504, "message": "Gateway Timeout"}, "seconds": 0}
        self.assertEqual(perf.summarize(self.rows((self.ANSWER, {}), (self.ANSWER, gateway)), 2000)["seconds_to_drain"], 1.0)

    def test_a_stalled_failure_still_counts_toward_the_time(self):
        """Its own record ends at the last event, 4 s before the client was done with it."""
        rows = self.rows((self.ANSWER, {"seconds": 1}), (self.ANSWER, {"error": {"type": "x"}, "seconds": 0}))
        self.assertEqual(perf.summarize(rows, 2000)["seconds_to_drain"], 1.0)
        self.assertEqual(perf.client_seconds(self.folder), 0.0)
        (self.folder / "profile_export_aiperf.json").write_text(json.dumps(
            {"start_time": "2026-12-19T12:53:13.25", "end_time": "2026-12-19T12:53:18.25"}))
        self.assertEqual(perf.summarize(rows, 2000, client_took=perf.client_seconds(self.folder))["seconds_to_drain"], 5.0)

    def test_client_time_accepts_mixed_fractional_precision_across_midnight(self):
        path = self.folder / "profile_export_aiperf.json"
        for start, end, seconds in ((".1", ".25", 1.15), (".1234", ".12345", 1.00005), (".123456789", ".123456", 1.0),
                                    ("", ".250", 1.25), (".123456", "", 0.876544), (".25x", ".25", 0.0), (".", ".25", 0.0)):
            with self.subTest(start=start, end=end):
                path.write_text(json.dumps({"start_time": "2026-12-19T23:59:59" + start, "end_time": "2026-12-20T00:00:00" + end}))
                self.assertEqual(perf.client_seconds(self.folder), seconds)
        path.write_text(json.dumps({"start_time": 1, "end_time": "2026-12-20T00:00:00"}))
        self.assertEqual(perf.client_seconds(self.folder), 0.0)

    def test_load_and_tokens_are_reported_only_if_known(self):
        rows = self.rows((self.ANSWER, {"seconds": 3}), (self.ANSWER, {"seconds": 3}), (self.ANSWER, {"usage": {}}))
        summary = perf.summarize(rows, None)
        self.assertEqual((summary["peak_in_flight"], summary["tokens"], summary["thinking_tokens"]), (3, None, None))

    def test_a_client_that_did_nothing_is_not_a_complete_run(self):
        def problem(exit_code, *requests):
            return perf.level_problem(perf.summarize(self.rows(*requests), None), exit_code)

        failed = (self.ANSWER, {"error": {"type": "x"}})
        self.assertEqual(problem(0, (None, {}), (None, {})), "client_records_incomplete")
        self.assertEqual(problem(0, (self.ANSWER, {"drift": 50})), "timing_disagrees")
        self.assertEqual(problem(1, failed, (self.ANSWER, {})), "client_failed")
        self.assertIsNone(problem(1, failed, failed))  # every request failed: a result, not a broken client
        self.assertIsNone(problem(0, (self.ANSWER, {})))

    def test_changed_requests_duplicates_and_strangers_are_refused(self):
        for change in ({"temperature": 1}, {"model": "other"}, {"messages": [{"role": "user", "content": "other"}]}):
            with self.assertRaisesRegex(lane.HarnessError, "not sent as requested"):
                self.rows((self.ANSWER, {"payload": change}))
        with self.assertRaisesRegex(lane.HarnessError, "different requests"):
            self.rows((self.ANSWER, {"raw_id": "other"}))
        for options in ({"scheduled": 1}, {"duplicate": True}):
            with self.assertRaisesRegex(lane.HarnessError, "twice, or one that was never scheduled"):
                self.rows((self.ANSWER, {}), (self.ANSWER, {}), **options)

    def test_the_two_exports_must_identify_one_request_and_agree_on_its_clocks(self):
        for key, value in (("x_request_id", "id-1"), ("x_request_id", " "), ("x_request_id", False),
                           ("request_start_ns", True), ("request_start_ns", 2_000_000_000), ("request_end_ns", 900_000_000)):
            with self.subTest(key=key, value=value), self.assertRaises(lane.HarnessError):
                def edit(raw, measured):
                    raw["metadata"][key] = value
                    if key == "x_request_id":
                        measured["metadata"][key] = value
                self._edited_stream(edit)

        def crossed_clocks(raw, measured):
            raw["metadata"].pop("request_end_ns")
            measured["metadata"].pop("request_start_ns")
            raw["metadata"]["request_start_ns"] = measured["metadata"]["request_end_ns"] + 1

        with self.assertRaises(lane.HarnessError):
            self._edited_stream(crossed_clocks)

        def older_export(raw, measured):
            raw["metadata"].pop("request_start_ns")
            measured["metadata"].pop("request_end_ns")
            for record in (raw, measured):
                record["metadata"].pop("x_request_id")
        self.assertEqual([row["outcome"] for row in self._edited_stream(older_export)], ["answered", "answered"])

    def test_exported_stream_settings_cannot_contradict_the_single_reply_request(self):
        for change in ({"stream": False}, {"stream_options": {"include_usage": False}}, {"n": 2}, {"n": True}):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, "not sent as requested"):
                self.rows((self.ANSWER, {"payload": change}))
        valid = {"stream": True, "stream_options": {"include_usage": True}, "n": 1}
        self.assertEqual(self.rows((self.ANSWER, {"payload": valid}))[0]["outcome"], "answered")

    def test_exported_settings_distinguish_flags_from_numbers(self):
        for change in ({"chat_template_kwargs": {"enable_thinking": 0}}, {"temperature": False}, {"repeat_penalty": True},
                       {"mirostat": False}, {"max_tokens": 64.0}, {"temperature": 1e-14}):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, "not sent as requested"):
                self.rows((self.ANSWER, {"payload": change}))
        # A real-valued sampling parameter can be serialized without a decimal point.
        row = self.rows((self.ANSWER, {"payload": {"temperature": 0, "repeat_penalty": 1}}))[0]
        self.assertEqual(row["outcome"], "answered")

    def test_only_known_error_names_leave_the_client(self):
        (self.folder / "client.log").write_text("--model-names '/Users/someone/AcmeSecretError'\nProjectFalconTimeout?\nConnectionError: x\n")
        level = self.folder / "load-1"
        level.mkdir()
        errors = ({"type": "Bad Request", "code": 400}, {"type": "TimeoutError"}, {"type": "/tmp/secret"}, None)
        (level / "profile_export.jsonl").write_text("".join(json.dumps({"error": error}) + "\n" for error in errors))
        self.assertEqual(perf.client_errors(self.folder), ["ConnectionError", "HTTP 400", "TimeoutError", "other"])
        self.assertEqual(perf.client_errors(self.folder / "absent"), [])

    def test_percentile_counts_every_request(self):
        self.assertEqual(perf.percentile([1, 2, 3, 4], 0.5), 2)
        self.assertEqual(perf.percentile([1] * 19 + [None], 0.95), 1)
        self.assertIsNone(perf.percentile([1] * 18 + [None] * 2, 0.95))


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealClientTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_client_needs_nothing_from_the_network_or_this_machines_caches(self):
        """It used to fetch a word list at start, and passed only where one was already cached."""
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "aiperf"), lane.default_cache())
        settings = perf.client_settings(home, self.work)
        self.assertTrue(any(Path(settings["TIKTOKEN_CACHE_DIR"]).iterdir()))
        with tempfile.TemporaryDirectory(dir="/tmp") as empty, mock.patch.dict(os.environ, TMPDIR=empty):
            self.assertEqual(self.run_perf(performance_request(self.work, requests=2, levels=(1,)))["state"], "complete")

    def run_perf(self, request):
        return perf.run(request, self.work / "out", lane.default_cache())

    def test_two_load_levels_on_a_managed_server(self):
        report = self.run_perf(performance_request(self.work))
        self.assertEqual((report["state"], report["evidence_tier"], report["request"]["slots"]), ("complete", "managed_local_run", 2),
                         (self.work / "out/private/client.log").read_text()[-4000:])
        self.assertEqual([(level["concurrency"], level["summary"]["answered"], level["summary"]["on_time"]) for level in report["levels"]],
                         [(1, 6, 6), (2, 6, 6)])
        self.assertEqual([level["summary"]["peak_in_flight"] for level in report["levels"]], [1, 2])
        self.assertTrue(report["sampler_confirmed_by_server_log"])
        self.assertNotIn("beside_others", report)
        beside = perf.run(performance_request(self.work, requests=2, levels=(1,)), self.work / "beside", lane.default_cache(), beside_others=True)
        self.assertEqual((beside["state"], beside["beside_others"]), ("complete", True))
        text = (self.work / "out/report.json").read_text()
        self.assertNotIn(str(self.work), text)
        self.assertNotIn("Blue", text)
        self.assertNotIn(str(self.work), subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout)

    def test_document_chat_on_a_managed_server(self):
        report = self.run_perf(document_request(self.work, requests=12, levels=(1, 4)))
        self.assertEqual((report["state"], report["sampler_confirmed_by_server_log"]), ("complete", True), (self.work / "out/private/client.log").read_text()[-4000:])
        for level in report["levels"]:
            rows = level["requests"]
            self.assertEqual((level["summary"]["answered"], level["summary"]["peak_in_flight"]), (12, level["concurrency"]))
            self.assertEqual({kind: part["answered"] for kind, part in level["by_kind"].items()}, dict.fromkeys(perf.KINDS, 4))
            self.assertTrue(all(rows[n]["ended_ns"] <= rows[n + 1]["started_ns"] for n in range(12) if n % 3 != 2), "a question must wait for the last answer of its conversation")
        cut = perf.run(document_request(self.work, requests=6, levels=(2,), cut=True), self.work / "cut", lane.default_cache())
        self.assertEqual((cut["state"], cut["levels"][0]["summary"]["failed"]), ("complete", 6), "a failed question still leaves its follow-ups in the count")

    def test_the_conversations_follow_their_written_rule(self):
        spec = lane.harness_pins(lane.load_pins(), "aiperf")
        workload = lane._load(lane._resources() / "workloads" / (perf.DOCUMENTS + ".json"))
        chats = {}
        for row in lane._jsonl(lane.harness_home(spec, lane.default_cache()) / "scorers" / workload["source"] / workload["file"]):
            chats.setdefault(row["conversation_id"], {})[int(row["turn"])] = {passage["document_id"] for passage in row["contexts"]}
        fit = [chat for chat, turns in chats.items() if 3 in turns and not turns[1] & turns[3]]
        fit.sort(key=lambda chat: hashlib.sha256(("%s:%s" % (perf.DOCUMENTS, chat)).encode()).hexdigest())
        self.assertEqual(workload["conversation_ids"], fit[:30])
        self.assertEqual(workload["file_sha256"], spec["scorers"][workload["source"]]["files"][workload["file"]]["sha256"])

    def test_cut_streams_are_failures_and_a_silent_client_is_not_complete(self):
        cut = self.run_perf(performance_request(self.work, requests=2, levels=(1,), cut=True))
        self.assertEqual((cut["levels"][0]["summary"]["failed"], cut["levels"][0]["summary"]["on_time"]), (2, 0))
        with mock.patch.object(perf, "client_command", return_value=["true"]):
            silent = perf.run(performance_request(self.work, requests=2, levels=(1,)), self.work / "silent", lane.default_cache())
        self.assertEqual((silent["state"], silent["stopped_by"]), ("incomplete", "client_records_incomplete"))

    def test_a_server_that_dies_is_not_a_server_at_its_limit(self):
        request = performance_request(self.work, requests=4, dies_after=2)
        port = lane._free_port()
        with lane.leashed(lane.server_command(request, port, 2), lane._base_env({}), self.work / "own.log", self.work):
            time.sleep(0.5)
            report = self.run_perf(dict(request, model={"label": "mine"}, server={
                "mode": "attach", "url": "http://127.0.0.1:%d/v1" % port, "model_name": "m"}))
        self.assertEqual((report["state"], report["stopped_by"], len(report["levels"])), ("incomplete", "server_gone", 1))

    def test_thinking_first_then_an_answer_at_three_seconds_on_an_attached_server(self):
        request = performance_request(self.work, requests=2, levels=(1,), thinking=True,
                                      stream=[[0.3, "reasoning_content", "hm"], [3.0, "content", "Blue"]])
        port = lane._free_port()
        with lane.leashed(lane.server_command(request, port), lane._base_env({}), self.work / "own.log", self.work) as own:
            time.sleep(0.5)
            report = self.run_perf(dict(request, model={"label": "mine"}, server={
                "mode": "attach", "url": "http://127.0.0.1:%d/v1" % port, "model_name": "m"}))
            self.assertIsNone(own.poll())
        summary = report["levels"][0]["summary"]
        self.assertEqual((report["evidence_tier"], summary["answered"], summary["on_time"]), ("community_observation", 2, 0))
        self.assertTrue(2900 < summary["first_answer_ms"]["p50"] < 3300, summary)


if __name__ == "__main__":
    unittest.main()
