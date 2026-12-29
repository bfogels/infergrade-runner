"""Offline reconstruction from synthetic copies of the native lane fixtures."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_endpoint_performance as performance
import test_public_harness as benchmark
from infergrade import endpoint_performance as perf
from infergrade import public_harness as lane
from infergrade import session_history as history


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.private = self.root / "private"
        self.private.mkdir()
        for name in ("socket.socket.bind", "socket.socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"):
            guard = patch(name, side_effect=AssertionError(name))
            guard.start()
            self.addCleanup(guard.stop)

    def saved(self, report):
        (self.root / "report.json").write_text(json.dumps(report))
        before = self.digests()
        try:
            return history.reproduce(self.root)
        finally:
            self.assertEqual(self.digests(), before)

    def digests(self):
        return {p: lane._sha256_file(p) for p in self.root.rglob("*") if p.is_file()}

    def panel(self, lengths=(6, 6)):
        fixture = benchmark.InspectLogTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.logs = self.private / "harness"
        fixture.logs.mkdir()
        for sample, length in zip(fixture.samples, lengths):
            sample["output"]["usage"]["output_tokens"] = length
        items = fixture.ingest(fixture.samples)
        patcher = patch.object(lane, "load_panel", return_value=fixture.panel)
        patcher.start()
        self.addCleanup(patcher.stop)
        (self.private / "server.log").write_text("".join("print_timing: slot | eval time = 15 ms / %d tokens\n" % n for n in lengths))
        identity = {"server": {"mode": "managed"}, "panel_id": "test", "panel_sha256": lane._digest(fixture.panel), "limits": {"output_tokens_per_item": 100}}
        (self.root / "rescore.json").write_text(json.dumps({"identity_sha256": lane._digest(identity)}))
        return {"state": "complete", "publishable": False, "evidence_tier": "managed_local_run", "model_label": "m",
                "identity": identity, "identity_sha256": lane._digest(identity), "report_version": lane.REPORT_VERSION,
                "items": items, "summary": lane.summarize(items, ("correct",)),
                "attempts": [{"server_logged": {"generations": 1, "output_tokens": n}} for n in lengths],
                "native_logs": {str(p.relative_to(self.private)): lane._sha256_file(p) for p in fixture.logs.glob("*.json")}}

    def test_two_attempts_and_legacy_regrade_reconstruct_without_claiming_a_report_binding(self):
        result = self.saved(self.panel())
        self.assertEqual((result.rows_checked, result.groups_checked), (2, 2))
        self.assertIn("report digest in legacy regrade", result.unavailable)
        self.assertEqual((result.evidence_class, result.publishable), ("replayed", False))

    def test_only_wilson_endpoints_can_differ_by_machine_roundoff(self):
        report = self.panel()
        summary = report["summary"]
        score = summary["scores"]["correct"]
        low, high = score["wilson_95"]
        epsilon = sys.float_info.epsilon
        for change in ({"wilson_95": [low + 2 * epsilon, high]}, {"wilson_95": [low, high + epsilon]},
                       {"wilson_95": [low, True]}, {"wilson_95": [low]}, {"rate": 1.0 - epsilon},
                       {"passed": 2.0}):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, "summary"):
                edited = dict(summary, scores={"correct": dict(score, **change)})
                self.saved(dict(report, summary=edited))
        score["wilson_95"] = [low + epsilon, high - epsilon]
        self.assertEqual(self.saved(report).rows_checked, 2)
        # Even an accepted rounding difference cannot change a bound report.
        (self.root / "rescore.json").write_text(json.dumps({"identity_sha256": report["identity_sha256"],
                                                           "report_sha256": lane._digest(report)}))
        score["wilson_95"] = [low, high]
        with self.assertRaisesRegex(lane.HarnessError, "binding"):
            self.saved(report)

    def test_matching_attempts_must_still_confirm_the_requested_server(self):
        report = self.panel()
        identity = report["identity"]
        identity.update(model={"label": "m"}, port=5000, concurrency=2)
        identity["server"].update(context_tokens=4096, gpu_layers=99)
        report["identity_sha256"] = lane._digest(identity)
        (self.root / "rescore.json").write_text(json.dumps({"identity_sha256": report["identity_sha256"]}))
        seen = dict(slots=2, context_tokens_per_slot=4096, gpu_layers_total=30, gpu_layers_offloaded=30)

        def replay(**changes):
            observed = dict(seen, **changes)
            attempts = [dict(a, server=observed) for a in report["attempts"]]
            return self.saved(dict(report, reported_server=observed, attempts=attempts))

        self.assertEqual(replay().rows_checked, 2)
        with self.subTest(field="model_label"), self.assertRaisesRegex(lane.HarnessError, "model label"):
            self.saved(dict(report, model_label="different", reported_server=seen))
        for changes in (dict(slots=1), dict(context_tokens_per_slot=2048), dict(gpu_layers_offloaded=29),
                        dict(gpu_layers_offloaded=31), dict(gpu_layers_total=True)):
            with self.subTest(changes=changes), self.assertRaises(lane.HarnessError):
                replay(**changes)

        request = {"model": {"label": "m", "path": "<model>"},
                   "server": dict(identity["server"], binary="<llama-server>")}
        command = lane.server_command(request, 5000, 2)
        report["requested_server"] = {"arguments": command}
        self.assertEqual(replay().rows_checked, 2)
        # The launch takes total context, while identity and observations are per slot.
        command[command.index("-c") + 1] = "4096"
        with self.assertRaisesRegex(lane.HarnessError, "launch"):
            replay()

    def test_complete_history_must_not_contradict_its_recorded_attempts(self):
        report = self.panel()
        first, last = report["attempts"]

        def replay(earlier, later):
            return self.saved(dict(report, attempts=[dict(first, **earlier), dict(last, **later)]))

        interrupted = {"outcome": "killed", "wall_seconds": 0, "started_unix": 5}
        self.assertEqual(replay(interrupted, {"outcome": "finished", "started_unix": 5}).rows_checked, 2)
        self.assertEqual(replay({}, {"wall_seconds": 1, "started_unix": 5}).rows_checked, 2)
        for earlier, later in (({}, {"outcome": "killed"}), ({"wall_seconds": -1}, {}), ({}, {"wall_seconds": 0}),
                               (interrupted, {"started_unix": 4}), ({}, {"started_unix": False}),
                               ({"server": {"build": "one"}}, {"server": {"build": "two"}})):
            with self.subTest(earlier=earlier, later=later), self.assertRaises(lane.HarnessError):
                replay(earlier, later)

    def test_server_order_can_differ_from_panel_order_but_attempt_totals_must_match(self):
        report = self.panel((5, 7))
        self.assertEqual([item["output_tokens"] for item in report["items"]], [7, 5])
        self.assertEqual(self.saved(report).rows_checked, 2)
        for first, second in ((6, 6), (7, 5), (-1, 13), (True, 11), (5.0, 7.0)):
            with self.subTest(tokens=(first, second)), self.assertRaisesRegex(lane.HarnessError, "attempt"):
                self.saved(dict(report, attempts=[{"server_logged": {"generations": 1, "output_tokens": n}} for n in (first, second)]))
        for first, second in ((True, 1), (-1, 3)):
            with self.subTest(generations=(first, second)), self.assertRaisesRegex(lane.HarnessError, "attempt"):
                self.saved(dict(report, attempts=[{"server_logged": {"generations": n, "output_tokens": total}}
                                                  for n, total in ((first, 5), (second, 7))]))

    def test_an_attempt_without_replies_needs_zero_counters(self):
        report = self.panel()
        attempts = report["attempts"]
        empty = {"server_logged": {"generations": 0, "output_tokens": 0}}
        self.assertEqual(self.saved(dict(report, attempts=[empty, *attempts])).groups_checked, 3)
        for invalid in (None, [], [None, *attempts], [{"server_logged": {"generations": 0}}, *attempts]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(lane.HarnessError, "attempt"):
                self.saved(dict(report, attempts=invalid))

    def test_total_tokens_cannot_hide_two_incorrect_lengths_within_one_attempt(self):
        report = self.panel((5, 7))
        report["attempts"] = [{"server_logged": {"generations": 2, "output_tokens": 12}}]
        self.assertEqual(self.saved(report).groups_checked, 1)
        (self.private / "server.log").write_text("print_timing: slot | eval time = 15 ms / 6 tokens\n" * 2)
        with self.assertRaisesRegex(lane.HarnessError, "reply lengths"):
            self.saved(report)

    def test_mismatched_fields_are_not_repaired_from_the_report(self):
        report = self.panel()
        with self.assertRaisesRegex(lane.HarnessError, "native log"):
            self.saved(dict(report, native_logs={}))
        with self.assertRaisesRegex(lane.HarnessError, "items"):
            self.saved(dict(report, items=report["items"][::-1]))
        with self.assertRaisesRegex(lane.HarnessError, "attempt"):
            self.saved(dict(report, attempts=report["attempts"][:1]))
        with self.assertRaisesRegex(lane.HarnessError, "closed"):
            self.saved(dict(report, state="incomplete"))
        (self.root / "rescore.json").write_text(json.dumps({"identity_sha256": report["identity_sha256"], "report_sha256": "0" * 64}))
        with self.assertRaisesRegex(lane.HarnessError, "binding"):
            self.saved(report)

    def documents(self, conversations=1, prompt_tokens=None, first=None):
        fixture = performance.AccountingTests()
        folder = fixture.folder = self.private / "load-1"
        folder.mkdir()
        count = conversations * len(perf.KINDS)
        usage = {"completion_tokens": 2}
        if prompt_tokens is not None:
            usage["prompt_tokens"] = prompt_tokens
        requests = [(fixture.ANSWER, {"usage": usage})] * count
        if first is not None:
            requests[0] = (fixture.ANSWER, first)
        fixture.rows(*requests)
        request = dict(performance.REQUEST, server={"mode": "managed"}, workload=perf.DOCUMENTS,
                       first_answer_target_ms=2000, load={"concurrency": [1], "requests_per_level": count})
        request["body"] = perf.request_body(request)
        settings = {"model": "m", "stream": True, "stream_options": {"include_usage": True}, **request["body"]}
        for name in ("profile_export.jsonl", "profile_export_raw.jsonl"):
            records = lane._jsonl(folder / name)
            for record in records:
                meta = record["metadata"]
                chat, turn = divmod(meta["session_num"], len(perf.KINDS))
                meta.update(conversation_id="chat-%d" % chat, turn_index=turn)
                if "payload" in record:
                    record["payload"].update(settings)
            (folder / name).write_text("".join(json.dumps(r) + "\n" for r in records))
        (folder / "profile_export_aiperf.json").write_text(json.dumps({"start_time": "2026-01-01T00:00:00", "end_time": "2026-01-01T00:00:04"}))
        planned = [[{"role": "user", "content": "q%d" % n}] for n in range(3)]
        sessions = [{"session_id": "chat-%d" % i, "payloads": [{**settings, "messages": chat} for chat in planned]}
                    for i in range(conversations)]
        (self.private / "conversations-1.json").write_text(json.dumps({"data": sessions}))
        rows = perf.account(folder, request, planned * conversations)
        level = {"concurrency": 1, "requests": rows, "summary": perf.summarize(rows, 2000, False, 4.0),
                 "by_kind": perf.by_kind(rows, 2000, False), "unexpected_reuse": perf.unexpected_reuse(rows)}
        return {"state": "complete", "publishable": False, "evidence_tier": "managed_local_run", "report_version": perf.REPORT_VERSION,
                "request": request, "levels": [level]}

    def test_a_completed_document_pilot_cannot_have_a_context_failure(self):
        report = self.documents(first={"error": {"code": 400, "message": "maximum context length exceeded"}})
        with self.assertRaisesRegex(lane.HarnessError, "context"):
            self.saved(report)

    def test_an_ordinary_failed_request_stays_in_the_reproduction(self):
        report = self.documents(first={"error": {"code": 500, "message": "generation failed"}})
        self.assertEqual(self.saved(report).rows_checked, 3)

    def test_rebuilding_the_totals_cannot_prove_an_answer_with_zero_tokens(self):
        report = self.documents(first={"usage": {"completion_tokens": 0}})
        with self.assertRaisesRegex(lane.HarnessError, "requests"):
            self.saved(report)

    def test_matching_exports_and_totals_cannot_establish_overlapping_turns(self):
        report = self.documents(first={"seconds": 2})  # the second turn starts after one second
        with self.assertRaisesRegex(lane.HarnessError, "requests"):
            self.saved(report)

    def test_supplied_request_clocks_must_agree_across_the_two_exports(self):
        report = self.documents()
        path = self.private / "load-1/profile_export_raw.jsonl"
        rows = lane._jsonl(path)
        metadata = rows[1]["metadata"]
        for key in ("request_start_ns", "request_end_ns"):
            before = metadata.pop(key)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(self.saved(report).rows_checked, 3)
            metadata[key] = before + 1
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.subTest(key=key), self.assertRaisesRegex(lane.HarnessError, key):
                self.saved(report)
            metadata[key] = before

    def test_document_wall_must_cover_the_recorded_load(self):
        report = self.documents()
        self.assertEqual(self.saved(report).rows_checked, 3)
        self.assertEqual(self.saved(dict(report, wall_seconds=4)).rows_checked, 3)
        for wall in (True, None, "4", 0, -1, 3.5):
            with self.subTest(wall=wall), self.assertRaises(lane.HarnessError):
                self.saved(dict(report, wall_seconds=wall))

    def test_client_elapsed_time_still_counts_without_request_clocks(self):
        report = self.documents()
        level = report["levels"][0]
        for name in ("profile_export.jsonl", "profile_export_raw.jsonl"):
            path = self.private / "load-1" / name
            records = lane._jsonl(path)
            for record in records:
                record["metadata"].pop("request_start_ns")
                record["metadata"].pop("request_end_ns")
            path.write_text("".join(json.dumps(row) + "\n" for row in records))
        for row in level["requests"]:
            row.update(started_ns=None, ended_ns=None)
        level["summary"] = perf.summarize(level["requests"], 2000, False, 4.0)
        self.assertIsNone(level["summary"]["seconds_to_drain"])
        self.assertEqual(self.saved(dict(report, wall_seconds=4)).rows_checked, 3)
        with self.assertRaises(lane.HarnessError):
            self.saved(dict(report, wall_seconds=3.5))

    def test_document_clocks_only_in_the_raw_export_still_constrain_replay(self):
        report = self.documents()
        folder = self.private / "load-1"
        measured, raw = folder / "profile_export.jsonl", folder / "profile_export_raw.jsonl"
        records, exports = lane._jsonl(measured), lane._jsonl(raw)
        for turn, key, field, invalid in (
            (1, "request_start_ns", "started_ns", (True, "1", 0, 10**9, 2 * 10**9 + 1)),
            (2, "request_end_ns", "ended_ns", (-1, 2 * 10**9, 5 * 10**9)),
        ):
            # Removing this clock from the metrics export does not change its summaries.
            next(r for r in records if r["metadata"]["turn_index"] == turn)["metadata"].pop(key)
            measured.write_text("".join(json.dumps(row) + "\n" for row in records))
            report["levels"][0]["requests"][turn][field] = None
            metadata = next(r for r in exports if r["metadata"]["turn_index"] == turn)["metadata"]
            original = metadata[key]
            for value in (original, None, *invalid):
                metadata[key] = value
                raw.write_text("".join(json.dumps(row) + "\n" for row in exports))
                with self.subTest(key=key, value=value):
                    if value in invalid:
                        with self.assertRaises(lane.HarnessError):
                            self.saved(report)
                    else:
                        self.assertEqual(self.saved(report).rows_checked, 3)
            metadata[key] = original

    def test_retained_prompt_warnings_and_rounds_follow_the_exported_requests(self):
        report = self.documents(prompt_tokens=4)
        level = report["levels"][0]
        self.assertEqual(self.saved(report).rows_checked, 3)  # older writer
        level.update(shortened_prompts=perf.shortened_prompts(level["requests"], perf.DOCUMENTS), by_round=None)
        self.assertEqual(level["shortened_prompts"], 3)
        self.assertEqual(self.saved(report).rows_checked, 3)
        for change in ({"shortened_prompts": 0}, {"shortened_prompts": None}, {"shortened_prompts": 3.0},
                       {"by_round": []}, {"by_round": [level["summary"]]}):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, "could not reproduce"):
                self.saved(dict(report, levels=[{**level, **change}]))

    def test_missing_server_counts_cannot_establish_zero_shortened_prompts(self):
        report = self.documents()
        report["levels"][0]["shortened_prompts"] = None
        self.assertEqual(self.saved(report).rows_checked, 3)
        report["levels"][0]["shortened_prompts"] = 0
        with self.assertRaisesRegex(lane.HarnessError, "prompt"):
            self.saved(report)

    def test_plans_and_raw_exports_must_match_the_report_at_each_turn(self):
        report = self.documents()
        plan = self.private / "conversations-1.json"
        raw = self.private / "load-1/profile_export_raw.jsonl"
        original, records = plan.read_text(), raw.read_text()
        for target, changed in (("plan", {"temperature": 0.9}), ("plan", {"model": "different"}), ("both", {"messages": []}),
                                ("export", {"stream_options": {"include_usage": False}}),
                                ("export", {"chat_template_kwargs": {"enable_thinking": 0}}),
                                ("both", {"stop": ["early"]}), ("both", {"stream": False})):
            with self.subTest(target=target, changed=changed):
                sessions = json.loads(original)
                rows = [json.loads(line) for line in records.splitlines()]
                if target in ("plan", "both"):
                    sessions["data"][0]["payloads"][1].update(changed)
                if target in ("export", "both"):
                    rows[1]["payload"].update(changed)
                plan.write_text(json.dumps(sessions))
                raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaisesRegex(lane.HarnessError, "payload"):
                    self.saved(report)

        plan.write_text(original)
        raw.write_text("".join(reversed(records.splitlines(keepends=True))))
        self.assertEqual(self.saved(report).rows_checked, 3)

    def test_the_two_exports_must_identify_each_request_once(self):
        report = self.documents()
        paths = [self.private / "load-1" / name for name in ("profile_export_raw.jsonl", "profile_export.jsonl")]
        original = paths[0].read_text()
        paths[0].write_text("".join(original.splitlines(keepends=True)[1:]))
        with self.assertRaisesRegex(lane.HarnessError, "missing historical client export"):
            self.saved(report)
        paths[0].write_text(original)
        for repeated in (None, "", "shared"):
            with self.subTest(request_id=repeated):
                for path in paths:
                    records = lane._jsonl(path)
                    for row in records:
                        row["metadata"]["x_request_id"] = repeated
                    path.write_text("".join(json.dumps(row) + "\n" for row in records))
                with self.assertRaisesRegex(lane.HarnessError, "request ID"):
                    self.saved(report)

    def test_saved_success_must_agree_with_the_whole_response_stream(self):
        report = self.documents()
        raw = self.private / "load-1/profile_export_raw.jsonl"
        original = raw.read_text()
        error = {"error": {"code": 500, "message": "generation failed"}}
        filtered = {"choices": [{"delta": {}, "finish_reason": "content_filter"}]}
        for event in (error, filtered):
            for before_stop in (True, False):
                with self.subTest(event=event, before_stop=before_stop):
                    records = [json.loads(line) for line in original.splitlines()]
                    packets = records[0]["responses"][-1]["packets"]  # stop, then [DONE]
                    packets.insert(0 if before_stop else 1, {"value": json.dumps(event)})
                    raw.write_text("".join(json.dumps(row) + "\n" for row in records))
                    with self.assertRaisesRegex(lane.HarnessError, "requests"):
                        self.saved(report)
        raw.write_text(original)
        self.assertEqual(self.saved(report).rows_checked, 3)

    def test_history_cannot_recover_a_saved_answer_from_beyond_the_end_of_the_stream(self):
        report = self.documents()
        raw = self.private / "load-1/profile_export_raw.jsonl"
        records = lane._jsonl(raw)
        responses = records[0]["responses"]
        end = responses[-1]["packets"]
        for marker in end:  # stop or [DONE], before any visible answer
            responses[0]["packets"].append(marker)
            raw.write_text("".join(json.dumps(row) + "\n" for row in records))
            with self.subTest(marker=marker), self.assertRaisesRegex(lane.HarnessError, "requests"):
                self.saved(report)
            responses[0]["packets"].pop()

    def test_text_and_stop_must_belong_to_one_completion(self):
        report = self.documents()
        raw = self.private / "load-1/profile_export_raw.jsonl"
        records = lane._jsonl(raw)
        packets = [response["packets"][0] for response in records[0]["responses"]]
        for packet in packets:
            event = json.loads(packet["value"])
            event["id"] = "one"
            event["choices"][0]["index"] = 0
            packet["value"] = json.dumps(event)
        for identifier, index in (("one", 0), ("two", 0), ("one", 1)):
            with self.subTest(identifier=identifier, index=index):
                stop = json.loads(packets[-1]["value"])
                stop["id"] = identifier
                stop["choices"][0]["index"] = index
                packets[-1]["value"] = json.dumps(stop)
                raw.write_text("".join(json.dumps(row) + "\n" for row in records))
                if identifier == "one" and index == 0:
                    self.assertEqual(self.saved(report).rows_checked, 3)
                else:
                    with self.assertRaisesRegex(lane.HarnessError, "requests"):
                        self.saved(report)

    def test_a_closed_document_run_cannot_report_a_stop_or_client_errors(self):
        report = self.documents()
        for changed in ({"client_errors": ["TimeoutError"]}, {"stopped_by": "server_exited"},
                        {"server_failure": "server_exited"}, {"server_failure": {"reason": "out_of_memory"}}):
            with self.subTest(changed=changed), self.assertRaisesRegex(lane.HarnessError, "closed"):
                self.saved(dict(report, **changed))
        self.assertEqual(self.saved(dict(report, client_errors=[], stopped_by=None, server_failure=None)).rows_checked, 3)

    def test_request_ids_cannot_be_reused_at_another_load(self):
        report = self.documents(conversations=2)
        report["request"]["load"]["concurrency"].append(2)
        report["levels"].append(dict(report["levels"][0], concurrency=2))
        (self.private / "conversations-2.json").write_bytes((self.private / "conversations-1.json").read_bytes())
        first, second = self.private / "load-1", self.private / "load-2"
        second.mkdir()
        totals = "profile_export_aiperf.json"
        (second / totals).write_bytes((first / totals).read_bytes())
        for shared in (6, 1, 0):
            with self.subTest(shared=shared):
                for name in ("profile_export.jsonl", "profile_export_raw.jsonl"):
                    rows = lane._jsonl(first / name)
                    for row in rows:
                        meta = row["metadata"]
                        if meta["session_num"] >= shared:
                            meta["x_request_id"] = "other-" + meta["x_request_id"]
                    (second / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
                if shared:
                    with self.assertRaisesRegex(lane.HarnessError, "request ID"):
                        self.saved(report)
                else:
                    self.assertEqual(self.saved(report).rows_checked, 12)
                    with self.assertRaisesRegex(lane.HarnessError, "longer"):
                        self.saved(dict(report, wall_seconds=10))  # two 6 s loads

    def test_recorded_profiling_phase_must_match_the_requested_load(self):
        report = self.documents()
        path = self.private / "load-1/profile_export_aiperf.json"
        original = lane._load(path)
        phase = {"name": "profiling", "kind": "profiling", "sessions": 1, "concurrency": 1}

        def check(phases):
            path.write_text(json.dumps(dict(original, input_config={"phases": phases})))
            return self.saved(report)

        self.assertEqual(check([phase]).rows_checked, 3)
        warmup = {"kind": "warmup", "name": "warmup", "sessions": 2}
        self.assertEqual(check([warmup, phase]).rows_checked, 3)
        self.assertEqual(check([{"kind": "profiling"}]).rows_checked, 3)
        for phases in ([dict(phase, sessions=2)], [dict(phase, concurrency=2)], [phase, phase],
                       [dict(phase, concurrency=True)], [dict(phase, sessions=1.0)], [warmup], [],
                       [dict(phase, kind="warmup")], [dict(phase, concurrency=None)], [None], {}, None):
            with self.subTest(phases=phases), self.assertRaisesRegex(lane.HarnessError, "profiling"):
                check(phases)

    def test_export_must_name_the_exact_planned_conversation(self):
        report = self.documents()
        for name in ("profile_export.jsonl", "profile_export_raw.jsonl"):
            path = self.private / "load-1" / name
            original = path.read_bytes()
            rows = lane._jsonl(path)
            rows[0]["metadata"]["conversation_id"] = "chat-00"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.subTest(name=name), self.assertRaisesRegex(lane.HarnessError, "conversation"):
                self.saved(report)
            path.write_bytes(original)

    def test_an_export_cannot_be_counted_twice_or_at_an_invalid_load(self):
        report = self.documents()
        for levels, size in (([1, 1], 3), ([], 3), ([2, 1], 6), (list(range(1, 10)), 30),
                             ([False], 3), ([1.0], 3), ([0], 3), ([65], 90),
                             ([2], 3), ([1], 4), ([1], 93), ([1], True)):
            with self.subTest(levels=levels, size=size):
                request = dict(report["request"], load={"concurrency": levels, "requests_per_level": size})
                broken = [dict(report["levels"][0], concurrency=n) for n in levels]
                with self.assertRaisesRegex(lane.HarnessError, "load"):
                    self.saved(dict(report, request=request, levels=broken))
        with self.assertRaisesRegex(lane.HarnessError, "load"):
            self.saved(dict(report, levels=report["levels"] * 2))
        self.assertEqual(self.saved(report).rows_checked, 3)

    def test_client_exports_are_required_even_if_the_summary_looks_plausible(self):
        report = self.documents()
        self.assertEqual(self.saved(report).rows_checked, 3)
        level = report["levels"][0]
        with self.assertRaisesRegex(lane.HarnessError, "requests"):
            self.saved(dict(report, levels=[dict(level, requests=[])]))
        (self.private / "load-1/profile_export_raw.jsonl").rename(self.private / "absent")
        with self.assertRaisesRegex(lane.HarnessError, "client export"):
            self.saved(report)
