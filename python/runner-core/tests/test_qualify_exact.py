import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import qualify_exact as cli
from infergrade.answer_constraints import constraint_fields


class QualificationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        fixture = Path(directory.name) / "fixture.gguf"
        fixture.write_bytes(b"test")
        digest = hashlib.sha256(b"test").hexdigest()
        self.output = fixture.with_suffix(".json")
        self.args = [
            "--tier", "canary", "--model", "test", "--weights", str(fixture), "--weights-sha256", digest,
            "--server", str(fixture), "--server-sha256", digest, "--output", str(self.output), "--real-run",
        ]

    @mock.patch.object(cli, "LlamaCppAdapter")
    def test_refuse_implicit_generation_changed_assets_and_existing_output(self, adapter):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(self.args[:-1])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                cli.main(self.args + ["--server-sha256", "0" * 64])
            self.output.write_text("keep")
            with self.assertRaises(SystemExit):
                cli.main(self.args)
        self.assertEqual(self.output.read_text(), "keep")
        adapter.assert_not_called()

    @mock.patch.object(cli, "_uses_native_direct_answer_server", return_value=True)
    @mock.patch.object(cli, "LlamaCppAdapter")
    def test_incomplete_run_produces_no_report(self, adapter, supported):
        for reply in ({"status": "failed"}, {"status": "completed", "text": "7"}):
            adapter.return_value.generate_text.return_value = reply
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                cli.main(self.args)
            self.assertFalse(self.output.exists())
        self.assertEqual(adapter.return_value.capability_server_session.return_value.__exit__.call_count, 2)

    @mock.patch.object(cli, "_uses_native_direct_answer_server", return_value=True)
    @mock.patch.object(cli, "LlamaCppAdapter")
    def test_count_truncation_and_invalid_answers_in_denominator(self, adapter, supported):
        adapter.return_value.generate_text.side_effect = [
            dict(status="completed", text="answer?" if i == 1 else case["answer"],
                 stop_type="length" if i == 0 else "stop", token_budget_exhausted=i == 0,
                 generation_constraint_receipt=cli._expected_constraint(case))
            for i, case in enumerate(cli.cases("canary"))
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            cli.main(self.args)
        report = json.loads(self.output.read_text())
        self.assertEqual(report["counts"], {"correct": 10, "invalid": 2})
        self.assertEqual(report["purpose"], "local_qualification_only")
        self.assertEqual(len(report["items"]), 12)
        self.assertEqual(report["items"][1]["text"], "answer?")
        request = adapter.return_value.generate_text.call_args.args[0]
        self.assertFalse(request.simulate or request.upload)
        self.assertEqual(request.execution_mode, "local_native")


    @mock.patch.object(cli, "_uses_native_direct_answer_server", return_value=True)
    @mock.patch.object(cli, "LlamaCppAdapter")
    def test_summary_only_omits_items_and_preserves_full_key_denominators(self, adapter, supported):
        adapter.return_value.generate_text.side_effect = [
            dict(status="completed", text={"routes": " YES ", "bookings": "private-reply"}.get(
                case["family"], case["answer"]), stop_type="stop", token_budget_exhausted=False,
                generation_constraint_receipt=cli._expected_constraint(case))
            for case in cli.cases("canary")
        ]
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            cli.main(self.args + ["--summary-only"])
        raw = self.output.read_text()
        report = json.loads(raw)
        self.assertNotIn("items", report)
        for marker in ("private-reply", "YES", "task_id", "reasoning_exact_v2/", '"yes"', '"no"'):
            self.assertNotIn(marker, raw + stdout.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())["families"], report["families"])
        self.assertEqual(report["counts"], {"correct": 9, "incorrect": 1, "invalid": 2})
        self.assertEqual(report["families"]["routes"], {
            "total": 2, "correct": 1, "invalid": 0, "truncated": 0, "distinct_valid_answers": 1,
            "valid": 2, "most_frequent_valid_count": 2, "valid_answer_concentration": 1.0,
            "key_baseline_correct": 1, "key_baseline_accuracy": 0.5, "accuracy_minus_key_baseline": 0,
        })
        empty = report["families"]["bookings"]
        self.assertEqual(empty["most_frequent_valid_count"], 0)
        self.assertIsNone(empty["valid_answer_concentration"])
        self.assertEqual(empty["accuracy_minus_key_baseline"], -0.5)
        self.assertEqual(report["families"]["queue"]["accuracy_minus_key_baseline"], 0.5)

    def test_valid_concentration_excludes_invalid_but_baseline_counts_all_keys(self):
        rows = []
        answers = iter([" yes ", "YES", "yes", "No", "?", "?", "?", "?"])
        for case in cli.cases("standard"):
            text = next(answers) if case["family"] == "routes" else case["answer"]
            rows.append(dict(family=case["family"], text=text, grade=cli.grade(case, text), truncated=False))
        routes = cli._family_summary(rows, "standard")["routes"]
        self.assertEqual(routes["valid_answer_concentration"], 0.75)
        self.assertEqual(routes["distinct_valid_answers"], 2)
        self.assertEqual(routes["key_baseline_correct"], 4)
        self.assertEqual(routes["accuracy_minus_key_baseline"], (routes["correct"] - 4) / 8)

    def test_gold_nonuniform_key_baseline_includes_truncated_replies(self):
        rows = [
            dict(family=case["family"], text=case["answer"], grade="correct", truncated=False)
            for case in cli.cases("gold")
        ]
        ledger = [row for row in rows if row["family"] == "ledger"]
        for row in ledger[:5]:
            row.update(grade="invalid", truncated=True)
        result = cli._family_summary(rows, "gold")["ledger"]
        self.assertEqual(result["valid"], 11)
        self.assertEqual(result["truncated"], 5)
        self.assertEqual(result["key_baseline_correct"], 2)
        self.assertEqual(result["key_baseline_accuracy"], 2 / 16)
        self.assertEqual(result["accuracy_minus_key_baseline"], 9 / 16)

    def test_frozen_qualification_explicitly_requests_each_exact_answer_grammar(self):
        adapter = mock.MagicMock()
        fixtures = cli.cases("gold")
        adapter.generate_text.side_effect = [
            dict(status="completed", text=case["answer"], stop_type="stop", token_budget_exhausted=False,
                 generation_constraint_receipt=cli._expected_constraint(case))
            for case in fixtures
        ]
        rows = cli._evaluate(adapter, mock.Mock(tier="gold"))
        self.assertEqual(len(rows), 96)
        self.assertEqual(adapter.generate_text.call_count, len(fixtures))
        for case, call, row in zip(fixtures, adapter.generate_text.call_args_list, rows):
            self.assertEqual(call.args[1], case["prompt"])
            self.assertEqual(call.kwargs["max_tokens"], 16)
            receipt = constraint_fields(call.kwargs["answer_constraint"])["generation_constraint_receipt"]
            self.assertEqual(receipt, row["constraint"])
            self.assertEqual(row["grade"], "correct")

    def test_stop_and_grammar_receipts_are_required(self):
        request = mock.Mock(tier="canary")
        adapter = mock.MagicMock()
        receipt = cli._expected_constraint(cli.cases("canary")[0])
        for changes in ({"stop_type": "other"}, {"token_budget_exhausted": None},
                        {"generation_constraint_receipt": {**receipt, "grammar_sha256": "mismatch"}}):
            reply = dict(status="completed", text="A", stop_type="stop", token_budget_exhausted=False,
                         generation_constraint_receipt=receipt)
            adapter.generate_text.return_value = {**reply, **changes}
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                cli._evaluate(adapter, request)

    def test_dominant_invalid_format_stops_gold_at_canary(self):
        adapter = mock.MagicMock()
        adapter.generate_text.side_effect = [
            dict(status="completed", text="?" if case["answer_type"] == "option" else case["answer"],
                 stop_type="stop", token_budget_exhausted=False, generation_constraint_receipt=cli._expected_constraint(case))
            for case in cli.cases("gold")
        ]
        with self.assertRaisesRegex(RuntimeError, "option.*4"):
            cli._evaluate(adapter, mock.Mock(tier="gold"))
        self.assertEqual(adapter.generate_text.call_count, 12)
