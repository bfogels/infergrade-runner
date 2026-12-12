import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import qualify_exact as cli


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
        request = adapter.return_value.generate_text.call_args.args[0]
        self.assertFalse(request.simulate or request.upload)
        self.assertEqual(request.execution_mode, "local_native")


    def test_constant_binary_responses_are_visible_even_at_half_credit(self):
        rows = [
            dict(family="routes", grade=grade, text=text, truncated=truncated)
            for grade, text, truncated in (
                ("incorrect", "YES", False), ("correct", "yes", False), ("invalid", "n", True)
            )
        ]
        self.assertEqual(cli._family_summary(rows)["routes"], {
            "total": 3, "correct": 1, "invalid": 1, "truncated": 1, "distinct_valid_answers": 1,
        })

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
