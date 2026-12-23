"""First-cell CLI only. The pilot tests exercise reservation and offline regrade."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ifbench_first as cli


class First(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="private-host-")
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.base = self.home / "infergrade-4090"
        self.cache = self.base / "spark-cache"
        self.ready = mock.Mock()
        self.ready.check.return_value = dict(status="verified", packet=str(self.base / "archive"),
                                             cache=str(self.cache), binary=str(self.base / "server"),
                                             models=str(self.cache / "assets"))
        self.row = dict(cell=0, state="complete", answered=300, unfinished=0,
                        seconds_charged=900, output_tokens=240000,
                        summary={"graded": 300, "items_with_reasoning": 85, "hit_token_cap": 45,
                                 "empty_answers": 4, "scores": {"prompt_level_strict": {"passed": 113},
                                                               "prompt_level_loose": {"passed": 143}}},
                        regrade="both_identical", items=["private-reply"])
        self.rows = [self.row, {"state": "not_started"}, {"state": "not_started"}]
        self.campaign = mock.Mock(return_value={"cells": self.rows})
        for patch in (mock.patch.dict(os.environ, {"HOME": str(self.home)}),
                      mock.patch.dict(sys.modules, {"ifbench_prepare": self.ready}),
                      mock.patch.object(cli.pilot, "campaign", self.campaign)):
            patch.start()
            self.addCleanup(patch.stop)

    def invoke(self, *args, status):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
            try:
                code = cli.main(args)
            except SystemExit as exit:
                code = exit.code
        self.assertEqual(code, status)
        self.assertNotIn("private-", capture.getvalue())
        return capture.getvalue()

    def test_success_with_two_unstarted_and_repeat(self):
        for command in ("run", "run", "verify"):
            self.assertIn("300/300 answered", self.invoke(command, status=0))
            self.ready.check.assert_called_once_with(self.base / "packet-a", self.cache, command="verify")
            self.campaign.assert_called_once_with(mock.ANY, first_only=True)
            args = self.campaign.call_args.args[0]
            self.assertEqual(vars(args), dict(command=command, cache=self.cache, packet=self.base / "archive",
                                              binary=self.base / "server", models=self.cache / "assets",
                                              output=self.base / "spark-cache-first", destination=None))
            self.campaign.reset_mock()
            self.ready.reset_mock()

    def test_display_only_verified_aggregates(self):
        result = self.invoke("verify", status=0)
        for text in ("strict 113/300", "loose 143/300", "45 capped", "4 empty",
                     "85 with reasoning", "3.00 s/task", "800.0 output tokens/task"):
            self.assertIn(text, result)
        self.row["summary"]["graded"] = 299
        self.assertNotIn("verified", self.invoke("verify", status=2))
        self.row["summary"]["graded"] = 300
        self.row["summary"]["hit_token_cap"] = "private-reply"
        self.invoke("verify", status=2)

    def test_incomplete_no_retry_even_if_all_answered(self):
        for remaining in (200, 0):
            self.row.update(state="incomplete", unfinished=remaining, answered=300 - remaining, regrade=None)
            output = self.invoke("run", status=3)
            self.assertIn(f"{remaining} unanswered", output)
            self.assertNotIn("strict", output)
            self.campaign.assert_called_once()
            self.campaign.reset_mock()

    def test_refuse_ambiguous_evidence_and_redact_errors(self):
        for change in ({"regrade": None}, {"answered": 299}, {"unfinished": 1}, {"cell": 1}):
            with mock.patch.dict(self.row, change):
                self.invoke("verify", status=2)
        self.rows[1]["state"] = "complete"
        self.invoke("run", status=2)
        self.campaign.side_effect = RuntimeError("private-reply")
        self.invoke("run", status=2)

    def test_refuse_before_launch(self):
        self.invoke("run", "--output", "private-host", status=2)
        self.ready.check.assert_not_called()
        self.ready.check.return_value["status"] = "inspected"
        self.invoke("run", "--packet-dir", "packet", "--cache", "cache", status=2)
        self.ready.check.assert_called_once_with(Path("packet"), Path("cache"), command="verify")
        self.ready.check.return_value["status"] = "verified"
        with mock.patch.object(cli.pilot, "ORDER", (("strong", 1),)):
            self.invoke("run", status=2)
        self.base.mkdir()
        (self.base / "spark-cache-first").symlink_to(self.home)
        self.invoke("run", status=2)
        self.campaign.assert_not_called()


if __name__ == "__main__":
    unittest.main()
