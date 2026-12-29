import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import scheduled_check_alarm as alarm

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"
NAME = "Example Check"


def run(number, conclusion):
    return {
        "id": number,
        "name": NAME,
        "workflow_id": 7,
        "conclusion": conclusion,
        "created_at": "2026-12-%02dT08:43:00Z" % number,
        "html_url": "https://github.com/o/r/actions/runs/%d" % number,
    }


def history(*conclusions):
    """Oldest first, as people write them; returned newest first."""
    runs = [run(number, conclusion) for number, conclusion in enumerate(conclusions, 1)]
    return alarm.recent_runs(runs[-1], runs[:-1])


class DecisionTests(unittest.TestCase):
    def test_opens_on_the_third_failure_in_a_row(self):
        self.assertEqual(alarm.decide(history("failure"), False), "nothing")
        self.assertEqual(alarm.decide(history("success", "failure", "failure"), False), "nothing")
        self.assertEqual(alarm.decide(history("success", "failure", "failure", "failure"), False), "open")
        self.assertEqual(alarm.decide(history("failure", "success", "failure", "failure"), False), "nothing")

    def test_comments_while_an_issue_is_open_and_closes_on_a_pass(self):
        self.assertEqual(alarm.decide(history(*["failure"] * 4), True), "comment")
        self.assertEqual(alarm.decide(history("failure", "failure", "failure", "success"), True), "close")
        self.assertEqual(alarm.decide(history("failure", "failure", "failure", "success"), False), "nothing")

    def test_runs_that_never_finish_count_and_skipped_runs_do_not(self):
        self.assertEqual(alarm.decide(history("timed_out", "cancelled", "startup_failure"), False), "open")
        self.assertEqual(alarm.decide(history("failure", "failure", "skipped", "failure"), False), "open")
        self.assertEqual(alarm.decide(history("failure", "failure", "failure", "skipped"), False), "open")
        self.assertEqual(alarm.decide(history("skipped"), True), "nothing")

    def test_the_finished_run_replaces_its_listed_copy_and_an_old_rerun_does_not_close(self):
        listed = [run(1, "failure"), run(2, "failure"), run(3, None)]
        self.assertEqual(alarm.decide(alarm.recent_runs(run(3, "failure"), listed), False), "open")
        listed = [run(1, "failure"), run(2, "failure"), run(3, "failure")]
        self.assertNotEqual(alarm.decide(alarm.recent_runs(run(1, "success"), listed), True), "close")


class MainTests(unittest.TestCase):
    def call(self, conclusions, issues=()):
        runs = [run(number, conclusion) for number, conclusion in enumerate(conclusions, 1)]
        calls = []

        def fake_gh(*args):
            calls.append(args)
            if args[0] == "api":
                return json.dumps({"workflow_runs": runs[:-1]})
            return json.dumps(list(issues)) if args[:2] == ("issue", "list") else ""

        with tempfile.TemporaryDirectory() as folder:
            event = Path(folder) / "event.json"
            event.write_text(json.dumps({"workflow_run": runs[-1]}), encoding="utf-8")
            environment = {"GITHUB_EVENT_PATH": str(event), "GH_REPO": "o/r"}
            with mock.patch.dict(os.environ, environment), mock.patch.object(alarm, "gh", fake_gh), \
                    mock.patch("builtins.print"):
                self.assertEqual(alarm.main(), 0)
        return [call for call in calls if call[0] == "issue" and call[1] != "list"]

    def test_opens_one_issue_with_the_name_the_links_and_the_conclusions(self):
        (call,) = self.call(["failure", "failure", "timed_out"])
        self.assertEqual(call[:4], ("issue", "create", "--title", "Scheduled check keeps failing: Example Check"))
        self.assertIn("- timed_out: https://github.com/o/r/actions/runs/3", call[5])
        self.assertEqual(call[5].count("/actions/runs/"), 3)
        self.assertEqual(call[-2:], ("--assignee", "o"))

    def test_uses_the_open_issue_of_this_workflow_only(self):
        other = {"number": 4, "title": alarm.issue_title("Another Check")}
        own = {"number": 5, "title": alarm.issue_title(NAME)}
        (call,) = self.call(["failure"] * 4, [other, own])
        self.assertEqual(call[:3], ("issue", "comment", "5"))
        (call,) = self.call(["failure", "success"], [other, own])
        self.assertEqual(call[:3], ("issue", "close", "5"))
        self.assertEqual(self.call(["failure", "success"], [other]), [])


class WorkflowTests(unittest.TestCase):
    def test_every_scheduled_workflow_is_watched(self):
        scheduled = set()
        for path in WORKFLOWS.glob("*.y*ml"):
            text = path.read_text(encoding="utf-8")
            if re.search(r"^  schedule:", text, re.MULTILINE):
                scheduled.add(re.search(r"^name: (.+)$", text, re.MULTILINE).group(1))
        workflow = (WORKFLOWS / "scheduled-check-alarm.yml").read_text(encoding="utf-8")
        watched = workflow.split("    workflows:\n", 1)[1].split("    types:", 1)[0]
        self.assertTrue(scheduled)
        self.assertEqual({line.strip()[2:] for line in watched.splitlines()}, scheduled)

    def test_it_acts_on_scheduled_runs_only_and_can_write_only_issues(self):
        workflow = (WORKFLOWS / "scheduled-check-alarm.yml").read_text(encoding="utf-8")
        self.assertIn("if: github.event.workflow_run.event == 'schedule'", workflow)
        self.assertEqual(re.findall(r"(\w+): write", workflow), ["issues"])


if __name__ == "__main__":
    unittest.main()
