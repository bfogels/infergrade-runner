#!/usr/bin/env python3
"""Keep one GitHub issue open while a scheduled workflow keeps failing.

Runs in .github/workflows/scheduled-check-alarm.yml after each scheduled run. It
reads the finished run from the event file, asks GitHub for the runs before it,
and writes only names, links and conclusions, never log text.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

THRESHOLD = 3
PASSED = "success"
# These say nothing about the check. Anything else that is not a success counts
# as a failure, "cancelled" included: a check that never finishes checks nothing.
IGNORED = {None, "", "skipped", "neutral", "stale"}


def recent_runs(finished, listed):
    """Return the runs that count, newest first.

    The finished run comes from the event because the list can lag behind it.
    """
    by_id = {run["id"]: run for run in listed}
    by_id[finished["id"]] = finished
    counted = [run for run in by_id.values() if run["conclusion"] not in IGNORED]
    return sorted(counted, key=lambda run: (run["created_at"], run["id"]), reverse=True)


def decide(runs, issue_is_open):
    """Return "open", "comment", "close" or "nothing" for runs ordered newest first."""
    if not runs:
        return "nothing"
    if runs[0]["conclusion"] == PASSED:
        return "close" if issue_is_open else "nothing"
    if issue_is_open:
        return "comment"
    latest = runs[:THRESHOLD]
    if len(latest) == THRESHOLD and all(run["conclusion"] != PASSED for run in latest):
        return "open"
    return "nothing"


def issue_title(name):
    return "Scheduled check keeps failing: %s" % name


def run_line(run):
    return "%s: %s" % (run["conclusion"], run["html_url"])


def issue_body(name, runs):
    lines = "\n".join("- " + run_line(run) for run in runs[:THRESHOLD])
    return (
        "The scheduled workflow **%s** has not passed on its last %d scheduled runs:\n\n%s\n\n"
        "Each further failure adds a comment. This issue closes when a scheduled run passes."
        % (name, THRESHOLD, lines)
    )


def gh(*args):
    return subprocess.run(["gh", *args], check=True, stdout=subprocess.PIPE, text=True).stdout


def main():
    finished = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))["workflow_run"]
    repository = os.environ["GH_REPO"]
    title = issue_title(finished["name"])

    listed = json.loads(gh(
        "api",
        "repos/%s/actions/workflows/%d/runs?event=schedule&branch=main&status=completed&per_page=20"
        % (repository, finished["workflow_id"]),
    ))["workflow_runs"]
    issues = json.loads(gh(
        "issue", "list", "--state", "open", "--author", "github-actions[bot]",
        "--limit", "100", "--json", "number,title",
    ))
    number = next((str(issue["number"]) for issue in issues if issue["title"] == title), None)

    runs = recent_runs(finished, listed)
    action = decide(runs, number is not None)
    print("%s: %s" % (finished["name"], action))
    if action == "open":
        # Assigning the owner notifies them even if they do not watch the repository.
        gh("issue", "create", "--title", title, "--body", issue_body(finished["name"], runs),
           "--assignee", repository.split("/")[0])
    elif action == "comment":
        gh("issue", "comment", number, "--body", "Still failing. " + run_line(runs[0]))
    elif action == "close":
        gh("issue", "close", number, "--comment", "Passing again. " + run_line(runs[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
