#!/usr/bin/env python3
"""Plan a comparison of several setups before their runs, then judge the runs by that plan. Experimental. See docs/planned_comparison.md.

It asks no model and grades nothing. It reads finished and regraded run folders of the public-harness lane.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "runner-core" / "src"))

from infergrade import comparison_plan as plans  # noqa: E402
from infergrade import planned_runs, unit_margin  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402


def _setup(text: str):
    name, _, request = text.partition("=")
    if not name or not request:
        raise argparse.ArgumentTypeError("write name=request.json")
    return name, Path(request)


def _candidate(text: str):
    name, found, folders = text.partition("=")
    if not found:
        raise argparse.ArgumentTypeError("write name=folder, name=folder,folder for several seeds, or name= if there is no finished run")
    return name, [Path(folder) for folder in folders.split(",")] if folders else None


def _write(path: Path, value) -> None:
    with open(path, "x", encoding="utf-8") as out:  # a plan or a decision is never overwritten
        json.dump(value, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    one = steps.add_parser("plan", help="Write the plan file, before any run.")
    one.add_argument("--panel", required=True)
    one.add_argument("--metric", required=True)
    one.add_argument("--comparator", required=True, type=_setup, help="name=request.json of the setup that the others are measured against")
    one.add_argument("--candidate", required=True, type=_setup, action="append", help="name=request.json, repeat for each setup")
    one.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "infergrade" / "harness", help="where the harness is installed")
    one.add_argument("--margin", required=True, type=float, help="0.05 means 5 points")
    one.add_argument("--expected-spread", required=True, type=float, help="the share of answers you expect to change. Rather too high than too low")
    one.add_argument("--claim", choices=(plans.NO_DAMAGE, plans.EQUIVALENT), default=plans.NO_DAMAGE)
    one.add_argument("--alpha", type=float, default=0.05)
    one.add_argument("--seed", type=int, action="append", help="repeat for each run of a setup. Needs a temperature above 0")
    one.add_argument("--these-questions-only", action="store_true", help="speak for the panel's own questions, not for the pool they were drawn from")
    two = steps.add_parser("decide", help="Judge finished runs by a plan file.")
    two.add_argument("--plan", required=True, type=Path)
    two.add_argument("--recorded-sha256", help="the file's digest as you recorded it elsewhere before the first run")
    two.add_argument("--comparator", required=True, type=Path, action="append", help="its run folder, repeat for each seed")
    two.add_argument("--candidate", required=True, type=_candidate, action="append", help="name=folder. name= if there is no finished run")
    for step in (one, two):
        step.add_argument("--output", required=True, type=Path)
    asked = parser.parse_args(arguments)
    try:
        if asked.step == "plan":
            named = [asked.comparator, *asked.candidate]
            plans._need(len({name for name, _request in named}) == len(named), "every setup needs a name of its own")
            setups = {name: planned_runs.setup_of(json.loads(request.read_text(encoding="utf-8")), asked.cache) for name, request in named}
            made = planned_runs.draft(asked.panel, asked.metric, asked.comparator[0], setups, asked.margin, asked.expected_spread, claim=asked.claim, alpha=asked.alpha,
                                      seeds=asked.seed or (lane.SEED,), pool=not asked.these_questions_only)
            _write(asked.output, made)
            plan, questions = made["plan"], made["plan"]["questions"]
            print("Digest of this file: %s\nRecord it elsewhere before the first run. Nothing else can show later that the plan came first.\nMethod: %s. The answers will be about %s"
                  % (planned_runs.digest(made), plans.method(plan), plans._covers(plan)))
            if plan["claim"] == plans.NO_DAMAGE and questions["unit"] == "question" and questions["grades"] == "right_or_wrong" and plans.method(plan) == "unit_margin":
                level = plan["alpha"] / 2 / len(plan["candidates"])
                print("An example, not a promise: if every question had the same chance of %g%% to change, each on its own, with gains as likely as losses, one named setup would get "
                      "\"no damage\" in about %.0f%% of cases at the correction's strictest step. Real questions differ, and then it can be far lower, down to never."
                      % (100 * plan["expected_spread"], 100 * unit_margin.chance_to_clear(questions["count"], plan["margin"], plan["expected_spread"], plan["expected_spread"], level)))
            return 0
        names = [name for name, _folders in asked.candidate]
        plans._need(len(set(names)) == len(names), "a candidate was given twice")
        found = planned_runs.decide(json.loads(asked.plan.read_text(encoding="utf-8")), asked.comparator, dict(asked.candidate), asked.recorded_sha256)
        _write(asked.output, found)
        print("Plan %s. That it came first: %s\nThe answers are about %s" % (found["file_sha256"], found["plan_came_first"], found["answer_is_about"]))
        for name, answer in found["candidates"].items():
            only = set(answer["with_cut_off_replies"].values()) != {answer["answer"]}
            print("%s: %s%s%s" % (name, answer["answer"], "  (only at this token limit)" if only else "", "  (%s)" % "; ".join(answer["withheld_because"]) if answer["withheld_because"] else ""))
        return 0
    except (plans.PlanError, lane.HarnessError, OSError, ValueError) as error:
        print("Refused: %s" % error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
