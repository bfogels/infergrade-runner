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
    one.add_argument("--comparator", required=True, help="the name of the setup that the others are measured against")
    one.add_argument("--candidate", required=True, action="append", help="the name of one setup, repeat for each")
    one.add_argument("--margin", required=True, type=float, help="0.05 means 5 points")
    one.add_argument("--expected-spread", required=True, type=float, help="the share of answers you expect to change. Rather too high than too low")
    one.add_argument("--claim", choices=(plans.NO_DAMAGE, plans.EQUIVALENT), default=plans.NO_DAMAGE)
    one.add_argument("--alpha", type=float, default=0.05)
    one.add_argument("--seeds", type=int, default=1)
    one.add_argument("--these-questions-only", action="store_true", help="speak for the panel's own questions, not for the pool they were drawn from")
    two = steps.add_parser("decide", help="Judge finished runs by a plan file.")
    two.add_argument("--plan", required=True, type=Path)
    two.add_argument("--comparator", required=True, type=Path, action="append", help="its run folder, repeat for each seed")
    two.add_argument("--candidate", required=True, type=_candidate, action="append", help="name=folder. name= if there is no finished run")
    for step in (one, two):
        step.add_argument("--output", required=True, type=Path)
    asked = parser.parse_args(arguments)
    try:
        if asked.step == "plan":
            made = planned_runs.draft(asked.panel, asked.metric, asked.comparator, asked.candidate, asked.margin, asked.expected_spread, claim=asked.claim, alpha=asked.alpha,
                                      seeds=asked.seeds, pool=not asked.these_questions_only)
            _write(asked.output, made)
            plan, questions = made["plan"], made["plan"]["questions"]
            print("Plan %s\nMethod: %s. The answers will be about %s" % (plans.digest(plan), plans.method(plan), plans._covers(plan)))
            if plan["claim"] == plans.NO_DAMAGE and questions["unit"] == "question" and plans.method(plan) == "unit_margin":
                level = plan["alpha"] / 2 / len(plan["candidates"])
                print("If nothing really changed and %g%% of the answers change, one named setup gets \"no damage\" with a chance of at least %.0f%%."
                      % (100 * plan["expected_spread"], 100 * unit_margin.chance_to_clear(questions["count"], plan["margin"], plan["expected_spread"], plan["expected_spread"], level)))
            return 0
        names = [name for name, _folders in asked.candidate]
        plans._need(len(set(names)) == len(names), "a candidate was given twice")
        found = planned_runs.decide(json.loads(asked.plan.read_text(encoding="utf-8")), asked.comparator, dict(asked.candidate))
        _write(asked.output, found)
        print("The answers are about %s" % found["answer_is_about"])
        for name, answer in found["candidates"].items():
            only = set(answer["with_cut_off_replies"].values()) != {answer["answer"]}
            print("%s: %s%s%s" % (name, answer["answer"], "  (only at this token limit)" if only else "", "  (%s)" % "; ".join(answer["withheld_because"]) if answer["withheld_because"] else ""))
        return 0
    except (plans.PlanError, lane.HarnessError, OSError, ValueError) as error:
        print("Refused: %s" % error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
