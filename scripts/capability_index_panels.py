#!/usr/bin/env python3
"""Write the mid-sized panels of the capability index run from the complete pinned panels.

  python3 scripts/capability_index_panels.py            # writes runtime/public_harness/panels/*.json
  python3 scripts/capability_index_panels.py --check    # exit 1 if the files differ from the rule
  python3 scripts/capability_index_panels.py --only automation-bench [--check]

A mid-sized panel is a part of a complete one, chosen by a hash of each item's id. No model's answers
were looked at. IFBench and MRCR need the prepared EvalScope harness (`infergrade public-benchmark prepare`,
and for MRCR `--panel mrcr-8needle-32k-v1`), because the digest of their rows is taken from the pinned data files.

The AutomationBench panels are drawn in another way, because the harness cannot be told which tasks to ask: they are
the first tasks of each domain after EvalScope's own shuffle. They need that harness (`prepare --harness automation`)
and are left alone where it is not prepared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_automation as automation_bench  # noqa: E402

PANELS = ROOT / "runtime/public_harness/panels"
LISTED = ("item_ids", "strata", "item_sha256", "sent_sha256")


def _rank(panel_id: str, item: Any) -> str:
    return hashlib.sha256(("%s:%s" % (panel_id, item)).encode()).hexdigest()


def part(whole: Dict[str, Any], panel_id: str, keep: List[int], rule: str) -> Dict[str, Any]:
    made = {**whole, "panel_id": panel_id, "selection_rule": rule, "part_of": whole["panel_id"]}
    for name in LISTED:
        if name in whole:
            made[name] = [whole[name][index] for index in keep]
    return made


def ifbench(count: int = 100) -> Dict[str, Any]:
    whole, panel_id = lane.load_panel("ifbench-300-v1"), "ifbench-%d-v1" % count
    ranked = sorted(range(len(whole["item_ids"])), key=lambda index: _rank(panel_id, whole["item_ids"][index]))
    made = part(whole, panel_id, sorted(ranked[:count]),
                "The %d items of ifbench-300-v1 whose sha256 of '%s:<key>' is smallest, kept in dataset order. "
                "Fixed before any model was run on this panel." % (count, panel_id))
    spec = lane.harness_pins(lane.load_pins(), "evalscope")
    rows = {row["key"]: row for row in lane.read_rows(lane.harness_home(spec, lane.default_cache()), whole)}
    made["rows_sha256"] = hashlib.sha256("".join(lane._canonical_row(rows[item]) for item in made["item_ids"]).encode()).hexdigest()
    return made


def bbeh(per_task: int = 5) -> Dict[str, Any]:
    whole = lane.load_panel("bbeh-mini-460-v1")
    tasks = sorted(set(whole["strata"]))
    panel_id = "bbeh-mini-%d-v1" % (per_task * len(tasks))
    keep: List[int] = []
    for task in tasks:
        members = [index for index, name in enumerate(whole["strata"]) if name == task]
        keep += sorted(members, key=lambda index: _rank(panel_id, whole["item_ids"][index]))[:per_task]
    return part(whole, panel_id, sorted(keep),
                "In each of the %d tasks of bbeh-mini-460-v1, the %s whose sha256 of '%s:<id>' is smallest, kept in "
                "the complete panel's order. Fixed before any model was run on this panel." % (
                    len(tasks), "%d items" % per_task if per_task > 1 else "item", panel_id))


def mrcr(count: int = 48) -> Dict[str, Any]:
    """The first items of the bin, whose order is already a hash order. Needs that bin's data file: `prepare --panel mrcr-8needle-32k-v1`."""
    whole = lane.load_panel("mrcr-8needle-32k-v1")
    spec = lane.harness_pins(lane.load_pins(), "evalscope")
    rows = lane.read_rows(lane.harness_home(spec, lane.default_cache()), whole)[:count]
    return {"schema_version": "infergrade.public_panel.experimental_v1", "panel_id": "mrcr-8needle-32k-%d-v1" % count, "first_of": "mrcr-8needle-32k-v1",
            "count": count, "selection_rule": "The first %d items of mrcr-8needle-32k-v1." % count,
            "rows_sha256": hashlib.sha256("".join(map(lane._canonical_row, rows)).encode()).hexdigest()}


# What a model that makes no call at all scores on the 102 tasks: none passes, and two get part of the credit, because
# some of their checks are that something stays as it was. Measured by playing such a model through the lane. A test does it again.
NOTHING_DONE = {"hr.workforce_planning_forecast": 0.8888888888888888, "hr.employee_directory_update": 0.14285714285714285}


def automation(sizes: tuple = (2, 5, 17), seed: int = 42) -> Dict[str, Dict[str, Any]]:
    """The first 2, 5 and 17 tasks of each of the six domains, in the order of EvalScope's own shuffle with its default seed.

    The harness has no option that names tasks. Its only choice is that shuffle and a number of tasks per domain, so the
    panels are drawn with it and not by a hash of each id. The list goes through the domains task by task, so each smaller
    panel is the start of the largest. Nothing is made where the harness is not prepared.
    """
    home = lane.harness_home(lane.harness_pins(lane.load_pins(), automation_bench.HARNESS), lane.default_cache())
    if not (home / "ready.json").is_file():
        print("automation-bench: not made or checked, the harness is not prepared (`infergrade public-benchmark prepare --harness automation`)")
        return {}
    automation_bench.verified(home)
    domains, most = automation_bench.DOMAINS, max(sizes)
    found = automation_bench.tasks(home, seed, most)
    drawn = [[task for task in found if task["domain"] == domain] for domain in domains]
    order = [tasks[place] for place in range(most) for tasks in drawn]
    pin = lane.load_pins()["scorers"][automation_bench.BENCHMARK]
    name = "automation-bench-%d-v1"
    whole = {
        "schema_version": "infergrade.public_panel.experimental_v1", "panel_id": name % len(order), "benchmark": automation_bench.BENCHMARK, "harness": automation_bench.HARNESS,
        "dataset": {"repository": "zapier/AutomationBench", "revision": pin["commit"], "license": pin["license"], "rows": sum(tasks[0]["rows"] for tasks in drawn),
                    "location": "inside the pinned automation-bench package, automationbench/domains/<domain>/tasks.py, the six public domains"},
        "shuffle_seed": seed, "min_context_tokens": 32768,
        "selection_rule": "In each of the six public domains, the first %d of its 100 tasks after EvalScope's own shuffle with seed %d, its default. "
                          "The list takes every domain's first task, then every domain's second, and so on, in the adapter's order of domains. "
                          "The same order serves all panels: %s. So each smaller panel is the start of the next. The harness can only be told a seed "
                          "and a number of tasks per domain, not which tasks to ask. Fixed before any model was run on these panels." % (
                              most, seed, " and ".join("%s takes the first %d of each domain" % (name % (size * len(domains)), size) for size in sizes[:-1])),
        "stratum_key": "domain",
        "passes_when_nothing_is_done": 0, "partial_credit_when_nothing_is_done": NOTHING_DONE,
        "item_ids": [task["task"] for task in order], "strata": [task["domain"] for task in order],
        "item_sha256": [task["item_sha256"] for task in order], "sent_sha256": [task["sent_sha256"] for task in order]}
    made = {whole["panel_id"]: whole}
    for size in sizes[:-1]:
        count = size * len(domains)
        made[name % count] = {"schema_version": whole["schema_version"], "panel_id": name % count, "first_of": whole["panel_id"], "count": count,
                              "selection_rule": "The first %d items of %s: %d tasks of each domain." % (count, whole["panel_id"], size), "passes_when_nothing_is_done": 0,
                              "partial_credit_when_nothing_is_done": {task: value for task, value in NOTHING_DONE.items() if task in whole["item_ids"][:count]}}
    return made


def planned() -> Dict[str, Dict[str, Any]]:
    return {**automation(), "ifbench-100-v1": ifbench(), "bbeh-mini-115-v1": bbeh(), "bbeh-mini-23-v1": bbeh(1), "mrcr-8needle-32k-48-v1": mrcr(),
            "mmlu-pro-compare-200-v1": {"schema_version": "infergrade.public_panel.experimental_v1",
                                        "panel_id": "mmlu-pro-compare-200-v1", "first_of": "mmlu-pro-compare-1000-v1", "count": 200}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", choices=("automation-bench",), help="Make or check these panels alone. They need no other harness.")
    args = parser.parse_args()
    wrong = []
    for name, panel in (automation() if args.only else planned()).items():
        path, text = PANELS / (name + ".json"), json.dumps(panel, indent=1, ensure_ascii=False) + "\n"
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                wrong.append(name)
        else:
            path.write_text(text, encoding="utf-8")
            print("%s: %d items" % (name, len(lane.load_panel(name)["item_ids"])))
    if wrong:
        print("differs from the rule: %s" % ", ".join(wrong))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
