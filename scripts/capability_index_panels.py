#!/usr/bin/env python3
"""Write the mid-sized panels of the capability index run from the complete pinned panels.

  python3 scripts/capability_index_panels.py            # writes runtime/public_harness/panels/*.json
  python3 scripts/capability_index_panels.py --check    # exit 1 if the files differ from the rule
  python3 scripts/capability_index_panels.py --only gpqa-diamond    # only the panels whose names start with this
  python3 scripts/capability_index_panels.py --only automation-bench [--check]

A mid-sized panel is a part of a complete one, chosen by a hash of each item's id. No model's answers
were looked at. IFBench and MRCR need the prepared EvalScope harness (`infergrade public-benchmark prepare`,
and for MRCR `--panel mrcr-8needle-32k-v1`), because the digest of their rows is taken from the pinned data files.

GPQA Diamond's three panels are written here whole, the complete one too. They need the prepared Inspect harness and
`prepare --panel gpqa-diamond-198-v1`: the pinned harness loads the pinned questions once and asks a stand-in on this
machine, and the panel keeps the digest of each question as it was loaded and as it was sent. No question text is kept.

The AutomationBench panels are drawn in another way, because the harness cannot be told which tasks to ask: they are
the first tasks of each domain after EvalScope's own shuffle. They need that harness (`prepare --harness automation`)
and are left alone where it is not prepared.

A prototype: batches 2 and later of GPQA Diamond (`--only gpqa-diamond-batch`), each a part of the complete panel that the
batches before it do not hold (docs/capability_index_batches.md). They need no harness: the complete panel lists a digest of
every question.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
from infergrade import capability_index_batches as batches  # noqa: E402
from infergrade import capability_index_definition as definition  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_gpqa  # noqa: E402
from infergrade import public_harness_automation as automation_bench  # noqa: E402

PANELS = ROOT / "runtime/public_harness/panels"
LISTED = ("item_ids", "strata", "item_sha256", "sent_sha256")
SCHEMA = "infergrade.public_panel.experimental_v1"
# GPQA Diamond: the authors' own archive at a fixed commit, the one file of it that the pinned harness reads, and the
# password that the authors' README gives for the archive. The second digest is also the one inspect_evals carries.
GPQA = "gpqa-diamond-198-v1"
GPQA_PARTS = (50, 100)
GPQA_DATA = {"file": "dataset.zip", "sha256": "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc", "size_bytes": 2348038,
             "member": "dataset/gpqa_diamond.csv", "member_sha256": "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
             "password": "deserted-untie-orchid", "license": "CC-BY-4.0", "rows": 198,
             "published_as": "idavidrein/gpqa@56686c06f5e19865c153de0fdb11be3890014df7"}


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


def _loaded_and_sent(panel: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every sample of an Inspect task, as the pinned harness loads it and sends it. A stand-in on this machine gives one
    fixed reply to everything, so no model is asked, and the harness has no other network."""
    home = lane.harness_home(lane.harness_pins(lane.load_pins(), "inspect"), lane.default_cache())
    lane.verify_prepared(home, lane.harness_pins(lane.load_pins(), "inspect"))
    with tempfile.TemporaryDirectory() as temporary, lane._replay({"": {"content": "ANSWER: A", "stop": "stop", "usage": {}}}, key=lambda asked: "") as base:
        scratch = Path(temporary)
        (scratch / ".env").write_text("")  # Inspect loads the nearest .env above it, which could change the prompts
        command = [str(home / "venv/bin/python"), "-I", "-m", "inspect_ai", "eval", panel["task"]]
        for name, value in sorted(panel["task_args"].items()):
            command += ["-T", "%s=%s" % (name, json.dumps(value))]
        command += ["--model", "openai-api/%s/stand-in" % lane.inspect_log.PROVIDER, "--log-format", "json", "--log-dir", str(scratch / "logs"),
                    "--display", "none", "--max-connections", "8"]
        done = subprocess.run(command, env=lane.harness_env(home, scratch, lane._inspect_env(home, panel, base, scratch, 60)), cwd=str(scratch),
                              stdin=subprocess.DEVNULL, capture_output=True, text=True)
        logs = sorted((scratch / "logs").glob("*.json"))
        log = lane._load(logs[-1]) if logs else {}
        if done.returncode or log.get("status") != "success":
            raise lane.HarnessError("the harness could not load %s: %s" % (panel["task"], (done.stderr.strip() or str(log.get("error")))[-600:]))
        return log["samples"]


def gpqa_diamond() -> Dict[str, Dict[str, Any]]:
    """All 198 questions in a hash order, and the first 50 and 100 of that order."""
    whole: Dict[str, Any] = {"schema_version": SCHEMA, "panel_id": GPQA, "benchmark": public_harness_gpqa.BENCHMARK, "harness": "inspect",
                             "task": "inspect_evals/gpqa_diamond", "task_args": {"cot": True, "shuffle_choices": 42}, "dataset": GPQA_DATA}
    samples = _loaded_and_sent(whole)
    if len(samples) != GPQA_DATA["rows"] or len({sample["id"] for sample in samples}) != len(samples) or {sample["epoch"] for sample in samples} != {1}:
        raise lane.HarnessError("the harness did not ask each of the %d questions once" % GPQA_DATA["rows"])
    samples.sort(key=lambda sample: _rank("gpqa-diamond-v1", sample["id"]))

    def floor(count: int) -> float:  # what guessing scores: the mean of one over the number of choices offered
        return round(sum(1 / len(sample["choices"]) for sample in samples[:count]) / count, 4)

    whole.update(
        selection_rule="All %d questions of GPQA Diamond, ordered by the sha256 of 'gpqa-diamond-v1:<Record ID>', smallest first. Nothing was chosen. "
                       "The smaller panels are the first items of this order. Fixed before any model was run on these panels." % len(samples),
        stratum_key="high_level_domain", floor=floor(len(samples)), item_ids=[sample["id"] for sample in samples],
        strata=[sample["metadata"]["high_level_domain"] for sample in samples], item_sha256=[lane.inspect_log.item_digest(sample) for sample in samples],
        sent_sha256=[hashlib.sha256(lane.inspect_log._text(sample["messages"][0]["content"]).encode()).hexdigest() for sample in samples])
    made = {GPQA: whole}
    for count in GPQA_PARTS:
        made["gpqa-diamond-%d-v1" % count] = {"schema_version": SCHEMA, "panel_id": "gpqa-diamond-%d-v1" % count, "first_of": GPQA, "count": count,
                                              "selection_rule": "The first %d items of %s." % (count, GPQA), "floor": floor(count)}
    return made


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


# A prototype. The benchmarks whose batches can be written from the complete panel's file alone: it lists a digest of every
# question, and what guessing scores is the same on every part (four answers to each question). The others need more, from a
# machine where their harness is prepared: IFBench, LiveCodeBench and MRCR a digest of the batch's rows in the pinned data
# file, and tau2 retail the number of the batch's tasks that pass when nothing is done.
BATCHED = ("gpqa_diamond",)


def batch_panels() -> Dict[str, Dict[str, Any]]:
    """Batches 2 and later: batch 1 is the quick tier's panel, which is there already."""
    made: Dict[str, Dict[str, Any]] = {}
    tiers = definition.tables(definition.load())[1]
    for component, one in batches.plan(tiers).items():
        whole = lane.load_panel(one["whole"])
        if component not in BATCHED:
            continue
        if list(whole["item_ids"]) != [item for items in one["batches"] for item in items]:
            raise lane.HarnessError("the batches of %s do not follow its order" % one["whole"])
        start = len(one["batches"][0])
        for number, items in enumerate(one["batches"][1:], 2):
            name = batches.panel_of(one, number)
            made[name] = {**part(whole, name, list(range(start, start + len(items))),
                                 "Batch %d of %d of %s: its items %d to %d, in its order. Batch 1 is %s. No batch holds an item of another, and together "
                                 "they are the complete panel. Fixed before any model was run on this panel." % (
                                     number, len(one["batches"]), one["whole"], start + 1, start + len(items), one["first"])),
                          "batch": number, "batches": len(one["batches"]), "first_item": start + 1}
            start += len(items)
    return made


def planned(only: str = "") -> Dict[str, Dict[str, Any]]:
    """`only` keeps the panels whose name starts with it, and prepares nothing that the others need."""
    makers = {"ifbench-100-v1": ifbench, "bbeh-mini-115-v1": bbeh, "bbeh-mini-23-v1": lambda: bbeh(1), "mrcr-8needle-32k-48-v1": mrcr,
              "mmlu-pro-compare-200-v1": lambda: {"schema_version": SCHEMA, "panel_id": "mmlu-pro-compare-200-v1", "first_of": "mmlu-pro-compare-1000-v1", "count": 200}}
    made = {name: make() for name, make in makers.items() if name.startswith(only)}
    if any(name.startswith(only) for name in [GPQA] + ["gpqa-diamond-%d-v1" % count for count in GPQA_PARTS]):
        made.update({name: panel for name, panel in gpqa_diamond().items() if name.startswith(only)})
    if "automation-bench".startswith(only) or only.startswith("automation-bench"):  # left alone where its harness is not prepared
        made.update({name: panel for name, panel in automation().items() if name.startswith(only)})
    made.update({name: panel for name, panel in batch_panels().items() if name.startswith(only)})
    return made


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", default="", metavar="NAME", help="Only the panels whose name starts with this, for example gpqa-diamond.")
    args = parser.parse_args()
    wrong = []
    for name, panel in planned(args.only).items():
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
