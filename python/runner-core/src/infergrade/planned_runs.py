"""Judge finished public-benchmark runs by a plan that was made before them. Experimental: it feeds no verdict, report or Hub surface.

`draft` writes the plan file from the pinned panel. `decide` reads it together with the runs. It uses the same rules as
public_harness_compare for which runs may be compared, and refuses runs that began before the plan. The time in the file is its author's
word. To show it to others, publish the file's digest before the first run.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import comparison_plan as plans
from . import public_harness as lane
from . import public_harness_compare as pairs

FILE_VERSION = "infergrade.planned_runs.experimental_v1"
_FIELDS = {"file_version", "panel_id", "metric", "seeds", "made_unix", "plan"}
# Which panels speak for more than their own questions, by the rule pinned in each: (how they were drawn, items of the pool left out, the pool).
# Not here: LongBench v2 and SciCode, which hold all or nearly all questions that met their rule. BFCL, which also left out conversations by hand and by
# scenario. MRCR, whose rule does not say how many questions it chose from.
POOLS = {"mmlu-pro-compare-1000-v1": ("random_sample", 28, "the questions of MMLU-Pro without the 28 of mmlu-pro-28-v1"),
         "ifbench-30-v1": ("random_sample", 0, "the IFBench test questions"),
         "mmlu-pro-28-v1": ("stratified_sample", 0, "the questions of MMLU-Pro, two from each subject"),
         "bbeh-mini-46-v1": ("stratified_sample", 0, "the questions of BBEH mini, two from each task"),
         "super-gpqa-26-v1": ("stratified_sample", 0, "the questions of SuperGPQA, two from each discipline")}


def _pool(panel_id: str, panel: Mapping[str, Any]) -> Optional[Tuple[str, int, str]]:
    known = POOLS.get(panel.get("first_of") or panel_id) or POOLS.get(panel_id)
    return (known[0], panel["dataset"]["rows"] - known[1], known[2]) if known else None


def _questions(panel_id: str, metric: str, seeds: int, pool: bool) -> Dict[str, Any]:
    """What a plan has to say about this panel. Several seeds of a question, and the steps of a problem, are one group."""
    panel = lane.load_panel(panel_id)
    plans._need(metric in lane.METRICS[panel["benchmark"]], "%s has no metric of that name" % panel_id)
    plans._need(type(seeds) is int and 1 <= seeds <= 100, "seeds is the number of runs of each setup")
    steps = panel["steps"] if metric == lane.scicode.STEPS else [1] * len(panel["item_ids"])
    sizes, drawn = [size * seeds for size in steps], _pool(panel_id, panel) if pool else None
    plans._need(drawn or not pool, "the rule of %s does not make it a sample of a larger pool, so a plan can only speak for its own questions" % panel_id)
    how, size, name = drawn or ("fixed_set", sum(sizes), "the questions of %s" % panel_id)
    grades = "fractions" if metric in lane._CONTINUOUS else "right_or_wrong"
    # A pool counts in the same unit as the panel, so further seeds of a question do not use it up.
    return {"drawn": how, "unit": "group" if max(sizes) > 1 else "question", "grades": grades, "from": name, "pool_size": size * seeds if drawn else size,
            "count": sum(sizes), "units": len(sizes), "largest_unit": max(sizes)}


def draft(panel_id: str, metric: str, comparator: str, candidates: Sequence[str], margin: float, expected_spread: float, *, claim: str = plans.NO_DAMAGE,
          alpha: float = 0.05, seeds: int = 1, pool: bool = True, made_unix: Optional[int] = None) -> Dict[str, Any]:
    """The plan file. `pool` says whether the answers are to speak for the panel's pool or for its own questions only."""
    plan = {"plan_version": plans.PLAN_VERSION, "comparator": comparator, "candidates": list(candidates), "claim": claim, "margin": margin, "alpha": alpha,
            "expected_spread": expected_spread, "questions": _questions(panel_id, metric, seeds, pool)}
    made = {"file_version": FILE_VERSION, "panel_id": panel_id, "metric": metric, "seeds": seeds, "made_unix": int(time.time()) if made_unix is None else made_unix, "plan": plan}
    check(made)
    return made


def check(made: Any) -> None:
    plans._need(isinstance(made, dict) and set(made) == _FIELDS and made["file_version"] == FILE_VERSION, "a plan file has exactly the fields %s" % ", ".join(sorted(_FIELDS)))
    plans._need(type(made["made_unix"]) is int and made["made_unix"] > 0, "made_unix is the time the plan was made, in whole seconds")
    plans._need(isinstance(made["panel_id"], str) and isinstance(made["metric"], str), "panel_id and metric are names")
    plans.check_plan(made["plan"])
    asked = made["plan"]["questions"]
    plans._need(asked == _questions(made["panel_id"], made["metric"], made["seeds"], asked["drawn"] != "fixed_set"), "the plan describes other questions than the pinned panel %s" % made["panel_id"])


def _changes(comparator: Sequence[pairs.Report], candidate: Sequence[pairs.Report], metric: str) -> Dict[str, Dict[str, List[float]]]:
    """As graded, and with every cut-off question counted as lost and as won."""
    by_seed = pairs._by_seed({"comparator": comparator, "candidate": candidate}, True)
    before, after = ([item for pair in by_seed for item in pair[side]["items"]] for side in (0, 1))
    if lane.load_panel(by_seed[0][0]["identity"]["panel_id"])["benchmark"] == lane.documents.BENCHMARK:
        before, after = lane.documents.as_judged(before, after)
    return {name: pairs.changes(before, after, metric, counts) for name, counts in (("as_graded", None), ("cut_off_counted_as_lost", -1), ("cut_off_counted_as_won", 1))}


def decide(made: Mapping[str, Any], comparator: pairs.Folders, candidates: Mapping[str, Optional[pairs.Folders]]) -> Dict[str, Any]:
    """One answer for each planned setup. Give None for a setup that has no finished run: it still counts in the correction."""
    check(made)
    plan, metric = made["plan"], made["metric"]
    plans._need(set(candidates) == set(plan["candidates"]), "give the runs, or none, for each planned candidate and for no other")
    given = {name: folders for name, folders in candidates.items() if folders is not None}
    baseline, *others = pairs._reports(comparator, *given.values())
    results: Dict[str, Dict[str, Optional[plans.Changes]]] = {}
    details: Dict[str, Any] = {name: {"identity_sha256": None, "withheld_because": ["there is no finished run"], "compared_alone_today": None} for name in candidates}
    for reports in (baseline, *others):
        plans._need(len(reports) == made["seeds"], "the plan has %d runs for each setup" % made["seeds"])
        for report in reports:
            plans._need(report["identity"]["panel_id"] == made["panel_id"], "a run used another panel than the plan")
            plans._need(min(pairs._attempt_starts(report)) > made["made_unix"], "a run began before the plan was made, so its result could have shaped the plan")
    seen = {report["identity_sha256"] for reports in others for report in reports}
    plans._need(len(seen) == sum(map(len, others)), "one run was given for two candidates")
    for name, reports in zip(given, others):
        found = pairs.compare(baseline, reports, plan["margin"], plan["alpha"], cache_types=True)  # refuses runs that differ in more than the setup
        weak = ["%s: %s" % (side, spot) for side, spots in found["weak_spots"].items() for spot in spots]
        details[name] = {"identity_sha256": found["identity_sha256"]["candidate"], "withheld_because": weak,
                         "compared_alone_today": {field: found["metrics"][metric][field] for field in ("difference", "interval", "verdict")}}
        if not weak:
            results[name] = _changes(baseline, reports, metric)  # type: ignore[assignment]
    ways = {way: plans.decide(plan, {name: results[name][way] if name in results else None for name in candidates})
            for way in ("as_graded", "cut_off_counted_as_lost", "cut_off_counted_as_won")}
    answers = {name: {**ways["as_graded"]["candidates"][name], **details[name],
                      "with_cut_off_replies": {way: decision["candidates"][name]["answer"] for way, decision in ways.items()}} for name in plan["candidates"]}
    return {**ways["as_graded"], "publishable": False, "file": dict(made), "comparator_identity_sha256": [report["identity_sha256"] for report in baseline], "candidates": answers}
