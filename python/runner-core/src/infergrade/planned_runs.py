"""Judge finished public-benchmark runs by a plan that was made before them. Experimental: it feeds no verdict, report or Hub surface.

`draft` writes the plan file from the pinned panel and from the request of each setup. The file ties every name to one setup: model file, server
build and settings, limits, harness, Runner code and seeds. `decide` reads it together with the runs. It uses the same rules as public_harness_compare for which
runs may be compared. It refuses runs of another setup than the one planned under that name, and runs that began before the plan.

The time in the file is its author's word. Only a digest that was recorded elsewhere before the first run shows that this plan came first.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import comparison_plan as plans
from . import public_harness as lane
from . import public_harness_compare as pairs

FILE_VERSION = "infergrade.planned_runs.experimental_v2"
_FIELDS = {"file_version", "panel_id", "panel_sha256", "metric", "seeds", "made_unix", "setups", "plan"}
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


def _setup(identity: Mapping[str, Any]) -> Dict[str, Any]:
    """A run's identity without its port and seed. The plan has the seeds, and the port is chosen when the server starts."""
    return pairs._settings({"identity": identity}, ("generation.seed",))


def setup_of(request: Any, cache: Path) -> Dict[str, Any]:
    """The setup that this run request will give, with the harness as it is installed now. The run checks the model and server files itself."""
    checked = lane.validate_request(request, vllm=True, cache_types=True)  # vLLM only to say below why not
    plans._need(checked["server"]["mode"] == "managed", "a plan needs llama.cpp servers that Runner starts. Nothing proves what an attached server runs, and runs on Runner's vLLM container cannot be planned yet")
    panel = lane.load_panel(checked["panel"])
    checked, problem = lane.documents.with_load(checked, panel)
    plans._need(not problem, problem or "")
    spec = lane.harness_pins(lane.load_pins(), panel["harness"])
    return _setup(lane._identity(checked, panel, lane._verified(lane.harness_home(spec, cache), spec, panel, cache), None))


def digest(made: Mapping[str, Any]) -> str:
    """Of the whole file: panel, metric, seeds, time, every setup and the plan."""
    check(made)
    return hashlib.sha256(json.dumps(made, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _questions(panel_id: str, metric: str, seeds: int, pool: bool) -> Dict[str, Any]:
    """What a plan has to say about this panel. Several seeds of a question, and the steps of a problem, are one group."""
    panel = lane.load_panel(panel_id)
    plans._need(metric in lane.METRICS[panel["benchmark"]], "%s has no metric of that name" % panel_id)
    steps = panel["steps"] if metric == lane.scicode.STEPS else [1] * len(panel["item_ids"])
    sizes, drawn = [size * seeds for size in steps], _pool(panel_id, panel) if pool else None
    plans._need(drawn or not pool, "the rule of %s does not make it a sample of a larger pool, so a plan can only speak for its own questions" % panel_id)
    how, size, name = drawn or ("fixed_set", sum(sizes), "the questions of %s" % panel_id)
    grades = "fractions" if metric in lane._CONTINUOUS else "right_or_wrong"
    # A pool counts in the same unit as the panel, so further seeds of a question do not use it up.
    return {"drawn": how, "unit": "group" if max(sizes) > 1 else "question", "grades": grades, "from": name, "pool_size": size * seeds if drawn else size,
            "count": sum(sizes), "units": len(sizes), "largest_unit": max(sizes), "units_sha256": plans.units_digest(dict(zip(map(str, panel["item_ids"]), sizes)))}


def draft(panel_id: str, metric: str, comparator: str, setups: Mapping[str, Any], margin: float, expected_spread: float, *, claim: str = plans.NO_DAMAGE,
          alpha: float = 0.05, seeds: Sequence[int] = (lane.SEED,), pool: bool = True, made_unix: Optional[int] = None) -> Dict[str, Any]:
    """The plan file. `setups` has one entry of `setup_of` for each name, the comparator included. `pool` says whether the answers are to speak
    for the panel's pool or for its own questions only."""
    plan = {"plan_version": plans.PLAN_VERSION, "comparator": comparator, "candidates": [name for name in setups if name != comparator], "claim": claim, "margin": margin, "alpha": alpha,
            "expected_spread": expected_spread, "questions": _questions(panel_id, metric, len(seeds), pool)}
    made = {"file_version": FILE_VERSION, "panel_id": panel_id, "panel_sha256": lane._digest(lane.load_panel(panel_id)), "metric": metric, "seeds": list(seeds),
            "made_unix": int(time.time()) if made_unix is None else made_unix, "setups": dict(setups), "plan": plan}
    check(made)
    return made


def _check_setups(made: Mapping[str, Any]) -> None:
    setups, comparator, seeds = made["setups"], made["plan"]["comparator"], made["seeds"]
    plans._need(isinstance(setups, dict) and set(setups) == {comparator, *made["plan"]["candidates"]}, "the file needs one setup for each name in the plan")
    seen: Dict[str, str] = {}
    for name, setup in setups.items():
        plans._need(isinstance(setup, dict) and setup == _setup(setup) and isinstance(setup.get("model"), dict) and isinstance(setup.get("server"), dict) and setup["model"].get("sha256")
                    and setup["server"].get("mode") == "managed" and isinstance(setup.get("generation"), dict), "%s is not a setup that a run request gives" % name)
        plans._need((setup.get("panel_id"), setup.get("panel_sha256")) == (made["panel_id"], made["panel_sha256"]), "%s has another panel than the plan" % name)
        plans._need(seeds == [lane.SEED] or lane.sampler(setup)["temperature"] > 0, "%s draws nothing at random, so other seeds than %d would repeat the same run" % (name, lane.SEED))
        same = seen.setdefault(lane._digest({**setup, "model": {key: value for key, value in setup["model"].items() if key != "label"}}), name)
        plans._need(same == name, "%s and %s are the same setup" % (same, name))
    as_reports = {name: {"identity": setup, "evidence_tier": "managed_local_run"} for name, setup in setups.items()}
    for name in made["plan"]["candidates"]:
        sides = as_reports[comparator], as_reports[name]
        problem = pairs.unfair(*sides, pairs._OTHER_CACHE if pairs._only_cache_differs(*sides) else pairs._OTHER_FILE)
        plans._need(not problem, "%s cannot be compared with %s: %s" % (name, comparator, problem))


def check(made: Any) -> None:
    plans._need(isinstance(made, dict) and set(made) == _FIELDS and made["file_version"] == FILE_VERSION, "a plan file has exactly the fields %s" % ", ".join(sorted(_FIELDS)))
    plans._need(type(made["made_unix"]) is int and made["made_unix"] > 0, "made_unix is the time the plan was made, in whole seconds")
    plans._need(isinstance(made["panel_id"], str) and isinstance(made["metric"], str), "panel_id and metric are names")
    seeds = made["seeds"]
    plans._need(isinstance(seeds, list) and 1 <= len(seeds) <= 100 and all(type(seed) is int and 1 <= seed <= lane.MAX_SEED for seed in seeds) and len(set(seeds)) == len(seeds),
                "seeds lists the seed of each run of a setup, every one once")
    plans._need(made["panel_sha256"] == lane._digest(lane.load_panel(made["panel_id"])), "%s is not the panel that was planned" % made["panel_id"])
    plans.check_plan(made["plan"])
    asked = made["plan"]["questions"]
    plans._need(asked == _questions(made["panel_id"], made["metric"], len(seeds), asked["drawn"] != "fixed_set"), "the plan describes other questions than the pinned panel %s" % made["panel_id"])
    _check_setups(made)


def _check_runs(made: Mapping[str, Any], name: str, reports: Sequence[pairs.Report]) -> None:
    """These are the planned runs of the setup with this name, and they came after the plan."""
    planned = made["setups"][name]
    for report in reports:
        found = _setup(report["identity"])
        other = sorted(key for key in {*planned, *found} if planned.get(key) != found.get(key))
        plans._need(not other, "a run given as %s is not the setup planned under that name. It differs in: %s" % (name, ", ".join(other)))
        plans._need(min(pairs._attempt_starts(report)) > made["made_unix"], "a run of %s began before the plan was made, so its result could have shaped the plan" % name)
    seeds = sorted(map(pairs._seed, reports))
    plans._need(seeds == sorted(made["seeds"]), "%s was planned with the seeds %s, and the runs have %s" % (name, sorted(made["seeds"]), seeds))


def _changes(comparator: Sequence[pairs.Report], candidate: Sequence[pairs.Report], metric: str) -> Dict[str, Dict[str, List[float]]]:
    """As graded, and with every cut-off question counted as lost and as won."""
    by_seed = pairs._by_seed({"comparator": comparator, "candidate": candidate}, True)
    before, after = ([item for pair in by_seed for item in pair[side]["items"]] for side in (0, 1))
    if lane.load_panel(by_seed[0][0]["identity"]["panel_id"])["benchmark"] == lane.documents.BENCHMARK:
        before, after = lane.documents.as_judged(before, after)
    return {name: pairs.changes(before, after, metric, counts) for name, counts in (("as_graded", None), ("cut_off_counted_as_lost", -1), ("cut_off_counted_as_won", 1))}


def decide(made: Mapping[str, Any], comparator: pairs.Folders, candidates: Mapping[str, Optional[pairs.Folders]], recorded_sha256: Optional[str] = None) -> Dict[str, Any]:
    """One answer for each planned setup. Give None for a setup that has no finished run: it still counts in the correction.

    `recorded_sha256` is the digest of the file as it was recorded elsewhere before the first run.
    """
    file_sha256 = digest(made)
    plans._need(recorded_sha256 in (None, file_sha256), "this is not the plan file whose digest was recorded")
    plan, metric = made["plan"], made["metric"]
    plans._need(set(candidates) == set(plan["candidates"]), "give the runs, or none, for each planned candidate and for no other")
    given = {name: folders for name, folders in candidates.items() if folders is not None}
    baseline, *others = pairs._reports(comparator, *given.values())
    for name, reports in ((plan["comparator"], baseline), *zip(given, others)):
        _check_runs(made, name, reports)
    results: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    details: Dict[str, Any] = {name: {"identity_sha256": None, "withheld_because": ["there is no finished run"], "compared_alone_today": None} for name in candidates}
    for name, reports in zip(given, others):
        found = pairs.compare(baseline, reports, plan["margin"], plan["alpha"], cache_types=True)  # refuses runs that differ in more than the setup
        weak = ["%s: %s" % (side, spot) for side, spots in found["weak_spots"].items() for spot in spots]
        details[name] = {"identity_sha256": found["identity_sha256"]["candidate"], "withheld_because": weak,
                         "compared_alone_today": {field: found["metrics"][metric][field] for field in ("difference", "interval", "verdict")}}
        if not weak:
            results[name] = _changes(baseline, reports, metric)
    ways = {way: plans.decide(plan, {name: results[name][way] if name in results else None for name in candidates})
            for way in ("as_graded", "cut_off_counted_as_lost", "cut_off_counted_as_won")}
    answers = {name: {**ways["as_graded"]["candidates"][name], **details[name], "with_cut_off_replies": {way: decision["candidates"][name]["answer"] for way, decision in ways.items()}}
               for name in plan["candidates"]}
    decision = {key: value for key, value in ways["as_graded"].items() if key not in ("plan", "plan_sha256")}  # that digest covers neither the metric nor the setups
    return {**decision, "publishable": False, "file": dict(made), "file_sha256": file_sha256,
            "plan_came_first": "the recorded digest matches this file" if recorded_sha256 else "not shown: no recorded digest was given, only the file's own time",
            "comparator_identity_sha256": [report["identity_sha256"] for report in baseline], "candidates": answers}
