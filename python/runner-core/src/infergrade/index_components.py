"""Experimental: is a public benchmark fit to be shown as a component of a capability index?

Reads the draft rules in runtime/index_components and every finished, regraded run of the
public benchmark lane under one folder. Asks no model and grades nothing. Each gate can answer
"insufficient evidence", and that is the normal answer. There is no combined number and no
automatic winner here. See docs/index_components.md.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import itertools
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import paired_difference as paired
from . import public_harness as lane
from . import public_harness_compare as pair
from . import public_harness_evidence as evidence
from .paths import runner_root
from .statistical_bounds import wilson_score_interval

SPEC_VERSION = "infergrade.index_components.experimental_v1"
EVIDENCE_VERSION = "infergrade.index_evidence.experimental_v1"
REPORT_VERSION = "infergrade.index_components_report.experimental_v1"
NOT_PUBLIC = "Private working evidence. Nothing here is public, a ranking or a recommendation."
PASS, FAIL, OPEN = "pass", "fail", "insufficient_evidence"
GATES = ("integrity", "response_budget", "headroom_and_separation")
JUDGED = ("headline", "candidate")  # a candidate is measured like a headline component, but nothing may rest on it yet
# The benchmark lane's protocols that these rules were written for. A run that sent no thinking switch
# (default_v1) has no rule yet for its seeds or for what two models must share, so it is refused by name.
MODES = ("paired_v1", "reference_v1")
Answer = Dict[str, Any]


class RuleError(lane.HarnessError):
    """Refused by the index rules. The message is safe to show."""


# Specification ---------------------------------------------------------------------------------

def spec_path() -> Path:
    return runner_root() / "runtime" / "index_components" / "capability-index-v1.json"


def spec_digest(spec: Mapping[str, Any]) -> str:
    return lane._digest({key: value for key, value in spec.items() if key != "spec_sha256"})


def load_spec() -> Dict[str, Any]:
    spec = lane._load(spec_path())
    check_spec(spec)
    return spec


def rule(spec: Mapping[str, Any], group: str, name: str) -> Any:
    return spec["rules"][group][name]["value"]


def seeds_needed(spec: Mapping[str, Any], mode: str) -> int:
    """With thinking on, answers are drawn at random and one draw is not enough."""
    if mode not in MODES:
        raise RuleError("the index has no rules for the %s protocol" % mode)
    return rule(spec, "evidence", "seeds_with_thinking_on") if lane.PROTOCOLS[mode]["thinking"] is True else 1


def judged_parts(spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [part for part in spec["components"] if part["status"] in JUDGED]


def uncovered(spec: Mapping[str, Any]) -> List[str]:
    """Planned categories that no component measures."""
    return [category["id"] for category in spec["categories"] if not any(part["category"] == category["id"] for part in judged_parts(spec))]


def _at(spec: Mapping[str, Any], path: str) -> Any:
    """The value that a decision settles, such as rules.evidence.seeds_with_thinking_on or components.mrcr.planned_panel."""
    found: Any = spec
    for step in path.split("."):
        found = next(entry for entry in found if entry["id"] == step) if isinstance(found, list) else found[step]
    return found["value"] if isinstance(found, dict) and set(found) == {"value", "reason", "source"} else found


def check_spec(spec: Mapping[str, Any]) -> None:
    """Refuse a specification that was edited without a new digest, or that leaves a number unexplained."""
    if spec.get("spec_version") != SPEC_VERSION or spec.get("state") not in ("draft", "reviewed") or spec.get("publishable") is not False:
        raise RuleError("the index specification has an unknown version or state")
    if spec.get("spec_sha256") != spec_digest(spec):
        raise RuleError("the index specification does not match its digest; a change needs a new revision and digest")
    if not set(spec["modes"]) <= set(MODES) or spec["confirmation_mode"] not in (None, *spec["modes"]):
        raise RuleError("the index has rules for these protocols only: %s" % ", ".join(MODES))
    ids = [part["id"] for part in spec["components"]]
    if len(set(ids)) != len(ids) or set(spec["rules"]) != {*GATES, "evidence", "margins", "error_control"}:
        raise RuleError("the index specification repeats a component, or lacks a gate")
    for part in spec["components"]:
        if part["status"] not in (*JUDGED, "diagnostic") or (part["status"] in JUDGED) != (part["weight_percent"] > 0) or not part["reason"]:
            raise RuleError("%s needs a status that fits its weight, and a reason" % part["id"])
        if part["benchmark"] in lane.DIAGNOSTIC and part["status"] != "diagnostic":
            raise RuleError("%s is a diagnostic of the benchmark lane, so it cannot be judged here: %s" % (part["id"], lane.DIAGNOSTIC[part["benchmark"]]))
    for category in spec["categories"]:
        members = [part["weight_percent"] for part in judged_parts(spec) if part["category"] == category["id"]]
        if members and not math.isclose(sum(members), category["weight_percent"]):
            raise RuleError("the components of %s do not add up to its weight" % category["id"])
    if not math.isclose(sum(category["weight_percent"] for category in spec["categories"]), 100):
        raise RuleError("the category weights do not add up to 100")
    for group, rules in spec["rules"].items():
        for name, entry in rules.items():
            if set(entry) != {"value", "reason", "source"} or not entry["reason"] or not entry["source"]:
                raise RuleError("%s.%s needs a value, a reason and a source" % (group, name))
    if spec["state"] == "reviewed":
        waiting = [question["id"] for question in spec["open_questions"] if question["decision"] is None]
        blank = [part["id"] for part in spec["components"] if part["status"] == "headline" and (not part["planned_panel"]["panel_id"] or not part["reply_limit_tokens"])]
        if waiting or blank or not spec["review"] or not spec["confirmation_mode"]:
            raise RuleError("a reviewed specification still has open points: %s" % ", ".join(waiting + blank or ["review"]))
        for question in spec["open_questions"]:  # a decision that the rules do not carry out is no decision
            if question["settles"] and _at(spec, question["settles"]) != question["decision"]:
                raise RuleError("the decision on %s is %r, but the rules say %r" % (question["id"], question["decision"], _at(spec, question["settles"])))


# Evidence --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Run:
    """One finished run of one panel. `passed` holds one bit per question, in the panel's order."""
    folder: str
    setup: str
    family: str
    checkpoint: str
    strong: bool
    benchmark: str
    panel: str
    items: Tuple[Any, ...]
    mode: str
    limit: int
    seed: int = 1
    passed: Optional[int] = None
    values: Optional[Tuple[float, ...]] = None  # scores that are not only right or wrong
    cut_off: int = 0
    weak: Tuple[str, ...] = ()  # why no call may rest on it
    authors: Optional[bool] = True  # the authors' own scorer agreed, or None if it was not asked
    started: Tuple[float, ...] = ()
    cost: Optional[Mapping[str, Any]] = None
    fixed: Optional[Mapping[str, Any]] = None  # what has to match before two models are compared
    report: Optional[Mapping[str, Any]] = field(default=None, repr=False, compare=False)

    @property
    def grades(self) -> List[float]:
        return list(self.values) if self.values is not None else [float((self.passed or 0) >> n & 1) for n in range(len(self.items))]

    @property
    def score(self) -> float:
        return math.fsum(self.values) / len(self.values) if self.values is not None else _ones(self.passed or 0) / len(self.items)

    @property
    def sound(self) -> bool:
        """No weak spot except cut-off replies, which have their own gate."""
        return len(self.weak) == int(self.cut_off > pair.MAX_CUT_OFF * len(self.items))

    def score_on(self, items: Sequence[Any]) -> float:
        grades = dict(zip(self.items, self.grades))
        return math.fsum(grades[item] for item in items) / len(items)


@dataclass(frozen=True)
class Decision:
    reference: str
    candidate: str
    kind: str  # same_checkpoint, same_family or cross_family


def _ones(bits: int) -> int:
    return bin(bits).count("1")


def check_setups(values: Any) -> Dict[str, Dict[str, Any]]:
    """Setups by name. A file belongs to one setup only, so a label cannot stand for another model."""
    setups = [lane._exact(value, "setup", {"setup": str, "family": str, "checkpoint": str, "quant": str, "strong": bool, "gpus": int, "model_sha256": str}) for value in values]
    for name in ("setup", "model_sha256"):
        if len({setup[name] for setup in setups}) != len(setups):
            raise RuleError("two setups share one %s" % name)
    if any(setup["gpus"] < 1 for setup in setups) or len({(setup["checkpoint"], setup["family"], setup["strong"]) for setup in setups}) != len({setup["checkpoint"] for setup in setups}):
        raise RuleError("every setup needs at least one GPU, and a checkpoint has one family and one size class")
    return {setup["setup"]: setup for setup in setups}


def check_decisions(values: Any, setups: Mapping[str, Mapping[str, Any]]) -> List[Decision]:
    decisions = []
    for value in values:
        if not isinstance(value, list) or len(value) != 2 or any(name not in setups for name in value) or value[0] == value[1]:
            raise RuleError("a decision is a pair [reference, candidate] of two different listed setups")
        one, two = (setups[name] for name in value)
        decisions.append(Decision(*value, kind="same_checkpoint" if one["checkpoint"] == two["checkpoint"] else "same_family" if one["family"] == two["family"] else "cross_family"))
    if len({frozenset((decision.reference, decision.candidate)) for decision in decisions}) != len(decisions):
        raise RuleError("a decision is listed twice")
    return decisions


def read_runs(base: Path, setups: Mapping[str, Mapping[str, Any]]) -> Tuple[List[Run], List[Dict[str, Any]]]:
    """(runs, not counted). Every run under the folder is either used or named with the reason. Nobody lists them by hand."""
    runs, refused, files = [], [], {setup["model_sha256"]: setup for setup in setups.values()}
    for folder in _folders(base):
        name = str(folder.relative_to(base))
        try:
            if folder.is_symlink():
                raise RuleError("it is a link and is not followed")
            runs.append(_read_run(folder, name, files))
        except (lane.HarnessError, KeyError, TypeError, ValueError) as error:
            refused.append({"run": name, **_about(folder, files), "because": str(error) if isinstance(error, lane.HarnessError) else "its report has an unexpected shape"})
    seen: Dict[float, str] = {}
    copies = {}
    for run in runs:
        for start in set(run.started):  # Only a collision between different folders is a copy.
            if start in seen:
                copies[run.folder] = copies[seen[start]] = "two runs are copies of one run, or share replies from one attempt"
            seen[start] = run.folder
    refused += [{"run": run.folder, "benchmark": run.benchmark, "setup": run.setup, "because": copies[run.folder]} for run in runs if run.folder in copies]
    return [run for run in runs if run.folder not in copies], refused


def _folders(base: Path) -> List[Path]:
    """Folders of the public benchmark lane, also unfinished ones. Reports of other lanes are not benchmark runs."""
    if not base.is_dir():
        raise RuleError("the folder of runs does not exist")
    found = []
    for here, folders, names in os.walk(str(base)):
        found += [Path(here, name) for name in folders if Path(here, name).is_symlink()]
        folders[:] = [name for name in folders if name != "private"]
        if {"run.json", "report.json"} & set(names):
            try:
                version = str(lane._load(Path(here, "report.json")).get("report_version")) if "report.json" in names else lane.REPORT_VERSION
            except (OSError, ValueError, AttributeError):
                version = lane.REPORT_VERSION
            if version.startswith("infergrade.public_harness_report"):
                found.append(Path(here))
    return sorted(found)


def _about(folder: Path, files: Mapping[str, Mapping[str, Any]]) -> Dict[str, Optional[str]]:
    """Which benchmark and setup a run that cannot be counted belongs to, as far as it says."""
    about: Dict[str, Optional[str]] = {"benchmark": None, "setup": None}
    for name in ("report.json", "run.json"):
        try:
            identity = lane._load(folder / name)["identity"]
            about["setup"] = about["setup"] or (files.get(identity["model"].get("sha256") or "") or {}).get("setup")
            about["benchmark"] = about["benchmark"] or lane.load_panel(identity["panel_id"])["benchmark"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError, lane.HarnessError):
            continue
    return about


def check_generations(attempts: Sequence[Mapping[str, Any]], items: Sequence[Mapping[str, Any]], *, many_replies: bool, most_replies_per_item: Optional[int] = None) -> None:
    """Require server coverage even on resume. An interrupted attempt can lose one reply before saving it, and where an item is many
    replies all of the item that was under way: at most `most_replies_per_item`, where the run's settings name it."""
    problem = evidence.generation_problem(attempts, items, many_replies=many_replies, most_replies_per_item=most_replies_per_item)
    if problem:
        raise RuleError(problem)


def _binary_passes(metric: str, scores: Sequence[float]) -> int:
    # SciCode reports the count of passing steps per problem. Even a count of one
    # need not mean that the whole problem passed. Its index unit is undecided.
    if metric == "subproblems" or any(value not in (0, 1) for value in scores):
        raise RuleError("the index has no binary decision rule for %s" % metric)
    return sum(1 << n for n, score in enumerate(scores) if score == 1)


def _read_run(folder: Path, name: str, files: Mapping[str, Mapping[str, Any]]) -> Run:
    report, authors = pair.load_with_parity(folder)
    identity, items = report["identity"], report["items"]
    if identity["protocol"] not in MODES:
        raise RuleError("the index has no rules for the %s protocol; keep such runs in another folder" % identity["protocol"])
    if lane.kv_cache.FIELD in identity["server"]:  # also when every run names the same types: nothing here would say so
        raise RuleError("the index has no rules for runs that name KV cache types; keep such runs in another folder")
    setup = files.get(identity["model"].get("sha256") or "")
    if not setup:
        raise RuleError("its model file belongs to no listed setup")
    benchmark = lane.load_panel(identity["panel_id"])["benchmark"]
    metric = lane.METRICS[benchmark][0]  # the benchmark's own primary score
    scores = [item["scores"][metric] for item in items]
    # AutomationBench's settings name the most replies that one task can have. Elsewhere the longest item of the run stands in for it.
    check_generations(report["attempts"], items, many_replies=benchmark in getattr(lane, "MANY_REPLIES", ()), most_replies_per_item=(identity.get("harness") or {}).get("turns"))
    continuous = metric in lane._CONTINUOUS
    return Run(
        folder=name, seed=pair._seed(report), setup=setup["setup"], family=setup["family"], checkpoint=setup["checkpoint"], strong=setup["strong"], benchmark=benchmark, panel=identity["panel_id"],
        items=tuple(item["item_id"] for item in items), mode=identity["protocol"], limit=identity["limits"]["output_tokens_per_item"],
        passed=None if continuous else _binary_passes(metric, scores), values=tuple(scores) if continuous else None,
        cut_off=sum(item["hit_token_cap"] for item in items), weak=tuple(pair.weak_spots(report)),
        authors=authors, started=pair._attempt_starts(report),
        cost=_cost(report, setup["gpus"]), fixed=_fixed(report), report=report)


def _cost(report: Mapping[str, Any], gpus: int) -> Dict[str, Any]:
    """A time or count that was not measured stays missing. It never becomes zero. One that cannot be true is refused."""
    def total(values: Sequence[Any]) -> Optional[float]:
        if any(type(value) in (int, float) and not 0 <= value <= _MOST for value in values):  # also NaN and infinity
            raise RuleError("a run reports a time or token count that cannot be true")
        return math.fsum(values) if values and all(type(value) in (int, float) and value > 0 for value in values) else None
    wall = total(pair._attempt_times(report, allow_missing=True))
    return {"machine_hours": wall and wall / 3600, "gpu_hours": wall and wall * gpus / 3600, "input_tokens": total([item["input_tokens"] for item in report["items"]]),
            "output_tokens": total([item["output_tokens"] for item in report["items"]]), "answer_seconds": total([item["seconds"] for item in report["items"]])}


_MOST = 10 ** 9  # tokens in one reply, or seconds: far beyond any real run, and small enough to add up safely


def _fixed(report: Mapping[str, Any]) -> Dict[str, Any]:
    """What two models must share. Their own chat template, layer count and, with thinking on, their makers' sampler may differ."""
    identity, seen = report["identity"], report.get("reported_server") or {}
    generation = identity.get("generation") or {}
    if identity["protocol"] == "reference_v1":
        generation = {name: generation.get(name) for name in ("max_tokens", "seed", "timeout")}
    return {"panel": identity["panel_sha256"], "protocol": identity["protocol"], "harness": identity.get("harness"), "Runner version": identity.get("runner"),
            "server": identity.get("server"), "generation settings": generation, "server build": seen.get("build"), "context": seen.get("context_tokens_per_slot"), "slots": seen.get("slots"),
            "reply limit": identity["limits"]["output_tokens_per_item"], "every layer on the GPU": seen.get("gpu_layers_offloaded") == seen.get("gpu_layers_total")}


def not_comparable(one: Run, two: Run) -> Optional[str]:
    """Why no call may rest on this pair."""
    if one.checkpoint == two.checkpoint and one.report and two.report:
        problem = pair.unfair(one.report, two.report)
        if problem:
            return problem
    elif one.fixed != two.fixed:
        return "the runs also differ in: " + ", ".join(name for name in one.fixed or {} if (one.fixed or {})[name] != (two.fixed or {}).get(name))
    weak = ["%s: %s" % (run.setup, spot) for run in (one, two) for spot in run.weak]
    return "; ".join(weak) or None


def mean_score(runs: Sequence[Run]) -> float:
    return math.fsum(run.score for run in runs) / len(runs)


def repeats_it(first: Run, other: Run) -> bool:
    """The same setup once more, with the same or another seed. A seed without any effect proves nothing."""
    if not first.report or not other.report:
        return not not_comparable(first, other)
    idle = pair._seed(first.report) != pair._seed(other.report) and pair._drawn(first.report) == pair._drawn(other.report)
    return not idle and first.sound and other.sound and not pair.unfair(first.report, other.report, pair._OTHER_DRAW)


# Statistics ------------------------------------------------------------------------------------

def compare(reference: Sequence[Run], candidate: Sequence[Run], margin: float, alpha: float) -> Answer:
    """Candidate minus reference on identical questions and seeds, as graded and with every cut-off reply counted as lost and as won.

    Real runs go through the comparison command's own check. Invented runs have no replies that could be cut off.
    """
    if any(one.items != two.items for one, two in zip(reference, candidate)):
        raise RuleError("two runs of one panel hold different questions")
    if not all(run.report for run in (*reference, *candidate)):
        (one,), (two,) = reference, candidate
        a, b = one.passed or 0, two.passed or 0
        answer = paired.compare(_ones(b & ~a), _ones(a & ~b), len(one.items), margin, alpha)
        return {**answer, "ways": [answer], "budget_label": None}
    before, after = ([item for run in runs for item in run.report["items"]] for runs in (reference, candidate))  # type: ignore[index]
    answer = pair._three_ways(before, after, reference[0].limit, lane.METRICS[reference[0].benchmark][0], margin, alpha, False)
    return {**answer, "ways": [answer, *({**answer, **answer["cut_off_check"][name]} for name in ("cut_off_counted_as_lost", "cut_off_counted_as_won"))]}


def score_interval(runs: Sequence[Run], alpha: float) -> Optional[Tuple[float, float]]:
    """For one setup's own score. Several seeds or scores between 0 and 1 are resampled by whole question."""
    first = runs[0]
    if len(runs) == 1 and first.values is None:
        return wilson_score_interval(_ones(first.passed or 0), len(first.items), 1 - alpha)
    try:
        return paired.clustered_interval({str(item): grades for item, grades in zip(first.items, zip(*(run.grades for run in runs)))}, alpha / 2)
    except paired.TooFewChanges:
        return None


def call(answer: Answer) -> Optional[str]:
    """Which setup this answer favours, "equivalent", or None. Winning needs the interval of the difference, not two overlapping ones."""
    if answer.get("change_detected"):
        return "candidate" if answer["change_detected"] == "gain" else "reference"
    inside = answer["verdict"] == "no_damage_beyond_margin" and answer["interval"][1] < answer["margin"]
    return "equivalent" if inside else None


# One field of setups ---------------------------------------------------------------------------

class Field:
    """Runs, the setups and runs that were planned, the decisions, and the rules. Built from files, or by the simulation."""

    def __init__(self, spec: Mapping[str, Any], runs: Sequence[Run], decisions: Sequence[Decision], refused: Sequence[Mapping[str, Any]] = (),
                 setups: Sequence[str] = (), plan: Optional[Sequence[Mapping[str, Any]]] = None) -> None:
        self.spec, self.decisions, self.refused, self.plan = spec, list(decisions), list(refused), plan
        self.setups = list(setups) or sorted({run.setup for run in runs})
        self.runs, self.unplanned = self._planned(runs)
        self.alpha = rule(spec, "error_control", "alpha")
        self._lanes: Dict[Tuple[str, str], Dict[Tuple[str, int], Dict[str, List[Run]]]] = {}
        for run in sorted(self.runs, key=lambda run: run.started):
            self._lanes.setdefault((run.benchmark, run.mode), {}).setdefault((run.panel, run.limit), {}).setdefault(run.setup, []).append(run)
        self._answers: Dict[Any, Answer] = {}

    def _planned(self, runs: Sequence[Run]) -> Tuple[List[Run], List[str]]:
        """(runs to use, folders of runs that nobody planned). Runs with more room are planned for whoever runs out of it."""
        if self.plan is None:
            return list(runs), []
        left = {(entry["benchmark"], entry["setup"], seed): 1 + (entry["repeats"] if place == 0 else 0) for entry in self.plan for place, seed in enumerate(entry["seeds"])}
        parts, use, rest = {part["benchmark"]: part for part in judged_parts(self.spec)}, [], []
        factor = rule(self.spec, "response_budget", "limit_factor")
        for run in sorted(runs, key=lambda run: run.started):
            part, key = parts.get(run.benchmark), (run.benchmark, run.setup, run.seed)
            fits = part is not None and run.mode == self.spec["confirmation_mode"] and key in left
            limit = part["reply_limit_tokens"] if part else None
            if fits and limit and run.panel == (part["rerun_panel"] or part["planned_panel"]["panel_id"]) and run.limit == factor * limit:  # type: ignore[index]
                use.append(run)
            elif fits and run.panel == part["planned_panel"]["panel_id"] and run.limit == limit and left[key]:  # type: ignore[index]
                left[key] -= 1
                use.append(run)
            else:
                rest.append(run.folder)
        return use, rest

    def lanes(self, benchmark: str, mode: str) -> Dict[Tuple[str, int], Dict[str, List[Run]]]:
        return self._lanes.get((benchmark, mode), {})

    def lane(self, part: Mapping[str, Any], mode: str) -> Tuple[Optional[Tuple[str, int]], Dict[str, List[Run]], bool]:
        """(panel and reply limit, runs per setup, is it the planned one). Without planned runs, the widest screen."""
        lanes, plan = self.lanes(part["benchmark"], mode), part["planned_panel"]["panel_id"]
        if not lanes:
            return None, {}, False

        def rank(key: Tuple[str, int]) -> Tuple[Any, ...]:
            return key[0] == plan, part["reply_limit_tokens"] in (None, key[1]), len(lanes[key]), len(next(iter(lanes[key].values()))[0].items), key[1]
        best = max(lanes, key=rank)
        return best, lanes[best], bool(plan) and best[0] == plan and part["reply_limit_tokens"] in (None, best[1])

    @staticmethod
    def used(tries: Sequence[Run]) -> List[Run]:
        """The earliest run of each seed, so that nobody can pick the best."""
        first: Dict[int, Run] = {}
        for run in tries:
            first.setdefault(run.seed, run)
        runs = [first[seed] for seed in sorted(first)]
        # Matching the two sides within each seed does not prevent a joint
        # settings change between seeds. Check repeats before dropping them.
        reports = [run.report for run in tries if run.report]
        for report in reports[1:]:
            problem = pair.unfair(reports[0], report, pair._OTHER_DRAW)
            if problem:
                reason = "the runs are not one setup: " + problem
                return [replace(run, weak=(*run.weak, reason)) for run in runs]
        drawn = [pair._drawn(run.report) for run in runs if run.report]
        idle = any(one == two for one, two in itertools.combinations(drawn, 2))
        return [replace(run, weak=(*run.weak, pair._IDLE_SEED)) for run in runs] if idle else runs

    def missing_runs(self, part: Mapping[str, Any], mode: str) -> List[Dict[str, Any]]:
        """Planned runs that are not there. Without a plan, every listed setup is expected to have one."""
        key, runs, _ = self.lane(part, mode)
        if self.plan is None:
            elsewhere = {run.setup for found in self.lanes(part["benchmark"], mode).values() for tries in found.values() for run in tries}
            return [{"setup": setup, "because": "%s has no run of %s at %s tokens%s" % (setup, key[0], format(key[1], ","), " (its other runs are under \"not shown\")" if setup in elsewhere else "")}
                    for setup in self.setups if key and setup not in runs]
        found = []
        for entry in (entry for entry in self.plan if entry["benchmark"] == part["benchmark"]):
            for place, seed in enumerate(entry["seeds"]):
                have, want = sum(run.seed == seed for run in runs.get(entry["setup"], [])), 1 + (entry["repeats"] if place == 0 else 0)
                if have < want:
                    found.append({"setup": entry["setup"], "because": "%s, seed %d: %d of %d planned runs" % (entry["setup"], seed, have, want)})
        return found

    def margin(self, decision: Decision) -> float:
        return rule(self.spec, "margins", "same_checkpoint" if decision.kind == "same_checkpoint" else "cross_model")

    def answer(self, runs: Mapping[str, List[Run]], decision: Decision, alpha: Optional[float] = None) -> Optional[Answer]:
        """None if a setup has no run here. An answer that may not be used has no call and says why."""
        if decision.reference not in runs or decision.candidate not in runs:
            return None
        first, alpha = runs[decision.reference][0], alpha or self.alpha
        key = (first.benchmark, first.panel, first.mode, first.limit, decision, alpha)
        if key not in self._answers:
            one, two = (self.used(runs[setup]) for setup in (decision.reference, decision.candidate))
            seeds = [[run.seed for run in side] for side in (one, two)]
            problem = "the reference used seeds %s and the candidate %s" % tuple(seeds) if seeds[0] != seeds[1] or not seeds[0] else next(
                filter(None, itertools.starmap(not_comparable, zip(one, two))), None)
            if problem:
                self._answers[key] = {"withheld_because": problem, "call": None, "interval": None, "ways": []}
            else:
                found = compare(one, two, self.margin(decision), alpha)
                calls = {call(way) for way in found["ways"]}  # a call that depends on the cut-off replies is none
                self._answers[key] = {**found, "withheld_because": found.get("withheld_because"), "call": calls.pop() if len(calls) == 1 else None}
        return self._answers[key]

    def sound(self, runs: Mapping[str, List[Run]]) -> Dict[str, List[Run]]:
        """Setups that count: enough seeds, and no weak spot except cut-off replies, which have their own gate."""
        found = {}
        for setup, tries in runs.items():
            used = self.used(tries)
            if len(used) >= self.seeds(tries[0].mode) and all(run.sound for run in used):
                found[setup] = used
        return found

    def seeds(self, mode: str) -> int:
        return seeds_needed(self.spec, mode)

    def short_of_field(self, part: Mapping[str, Any], mode: str) -> List[str]:
        """What is missing before a gate may pass or fail."""
        _, runs, planned = self.lane(part, mode)
        missing = [] if planned else ["no run of the planned panel at the planned reply limit"]
        first = [used[0] for used in self.sound(runs).values()]
        for name, count in (("checkpoints", len({run.checkpoint for run in first})), ("families", len({run.family for run in first})),
                            ("strong_checkpoints", len({run.checkpoint for run in first if run.strong}))):
            needed = rule(self.spec, "headroom_and_separation", name)
            if count < needed:
                missing.append("%d of %d %s" % (count, needed, name.replace("_", " ")))
        few = sorted(setup for setup, tries in runs.items() if len(self.used(tries)) < self.seeds(mode))
        missing += ["fewer than %d seeds: %s" % (self.seeds(mode), ", ".join(few))] if few else []
        return missing + ["missing: " + entry["because"] for entry in self.missing_runs(part, mode)]

    def call_of(self, part: Mapping[str, Any], mode: str, decision: Decision) -> Optional[str]:
        return (self.answer(self.lane(part, mode)[1], decision) or {}).get("call")

    def check(self, part: Mapping[str, Any], mode: str, decision: Decision) -> Optional[Dict[str, Any]]:
        """Check the same setups on a larger, disjoint panel at the original per-question limit."""
        key, own, _ = self.lane(part, mode)
        sides = (decision.reference, decision.candidate)
        if not key or not all(side in own for side in sides):
            return None
        asked, best = set(own[decision.reference][0].items), None
        # A longer panel may need a larger total allowance, but each question gets the same budget.
        free = ("panel_id", "panel_sha256", "model.label", "limits.total_output_tokens", "limits.wall_seconds")
        for (panel, limit), runs in self.lanes(part["benchmark"], mode).items():
            if limit != key[1] or not all(side in runs for side in sides):
                continue
            items = runs[decision.reference][0].items
            if len(items) <= len(asked) or asked.intersection(items) or (best and len(items) <= best["items"]):
                continue
            if not all(_matched_draws(self.used(own[side]), self.used(runs[side]), part, free) for side in sides):
                continue
            answer = self.answer(runs, decision)
            if answer:
                best = {"panel": panel, "items": len(items), "call": answer["call"], "answer": answer}
        return best


def judged(first: Optional[str], check: Optional[Mapping[str, Any]]) -> Optional[str]:
    """right, wrong, not_settled or None if nothing can tell. A check without a call proves nothing either way."""
    if first is None or check is None:
        return None
    found = check["answer"]
    if first == "equivalent":
        beyond = found.get("verdict") == "damage_beyond_margin" or (found.get("interval") and found["interval"][0] > found["margin"])
        return "wrong" if beyond else "right" if check["call"] == "equivalent" else "not_settled"
    return "not_settled" if check["call"] in (None, "equivalent") else "right" if check["call"] == first else "wrong"


# Gates -----------------------------------------------------------------------------------------

def _gate(result: str, because: Sequence[str], **numbers: Any) -> Dict[str, Any]:
    return {"result": result, "because": list(because), **numbers}


def integrity(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    _, runs, _ = field.lane(part, mode)
    refused = [entry for entry in field.refused if entry["benchmark"] in (part["benchmark"], None)]
    problems = ["%s: %s" % (entry["run"], entry["because"]) for entry in refused] if len(refused) > rule(field.spec, "integrity", "refused_runs") else []
    missing = field.short_of_field(part, mode)
    if part["regrade"] == "harness_and_authors" and any(not run.authors for tries in runs.values() for run in tries):
        missing.append("no regrade by the authors' own scorer")
    return _decided(problems, missing, {"counted": sum(map(len, runs.values())), "refused": len(refused)})


def _matched_rerun(first: Sequence[Run], more: Sequence[Run], part: Mapping[str, Any]) -> bool:
    """Only the reply budget and a previously named subset may change."""
    free = pair._OTHER_LIMIT + (("panel_id", "panel_sha256") if part["rerun_panel"] else ())
    return set(more[0].items) <= set(first[0].items) and _matched_draws(first, more, part, free)


def _matched_draws(first: Sequence[Run], more: Sequence[Run], part: Mapping[str, Any], free: Tuple[str, ...]) -> bool:
    """Check each setup across panels, even if both sides changed together."""
    if [run.seed for run in first] != [run.seed for run in more]:
        return False
    for before, after in zip(first, more):
        if not before.sound or not after.sound or (part["regrade"] == "harness_and_authors" and not after.authors):
            return False
        if before.report and after.report and pair.unfair(before.report, after.report, free):
            return False
    return True


def response_budget(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    key, runs, _ = field.lane(part, mode)
    trigger, factor, shift, most, fewest = (rule(field.spec, "response_budget", name) for name in ("cut_off_share", "limit_factor", "score_shift", "cut_off_share_at_most", "rerun_questions"))
    used = {setup: field.used(tries) for setup, tries in runs.items()}
    shares = {setup: sum(run.cut_off for run in tries) / sum(len(run.items) for run in tries) for setup, tries in used.items() if tries}
    numbers: Dict[str, Any] = {"reply_limit_tokens": key[1] if key else None, "cut_off_share": shares, "with_more_room": {}}
    problems, missing = ["%s: %.0f%% of replies were cut off" % (setup, 100 * share) for setup, share in shares.items() if share > most], field.short_of_field(part, mode)
    if key and any(share > trigger for share in shares.values()):  # then every setup is asked again, not only the one that ran out of room
        chosen = part["rerun_panel"] or key[0]  # named beforehand, or the whole panel
        wider: Dict[str, List[Run]] = {}
        for setup, tries in field.lanes(part["benchmark"], mode).get((chosen, factor * key[1]), {}).items():
            more = field.used(tries)
            if setup in used and _matched_rerun(used[setup], more, part):
                wider[setup] = more
        absent = sorted(set(runs) - set(wider))
        if absent:
            missing.append("over %.0f%% of replies were cut off, and there is no run of %s with %gx the room matching the setup and evidence requirements for: %s" % (100 * trigger, chosen, factor, ", ".join(absent)))
        if wider and len(next(iter(wider.values()))[0].items) < fewest:
            missing.append("the runs with more room have fewer than %d questions" % fewest)
        tight, roomy = ({setup: math.fsum(run.score_on(more[0].items) for run in source[setup]) / len(more) for setup, more in wider.items()} for source in (used, wider))
        for setup, more in wider.items():
            share = sum(run.cut_off for run in more) / sum(len(run.items) for run in more)
            numbers["with_more_room"][setup] = {"items": len(more[0].items), "score": [tight[setup], roomy[setup]], "cut_off_share": share}
            if share > most:
                problems.append("%s: %.0f%% of replies were cut off even with more room" % (setup, 100 * share))
            # Subtracting two rounded scores can put a change exactly at the allowed limit just above it.
            delta = abs(roomy[setup] - tight[setup])
            if delta > shift and not math.isclose(delta, shift, rel_tol=0, abs_tol=2 * sys.float_info.epsilon):
                problems.append("%s: more room moved the score by %.1f points" % (setup, 100 * delta))
        for one, two in itertools.combinations(sorted(wider), 2):
            if (tight[one] - tight[two]) * (roomy[one] - roomy[two]) < 0:
                problems.append("more room changed the order of %s and %s" % (one, two))
    return _decided(problems, missing, numbers)


def _decided(problems: List[str], missing: List[str], numbers: Mapping[str, Any]) -> Dict[str, Any]:
    """Nothing passes or fails before the whole field has run. What already looks bad is kept as a warning."""
    if missing:
        return _gate(OPEN, missing, warnings=problems, **numbers)
    return _gate(FAIL if problems else PASS, problems, **numbers)


def headroom_and_separation(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    """Separation decides. Scores near the ceiling or the floor are flagged for a person, as the plan says."""
    _, runs, _ = field.lane(part, mode)
    ceiling, near, share, wanted = (rule(field.spec, "headroom_and_separation", name) for name in ("ceiling", "points_from_chance", "share_at_floor", "separated_pairs"))
    scores: Dict[str, List[float]] = {}  # all files of one checkpoint: the best counts for the ceiling, the worst for the floor
    strong = set()
    for used in field.sound(runs).values():
        scores.setdefault(used[0].checkpoint, []).append(mean_score(used))
        strong |= {used[0].checkpoint} if used[0].strong else set()
    top, floor = sorted(max(scores[name]) for name in strong)[-2:], [name for name, found in scores.items() if min(found) <= part["chance"] + near]
    problems, missing, flags = [], field.short_of_field(part, mode), []
    if len(top) == 2 and top[0] > ceiling:
        flags.append("ceiling: both strongest models are above %.0f%%" % (100 * ceiling))
    if scores and len(floor) >= share * len(scores):
        flags.append("floor: %d of %d checkpoints sit within %.0f points of chance" % (len(floor), len(scores), 100 * near))
    pairs = [decision for decision in field.decisions if decision.kind == "cross_family"]
    repeats = [abs(one.score - two.score) for tries in runs.values() for one, two in itertools.combinations(tries, 2) if repeats_it(one, two)]
    noise, separated, answered = max(repeats, default=None), [], 0
    for decision in pairs:
        answer = field.answer(runs, decision, paired.family_alpha(len(pairs), field.alpha))
        answered += bool(answer and not answer["withheld_because"])
        if answer and answer["call"] in ("candidate", "reference") and max(answer["interval"][0], -answer["interval"][1]) > (noise or 0):
            separated.append([decision.reference, decision.candidate])
    if noise is None:
        missing.append("no repeat of any setup on this panel at this reply limit, so the run-to-run noise is unknown")
    if len(separated) < wanted:
        (missing if answered < len(pairs) or not pairs else problems).append("%d of %d listed cross-family pairs told apart" % (len(separated), len(pairs)))
    return {**_decided(problems, missing, {"scores": scores, "at_floor": sorted(floor), "chance": part["chance"], "repeat_noise": noise, "separated": separated, "pairs_answered": answered}), "flags": flags}


def gates(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Dict[str, Any]]:
    return {gate.__name__: gate(field, part, mode) for gate in (integrity, response_budget, headroom_and_separation)}


def standing(results: Mapping[str, Mapping[str, Any]]) -> str:
    """Fit to be shown as a component result? It says nothing about a combined number or a winner."""
    found = {gate["result"] for gate in results.values()}
    flagged = any(gate.get("flags") for gate in results.values())
    return "does_not_meet_the_draft_rules" if FAIL in found else OPEN if OPEN in found else "meets_the_draft_rules" + (", flagged" if flagged else "")


# Report ----------------------------------------------------------------------------------------

def _component(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    key, runs, planned = field.lane(part, mode)
    used = {setup: found for setup, found in ((setup, field.used(tries)) for setup, tries in runs.items()) if found}
    others = [other for other in judged_parts(field.spec) if other["id"] != part["id"]]
    rows, changed = [], {kind: {"listed": 0, "answered": 0, "calls": 0, "changed": 0, "changed_right": 0, "changed_wrong": 0, "changed_cannot_tell": 0} for kind in ("cross_model", "same_checkpoint")}
    for decision in field.decisions:
        answer, tally = field.answer(runs, decision), changed["same_checkpoint" if decision.kind == "same_checkpoint" else "cross_model"]
        tally["listed"] += 1
        if answer is None:
            continue
        else_calls = [field.call_of(other, mode, decision) for other in others]
        check = field.check(part, mode, decision)
        outcome = judged(answer["call"], check)
        moves = answer["call"] is not None and answer["call"] not in else_calls  # nothing else says the same
        tally["answered"] += not answer["withheld_because"]
        tally["calls"] += answer["call"] is not None
        if moves:
            tally["changed"] += 1
            tally["changed_" + (outcome if outcome in ("right", "wrong") else "cannot_tell")] += 1
        rows.append({"reference": decision.reference, "candidate": decision.candidate, "kind": decision.kind, **{name: answer.get(name) for name in (
            "gains", "losses", "items", "difference", "interval", "margin", "change_detected", "call", "budget_label", "withheld_because")}, "changes_the_decision": moves, "checked": outcome,
            "checked_on": check and {name: check[name] for name in ("panel", "items", "call")}})
    overlap = {}
    for other in judged_parts(field.spec):
        both = [(field.call_of(part, mode, decision), field.call_of(other, mode, decision)) for decision in field.decisions
                if field.answer(runs, decision) and field.answer(field.lane(other, mode)[1], decision)]
        if other["id"] != part["id"] and both:
            overlap[other["id"]] = {"decisions": len(both), "same_call": sum(one == two is not None for one, two in both), "opposite_call": sum({one, two} == {"candidate", "reference"} for one, two in both),
                                    "only_this": sum(one is not None and two is None for one, two in both), "only_the_other": sum(one is None and two is not None for one, two in both)}
    spent = [run.cost for tries in runs.values() for run in tries]  # repeats and other seeds cost time too
    costs = {name: None if not spent or any(not cost or cost[name] is None for cost in spent) else math.fsum(cost[name] for cost in spent)  # type: ignore[index]
             for name in ("machine_hours", "gpu_hours", "input_tokens", "output_tokens", "answer_seconds")}
    right = sum(tally["changed_right"] for tally in changed.values())
    results = gates(field, part, mode) if part["status"] in JUDGED else {}
    shown = {run.folder for tries in runs.values() for run in tries}
    elsewhere = sorted(run.folder for found in field.lanes(part["benchmark"], mode).values() for tries in found.values() for run in tries if run.folder not in shown)
    return {"label": label(field.spec, part, mode, key), "planned_panel": planned, "not_shown": elsewhere, "missing_for_every_gate": field.short_of_field(part, mode) if key else ["no run"], "setups": {
                setup: {"score": mean_score(found), "interval": score_interval(found, field.alpha), "items": len(found[0].items), "seeds": [run.seed for run in found], "runs": len(runs[setup]),
                        "cut_off": sum(run.cut_off for run in found), "weak_spots": sorted({spot for run in found for spot in run.weak})} for setup, found in used.items()},
            "decisions": rows, "how_often_it_changes_a_decision": changed, "overlap": overlap,
            "cost": {**costs, "gpu_hours_per_right_change": costs["gpu_hours"] / right if costs["gpu_hours"] is not None and right else None, "timing": "indicative: taken during quality runs"},
            "gates": results, "standing": standing(results) if results else "diagnostic: shown, never counted"}


def label(spec: Mapping[str, Any], part: Mapping[str, Any], mode: str, key: Optional[Tuple[str, int]]) -> str:
    """Goes with every number: which questions, how the model was run and how much room it had."""
    return "%s, %s, %s" % (key[0], spec["modes"][mode]["label"], "replies of at most %s tokens" % format(key[1], ",")) if key else "no run"


def report(field: Field, purpose: str, confirmed: bool = False) -> Dict[str, Any]:
    """Every component in every mode. The two modes answer different questions and are never added up."""
    spec = field.spec
    return {"report_version": REPORT_VERSION, "experimental": True, "publishable": False, "notice": NOT_PUBLIC, "purpose": purpose,
            "specification": {"index": spec["index"], "revision": spec["revision"], "state": spec["state"], "frozen": bool(confirmed), "spec_sha256": spec["spec_sha256"],
                              "open_questions": [question["id"] for question in spec["open_questions"] if question["decision"] is None]},
            "intervals": "plain %g%% intervals; exploratory" % (100 * (1 - field.alpha)) if not confirmed else "see claims for the adjusted ones",
            "combined_number": None, "automatic_winner": None, "not_part_of_these_rules": spec["later"], "not_covered": uncovered(spec),
            "not_counted": field.refused, "not_planned": field.unplanned,
            "components": {part["id"]: {"status": part["status"], "planned": part["planned_panel"],
                                        "modes": {mode: _component(field, part, mode) for mode in spec["modes"]}} for part in spec["components"]}}


def overview(result: Mapping[str, Any]) -> List[str]:
    """The same report in a few lines for a person."""
    spec = result["specification"]
    lines = [NOT_PUBLIC, "%s, revision %d: %s, %d open questions, sha256 %s" % (spec["index"], spec["revision"], spec["state"].upper(), len(spec["open_questions"]), spec["spec_sha256"][:12])]
    lines += ["not counted: %s: %s" % (entry["run"], entry["because"]) for entry in result["not_counted"]]
    lines += ["not planned, so not used: %s" % name for name in result["not_planned"]]
    for name, part in result["components"].items():
        for found in part["modes"].values():
            if found["label"] == "no run":
                continue
            shared, counts = found["missing_for_every_gate"], list(found["how_often_it_changes_a_decision"].values())
            lines.append("%s (%s) | %s | setups: %d | %s" % (name, part["status"], found["label"], len(found["setups"]), found["standing"].replace("_", " ")))
            lines.append("    decisions: %s" % ", ".join("%d %s" % (sum(count[name] for count in counts), words) for name, words in (
                ("listed", "listed"), ("answered", "answered"), ("calls", "settled"), ("changed", "that only this component settles so"), ("changed_right", "of them checked right"),
                ("changed_wrong", "checked wrong"), ("changed_cannot_tell", "that nothing can check"))))
            lines.append("    cost: %s" % ", ".join("%s %s" % ("unknown" if found["cost"][name] is None else format(found["cost"][name], style), words) for name, style, words in (
                ("gpu_hours", ".2f", "GPU-hours"), ("output_tokens", ",.0f", "output tokens"))))
            lines += ["    still needed: " + "; ".join(shared)] if shared and found["gates"] else []
            lines += ["    not shown: another panel or reply limit: " + name for name in found["not_shown"]]
            for gate, entry in found["gates"].items():
                own = [reason for reason in entry["because"] if reason not in shared]
                lines.append("    %s: %s%s" % (gate, entry["result"].replace("_", " "), " (%s)" % "; ".join(own) if own else ""))
            lines += ["    warning: " + warning for entry in found["gates"].values() for warning in [*entry.get("warnings", []), *entry.get("flags", [])]]
    for claim in result.get("claims", []):
        asked = claim["questions"]
        lines.append("claim %s, %s against %s, %s: %s%s | new model family | kept-back questions: %d of %d" % (
            claim["component"], claim["candidate"], claim["reference"], claim["says"].replace("_", " "), claim["result"].replace("_", " "),
            " (%s)" % "; ".join(claim["because"]) if claim["because"] else "", asked["kept_back"], asked["asked"]))
    silent = [name for name, part in result["components"].items() if all(found["label"] == "no run" for found in part["modes"].values())]
    return lines + ["no run at all: " + (", ".join(silent) or "none"), "no combined number and no automatic winner: " + result["not_part_of_these_rules"]]


# Command line ----------------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    from . import index_confirmation
    actions = parser.add_subparsers(dest="index_action", required=True)
    actions.add_parser("rules", help="Show the draft rules, their digest and the open questions.")
    show = actions.add_parser("report", help="What finished, regraded runs say about each component. Asks no model.")
    show.add_argument("--evidence", required=True, help="File that names the folder of runs, and in a pilot the setups and decisions.")
    show.add_argument("--output", help="Also write the complete report to this file.")
    index_confirmation.add_arguments(actions, show)


def command(args: argparse.Namespace) -> int:
    from . import index_confirmation
    try:
        spec = load_spec()
        if args.index_action == "rules":
            print(json.dumps({**{name: spec[name] for name in ("index", "revision", "state", "spec_sha256", "publishable", "confirmation_mode", "categories", "components", "rules", "comparable", "later", "open_questions")},
                              "frozen": False}, indent=2))
            return 0
        return index_confirmation.command(args, spec)
    except (lane.HarnessError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        print("error: a file has an unexpected shape (%s)" % type(error).__name__, file=sys.stderr)
        return 2
