"""Experimental: which public benchmarks may enter a capability index, and what finished runs say about it.

Reads the draft specification in runtime/index_components and finished, regraded runs of the
public benchmark lane. Asks no model and grades nothing. Every gate can answer "insufficient
evidence", and that is the normal answer. Nothing here is public, and while the specification
is a draft nothing here is frozen. See docs/index_components.md.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import paired_difference as paired
from . import public_harness as lane
from . import public_harness_compare as pair
from .paths import runner_root

SPEC_VERSION = "infergrade.index_components.experimental_v1"
EVIDENCE_VERSION = "infergrade.index_evidence.experimental_v1"
REPORT_VERSION = "infergrade.index_components_report.experimental_v1"
NOT_PUBLIC = "Private working evidence. Nothing here is public, a ranking or a recommendation."
PASS, FAIL, OPEN = "pass", "fail", "insufficient_evidence"
GATES = ("integrity", "response_budget", "headroom_and_separation", "added_value", "ranking_safety")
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


def headline(spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [part for part in spec["components"] if part["status"] == "headline"]


def uncovered(spec: Mapping[str, Any]) -> List[str]:
    """Planned categories that no headline component measures. They stay visible; their weight is not spread silently."""
    return [category["id"] for category in spec["categories"] if not any(part["category"] == category["id"] for part in headline(spec))]


def check_spec(spec: Mapping[str, Any]) -> None:
    """Refuse a specification that was edited without a new digest, or that leaves a number unexplained."""
    if spec.get("spec_version") != SPEC_VERSION or spec.get("state") not in ("draft", "reviewed") or spec.get("publishable") is not False:
        raise RuleError("the index specification has an unknown version or state")
    if spec.get("spec_sha256") != spec_digest(spec):
        raise RuleError("the index specification does not match its digest; a change needs a new revision and digest")
    ids = [part["id"] for part in spec["components"]]
    if len(set(ids)) != len(ids) or set(spec["rules"]) != {*GATES, "margins", "error_control"}:
        raise RuleError("the index specification repeats a component, or lacks a gate")
    for part in spec["components"]:
        if part["status"] not in ("headline", "diagnostic") or (part["status"] == "headline") != (part["weight_percent"] > 0) or not part["reason"]:
            raise RuleError("%s needs a status that fits its weight, and a reason" % part["id"])
    for category in spec["categories"]:
        members = [part["weight_percent"] for part in headline(spec) if part["category"] == category["id"]]
        if members and not math.isclose(sum(members), category["weight_percent"]):
            raise RuleError("the components of %s do not add up to its weight" % category["id"])
    if not math.isclose(sum(category["weight_percent"] for category in spec["categories"]), 100):
        raise RuleError("the category weights do not add up to 100")
    for group, rules in spec["rules"].items():
        for name, entry in rules.items():
            if set(entry) != {"value", "reason", "source"} or not entry["reason"] or not entry["source"]:
                raise RuleError("%s.%s needs a value, a reason and a source" % (group, name))
    if spec["state"] == "reviewed":
        waiting = [question["id"] for question in spec["open_questions"] if not question["decision"]]
        blank = [part["id"] for part in headline(spec) if not part["planned_panel"]["panel_id"] or not part["reply_limit_tokens"] or not part["checked_by"]
                 or not spec["outcomes"].get(part["category"])]
        if waiting or blank or not spec["review"] or not spec["index_mode"]:
            raise RuleError("a reviewed specification still has open points: %s" % ", ".join(waiting + blank or ["review"]))


# Evidence --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Run:
    """One finished run of one panel. `passed` holds one bit per question, in the panel's order."""
    setup: str
    family: str
    checkpoint: str
    strong: bool
    benchmark: str
    panel: str
    items: Tuple[Any, ...]
    mode: str
    limit: int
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
    def score(self) -> float:
        return math.fsum(self.values) / len(self.values) if self.values is not None else _ones(self.passed or 0) / len(self.items)

    @property
    def sound(self) -> bool:
        """No weak spot except cut-off replies, which have their own gate."""
        return len(self.weak) == int(self.cut_off > pair.MAX_CUT_OFF * len(self.items))

    def score_on(self, items: Sequence[Any]) -> float:
        place = {item: n for n, item in enumerate(self.items)}
        return math.fsum(self.values[place[item]] if self.values is not None else (self.passed or 0) >> place[item] & 1 for item in items) / len(items)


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


def read_runs(folders: Sequence[str], base: Path, setups: Mapping[str, Mapping[str, Any]]) -> Tuple[List[Run], List[Dict[str, Any]]]:
    """(runs, refused). A run that cannot be counted is named with its reason and never just left out."""
    runs, refused, files = [], [], {setup["model_sha256"]: setup for setup in setups.values()}
    for folder in folders:
        try:
            runs.append(_read_run(base / folder, files))
        except (lane.HarnessError, KeyError, TypeError, ValueError) as error:
            refused.append({"run": folder, "benchmark": _benchmark(base / folder), "because": str(error) if isinstance(error, lane.HarnessError) else "its report has an unexpected shape"})
    seen: Dict[float, int] = {}
    for run in runs:
        for start in run.started:
            seen[start] = seen.get(start, 0) + 1
    if any(count > 1 for count in seen.values()):
        raise RuleError("two listed runs are copies of one run, or share replies from one attempt")
    return runs, refused


def _benchmark(folder: Path) -> Optional[str]:
    try:
        return lane.load_panel(lane._load(folder / "report.json")["identity"]["panel_id"])["benchmark"]
    except (OSError, ValueError, KeyError, TypeError, lane.HarnessError):
        return None


def _read_run(folder: Path, files: Mapping[str, Mapping[str, Any]]) -> Run:
    report = pair.load(folder)
    identity, items = report["identity"], report["items"]
    setup = files.get(identity["model"].get("sha256") or "")
    if not setup:
        raise RuleError("its model file belongs to no listed setup")
    benchmark = lane.load_panel(identity["panel_id"])["benchmark"]
    metric = lane.METRICS[benchmark][0]  # the benchmark's own primary score
    scores = [item["scores"][metric] for item in items]
    asked = sum((attempt.get("server_logged") or {}).get("generations") or 0 for attempt in report["attempts"])
    if asked > len(items) + len(report["attempts"]) - 1:  # one reply can be lost each time a run is interrupted
        raise RuleError("the server generated %d replies for %d questions, so some were asked again" % (asked, len(items)))
    continuous = metric in lane._CONTINUOUS
    return Run(
        setup=setup["setup"], family=setup["family"], checkpoint=setup["checkpoint"], strong=setup["strong"], benchmark=benchmark, panel=identity["panel_id"],
        items=tuple(item["item_id"] for item in items), mode=identity["protocol"], limit=identity["limits"]["output_tokens_per_item"],
        passed=None if continuous else sum(1 << n for n, score in enumerate(scores) if score == 1), values=tuple(scores) if continuous else None,
        cut_off=sum(item["hit_token_cap"] for item in items), weak=tuple(pair.weak_spots(report)),
        authors=lane._load(folder / "rescore.json").get("authors_scorer_identical"), started=tuple(attempt["started_unix"] for attempt in report["attempts"]),
        cost=_cost(report, setup["gpus"]), fixed=_fixed(report), report=report)


def _cost(report: Mapping[str, Any], gpus: int) -> Dict[str, Any]:
    """A time or count that was not measured stays missing. It never becomes zero."""
    def total(values: Sequence[Any]) -> Optional[float]:
        return math.fsum(values) if values and all(type(value) in (int, float) and value > 0 for value in values) else None
    wall = total([attempt.get("wall_seconds") for attempt in report["attempts"]])
    return {"machine_hours": wall and wall / 3600, "gpu_hours": wall and wall * gpus / 3600, "input_tokens": total([item["input_tokens"] for item in report["items"]]),
            "output_tokens": total([item["output_tokens"] for item in report["items"]]), "answer_seconds": total([item["seconds"] for item in report["items"]])}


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


def repeats_it(first: Run, other: Run) -> bool:
    """The same setup once more, with the same or another seed. A seed without any effect proves nothing."""
    if not first.report or not other.report:
        return not not_comparable(first, other)
    idle = pair._seed(first.report) != pair._seed(other.report) and pair._drawn(first.report) == pair._drawn(other.report)
    return not idle and first.sound and other.sound and not pair.unfair(first.report, other.report, pair._OTHER_DRAW)


# Statistics ------------------------------------------------------------------------------------

def compare(reference: Run, candidate: Run, margin: float, alpha: float) -> Answer:
    """Candidate minus reference on identical questions, with paired_difference's intervals."""
    if reference.items != candidate.items:
        raise RuleError("two runs of one panel hold different questions")
    if reference.values is not None and candidate.values is not None:
        return paired.compare_groups({str(item): [b - a] for item, a, b in zip(reference.items, reference.values, candidate.values)}, margin, alpha)
    a, b = reference.passed or 0, candidate.passed or 0
    return paired.compare(_ones(b & ~a), _ones(a & ~b), len(reference.items), margin, alpha)


def three_ways(reference: Run, candidate: Run, margin: float, alpha: float) -> Answer:
    """As graded, and with every cut-off reply counted as lost and as won. The comparison command's own check, not a second one."""
    if not reference.report or not candidate.report:
        answer = compare(reference, candidate, margin, alpha)  # invented runs have no replies that could be cut off
        return {**answer, "ways": [answer], "budget_label": None}
    if reference.items != candidate.items:
        raise RuleError("two runs of one panel hold different questions")
    metric = lane.METRICS[reference.benchmark][0]
    answer = pair._three_ways(reference.report["items"], candidate.report["items"], reference.limit, metric, margin, alpha, False)
    return {**answer, "ways": [answer, *({**answer, **answer["cut_off_check"][name]} for name in ("cut_off_counted_as_lost", "cut_off_counted_as_won"))]}


def call(answer: Answer) -> Optional[str]:
    """Which setup this answer favours, "equivalent", or None. Winning needs the interval of the difference, not two overlapping ones."""
    if answer.get("change_detected"):
        return "candidate" if answer["change_detected"] == "gain" else "reference"
    inside = answer["verdict"] == "no_damage_beyond_margin" and answer["interval"][1] < answer["margin"]
    return "equivalent" if inside else None


def combined(parts: Sequence[Tuple[float, Answer]]) -> Optional[Tuple[float, float, float]]:
    """(difference, low, high) of a weighted sum over separate question sets, or None if one part has no interval.

    Zou and Donner's (2008) way to add intervals: each side keeps its own distance. Checked in test_index_components.
    """
    if not parts or any(answer["interval"] is None for _, answer in parts):
        return None
    total = math.fsum(weight for weight, _ in parts)
    middle = math.fsum(weight * answer["difference"] for weight, answer in parts) / total
    below = math.sqrt(math.fsum((weight * (answer["difference"] - answer["interval"][0])) ** 2 for weight, answer in parts)) / total
    above = math.sqrt(math.fsum((weight * (answer["interval"][1] - answer["difference"])) ** 2 for weight, answer in parts)) / total
    return middle, middle - below, middle + above


def rate_bound(wrong: int, judged: int, confidence: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) upper bound for a share. With no error it needs 29 cases to get below 10%."""
    if type(wrong) is not int or type(judged) is not int or not 0 <= wrong <= judged or not 0 < confidence < 1:
        raise ValueError("wrong and judged must be whole numbers with 0 <= wrong <= judged")
    if wrong == judged:
        return 1.0
    low, high = wrong / judged, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        reach = math.fsum(math.comb(judged, k) * middle ** k * (1 - middle) ** (judged - k) for k in range(wrong + 1))
        low, high = (middle, high) if reach > 1 - confidence else (low, middle)
    return high


def independent(pairs: Sequence[Tuple[str, str]]) -> List[int]:
    """Places of the pairs that share no model with an earlier one. Eight models give at most four such pairs."""
    used: set = set()
    chosen = []
    for place, models in enumerate(pairs):
        if not used & set(models):
            used |= set(models)
            chosen.append(place)
    return chosen


# One field of setups ---------------------------------------------------------------------------

class Field:
    """Runs, the decisions they should settle, and the rules. Built from files, or by the simulation."""

    def __init__(self, spec: Mapping[str, Any], runs: Sequence[Run], decisions: Sequence[Decision], refused: Sequence[Mapping[str, Any]] = ()) -> None:
        self.spec, self.runs, self.decisions, self.refused = spec, list(runs), list(decisions), list(refused)
        self.alpha = rule(spec, "error_control", "alpha")
        self.checkpoint = {run.setup: run.checkpoint for run in self.runs}
        self._lanes: Dict[Tuple[str, str], Dict[Tuple[str, int], Dict[str, List[Run]]]] = {}
        for run in sorted(self.runs, key=lambda run: run.started):
            self._lanes.setdefault((run.benchmark, run.mode), {}).setdefault((run.panel, run.limit), {}).setdefault(run.setup, []).append(run)
        self._answers: Dict[Any, Answer] = {}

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

    def margin(self, decision: Decision) -> float:
        return rule(self.spec, "margins", "same_checkpoint" if decision.kind == "same_checkpoint" else "cross_model")

    def answer(self, runs: Mapping[str, List[Run]], decision: Decision, alpha: Optional[float] = None) -> Optional[Answer]:
        """None if a setup has no run here. An answer that may not be used has no call and says why."""
        if decision.reference not in runs or decision.candidate not in runs:
            return None
        one, two, alpha = runs[decision.reference][0], runs[decision.candidate][0], alpha or self.alpha
        key = (one.benchmark, one.panel, one.mode, one.limit, decision, alpha)
        if key not in self._answers:
            problem = not_comparable(one, two)
            if problem:
                self._answers[key] = {"withheld_because": problem, "call": None, "interval": None, "ways": []}
            else:
                found = three_ways(one, two, self.margin(decision), alpha)
                calls = {call(way) for way in found["ways"]}  # a call that depends on the cut-off replies is none
                self._answers[key] = {**found, "withheld_because": found.get("withheld_because"), "call": calls.pop() if len(calls) == 1 else None}
        return self._answers[key]

    def short_of_field(self, runs: Mapping[str, List[Run]], planned: bool) -> List[str]:
        """What is missing before a gate may pass or fail."""
        missing = [] if planned else ["no run of the planned panel at the planned reply limit"]
        first = [tries[0] for tries in runs.values() if tries[0].sound]
        for name, count in (("checkpoints", len({run.checkpoint for run in first})), ("families", len({run.family for run in first})),
                            ("strong_checkpoints", len({run.checkpoint for run in first if run.strong}))):
            needed = rule(self.spec, "headroom_and_separation", name)
            if count < needed:
                missing.append("%d of %d %s" % (count, needed, name.replace("_", " ")))
        return missing

    def call_of(self, part: Mapping[str, Any], mode: str, decision: Decision) -> Optional[str]:
        return (self.answer(self.lane(part, mode)[1], decision) or {}).get("call")

    def outside(self, benchmark: Optional[str], mode: str, decision: Decision) -> Optional[str]:
        """Which setup a benchmark outside the index favours, on its largest panel."""
        lanes = self.lanes(benchmark, mode) if benchmark else {}
        found = [(len(runs[decision.reference][0].items), limit, runs) for (_, limit), runs in lanes.items() if decision.reference in runs and decision.candidate in runs]
        answer = self.answer(max(found, key=lambda entry: entry[:2])[2], decision) if found else None
        return answer["call"] if answer and answer["call"] in ("candidate", "reference") else None

    def check(self, part: Mapping[str, Any], mode: str, decision: Decision) -> Optional[Dict[str, Any]]:
        """The same decision on a larger panel of other questions, from a benchmark that the specification names for this."""
        _, own, _ = self.lane(part, mode)
        if decision.reference not in own:
            return None
        asked, best = set(own[decision.reference][0].items), None
        for benchmark in part["checked_by"]:
            for (panel, limit), runs in self.lanes(benchmark, mode).items():
                answer = self.answer(runs, decision)
                items = runs[decision.reference][0].items if answer else ()
                if answer and len(items) > len(asked) and (benchmark != part["benchmark"] or not asked & set(items)) and (best is None or len(items) > best["items"]):
                    best = {"benchmark": benchmark, "panel": panel, "items": len(items), "call": answer["call"], "same_benchmark": benchmark == part["benchmark"], "answer": answer}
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
    _, runs, planned = field.lane(part, mode)
    refused = [entry for entry in field.refused if entry["benchmark"] in (part["benchmark"], None)]
    problems = ["%s: %s" % (entry["run"], entry["because"]) for entry in refused] if len(refused) > rule(field.spec, "integrity", "refused_runs") else []
    missing = field.short_of_field(runs, planned)
    if part["regrade"] == "harness_and_authors" and any(not run.authors for tries in runs.values() for run in tries):
        missing.append("no regrade by the authors' own scorer")
    return _decided(problems, missing, {"counted": sum(map(len, runs.values())), "refused": len(refused)})


def response_budget(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    key, runs, planned = field.lane(part, mode)
    trigger, factor, shift, most = (rule(field.spec, "response_budget", name) for name in ("cut_off_share", "limit_factor", "score_shift", "cut_off_share_at_most"))
    shares = {setup: tries[0].cut_off / len(tries[0].items) for setup, tries in runs.items()}
    numbers: Dict[str, Any] = {"reply_limit_tokens": key[1] if key else None, "cut_off_share": shares, "with_more_room": {}}
    problems, missing = ["%s: %.0f%% of replies were cut off" % (setup, 100 * share) for setup, share in shares.items() if share > most], field.short_of_field(runs, planned)
    if key and any(share > trigger for share in shares.values()):  # then every setup is asked again, not only the one that ran out of room
        wider: Dict[str, Run] = {}
        for (_, limit), others in field.lanes(part["benchmark"], mode).items():
            for setup, tries in others.items():
                if limit >= factor * key[1] and setup in runs and set(tries[0].items) <= set(runs[setup][0].items):
                    wider[setup] = tries[0]
        absent = sorted(set(runs) - set(wider))
        if absent:
            missing.append("over %.0f%% of replies were cut off, and there is no run with %gx the room for: %s" % (100 * trigger, factor, ", ".join(absent)))
        tight = {setup: runs[setup][0].score_on(run.items) for setup, run in wider.items()}
        for setup, run in wider.items():
            numbers["with_more_room"][setup] = {"items": len(run.items), "score": [tight[setup], run.score], "cut_off_share": run.cut_off / len(run.items)}
            if abs(run.score - tight[setup]) > shift:
                problems.append("%s: more room moved the score by %.1f points" % (setup, 100 * abs(run.score - tight[setup])))
        for one, two in itertools.combinations(sorted(wider), 2):
            if (tight[one] - tight[two]) * (wider[one].score - wider[two].score) < 0:
                problems.append("more room changed the order of %s and %s" % (one, two))
    return _decided(problems, missing, numbers)


def _decided(problems: List[str], missing: List[str], numbers: Mapping[str, Any]) -> Dict[str, Any]:
    """Nothing passes or fails before the whole field has run. What already looks bad is kept as a warning."""
    if missing:
        return _gate(OPEN, missing, warnings=problems, **numbers)
    return _gate(FAIL if problems else PASS, problems, **numbers)


def headroom_and_separation(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    _, runs, planned = field.lane(part, mode)
    ceiling, near, share, wanted = (rule(field.spec, "headroom_and_separation", name) for name in ("ceiling", "points_from_chance", "share_at_floor", "separated_pairs"))
    scores: Dict[str, List[float]] = {}  # all files of one checkpoint: the best counts for the ceiling, the worst for the floor
    for tries in (tries for tries in runs.values() if tries[0].sound):
        scores.setdefault(tries[0].checkpoint, []).append(tries[0].score)
    top, floor = sorted(map(max, scores.values()))[-2:], [name for name, found in scores.items() if min(found) <= part["chance"] + near]
    problems, missing = [], field.short_of_field(runs, planned)
    if len(top) == 2 and top[0] > ceiling:
        problems.append("the two highest scores are above %.0f%%" % (100 * ceiling))
    if scores and len(floor) >= share * len(scores):
        problems.append("%d of %d checkpoints sit within %.0f points of chance" % (len(floor), len(scores), 100 * near))
    pairs = [decision for decision in field.decisions if decision.kind == "cross_family"]
    repeats = [abs(tries[0].score - other.score) for tries in runs.values() for other in tries[1:] if repeats_it(tries[0], other)]
    noise, separated, answered = max(repeats, default=None), [], 0
    for decision in pairs:
        answer = field.answer(runs, decision, paired.family_alpha(len(pairs), field.alpha))
        answered += bool(answer and not answer["withheld_because"])
        if answer and answer["interval"] and max(answer["interval"][0], -answer["interval"][1]) > (noise or 0):
            separated.append([decision.reference, decision.candidate])
    if noise is None:
        missing.append("no identical repeat, so the run-to-run noise is unknown")
    if len(separated) < wanted:
        (missing if answered < len(pairs) or not pairs else problems).append("%d of %d listed cross-family pairs told apart" % (len(separated), len(pairs)))
    return _decided(problems, missing, {"scores": scores, "at_floor": sorted(floor), "chance": part["chance"], "repeat_noise": noise, "separated": separated, "pairs_answered": answered})


def _weights(spec: Mapping[str, Any], names: Sequence[str], change: Mapping[str, float] = {}) -> Dict[str, float]:
    """The planned rule for any set of components: categories as planned, equal shares within one."""
    share = {category["id"]: category["weight_percent"] * change.get(category["id"], 1) for category in spec["categories"]}
    home = {part["id"]: part["category"] for part in headline(spec)}
    return {name: share[home[name]] / sum(home[other] == home[name] for other in names) for name in names}


def _index_call(answers: Mapping[str, Answer], weights: Mapping[str, float]) -> Optional[str]:
    found = combined([(weight, answers[name]) for name, weight in weights.items()])
    return None if found is None else "candidate" if found[1] > 0 else "reference" if found[2] < 0 else None


def _trial(field: Field, mode: str) -> Tuple[List[str], List[Tuple[Decision, Dict[str, Answer], Dict[str, str]]]]:
    """For each cross-model decision: every component's answer and what the outside outcomes say. Only offline trials use this."""
    lanes = {part["id"]: field.lane(part, mode) for part in headline(field.spec)}
    missing = sorted(name for name, (_, _, planned) in lanes.items() if not planned)
    rows = []
    for decision in field.decisions:
        if decision.kind == "same_checkpoint":
            continue
        answers = {name: field.answer(runs, decision) for name, (_, runs, planned) in lanes.items() if planned}
        truths = {category: found for category, found in ((category, field.outside(benchmark, mode, decision)) for category, benchmark in field.spec["outcomes"].items()) if found}
        if answers and all(answer and answer["interval"] for answer in answers.values()):
            rows.append((decision, answers, truths))  # type: ignore[arg-type]
    return missing, rows


def added_value(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    """Does the index with this component agree with outside outcomes more often than without it?"""
    if not field.spec["outcomes"].get(part["category"]):
        return _gate(OPEN, ["no outside outcome is agreed for %s" % part["category"]])
    missing, rows = _trial(field, mode)
    names = [] if not rows else list(rows[0][1])
    others = [name for name in names if name != part["id"]]
    if part["id"] not in names or not others:
        return _gate(OPEN, ["no decision has both this component's answer and the others'"])
    told = [(decision, truths[part["category"]], _index_call(answers, _weights(field.spec, names)), _index_call(answers, _weights(field.spec, others)))
            for decision, answers, truths in rows if part["category"] in truths]
    chosen = [told[place] for place in independent([(field.checkpoint[row[0].reference], field.checkpoint[row[0].candidate]) for row in told])]
    numbers = {"decisions_judged": len(told), "independent": len(chosen), "right_only_with_it": sum(one == truth != two for _, truth, one, two in chosen),
               "right_only_without_it": sum(two == truth != one for _, truth, one, two in chosen)}
    if missing:
        return _gate(OPEN, ["no planned run of: " + ", ".join(missing)], **numbers)
    if not chosen:
        return _gate(OPEN, ["no decision was settled by the outside outcome"], **numbers)
    low, high = paired.score_interval(numbers["right_only_with_it"], numbers["right_only_without_it"], len(chosen), field.alpha)
    numbers["interval"] = [low, high]
    if low > 0 and not field.short_of_field(*field.lane(part, mode)[1:]):
        return _gate(PASS, [], **numbers)
    if high < 0:
        return _gate(FAIL, ["the index agrees with the outside outcome less often with it than without it"], **numbers)
    return _gate(OPEN, ["%d independent decisions do not show that it helps" % len(chosen)], **numbers)


def ranking_safety(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    """Are its calls between models right, on a larger panel of other questions?"""
    _, runs, planned = field.lane(part, mode)
    decisions = [decision for decision in field.decisions if decision.kind != "same_checkpoint"]
    calls = [(decision, field.call_of(part, mode, decision)) for decision in decisions]
    made = [(decision, found) for decision, found in calls if found in ("candidate", "reference")]
    return _safety(field, [(decision, judged(found, field.check(part, mode, decision))) for decision, found in made], len(decisions), field.short_of_field(runs, planned))


def _safety(field: Field, made: Sequence[Tuple[Decision, Optional[str]]], listed: int, missing: List[str]) -> Dict[str, Any]:
    wanted, most, confidence = (rule(field.spec, "ranking_safety", name) for name in ("resolved_share", "wrong_share", "confidence"))
    told = [(decision, found) for decision, found in made if found in ("right", "wrong")]
    alone = independent([(field.checkpoint[decision.reference], field.checkpoint[decision.candidate]) for decision, _ in told])
    count = {name: sum(found == name for _, found in made) for name in ("right", "wrong", "not_settled")}
    # Every wrong call counts against the independent ones only, so shared models cannot make a panel look safer.
    bound = rate_bound(min(count["wrong"], len(alone)), len(alone), confidence) if alone else None
    open_calls = count["wrong"] + count["not_settled"]
    cautious = rate_bound(min(open_calls, len(alone)), len(alone), confidence) if alone else None
    numbers = {"decisions_listed": listed, "calls": len(made), **count, "independent": len(alone), "wrong_share_at_most": bound, "wrong_share_at_most_if_not_settled_is_wrong": cautious}
    needed = next(n for n in itertools.count(1) if rate_bound(0, n, confidence) < most)
    if missing or not listed:
        return _gate(OPEN, missing or ["no cross-model decision is listed"], **numbers)
    if len(made) < wanted * listed:
        return _gate(FAIL, ["it settles %d of %d listed decisions" % (len(made), listed)], **numbers)
    plainly = sum(told[place][1] == "wrong" for place in alone)  # to fail, only independent wrong calls count
    if alone and 1 - rate_bound(len(alone) - plainly, len(alone), confidence) > most:
        return _gate(FAIL, ["%d of %d independent calls were wrong" % (plainly, len(alone))], **numbers)
    if bound is None or bound >= most:
        return _gate(OPEN, ["%d independent checked decisions; %d without an error are needed" % (len(alone), needed)], **numbers)
    return _gate(PASS, [], **numbers)


def gates(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Dict[str, Any]]:
    return {gate.__name__: gate(field, part, mode) for gate in (integrity, response_budget, headroom_and_separation, added_value, ranking_safety)}


def standing(results: Mapping[str, Mapping[str, Any]]) -> str:
    found = {gate["result"] for gate in results.values()}
    return "kept_out" if FAIL in found else OPEN if OPEN in found else "passes_every_gate"


# Report ----------------------------------------------------------------------------------------

def _component(field: Field, part: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    key, runs, planned = field.lane(part, mode)
    first = [tries[0] for tries in runs.values()]
    others = [other for other in headline(field.spec) if other["id"] != part["id"]]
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
            "checked_on": check and {name: check[name] for name in ("benchmark", "panel", "items", "call", "same_benchmark")}})
    overlap = {}
    for other in headline(field.spec):
        both = [(field.call_of(part, mode, decision), field.call_of(other, mode, decision)) for decision in field.decisions
                if field.answer(runs, decision) and field.answer(field.lane(other, mode)[1], decision)]
        if other["id"] != part["id"] and both:
            overlap[other["id"]] = {"decisions": len(both), "same_call": sum(one == two is not None for one, two in both), "opposite_call": sum({one, two} == {"candidate", "reference"} for one, two in both),
                                    "only_this": sum(one is not None and two is None for one, two in both), "only_the_other": sum(one is None and two is not None for one, two in both)}
    costs = {name: None if not first or any(not run.cost or run.cost[name] is None for run in first) else math.fsum(run.cost[name] for run in first)  # type: ignore[index]
             for name in ("machine_hours", "gpu_hours", "input_tokens", "output_tokens", "answer_seconds")}
    right = sum(tally["changed_right"] for tally in changed.values())
    results = gates(field, part, mode) if part["status"] == "headline" else {}
    return {"label": label(field.spec, part, mode, key), "planned_panel": planned, "missing_for_every_gate": field.short_of_field(runs, planned), "setups": {
                run.setup: {"score": run.score, "items": len(run.items), "cut_off": run.cut_off, "runs": len(runs[run.setup]), "weak_spots": list(run.weak), "cost": run.cost} for run in first},
            "decisions": rows, "how_often_it_changes_a_decision": changed, "overlap": overlap,
            "cost": {**costs, "gpu_hours_per_right_change": costs["gpu_hours"] / right if costs["gpu_hours"] is not None and right else None, "timing": "indicative: taken during quality runs"},
            "gates": results, "standing": standing(results) if results else "diagnostic: no weight, whatever it scores"}


def label(spec: Mapping[str, Any], part: Mapping[str, Any], mode: str, key: Optional[Tuple[str, int]]) -> str:
    """Goes with every number: which questions, how the model was run and how much room it had."""
    return "%s, %s, %s" % (key[0], spec["modes"][mode]["label"], "replies of at most %s tokens" % format(key[1], ",")) if key else "no run"


def composite(field: Field, confirmed: bool = False) -> Dict[str, Any]:
    """Never a number unless every rule holds. A missing component withholds it; it is not zero and not skipped."""
    spec, mode = field.spec, field.spec["index_mode"]
    parts = {part["id"]: part for part in headline(spec)}
    why = [] if spec["state"] == "reviewed" else ["the specification is a draft"]
    why += [] if confirmed else ["these are not confirmation runs under a recorded specification"]
    if not mode or not parts:
        return {"score": None, "withheld_because": why + ["no mode or no component is chosen"]}
    states = {name: standing(gates(field, part, mode)) for name, part in parts.items()}
    why += ["%s: %s" % (name, state.replace("_", " ")) for name, state in states.items() if state != "passes_every_gate"]
    lanes = {name: field.lane(part, mode) for name, part in parts.items()}
    lacking = {setup: sorted(name for name, (_, runs, planned) in lanes.items() if not planned or setup not in runs or runs[setup][0].weak) for setup in field.checkpoint}
    why += ["%s has no usable run of: %s" % (setup, ", ".join(names)) for setup, names in sorted((setup, names if len(names) < len(parts) else ["any component"]) for setup, names in lacking.items()) if names]
    trial = _index_trial(field, mode)
    why += [] if trial["beats_every_component_alone"] else ["it is not shown to settle held-out decisions better than one component alone"]
    why += [] if trial["ranking_safety"]["result"] == PASS else ["its own ranking safety is not shown"]
    result = {"score": None, "withheld_because": why, "not_covered": uncovered(spec), "trial": trial}
    if not why:
        weights = _weights(spec, list(parts))
        result["score"] = {setup: 100 * math.fsum(weight * lanes[name][1][setup][0].score for name, weight in weights.items()) / math.fsum(weights.values()) for setup in sorted(lacking)}
        result["labels"] = {name: label(spec, parts[name], mode, lanes[name][0]) for name in parts}
    return result


def _index_trial(field: Field, mode: str) -> Dict[str, Any]:
    """The planned weights against each component alone, and under changed weights. Counts of decisions only, never a score."""
    missing, rows = _trial(field, mode)
    names = [] if not rows else list(rows[0][1])
    alone: Dict[str, Any] = {}
    for name in names:
        changes: Dict[str, List[float]] = {}
        for place in independent([(field.checkpoint[row[0].reference], field.checkpoint[row[0].candidate]) for row in rows]):
            _, answers, truths = rows[place]
            index, single = _index_call(answers, _weights(field.spec, names)), answers[name]["call"]
            if truths:
                changes[str(place)] = [float((index == truth) - (single == truth)) for truth in truths.values()]
        found = paired.compare_groups(changes, 0.5, field.alpha) if changes else None  # only its interval is used, so the margin does not matter
        alone[name] = {"decisions": len(changes), "index_right_more_often": bool(found and found["change_detected"] == "gain"), "interval": found and found["interval"]}
    change, unstable = rule(field.spec, "added_value", "weight_change"), []
    for decision, answers, _ in rows:
        calls = {_index_call(answers, _weights(field.spec, names, {category["id"]: factor})) for category in field.spec["categories"] for factor in (1 - change, 1, 1 + change)}
        if len(calls) > 1:
            unstable.append([decision.reference, decision.candidate])
    made = []
    for decision, answers, truths in rows:
        found = _index_call(answers, _weights(field.spec, names))
        if found:
            made.append((decision, None if not truths else "wrong" if any(truth != found for truth in truths.values()) else "right"))
    listed = sum(decision.kind != "same_checkpoint" for decision in field.decisions)
    return {"without_planned_runs": missing, "decisions": len(rows), "against_one_component": alone, "beats_every_component_alone": bool(alone) and not missing and all(
        entry["index_right_more_often"] for entry in alone.values()), "unstable_if_weights_change": unstable,
        "ranking_safety": _safety(field, made, listed, ["no planned run of: " + ", ".join(missing)] if missing else [])}


def report(field: Field, purpose: str, confirmed: bool = False) -> Dict[str, Any]:
    """Every component in every mode. The two modes answer different questions and are never added up."""
    spec = field.spec
    return {"report_version": REPORT_VERSION, "experimental": True, "publishable": False, "notice": NOT_PUBLIC, "purpose": purpose,
            "specification": {"index": spec["index"], "revision": spec["revision"], "state": spec["state"], "frozen": bool(confirmed), "spec_sha256": spec["spec_sha256"],
                              "open_questions": [question["id"] for question in spec["open_questions"] if not question["decision"]]},
            "intervals": "plain %g%% intervals; exploratory" % (100 * (1 - field.alpha)) if not confirmed else "see claims for the adjusted ones",
            "refused_runs": field.refused, "composite": composite(field, confirmed),
            "components": {part["id"]: {"status": part["status"], "weight_percent": part["weight_percent"], "planned": part["planned_panel"],
                                        "modes": {mode: _component(field, part, mode) for mode in spec["modes"]}} for part in spec["components"]}}


def overview(result: Mapping[str, Any]) -> List[str]:
    """The same report in a few lines for a person."""
    spec = result["specification"]
    lines = [NOT_PUBLIC, "%s, revision %d: %s, %d open questions, sha256 %s" % (spec["index"], spec["revision"], spec["state"].upper(), len(spec["open_questions"]), spec["spec_sha256"][:12])]
    for entry in result["refused_runs"]:
        lines.append("refused run %s: %s" % (entry["run"], entry["because"]))
    for name, part in result["components"].items():
        for found in part["modes"].values():
            if found["label"] == "no run":
                continue
            shared, counts = found["missing_for_every_gate"], list(found["how_often_it_changes_a_decision"].values())
            lines.append("%s | %s | setups: %d | %s" % (name, found["label"], len(found["setups"]), found["standing"].replace("_", " ")))
            lines.append("    decisions: %s" % ", ".join("%d %s" % (sum(count[name] for count in counts), words) for name, words in (
                ("listed", "listed"), ("answered", "answered"), ("calls", "settled"), ("changed", "that only this component settles so"), ("changed_right", "of them checked right"),
                ("changed_wrong", "checked wrong"), ("changed_cannot_tell", "that nothing can check"))))
            lines.append("    cost: %s" % ", ".join("%s %s" % ("unknown" if found["cost"][name] is None else format(found["cost"][name], style), words) for name, style, words in (
                ("gpu_hours", ".2f", "GPU-hours"), ("output_tokens", ",.0f", "output tokens"))))
            lines += ["    missing: " + "; ".join(shared)] if shared and found["gates"] else []
            for gate, entry in found["gates"].items():
                own = [reason for reason in entry["because"] if reason not in shared]
                lines.append("    %s: %s%s" % (gate, entry["result"].replace("_", " "), " (%s)" % "; ".join(own) if own else ""))
            lines += ["    warning: " + warning for entry in found["gates"].values() for warning in entry.get("warnings", [])]
    for claim in result.get("claims", []):
        asked = claim["questions"]
        lines.append("claim %s, %s against %s, %s: %s%s | new model family | kept-back questions: %d of %d" % (
            claim["component"], claim["candidate"], claim["reference"], claim["says"].replace("_", " "), claim["result"].replace("_", " "),
            " (%s)" % "; ".join(claim["because"]) if claim["because"] else "", asked["kept_back"], asked["asked"]))
    silent = [name for name, part in result["components"].items() if all(found["label"] == "no run" for found in part["modes"].values())]
    lines.append("no run at all: " + (", ".join(silent) or "none"))
    score = result["composite"]["score"]
    lines.append("composite: " + ("withheld (%s)" % "; ".join(result["composite"]["withheld_because"]) if score is None else json.dumps(score)))
    return lines


# Command line ----------------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    from . import index_confirmation
    actions = parser.add_subparsers(dest="index_action", required=True)
    actions.add_parser("rules", help="Show the draft rules, their digest and the open questions.")
    show = actions.add_parser("report", help="What finished, regraded runs say about each component. Asks no model.")
    show.add_argument("--evidence", required=True, help="File that lists the setups, runs and decisions.")
    show.add_argument("--output", help="Also write the complete report to this file.")
    index_confirmation.add_arguments(actions, show)


def command(args: argparse.Namespace) -> int:
    from . import index_confirmation
    try:
        spec = load_spec()
        if args.index_action == "rules":
            print(json.dumps({**{name: spec[name] for name in ("index", "revision", "state", "spec_sha256", "publishable", "index_mode", "categories", "components", "rules", "comparable", "open_questions")},
                              "frozen": False}, indent=2))
            return 0
        return index_confirmation.command(args, spec)
    except (lane.HarnessError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        print("error: a file has an unexpected shape (%s)" % type(error).__name__, file=sys.stderr)
        return 2
