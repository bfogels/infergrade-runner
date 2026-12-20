"""Experimental: which tested setup serves this traffic within the latency target?

Plans the next `endpoint-performance` run from the results so far, then turns them into an
answer. It never starts an engine: `tune` takes a function that does. The plan depends only
on the specification and the results, so it can stop and continue at any point.
See docs/endpoint_tuner.md.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import shlex
from statistics import median
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from infergrade import endpoint_performance as perf
from infergrade import public_harness as lane
from infergrade.atomic_json import write_json_atomic

SPEC_VERSION = "infergrade.endpoint_tuner_spec.experimental_v1"
PROPOSAL_VERSION = "infergrade.endpoint_tuner_proposal.experimental_v1"
CARDS_VERSION = "infergrade.endpoint_tuner_cards.experimental_v1"
QUALITY_VERSION = "infergrade.endpoint_tuner_quality.experimental_v1"
# Two names, so that a reader of measured answers cannot open a simulated one by mistake.
ANSWER_VERSIONS = {"measured": "infergrade.endpoint_tuner_answer.experimental_v1",
                   "simulated": "infergrade.endpoint_tuner_simulated_answer.experimental_v1"}
SIMULATED = "SIMULATED. These numbers come from an invented server and describe no real one."

ENGINES = {"llama_cpp": "gguf", "vllm": "safetensors"}  # and the kind of model file each one takes
LAYOUTS = ("one_card", "two_copies", "split")
CACHES = ("native", "reduced")  # reduced is Q8_0 in llama.cpp and FP8 in vLLM, which are not the same thing
BATCHES = ("standard", "small")  # small: long prompts are read in smaller pieces, so they hold up others less
CONTEXTS = (4096, 8192, 16384, 32768)
SESSIONS = (1, 2, 4, 8)
OBJECTIVES = ("on_time_per_second", "fewest_cards")
# For each workload: the fewest tokens its window must have besides the reply, and the longest request it sends.
# None means that requests grow with the window. No real workload does that yet.
SIMULATED_WORKLOAD = "simulated-documents"
WORKLOADS = {perf.DOCUMENTS: (perf.DOCUMENT_ROOM, 2700), SIMULATED_WORKLOAD: (0, None)}

STATES = ("meets_target", "too_slow", "memory_limit", "quality_loss", "unresolved", "untested")
OUTCOMES = ("ran", "out_of_memory", "server_died", "unusable")
QUALITY = ("no_loss", "loss", "unresolved")
REQUESTS = 90  # per run: 30 conversations of 3 questions, the most the lane sends at one level

# The decision rules. docs/endpoint_tuner.md explains them and reports how often they are wrong.
PASS_RISK = 0.10  # accept only if a setup exactly at the limit would do this well at most this often
SLOW_RISK = 0.01  # reject only if a setup exactly at the limit would do this badly at most this often
CLEAR_ROOM = 0.8  # one run is enough only if the time at the required share is within 80% of the target
CLEARLY_LATE = 1.1  # and one run can reject only on answers more than 10% late, because starts differ
SEARCH_RUNS = 3  # runs of one point while searching, before it is left unresolved
STARTS = (3, 5)  # fresh server starts for a finalist: at least, at most
SIMILAR = 0.85  # setups within 15% of the best rate are all confirmed, at most three
WEIGHTS_AT_LEAST = 0.85  # of the file must be on the cards; an engine may keep the word table in main memory
_MIB = 1024 * 1024

Cell = Tuple[int, int]  # context tokens per session, sessions


@dataclass(frozen=True)
class Setup:
    model: str
    engine: str
    layout: str
    cache: str = "native"
    batch: str = "standard"

    @property
    def name(self) -> str:
        extra = [word for word, on in (("reduced cache", self.cache == "reduced"), ("small batches", self.batch == "small")) if on]
        return " · ".join([self.model, self.engine, self.layout.replace("_", " "), *extra])


@dataclass(frozen=True)
class Proposal:
    number: int
    purpose: str  # layout, repeat, diagnose, tune, confirm or boundary
    setup: Setup
    context_tokens: int
    sessions: int


@dataclass(frozen=True)
class Stop:
    why: str  # finished, budget_spent or runs_do_not_count
    detail: Optional[str] = None


@dataclass(frozen=True)
class Request:
    kind: str
    first_answer_ms: Optional[float]
    on_time: Optional[bool]  # None: the records do not say
    finished: bool  # the reply ended by itself


@dataclass(frozen=True)
class Trial:
    """One server start at one point. Build it with `make_trial`, which applies the checks."""
    evidence: str
    spec_sha256: str
    proposal: Proposal
    outcome: str
    gpu_seconds: float
    requests: Tuple[Request, ...] = ()
    seconds: Optional[float] = None
    cards: Tuple[Mapping[str, Any], ...] = ()
    reason: Optional[str] = None  # why the run says nothing about the setup
    cannot_pass: Optional[str] = None  # why it can show a miss but not a pass
    source_sha256: Optional[str] = None

    @property
    def rate(self) -> float:
        """Replies per second that began on time and ended by themselves."""
        return sum(bool(r.on_time and r.finished) for r in self.requests) / self.seconds if self.seconds else 0.0


@dataclass(frozen=True)
class Verdict:
    state: str
    reason: str
    failed: bool = False  # an observed failure, so a limit
    again: bool = False  # another run could settle it
    close: bool = False  # it ran, and the times are too near the target to call


# Specification -------------------------------------------------------------------------

def validate_spec(payload: Any) -> Dict[str, Any]:
    """Return a checked copy. Closed lists only: nothing here is ever passed to a shell."""
    spec = lane._exact(payload, "spec", {"spec_version": str, "evidence": str, "cards": list, "models": list, "engines": dict, "options": dict,
                                         "workload": str, "requests": dict, "sessions": int, "target": dict, "reserve_mb_per_card": int,
                                         "objective": str, "budget": dict})
    _choice(spec["spec_version"], (SPEC_VERSION,), "spec_version")
    _choice(spec["evidence"], tuple(ANSWER_VERSIONS), "evidence")
    _choice(spec["objective"], OBJECTIVES, "objective")
    _choice(spec["workload"], tuple(WORKLOADS), "workload")
    if (spec["workload"] == SIMULATED_WORKLOAD) != (spec["evidence"] == "simulated"):
        raise lane.HarnessError("the workload %s and simulated evidence belong together" % SIMULATED_WORKLOAD)

    cards = [lane._exact(card, "cards", {"index": int, "name": str, "memory_total_mb": int, "memory_free_mb": int}) for card in spec["cards"]]
    if not 1 <= len(cards) <= 2 or len({card["index"] for card in cards}) != len(cards):
        raise lane.HarnessError("cards must list one or two different cards")
    if any(not 0 <= card["memory_free_mb"] <= card["memory_total_mb"] or card["index"] < 0 for card in cards):
        raise lane.HarnessError("a card has an impossible amount of memory")
    if not 0 <= spec["reserve_mb_per_card"] < min(card["memory_total_mb"] for card in cards):
        raise lane.HarnessError("reserve_mb_per_card must be smaller than a card")

    engines = {}
    for name, build in spec["engines"].items():
        _choice(name, tuple(ENGINES), "engines")
        real = spec["evidence"] == "measured" and name == "llama_cpp"
        engines[name] = lane._exact(build, "engines.%s" % name, {"binary": str, "binary_sha256": str} if real else {})
    models = []
    for entry in spec["models"]:
        model = lane._exact(entry, "models", {"label": str, "format": str, "path": str, "sha256": str, "size_bytes": int}, {"dense_cache": dict})
        _choice(model["format"], tuple(ENGINES.values()), "models.format")
        if model["size_bytes"] < 1 or not lane._LABEL.fullmatch(model["label"]):
            raise lane.HarnessError("a model has no size, or a label with other characters than letters, digits, dots, dashes and underscores")
        if "dense_cache" in model:
            layout = lane._exact(model["dense_cache"], "models.dense_cache", {"layers": int, "kv_heads": int, "head_dim": int})
            if min(layout.values()) < 1:
                raise lane.HarnessError("models.dense_cache needs numbers above 0; leave it out if the layout is not known")
        models.append(model)
    if not models or len({model["label"] for model in models}) != len(models) or not engines:
        raise lane.HarnessError("name at least one engine, and models with different labels")

    options = lane._exact(spec["options"], "options", {"layouts": list, "caches": list, "batches": list})
    for name, allowed in (("layouts", LAYOUTS), ("caches", CACHES), ("batches", BATCHES)):
        for value in options[name]:
            _choice(value, allowed, "options.%s" % name)
        if not options[name] or (name != "layouts" and allowed[0] not in options[name]):
            raise lane.HarnessError("options.%s must include %s" % (name, allowed[0]))

    asked = lane._exact(spec["requests"], "requests", {"longest_tokens": int, "reply_tokens": int, "thinking": bool})
    target = lane._exact(spec["target"], "target", {"first_answer_ms": int, "share": float})
    budget = lane._exact(spec["budget"], "budget", {"gpu_hours": float, "trial_seconds": int})
    if min(asked["longest_tokens"], asked["reply_tokens"], target["first_answer_ms"]) < 1 or not 1 <= spec["sessions"] <= SESSIONS[-1]:
        raise lane.HarnessError("requests and target.first_answer_ms must be above 0, and sessions from 1 to %d" % SESSIONS[-1])
    if not 0.5 <= target["share"] <= 0.98:  # five starts of 30 questions of each kind cannot confirm more
        raise lane.HarnessError("target.share must be from 0.5 to 0.98")
    if not budget["gpu_hours"] > 0 or not 60 <= budget["trial_seconds"] <= 7200:
        raise lane.HarnessError("budget.gpu_hours must be above 0, and budget.trial_seconds from 60 to 7200")
    checked = {**spec, "cards": cards, "engines": engines, "models": models, "options": options, "requests": asked, "target": target, "budget": budget}
    longest = WORKLOADS[spec["workload"]][1]
    if longest is not None and asked["longest_tokens"] > longest:
        raise lane.HarnessError("%s sends at most about %d tokens, so it cannot show how a server handles requests of %d"
                                % (spec["workload"], longest, asked["longest_tokens"]))
    target_cell(checked)
    if not setups(checked):
        raise lane.HarnessError("no setup is possible: each engine needs a model file in its own format, and two cards for two copies or a split")
    return checked


def _choice(value: Any, allowed: Sequence[str], where: str) -> None:
    if value not in allowed:
        raise lane.HarnessError("%s must be one of: %s" % (where, ", ".join(allowed)))


def target_cell(spec: Mapping[str, Any]) -> Cell:
    """The smallest listed window that holds the longest request and its reply, at the stated number of sessions."""
    floor, _ = WORKLOADS[spec["workload"]]
    needed = max(spec["requests"]["longest_tokens"], floor) + spec["requests"]["reply_tokens"]
    for context in CONTEXTS:
        if context >= needed:
            return context, spec["sessions"]
    raise lane.HarnessError("the longest request and its reply need %d tokens; this search goes up to %d" % (needed, CONTEXTS[-1]))


def request_tokens(spec: Mapping[str, Any], context: int) -> int:
    """How long the longest request must be for a pass at this window to mean anything."""
    grows = WORKLOADS[spec["workload"]][1] is None
    return context - spec["requests"]["reply_tokens"] if grows else spec["requests"]["longest_tokens"]


def setups(spec: Mapping[str, Any]) -> List[Setup]:
    """The plain setups. Reduced caches and small batches come in only when a limit calls for them."""
    return [Setup(model["label"], engine, layout) for model in spec["models"] for engine in spec["engines"] if ENGINES[engine] == model["format"]
            for layout in LAYOUTS if layout in spec["options"]["layouts"] and (layout == "one_card" or len(spec["cards"]) == 2)]


def cards_for(spec: Mapping[str, Any], setup: Setup) -> List[int]:
    if setup.layout != "one_card":
        return [card["index"] for card in spec["cards"]]
    return [max(spec["cards"], key=lambda card: card["memory_free_mb"])["index"]]


def memory_problem(spec: Mapping[str, Any], setup: Setup, context: int, sessions: int) -> Optional[str]:
    """Why a setup cannot fit, from amounts it certainly needs. An unknown cache layout counts as nothing, so it stays testable."""
    model = next(model for model in spec["models"] if model["label"] == setup.model)
    each = math.ceil(sessions / 2) if setup.layout == "two_copies" else sessions
    need, layout = WEIGHTS_AT_LEAST * model["size_bytes"], model.get("dense_cache")
    if layout:
        # llama.cpp sets aside every session's window at the start. vLLM can let others wait, so only one session must fit.
        held = context * each if setup.engine == "llama_cpp" else request_tokens(spec, context) + spec["requests"]["reply_tokens"]
        need += 2 * layout["layers"] * layout["kv_heads"] * layout["head_dim"] * (2 if setup.cache == "native" else 1) * held
    used = [card["memory_total_mb"] - spec["reserve_mb_per_card"] for card in spec["cards"] if card["index"] in cards_for(spec, setup)]
    have = sum(used) if setup.layout == "split" else min(used)
    if need / _MIB <= have:
        return None
    return "needs at least %d MB%s, and %d MB is usable" % (need / _MIB, " on each card" if setup.layout == "two_copies" else "", have)


# What the performance lane can do today ------------------------------------------------

def lane_refusal(spec: Mapping[str, Any], setup: Setup, context: int, sessions: int) -> Optional[str]:
    """Why the endpoint-performance lane cannot run this yet. Simulated servers can do everything."""
    if spec["evidence"] == "simulated":
        return None
    if setup.engine != "llama_cpp":
        return "the performance lane cannot start %s yet" % setup.engine
    if setup.layout == "two_copies":
        return "the performance lane cannot put two servers behind one address yet"
    if setup.cache != "native":
        return "the performance lane cannot set the cache type yet"
    if setup.batch != "standard":
        return "the performance lane cannot set batch sizes yet"
    least = WORKLOADS[spec["workload"]][0] + spec["requests"]["reply_tokens"]
    return "%s needs a window of at least %d tokens" % (spec["workload"], least) if context < least else None


def performance_request(spec: Mapping[str, Any], proposal: Proposal) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """The endpoint-performance request for one proposal, and the environment that picks the cards."""
    if spec["evidence"] != "measured":
        raise lane.HarnessError("a simulated plan has no real request")
    refused = lane_refusal(spec, proposal.setup, proposal.context_tokens, proposal.sessions)
    if refused:
        raise lane.HarnessError("not possible yet: %s" % refused)
    model = next(model for model in spec["models"] if model["label"] == proposal.setup.model)
    limit = spec["budget"]["trial_seconds"]
    request = {"request_version": perf.REQUEST_VERSION, "workload": spec["workload"], "model": {key: model[key] for key in ("label", "path", "sha256")},
               "server": {"mode": "managed", **spec["engines"]["llama_cpp"], "context_tokens": proposal.context_tokens, "gpu_layers": 999},
               "load": {"concurrency": [proposal.sessions], "requests_per_level": REQUESTS},
               "reply": {"max_tokens": spec["requests"]["reply_tokens"], "thinking": spec["requests"]["thinking"]},
               "first_answer_target_ms": spec["target"]["first_answer_ms"],
               "limits": {"wall_seconds": limit, "request_timeout_seconds": min(300, limit)}}
    visible = ",".join(map(str, cards_for(spec, proposal.setup)))
    return perf.validate_request(request), {"CUDA_VISIBLE_DEVICES": visible, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


# Results -------------------------------------------------------------------------------

_NO_MEMORY = re.compile(r"out of memory|failed to allocate|unable to allocate", re.IGNORECASE)


def make_trial(spec: Mapping[str, Any], proposal: Proposal, *, evidence: str, outcome: str, gpu_seconds: float, requests: Sequence[Request] = (),
               seconds: Optional[float] = None, longest_request_tokens: Optional[int] = None, unexpected_reuse: Optional[int] = None,
               cards: Optional[Sequence[Mapping[str, Any]]] = None, reason: Optional[str] = None, cannot_pass: Optional[str] = None,
               source_sha256: Optional[str] = None) -> Trial:
    """Check one run's evidence. Simulated and real runs go through the same checks."""
    _choice(outcome, OUTCOMES, "outcome")
    if evidence != spec["evidence"]:
        raise lane.HarnessError("refused: %s results cannot join a %s search" % (evidence, spec["evidence"]))
    if not gpu_seconds >= 0 or not math.isfinite(gpu_seconds):
        raise lane.HarnessError("a run must say how many GPU seconds it took")
    if outcome == "ran":
        reason = reason or _placement_problem(spec, proposal.setup, cards)
        if len(requests) != REQUESTS or not seconds:
            reason = reason or "not every scheduled request is accounted for"
        outcome = "unusable" if reason else outcome
        wanted = request_tokens(spec, proposal.context_tokens)
        if cannot_pass:
            pass
        elif longest_request_tokens is None or longest_request_tokens < wanted:
            cannot_pass = "the longest request had %s tokens, not %d" % (longest_request_tokens or "an unknown number of", wanted)
        elif unexpected_reuse is None:
            cannot_pass = "the server did not say what it reused, so the first answers may be too fast"
        elif unexpected_reuse:
            cannot_pass = "the server reused text in %d requests that should have been new" % unexpected_reuse
    return Trial(evidence, lane._digest(spec), proposal, outcome, float(gpu_seconds), tuple(requests), seconds, tuple(cards or ()),
                 reason, cannot_pass, source_sha256)


def _placement_problem(spec: Mapping[str, Any], setup: Setup, cards: Optional[Sequence[Mapping[str, Any]]]) -> Optional[str]:
    """Without per-card memory nothing shows that the cards in question did the work, or what was left free."""
    if not cards:
        return "no memory record for the cards"
    fields = {"index": int, "name": str, "memory_total_mb": int, "lowest_free_mb": int, "added_mb": int}
    found = {card["index"]: card for card in (lane._exact(card, "cards", fields) for card in cards)}
    if {(i, card["name"], card["memory_total_mb"]) for i, card in found.items()} != {(c["index"], c["name"], c["memory_total_mb"]) for c in spec["cards"]}:
        raise lane.HarnessError("the run was made on other cards than the specification names")
    size = next(model["size_bytes"] for model in spec["models"] if model["label"] == setup.model) / _MIB
    used = cards_for(spec, setup)
    least = 0.5 * size / (len(used) if setup.layout == "split" else 1)  # half of an even share; a split need not be even
    if any((card["added_mb"] >= least) != (index in used) for index, card in found.items()):
        return "the model was not on the cards this setup uses"
    return None


def trial_from_report(spec: Mapping[str, Any], proposal: Proposal, report: Any, cards: Optional[Sequence[Mapping[str, Any]]], server_log: str = "") -> Trial:
    """One real endpoint-performance report. Refuses a report of anything but exactly this proposal."""
    expected, _ = performance_request(spec, proposal)
    if not isinstance(report, dict) or report.get("report_version") != perf.REPORT_VERSION or report.get("evidence_tier") != "managed_local_run" \
            or any("simulat" in str(key).lower() for key in report) or "evidence" in report:
        raise lane.HarnessError("this is not a report of a managed endpoint-performance run")
    seen, levels = report["request"], report["levels"]
    wanted = {**{key: expected[key] for key in ("workload", "load", "reply", "limits", "first_answer_target_ms")}, "body": perf.request_body(expected),
              "model": {key: value for key, value in expected["model"].items() if key != "path"},
              "server": {key: value for key, value in expected["server"].items() if key != "binary"}, "slots": proposal.sessions}
    different = sorted(key for key, value in wanted.items() if seen.get(key) != value)
    if different:
        raise lane.HarnessError("the report is of another run: %s differ" % ", ".join(different))
    common = {"evidence": "measured", "gpu_seconds": report["wall_seconds"] * len(spec["cards"]), "cards": cards, "source_sha256": lane._digest(report)}
    stopped = report["stopped_by"]
    if (report["state"] == "complete") != (stopped is None):
        raise lane.HarnessError("the report does not say clearly whether the run was complete")
    if stopped in ("server_exited", "server_gone"):
        return make_trial(spec, proposal, outcome="out_of_memory" if _NO_MEMORY.search(server_log) else "server_died", **common)
    if stopped not in (None, "wall_time_limit") or not levels:
        return make_trial(spec, proposal, outcome="unusable", reason="the run stopped early: %s" % (stopped or "nothing was sent"), **common)
    level, server = levels[0], report["reported_server"]
    rows = level["requests"]
    if len(levels) != 1 or level["concurrency"] != proposal.sessions or [row["request"] for row in rows] != list(range(REQUESTS)) \
            or [row["kind"] for row in rows] != [perf.KINDS[n % len(perf.KINDS)] for n in range(REQUESTS)]:
        raise lane.HarnessError("the report does not hold every scheduled request once")
    reason, target, requests = None, spec["target"]["first_answer_ms"], []
    sent = [row for row in rows if row["outcome"] != "missing"]
    if not server["gpu_layers_total"] or server["gpu_layers_offloaded"] != server["gpu_layers_total"]:
        reason = "part of the model did not run on a GPU"
    elif not sent or (stopped is None and len(sent) < REQUESTS):
        reason = "the client's records are incomplete"
    else:  # the lane's own rules for when a first answer cannot be timed
        reason = perf.summarize(sent, target, spec["requests"]["thinking"])["withheld"]
    for row in rows:
        answered = row["outcome"] == "answered"
        on_time = None if row["outcome"] == "missing" else answered and row["first_answer_ms"] <= target
        requests.append(Request(row["kind"], row["first_answer_ms"] if answered else None, on_time, answered and row.get("finish_reason") == "stop"))
    lengths = [row.get("prompt_tokens") for row in rows if row["outcome"] == "answered"]
    return make_trial(spec, proposal, outcome="ran", reason=reason, requests=requests, seconds=level["summary"]["seconds_to_drain"],
                      longest_request_tokens=max(lengths) if lengths and None not in lengths else None,
                      unexpected_reuse=level["unexpected_reuse"], cannot_pass="the run hit its time limit before every request was answered" if stopped else None, **common)


def trial_without_report(spec: Mapping[str, Any], proposal: Proposal, server_log: str) -> Trial:
    """The server never became ready. How long that took is unknown, so the whole limit is charged."""
    full = bool(_NO_MEMORY.search(server_log))
    return make_trial(spec, proposal, evidence="measured", outcome="out_of_memory" if full else "unusable",
                      gpu_seconds=spec["budget"]["trial_seconds"] * len(spec["cards"]), reason=None if full else "the server did not start, or stopped before the test")


# Decisions -----------------------------------------------------------------------------

@lru_cache(maxsize=None)
def at_most(misses: int, scheduled: int, rate: float) -> float:
    """The chance of this many misses or fewer if each request misses at this rate."""
    return min(1.0, sum(math.comb(scheduled, n) * rate ** n * (1 - rate) ** (scheduled - n) for n in range(misses + 1)))


def judge(spec: Mapping[str, Any], trials: Sequence[Trial], quality: Optional[str] = None) -> Verdict:
    """What the runs of one setup at one point show. Every kind of question must meet the target, not just the average."""
    if not trials:
        return Verdict("untested", "not tested")
    starts = len(trials)
    if any(trial.outcome == "out_of_memory" for trial in trials):
        return Verdict("memory_limit", "the server ran out of memory", failed=True)
    left = [(card["lowest_free_mb"], card["index"]) for trial in trials if trial.outcome == "ran" for card in trial.cards]
    if left and min(left)[0] < spec["reserve_mb_per_card"]:
        return Verdict("memory_limit", "card %d had %d MB free at its fullest, and %d MB must stay free" % (min(left)[1], min(left)[0], spec["reserve_mb_per_card"]), failed=True)
    died = sum(trial.outcome == "server_died" for trial in trials)
    if died:
        return Verdict("unresolved", "the server died in %d of %d starts" % (died, starts), failed=True)

    fresh = [trial for trial in trials if trial.proposal.purpose == "confirm" and trial.outcome == "ran"]
    confirming = len(fresh) >= STARTS[0]  # then the runs that picked the setup no longer count
    used = [trial for trial in (fresh if confirming else trials) if trial.outcome == "ran"]
    unusable = next((trial.reason for trial in trials if trial.outcome == "unusable"), None)
    if not used:
        return Verdict("unresolved", str(unusable), again=True)
    target, allowed = spec["target"]["first_answer_ms"], round(1 - spec["target"]["share"], 9)
    rows = [request for trial in used for request in trial.requests]
    groups = {kind: [row for row in rows if row.kind == kind] for kind in dict.fromkeys(row.kind for row in rows)}
    limit = target * (CLEARLY_LATE if len(used) == 1 else 1)
    for name, group in [*groups.items(), ("all", rows)]:
        late = sum(row.on_time is False and (row.first_answer_ms is None or row.first_answer_ms > limit) for row in group)
        if late and 1 - at_most(late - 1, len(group), allowed) <= SLOW_RISK:
            return Verdict("too_slow", "%d of %d %s questions were late or unanswered" % (late, len(group), name.replace("_", "-")), failed=True)
    blocked = next((trial.cannot_pass for trial in used if trial.cannot_pass), None)
    if blocked:
        return Verdict("unresolved", blocked)

    def enough(group: Sequence[Request]) -> bool:
        return at_most(sum(not row.on_time for row in group), len(group), allowed) <= PASS_RISK

    def clear(group: Sequence[Request]) -> bool:
        time = perf.percentile([row.first_answer_ms if row.on_time else None for row in group], spec["target"]["share"])
        return time is not None and time <= CLEAR_ROOM * target
    weak = [kind for kind, group in groups.items() if not enough(group) and (confirming or not clear(group))]
    if weak or not enough(rows):
        return Verdict("unresolved", "too close to the target after %d %s (%s)" % (len(used), "start" if len(used) == 1 else "starts", ", ".join(weak) or "overall"), again=True, close=True)
    if quality == "loss":
        return Verdict("quality_loss", "answers were worse than the reference at this load", failed=True)
    return Verdict("meets_target", "on time in %d %s" % (len(used), "start" if len(used) == 1 else "starts"))


def validate_quality(spec: Mapping[str, Any], payload: Any) -> Dict[Tuple[Setup, int, int], str]:
    """Quality at exactly one load, judged elsewhere. It only ever applies to the point it was checked at."""
    found = lane._exact(payload, "quality", {"quality_version": str, "evidence": str, "checks": list})
    _choice(found["quality_version"], (QUALITY_VERSION,), "quality_version")
    if found["evidence"] != spec["evidence"]:
        raise lane.HarnessError("refused: %s quality checks cannot join a %s search" % (found["evidence"], spec["evidence"]))
    checks = {}
    for entry in found["checks"]:
        check = lane._exact(entry, "quality.checks", {"setup": dict, "context_tokens": int, "sessions": int, "outcome": str, "report_sha256": str})
        _choice(check["outcome"], QUALITY, "quality.checks.outcome")
        key = (_setup(check["setup"]), check["context_tokens"], check["sessions"])
        if key in checks:
            raise lane.HarnessError("the same point has two quality checks")
        checks[key] = check["outcome"]
    return checks


class Book:
    """What the results so far say and what to run next. Built afresh for every step."""

    def __init__(self, spec: Mapping[str, Any], trials: Sequence[Trial], quality: Optional[Mapping[Tuple[Setup, int, int], str]] = None) -> None:
        self.spec, self.trials, self.quality = spec, list(trials), dict(quality or {})
        self.target, self.contexts = target_cell(spec), CONTEXTS
        self.sessions = sorted({*SESSIONS, spec["sessions"]})
        self.runs: Dict[Tuple[Setup, int, int], List[Trial]] = {}
        digest, sources = lane._digest(spec), [trial.source_sha256 for trial in trials if trial.source_sha256]
        if len(set(sources)) != len(sources):
            raise lane.HarnessError("refused: the same report was counted twice")
        for trial in trials:
            if trial.evidence != spec["evidence"] or trial.spec_sha256 != digest:
                raise lane.HarnessError("refused: a run belongs to another search, or mixes simulated and measured results")
            where = trial.proposal
            self.runs.setdefault((where.setup, where.context_tokens, where.sessions), []).append(trial)
        self.cap = spec["budget"]["trial_seconds"] * len(spec["cards"])  # every listed card is kept for the search, used or not
        self.used = sum(trial.gpu_seconds for trial in trials)
        self.left = spec["budget"]["gpu_hours"] * 3600 - self.used
        self._verdicts: Dict[Tuple[Setup, int, int], Verdict] = {}

    # Reading
    def at(self, setup: Setup, cell: Cell) -> List[Trial]:
        return self.runs.get((setup, *cell), [])

    def fresh(self, setup: Setup, cell: Cell) -> List[Trial]:
        """The confirmation starts that gave a result."""
        return [trial for trial in self.at(setup, cell) if trial.proposal.purpose == "confirm" and trial.outcome == "ran"]

    def tries(self, setup: Setup, cell: Cell) -> int:
        return sum(trial.proposal.purpose == "confirm" for trial in self.at(setup, cell))

    def verdict(self, setup: Setup, cell: Cell) -> Verdict:
        key = (setup, *cell)
        if key not in self._verdicts:
            self._verdicts[key] = judge(self.spec, self.at(setup, cell), self.quality.get(key))
        return self._verdicts[key]

    def passes(self, setup: Setup, cell: Cell) -> bool:
        return self.verdict(setup, cell).state == "meets_target"

    def tested(self, cell: Cell) -> List[Setup]:
        return [setup for setup, *where in self.runs if tuple(where) == cell]

    def rate(self, setup: Setup, cell: Cell, fresh: bool = False) -> float:
        """Median over starts. Finalists are chosen by the search runs and ranked by the fresh ones."""
        runs = self.fresh(setup, cell) if fresh else [trial for trial in self.at(setup, cell) if trial.proposal.purpose != "confirm"]
        return median([trial.rate for trial in runs if trial.outcome == "ran"] or [0.0])

    def size(self, setup: Setup) -> int:
        return len(cards_for(self.spec, setup))

    def skip(self, setup: Setup, cell: Cell) -> Optional[str]:
        return lane_refusal(self.spec, setup, *cell) or memory_problem(self.spec, setup, *cell)

    def order(self, found: Sequence[Setup], cell: Cell, fresh: bool = False) -> List[Setup]:
        few = self.spec["objective"] == "fewest_cards"
        return sorted(found, key=lambda setup: (self.size(setup) if few else 0, -self.rate(setup, cell, fresh), setup.name))

    def confirmed(self, cell: Cell) -> List[Setup]:
        """Best first. If the starts of two setups overlap, the one with fewer cards goes first."""
        found = self.order([setup for setup in self.tested(cell) if self.passes(setup, cell) and len(self.fresh(setup, cell)) >= STARTS[0]], cell, True)
        if found:
            alike = [setup for setup in found if self.alike(found[0], setup, cell)]
            first = min(alike, key=lambda setup: (self.size(setup), found.index(setup)))
            found.remove(first)
            found.insert(0, first)
        return found

    def alike(self, one: Setup, other: Setup, cell: Cell) -> bool:
        first, second = ([trial.rate for trial in self.fresh(setup, cell) if trial.outcome == "ran"] for setup in (one, other))
        return bool(first and second) and max(min(first), min(second)) <= min(max(first), max(second))

    # Choosing the next run
    def next(self) -> Union[Proposal, Stop]:
        recent = self.trials[-SEARCH_RUNS:]
        if len(recent) == SEARCH_RUNS and all(trial.outcome == "unusable" or trial.cannot_pass for trial in recent):
            return Stop("runs_do_not_count", recent[-1].reason or recent[-1].cannot_pass)
        step = self.choose()
        if step is None:
            return Stop("finished")
        if self.left < self.cap:  # a run starts only if its whole time limit still fits
            return Stop("budget_spent")
        purpose, setup, cell = step
        return Proposal(len(self.trials) + 1, purpose, setup, *cell)

    def descent(self) -> List[Cell]:
        """The target first. Below it fewer sessions, then shorter documents if the workload has them."""
        context, sessions = self.target
        shorter = [c for c in reversed(self.contexts) if c < context] if WORKLOADS[self.spec["workload"]][1] is None else []
        return [(context, s) for s in reversed(self.sessions) if s <= sessions] + [(c, sessions) for c in shorter]

    def choose(self) -> Optional[Tuple[str, Setup, Cell]]:
        for cell in self.descent():
            passing = [setup for setup in self.tested(cell) if self.passes(setup, cell)]
            # Once something passes, keep enough time to confirm it: two usual runs and one at its full limit,
            # after a search run that may take twice as long as usual.
            usual = max((trial.gpu_seconds for setup in passing for trial in self.at(setup, cell)), default=0.0)
            if not passing or self.left >= self.cap + 4 * usual:
                step = self.layouts(cell) or self.repeats(cell) or self.tuning(cell)
                if step:
                    return step
            step = self.confirming(cell)
            if step:
                return step
            if self.confirmed(cell):
                return self.boundary(cell)
        return None

    def layouts(self, cell: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        new = [setup for setup in setups(self.spec) if not self.at(setup, cell) and not self.skip(setup, cell)]
        return ("layout", new[0], cell) if new else None

    def repeats(self, cell: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        for setup in self.order(self.tested(cell), cell):
            if self.tries(setup, cell) or len(self.at(setup, cell)) >= SEARCH_RUNS:
                continue
            better = any(self.passes(other, cell) and self.size(other) <= self.size(setup) and SIMILAR * self.rate(other, cell) > self.rate(setup, cell)
                         for other in self.tested(cell))
            if (self.verdict(setup, cell).again and not better) or self.odd(setup, cell):
                return "repeat", setup, cell
        return None

    def odd(self, setup: Setup, cell: Cell) -> bool:
        """It passed, yet failed with less to do. One of the two may be noise."""
        easier = [(c, s) for who, c, s in self.runs if who == setup and (c, s) != cell and c <= cell[0] and s <= cell[1]]
        return self.passes(setup, cell) and any(self.verdict(setup, other).failed for other in easier)

    def tuning(self, cell: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        """Change only the setting behind an observed limit."""
        for setup in self.order(self.tested(cell), cell):
            state, tuned = self.verdict(setup, cell).state, None
            slow = state == "too_slow" or (self.verdict(setup, cell).close and len(self.at(setup, cell)) >= SEARCH_RUNS)
            if state == "memory_limit" and setup.cache == "native" and "reduced" in self.spec["options"]["caches"]:
                tuned = replace(setup, cache="reduced")
            elif slow and cell[1] > 1 and setup.batch == "standard" and "small" in self.spec["options"]["batches"]:
                alone = (cell[0], 1)  # only if it is fast enough alone is waiting for others the problem
                if self.skip(replace(setup, batch="small"), cell):
                    continue
                if not self.at(setup, alone):
                    return "diagnose", setup, alone
                tuned = replace(setup, batch="small") if self.passes(setup, alone) else None
            if tuned and not self.at(tuned, cell) and not self.skip(tuned, cell):
                return "tune", tuned, cell
        return None

    def finalists(self, cell: Cell) -> List[Setup]:
        alive = [setup for setup in self.tested(cell) if self.passes(setup, cell) or (self.tries(setup, cell) and self.verdict(setup, cell).again)]
        alive = self.order([setup for setup in alive if len(self.fresh(setup, cell)) >= STARTS[0] and self.passes(setup, cell) or self.tries(setup, cell) < STARTS[1]], cell)
        if not alive:
            return []
        best = max(self.rate(setup, cell) for setup in alive)
        chosen = [setup for setup in alive if self.rate(setup, cell) >= SIMILAR * best][:3] or alive[:1]
        cheaper = [setup for setup in alive if self.size(setup) < min(map(self.size, chosen))]
        others = [setup for setup in alive if setup not in chosen]
        return chosen + (cheaper[:1] or (others[:1] if len(chosen) == 1 else []))

    def confirming(self, cell: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        """Fresh starts in rounds, with the order turned around each time. If time is short, the best one goes first."""
        open_, needed = {}, 0.0
        for setup in self.finalists(cell):
            if len(self.fresh(setup, cell)) < STARTS[0] or not self.passes(setup, cell):
                usual = max(trial.gpu_seconds for trial in self.at(setup, cell))
                needed += usual * max(1, STARTS[0] - len(self.fresh(setup, cell)))
                if open_ and needed - usual + self.cap > self.left:  # the last start must fit at its full limit
                    break
                open_[setup] = self.tries(setup, cell)
        if not open_:
            return None
        turn = min(open_.values())
        waiting = [setup for setup, count in open_.items() if count == turn]
        return "confirm", waiting[-1 if turn % 2 else 0], cell

    def boundary(self, start: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        """Outward from the confirmed point, for the winner and the runner-up, until something fails."""
        area = [(c, s) for c in self.contexts if c >= start[0] for s in self.sessions if s >= start[1]]
        steps = {cell: self.contexts.index(cell[0]) + self.sessions.index(cell[1]) for cell in area}
        for setup in self.confirmed(start)[:2]:
            for cell in sorted(area, key=lambda cell: (steps[cell], cell[0])):
                easier = [other for other in area if other != cell and other[0] <= cell[0] and other[1] <= cell[1]]
                if cell == start or self.skip(setup, cell) or any(self.at(setup, other) and not self.passes(setup, other) for other in easier) \
                        or not any(self.passes(setup, other) for other in easier if steps[cell] - steps[other] == 1):
                    continue
                if not self.at(setup, cell):
                    return "boundary", setup, cell
                if self.verdict(setup, cell).again and len(self.at(setup, cell)) < SEARCH_RUNS:
                    return "repeat", setup, cell
        return None


def tune(spec_payload: Any, execute: Callable[[Proposal], Trial], quality: Any = None) -> Tuple[Dict[str, Any], List[Trial]]:
    """Run the whole search. `execute` runs one proposal and returns `make_trial(...)` for it."""
    spec = validate_spec(spec_payload)
    checks = validate_quality(spec, quality) if quality is not None else {}
    trials: List[Trial] = []
    while True:
        step = Book(spec, trials, checks).next()
        if isinstance(step, Stop):
            return answer(spec, trials, checks), trials
        trial = execute(step)
        if trial.proposal != step:
            raise lane.HarnessError("the result is of another proposal")
        trials.append(trial)


# Answer --------------------------------------------------------------------------------

def _describe(book: Book, setup: Setup, cell: Cell) -> Dict[str, Any]:
    """The evidence for one setup at one point, from its fresh starts if it has enough of them."""
    fresh, confirmed = book.fresh(setup, cell), False
    if len(fresh) >= STARTS[0]:
        confirmed = book.passes(setup, cell)
    runs = [trial for trial in (fresh if confirmed else book.at(setup, cell)) if trial.outcome == "ran"]
    rows, share = [row for trial in runs for row in trial.requests], book.spec["target"]["share"]
    by_kind = {}
    for kind in dict.fromkeys(row.kind for row in rows):
        group = [row for row in rows if row.kind == kind]
        by_kind[kind] = {"on_time_share": sum(bool(row.on_time) for row in group) / len(group),
                         "first_answer_ms_at_share": perf.percentile([row.first_answer_ms for row in group], share)}
    free = {card["index"]: min(c["lowest_free_mb"] for trial in runs for c in trial.cards if c["index"] == card["index"]) for card in book.spec["cards"]} if runs else {}
    checked = book.quality.get((setup, *cell))
    return {"setup": asdict(setup), "name": setup.name, "cards": cards_for(book.spec, setup), "context_tokens": cell[0], "sessions": cell[1],
            "state": book.verdict(setup, cell).state, "reason": book.verdict(setup, cell).reason, "confirmed": confirmed, "starts": len(runs),
            "runs": [trial.proposal.number for trial in runs], "by_kind": by_kind,
            "on_time_per_second": median([trial.rate for trial in runs]) if runs else None,
            "unfinished_share": sum(not row.finished for row in rows) / len(rows) if rows else None,
            "lowest_free_mb": [{"card": index, "mb": mb} for index, mb in free.items()], "quality": checked or "not_checked"}


def _grid(book: Book, setup: Setup) -> List[Dict[str, Any]]:
    cells = []
    for context in book.contexts:
        for sessions in book.sessions:
            runs, verdict = book.at(setup, (context, sessions)), book.verdict(setup, (context, sessions))
            reason = verdict.reason if runs else book.skip(setup, (context, sessions)) or verdict.reason
            cells.append({"context_tokens": context, "sessions": sessions, "state": verdict.state, "reason": reason, "starts": len(runs)})
    return cells


def _next_failure(book: Book, setup: Setup, start: Cell, axis: int) -> Dict[str, Any]:
    """The nearest harder point that failed, along sessions (1) or context (0). Nothing in between is guessed."""
    steps = (book.contexts, book.sessions)[axis]
    line = [(step, start[1]) if axis == 0 else (start[0], step) for step in steps if step > start[axis]]
    passed, word = start[axis], ("tokens of context", "sessions")[axis]
    for cell in line:
        if not book.at(setup, cell):
            break
        if book.verdict(setup, cell).failed:
            between = " Nothing between %d and %d was tested." % (passed, cell[axis]) if cell[axis] - passed > 1 else ""
            return {"observed": True, **{key: _describe(book, setup, cell)[key] for key in ("context_tokens", "sessions", "state", "reason", "starts")},
                    "highest_pass": passed, "text": "%d %s failed: %s.%s" % (cell[axis], word, book.verdict(setup, cell).reason, between)}
        if not book.passes(setup, cell):
            break
        passed = cell[axis]
    return {"observed": False, "highest_pass": passed, "text": "No failure was seen above %d %s, so this is not a maximum." % (passed, word)}


def _trade_off(book: Book, best: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    slower = max(((kind, part["first_answer_ms_at_share"]) for kind, part in other["by_kind"].items() if part["first_answer_ms_at_share"] is not None),
                 key=lambda pair: pair[1], default=(None, None))
    return {"cards": [len(best["cards"]), len(other["cards"])], "on_time_per_second": [best["on_time_per_second"], other["on_time_per_second"]],
            "relative_rate": other["on_time_per_second"] / best["on_time_per_second"] if best["on_time_per_second"] else None,
            "slowest_kind": slower[0], "slowest_kind_first_answer_ms": slower[1], "other_model_file": best["setup"]["model"] != other["setup"]["model"]}


def answer(spec: Mapping[str, Any], trials: Sequence[Trial], quality: Optional[Mapping[Tuple[Setup, int, int], str]] = None) -> Dict[str, Any]:
    """What can be said now. Anything not shown by a run stays untested or unresolved."""
    book = Book(spec, trials, quality)
    step = book.next()
    stopped = step.why if isinstance(step, Stop) else "not_finished"
    here = next((cell for cell in book.descent() if book.confirmed(cell)), None)
    at_target = {setup: book.verdict(setup, book.target) for setup in book.tested(book.target)}
    open_ = [setup.name for setup, verdict in at_target.items() if not verdict.failed and setup not in book.confirmed(book.target)]
    untried = [{"name": setup.name, "reason": book.skip(setup, book.target)} for setup in setups(spec) if not book.at(setup, book.target)]
    # A layout that was neither tried nor ruled out leaves the question open. One that cannot be run yet is listed instead.
    waiting = [entry["name"] for entry in untried if entry["reason"] is None]
    if here == book.target:
        state = "met"
    elif open_ or waiting or not at_target or stopped == "not_finished":
        state = "unresolved"
    elif here is None and stopped != "finished":
        state = "unresolved"
    else:
        state = "not_met" if here is None else "met_below_target"
    result: Dict[str, Any] = {
        "answer_version": ANSWER_VERSIONS[spec["evidence"]], "evidence": spec["evidence"], "notice": SIMULATED if spec["evidence"] == "simulated" else None,
        "experimental": True, "publishable": False, "spec_sha256": lane._digest(spec), "state": state, "stopped_by": stopped,
        "stop_detail": step.detail if isinstance(step, Stop) else None,
        "asked": {"context_tokens": book.target[0], "sessions": book.target[1], "longest_request_tokens": spec["requests"]["longest_tokens"],
                  "reply_tokens": spec["requests"]["reply_tokens"], **spec["target"], "reserve_mb_per_card": spec["reserve_mb_per_card"], "objective": spec["objective"]},
        "recommended": None, "close_second": None, "unconfirmed_but_faster": [], "cheapest_alternative": None, "next_failure": None,
        "best_unconfirmed": None, "at_target": [{"name": setup.name, "state": verdict.state, "reason": verdict.reason, "starts": len(book.at(setup, book.target))} for setup, verdict in at_target.items()],
        "not_tested": untried, "grid": [], "notes": [],
        "budget": {"gpu_hours": spec["budget"]["gpu_hours"], "used_gpu_hours": book.used / 3600, "runs": len(trials)}}
    notes = result["notes"]
    if here:
        ranked = book.confirmed(here)
        best = _describe(book, ranked[0], here)
        result.update(recommended=best, grid=_grid(book, ranked[0]),
                      next_failure={"sessions": _next_failure(book, ranked[0], here, 1), "context": _next_failure(book, ranked[0], here, 0)})
        result["close_second"] = next((setup.name for setup in ranked[1:] if book.alike(ranked[0], setup, here)), None)
        result["unconfirmed_but_faster"] = [setup.name for setup in book.order(book.tested(here), here) if setup not in ranked
                                            and not book.verdict(setup, here).failed and book.rate(setup, here) > best["on_time_per_second"]]
        others = ranked[1:] or [setup for setup in book.order(book.tested(here), here) if setup != ranked[0] and book.passes(setup, here)]
        if others:
            other = _describe(book, min(others, key=lambda setup: (book.size(setup), others.index(setup))), here)
            result["cheapest_alternative"] = {**other, "trade_off": _trade_off(book, best, other)}
        if best["quality"] != "no_loss":
            notes.append("Quality at this load was %s." % ("not checked" if best["quality"] == "not_checked" else "checked, and the result is unresolved")
                         + (" A reduced cache can change answers." if ranked[0].cache == "reduced" else ""))
        notes.append("No start failed in %d. That cannot rule out a server that fails now and then." % len([trial for trial in book.at(ranked[0], here) if trial.outcome == "ran"]))
        mine = [trial.outcome == "server_died" for trial in trials if trial.proposal.setup == ranked[0]]
        if any(mine):
            notes.append("Its server died in %d of %d runs, all at other loads. It may be unstable." % (sum(mine), len(mine)))
        if best["unfinished_share"]:
            notes.append("%.0f%% of the replies did not end by themselves. Most hit the reply limit." % (100 * best["unfinished_share"]))
        if here != book.target:
            notes.append("This is not the load you asked for. At %d sessions and %d tokens %s."
                         % (book.target[1], book.target[0], "no tested setup met the target" if state == "met_below_target" else "the question is still open"))
    else:
        close = book.order([setup for setup in book.tested(book.target) if not book.verdict(setup, book.target).failed], book.target)
        if close:
            result.update(best_unconfirmed=_describe(book, close[0], book.target), grid=_grid(book, close[0]))
    if len(spec["models"]) > 1:
        notes.append("Different model files were compared by speed only. A smaller file may answer worse.")
    if stopped == "budget_spent":
        notes.append("The search stopped because the next run might not fit in the budget.")
    if WORKLOADS[spec["workload"]][1] is not None:
        notes.append("Requests had up to about %d tokens, whatever the window. A larger window shows what fits in memory, not how longer documents perform." % WORKLOADS[spec["workload"]][1])
    return result


def render(found: Mapping[str, Any]) -> str:
    """The answer for a reader. Everything in it is also in the JSON."""
    asked, lines = found["asked"], []
    if found["notice"]:
        lines.append(found["notice"])
    lines.append("Asked: %d sessions, requests up to %d tokens, %.0f%% of answers begin within %d ms." % (
        asked["sessions"], asked["longest_request_tokens"], 100 * asked["share"], asked["first_answer_ms"]))

    def evidence(part: Mapping[str, Any]) -> str:
        return "%s, %d sessions at %d tokens, %.2f on-time replies per second, %d %s" % (
            part["name"], part["sessions"], part["context_tokens"], part["on_time_per_second"] or 0, part["starts"], "start" if part["starts"] == 1 else "starts")
    best, other, close = found["recommended"], found["cheapest_alternative"], found["best_unconfirmed"]
    lines.append({"met": "Answer: the target is met.", "met_below_target": "Answer: no tested setup met the target. This is the closest that works.",
                  "not_met": "Answer: no tested setup met the target.", "unresolved": "Answer: unresolved."}[found["state"]])
    if best:
        lines.append("Best of the confirmed setups: " + evidence(best))
        lines += ["  %s: %.1f%% on time" % (kind.replace("_", "-"), 100 * part["on_time_share"]) for kind, part in best["by_kind"].items()]
        lines += ["  Looked faster, but was not confirmed: %s" % name for name in found["unconfirmed_but_faster"]]
        if found["close_second"]:
            lines.append("  Not clearly faster than %s." % found["close_second"])
        lines += ["  " + found["next_failure"][axis]["text"] for axis in ("sessions", "context")]
    if other:
        lines.append("Cheapest alternative: %s%s" % (evidence(other), "" if other["confirmed"] else ", not confirmed"))
        if other["trade_off"]["relative_rate"] is not None:
            lines.append("  %.0f%% of the rate, on %d instead of %d cards" % (100 * other["trade_off"]["relative_rate"], *reversed(other["trade_off"]["cards"])))
    if close:
        lines.append("Closest so far, not proven: %s (%s)" % (evidence(close), close["reason"]))
    lines += ["At the target: %s: %s (%s)" % (row["name"], row["state"].replace("_", " "), row["reason"]) for row in found["at_target"]]
    lines += ["Not tested: %s: %s" % (row["name"], row["reason"] or "the search did not get to it") for row in found["not_tested"]]
    if found["grid"]:
        sessions = list(dict.fromkeys(cell["sessions"] for cell in found["grid"]))
        lines.append("Grid for %s" % (best or close)["name"])
        lines.append("%8s" % "context" + "".join("%16s" % ("%d session%s" % (n, "" if n == 1 else "s")) for n in sessions))
        for context in dict.fromkeys(cell["context_tokens"] for cell in found["grid"]):
            row = [cell["state"].replace("_", " ") for cell in found["grid"] if cell["context_tokens"] == context]
            lines.append("%8d" % context + "".join("%16s" % state for state in row))
    lines += ["Note: " + note for note in found["notes"]]
    lines.append("Used %.2f of %.2f GPU-hours in %d runs. Stopped: %s%s." % (found["budget"]["used_gpu_hours"], found["budget"]["gpu_hours"], found["budget"]["runs"],
                                                                         found["stopped_by"].replace("_", " "), " (%s)" % found["stop_detail"] if found["stop_detail"] else ""))
    return "\n".join(lines)


# Files ---------------------------------------------------------------------------------

def _setup(value: Any) -> Setup:
    fields = lane._exact(value, "setup", {"model": str, "engine": str, "layout": str, "cache": str, "batch": str})
    for name, allowed in (("engine", tuple(ENGINES)), ("layout", LAYOUTS), ("cache", CACHES), ("batch", BATCHES)):
        _choice(fields[name], allowed, "setup.%s" % name)
    return Setup(**fields)


def read_runs(spec: Mapping[str, Any], runs: Path) -> Tuple[List[Trial], Optional[Proposal]]:
    """Every planned run in order, and the last one if it has no result yet. None can be left out."""
    names = sorted(path.name for path in runs.iterdir() if path.is_dir()) if runs.is_dir() else []
    if names != ["%03d" % number for number in range(1, len(names) + 1)]:
        raise lane.HarnessError("the runs folder must hold 001, 002 and so on without gaps: a result cannot be left out")
    trials: List[Trial] = []
    protocol = None
    for number, name in enumerate(names, start=1):
        folder = runs / name
        saved = lane._exact(lane._load(folder / "proposal.json"), "proposal", {"proposal_version": str, "evidence": str, "spec_sha256": str, "proposal": dict})
        if (saved["proposal_version"], saved["evidence"], saved["spec_sha256"]) != (PROPOSAL_VERSION, spec["evidence"], lane._digest(spec)):
            raise lane.HarnessError("run %s was planned for another specification" % name)
        fields = lane._exact(saved["proposal"], "proposal", {"number": int, "purpose": str, "setup": dict, "context_tokens": int, "sessions": int})
        proposal = Proposal(**{**fields, "setup": _setup(fields["setup"])})
        if proposal.number != number:
            raise lane.HarnessError("run %s holds the proposal of another run" % name)
        report, log, memory = folder / "speed" / "report.json", folder / "speed" / "private" / "server.log", folder / "cards.json"
        said = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        if report.is_file():
            cards = None
            if memory.is_file():
                record = lane._exact(lane._load(memory), "cards", {"cards_version": str, "source": str, "cards": list})
                if (record["cards_version"], record["source"]) != (CARDS_VERSION, "nvidia-smi"):
                    raise lane.HarnessError("cards.json must come from nvidia-smi")
                cards = record["cards"]
            found = lane._load(report)
            trials.append(trial_from_report(spec, proposal, found, cards, said))
            same = (found["workload_sha256"], found["client"], found["runner"])
            if protocol not in (None, same):
                raise lane.HarnessError("run %s was made with another version of the test, so it cannot be compared" % name)
            protocol = same
        elif log.is_file():
            trials.append(trial_without_report(spec, proposal, said))
        elif number == len(names):
            return trials, proposal
        else:
            raise lane.HarnessError("run %s has no result" % name)
    return trials, None


def _command_line(environment: Mapping[str, str], request: Path, output: str) -> str:
    """With the cards named in front, so that copying the line is enough."""
    chosen = ["%s=%s" % pair for pair in sorted(environment.items())]
    return shlex.join(["env", *chosen, "infergrade", "endpoint-performance", "--request-file", str(request), "--output", output])


def add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="tuner_action", required=True)
    for name, text in (("plan", "Write the next run to do."), ("report", "Say what the runs so far show.")):
        action = actions.add_parser(name, help=text)
        action.add_argument("--spec", required=True)
        action.add_argument("--runs", required=True, help="Folder with one numbered subfolder per run.")
        action.add_argument("--quality", help="Optional quality checks at the tested loads.")
        if name == "report":
            action.add_argument("--json", action="store_true")


def command(args: argparse.Namespace) -> int:
    try:
        spec, runs = validate_spec(lane._load(Path(args.spec))), Path(args.runs)
        if spec["evidence"] != "measured":
            raise lane.HarnessError("this command works on measured runs only")
        quality = validate_quality(spec, lane._load(Path(args.quality))) if args.quality else {}
        trials, waiting = read_runs(spec, runs)
        if args.tuner_action == "report":
            found = answer(spec, trials, quality)
            print(json.dumps(found, indent=2) if args.json else render(found))
            if found["recommended"] and not args.json:
                number = found["recommended"]["runs"][0]
                again = next(trial.proposal for trial in trials if trial.proposal.number == number)
                print("Repeat it with: " + _command_line(performance_request(spec, again)[1], runs / ("%03d" % number) / "request.json", "NEW_FOLDER"))
            return 0 if found["state"] != "unresolved" else 3
        step = waiting or Book(spec, trials, quality).next()
        if isinstance(step, Stop):
            print(json.dumps({"next": None, "stopped_by": step.why, "detail": step.detail}, indent=2))
            return 0
        folder = runs / ("%03d" % step.number)
        request, environment = performance_request(spec, step)
        folder.mkdir(parents=True, exist_ok=True)
        write_json_atomic(str(folder / "request.json"), request)
        write_json_atomic(str(folder / "proposal.json"), {"proposal_version": PROPOSAL_VERSION, "evidence": spec["evidence"], "spec_sha256": lane._digest(spec), "proposal": asdict(step)})
        print(json.dumps({"next": asdict(step), "name": step.setup.name, "command": _command_line(environment, folder / "request.json", str(folder / "speed")),
                          "also_needed": str(folder / "cards.json")}, indent=2))
        return 0
    except (lane.HarnessError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        print("error: a file has an unexpected shape (%s)" % type(error).__name__, file=sys.stderr)
    return 2
