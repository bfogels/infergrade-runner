"""Experimental: which tested setup serves this traffic within the latency target?

Plans the next `endpoint-performance` run from the results so far, then turns them into an
answer. It never starts an engine. The plan depends only on the specification and the
results, so it can stop and continue at any point.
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from infergrade import card_readings
from infergrade import endpoint_compare
from infergrade import endpoint_performance as perf
from infergrade import measurement_provenance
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
OBJECTIVES_MISSING = ("fastest_first_answer", "most_sessions")  # asked for in the design, not built
# The workloads by window: the lane's name, the longest request in tokens, and all tokens of 90 requests. None: for every window.
# Contracts grow with the window, so each window has its own. Counted with o200k_base; other tokenizers differ by some percent.
SIMULATED_WORKLOAD = "simulated-documents"
CONTRACTS = "contract-chat"
WORKLOADS: Dict[str, Dict[Optional[int], Tuple[str, int, int]]] = {
    perf.DOCUMENTS: {None: (perf.DOCUMENTS, 2700, 90 * 2700)},
    CONTRACTS: {4096: ("contract-chat-30-4k-v2", 2995, 222339), 8192: ("contract-chat-30-8k-v1", 6593, 517227),
                16384: ("contract-chat-30-16k-v1", 13967, 1120294), 32768: ("contract-chat-30-32k-v1", 29034, 2200359)},
    SIMULATED_WORKLOAD: {}}
READING = 1500  # prompt tokens per second, for time limits only: half of what the lane's docs expect, so that a slow server is measured and not cut off

STATES = ("meets_target", "too_slow", "memory_limit", "quality_loss", "unresolved", "untested")
OUTCOMES = ("ran", "out_of_memory", "server_died", "did_not_start", "unusable")
FAILED_STARTS = {"did_not_start": "never came up", "server_died": "died under load"}
QUALITY = ("no_loss", "loss", "unresolved")
# An honest run keeps all sessions busy except while the last conversations drain: four sessions average about 3.75 open
# requests (94%) when 30 conversations of similar length share them, and fewer only when one conversation runs much longer
# than the rest. Below 75% the run was not the planned load.
BUSY = 0.75
REQUESTS = 90  # per run: 30 conversations of 3 questions, repeated without a pause in a long run

# The decision rules. docs/endpoint_tuner.md explains them and reports how often they are wrong.
PASS_RISK = 0.10  # accept only if a setup exactly at the limit would do this well at most this often
SLOW_RISK = 0.01  # reject only if a setup exactly at the limit would do this badly at most this often
CLEAR_ROOM = 0.8  # one run is enough only if the time at the required share is within 80% of the target
CLEARLY_LATE = 1.5  # and one run can reject only on answers more than 50% late, because starts differ
SEARCH_RUNS = 3  # runs of one point while searching, before it is left unresolved
STARTS = (3, 5)  # fresh server starts for a finalist: at least, at most
# The long run: one server start, the target load without a pause, and its last part judged by itself.
LONG_MINUTES = (10, 20, 120)  # least, default, most
END_ROUNDS = 3  # of 90 requests at the end, as many as three starts give
START_RISK = 0.05  # for how often a server could fail although its starts looked clean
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
    purpose: str  # layout, repeat, diagnose, tune, confirm, long or boundary
    setup: Setup
    context_tokens: int
    sessions: int
    rounds: int = 1  # of the 90 requests, one after the other on one server start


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
    span: Optional[Tuple[int, int]] = None  # when its first request began and its last one ended, by the machine's clock
    loaded_seconds: Optional[float] = None  # time with requests open, from their own clocks; idle client time and drain do not count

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
    budget = {"long_run_minutes": LONG_MINUTES[1], **lane._exact(spec["budget"], "budget", {"gpu_hours": float, "trial_seconds": int}, {"long_run_minutes": int})}
    if min(asked["longest_tokens"], asked["reply_tokens"], target["first_answer_ms"]) < 1 or not 1 <= spec["sessions"] <= SESSIONS[-1]:
        raise lane.HarnessError("requests and target.first_answer_ms must be above 0, and sessions from 1 to %d" % SESSIONS[-1])
    if not 0.5 <= target["share"] <= 0.98:  # five starts of 30 questions of each kind cannot confirm more
        raise lane.HarnessError("target.share must be from 0.5 to 0.98")
    if not budget["gpu_hours"] > 0 or not 60 <= budget["trial_seconds"] <= 7200:
        raise lane.HarnessError("budget.gpu_hours must be above 0, and budget.trial_seconds from 60 to 7200")
    if not LONG_MINUTES[0] <= budget["long_run_minutes"] <= LONG_MINUTES[2]:
        raise lane.HarnessError("budget.long_run_minutes must be from %d to %d: anything shorter says little about a warm card" % (LONG_MINUTES[0], LONG_MINUTES[2]))
    checked = {**spec, "cards": cards, "engines": engines, "models": models, "options": options, "requests": asked, "target": target, "budget": budget}
    target_cell(checked)
    if not setups(checked):
        raise lane.HarnessError("no setup is possible: each engine needs a model file in its own format, and two cards for two copies or a split")
    return checked


def _choice(value: Any, allowed: Sequence[str], where: str) -> None:
    if value not in allowed:
        raise lane.HarnessError("%s must be one of: %s" % (where, ", ".join(allowed)))


def sent_at(spec: Mapping[str, Any], context: int) -> Tuple[str, int, int]:
    """The lane's workload for a window, its longest request and the tokens of 90 requests."""
    choices = WORKLOADS[spec["workload"]]
    return choices.get(context) or choices.get(None) or (spec["workload"], context - spec["requests"]["reply_tokens"], 0)


def room(spec: Mapping[str, Any], context: int) -> int:
    """The smallest window the lane accepts for this workload and reply."""
    return perf.CHATS.get(sent_at(spec, context)[0], 0) + spec["requests"]["reply_tokens"]


def target_cell(spec: Mapping[str, Any]) -> Cell:
    """The smallest window that holds the longest request and its reply, and at which the workload sends requests that long."""
    asked = spec["requests"]
    for context in CONTEXTS:
        if context >= max(room(spec, context), asked["longest_tokens"] + asked["reply_tokens"]) and sent_at(spec, context)[1] >= asked["longest_tokens"]:
            return context, spec["sessions"]
    if all(context < room(spec, context) for context in CONTEXTS):
        raise lane.HarnessError("a reply of %d tokens is too long for %s: its requests fill each window up to the last %d" % (
            asked["reply_tokens"], spec["workload"], max(context + asked["reply_tokens"] - room(spec, context) for context in CONTEXTS)))
    raise lane.HarnessError("%s sends at most about %d tokens, in windows up to %d, so it cannot show how a server handles requests of %d with a reply of %d" % (
        spec["workload"], max(sent_at(spec, context)[1] for context in CONTEXTS), CONTEXTS[-1], asked["longest_tokens"], asked["reply_tokens"]))


def request_tokens(spec: Mapping[str, Any], context: int) -> int:
    """How long the longest request must be for a pass at this window to mean anything."""
    if spec["workload"] == SIMULATED_WORKLOAD:
        return sent_at(spec, context)[1]
    if spec["workload"] == CONTRACTS and context != target_cell(spec)[0]:
        return context // 2 + 1  # one that a smaller window could hold says nothing about this one
    return spec["requests"]["longest_tokens"]


def reading_seconds(spec: Mapping[str, Any], context: int) -> float:
    return sent_at(spec, context)[2] / READING


def run_limit(spec: Mapping[str, Any], cell: Cell) -> int:
    """Seconds one run may take: time to read the documents, and `trial_seconds` for the rest. Fewer people at once need longer for the same questions."""
    return math.ceil(reading_seconds(spec, cell[0]) + spec["budget"]["trial_seconds"] * max(1.0, spec["sessions"] / cell[1]))


def long_limit(spec: Mapping[str, Any], context: int) -> int:
    """Seconds the long run may take in all: twice its length, for loading and for a server that slows down, and enough for the fewest rounds."""
    return math.ceil(max(120 * spec["budget"]["long_run_minutes"], spec["budget"]["trial_seconds"] + (END_ROUNDS + 1) * reading_seconds(spec, context)))


def limit_of(spec: Mapping[str, Any], step: Proposal) -> int:
    return long_limit(spec, step.context_tokens) if step.purpose == "long" else run_limit(spec, (step.context_tokens, step.sessions))


def long_refusal(spec: Mapping[str, Any]) -> Optional[str]:
    """Why there can be no long run. A restart would cool the cards, so several short runs do not add up to one."""
    cost = long_limit(spec, target_cell(spec)[0]) * len(spec["cards"]) / 3600
    return "it could take %.1f GPU-hours, more than half of the budget" % cost if spec["budget"]["gpu_hours"] < 2 * cost else None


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
    return "%s needs a window of at least %d tokens" % (sent_at(spec, context)[0], room(spec, context)) if context < room(spec, context) else None


def performance_request(spec: Mapping[str, Any], proposal: Proposal) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """The endpoint-performance request for one proposal, and the environment that picks the cards."""
    if spec["evidence"] != "measured":
        raise lane.HarnessError("a simulated plan has no real request")
    refused = lane_refusal(spec, proposal.setup, proposal.context_tokens, proposal.sessions)
    if refused:
        raise lane.HarnessError("not possible yet: %s" % refused)
    model = next(model for model in spec["models"] if model["label"] == proposal.setup.model)
    limit = limit_of(spec, proposal)
    request = {"request_version": perf.REQUEST_VERSION, "workload": sent_at(spec, proposal.context_tokens)[0], "model": {key: model[key] for key in ("label", "path", "sha256")},
               "server": {"mode": "managed", **spec["engines"]["llama_cpp"], "context_tokens": proposal.context_tokens, "gpu_layers": 999},
               "load": {"concurrency": [proposal.sessions], "requests_per_level": REQUESTS * proposal.rounds},
               "reply": {"max_tokens": spec["requests"]["reply_tokens"], "thinking": spec["requests"]["thinking"]},
               "first_answer_target_ms": spec["target"]["first_answer_ms"],
               "limits": {"wall_seconds": limit, "request_timeout_seconds": min(300, limit)}}
    visible = ",".join(map(str, cards_for(spec, proposal.setup)))
    return perf.validate_request(request), {"CUDA_VISIBLE_DEVICES": visible, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


# Results -------------------------------------------------------------------------------

_NO_MEMORY = re.compile(r"out of memory|failed to allocate|unable to allocate", re.IGNORECASE)
TIME_LIMIT = "the run hit its time limit before every request was answered"
DECLARED = ("model_name_sha256", "engine", "hardware")  # fields of the request block that are known and change nothing here
MOST_GAP_SECONDS = 10.0  # between two readings of a card; a longer one may hide the peak


def make_trial(spec: Mapping[str, Any], proposal: Proposal, *, evidence: str, outcome: str, gpu_seconds: float, requests: Sequence[Request] = (),
               seconds: Optional[float] = None, longest_request_tokens: Optional[int] = None, unexpected_reuse: Optional[int] = None, sessions_busy: Optional[int] = None,
               cards: Optional[Sequence[Mapping[str, Any]]] = None, reason: Optional[str] = None, cannot_pass: Optional[str] = None,
               source_sha256: Optional[str] = None, span: Optional[Tuple[int, int]] = None, loaded_seconds: Optional[float] = None) -> Trial:
    """Check one run's evidence. Simulated and real runs go through the same checks."""
    _choice(outcome, OUTCOMES, "outcome")
    if evidence != spec["evidence"]:
        raise lane.HarnessError("refused: %s results cannot join a %s search" % (evidence, spec["evidence"]))
    if not gpu_seconds >= 0 or not math.isfinite(gpu_seconds):
        raise lane.HarnessError("a run must say how many GPU seconds it took")
    if outcome == "ran":
        reason = reason or _placement_problem(spec, proposal.setup, cards)
        if len(requests) != REQUESTS * proposal.rounds or not seconds:
            reason = reason or "not every scheduled request is accounted for"
        outcome = "unusable" if reason else outcome
        wanted = request_tokens(spec, proposal.context_tokens)
        if cannot_pass:
            pass
        elif longest_request_tokens is None or longest_request_tokens < wanted:
            cannot_pass = "the longest request had %s tokens, not %d" % (longest_request_tokens or "an unknown number of", wanted)
        elif sessions_busy is None or sessions_busy < proposal.sessions:
            cannot_pass = "only %s of the planned %s kept busy" % ("an unknown number" if sessions_busy is None else sessions_busy, _count(proposal.sessions, "session") + (" was" if proposal.sessions == 1 else " were"))
        elif unexpected_reuse is None:
            cannot_pass = "the server did not say what it reused, so the first answers may be too fast"
        elif unexpected_reuse:
            cannot_pass = "the server reused text in %d requests that should have been new" % unexpected_reuse
    return Trial(evidence, lane._digest(spec), proposal, outcome, float(gpu_seconds), tuple(requests), seconds, tuple(cards or ()),
                 reason, cannot_pass, source_sha256, span, loaded_seconds)


def _placement_problem(spec: Mapping[str, Any], setup: Setup, cards: Optional[Sequence[Mapping[str, Any]]]) -> Optional[str]:
    """Without per-card memory nothing shows that the cards in question did the work, or what was left free."""
    if not cards:
        return "no memory record for the cards"
    fields = {"index": int, "name": str, "memory_total_mb": int, "lowest_free_mb": int, "added_mb": int}
    activity = {"shared_activity": bool, "activity_not_ours_because": list, "temperatures_c": list}
    found = {card["index"]: card for card in (lane._exact(card, "cards", fields, activity) for card in cards)}
    if {(i, card["name"], card["memory_total_mb"]) for i, card in found.items()} != {(c["index"], c["name"], c["memory_total_mb"]) for c in spec["cards"]}:
        raise lane.HarnessError("the run was made on other cards than the specification names")
    size = next(model["size_bytes"] for model in spec["models"] if model["label"] == setup.model) / _MIB
    used = cards_for(spec, setup)
    least = 0.5 * size / (len(used) if setup.layout == "split" else 1)  # half of an even share; a split need not be even
    if any((card["added_mb"] >= least) != (index in used) for index, card in found.items()):
        return "the model was not on the cards this setup uses"
    return None


def cards_in_report(report: Mapping[str, Any], last_part_ns: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
    """The memory record from the report's own card readings. None if any of it would be a guess.

    Also each card's temperature in the first minute, when the last part began and in the last minute, and whether another program computed on it.
    """
    section = report["card_readings"]
    problem = card_readings.section_problem(section)
    if problem:
        raise lane.HarnessError("the report cannot be used: %s" % problem)

    def temperatures(card: Mapping[str, Any]) -> List[Optional[float]]:
        minutes = card["by_minute"]
        before = [minute for minute in minutes if last_part_ns and minute["started_ns"] <= last_part_ns]
        return [minute["temperature_c"] for minute in (minutes[0], (before or minutes)[-1], minutes[-1])] if minutes else []
    cards = section["cards"] if section["source"] == "nvidia-smi" and section["state"] == "measured" else []
    if not cards or not all(card["memory_attributable"] and None not in (card["ours_peak_mib"], card["lowest_free_mib"], card["used_after_load_mib"], card["used_after_stop_mib"])
                            and card["largest_gap_seconds"] <= MOST_GAP_SECONDS for card in cards):
        return None
    return [{"index": card["card"], "name": card["name"], "memory_total_mb": card["memory_total_mib"], "lowest_free_mb": card["lowest_free_mib"],
             "added_mb": card["ours_peak_mib"], "shared_activity": not card["activity_attributable"],
             "activity_not_ours_because": card["not_attributable_because"], "temperatures_c": temperatures(card)} for card in cards]


def _check_machine(spec: Mapping[str, Any], report: Mapping[str, Any], visible: str) -> None:
    """A Mac has none of these cards, whatever a file beside its report says."""
    hardware = report.get("hardware") or {}
    systems = {report["machine_before"]["system"], report["machine_after"]["system"], hardware.get("system", report["machine_before"]["system"])}
    if not systems <= {"Linux", "Windows"}:
        raise lane.HarnessError("the report comes from a %s machine, which cannot have these cards" % "/".join(sorted(map(str, systems))))
    if hardware:
        names = [line.split(",")[0].strip() for line in hardware["gpus"]]
        if sorted(names) != sorted(card["name"] for card in spec["cards"]) or hardware["visible_gpus"] != visible:
            raise lane.HarnessError("the run was made on other cards than the specification names, or could use others than planned")


def _check_request(expected: Mapping[str, Any], seen: Mapping[str, Any], sessions: int) -> None:
    """Every setting must be the planned one. A setting this module does not know could change the result, so it is refused too."""
    wanted = {**{key: expected[key] for key in ("workload", "load", "reply", "limits", "first_answer_target_ms")}, "body": perf.request_body(expected),
              "model": {key: value for key, value in expected["model"].items() if key != "path"},
              "server": {key: value for key, value in expected["server"].items() if key != "binary"}, "slots": sessions}
    different = sorted([key for key, value in wanted.items() if seen.get(key) != value] + list(set(seen) - set(wanted) - set(DECLARED)))
    if different:
        raise lane.HarnessError("the report is of another run: %s differ" % ", ".join(different))


# These checks belong in a shared module that the integration engineer is writing for every reader of speed reports.
# Until it exists they live here, and reuse the comparison's rules where it has them.
OVERRUN_SECONDS = 300  # past the time limit, while the client and server are shut down
_COUNTS = ("slots", "context_tokens_per_slot", "gpu_layers_offloaded", "gpu_layers_total")


def _answered(row: Mapping[str, Any], most_tokens: int) -> bool:
    """What `endpoint_performance.account` requires of an answered request: a normal ending, no more tokens than allowed,
    no early cut-off, and a first answer inside its own time. Thinking counts towards the reply's tokens."""
    tokens, first, began, ended = row.get("tokens"), row.get("first_answer_ms"), row.get("started_ns"), row.get("ended_ns")
    if row.get("finish_reason") not in ("stop", "length") or row.get("cut_off_early"):
        return False
    if any(row.get(name) is not None and (type(row[name]) is not int or row[name] < 0) for name in ("tokens", "thinking_tokens", "prompt_tokens", "reused_prompt_tokens")):
        return False
    if (row.get("thinking_tokens") or 0) > (tokens or 0) and row.get("thinking_tokens") or tokens == 0:  # an answer has at least one token
        return False
    if (tokens or 0) > most_tokens or row["finish_reason"] == "length" and (tokens or 0) < most_tokens:
        return False
    if type(first) not in (int, float) or first < 0 or type(began) is not int or type(ended) is not int:
        return False
    took = (ended - began) / 1e6 + perf.CLOCK_TOLERANCE_MS
    # The client's own clock readings are optional, but where recorded they lie inside the request, in order.
    times = [row.get(name) for name in ("first_token_ms", "first_answer_ms", "total_ms")]
    if any(time is not None and (type(time) not in (int, float) or not 0 <= time <= took) for time in times):
        return False
    first_token, total = times[0], times[2]
    return first_token is None or first_token <= first + perf.CLOCK_TOLERANCE_MS and (total is None or first_token <= total + perf.CLOCK_TOLERANCE_MS)


_FLAGS = ("separate_thinking", "inline_thinking", "cut_off_early", "context_too_small")
_COUNTS_PER_REQUEST = ("tokens", "thinking_tokens", "prompt_tokens", "reused_prompt_tokens")


def _well_typed(row: Mapping[str, Any]) -> bool:
    """The fields this module reads have the types the lane writes, and a reuse count fits in its prompt."""
    if row.get("outcome") not in perf.OUTCOMES or any(row.get(name) is not None and type(row[name]) is not bool for name in _FLAGS):
        return False
    if any(row.get(name) is not None and (type(row[name]) is not int or row[name] < 0) for name in _COUNTS_PER_REQUEST):
        return False
    if row.get("finish_reason") is not None and type(row["finish_reason"]) is not str:
        return False
    return row.get("reused_prompt_tokens") is None or row.get("prompt_tokens") is None or row["reused_prompt_tokens"] <= row["prompt_tokens"]


def _in_turn(rows: Sequence[Mapping[str, Any]]) -> bool:
    """In a conversation each question waits for the last answer: request n is conversation n // 3, question n % 3."""
    for before, after in zip(rows, rows[1:]):
        if after["request"] % 3 and type(before.get("ended_ns")) is int and type(after.get("started_ns")) is int and after["started_ns"] < before["ended_ns"]:
            return False
    return True


def check_report(report: Mapping[str, Any]) -> None:
    """A report, finished or not, must be a measurement whose fields agree with what was asked and with each other,
    and whose figures follow from its requests by the lane's own functions."""
    if report.get("publishable", False) is not False or measurement_provenance.nonmeasurement(report):
        raise lane.HarnessError("a report is not a measurement")
    try:
        asked, levels, seen = report["request"], report["levels"], report.get("reported_server") or {}
        if not report.get("hardware") or "stopped_by" not in report or (report["state"] == "complete") != (report["stopped_by"] is None) \
                or report.get("server_failure") and report["stopped_by"] != "server_exited" \
                or report["stopped_by"] is None and report.get("client_errors") is not None:  # the lane names client errors only for a run that stopped
            raise lane.HarnessError("a report contradicts itself about how the run ended")
        if report["model_label"] != asked["model"]["label"]:
            raise lane.HarnessError("a report names another model than its request")
        wall = report["wall_seconds"]
        if type(wall) not in (int, float) or not 0 <= wall <= asked["limits"]["wall_seconds"] + OVERRUN_SECONDS:
            raise lane.HarnessError("a run took longer than its time limit allows")
        if any(seen.get(name) is not None and (type(seen[name]) is not int or seen[name] < 0) for name in _COUNTS):
            raise lane.HarnessError("a report's server figures are not counts")
        # The lane refuses to start the load when these differ (`setting_problem`), so a report that has both cannot be from it.
        if any(seen.get(name) is not None and seen[name] != wanted for name, wanted in (("context_tokens_per_slot", asked["server"]["context_tokens"]), ("slots", asked["slots"]))):
            raise lane.HarnessError("the server reported another context size or number of slots than the run asked for")
        for level in levels:
            rows, target, thinking = level["requests"], asked["first_answer_target_ms"], asked["reply"]["thinking"]
            again = perf.summarize(rows, target, thinking, level["summary"]["seconds_to_drain"] or 0.0)
            shortened = perf.shortened_prompts(rows, asked["workload"])
            # Compared as JSON, so that false is not 0 and 4.0 is not 4.
            if type(level["concurrency"]) is not int or level["concurrency"] not in asked["load"]["concurrency"] or len(rows) != asked["load"]["requests_per_level"] \
                    or lane._digest([again, perf.by_kind(rows, target, thinking), perf.by_round(rows, target, thinking), level.get("shortened_prompts", shortened)]) \
                    != lane._digest([level["summary"], level["by_kind"], level.get("by_round"), shortened]) \
                    or not endpoint_compare._consistent(rows, level, asked["workload"] in perf.CHATS) \
                    or any(row.get("cut_off_early") for row in rows if row["outcome"] != "failed") \
                    or perf.peak_in_flight(rows) > level["concurrency"] \
                    or any(type(row.get("started_ns")) is int and type(row.get("ended_ns")) is int and row["ended_ns"] < row["started_ns"] for row in rows) \
                    or not all(_answered(row, asked["reply"]["max_tokens"]) for row in rows if row["outcome"] == "answered") \
                    or not all(map(_well_typed, rows)) \
                    or asked["workload"] in perf.CHATS and not _in_turn(rows):
                raise lane.HarnessError("a run's figures do not follow from its requests")
        problem = card_readings.section_problem(report["card_readings"]) if "card_readings" in report else None
        if problem:
            raise lane.HarnessError(problem)
    except (KeyError, TypeError, AttributeError, ValueError):
        raise lane.HarnessError("a report has an unexpected shape") from None


def observed_sha256(report: Mapping[str, Any]) -> str:
    """The requests are what was observed. The same requests under other notes are one run (the comparison's copy rule)."""
    return lane._digest([level["requests"] for level in report["levels"]])


# Within one client run a session asks its next question milliseconds after the last answer, so the cards never rest.
# Ten seconds allows a slow client, and is far too short for a warm card to cool noticeably.
MOST_PAUSE_SECONDS = 10.0


def under_load(rows: Sequence[Mapping[str, Any]]) -> Tuple[float, float]:
    """Seconds with at least one request open, from the requests' own clocks, and the longest time with none open."""
    spans = sorted((row["started_ns"], row["ended_ns"]) for row in rows if type(row.get("started_ns")) is int and type(row.get("ended_ns")) is int)
    loaded, pause, until = 0, 0, None
    for start, end in spans:
        if until is not None and start > until:
            pause = max(pause, start - until)
        begin = start if until is None else max(start, until)
        loaded += max(0, end - begin)
        until = end if until is None else max(until, end)
    return loaded / 1e9, pause / 1e9


def sessions_kept_busy(rows: Sequence[Mapping[str, Any]]) -> int:
    """How many sessions were kept busy, in the weakest 90 requests: the most for which the time-weighted number of open
    requests reached BUSY of it. A short overlap does not count if the rest was asked fewer at a time."""
    weakest = []
    for start in range(0, len(rows), REQUESTS):
        part = [row for row in rows[start:start + REQUESTS] if row.get("started_ns") and row.get("ended_ns")]
        peak, took = perf.peak_in_flight(part), max((row["ended_ns"] for row in part), default=0) - min((row["started_ns"] for row in part), default=0)
        average = sum(row["ended_ns"] - row["started_ns"] for row in part) / took if took else 0.0
        weakest.append(min(peak, math.floor(average / BUSY + 1e-9)))
    whole = [row for row in rows if row.get("started_ns") and row.get("ended_ns")]
    took = max((row["ended_ns"] for row in whole), default=0) - min((row["started_ns"] for row in whole), default=0)
    if took:  # over the whole run as well, so that rounds cannot be spread out with idle time between them
        weakest.append(math.floor(sum(row["ended_ns"] - row["started_ns"] for row in whole) / took / BUSY + 1e-9))
    return min(weakest, default=0)


def trial_from_report(spec: Mapping[str, Any], proposal: Proposal, report: Any, cards: Optional[Sequence[Mapping[str, Any]]] = None, server_log: str = "") -> Trial:
    """One real endpoint-performance report. Refuses a report of anything but exactly this proposal.

    Card readings in the report itself come first. `cards` is for reports without them.
    """
    expected, environment = performance_request(spec, proposal)
    if not isinstance(report, dict) or report.get("report_version") != perf.REPORT_VERSION or report.get("evidence_tier") != "managed_local_run" \
            or report.get("engine", "llama.cpp") != "llama.cpp":
        raise lane.HarnessError("this is not a report of a managed endpoint-performance run with llama.cpp")
    check_report(report)
    _check_request(expected, report["request"], proposal.sessions)
    _check_machine(spec, report, environment["CUDA_VISIBLE_DEVICES"])
    levels, stopped = report["levels"], report["stopped_by"]
    times = [(row["started_ns"], row["ended_ns"]) for level in levels for row in level["requests"] if row.get("started_ns") and row.get("ended_ns")]
    order = [row.get("started_ns") for level in levels[:1] for row in level["requests"][-END_ROUNDS * REQUESTS:]] if proposal.rounds > 1 else []
    common = {"evidence": "measured", "gpu_seconds": report["wall_seconds"] * len(spec["cards"]), "source_sha256": observed_sha256(report),
              "cards": cards_in_report(report, min(filter(None, order), default=None)) if "card_readings" in report else cards,
              "span": (min(start for start, _ in times), max(end for _, end in times)) if times else None}
    if stopped in ("server_exited", "server_gone"):
        return make_trial(spec, proposal, outcome="out_of_memory" if _NO_MEMORY.search(server_log) else "server_died", **common)
    if stopped not in (None, "wall_time_limit") or not levels:
        return make_trial(spec, proposal, outcome="unusable", reason="the run stopped early: %s" % (stopped or "nothing was sent"), **common)
    level, server = levels[0], report["reported_server"]
    planned = REQUESTS * proposal.rounds
    rows, target, thinking = level["requests"], spec["target"]["first_answer_ms"], spec["requests"]["thinking"]
    if len(levels) != 1 or type(level["concurrency"]) is not int or level["concurrency"] != proposal.sessions or [row["request"] for row in rows] != list(range(planned)) \
            or [row["kind"] for row in rows] != [perf.KINDS[n % len(perf.KINDS)] for n in range(planned)]:
        raise lane.HarnessError("the report does not hold every scheduled request once")
    if (level["summary"]["seconds_to_drain"] or 0) > report["wall_seconds"]:
        raise lane.HarnessError("the report's requests took longer than the whole run")
    reason, requests, sent = None, [], [row for row in rows if row["outcome"] != "missing"]
    if type(server["gpu_layers_total"]) is not int or server["gpu_layers_total"] < 1 or server["gpu_layers_offloaded"] != server["gpu_layers_total"]:
        reason = "part of the model did not run on a GPU"
    elif stopped is None and report["sampler_confirmed_by_server_log"] is not True:
        reason = "the server's log does not confirm the sampler"
    elif not sent or (stopped is None and len(sent) < planned):
        reason = "the client's records are incomplete"
    elif type(level.get("shortened_prompts")) is not int or level["shortened_prompts"] != 0:
        reason = "the server may have cut %d prompts short" % level["shortened_prompts"] if type(level.get("shortened_prompts")) is int else \
            "nothing shows that the server read every prompt whole"
    else:  # the lane's own rules for when a first answer cannot be timed
        reason = perf.summarize(sent, target, thinking)["withheld"]
    for row in rows:
        answered = row["outcome"] == "answered"
        on_time = None if row["outcome"] == "missing" else answered and row["first_answer_ms"] <= target
        requests.append(Request(row["kind"], row["first_answer_ms"] if answered else None, on_time, answered and row.get("finish_reason") == "stop"))
    lengths = [row.get("prompt_tokens") for row in rows if row["outcome"] == "answered"]
    loaded, pause = under_load(rows)
    if pause > MOST_PAUSE_SECONDS:
        stopped = stopped or "paused"
    return make_trial(spec, proposal, outcome="ran", reason=reason, requests=requests, seconds=level["summary"]["seconds_to_drain"],
                      longest_request_tokens=max(lengths) if lengths and None not in lengths else None,
                      unexpected_reuse=level["unexpected_reuse"], sessions_busy=sessions_kept_busy(rows), loaded_seconds=loaded,
                      cannot_pass=TIME_LIMIT if stopped == "wall_time_limit" else "no request was open for %d seconds in the middle of the run" % pause
                      if stopped else _slower(level.get("by_round")) if proposal.purpose == "long" else None, **common)


def _slower(rounds: Optional[Sequence[Mapping[str, Any]]]) -> Optional[str]:
    """The lane's own rule for a long run whose last round is clearly slower than its first."""
    found = perf.slower_at_the_end(rounds)
    return "the last round was clearly slower than the first: %s" % found if found else None


def trial_without_report(spec: Mapping[str, Any], proposal: Proposal, server_log: str) -> Trial:
    """The server left a log and no report, so it never came up. How long that took is unknown, so the whole limit is charged."""
    full = bool(_NO_MEMORY.search(server_log))
    return make_trial(spec, proposal, evidence=spec["evidence"], outcome="out_of_memory" if full else "did_not_start",
                      gpu_seconds=limit_of(spec, proposal) * len(spec["cards"]))


# Decisions -----------------------------------------------------------------------------

@lru_cache(maxsize=None)
def at_most(misses: int, scheduled: int, rate: float) -> float:
    """The chance of this many misses or fewer if each request misses at this rate."""
    if misses >= scheduled or rate >= 1:
        return float(misses >= scheduled)
    ways = math.lgamma(scheduled + 1)  # in logarithms, because a long run has too many requests for plain numbers
    return min(1.0, math.fsum(math.exp(ways - math.lgamma(n + 1) - math.lgamma(scheduled - n + 1) + n * math.log(rate) + (scheduled - n) * math.log(1 - rate)) for n in range(misses + 1)))


def could_fail(bad: int, starts: int) -> float:
    """The highest share of bad starts that would still look this good in one case of twenty. 53% after four clean ones."""
    low, high = bad / starts, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if at_most(bad, starts, middle) > START_RISK else (low, middle)
    return high


def slow_start(spec: Mapping[str, Any], trial: Trial) -> bool:
    """Whether some kind of question missed the target in this start alone."""
    groups = [[row for row in trial.requests if row.kind == kind] for kind in {row.kind for row in trial.requests}]
    return any(sum(bool(row.on_time) for row in group) < spec["target"]["share"] * len(group) for group in groups)


def _count(number: int, word: str) -> str:
    return "%s %s%s" % ("one" if number == 1 else number, word, "" if number == 1 else "s")


def long_parts(trial: Trial) -> Dict[str, Tuple[Request, ...]]:
    return {"start": trial.requests[:REQUESTS], "end": trial.requests[-END_ROUNDS * REQUESTS:], "whole run": trial.requests}


def judge_long(spec: Mapping[str, Any], trial: Trial) -> Optional[Verdict]:
    """None if the setup still meets the target at the end. An average would let the cool start hide a warm end."""
    minutes, allowed, parts = (trial.loaded_seconds or 0) / 60, round(1 - spec["target"]["share"], 9), long_parts(trial)
    weak = None
    for part in ("end", "whole run"):  # the whole run as well, because it has the most requests to show a rare problem
        for kind in dict.fromkeys(row.kind for row in parts[part]):
            rows = [row for row in parts[part] if row.kind == kind]
            late, asked, missed = sum(row.on_time is False for row in rows), sum(row.on_time is not None for row in rows), sum(not row.on_time for row in rows)
            said = "%d of %d %s questions were late or unanswered in the %s of %d minutes under load" % (late, len(rows), kind.replace("_", "-"), "whole run" if part == "whole run" else "last part", minutes)
            if late and 1 - at_most(late - 1, asked, allowed) <= SLOW_RISK:
                return Verdict("too_slow", said, failed=True)
            weak = weak or (said + ", too close to the target" if at_most(missed, len(rows), allowed) > PASS_RISK else None)
    short = "the long run lasted only %d minutes" % minutes if minutes < spec["budget"]["long_run_minutes"] else None
    problem = trial.cannot_pass or short or weak
    return Verdict("unresolved", problem, failed=True) if problem else None


def judge(spec: Mapping[str, Any], trials: Sequence[Trial], quality: Optional[str] = None) -> Verdict:
    """What the runs of one setup at one point show. Every kind of question must meet the target, not just the average."""
    if not trials:
        return Verdict("untested", "not tested")
    if any(trial.outcome == "out_of_memory" for trial in trials):
        return Verdict("memory_limit", "the server ran out of memory", failed=True)
    left = [(card["lowest_free_mb"], card["index"]) for trial in trials if trial.outcome == "ran" for card in trial.cards]
    if left and min(left)[0] < spec["reserve_mb_per_card"]:
        return Verdict("memory_limit", "card %d had %d MB free at its fullest, and %d MB must stay free" % (min(left)[1], min(left)[0], spec["reserve_mb_per_card"]), failed=True)
    failed = [FAILED_STARTS[trial.outcome] for trial in trials if trial.outcome in FAILED_STARTS]
    if failed:
        return Verdict("unresolved", "the server failed in %d of %s (%s)" % (len(failed), _count(len(trials), "start"), ", ".join(dict.fromkeys(failed))), failed=True)

    fresh = [trial for trial in trials if trial.proposal.purpose == "confirm" and trial.outcome == "ran"]
    confirming = len(fresh) >= STARTS[0]  # then the runs that picked the setup no longer count
    used = [trial for trial in (fresh if confirming else trials) if trial.outcome == "ran"]
    unusable = next((trial.reason for trial in trials if trial.outcome == "unusable"), None)
    if not used:
        return Verdict("unresolved", str(unusable), again=True)
    target, allowed, runs = spec["target"]["first_answer_ms"], round(1 - spec["target"]["share"], 9), _count(len(used), "run")
    rows = [request for trial in used for request in trial.requests]
    groups = {kind: [row for row in rows if row.kind == kind] for kind in dict.fromkeys(row.kind for row in rows)}

    def too_many(group: Sequence[Request], limit: float) -> bool:
        late = sum(row.on_time is False and (row.first_answer_ms is None or row.first_answer_ms > limit) for row in group)
        asked = sum(row.on_time is not None for row in group)  # in a run cut off by its time limit, the rest was never asked
        return late > 0 and 1 - at_most(late - 1, asked, allowed) <= SLOW_RISK
    slow = [(name, group) for name, group in [*groups.items(), ("all", rows)] if too_many(group, target)]
    if slow:
        name, group = slow[0]
        said = "%d of %d %s questions were late or unanswered in %s" % (
            sum(row.on_time is False for row in group), sum(row.on_time is not None for row in group), name.replace("_", "-"), runs)
        if len(used) > 1 or any(too_many(group, CLEARLY_LATE * target) for _, group in slow):
            return Verdict("too_slow", said, failed=True)
        return Verdict("unresolved", said + ", too close to the limit for a verdict", again=True, close=True)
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
        return Verdict("unresolved", "too close to the target after %s (%s)" % (runs, ", ".join(weak) or "overall"), again=True, close=True)
    warm = next((judge_long(spec, trial) for trial in trials if trial.proposal.purpose == "long" and trial.outcome == "ran"), None)
    if warm:
        return warm
    if quality == "loss":
        return Verdict("quality_loss", "answers were worse than the reference at this load", failed=True)
    return Verdict("meets_target", "on time in %s" % runs)


def validate_quality(spec: Mapping[str, Any], payload: Any) -> Dict[Tuple[Setup, int, int], Dict[str, str]]:
    """Quality at exactly one load, judged elsewhere. It only ever applies to the point it was checked at."""
    found = lane._exact(payload, "quality", {"quality_version": str, "evidence": str, "checks": list})
    _choice(found["quality_version"], (QUALITY_VERSION,), "quality_version")
    if found["evidence"] != spec["evidence"]:
        raise lane.HarnessError("refused: %s quality checks cannot join a %s search" % (found["evidence"], spec["evidence"]))
    checks = {}
    for entry in found["checks"]:
        check = lane._exact(entry, "quality.checks", {"setup": dict, "context_tokens": int, "sessions": int, "outcome": str, "report_sha256": str})
        _choice(check["outcome"], QUALITY, "quality.checks.outcome")
        if not lane._SHA256.fullmatch(check["report_sha256"]):
            raise lane.HarnessError("quality.checks.report_sha256 must be the SHA-256 of the report behind the check")
        key = (_setup(check["setup"]), check["context_tokens"], check["sessions"])
        if key in checks:
            raise lane.HarnessError("the same point has two quality checks")
        checks[key] = {"outcome": check["outcome"], "report_sha256": check["report_sha256"]}
    return checks


class Book:
    """What the results so far say and what to run next. Built afresh for every step."""

    def __init__(self, spec: Mapping[str, Any], trials: Sequence[Trial], quality: Optional[Mapping[Tuple[Setup, int, int], Mapping[str, str]]] = None) -> None:
        self.spec, self.trials, self.quality = spec, list(trials), dict(quality or {})
        self.target, self.contexts = target_cell(spec), CONTEXTS
        self.sessions = sorted({*SESSIONS, spec["sessions"]})
        self.runs: Dict[Tuple[Setup, int, int], List[Trial]] = {}
        digest, sources = lane._digest(spec), [trial.source_sha256 for trial in trials if trial.source_sha256]
        if len(set(sources)) != len(sources):
            raise lane.HarnessError("refused: the same report was counted twice")
        ended = 0
        for trial in trials:
            if trial.evidence != spec["evidence"] or trial.spec_sha256 != digest:
                raise lane.HarnessError("refused: a run belongs to another search, or mixes simulated and measured results")
            if trial.span:
                if trial.span[0] <= ended:  # each run is planned from the ones before it, so it cannot overlap them
                    raise lane.HarnessError("refused: run %d began before an earlier run had ended, so one of them is a copy or in the wrong place" % trial.proposal.number)
                ended = trial.span[1]
            where = trial.proposal
            self.runs.setdefault((where.setup, where.context_tokens, where.sessions), []).append(trial)
        self.used = sum(trial.gpu_seconds for trial in trials)
        self.left = spec["budget"]["gpu_hours"] * 3600 - self.used
        self.long_cost = long_limit(spec, self.target[0]) * len(spec["cards"])
        if not long_refusal(spec) and not any(trial.proposal.purpose == "long" for trial in trials):
            self.left -= self.long_cost  # kept for the long run from the start
        self._verdicts: Dict[Tuple[Setup, int, int], Verdict] = {}
        self._confirmed: Dict[Cell, List[Setup]] = {}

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
            found, starts = judge(self.spec, self.at(setup, cell), self.quality.get(key, {}).get("outcome")), self.starts(setup)
            absent = sum(trial.outcome == "did_not_start" for trial in starts)
            if absent and not found.failed and self.at(setup, cell):  # no load explains this, so it counts at every load
                found = Verdict("unresolved", "its server never came up in %d of %s in this search, and nothing explains why" % (absent, _count(len(starts), "start")), failed=True)
            self._verdicts[key] = found
        return self._verdicts[key]

    def starts(self, setup: Setup) -> List[Trial]:
        """Every start of a setup, at any load."""
        return [trial for (who, *_), runs in self.runs.items() if who == setup for trial in runs]

    def passes(self, setup: Setup, cell: Cell) -> bool:
        return self.verdict(setup, cell).state == "meets_target"

    def tested(self, cell: Cell) -> List[Setup]:
        return [setup for setup, *where in self.runs if tuple(where) == cell]

    def rate(self, setup: Setup, cell: Cell, fresh: bool = False) -> float:
        """Median over starts. Finalists are chosen by the search runs and ranked by the fresh ones."""
        runs = self.fresh(setup, cell) if fresh else [trial for trial in self.at(setup, cell) if trial.proposal.purpose not in ("confirm", "long")]
        return median([trial.rate for trial in runs if trial.outcome == "ran"] or [0.0])

    def size(self, setup: Setup) -> int:
        return len(cards_for(self.spec, setup))

    def skip(self, setup: Setup, cell: Cell) -> Optional[str]:
        return lane_refusal(self.spec, setup, *cell) or memory_problem(self.spec, setup, *cell)

    def cap(self, cell: Cell) -> float:
        """The most one run may cost. Every listed card is kept for the search, used or not."""
        return run_limit(self.spec, cell) * len(self.spec["cards"])

    def order(self, found: Sequence[Setup], cell: Cell, fresh: bool = False) -> List[Setup]:
        few = self.spec["objective"] == "fewest_cards"
        return sorted(found, key=lambda setup: (self.size(setup) if few else 0, -self.rate(setup, cell, fresh), setup.name))

    def starts_needed(self, setup: Setup) -> int:
        """A server that died at another load must show more clean starts."""
        return STARTS[any(trial.outcome in FAILED_STARTS for trial in self.starts(setup))]

    def confirmed(self, cell: Cell) -> List[Setup]:
        """Best first. If the starts of two setups overlap, the one with fewer cards goes first."""
        if cell in self._confirmed:
            return self._confirmed[cell]
        found = self.order([setup for setup in self.tested(cell) if self.passes(setup, cell) and len(self.fresh(setup, cell)) >= self.starts_needed(setup)], cell, True)
        if found:
            alike = [setup for setup in found if self.alike(found[0], setup, cell)]
            first = min(alike, key=lambda setup: (self.size(setup), found.index(setup)))
            found.remove(first)
            found.insert(0, first)
        self._confirmed[cell] = found
        return found

    def alike(self, one: Setup, other: Setup, cell: Cell) -> bool:
        first, second = ([trial.rate for trial in self.fresh(setup, cell) if trial.outcome == "ran"] for setup in (one, other))
        return bool(first and second) and max(min(first), min(second)) <= min(max(first), max(second))

    def not_tested(self, cell: Cell) -> List[Tuple[Setup, Optional[str]]]:
        """Every combination the specification asks for that did not run here, and why. None: the search did not get to it."""
        options = self.spec["options"]
        asked = [replace(plain, cache=cache, batch=batch) for plain in setups(self.spec) for cache in options["caches"] for batch in options["batches"]]
        return [(setup, self.why_not(setup, cell)) for setup in asked if not self.at(setup, cell)]

    def why_not(self, setup: Setup, cell: Cell) -> Optional[str]:
        reason, plain = self.skip(setup, cell), replace(setup, batch="standard")
        if reason or setup == replace(plain, cache="native"):
            return reason
        if setup.batch == "standard":
            native = replace(setup, cache="native")
            return "a reduced cache is tried only when the native one does not fit" if self.at(native, cell) and self.verdict(native, cell).state != "memory_limit" else None
        if not self.at(plain, cell):
            return self.why_not(plain, cell)
        if not self.slow(plain, cell):
            return "small batches are tried only when a setup is too slow"
        alone = (cell[0], 1)
        return "small batches are tried only when a setup is fast enough with one session" if self.at(plain, alone) and not self.passes(plain, alone) else None

    # Choosing the next run
    def next(self) -> Union[Proposal, Stop]:
        recent = self.trials[-SEARCH_RUNS:]
        if len(recent) == SEARCH_RUNS and all((trial.outcome == "unusable" or trial.cannot_pass) and not judge(self.spec, [trial]).failed for trial in recent):
            return Stop("runs_do_not_count", recent[-1].reason or recent[-1].cannot_pass)
        step = self.choose()
        if step is None:
            return Stop("finished")
        purpose, setup, cell = step
        if purpose == "long":  # `choose` has checked that it fits
            usual = median([trial.seconds for trial in self.fresh(setup, cell)])
            rounds = max(END_ROUNDS + 1, math.ceil(1.1 * 60 * self.spec["budget"]["long_run_minutes"] / usual))
            return Proposal(len(self.trials) + 1, purpose, setup, *cell, rounds=rounds)
        if self.left < self.cap(cell):  # a run starts only if its whole time limit still fits
            return Stop("budget_spent")
        return Proposal(len(self.trials) + 1, purpose, setup, *cell)

    def descent(self) -> List[Cell]:
        """The target first. Below it, fewer sessions with the same documents."""
        return [(self.target[0], sessions) for sessions in reversed(self.sessions) if sessions <= self.target[1]]

    def choose(self) -> Optional[Tuple[str, Setup, Cell]]:
        for cell in self.descent():
            passing = [setup for setup in self.tested(cell) if self.passes(setup, cell)]
            # Once something passes, keep enough time to confirm it: two usual runs and one at its full limit,
            # after a search run that may take twice as long as usual.
            usual = max((trial.gpu_seconds for setup in passing for trial in self.at(setup, cell)), default=0.0)
            if not passing or self.left >= self.cap(cell) + 4 * usual:
                step = self.layouts(cell) or self.repeats(cell) or self.tuning(cell)
                if step:
                    return step
            step = self.confirming(cell)
            if step:
                return step
            if self.confirmed(cell):
                return self.long(cell) or self.boundary(cell)
        return None

    def long_runs(self, setup: Setup, cell: Cell) -> List[Trial]:
        return [trial for trial in self.at(setup, cell) if trial.proposal.purpose == "long"]

    def lasting(self, setup: Setup, cell: Cell) -> bool:
        """Whether it still met the target at the end of a long run."""
        return self.passes(setup, cell) and any(trial.outcome == "ran" for trial in self.long_runs(setup, cell))

    def long(self, cell: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        """For the best confirmed setup. If it fails at the end, the next one becomes the best."""
        best = self.confirmed(cell)[0]
        return None if self.lasting(best, cell) or self.no_long(best, cell) else ("long", best, cell)

    def no_long(self, setup: Setup, cell: Cell) -> Optional[str]:
        kept = 0 if any(trial.proposal.purpose == "long" for trial in self.trials) else self.long_cost
        if long_refusal(self.spec):
            return long_refusal(self.spec)
        if len(self.long_runs(setup, cell)) > 1:
            return "two long runs gave no result"
        return "the budget left is too small for it" if self.left + kept < self.long_cost else None

    def layouts(self, cell: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        for setup in setups(self.spec):
            smaller = replace(setup, cache="reduced")
            if "reduced" in self.spec["options"]["caches"] and memory_problem(self.spec, setup, *cell):
                setup = smaller  # the native cache certainly does not fit
            if not self.at(setup, cell) and not self.skip(setup, cell):
                return "layout", setup, cell
        return None

    def repeats(self, cell: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        for setup in self.order(self.tested(cell), cell):
            if self.tries(setup, cell) or len(self.at(setup, cell)) >= SEARCH_RUNS or not self.verdict(setup, cell).again:
                continue
            if not any(self.passes(other, cell) and self.size(other) <= self.size(setup) and SIMILAR * self.rate(other, cell) > self.rate(setup, cell)
                       for other in self.tested(cell)):  # otherwise it could not win anyway
                return "repeat", setup, cell
        return None

    def slow(self, setup: Setup, cell: Cell) -> bool:
        """Time is its limit: too slow, or still too close to the target after every search run."""
        verdict = self.verdict(setup, cell)
        return verdict.state == "too_slow" or (verdict.close and len(self.at(setup, cell)) >= SEARCH_RUNS)

    def tuning(self, cell: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        """Change only the setting behind an observed limit."""
        for setup in self.order(self.tested(cell), cell):
            tuned = None
            if self.verdict(setup, cell).state == "memory_limit" and setup.cache == "native" and "reduced" in self.spec["options"]["caches"]:
                tuned = replace(setup, cache="reduced")
            elif self.slow(setup, cell) and cell[1] > 1 and setup.batch == "standard" and "small" in self.spec["options"]["batches"]:
                alone = (cell[0], 1)  # only if it is fast enough alone is waiting for others the problem
                if self.skip(replace(setup, batch="small"), cell):
                    continue
                if not self.at(setup, alone):
                    if self.left < self.cap(alone):
                        continue
                    return "diagnose", setup, alone
                tuned = replace(setup, batch="small") if self.passes(setup, alone) else None
            if tuned and not self.at(tuned, cell) and not self.skip(tuned, cell):
                return "tune", tuned, cell
        return None

    def finalists(self, cell: Cell) -> List[Setup]:
        """The best few, and one that needs fewer cards. The one to recommend comes first, in case time runs out."""
        alive = [setup for setup in self.tested(cell) if self.passes(setup, cell) or (self.tries(setup, cell) and self.verdict(setup, cell).again)]
        alive = self.order([setup for setup in alive if setup in self.confirmed(cell) or self.tries(setup, cell) < STARTS[1]], cell)
        if not alive:
            return []
        best = max(self.rate(setup, cell) for setup in alive)
        chosen = [setup for setup in alive if self.rate(setup, cell) >= SIMILAR * best][:3] or alive[:1]
        cheaper = [setup for setup in alive if self.size(setup) < min(map(self.size, chosen))]
        others = [setup for setup in alive if setup not in chosen]
        found = chosen + (cheaper[:1] or (others[:1] if len(chosen) == 1 else []))
        return sorted(found, key=self.size) if self.spec["objective"] == "fewest_cards" else found

    def confirming(self, cell: Cell) -> Optional[Tuple[str, Setup, Cell]]:
        """Fresh starts in rounds, with the order turned around each time. If time is short, the best one goes first."""
        open_, needed = {}, 0.0
        for setup in self.finalists(cell):
            if setup not in self.confirmed(cell):
                usual = max(trial.gpu_seconds for trial in self.at(setup, cell))
                needed += usual * max(1, self.starts_needed(setup) - len(self.fresh(setup, cell)))
                if open_ and needed - usual + self.cap(cell) > self.left:  # the last start must fit at its full limit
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


# Answer --------------------------------------------------------------------------------

def _starts(book: Book, setup: Setup, cell: Cell) -> Dict[str, Any]:
    """Every start at this point, good or bad, and how often the server could fail without it having shown."""
    here = book.at(setup, cell)
    counted = [trial for trial in here if trial.outcome != "unusable"]
    bad = sum(trial.outcome != "ran" or slow_start(book.spec, trial) for trial in counted)
    elsewhere = [trial.outcome in FAILED_STARTS for (who, *where), runs in book.runs.items() if who == setup and tuple(where) != cell for trial in runs]
    return {"starts": len(counted), "failed_or_slow": bad, "failed_or_slow_could_be_up_to": could_fail(bad, len(counted)) if counted else None,
            "without_result": [trial.reason for trial in here if trial.outcome == "unusable"],
            "at_other_loads": {"starts": len(elsewhere), "failed": sum(elsewhere)}}


def _describe(book: Book, setup: Setup, cell: Cell) -> Dict[str, Any]:
    """The evidence for one setup at one point, from its fresh starts if it has enough of them."""
    confirmed = setup in book.confirmed(cell)
    runs = [trial for trial in (book.fresh(setup, cell) if confirmed else book.at(setup, cell)) if trial.outcome == "ran"]
    rows, share = [row for trial in runs for row in trial.requests], book.spec["target"]["share"]
    by_kind = {}
    for kind in dict.fromkeys(row.kind for row in rows):
        group = [row for row in rows if row.kind == kind]
        by_kind[kind] = {"on_time_share": sum(bool(row.on_time) for row in group) / len(group),
                         "first_answer_ms_at_share": perf.percentile([row.first_answer_ms for row in group], share)}
    free = {card["index"]: min(c["lowest_free_mb"] for trial in runs for c in trial.cards if c["index"] == card["index"]) for card in book.spec["cards"]} if runs else {}
    seconds = sorted(trial.loaded_seconds for trial in runs if trial.loaded_seconds)  # with requests open; rates and budget use the elapsed time
    return {"setup": asdict(setup), "name": setup.name, "cards": cards_for(book.spec, setup), "context_tokens": cell[0], "sessions": cell[1],
            "state": book.verdict(setup, cell).state, "reason": book.verdict(setup, cell).reason, "confirmed": confirmed, "reliability": _starts(book, setup, cell),
            "runs": [trial.proposal.number for trial in runs], "by_kind": by_kind,
            "on_time_per_second": median([trial.rate for trial in runs]) if runs else None,
            "seconds_under_load": {"shortest": seconds[0], "median": median(seconds), "longest": seconds[-1]} if seconds else None,
            "unfinished_share": sum(not row.finished for row in rows) / len(rows) if rows else None,
            "lowest_free_mb": [{"card": index, "mb": mb} for index, mb in free.items()],
            "quality": book.quality.get((setup, *cell), {"outcome": "not_checked", "report_sha256": None})}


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
            return {"observed": True, "context_tokens": cell[0], "sessions": cell[1], "state": book.verdict(setup, cell).state, "reason": book.verdict(setup, cell).reason,
                    "starts": len(book.at(setup, cell)), "highest_pass": passed, "text": "%d %s failed: %s.%s" % (cell[axis], word, book.verdict(setup, cell).reason, between)}
        if not book.passes(setup, cell):
            break
        passed = cell[axis]
    return {"observed": False, "highest_pass": passed, "text": "No failure was seen above %d %s, so this is not a maximum." % (passed, word)}


def _long_run(book: Book, trial: Trial) -> Dict[str, Any]:
    """The first 90 requests beside the last part, for one long run."""
    where, sides = trial.proposal, {}
    verdict = judge_long(book.spec, trial) if trial.outcome == "ran" else None
    for part, rows in long_parts(trial).items() if trial.outcome == "ran" else ():
        sides[part.replace(" ", "_")] = {kind: {"on_time_share": sum(bool(row.on_time) for row in rows if row.kind == kind) / sum(row.kind == kind for row in rows),
                                                "median_first_answer_ms": perf.percentile([row.first_answer_ms for row in rows if row.kind == kind], 0.5)}
                                         for kind in dict.fromkeys(row.kind for row in rows)}
    return {"run": where.number, "name": where.setup.name, "context_tokens": where.context_tokens, "sessions": where.sessions, "outcome": trial.outcome,
            "cards": [{"card": card["index"], "temperatures_c": card.get("temperatures_c", []), "shared_activity": card.get("shared_activity")} for card in trial.cards],
            "minutes_under_load": (trial.loaded_seconds or 0) / 60, "met_the_target": trial.outcome == "ran" and verdict is None, "reason": verdict.reason if verdict else trial.reason, **sides}


def _trade_off(best: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    slower = max(((kind, part["first_answer_ms_at_share"]) for kind, part in other["by_kind"].items() if part["first_answer_ms_at_share"] is not None),
                 key=lambda pair: pair[1], default=(None, None))
    return {"cards": [len(best["cards"]), len(other["cards"])], "on_time_per_second": [best["on_time_per_second"], other["on_time_per_second"]],
            "relative_rate": other["on_time_per_second"] / best["on_time_per_second"] if best["on_time_per_second"] else None,
            "slowest_kind": slower[0], "slowest_kind_first_answer_ms": slower[1], "other_model_file": best["setup"]["model"] != other["setup"]["model"]}


def _not_covered(spec: Mapping[str, Any], trials: Sequence[Trial]) -> List[str]:
    """What no run of this search can show. Always part of the answer."""
    seconds = [trial.loaded_seconds for trial in trials if trial.loaded_seconds and trial.proposal.purpose != "long"]
    longest_run = max((trial.loaded_seconds for trial in trials if trial.loaded_seconds and trial.proposal.purpose == "long"), default=0)
    found = [("Only setups with a long run were tested for slowdown from heat or long use, and only for %d minutes. A slowdown that settles more"
              " slowly is missed: on invented servers that settle over 30 minutes, a 20-minute run gave 69%%%% false answers.%s" % (longest_run / 60, "%s") if longest_run
              else "Slowdown from heat or long use was not tested.%s") % (" Each short test kept the server under load for about %d seconds (the longest for %d)." % (median(seconds), max(seconds)) if seconds else ""),
             "Requests that arrive on their own schedule or in bursts were not tested. Each person waited for an answer before asking again.",
             "Setups were ranked by %s. Ranking by %s does not exist yet." % (spec["objective"].replace("_", " "), " or ".join(name.replace("_", " ") for name in OBJECTIVES_MISSING))]
    longest = sent_at(spec, target_cell(spec)[0])[1]
    if None in WORKLOADS[spec["workload"]]:
        found.append("Requests had up to about %d tokens, whatever the window. A larger window shows what fits in memory, not how longer documents perform." % longest)
    return found


def answer(spec: Mapping[str, Any], trials: Sequence[Trial], quality: Optional[Mapping[Tuple[Setup, int, int], Mapping[str, str]]] = None) -> Dict[str, Any]:
    """What can be said now. Anything not shown by a run stays untested or unresolved."""
    book = Book(spec, trials, quality)
    step = book.next()
    stopped = step.why if isinstance(step, Stop) else "not_finished"
    here = next((cell for cell in book.descent() if book.confirmed(cell)), None)
    at_target = {setup: book.verdict(setup, book.target) for setup in book.tested(book.target)}
    untried = book.not_tested(book.target)
    # Anything but a shown limit leaves the question open, a failed start too. A setup that cannot be run yet is listed instead.
    open_ = [setup for setup, verdict in at_target.items() if verdict.state in ("unresolved", "meets_target")] + [setup for setup, reason in untried if reason is None]
    lasting = bool(here) and book.lasting(book.confirmed(here)[0], here)
    if here == book.target:
        state = "met" if lasting else "met_in_short_tests"
    elif open_ or not at_target or stopped == "not_finished" or (here is None and stopped != "finished"):
        state = "unresolved"
    else:
        state = "not_met" if here is None else "met_below_target" if lasting else "met_below_target_in_short_tests"
    result: Dict[str, Any] = {
        "answer_version": ANSWER_VERSIONS[spec["evidence"]], "evidence": spec["evidence"], "notice": SIMULATED if spec["evidence"] == "simulated" else None,
        "experimental": True, "publishable": False, "spec_sha256": lane._digest(spec), "state": state, "stopped_by": stopped,
        "stop_detail": step.detail if isinstance(step, Stop) else None,
        "asked": {"context_tokens": book.target[0], "sessions": book.target[1], "longest_request_tokens": spec["requests"]["longest_tokens"],
                  "reply_tokens": spec["requests"]["reply_tokens"], **spec["target"], "reserve_mb_per_card": spec["reserve_mb_per_card"], "objective": spec["objective"],
                  "objectives_that_do_not_exist_yet": list(OBJECTIVES_MISSING)},
        "best": None, "recommended": None, "no_recommendation_because": None, "long_runs": [_long_run(book, trial) for trial in trials if trial.proposal.purpose == "long"], "close_second": None, "still_open": {"faster": [], "cheaper": []}, "cheapest_alternative": None, "no_cheaper_because": None, "runner_up": None,
        "next_failure": None, "best_unconfirmed": None,
        "at_target": [{"name": setup.name, "state": verdict.state, "reason": verdict.reason, "starts": len(book.at(setup, book.target))} for setup, verdict in at_target.items()],
        "failed_starts": [{"name": setup.name, "context_tokens": context, "sessions": sessions, "starts": len(runs),
                           **{outcome: sum(trial.outcome == outcome for trial in runs) for outcome in FAILED_STARTS}}
                          for (setup, context, sessions), runs in book.runs.items() if any(trial.outcome in FAILED_STARTS for trial in runs)],
        "not_tested": [{"name": setup.name, "reason": reason} for setup, reason in untried], "not_covered": _not_covered(spec, trials), "grid": [], "notes": [],
        "budget": {"gpu_hours": spec["budget"]["gpu_hours"], "used_gpu_hours": book.used / 3600, "runs": len(trials)}}
    notes = result["notes"]
    if here:
        ranked = book.confirmed(here)
        first, best = ranked[0], _describe(book, ranked[0], here)
        result.update(best=best, recommended=first.name if lasting else None,
                      no_recommendation_because=None if lasting else "no long run: %s" % (book.no_long(first, here) or "the search did not get to it"), grid=_grid(book, first), next_failure={"sessions": _next_failure(book, first, here, 1), "context": _next_failure(book, first, here, 0)})
        result["close_second"] = next((setup.name for setup in ranked[1:] if book.alike(first, setup, here)), None)
        maybe = [setup for setup in book.order(book.tested(here), here) if setup not in ranked and not book.verdict(setup, here).failed]
        unseen = [setup for setup, reason in book.not_tested(here) if reason is None]
        result["still_open"] = {"faster": [setup.name for setup in maybe if book.rate(setup, here) > best["on_time_per_second"]],
                                "cheaper": [setup.name for setup in maybe + unseen if book.size(setup) < book.size(first)]}
        passing = ranked[1:] + [setup for setup in maybe if book.passes(setup, here)]
        cheaper = [setup for setup in passing if book.size(setup) < book.size(first)]
        for key, setup in (("cheapest_alternative", min(cheaper, key=lambda setup: (book.size(setup), cheaper.index(setup)), default=None)),
                           ("runner_up", next((setup for setup in passing if setup not in cheaper), None))):
            if setup:
                other = _describe(book, setup, here)
                result[key] = {**other, "trade_off": _trade_off(best, other)}
        if not cheaper:
            result["no_cheaper_because"] = "the best setup already uses one card" if book.size(first) == 1 else \
                "a setup with fewer cards is still open" if result["still_open"]["cheaper"] else "no tested setup with fewer cards met the target"
        if best["quality"]["outcome"] != "no_loss":
            notes.append("Quality at this load was %s." % ("not checked" if best["quality"]["outcome"] == "not_checked" else "checked, and the result is unresolved")
                         + (" A reduced cache can change answers." if first.cache == "reduced" else ""))
        if best["unfinished_share"]:
            notes.append("%.0f%% of the replies did not end by themselves. Most hit the reply limit." % (100 * best["unfinished_share"]))
        if here != book.target:
            notes.append("This is not the load you asked for. With %s at %d tokens %s."
                         % (_count(book.target[1], "session"), book.target[0], "no tested setup met the target" if state == "met_below_target" else "the question is still open"))
    else:
        close = book.order([setup for setup in book.tested(book.target) if not book.verdict(setup, book.target).failed], book.target)
        if close:
            result.update(best_unconfirmed=_describe(book, close[0], book.target), grid=_grid(book, close[0]))
    shared = sorted({(card["index"], trial.proposal.number, ", ".join(card.get("activity_not_ours_because") or ["unknown"])) for trial in trials for card in trial.cards if card.get("shared_activity")})
    if shared:
        notes.append("Use, power and temperature of a card cannot all be called this server's, and speed may suffer from what else ran: %s." % "; ".join("card %d in run %d (%s)" % row for row in shared))
    if len(spec["models"]) > 1:
        notes.append("Different model files were compared by speed only. A smaller file may answer worse.")
    if stopped == "budget_spent":
        notes.append("The search stopped because the next run might not fit in the budget.")
    return result


def _ms(side: Mapping[str, Any]) -> str:
    return "?" if side["median_first_answer_ms"] is None else "%d" % side["median_first_answer_ms"]


def render(found: Mapping[str, Any]) -> str:
    """The answer for a reader. Everything in it is also in the JSON."""
    asked, lines = found["asked"], []
    if found["notice"]:
        lines.append(found["notice"])
    def evidence(part: Mapping[str, Any]) -> str:
        return "%s, %s at %d tokens, %.2f on-time replies per second, %s" % (
            part["name"], _count(part["sessions"], "session"), part["context_tokens"], part["on_time_per_second"] or 0, "confirmed" if part["confirmed"] else "not confirmed")

    def reliability(part: Mapping[str, Any]) -> List[str]:
        seen = part["reliability"]
        said = ["  %d of %s failed or were slow. A server that does so in up to %.0f%% of its starts could still look like this." % (
            seen["failed_or_slow"], _count(seen["starts"], "start"), 100 * seen["failed_or_slow_could_be_up_to"])] if seen["starts"] else ["  No start gave a result."]
        if seen["at_other_loads"]["failed"]:
            said.append("  At other loads its server failed in %d of %s. It may be unstable." % (seen["at_other_loads"]["failed"], _count(seen["at_other_loads"]["starts"], "start")))
        if seen["without_result"]:
            said.append("  %s gave no result: %s" % (_count(len(seen["without_result"]), "more run"), "; ".join(dict.fromkeys(seen["without_result"]))))
        return said
    best, close = found["best"], found["best_unconfirmed"]
    untested = " Long use was not tested." if best and not found["recommended"] else ""
    untested += " Another setup or load failed its long run." if untested and any(run["outcome"] == "ran" and not run["met_the_target"] for run in found["long_runs"]) else ""
    lines.append({"met": "Answer: the target is met, also at the end of a long run.", "met_in_short_tests": "Answer: the target is met in short tests only.",
                  "met_below_target": "Answer: no tested setup met the target. This is the closest that works, also at the end of a long run.",
                  "met_below_target_in_short_tests": "Answer: no tested setup met the target. This is the closest that works in short tests.",
                  "not_met": "Answer: no tested setup met the target.", "unresolved": "Answer: unresolved."}[found["state"]] + untested)
    lines.append("Asked: %s, requests up to %d tokens, %.0f%% of answers begin within %d ms. Ranked by %s." % (
        _count(asked["sessions"], "session"), asked["longest_request_tokens"], 100 * asked["share"], asked["first_answer_ms"], asked["objective"].replace("_", " ")))
    if best:
        lines += [("Recommended: " if found["recommended"] else "Best in short tests: ") + evidence(best), *reliability(best)]
        lines.append("  Each short test lasted about %d seconds." % best["seconds_under_load"]["median"]
                     + ("" if found["recommended"] else " Slowdown from heat or long use was not tested (%s)." % found["no_recommendation_because"]))
        lines += ["  Still open, and it uses fewer cards: %s" % name for name in found["still_open"]["cheaper"]]
        lines += ["  Still open, and it looked faster: %s" % name for name in found["still_open"]["faster"]]
        if found["close_second"]:
            lines.append("  Not clearly faster than %s." % found["close_second"])
        lines += ["  %s: %.1f%% on time" % (kind.replace("_", "-"), 100 * part["on_time_share"]) for kind, part in best["by_kind"].items()]
        lines += ["  " + found["next_failure"][axis]["text"] for axis in ("sessions", "context")]
        if found["no_cheaper_because"]:
            lines.append("Cheaper alternative: none, because %s." % found["no_cheaper_because"])
    for run in found["long_runs"]:
        lines.append("Long run of %s, %s at %d tokens, %d minutes under load: %s" % (run["name"], _count(run["sessions"], "session"), run["context_tokens"], run["minutes_under_load"],
                                                                                     "met the target at the end" if run["met_the_target"] else run["reason"] or run["outcome"].replace("_", " ")))
        for kind, first in run.get("start", {}).items():
            lines.append("  %-10s start %5.1f%% on time, median %s ms  |  end %5.1f%%, %s ms" % (
                kind.replace("_", "-"), 100 * first["on_time_share"], _ms(first), 100 * run["end"][kind]["on_time_share"], _ms(run["end"][kind])))
        for card in run["cards"]:
            if card["temperatures_c"]:
                lines.append("  card %d: %s C in the first minute, when the last part began, and at the end%s" % (
                    card["card"], ", ".join("?" if value is None else "%.0f" % value for value in card["temperatures_c"]), ", partly another program's" if card["shared_activity"] else ""))
    for title, other in (("Cheaper alternative", found["cheapest_alternative"]), ("Runner-up", found["runner_up"])):
        if other:
            lines += ["%s: %s" % (title, evidence(other)), *reliability(other)]
            if other["trade_off"]["relative_rate"] is not None:
                lines.append("  %.0f%% of the rate, on %s instead of %d" % (100 * other["trade_off"]["relative_rate"], _count(other["trade_off"]["cards"][1], "card"), other["trade_off"]["cards"][0]))
    if close:
        lines += ["Closest so far, not proven: %s (%s)" % (evidence(close), close["reason"]), *reliability(close)]
    lines += ["Failed starts: %s, %s at %d tokens: %s of %s" % (row["name"], _count(row["sessions"], "session"), row["context_tokens"], " and ".join(
        "%d %s" % (row[outcome], said) for outcome, said in FAILED_STARTS.items() if row[outcome]), _count(row["starts"], "start")) for row in found["failed_starts"]]
    lines += ["At the target: %s: %s (%s)" % (row["name"], row["state"].replace("_", " "), row["reason"]) for row in found["at_target"]]
    for reason in dict.fromkeys(row["reason"] for row in found["not_tested"]):
        lines.append("Not tested: %s: %s" % ("; ".join(row["name"] for row in found["not_tested"] if row["reason"] == reason), reason or "the search did not get to it"))
    if found["grid"]:
        sessions = list(dict.fromkeys(cell["sessions"] for cell in found["grid"]))
        lines.append("Grid for %s, with the number of starts" % (best or close)["name"])
        lines.append("%8s" % "context" + "".join("%18s" % _count(n, "session").replace("one", "1") for n in sessions))
        for context in dict.fromkeys(cell["context_tokens"] for cell in found["grid"]):
            row = [cell["state"].replace("_", " ") + (" (%d)" % cell["starts"] if cell["starts"] else "") for cell in found["grid"] if cell["context_tokens"] == context]
            lines.append("%8d" % context + "".join("%18s" % state for state in row))
    lines += ["Not covered: " + text for text in found["not_covered"]] + ["Note: " + note for note in found["notes"]]
    lines.append("Used %.2f of %.2f GPU-hours in %s. Stopped: %s%s." % (found["budget"]["used_gpu_hours"], found["budget"]["gpu_hours"], _count(found["budget"]["runs"], "run"),
                                                                         found["stopped_by"].replace("_", " "), " (%s)" % found["stop_detail"] if found["stop_detail"] else ""))
    return "\n".join(lines)


# Files ---------------------------------------------------------------------------------

def _setup(value: Any) -> Setup:
    fields = lane._exact(value, "setup", {"model": str, "engine": str, "layout": str, "cache": str, "batch": str})
    for name, allowed in (("engine", tuple(ENGINES)), ("layout", LAYOUTS), ("cache", CACHES), ("batch", BATCHES)):
        _choice(fields[name], allowed, "setup.%s" % name)
    return Setup(**fields)


def read_runs(spec: Mapping[str, Any], runs: Path) -> Tuple[List[Trial], Optional[Proposal]]:
    """Every planned run in order, and the last one if it has no result yet. A gap is refused; runs deleted from the end cannot be noticed."""
    names = sorted(path.name for path in runs.iterdir() if path.is_dir()) if runs.is_dir() else []
    if names != ["%03d" % number for number in range(1, len(names) + 1)]:
        raise lane.HarnessError("the runs folder must hold 001, 002 and so on without gaps: a result in between cannot be left out")
    trials: List[Trial] = []
    protocol: Dict[str, Any] = {}
    for number, name in enumerate(names, start=1):
        folder = runs / name
        saved = lane._exact(lane._load(folder / "proposal.json"), "proposal", {"proposal_version": str, "evidence": str, "spec_sha256": str, "proposal": dict})
        if (saved["proposal_version"], saved["evidence"], saved["spec_sha256"]) != (PROPOSAL_VERSION, spec["evidence"], lane._digest(spec)):
            raise lane.HarnessError("run %s was planned for another specification" % name)
        fields = lane._exact(saved["proposal"], "proposal", {"number": int, "purpose": str, "setup": dict, "context_tokens": int, "sessions": int, "rounds": int})
        proposal = Proposal(**{**fields, "setup": _setup(fields["setup"])})
        if proposal.number != number:
            raise lane.HarnessError("run %s holds the proposal of another run" % name)
        report, log, memory = folder / "speed" / "report.json", folder / "speed" / "private" / "server.log", folder / "cards.json"
        said = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        if report.is_file():
            cards = None
            if memory.is_file():
                record = lane._exact(lane._load(memory), "cards", {"cards_version": str, "source": str, "report_sha256": str, "cards": list})
                if (record["cards_version"], record["source"], record["report_sha256"]) != (CARDS_VERSION, "nvidia-smi", lane._sha256_file(report)):
                    raise lane.HarnessError("cards.json of run %s must come from nvidia-smi and name the SHA-256 of the report beside it" % name)
                cards = record["cards"]
            found = lane._load(report)
            trials.append(trial_from_report(spec, proposal, found, cards, said))
            for part, same in ((found["request"]["workload"], found["workload_sha256"]), ("client", found["client"]), ("runner", found["runner"])):
                if protocol.setdefault(part, same) != same:
                    raise lane.HarnessError("run %s was made with another version of the test, so it cannot be compared" % name)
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
            if found["best"] and not args.json:
                number = found["best"]["runs"][0]
                again = next(trial.proposal for trial in trials if trial.proposal.number == number)
                print("Repeat it with: " + _command_line(performance_request(spec, again)[1], runs / ("%03d" % number) / "request.json", "NEW_FOLDER"))
            return 0 if found["state"] in ("met", "met_below_target", "not_met") else 3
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
                          "also_needed": "card readings in the report, or %s" % (folder / "cards.json")}, indent=2))
        return 0
    except (lane.HarnessError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        print("error: a file has an unexpected shape (%s)" % type(error).__name__, file=sys.stderr)
    return 2
