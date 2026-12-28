"""Experimental: compare two setups on finished public-benchmark runs, question by question.

Reads reports and their regrades. Asks no model and grades nothing. It refuses runs that
differ in anything but the model file, or, where the caller allows it, in the KV cache types
of one model file. It withholds a verdict when the runs themselves cannot carry one. The comparator, such as Q8, is what the candidate is measured against.
It is not the truth. All statistics come from paired_difference.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import __version__
from . import measurement_provenance as provenance
from . import paired_difference as paired
from . import public_harness as lane
from . import public_harness_evidence as evidence
from . import public_harness_kv_cache as kv_cache
from . import public_harness_vllm as on_vllm
from . import statistical_bounds as bounds

# docs/public_harness_lane.md lists what changed. Still version 2 with KV cache types: `differs_in` and `kv_cache` are added only
# where both sides name their types, which no earlier comparison could, and every other field keeps its name and meaning.
# The curve check and the load check add `kv_cache` in the same way. Engine qualification records this version as part of
# what it ran, and nothing it runs has changed.
# `items_for_equivalence`, which paired_difference adds to pass/fail metrics, `method_check`, and `beyond_these_questions`
# in the curve check are likewise additions. No earlier field changed its value. `vllm` is there only for two runs on Runner's vLLM container.
# Still version 2 with caveats: a comparison that is asked for them (`with_caveats`) adds `caveats`, and withholds a verdict for
# fewer reasons. One that is not asked keeps its exact fields and rules.
COMPARE_VERSION = "infergrade.public_harness_compare.experimental_v2"
CURVE_CHECK_VERSION = "infergrade.public_harness_curve_check.experimental_v2"
MAX_CUT_OFF = 0.10  # share of replies that ran into the length limit
MAX_STRAY_THINKING = 0.02  # share of replies that hold thinking although it was switched off
# What a run's own counts can show against it. With caveats, only the first withholds a verdict by itself: it says that the run's
# model file and settings are unproven. The others are said beside a verdict that stands. Replies that were cut off withhold it
# only if the verdict changes with how they are counted (`_three_ways`).
UNMANAGED, EMPTY, CUT_OFF, STRAY_THINKING, NO_THINKING = "server_not_started_by_runner", "replies_empty", "replies_cut_off", "thinking_although_switched_off", "no_thinking_although_switched_on"
CUT_OFF_DECIDES = "over %g%% of a side's replies were cut off, and the answer changes with how they are counted" % (100 * MAX_CUT_OFF)
NOTES = ["The comparator is not the truth: it says nothing about how the full-precision model would answer.",
         "An improvement is not a claim until new questions confirm it and it holds at other limits."]
_ITEM_FIELDS = {"scores", "model_reply", "hit_token_cap", "empty_answer", "output_tokens", "seconds", "reasoning_characters", "inline_think_tag", "reply_sha256"}
# What may differ between two runs, for each question a pair of runs can answer. The port never matters.
_OTHER_FILE = ("model",)
_OTHER_CACHE = ("model.label", "server." + kv_cache.FIELD)  # one model file, started with other KV cache types
CACHE_NOTE = "Only the KV cache types differ. Both runs used the same model file, so its weights are not what is compared."
_OTHER_DRAW = ("model.label", "generation.seed")
_OTHER_LIMIT = ("model.label", "generation.max_tokens", "limits.output_tokens_per_item", "limits.total_output_tokens", "limits.wall_seconds")
_NOT_ON_VLLM = "this check does not take runs on Runner's vLLM container yet"
_IDLE_SEED = "two seeds gave exactly the same replies, so the seed had no effect"
# A panel holds each question once and a curve check takes one run at each limit, so no question counts twice.
_CURVE_ASSUMES = ("each question is an independent draw from those it is applied to. Questions that share a source or a subject are not quite, "
                  "and neither is anything that affected a whole run, so the real limit can be higher")
_STATEMENTS = ("outcome", "larger_than_margin", "verdict", "change_detected")
Report = Mapping[str, Any]
Folders = Union[str, Path, Sequence[Union[str, Path]]]


def load(folder: Path, vllm: bool = False) -> Dict[str, Any]:
    """A complete run, exactly as it was regraded. Everything that can be recomputed from its items is."""
    return load_with_parity(folder, vllm)[0]


def load_as_found(folder: Path, vllm: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """A complete run, and what its regrade lacks as caveats. None when a regrade of this very report is there: it then has to agree, as for `load`.

    Refused as before: a regrade that gave other grades, and a run whose regrade found that the report contradicts its own saved
    files (`public_harness.failed_regrade`). Then the grades themselves are in doubt. A regrade that has not run, that is of another
    report, or that could not be done is a caveat: nothing shows the grades to be wrong, and the report is checked against itself.
    """
    try:
        report = lane._load(folder / "report.json")
    except (OSError, ValueError):
        raise lane.HarnessError("each folder needs a finished run") from None
    try:
        again = lane._load(folder / "rescore.json")
    except (OSError, ValueError):
        again = None
    failed = lane.failed_regrade(folder, report) if isinstance(report, dict) and "identity_sha256" in report else None
    if failed and failed["kind"] == lane.REGRADE_CONTRADICTED:
        raise lane.HarnessError("a run's regrade found that its report contradicts its saved files: %s" % failed["reason"])
    if isinstance(again, dict) and again.get("report_sha256") == lane._digest(report):
        check_parity(report, again, vllm)
        return report, []
    check_parity(report, None, vllm, regraded=False)
    name, words = (("regrade_could_not_run", "the offline regrade could not run (%s)" % failed["reason"]) if failed else
                   ("regrade_of_another_report", "the regrade in its folder is of another report") if again is not None else ("regrade_missing", "the offline regrade has not run"))
    return report, [{"caveat": name, "words": words + ", so its grades rest on the run's own grading alone"}]


def load_with_parity(folder: Path, vllm: bool = False) -> Tuple[Dict[str, Any], Optional[bool]]:
    """Return the report and authors' parity from the same verified regrade. A caller whose rules know llama.cpp only gets no other run."""
    try:
        report, again = lane._load(folder / "report.json"), lane._load(folder / "rescore.json")
    except (OSError, ValueError):
        raise lane.HarnessError("each folder needs a finished run and its regrade; run `rescore` first") from None
    return report, check_parity(report, again, vllm)


def check_parity(report: Report, again: Optional[Mapping[str, Any]], vllm: bool = False, *, regraded: bool = True) -> Optional[bool]:
    """Validate a report and its offline regrade, also when read from a server packet.

    `regraded=False` checks the report against itself alone and ignores `again`. Only a caller that says beside its result that the
    run was not regraded may ask for that (`load_as_found`).
    """
    if report.get("report_version") != lane.REPORT_VERSION or report["state"] != "complete":
        raise lane.HarnessError("only complete runs can be compared")
    steps = report["identity"].get(lane.ESCALATION) if isinstance(report.get("identity"), dict) else None
    if (isinstance(steps, dict) and steps.get("escalates")) or "rung" in report["identity"]:
        # Its items hold replies under several limits and from several servers, and the checks below know one of each.
        raise lane.HarnessError("a run with escalating reply limits, or one rung of it, cannot be compared question by question yet")
    if regraded and (not isinstance(again, dict) or again.get("report_sha256") != lane._digest(report)):
        raise lane.HarnessError("the report is not the one that was regraded; run `rescore` again")
    # A matching digest binds the files but cannot resolve conflicting top-level labels.
    for document, other_kind in ((report, "rescore_version"), *([(again, "report_version")] if regraded else [])):
        if (other_kind in document or "compare_version" in document or "curve_check_version" in document
                or document.get("publishable", False) is not False or document.get("stopped_by") is not None
                or document.get("server_failure")):
            raise lane.HarnessError("the run or regrade contains conflicting document or completion labels")
    if provenance.nonmeasurement(report) or (regraded and provenance.nonmeasurement(again)):
        raise lane.HarnessError("the run or regrade contains conflicting evidence labels")
    if _on_vllm(report) and not vllm:
        raise lane.HarnessError(_NOT_ON_VLLM)
    server = report["identity"].get("server")
    problem = kv_cache.recorded_problem(report) if isinstance(server, dict) else None
    if problem:
        raise lane.HarnessError(problem)
    if _on_vllm(report):
        problem = on_vllm.report_problem(report, lane.load_panel(report["identity"]["panel_id"]))
        if problem:
            raise lane.HarnessError("the report of a run on Runner's vLLM container contradicts itself: " + problem)
        if "compute_dtype" not in report["reported_server"]:
            raise lane.HarnessError("an older Runner made this run and did not record which number type vLLM computed in. `rescore` still takes it, a comparison needs a new run")
    elif report["evidence_tier"] == "managed_local_run":
        if not isinstance(server, dict) or server.get("mode") != "managed":
            raise lane.HarnessError("a managed run requires a managed server in the recorded settings")
        # Matching malformed values cannot establish a shared runtime.
        if "beside_binary_sha256" in server:
            digest = server["beside_binary_sha256"]
            if not isinstance(digest, str) or not lane._SHA256.fullmatch(digest):
                raise lane.HarnessError("invalid managed server library digest")
        _check_server_counts(report["identity"], report.get("reported_server"))
        _check_managed_launch(report)
        _check_managed_attempts(report)
    panel = lane.load_panel(report["identity"]["panel_id"])
    metrics, items = lane.METRICS[panel["benchmark"]], report["items"]
    if report["identity_sha256"] != lane._digest(report["identity"]) or report["identity"]["panel_sha256"] != lane._digest(panel):
        raise lane.HarnessError("a run's settings or panel are not the recorded ones")
    _check_protocol(report)
    if any(item.get("status") == "graded" and not _ITEM_FIELDS <= item.keys() for item in items):
        raise lane.HarnessError("an older Runner made this report and left out what a comparison needs; run it again")
    cap = None if panel["benchmark"] in lane.MANY_REPLIES else report["identity"]["limits"]["output_tokens_per_item"]
    lost = sum(item.get("status") in ("ungraded", "missing") for item in items)
    if lost and [item["item_id"] for item in items] == panel["item_ids"]:  # such a run can have a score, and still not be paired
        raise lane.HarnessError("a run has %d of %d questions without a grade. Its score counts them as not right, but a comparison pairs every question with itself "
                                "and needs a grade on both sides" % (lost, len(items)))
    if [item["item_id"] for item in items] != panel["item_ids"] or not all(
            item["status"] == "graded" and _valid_reply(item, cap) and all(_valid(item["scores"].get(name), name) for name in metrics) for item in items):
        raise lane.HarnessError("a run does not hold one valid grade for every question, in the panel's order")
    if not evidence.same(lane.summarize(items, metrics), report["summary"]):
        raise lane.HarnessError("a run's summary does not match its items")
    if "observed" in report:  # older reports have none, and it can be worked out from the same items
        problem = evidence.observed_problem(report, metrics, lane._NON_BINARY, multi_timing=lane.MULTI_TIMING.get(panel["benchmark"]))
        if problem:
            raise lane.HarnessError("a run cannot be compared: " + problem)
    return _check_regrade(again, report, panel["benchmark"], metrics) if regraded else None


def _check_server_counts(identity: Mapping[str, Any], seen: Any) -> None:
    """Check each managed run independently. Only require settings the identity records."""
    if seen is None:
        seen = {}
    if not isinstance(seen, dict):
        raise lane.HarnessError("invalid managed server counts")
    for key, minimum in (("slots", 1), ("context_tokens_per_slot", 1), ("gpu_layers_offloaded", 0), ("gpu_layers_total", 0)):
        value = seen.get(key)
        if value is not None and (type(value) is not int or value < minimum):
            raise lane.HarnessError("invalid managed server count: " + key)
    if seen.get("slots") is not None and seen["slots"] > lane.documents.MAX_CONCURRENCY:
        raise lane.HarnessError("managed server slots exceed the benchmark concurrency limit")
    offloaded, total = seen.get("gpu_layers_offloaded"), seen.get("gpu_layers_total")
    if offloaded is not None and total is not None and offloaded > total:
        raise lane.HarnessError("managed server count exceeds the model's total layers")

    server = identity["server"]
    if "context_tokens" in server:
        context = server["context_tokens"]
        if type(context) is not int or not 512 <= context <= 1_048_576 or seen.get("context_tokens_per_slot") != context:
            raise lane.HarnessError("context_tokens_per_slot does not confirm the requested context_tokens")
    if "concurrency" in identity:
        slots = identity["concurrency"]
        if type(slots) is not int or not 1 <= slots <= lane.documents.MAX_CONCURRENCY or seen.get("slots") != slots:
            raise lane.HarnessError("server slots do not confirm the requested concurrency")
    if "gpu_layers" in server:
        requested = server["gpu_layers"]
        if type(requested) is not int or not 0 <= requested <= 999:
            raise lane.HarnessError("invalid requested gpu_layers")
        if requested and (not offloaded or not total or offloaded < min(requested, total)):
            raise lane.HarnessError("the server did not confirm the requested gpu_layers")


def _check_managed_launch(report: Report) -> None:
    """The writer records a redacted command. Check it using the same argument builder."""
    identity, launch = report["identity"], report.get("requested_server")
    if launch is None and report.get("model_label") is None:
        return
    model = identity.get("model")
    label = model.get("label") if isinstance(model, dict) else None
    if not isinstance(label, str) or not label or report.get("model_label") not in (None, label):
        raise lane.HarnessError("the model label disagrees with the managed run")
    if launch is None:
        return
    port, server = identity.get("port"), identity["server"]
    if type(port) is not int or not 1 <= port <= 65535 or not {"context_tokens", "gpu_layers"} <= server.keys():
        raise lane.HarnessError("cannot verify the managed server launch")
    # The recorded arguments use total context. The identity uses context per slot.
    slots = identity.get("concurrency") or report["reported_server"].get("slots") or 1
    request = {"model": {"label": label, "path": "<model>"}, "server": {**server, "binary": "<llama-server>"}}
    if launch != {"arguments": lane.server_command(request, port, slots)}:
        raise lane.HarnessError("the recorded server launch disagrees with the managed run")


def _check_managed_attempts(report: Report) -> None:
    """Compare explicit observations without attributing replies to preflight refusals."""
    seen = dict(report.get("reported_server") or {})
    attempts = report.get("attempts", [])
    if not isinstance(attempts, list) or not all(isinstance(a, dict) for a in attempts):
        raise lane.HarnessError("invalid managed attempts")
    if attempts and "outcome" in attempts[-1] and attempts[-1]["outcome"] != "finished":
        raise lane.HarnessError("the last attempt contradicts the run's complete state")
    for attempt in attempts:
        observed = attempt.get("server")
        if observed is None:
            continue
        logged = attempt.get("server_logged")
        generated = isinstance(logged, dict) and logged.get("generations")
        if attempt is not attempts[-1] and not attempt.get("asked") and not generated:
            continue
        if not isinstance(observed, dict):
            raise lane.HarnessError("invalid server observation on a managed attempt")
        for key in (*lane._SERVER_IDENTITY, "engine"):
            value = observed.get(key)
            if value is None:
                continue
            if seen.get(key) is not None and (type(value) is not type(seen[key]) or value != seen[key]):
                raise lane.HarnessError("server observations disagree across attempts: " + key)
            seen[key] = value
    if seen != (report.get("reported_server") or {}):
        _check_server_counts(report["identity"], seen)


def _valid_reply(item: Mapping[str, Any], cap: Optional[int]) -> bool:
    """Check the receipt against the writer's rules before trusting the cut-off and thinking counts."""
    if item["model_reply"] is not True or any(type(item[key]) is not bool for key in ("hit_token_cap", "empty_answer", "inline_think_tag")):
        return False
    if type(item["reasoning_characters"]) is not int or item["reasoning_characters"] < 0:
        return False
    if cap is None:  # Conversation and problem totals can span several replies.
        return True
    tokens, stop = item["output_tokens"], item.get("finish_reason")
    return (type(tokens) is int and 0 < tokens <= cap and stop in lane._ANSWERED
            and item["hit_token_cap"] == lane.cut_off(stop, tokens, cap))


def _check_protocol(report: Report) -> None:
    """A shared mismatch survives pairwise checks. Rebuild each run's effective settings first."""
    identity = report["identity"]
    protocol, sampler = identity.get("protocol"), identity.get("sampler")
    if not isinstance(protocol, str) or protocol not in lane.PROTOCOLS:
        raise lane.HarnessError("unknown generation protocol")
    if lane.PROTOCOLS[protocol]["sampler"] is None:  # the makers' sampler, quoted in the request
        lane._check_sampler(sampler)
    elif sampler is not None:
        raise lane.HarnessError("the paired protocol does not take a sampler")
    thinking = report.get("thinking")
    expected = lane.THINKING_REQUESTED[lane.PROTOCOLS[protocol]["thinking"]]
    if not isinstance(thinking, dict) or thinking.get("requested") != expected:
        raise lane.HarnessError("the requested thinking mode contradicts the protocol")
    # With no switch sent, the engine chose the state. A managed server shows which before the first question.
    if lane.PROTOCOLS[protocol]["thinking"] is None and report["evidence_tier"] == "managed_local_run" \
            and (report.get("reported_server") or {}).get("prompt_without_switch") not in lane.PROMPT_WITHOUT_SWITCH:
        raise lane.HarnessError("no thinking switch was sent and the server did not show what the prompt then looks like, so the state of this run is not established")
    if not isinstance(identity.get("generation"), dict):
        raise lane.HarnessError("the run has no generation settings")
    seed = _seed(report)
    if not 1 <= seed <= lane.MAX_SEED or (seed != lane.SEED and lane.sampler(identity)["temperature"] == 0):
        raise lane.HarnessError("the seed contradicts the generation protocol")
    limits = identity.get("limits")
    for name in ("output_tokens_per_item", "request_timeout_seconds"):
        low, high = lane.LIMITS[name]
        value = limits.get(name) if isinstance(limits, dict) else None
        if type(value) is not int or not low <= value <= high:
            raise lane.HarnessError("invalid generation limit: " + name)
    if "prompt_cache" in identity and type(identity["prompt_cache"]) is not bool:
        raise lane.HarnessError("invalid prompt cache setting")
    generated = lane.generation_config({**identity, "seed": seed})
    if lane._digest(generated) != lane._digest(identity["generation"]):
        raise lane.HarnessError("generation settings contradict the recorded protocol, sampler or limits")


def _check_regrade(again: Mapping[str, Any], report: Report, benchmark: str, metrics: Sequence[str]) -> Optional[bool]:
    """Mirror rescore's parity contract. A top-level flag alone cannot attest to the individual metrics."""
    items = report["items"]
    scorer = lane.load_pins()["scorers"].get(benchmark, {})
    official = "run_eval.py" in scorer.get("files", {})
    expected = {}
    for name in metrics:
        scores = [item["scores"][name] for item in items]
        # An integer expected value makes evidence.same reject floats, even within rounding tolerance.
        total = math.fsum(scores) / len(items) if name in lane._CONTINUOUS else int(sum(scores))
        expected[name] = {"run": total, "harness_regrade_mismatches": []}
        if official:
            expected[name].update(authors_scorer=total, authors_scorer_mismatches=[])
    if (again.get("rescore_version") != lane.RESCORE_VERSION or again.get("model_server_used") is not False
            or again.get("identity_sha256") != report["identity_sha256"] or not evidence.same(len(items), again.get("items"))
            or again.get("harness_regrade_identical") is not True or not evidence.same(expected, again.get("metrics"))
            or again.get("authors_scorer_commit") != (scorer["commit"] if official else None)
            or again.get("authors_scorer_identical") is not (True if official else None)):
        raise lane.HarnessError("a run's regrade is missing or disagrees with it")
    return again.get("authors_scorer_identical")


def _valid(score: Any, metric: str) -> bool:
    if metric == lane.scicode.STEPS:  # a count. Its steps are checked through the summary.
        return type(score) is int and score >= 0
    return type(score) in (int, float) and (0 <= score <= 1 if metric in lane._CONTINUOUS else score in (0, 1))


def _settings(report: Report, free: Collection[str]) -> Dict[str, Any]:
    """The recorded settings without the ports and without what is free to differ."""
    identity = json.loads(json.dumps(report["identity"]))
    for path in ("port", "customer.port", *free):
        *where, last = path.split(".")
        node = identity
        for key in where:
            node = node.get(key) or {}
        node.pop(last, None)
    return identity


def _on_vllm(report: Report) -> bool:
    """Either sign is enough. Whether both are there is checked with the report."""
    server = report["identity"].get("server")
    return report.get("engine") == "vllm" or isinstance(server, dict) and server.get("mode") == lane._VLLM


def unfair(first: Report, second: Report, free: Collection[str] = _OTHER_FILE) -> Optional[str]:
    """What else differs, so that a difference in answers would not be about what is free to differ."""
    vllm = _on_vllm(first)
    if vllm != _on_vllm(second):
        return "only one of them ran on Runner's vLLM container, so the engine differs too"
    if vllm and "model" in free:
        free = (*free, "server.format")  # it says how the model's own files store the weights
    one, two = _settings(first, free), _settings(second, free)
    other = sorted(key for key in set(one) | set(two) if one.get(key) != two.get(key))
    if other:
        return "the runs also differ in: " + ", ".join(other)
    if "model" not in free and not one["model"].get("files" if vllm else "sha256"):
        return "nothing proves that they used the same model file"
    if first["evidence_tier"] != second["evidence_tier"]:
        return "one server was managed and the other was not"
    if vllm:
        told = on_vllm.unlike(first, second)
        return "the servers reported different values for: " + ", ".join(told) if told else None
    seen = [report.get("reported_server") or {} for report in (first, second)]
    told = [key for key in ("build", "chat_template_sha256", "context_tokens_per_slot", "slots", "gpu_layers_offloaded", "gpu_layers_total") if seen[0].get(key) != seen[1].get(key)]
    # Without a switch the server decides what the prompt looks like, so that is part of the setup too.
    if (first.get("thinking") or {}).get("requested") == lane.THINKING_REQUESTED[None] and seen[0].get("prompt_without_switch") != seen[1].get("prompt_without_switch"):
        told.append("prompt_without_switch")
    return "the servers reported different values for: " + ", ".join(told) if told else None


def spots(report: Report) -> List[Dict[str, Any]]:
    """What a run's own counts show against it, each with a name, the count where there is one, and a sentence.

    A run that sent no thinking switch asked for nothing, so no amount of thinking contradicts it:
    neither thinking rule applies. How many replies hold thinking is reported and never judged.
    """
    summary, found = report["summary"], []
    benchmark = lane.load_panel(report["identity"]["panel_id"])["benchmark"]
    unit = {"scicode": "problems", lane.bfcl.BENCHMARK: "conversations", lane.tau2.BENCHMARK: "conversations"}.get(benchmark, "replies")

    def add(name: str, count: Optional[int], words: str) -> None:
        found.append({"caveat": name, **({} if count is None else {"items": count, "of": summary["scheduled"]}), "words": words})

    if report["evidence_tier"] != "managed_local_run":
        add(UNMANAGED, None, "the server was not started by Runner, so its model file and settings are unproven")
    if summary["empty_answers"] > MAX_CUT_OFF * summary["scheduled"]:
        add(EMPTY, summary["empty_answers"], "%d of %d %s %s" % (summary["empty_answers"], summary["scheduled"], unit,
                                                                 "were empty" if unit == "replies" else "had an empty reply"))
    if summary["hit_token_cap"] > MAX_CUT_OFF * summary["scheduled"]:
        add(CUT_OFF, summary["hit_token_cap"], "%d of %d %s were cut off" % (summary["hit_token_cap"], summary["scheduled"], unit))
    if report["thinking"]["requested"] == "off" and summary["items_with_reasoning"] > MAX_STRAY_THINKING * summary["scheduled"]:
        add(STRAY_THINKING, summary["items_with_reasoning"], "thinking was off, yet %d of %d %s hold some" % (summary["items_with_reasoning"], summary["scheduled"], unit))
    if report["thinking"]["requested"] == "on" and not summary["items_with_reasoning"]:
        add(NO_THINKING, 0, "thinking was on, yet no reply holds any")
    return found


def weak_spots(report: Report) -> List[str]:
    """Why this run cannot carry a verdict, whatever its scores are, by the rules of a comparison that was not asked for caveats."""
    return [spot["words"] for spot in spots(report)]


def _seed(report: Report) -> int:
    seed = (report["identity"].get("generation") or {}).get("seed")
    if type(seed) is not int:
        raise lane.HarnessError("a run does not say which seed it used; run it again")
    return seed


def _replies(report: Report) -> List[str]:
    return [item["reply_sha256"] for item in report["items"]]


def _drawn(report: Report) -> List[Tuple[Any, ...]]:
    """What another draw would change: the answer, its length or the thinking before it."""
    return [(item["reply_sha256"], item["output_tokens"], item["reasoning_characters"]) for item in report["items"]]


def _attempt_starts(report: Report, seen: Collection[int] = ()) -> Tuple[int, ...]:
    """A retry may start in the same second. Two independent runs cannot share a start."""
    attempts = report.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise lane.HarnessError("missing attempt start times")
    started = tuple(a.get("started_unix") if isinstance(a, dict) else None for a in attempts)
    if any(type(t) is not int or not 0 < t <= sys.float_info.max for t in started):
        raise lane.HarnessError("invalid attempt start time")
    if any(t in seen for t in started):
        raise lane.HarnessError("these are copies of one run, or share replies from one attempt")
    if started != tuple(sorted(started)):
        raise lane.HarnessError("decreasing attempt start times")
    return started


def _no_shared_attempt(reports: Sequence[Report]) -> None:
    seen: set = set()
    for report in reports:
        seen.update(_attempt_starts(report, seen))


def _attempt_times(report: Report, *, allow_missing: bool = False) -> List[float]:
    """Validate even a partial time record before treating the cost as unknown."""
    minimum, maximum = lane.LIMITS["wall_seconds"]
    limit = report["identity"]["limits"].get("wall_seconds", maximum)
    if type(limit) is not int or not minimum <= limit <= maximum:
        raise lane.HarnessError("invalid wall time limit")
    attempts = report["attempts"]
    times = [a["wall_seconds"] for a in attempts if "wall_seconds" in a]
    if any(type(t) not in (int, float) or not 0 <= t <= limit for t in times) or attempts[-1].get("wall_seconds") == 0:
        raise lane.HarnessError("invalid attempt wall time")
    if math.fsum(times) > limit:
        raise lane.HarnessError("attempts exceed the run's wall time limit")
    if len(times) != len(attempts):
        if allow_missing:
            return []
        raise lane.HarnessError("missing attempt wall time")
    return times


def _whole_run_seconds(reports: Sequence[Report]) -> float:
    """Each seed has its own wall budget. An interrupted try can have saved zero seconds."""
    return math.fsum(t for report in reports for t in _attempt_times(report))


def _only_cache_differs(first: Report, second: Report) -> bool:
    """True if the two runs are meant to differ in their KV cache types. Refuses a pair that cannot show what those types do."""
    asked = [report["identity"]["server"].get(kv_cache.FIELD) for report in (first, second)]
    if asked[0] == asked[1]:
        return False
    if None in asked:
        raise lane.HarnessError("these runs cannot be compared: only one of them names its KV cache types, so the other's are unproven")
    files = [report["identity"]["model"].get("sha256") for report in (first, second)]
    if not files[0] or files[0] != files[1]:
        raise lane.HarnessError("these runs cannot be compared: they differ in the model file and in the KV cache types, so no difference could be put down to either")
    return True


def _by_seed(sides: Mapping[str, Sequence[Report]], cache_types: bool = False) -> List[Tuple[Report, Report]]:
    """One (comparator, candidate) pair per seed. `cache_types` also allows one model file with other KV cache types."""
    runs = {name: {_seed(report): report for report in reports} for name, reports in sides.items()}
    for name, reports in sides.items():
        if len(runs[name]) != len(reports):
            raise lane.HarnessError("the %s has two runs with one seed; show the second as --repeat" % name)
        for report in reports[1:]:
            problem = unfair(reports[0], report, _OTHER_DRAW)
            if problem:
                raise lane.HarnessError("the %s's runs are not one setup: %s" % (name, problem))
    one, two = runs["comparator"], runs["candidate"]
    if one.keys() != two.keys():
        raise lane.HarnessError("runs are paired by seed, but the comparator used %s and the candidate %s" % (sorted(one), sorted(two)))
    pairs = [(one[seed], two[seed]) for seed in sorted(one)]
    for pair in pairs:
        problem = unfair(*pair)
        if cache_types and _only_cache_differs(*pair):
            single = lane.load_panel(pair[0]["identity"]["panel_id"])["benchmark"] not in lane.MANY_REPLIES
            problem = unfair(*pair, _OTHER_CACHE) or kv_cache.pair_problem(*pair, single)
        if problem:
            raise lane.HarnessError("these runs cannot be compared: " + problem)
    return pairs


def outcome(answer: Mapping[str, Any]) -> Tuple[str, Optional[bool]]:
    """(what was found, whether it is larger than the margin). The two are separate: a certain loss can be a small one."""
    if answer["verdict"] == "withheld":
        return "withheld", None
    low, high = answer["interval"] or (-math.inf, math.inf)
    # The verdict also carries the rule that a small panel of fractions can never be cleared.
    inside = answer["verdict"] == "no_damage_beyond_margin" and high < answer["margin"]
    larger = True if high < -answer["margin"] or low > answer["margin"] else False if inside else None
    found = {"gain": "improvement_detected", "loss": "loss_detected"}.get(answer["change_detected"])
    return found or ("equivalent_within_margin" if inside else "unresolved"), larger


def changes(before: evidence.Items, after: evidence.Items, metric: str, cut_off_counts: Optional[int] = None) -> Dict[str, List[float]]:
    """The change of every grade, by question: candidate minus comparator. `cut_off_counts` replaces it wherever either reply was cut off: -1 lost, 1 won."""
    if [item["item_id"] for item in before] != [item["item_id"] for item in after]:  # a pair of two questions would count as a change
        raise lane.HarnessError("the two sides do not hold the same questions in the same order")
    found: Dict[str, List[float]] = {}
    for a, b in zip(before, after):
        cut = a["hit_token_cap"] or b["hit_token_cap"]
        group = found.setdefault(str(a["item_id"]), [])
        if metric == lane.scicode.STEPS:
            # Every seed and step of a problem stays in one resampling group.
            steps = lane.scicode.step_changes([a], [b])[a["item_id"]]
            group.extend([cut_off_counts] * len(steps) if cut and cut_off_counts is not None else steps)
        else:
            group.append(cut_off_counts if cut and cut_off_counts is not None else b["scores"][metric] - a["scores"][metric])
    return found


def _judge(before: evidence.Items, after: evidence.Items, metric: str, margin: float, alpha: float, withheld: bool, cut_off_counts: Optional[int] = None) -> Dict[str, Any]:
    changed = changes(before, after, metric, cut_off_counts)
    if metric == lane.scicode.STEPS or metric in lane._CONTINUOUS or len(changed) < len(before):  # fractions, or several seeds: whole questions are resampled
        answer = paired.compare_groups(changed, margin, alpha)
    else:
        values = [change for (change,) in changed.values()]
        answer = paired.compare(values.count(1), values.count(-1), len(values), margin, alpha)
    if withheld:
        answer.update(verdict="withheld", change_detected=None)  # also not the "damage" a control has to show
    answer["outcome"], answer["larger_than_margin"] = outcome(answer)
    if metric not in lane._CONTINUOUS:
        answer["changed_items"] = sorted(item for item, values in changed.items() if any(values))
    return answer


def _three_ways(before: evidence.Items, after: evidence.Items, limit: int, *judged: Any, many_replies: bool = False, cut_off_much: bool = False) -> Dict[str, Any]:
    """As graded, then with every question that was cut off in either run counted as lost, and as won.

    Also where both were cut off, or both were wrong: more room could have changed either.
    `cut_off_much`: a side has more cut-off replies than a verdict may depend on. Then the result stands as graded if all three
    ways say the same, and is withheld if they do not. `cut_off_check` shows what each of the three says either way.
    """
    answer = _judge(before, after, *judged)
    cut = sum(a["hit_token_cap"] or b["hit_token_cap"] for a, b in zip(before, after))
    ways = {"as_graded": answer, **{name: _judge(before, after, *judged, counts) if cut else answer
                                    for name, counts in (("cut_off_counted_as_lost", -1), ("cut_off_counted_as_won", 1))}}
    depends = [name for name in _STATEMENTS if len({way[name] for way in ways.values()}) > 1]
    unit = "reply" if many_replies else "question"
    if cut_off_much and depends and answer["verdict"] != "withheld":
        answer = {**answer, "verdict": "withheld", "change_detected": None}  # a copy: `cut_off_check` keeps what was found as graded
        answer["outcome"], answer["larger_than_margin"] = outcome(answer)
        shown = ("difference", "interval", *_STATEMENTS)
        return {**answer, "budget_specific": True, "budget_label": "withheld: %s (%s)" % (CUT_OFF_DECIDES, " and ".join(depends)),
                "cut_off_check": {"cut_off_in_either": cut, **{name: {key: way[key] for key in shown} for name, way in ways.items()}}}
    if answer["verdict"] == "withheld":
        label = "withheld"
    elif depends:
        label = "budget-specific: %s holds only at the limit of %d output tokens per %s" % (" and ".join(depends), limit, unit)
    else:
        label = "at a limit of %d output tokens per %s; counting cut-off replies as lost or as won does not change the outcome" % (limit, unit)
    shown = ("difference", "interval", *_STATEMENTS)
    return {**answer, "budget_specific": None if answer["verdict"] == "withheld" else bool(depends), "budget_label": label,
            "cut_off_check": {"cut_off_in_either": cut, **{name: {key: way[key] for key in shown} for name, way in ways.items()}}}


def method_check(answer: Mapping[str, Any], questions: int, alpha: float) -> Dict[str, Any]:
    """How far to trust the statements and the plans of one metric, for exactly this many questions. Null means not computed, and says so."""
    margin, checked = answer["margin"], {"questions": questions, "margin": answer["margin"], "nominal_error_per_statement": alpha / 2}
    if "gains" not in answer:  # whole questions were resampled
        return {**checked, "worst_error": None, "worst_error_from": "not computed for these %d questions: their scores were resampled. docs/paired_difference.md has simulated cases, which guarantee nothing for other data" % questions,
                "plans": None}
    worst = paired.worst_errors(questions, margin, alpha)
    rate, real = paired.plausible_flip_rate(answer["gains"] + answer["losses"], questions), {}
    for place, plan in enumerate(("items_to_clear", "items_for_equivalence")):
        size = answer[plan]["if_nothing_really_changed"]
        chances = paired.chance_if_unchanged(size, rate, margin, alpha) if size else None
        real[plan] = chances[place] if chances else None
    return {**checked, "worst_error": dict(worst) if worst else None,
            "worst_error_from": "not computed for %d questions: over 1,000" % questions if not worst else
            "exact enumeration for %d questions over a grid of shares of changed answers up to 50%%, for questions drawn at random from one population. A fixed set of unequal questions can do worse, see docs/paired_difference.md. Not a proven maximum" % questions,
            "plans": {"method": "normal approximation", "aimed_at": 0.8, "assumed_share_of_changed_answers": rate, "exact_chance_if_nothing_really_changed": real}}


def _answers(before: evidence.Items, after: evidence.Items, metric: str) -> Dict[str, Any]:
    """Every answer lands in one of four groups, so a steady total cannot hide changes."""
    if metric == lane.scicode.STEPS or metric in lane._CONTINUOUS:
        return {"answers": None, "changed_share": None}
    right = [[item["scores"][metric] == 1 for item in items] for items in (before, after)]
    groups = evidence.both(*right, ("both_right", "both_wrong", "gained", "lost"))
    return {"answers": groups, "changed_share": (groups["gained"] + groups["lost"]) / len(before)}


def _reply_counts(before: evidence.Items, after: evidence.Items, many_replies: bool, *, repeat: bool = False) -> Dict[str, Any]:
    """A whole item's hash tells us that at least one reply changed, never how many."""
    changed = sum(a["reply_sha256"] != b["reply_sha256"] for a, b in zip(before, after))
    if not many_replies:
        return {"replies_that_differ": changed, **({} if repeat else {"replies_per_side": len(before)})}

    def count(items: evidence.Items) -> Optional[int]:
        if any(not isinstance(item.get("reply_tokens"), list) for item in items):
            return None  # older logs may have recorded only the total
        return sum(len(item["reply_tokens"]) for item in items)

    one, two = count(before), count(after)
    labels = ("original", "repeat") if repeat else ("comparator", "candidate")
    return {"items_per_side": len(before), "items_with_different_replies": changed,
            "reply_counts": {labels[0]: one, labels[1]: two}, "replies_per_side": one if one == two else None}


def _noise(repeat: Report, sides: Mapping[str, Sequence[Report]], metrics: Sequence[str], multi_timing: Optional[str]) -> Dict[str, Any]:
    """One side against its own repeat, so the reader sees how much changes when nothing was changed."""
    problems = []
    for name, reports in sides.items():
        problem = unfair(reports[0], repeat, _OTHER_DRAW)
        if problem:
            problems.append("%s: %s" % (name, problem))
            continue
        original = next((report for report in reports if _seed(report) == _seed(repeat)), reports[0])
        other_seed, changed = _seed(original) != _seed(repeat), _drawn(original) != _drawn(repeat)
        idle = other_seed and not changed  # then zero changes would pass for a steady model
        shows = ("nothing: another seed gave exactly the same replies, so the seed had no effect" if idle else "how much another draw changes" if other_seed
                 else "that this setup does not repeat itself: the same seed gave other replies" if changed
                 else "that the same seed gives the same replies, and nothing about another draw")
        return {"repeats": name, "seeds": [_seed(original), _seed(repeat)], "identity_sha256": repeat["identity_sha256"], "shows": shows,
                "weak_spots": weak_spots(repeat) + ([_IDLE_SEED] if idle else []), "items": len(repeat["items"]),
                **_reply_counts(original["items"], repeat["items"], multi_timing is not None, repeat=True),
                "metrics": {metric: {"answers": None, "changed_share": None} if idle else _answers(original["items"], repeat["items"], metric) for metric in metrics},
                "side_by_side": evidence.side_by_side(original["items"], repeat["items"], multi_timing=multi_timing)}
    raise lane.HarnessError("the repeat is not the same setup as either side (%s)" % "; ".join(problems))


def _analysis(*own: str) -> Dict[str, str]:
    """Which code worked this out. The runs record their own code separately."""
    return {"runner_version": __version__, "code_sha256": lane._digest([lane._sha256_file(Path(name)) for name in (
        __file__, evidence.__file__, provenance.__file__, paired.__file__, lane.__file__, kv_cache.__file__, *own)])}


def _document_rules(sides: Mapping[str, Sequence[Report]], before: evidence.Items, after: evidence.Items, limit: int, margin: float, alpha: float,
                    weak: Dict[str, List[str]]) -> Tuple[Any, List[str], Tuple[str, ...]]:
    """Multiple choice with a fixed reader: unreadable replies and a guessing model must not pass for "no damage". Adds to `weak`."""
    documents = lane.documents
    for name, reports in sides.items():
        weak[name] += [spot for report in reports for spot in documents.unread(report["items"])]
    judged, (metric,) = documents.as_judged(before, after), lane.METRICS[documents.BENCHMARK]
    if _three_ways(*judged, limit, metric, margin, alpha, any(weak.values()))["verdict"] == "no_damage_beyond_margin":
        weak["comparator"] += [spot for report in sides["comparator"] for spot in documents.guessing(
            report["summary"]["scores"][metric], len(report["items"]), lane.load_panel(report["identity"]["panel_id"])["same_letter_passes"], margin)]
    return judged, [*NOTES, *documents.NOTES], (documents.__file__,)


def _cache(sides: Mapping[str, Sequence[Report]], notes: List[str]) -> Dict[str, Any]:
    """What the output says about KV cache types. Nothing for runs that name none, so their comparisons keep their exact fields."""
    told = {name: reports[0].get(kv_cache.FIELD) for name, reports in sides.items()}
    if None in told.values():
        return {"notes": notes}
    differs = told["comparator"]["requested"] != told["candidate"]["requested"]
    splits = [side["effective"]["graph_splits"] for side in told.values()]
    more = [CACHE_NOTE] if differs else []
    if differs and splits[0] != splits[1]:
        more.append("The servers cut their work into different numbers of parts (%s and %s), so part of one run may have used another device." % tuple(splits))
    files = [reports[0]["identity"]["model"].get("sha256") for reports in sides.values()]
    # Null: one model file with one pair of types on both sides, so nothing was changed on purpose.
    what = kv_cache.FIELD if differs else "model_file" if not files[0] or files[0] != files[1] else None
    return {"notes": [*notes, *more], "differs_in": what, kv_cache.FIELD: told}


def cache_records(sides: Mapping[str, Report]) -> Dict[str, Any]:
    """For checks of one setup: each side's KV cache record, if the runs name their types. Otherwise nothing, so other outputs keep their exact fields."""
    told = {name: report.get(kv_cache.FIELD) for name, report in sides.items()}
    return {kv_cache.FIELD: told} if any(told.values()) else {}


def compare(comparator: Sequence[Report], candidate: Sequence[Report], margin: float, alpha: float = 0.05, repeat: Optional[Report] = None,
            cache_types: bool = False, vllm: bool = False, with_caveats: bool = False) -> Dict[str, Any]:
    """Candidate minus comparator for every metric of the panel. Each side has one run per seed.

    Unless `cache_types` is set, anything but another model file is refused, as before: callers that judge model files or builds rely on that.
    Without `vllm`, so are runs on Runner's vLLM container.
    `with_caveats` withholds a verdict only where the number itself is in doubt: a server that Runner did not start, two seeds with
    the same replies, a document panel's own rules, and cut-off replies that decide the verdict. Many empty or cut-off replies whose
    counting changes nothing, thinking that was switched off and is there, and thinking that was switched on and is not, are then
    listed in `caveats` beside a verdict that stands. Without it every one of them withholds, as before.
    """
    if not vllm and any(map(_on_vllm, [*comparator, *candidate, *([repeat] if repeat else [])])):
        raise lane.HarnessError(_NOT_ON_VLLM)
    if any(_on_vllm(report) and report["identity"]["protocol"] != on_vllm.PROTOCOL for report in [*comparator, *candidate, *([repeat] if repeat else [])]):
        raise lane.HarnessError("two runs on Runner's vLLM container are compared under %s only" % on_vllm.PROTOCOL)
    sides = {"comparator": comparator, "candidate": candidate}
    pairs = _by_seed(sides, cache_types)
    _no_shared_attempt([*comparator, *candidate, *([repeat] if repeat else [])])
    identity = pairs[0][0]["identity"]
    benchmark = lane.load_panel(identity["panel_id"])["benchmark"]
    multi_timing = lane.MULTI_TIMING.get(benchmark)
    many_replies = multi_timing is not None
    metrics, limit = lane.METRICS[benchmark], identity["limits"]["output_tokens_per_item"]
    found = {name: [(report, spot) for report in reports for spot in spots(report)] for name, reports in sides.items()}
    weak = {name: ["seed %d: %s" % (_seed(report), spot["words"]) if len(pairs) > 1 else spot["words"] for report, spot in told if not with_caveats or spot["caveat"] == UNMANAGED]
            for name, told in found.items()}
    noted = {name: [{**spot, **({"seed": _seed(report)} if len(pairs) > 1 else {})} for report, spot in told if spot["caveat"] != UNMANAGED] for name, told in found.items()}
    cut_off_much = with_caveats and any(spot["caveat"] == CUT_OFF for told in noted.values() for spot in told)
    for name, reports in sides.items():
        if len({tuple(_drawn(report)) for report in reports}) < len(reports):
            weak[name].append(_IDLE_SEED)
    # The same question and seed stand at the same place in both lists.
    before, after = ([item for pair in pairs for item in pair[side]["items"]] for side in (0, 1))
    noise = _noise(repeat, sides, metrics, multi_timing) if repeat else None
    judged, notes, own = (before, after), NOTES, ()
    if benchmark == lane.documents.BENCHMARK:  # the rules are in its own module
        judged, notes, own = _document_rules(sides, before, after, limit, margin, alpha, weak)
    engine: Dict[str, Any] = {}
    if _on_vllm(pairs[0][0]):  # the one protocol that is compared there is greedy, so each side is one run
        engine["vllm"], more = on_vllm.compared(*pairs[0])
        notes, own = [*notes, *more], (*own, on_vllm.__file__, on_vllm.vllm.__file__)
    results = {}
    for metric in metrics:
        totals = {name: math.fsum(item["scores"][metric] for item in items) for name, items in (("comparator", before), ("candidate", after))}
        answer = _three_ways(*judged, limit, metric, margin, alpha, any(weak.values()), many_replies=many_replies, cut_off_much=cut_off_much)
        results[metric] = {
            **answer, **_answers(before, after, metric),
            "method_check": method_check(answer, len(before) // len(pairs), alpha),
            "changed_share_in_repeat": noise["metrics"][metric]["changed_share"] if noise else None,
            **({"mean": {name: total / len(before) for name, total in totals.items()}} if metric in lane._CONTINUOUS else {"passed": totals})}
    models = [reports[0]["identity"]["model"] for reports in sides.values()]
    return {"compare_version": COMPARE_VERSION, "experimental": True, "publishable": False, "analysis": _analysis(*own), **_cache(sides, notes), **engine,
            **lane.diagnostic_mark(benchmark),
            "panel_id": identity["panel_id"], "protocol": identity["protocol"], **evidence.token_limit(limit, many_replies), "comparator": models[0], "candidate": models[1],
            "same_model_file": any(models[0].get(proof) and models[0][proof] == models[1].get(proof) for proof in ("sha256", "files")),
            "identity_sha256": {name: [report["identity_sha256"] for report in reports] for name, reports in sides.items()},
            **({"scicode": lane.scicode.comparison({"comparator": before, "candidate": after})} if lane.scicode.STEPS in results else {}),
            "margin": margin, "alpha": alpha, "weak_spots": weak, **({"caveats": noted} if with_caveats else {}),
            "items": len(before) // len(pairs), "seeds": [_seed(pair[0]) for pair in pairs],
            **_reply_counts(before, after, many_replies), "metrics": results,
            "observed": {name: evidence.observed(items, metrics, lane._NON_BINARY, limit, multi_timing=multi_timing)
                         for name, items in (("comparator", before), ("candidate", after))},
            "whole_run_seconds": {name: _whole_run_seconds(reports) for name, reports in sides.items()},
            "side_by_side": evidence.side_by_side(before, after, multi_timing=multi_timing), "repeat": noise}


def _reports(*sides: Folders, vllm: bool = False) -> List[List[Report]]:
    folders = [[Path(side)] if isinstance(side, (str, Path)) else list(map(Path, side)) for side in sides]
    every = [folder.resolve() for side in folders for folder in side]
    if len(set(every)) < len(every):
        raise lane.HarnessError("a run cannot be compared with itself; use a repeat")
    return [[load(folder, vllm) for folder in side] for side in folders]


def with_regrade_caveats(found: Dict[str, Any], lacking: Mapping[str, Sequence[Tuple[Report, Sequence[Mapping[str, Any]]]]]) -> Dict[str, Any]:
    """Add what `load_as_found` said about each side's regrades to the caveats of a comparison that was asked for them."""
    for name, loaded in lacking.items():
        found["caveats"][name] += [{**caveat, **({"seed": _seed(report)} if len(loaded) > 1 else {})} for report, told in loaded for caveat in told]
    return found


def run(comparator: Folders, candidate: Folders, margin: float, alpha: float, repeat: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Each side is one finished folder, or one per seed. A run whose regrade is missing or could not be done is compared, and `caveats` says so."""
    if not 0 < margin < 1 or not 0 < alpha < 1:
        raise lane.HarnessError("--margin and --alpha are fractions between 0 and 1")
    folders = [[Path(side)] if isinstance(side, (str, Path)) else list(map(Path, side)) for side in (comparator, candidate, [repeat] if repeat else [])]
    every = [folder.resolve() for side in folders for folder in side]
    if len(set(every)) < len(every):
        raise lane.HarnessError("a run cannot be compared with itself; use a repeat")
    one, two, again = ([load_as_found(folder, vllm=True) for folder in side] for side in folders)
    found = compare([report for report, _ in one], [report for report, _ in two], margin, alpha, again[0][0] if again else None, cache_types=True, vllm=True, with_caveats=True)
    if again:
        found["repeat"]["caveats"] = list(again[0][1])
    return with_regrade_caveats(found, {"comparator": one, "candidate": two})


def check_curve(longer: Union[str, Path], shorter: Union[str, Path]) -> Dict[str, Any]:
    """Does one point of a run's curve hold in a real run of the same setup with that point as its limit? Question by question.

    Only the shorter run's own limit was tried. Every lower point is worked out from both runs, so a difference there is one between two runs, and
    agreement there says nothing about a run with that limit. `beyond_these_questions` is what the tried point leaves open for other questions like these.
    """
    (long,), (short,) = _reports(longer, shorter)
    limits = [report["identity"]["limits"]["output_tokens_per_item"] for report in (long, short)]
    if limits[0] <= limits[1]:
        raise lane.HarnessError("the first run needs a larger output_tokens_per_item limit than the second")
    problem = unfair(long, short, _OTHER_LIMIT)
    if problem:
        raise lane.HarnessError("only the limit may differ: " + problem)
    _no_shared_attempt([long, short])
    results: Dict[str, Any] = {}
    benchmark = lane.load_panel(long["identity"]["panel_id"])["benchmark"]
    if benchmark in lane.MANY_REPLIES:
        raise lane.HarnessError("a per-reply token curve cannot be checked from totals over multiple replies")
    for metric in lane.METRICS[benchmark]:
        if metric == lane.scicode.STEPS or metric in lane._CONTINUOUS:
            results[metric] = None
            continue
        derived, real = (evidence.curve(report["items"], metric, limits[1]) for report in (long, short))
        differ = [str(a["item_id"]) for a, b in zip(long["items"], short["items"])
                  if evidence.within(a, metric, limits[1]) != evidence.within(b, metric, limits[1])]
        points = [{"tokens": a["tokens"], "longer_run": a["items"], "shorter_run": b["items"],
                   "items_that_differ": sum(evidence.within(one, metric, a["tokens"]) != evidence.within(two, metric, a["tokens"]) for one, two in zip(long["items"], short["items"]))}
                  for a, b in zip(derived, real)]
        results[metric] = {"holds_at_the_shorter_limit": not differ, "items_that_differ": differ,
                           "beyond_these_questions": {"tokens": limits[1], "share_that_could_differ": bounds.wilson_score_upper_bound(len(differ), len(long["items"]), 0.95),
                                                      "questions": len(long["items"]), "method": "upper end of a 95% Wilson interval", "assumes": _CURVE_ASSUMES},
                           "correct_and_finished_within_tokens": points}
    return {"curve_check_version": CURVE_CHECK_VERSION, "experimental": True, "publishable": False, "analysis": _analysis(bounds.__file__), **lane.diagnostic_mark(benchmark), "panel_id": long["identity"]["panel_id"],
            "model": long["identity"]["model"], "limits": {"derived_from": limits[0], "real": limits[1]}, "items": len(long["items"]),
            "scope": "Only the point at %d tokens was tried as a real limit. The lower points are worked out from both runs. They show how the two runs differ, not what a run with such a limit would do." % limits[1],
            **cache_records({"longer": long, "shorter": short}),
            "weak_spots": {"longer": weak_spots(long), "shorter": weak_spots(short)},
            "replies_that_differ": sum(a != b for a, b in zip(_replies(long), _replies(short))), "metrics": results}
