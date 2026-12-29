"""Experimental, offline: how many simultaneous requests stayed responsive on this machine?

Reads one local session file of timestamped request waves for one exact model file and reports, for each prompt size
and cache condition, which tested numbers of simultaneous requests met the limits declared in that session file. A
wave is a group of identical requests meant to be sent at one instant; each request's time to first visible answer
text is measured from that intended send time, so client lag and queueing count against it. Overlap is proven from
the recorded timestamps, in the client's view; the timings never show which requests held a server slot. Cold prompts
and verified prompt reuse are separate series and are never pooled, and a reuse level counts only when every
completed request reused the whole shared prefix.

It reports the highest tested level that met the limits and, only when the next tested level missed them, that the
boundary lies between the two. A level where more requests were receiving output at one instant than the declared
server slots contradicts that declaration and is withheld. It never extrapolates beyond or between tested levels,
never states a capacity or a hardware fit, and never drops a failed request or an extra wave from a level. It never loads a model, measures
anything, reads prompts or answers, or contacts a service. Answer quality is always reported as unknown.

    python -m infergrade.workload_capacity SESSION.json [--json]

Exit status: 0 result printed (including failing and unresolved levels), 2 invalid or unreadable input.
The input format is what the checks below accept. tests/test_workload_capacity.py builds complete sessions.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

# The strict-JSON and identity conventions of the document-chat timing format, reused unchanged.
from infergrade.file_choice import (InputError, LABEL, SAFE, SHA256, _constant, _only, _pairs, _positive_int,
                                    _reject, _safe)

FORMAT = "infergrade.experimental.concurrent_waves.v0"
MAX_BYTES = 8 << 20
MAX_SECONDS = 3600
MIN_WAVES = 3
MAX_WAVES_PER_LEVEL = 20
MAX_CONCURRENCY = 256
MAX_LEVELS = 16
MAX_SERIES = 16
MAX_WAVES = 5000
MAX_REQUESTS = 200000
MAX_CONTEXT_TOKENS = 1 << 22
MAX_OUTPUT_TOKENS = 1 << 20
MAX_DISPATCH_SKEW_S = Fraction(10)
MIN_QUANTILE = Fraction(1, 2)
CACHES = ("cold", "reuse")
FAILURES = ("timeout", "no_visible_text", "failed")
OUTCOMES = ("completed",) + FAILURES
OUTCOME_TEXT = {"timeout": "timed out", "no_visible_text": "showed no visible text", "failed": "ended in an error"}
CONDITIONS = ("machine", "runtime", "backend", "generation", "server_slots", "observed_context_per_sequence_tokens")
TEXT_CONDITIONS = ("machine", "runtime", "backend", "generation")
COMPLETED_FIELDS = ("first_visible_at_s", "done_at_s", "prompt_processed", "prompt_reused", "output_tokens")
STATUS_TEXT = {"pass": "met limits", "fail": "missed limits", "insufficient": "too few waves",
               "invalid": "invalid", "unverified": "cache unverified", "not_run": "not run"}
WAVE_PROBLEMS = ("request_count", "identity_mismatch", "dispatch_skew", "no_overlap", "request_mismatch",
                 "slot_contradiction")
SYNTHETIC_MARK = "Synthetic accounting check, not a measurement"
QUALITY = "Answer quality unknown: these are waits and failure counts only, not a judgment of the answers."
PROVENANCE = "Read from one local session file. Not independently verified."
SCOPE = (
    "A level is a number of identical requests dispatched together. Each stands for one person waiting at that "
    "moment with this prompt size. Real users arrive at different times, with different histories and reply lengths.",
    "The highest level that met the limits is the highest tested level, not a maximum. Levels between and above the "
    "tested ones were not measured, and nothing is extrapolated to them.",
    "Cold prompts and verified prompt reuse are separate series and are never pooled. A reuse level counts only when "
    "the runtime reported reusing the whole shared prefix in every completed request; partial or one-token reuse is a "
    "different workload and leaves the level unverified. Wave output tok/s is throughput across the whole wave: it "
    "can rise while each person waits longer.",
    "In flight and receiving are the client's view: in flight runs from sending a request until the client saw it "
    "end, receiving from its first visible text until then. Neither is the server's slot use: a request in flight may "
    "still be waiting for a slot, and the client sees text and ends only after the server sent them. More requests "
    "receiving at once than the declared server slots contradicts that setting, so such a level is withheld.",
    "One request at a time says nothing about simultaneous users. An agent calling the model step by step is one "
    "serial user. Several agents at once are simultaneous users with different histories, not measured here.",
    "Waits and failures only: nothing about memory headroom or other work on this machine.",
)


# --------------------------------------------------------------------------------------------------------------------
# Input


def load(raw: bytes) -> Dict[str, Any]:
    """Strict JSON: size cap, UTF-8, no duplicate keys, no NaN/Infinity, object at the top level."""
    if len(raw) > MAX_BYTES:
        raise InputError("the session file is larger than 8 MiB")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant)
    except InputError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise InputError("the session file is not valid UTF-8 JSON") from None
    if not isinstance(data, dict):
        raise InputError("the session must be a JSON object")
    return data


def _int(value: Any, where: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        _reject(where, "must be an integer from %d to %d" % (low, high))
    return value


def _exact(value: Any, where: str, positive: bool = False, high: Fraction = Fraction(MAX_SECONDS)) -> Fraction:
    """A number of seconds as the exact decimal recorded (0.1 is 1/10), so limits are met or missed exactly."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            (isinstance(value, float) and not math.isfinite(value)):
        _reject(where, "must be a number")
    exact = Fraction(repr(value)) if isinstance(value, float) else Fraction(value)
    if exact < 0 or exact > high or (positive and exact == 0):
        _reject(where, "must be %s and at most %s" % ("greater than 0" if positive else "at least 0", high))
    return exact


def _quantile(value: Any, where: str) -> Fraction:
    q = _exact(value, where, positive=True, high=Fraction(1))
    if q < MIN_QUANTILE:
        _reject(where, "must be from 0.5 to 1 (1 means every request)")
    return q


def _validate_plan(plan: Any) -> Dict[str, Any]:
    plan = _only(plan, "plan", ("waves_per_level", "output_tokens", "series"))
    waves = plan["waves_per_level"]
    if type(waves) is not int or not MIN_WAVES <= waves <= MAX_WAVES_PER_LEVEL:
        _reject("plan.waves_per_level", "must be an integer from %d to %d; fewer than %d waves cannot support a result"
                % (MIN_WAVES, MAX_WAVES_PER_LEVEL, MIN_WAVES))
    output = _int(plan["output_tokens"], "plan.output_tokens", 1, MAX_OUTPUT_TOKENS)
    series = plan["series"]
    if not isinstance(series, list) or not 1 <= len(series) <= MAX_SERIES:
        _reject("plan.series", "must list 1 to %d prompt sizes and cache conditions" % MAX_SERIES)
    by_key: Dict[Tuple[int, str], Dict[str, Any]] = {}
    ordered = []
    for i, s in enumerate(series):
        where = "plan.series[%d]" % i
        _only(s, where, ("context_tokens", "cache", "concurrency"), ("shared_prefix_tokens",))
        context = _int(s["context_tokens"], where + ".context_tokens", 1, MAX_CONTEXT_TOKENS)
        if s["cache"] not in CACHES:
            _reject(where + ".cache", "must be cold or reuse")
        if s["cache"] == "reuse":
            if "shared_prefix_tokens" not in s:
                _reject(where + ".shared_prefix_tokens", "is required for reuse: the tokens each request may reuse")
            if context < 2:
                _reject(where + ".context_tokens", "must be at least 2 for reuse")
            shared = _int(s["shared_prefix_tokens"], where + ".shared_prefix_tokens", 1, context - 1)
        else:
            if "shared_prefix_tokens" in s:
                _reject(where + ".shared_prefix_tokens", "is not allowed for a cold series")
            shared = 0
        levels = s["concurrency"]
        if not isinstance(levels, list) or not 1 <= len(levels) <= MAX_LEVELS:
            _reject(where + ".concurrency", "must list 1 to %d levels" % MAX_LEVELS)
        for j, level in enumerate(levels):
            _int(level, "%s.concurrency[%d]" % (where, j), 1, MAX_CONCURRENCY)
        if any(a >= b for a, b in zip(levels, levels[1:])):
            _reject(where + ".concurrency", "levels must be strictly increasing")
        key = (context, s["cache"])
        if key in by_key:
            _reject(where, "repeats a prompt size and cache condition already planned")
        entry = {"context_tokens": context, "cache": s["cache"], "shared_prefix_tokens": shared,
                 "levels": list(levels)}
        by_key[key] = entry
        ordered.append(entry)
    return {"waves_per_level": waves, "output_tokens": output, "series": ordered, "by_key": by_key}


def _validate_request(r: Any, where: str, previous: Optional[Fraction]) -> Dict[str, Any]:
    _only(r, where, ("id", "dispatch_at_s", "outcome"), COMPLETED_FIELDS + ("end_at_s",))
    dispatch = _exact(r["dispatch_at_s"], where + ".dispatch_at_s")
    if previous is not None and dispatch < previous:
        _reject(where + ".dispatch_at_s", "must not be earlier than the previous request's (requests are numbered in "
                                       "dispatch order)")
    if r["outcome"] not in OUTCOMES:
        _reject(where + ".outcome", "must be one of " + ", ".join(OUTCOMES))
    out: Dict[str, Any] = {"id": r["id"], "dispatch": dispatch, "outcome": r["outcome"]}
    if r["outcome"] == "completed":
        for key in COMPLETED_FIELDS:
            if key not in r:
                _reject(where, "missing field %r for a completed request" % key)
        if "end_at_s" in r:
            _reject(where + ".end_at_s", "is only for requests that did not complete; use done_at_s")
        first = _exact(r["first_visible_at_s"], where + ".first_visible_at_s")
        done = _exact(r["done_at_s"], where + ".done_at_s")
        if not dispatch < first <= done:
            _reject(where, "needs dispatch_at_s < first_visible_at_s <= done_at_s")
        out.update(first_visible=first, done=done, end=done,
                   processed=_int(r["prompt_processed"], where + ".prompt_processed", 0, MAX_CONTEXT_TOKENS),
                   reused=_int(r["prompt_reused"], where + ".prompt_reused", 0, MAX_CONTEXT_TOKENS),
                   output=_int(r["output_tokens"], where + ".output_tokens", 1, MAX_OUTPUT_TOKENS))
    else:
        extra = [k for k in COMPLETED_FIELDS if k in r]
        if extra:
            _reject(where + "." + extra[0], "is only for completed requests")
        if "end_at_s" not in r:
            _reject(where, "missing field 'end_at_s' for a request that did not complete")
        end = _exact(r["end_at_s"], where + ".end_at_s")
        if end < dispatch:
            _reject(where + ".end_at_s", "must not be earlier than dispatch_at_s")
        out["end"] = end
    return out


def validate(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return a normalized session or raise InputError with a specific, value-free reason."""
    _only(data, "session", ("format", "synthetic", "model", "conditions", "limits", "plan", "waves"))
    if data["format"] != FORMAT:
        _reject("format", "must be %s" % FORMAT)
    if type(data["synthetic"]) is not bool:
        _reject("synthetic", "must be true (invented fixture values) or false (local measurements)")
    model = _only(data["model"], "model", ("label", "sha256", "size_bytes"))
    _safe(model["label"], "model.label", LABEL)
    if not isinstance(model["sha256"], str) or not SHA256.fullmatch(model["sha256"]):
        _reject("model.sha256", "must be 64 lowercase hex characters")
    _positive_int(model["size_bytes"], "model.size_bytes")
    cond = _only(data["conditions"], "conditions", CONDITIONS, ("template",))
    for key in TEXT_CONDITIONS + (("template",) if "template" in cond else ()):
        _safe(cond[key], "conditions." + key, SAFE)
    _int(cond["server_slots"], "conditions.server_slots", 1, MAX_CONCURRENCY)
    per_sequence = _int(cond["observed_context_per_sequence_tokens"], "conditions.observed_context_per_sequence_tokens",
                        1, MAX_CONTEXT_TOKENS)
    lim = _only(data["limits"], "limits", ("first_visible_s", "quantile", "max_failed_requests",
                                           "max_dispatch_skew_s"), ("completion_s",))
    limits = {"first_visible_s": _exact(lim["first_visible_s"], "limits.first_visible_s", positive=True),
              "quantile": _quantile(lim["quantile"], "limits.quantile"),
              "max_failed_requests": _int(lim["max_failed_requests"], "limits.max_failed_requests", 0, MAX_REQUESTS),
              "max_dispatch_skew_s": _exact(lim["max_dispatch_skew_s"], "limits.max_dispatch_skew_s",
                                            positive=True, high=MAX_DISPATCH_SKEW_S),
              "completion_s": _exact(lim["completion_s"], "limits.completion_s", positive=True)
              if "completion_s" in lim else None}
    plan = _validate_plan(data["plan"])
    for i, series in enumerate(plan["series"]):
        if series["context_tokens"] + plan["output_tokens"] > per_sequence:
            _reject("plan.series[%d]" % i, "prompt plus output tokens exceed the observed per-sequence context, so "
                                           "these requests cannot fit one server slot")
    waves = data["waves"]
    if not isinstance(waves, list) or len(waves) > MAX_WAVES:
        _reject("waves", "must be a list of at most %d waves" % MAX_WAVES)
    total = 0
    normalized = []
    for i, w in enumerate(waves):
        where = "waves[%d]" % i
        _only(w, where, ("wave", "context_tokens", "cache", "concurrency", "served_sha256", "runtime", "send_at_s",
                         "requests"))
        if type(w["wave"]) is not int or w["wave"] != i + 1:
            _reject(where + ".wave", "waves must be numbered 1, 2, 3 ... in execution order")
        key = (w["context_tokens"], w["cache"])
        if type(w["context_tokens"]) is not int or not isinstance(w["cache"], str) or key not in plan["by_key"]:
            _reject(where, "is not a planned prompt size and cache condition")
        if type(w["concurrency"]) is not int or w["concurrency"] not in plan["by_key"][key]["levels"]:
            _reject(where + ".concurrency", "is not a planned level for this prompt size and cache condition")
        if not isinstance(w["served_sha256"], str) or not SHA256.fullmatch(w["served_sha256"]):
            _reject(where + ".served_sha256", "must be 64 lowercase hex characters")
        _safe(w["runtime"], where + ".runtime", SAFE)
        send = _exact(w["send_at_s"], where + ".send_at_s")
        requests = w["requests"]
        if not isinstance(requests, list) or not 1 <= len(requests) <= MAX_CONCURRENCY:
            _reject(where + ".requests", "must list 1 to %d requests" % MAX_CONCURRENCY)
        total += len(requests)
        if total > MAX_REQUESTS:
            _reject("waves", "hold more than %d requests" % MAX_REQUESTS)
        out = []
        previous = None
        for j, r in enumerate(requests):
            rwhere = "%s.requests[%d]" % (where, j)
            if not isinstance(r, dict) or type(r.get("id")) is not int or r["id"] != j + 1:
                _reject(rwhere + ".id", "requests must be numbered 1, 2, 3 ... in dispatch order")
            out.append(_validate_request(r, rwhere, previous))
            previous = out[-1]["dispatch"]
            if previous < send:
                _reject(rwhere + ".dispatch_at_s", "is earlier than the wave's intended send time; the clocks disagree")
            out[-1]["send"] = send
        normalized.append({"wave": w["wave"], "context_tokens": w["context_tokens"], "cache": w["cache"],
                           "concurrency": w["concurrency"], "served_sha256": w["served_sha256"],
                           "runtime": w["runtime"], "send": send, "requests": out})
    return {"synthetic": data["synthetic"], "model": dict(model), "conditions": dict(cond), "limits": limits,
            "plan": plan, "waves": normalized}


# --------------------------------------------------------------------------------------------------------------------
# Derivation


def _f(x: Fraction) -> float:
    return float(round(x, 4))


MAX_DECIMALS = 10  # at most 14 significant digits below MAX_SECONDS, so the float keeps the decimal exactly


def _over(value: Fraction, limit: Fraction) -> Tuple[float, float]:
    """A value over its limit, and the limit, rounded to the fewest decimals (4 to 10) at which they differ, so a miss
    is never recorded as equal to its limit. Closer than that, the nearest floats, never rounded together."""
    for d in range(4, MAX_DECIMALS + 1):
        if round(value, d) != round(limit, d):
            return float(round(value, d)), float(round(limit, d))
    return float(value), float(limit)


def cache_confirmed(series: Dict[str, Any], request: Dict[str, Any]) -> bool:
    """Runtime counts confirm the declared cache condition: nothing reused when cold; when reusing, exactly the whole
    shared prefix. Stricter than the document-chat recorder's follow-up rule (part of the prefix): every request at a
    level must be the same workload, so partial, one-token or varied reuse never stands for full prefix reuse."""
    if series["cache"] == "cold":
        return request["reused"] == 0
    return request["reused"] == series["shared_prefix_tokens"]


def _peak(intervals: List[Tuple[Fraction, Fraction]]) -> int:
    """Most intervals open at one instant. An interval ending exactly where another starts does not overlap it."""
    events = sorted([(start, 1) for start, _ in intervals] + [(end, -1) for _, end in intervals])
    peak = current = 0
    for _, step in events:
        current += step
        peak = max(peak, current)
    return peak


def peak_in_flight(requests: List[Dict[str, Any]]) -> int:
    """Most requests open at one instant in the client's view, replaying dispatch and end times. Ending exactly at a
    dispatch is not overlap. This is not server slot use: a request in flight may be waiting for a slot."""
    return _peak([(r["dispatch"], r["end"]) for r in requests])


def peak_receiving(requests: List[Dict[str, Any]]) -> int:
    """Most completed requests receiving output at one instant in the client's view: from first visible text until
    the client saw the end. Failed requests have no recorded first visible text and are not counted. A constant
    delivery delay shifts every interval alike and leaves this count unchanged; uneven delays (output reaching the
    client in late bursts) can raise it, so a count above the declared slots is a contradiction, not proof of more
    slots."""
    return _peak([(r["first_visible"], r["done"]) for r in requests if r["outcome"] == "completed"])


def _wave(session: Dict[str, Any], series: Dict[str, Any], wave: Dict[str, Any]) -> Dict[str, Any]:
    """What one wave shows, and why it cannot count when it does not measure what it declares."""
    requests = wave["requests"]
    send, last = wave["send"], requests[-1]["dispatch"]
    completed = [r for r in requests if r["outcome"] == "completed"]
    problems = []
    if len(requests) != wave["concurrency"]:
        problems.append("request_count")
    if wave["served_sha256"] != session["model"]["sha256"] or wave["runtime"] != session["conditions"]["runtime"]:
        problems.append("identity_mismatch")
    if last - send > session["limits"]["max_dispatch_skew_s"]:
        problems.append("dispatch_skew")  # the client sent a request later than allowed after the intended instant
    if len(requests) > 1 and any(r["done"] <= last for r in completed):
        problems.append("no_overlap")  # a completed request was over before the wave was fully dispatched
    output = session["plan"]["output_tokens"]
    if any(r["processed"] + r["reused"] != series["context_tokens"] or r["output"] != output for r in completed):
        problems.append("request_mismatch")
    receiving = peak_receiving(requests)
    if receiving > session["conditions"]["server_slots"]:
        # More requests were receiving output at one instant than the declared slots allow: either the server ran more
        # requests at once than declared (so its per-sequence context may differ too) or output reached the client
        # late. The timestamps cannot tell which, so the wave does not measure what the session declares.
        problems.append("slot_contradiction")
    duration = max(r["end"] for r in requests) - send
    tokens = sum(r["output"] for r in completed)
    return {"wave": wave["wave"], "problems": problems, "recorded": len(requests), "skew": last - send,
            "peak": peak_in_flight(requests), "receiving": receiving,
            "unconfirmed": sum(not cache_confirmed(series, r) for r in completed),
            "throughput": Fraction(tokens) / duration if duration > 0 else Fraction(0)}


def _nearest_rank(values: List[Fraction], n: int, q: Fraction) -> Tuple[int, Optional[Fraction]]:
    """Nearest-rank quantile over n requests where the requests missing from `values` failed and count as slower
    than any wait. Returns the rank and the value, or None when the rank falls on a failed request."""
    rank = max(1, math.ceil(q * n))
    return rank, (values[rank - 1] if rank <= len(values) else None)


def _summary(values: List[Fraction], n: int, q: Fraction, limit: Optional[Fraction]) -> Optional[Dict[str, Any]]:
    if not n:
        return None
    rank, value = _nearest_rank(values, n, q)
    out: Dict[str, Any] = {"quantile_rank": rank, "of": n, "quantile": None if value is None else _f(value),
                           "quantile_on_failed_request": value is None, "quantile_is_slowest": rank == n}
    if values:
        out.update(median=_f(statistics.median(values)), max=_f(values[-1]))
    if limit is not None:
        out["over_limit"] = sum(v > limit for v in values)
    return out


def _level(session: Dict[str, Any], series: Dict[str, Any], level: int) -> Dict[str, Any]:
    plan, limits = session["plan"], session["limits"]
    waves = [w for w in session["waves"] if (w["context_tokens"], w["cache"], w["concurrency"]) ==
             (series["context_tokens"], series["cache"], level)]
    out: Dict[str, Any] = {"concurrency": level, "waves": len(waves), "waves_planned": plan["waves_per_level"]}
    if not waves:
        out.update(status="not_run", reasons=[{"code": "not_run"}], requests=0, completed=0, failed={})
        return out
    info = [_wave(session, series, w) for w in waves]
    requests = [r for w in waves for r in w["requests"]]
    completed = [r for r in requests if r["outcome"] == "completed"]
    failed = Counter(r["outcome"] for r in requests if r["outcome"] != "completed")
    n, n_failed = len(requests), sum(failed.values())
    q = limits["quantile"]
    first_visible = sorted(r["first_visible"] - r["send"] for r in completed)  # from the intended send time
    completion = sorted(r["done"] - r["send"] for r in completed)
    throughput = [i["throughput"] for i in info]
    out.update(requests=n, completed=len(completed), failed=dict(sorted(failed.items())),
               first_visible_s=_summary(first_visible, n, q, limits["first_visible_s"]),
               completion_s=_summary(completion, n, q, limits["completion_s"]),
               wave_output_tokens_per_s={"median": _f(statistics.median(throughput)), "min": _f(min(throughput)),
                                         "max": _f(max(throughput))},
               peak_in_flight={"min": min(i["peak"] for i in info), "max": max(i["peak"] for i in info)},
               peak_receiving={"min": min(i["receiving"] for i in info), "max": max(i["receiving"] for i in info)},
               dispatch_skew_s=_f(max(i["skew"] for i in info)))
    if completed:
        reused = [r["reused"] for r in completed]
        out["prompt_reused_tokens"] = {"min": min(reused), "max": max(reused)}
    invalid = []
    for i in info:
        if i["problems"]:
            entry = {"wave": i["wave"], "problems": i["problems"], "recorded": i["recorded"], "skew_s": _f(i["skew"]),
                     "receiving": i["receiving"]}
            if "dispatch_skew" in i["problems"]:
                entry["skew_s"], entry["allowed_s"] = _over(i["skew"], limits["max_dispatch_skew_s"])
            invalid.append(entry)
    if invalid:
        out["invalid_waves"] = invalid
    unconfirmed = sum(i["unconfirmed"] for i in info)
    reasons: List[Dict[str, Any]] = []
    if len(waves) > plan["waves_per_level"]:
        reasons.append({"code": "extra_waves", "waves": len(waves), "planned": plan["waves_per_level"]})
    if invalid:
        reasons.append({"code": "invalid_waves", "waves": [w["wave"] for w in invalid]})
    if reasons:
        status = "invalid"
    elif unconfirmed:
        status = "unverified"
        reasons.append({"code": "cache_unconfirmed", "requests": unconfirmed, "completed": len(completed)})
    elif n_failed > limits["max_failed_requests"]:
        status = "fail"  # failures never go away with more waves, so a short level can already miss the limits
        reasons.append({"code": "failed_requests", "failed": n_failed, "requests": n,
                        "allowed": limits["max_failed_requests"]})
    elif len(waves) < plan["waves_per_level"]:
        status = "insufficient"
        reasons.append({"code": "too_few_waves", "waves": len(waves), "planned": plan["waves_per_level"]})
    else:
        for values, code, limit in ((first_visible, "first_visible_over_limit", limits["first_visible_s"]),
                                    (completion, "completion_over_limit", limits["completion_s"])):
            if limit is None:
                continue
            _, value = _nearest_rank(values, n, q)  # exact; a value equal to the limit meets it
            if value is None or value > limit:
                shown, limit_shown = (None, float(limit)) if value is None else _over(value, limit)
                reasons.append({"code": code, "value": shown, "limit": limit_shown,
                                "rank": math.ceil(q * n) if n else 0, "of": n})
        status = "fail" if reasons else "pass"
    out.update(status=status, reasons=reasons)
    return out


def _requests(n: int) -> str:
    return "1 request at a time" if n == 1 else "%d simultaneous requests" % n


def _tested(lv: Dict[str, Any]) -> str:
    """A passing level as tested. When requests that failed early left fewer in flight at once than were sent, say
    so with the achieved number and the failure count rather than naming the level alone."""
    c, low = lv["concurrency"], lv["peak_in_flight"]["min"]
    if low >= c:
        return _requests(c)
    sent = "1 request at a time" if c == 1 else "%d requests sent together" % c
    return "%s, with as few as %d in flight at once after early failures (%d of %d requests failed)" % (
        sent, low, sum(lv["failed"].values()), lv["requests"])


def _up_to(n: int) -> str:
    return "with 1 request at a time" if n == 1 else "up to %d simultaneous requests" % n


def _plural(n: int, word: str) -> str:
    return "%d %s%s" % (n, word, "" if n == 1 else "s")


def _decimal(x: Fraction, d: int) -> str:
    scaled = round(x * 10 ** d)  # half-even on the exact value
    digits = str(abs(scaled)).rjust(d + 1, "0")
    return "%s%s.%s" % ("-" if scaled < 0 else "", digits[:-d], digits[-d:])


def _exact_seconds(x: Fraction) -> str:
    """A declared limit as written, with at least 2 decimals, so a value that meets it never looks over it."""
    for d in range(2, MAX_DECIMALS + 1):
        if round(x, d) == x:
            break
    return _decimal(x, d) + " s"


def _pair(value: float, limit: float) -> Optional[Tuple[str, str]]:
    """A value over its limit, and the limit, with the fewest decimals (at least 2) at which they print differently;
    None when they are closer than the finest decimal shown."""
    a, b = Fraction(repr(value)), Fraction(repr(limit))
    for d in range(2, MAX_DECIMALS + 1):
        if round(a, d) != round(b, d):
            return _decimal(a, d) + " s", _decimal(b, d) + " s"
    return None


def _against(what: str, value: float, limit: float) -> str:
    pair = _pair(value, limit)
    if pair is None:
        return "%s just over the %s limit (by less than 1e-%d s)" % (what, _exact_seconds(Fraction(repr(limit))),
                                                                     MAX_DECIMALS)
    return "%s %s against a %s limit" % (what, pair[0], pair[1])


def _span(d: Dict[str, int]) -> str:
    return "%d" % d["min"] if d["min"] == d["max"] else "%d-%d" % (d["min"], d["max"])


def _smallest_tail_sample(q: Fraction) -> Optional[int]:
    """Fewest requests for which the nearest-rank quantile is not simply the slowest request (None when q is 1)."""
    if q == 1:
        return None
    return math.ceil(1 / (1 - q))  # ceil(q * n) < n exactly when q * n <= n - 1


def _quantile_name(q: Fraction) -> str:
    if q == 1:
        return "slowest"
    pct = q * 100
    return "p%d" % pct if pct.denominator == 1 else "p%s" % float(pct)


def reason_text(level: Dict[str, Any], session: Dict[str, Any], series: Dict[str, Any]) -> str:
    """Plain-language reasons a level did not meet the limits or could not be resolved, with counts."""
    texts = []
    qname = _quantile_name(session["limits"]["quantile"])
    for r in level["reasons"]:
        code = r["code"]
        if code == "not_run":
            texts.append("not run")
        elif code == "extra_waves":
            texts.append("%d waves recorded where %d were planned; extra waves are never dropped or chosen between"
                         % (r["waves"], r["planned"]))
        elif code == "invalid_waves":
            texts.append(_invalid_text(level, session))
        elif code == "cache_unconfirmed":
            what = ("the runtime reported reused prompt tokens" if series["cache"] == "cold"
                    else "runtime counts did not confirm reuse of the whole %d-token shared prefix"
                    % series["shared_prefix_tokens"])
            texts.append("%s in %d of %d completed requests (tokens reused per request at this level: %s)" % (
                what, r["requests"], r["completed"], _span(level["prompt_reused_tokens"]).replace("-", " to ")))
        elif code == "failed_requests":
            detail = ", ".join("%d %s" % (count, OUTCOME_TEXT[outcome]) for outcome, count in level["failed"].items())
            texts.append("%d of %d requests failed (%s); %d allowed" % (r["failed"], r["requests"], detail,
                                                                      r["allowed"]))
        elif code == "too_few_waves":
            texts.append("%d of %d planned waves" % (r["waves"], r["planned"]))
        elif code in ("first_visible_over_limit", "completion_over_limit"):
            what = "time to first visible text" if code == "first_visible_over_limit" else "time to complete"
            slowest = r["rank"] == r["of"]  # too few requests for a tail quantile: report the maximum
            name = "slowest of %d requests" % r["of"] if slowest else "%s of %d requests" % (qname, r["of"])
            if r["value"] is None:
                texts.append("the %s failed, so its %s is over the %s limit" % (
                    name, what, _exact_seconds(Fraction(repr(r["limit"])))))
            else:
                texts.append("%s: %s" % (name, _against(what, r["value"], r["limit"])))
    return "; ".join(texts)


def _invalid_text(level: Dict[str, Any], session: Dict[str, Any]) -> str:
    waves = level["invalid_waves"]
    w = waves[0]
    problems = []
    for p in w["problems"]:
        if p == "request_count":
            problems.append("%d of %d requests recorded" % (w["recorded"], level["concurrency"]))
        elif p == "identity_mismatch":
            problems.append("served a different model file or runtime than the session declares")
        elif p == "dispatch_skew":
            pair = _pair(w["skew_s"], w["allowed_s"])
            if pair is None:
                problems.append("the last request was sent just over the %s allowed after the intended send time"
                                % _exact_seconds(Fraction(repr(w["allowed_s"]))))
            else:
                problems.append("the last request was sent %s after the intended send time, more than the %s allowed"
                                % pair)
        elif p == "no_overlap":
            problems.append("a request completed before the last one was dispatched, so they did not overlap")
        elif p == "request_mismatch":
            problems.append("runtime token counts do not match the planned prompt or output size")
        elif p == "slot_contradiction":
            problems.append(
                "%d requests were receiving output at one instant, more than the declared %s: either the server ran "
                "more requests at once than declared, so its per-sequence context may differ too, or output reached "
                "the client late; the timings cannot tell which, so this level is withheld" % (
                    w["receiving"], _plural(session["conditions"]["server_slots"], "server slot")))
    others = [str(x["wave"]) for x in waves[1:]]
    also = ""
    if others:
        also = "; also invalid: wave%s %s" % ("" if len(others) == 1 else "s", ", ".join(others))
    return "wave %d: %s%s" % (w["wave"], "; ".join(problems), also)


def _series(session: Dict[str, Any], series: Dict[str, Any]) -> Dict[str, Any]:
    levels = [_level(session, series, c) for c in series["levels"]]
    out: Dict[str, Any] = {"context_tokens": series["context_tokens"], "cache": series["cache"], "levels": levels}
    if series["cache"] == "reuse":
        out["shared_prefix_tokens"] = series["shared_prefix_tokens"]
    statuses = [(lv["concurrency"], lv["status"]) for lv in levels]
    fails = [c for c, s in statuses if s == "fail"]
    passes = [c for c, s in statuses if s == "pass"]
    prefix = []
    for c, s in statuses:
        if s != "pass":
            break
        prefix.append(c)
    highest = prefix[-1] if prefix else None
    rest = levels[len(prefix):]
    by_c = {lv["concurrency"]: lv for lv in levels}

    def why(c: int) -> str:
        return reason_text(by_c[c], session, series)

    workload = _workload(series)
    if fails and passes and max(passes) > min(fails):
        out.update(verdict="inconsistent", highest_passing=None, first_failing=min(fails),
                   statement="Inconsistent with %s: %s missed the limits but %s met them. No highest passing level "
                             "is stated." % (workload, _requests(min(fails)), _tested(by_c[max(passes)])),
                   next_action="Repeat the whole session with the same plan; a lower level missed the limits while a "
                               "higher one met them.")
        return out
    if not rest:
        top = levels[-1]["concurrency"]
        if len(levels) == 1:
            statement = "Met the limits at the only tested level with %s: %s. No other level was tested." % (
                workload, _tested(levels[-1]))
        else:
            statement = ("Highest tested level that met the limits with %s: %s, the top of the tested range. No "
                         "boundary was found; nothing above %d was tested." % (workload, _tested(levels[-1]), top))
        out.update(verdict="no_limit_in_range", highest_passing=top, first_failing=None, statement=statement,
                   next_action="To look for a boundary, plan higher levels in a new session before running it.")
        return out
    nxt = rest[0]
    c = nxt["concurrency"]
    if nxt["status"] == "fail":
        if highest is None:
            statement = "Missed the limits at the lowest tested level with %s, %s: %s." % (workload, _requests(c),
                                                                                           why(c))
            statement += (" Even one request at a time did not stay within them." if c == 1
                          else " Lower levels were not tested.")
            out.update(verdict="no_level_passed", highest_passing=None, first_failing=c, statement=statement,
                       next_action="Check the failed or slow requests at %s before testing more simultaneous "
                                   "requests." % _requests(c))
        else:
            between = "; levels in between were not tested" if c - highest > 1 else ""
            out.update(verdict="limit_bracketed", highest_passing=highest, first_failing=c,
                       statement="Highest tested level that met the limits with %s: %s. The next tested level, %d, "
                                 "missed them: %s. In these tests the boundary is between %d and %d%s." % (
                                     workload, _tested(by_c[highest]), c, why(c), highest, c, between),
                       next_action=("To narrow it, plan levels between %d and %d in a new session before running it."
                                    % (highest, c)) if between else
                       "Repeat the session to check that this boundary holds.")
        return out
    kind = STATUS_TEXT[nxt["status"]] if nxt["status"] != "invalid" else "invalid waves"
    if highest is not None:
        statement = ("Highest tested level that met the limits with %s: %s. The next tested level, %d, is unresolved "
                     "(%s). This is not a boundary; nothing above it is summarized." % (
                         workload, _tested(by_c[highest]), c, kind))
    else:
        statement = ("No level is resolved with %s. The lowest tested level, %d, is unresolved (%s). This is not a "
                     "boundary; nothing above it is summarized." % (workload, c, kind))
    above = [lv["concurrency"] for lv in rest[1:] if lv["status"] == "pass"]
    if above:
        statement += " %s also met the limits but %s above the unresolved level." % (
            "Level " + str(above[0]) if len(above) == 1 else "Levels " + ", ".join(map(str, above)),
            "is" if len(above) == 1 else "are")
    action = {"not_run": "Run the planned waves at level %d.",
              "insufficient": "Complete the planned waves at level %d.",
              "unverified": "Check the prompt-cache settings and runtime counts at level %d, then rerun that level.",
              "invalid": "Rerun level %d so that every wave measures what the plan declares."}[nxt["status"]] % c
    if any("slot_contradiction" in w["problems"] for w in nxt.get("invalid_waves", [])):
        action = ("Check the server's actual slot count and per-sequence context, and that the client stamps output "
                  "as it arrives, then rerun level %d." % c)
    out.update(verdict="unresolved", highest_passing=highest, first_failing=None, unresolved_level=c,
               statement=statement, next_action=action)
    return out


def _workload(series: Dict[str, Any]) -> str:
    if series["cache"] == "cold":
        return "cold %d-token prompts" % series["context_tokens"]
    return "%d-token prompts planned to reuse their whole %d-token shared prefix" % (
        series["context_tokens"], series["shared_prefix_tokens"])


def derive(session: Dict[str, Any]) -> Dict[str, Any]:
    limits = session["limits"]
    series = [_series(session, s) for s in session["plan"]["series"]]
    if session["synthetic"]:  # a statement quoted on its own still says what it is
        for s in series:
            s["statement"] = "%s: %s" % (SYNTHETIC_MARK, s["statement"])
    return {
        "format": FORMAT, "synthetic": session["synthetic"], "quality": "unknown",
        "model": {k: session["model"][k] for k in ("label", "sha256", "size_bytes")},
        "conditions": dict(session["conditions"]),
        "limits": {"first_visible_s": _f(limits["first_visible_s"]), "quantile": float(limits["quantile"]),
                   "quantile_method": "nearest rank; failed requests count as slower than any wait",
                   "max_failed_requests": limits["max_failed_requests"],
                   "max_dispatch_skew_s": _f(limits["max_dispatch_skew_s"]),
                   "waits_measured_from": "the wave's intended send time",
                   **({"completion_s": _f(limits["completion_s"])} if limits["completion_s"] is not None else {})},
        "plan": {"waves_per_level": session["plan"]["waves_per_level"],
                 "output_tokens": session["plan"]["output_tokens"]},
        "series": series,
        "scope": list(SCOPE),
    }


# --------------------------------------------------------------------------------------------------------------------
# Rendering


def _size(n: int) -> str:
    if n < 2 ** 20:
        return _plural(n, "byte")
    return "%.2f GiB" % (n / 2 ** 30) if n >= 2 ** 30 else "%.0f MiB" % (n / 2 ** 20)


def _heading(s: Dict[str, Any]) -> str:
    if s["cache"] == "cold":
        return "Cold prompt, %d tokens per request" % s["context_tokens"]
    return "Prompt reuse declared, %d tokens per request (%d shared)" % (s["context_tokens"],
                                                                         s["shared_prefix_tokens"])


def _num(x: Optional[float]) -> str:
    return "-" if x is None else "%.2f" % x


def _table(s: Dict[str, Any], qname: str) -> List[str]:
    """One row per tested level; columns sized to their widest cell so counts never run together."""
    rows = [("Level", "In flight", "Receiving", "Waves", "Failed", "First visible s (median/%s/max)" % qname,
             "Done s (median/max)", "Wave output tok/s", "Reused tokens", "Status")]
    for lv in s["levels"]:
        fv, done, tp = lv.get("first_visible_s") or {}, lv.get("completion_s") or {}, lv.get("wave_output_tokens_per_s")
        if fv.get("quantile_on_failed_request"):
            tail = "failed"
        else:  # with too few requests the tail is the slowest one: say so rather than print a percentile
            tail = "=max" if fv.get("quantile_is_slowest") else _num(fv.get("quantile"))
        peak, receiving, reused = lv.get("peak_in_flight"), lv.get("peak_receiving"), lv.get("prompt_reused_tokens")
        rows.append((str(lv["concurrency"]), _span(peak) if peak else "-", _span(receiving) if receiving else "-",
                     "%d/%d" % (lv["waves"], lv["waves_planned"]),
                     "%d/%d" % (sum(lv["failed"].values()), lv["requests"]) if lv["requests"] else "-",
                     "%s / %s / %s" % (_num(fv.get("median")), tail, _num(fv.get("max"))) if fv else "-",
                     "%s / %s" % (_num(done.get("median")), _num(done.get("max"))) if done else "-",
                     "%.1f (%.1f-%.1f)" % (tp["median"], tp["min"], tp["max"]) if tp else "-",
                     _span(reused) if reused else "-",
                     STATUS_TEXT[lv["status"]]))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return [("  " + "   ".join(c.ljust(w) for c, w in zip(r, widths))).rstrip() for r in rows]


def render(result: Dict[str, Any], session: Dict[str, Any]) -> str:
    lines = ["Simultaneous requests on one machine (experimental, offline)"]
    if result["synthetic"]:
        lines.append("SYNTHETIC FIXTURE: invented values, not a measurement.")
    lines.append(PROVENANCE)
    lines.append("")
    m, c, lim = result["model"], result["conditions"], result["limits"]
    lines.append("Model       %s · sha256 %s… · %s" % (m["label"], m["sha256"][:12], _size(m["size_bytes"])))
    lines.append("Conditions  %s · %s · %s · generation %s · %s · %d context tokens per sequence (observed)%s" % (
        c["machine"], c["runtime"], c["backend"], c["generation"], _plural(c["server_slots"], "server slot"),
        c["observed_context_per_sequence_tokens"], " · template %s" % c["template"] if "template" in c else ""))
    lines.append("Workload    %d output tokens per request · %d planned waves per level" % (
        result["plan"]["output_tokens"], result["plan"]["waves_per_level"]))
    qname = _quantile_name(session["limits"]["quantile"])
    exact = session["limits"]
    limit = "Limits      %s time to first visible text at most %s" % (qname, _exact_seconds(exact["first_visible_s"]))
    if exact["completion_s"] is not None:
        limit += " · %s time to complete at most %s" % (qname, _exact_seconds(exact["completion_s"]))
    lines.append(limit + " · at most %s per level · every request sent within %s of the intended send time" % (
        _plural(lim["max_failed_requests"], "failed request"), _exact_seconds(exact["max_dispatch_skew_s"])))
    lines.append("            Limits come from the session file, not from this reader. Waits run from the intended "
                 "send time. Failed requests count as slower than any wait.")
    smallest = _smallest_tail_sample(session["limits"]["quantile"])
    if smallest is not None:
        lines.append("            %s is a nearest rank over all requests at a level: with fewer than %d requests "
                     "it is the slowest one." % (qname, smallest))
    by_key = {(s["context_tokens"], s["cache"]): s for s in session["plan"]["series"]}
    for s in result["series"]:
        lines.append("")
        lines.append(_heading(s) + (" [synthetic]" if result["synthetic"] else ""))
        lines.extend(_table(s, qname))
        planned = by_key[(s["context_tokens"], s["cache"])]
        for lv in s["levels"]:
            if lv["status"] != "pass":
                lines.append("  Level %d: %s." % (lv["concurrency"], reason_text(lv, session, planned)))
        slots = c["server_slots"]
        if any(lv["concurrency"] > slots for lv in s["levels"]):
            lines.append("  Levels above %d send more requests than the declared %s. In flight and receiving are the "
                         "client's view, not slot use; a level where more than %d were receiving output at once "
                         "contradicts the declared setting and is withheld." % (slots, _plural(slots, "server slot"),
                                                                               slots))
        lines.append("  Result: " + s["statement"])
        lines.append("  Next: " + s["next_action"])
    lines.append("")
    lines.append("How to read this:")
    lines.extend("- " + line for line in SCOPE)
    lines.append(QUALITY)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m infergrade.workload_capacity",
                                     description="[experimental] How many simultaneous requests stayed responsive: "
                                                 "reads one local session file of timestamped request waves for one "
                                                 "exact model file and checks each tested level against the limits "
                                                 "declared in it. Offline; nothing is measured or uploaded.")
    parser.add_argument("session", help="session JSON file (format %s)" % FORMAT)
    parser.add_argument("--json", action="store_true", help="print the derived result as JSON")
    args = parser.parse_args(argv)
    try:
        with open(args.session, "rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
    except OSError as exc:
        print("Cannot read the session file (%s)." % exc.__class__.__name__, file=sys.stderr)
        return 2
    try:
        session = validate(load(raw))
    except InputError as exc:
        print("Invalid session file: %s. Nothing was read." % exc, file=sys.stderr)
        return 2
    result = derive(session)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) if args.json else render(result, session))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
