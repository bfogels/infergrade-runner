"""Shared checks on recorded load levels. Only endpoint_performance produces their figures."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from . import endpoint_performance as perf, managed_vllm as vllm, public_harness as lane

_FLAGS = ("separate_thinking", "inline_thinking", "cut_off_early", "context_too_small")
_COUNTS = ("tokens", "thinking_tokens", "prompt_tokens", "reused_prompt_tokens")


def _valid_row(row: Mapping[str, Any], limit: int, require_clocks: bool) -> bool:
    """Check what account() could have recorded, before crediting a first answer."""
    outcome = row["outcome"]
    if outcome not in perf.OUTCOMES or any(key in row and type(row[key]) is not bool for key in _FLAGS):
        return False
    if any(row.get(key) is not None and (type(row[key]) is not int or row[key] < 0) for key in _COUNTS):
        return False
    if row.get("finish_reason") is not None and type(row["finish_reason"]) is not str:
        return False
    prompt, reused = row.get("prompt_tokens"), row.get("reused_prompt_tokens")
    if prompt is not None and reused is not None and reused > prompt:
        return False
    if outcome != "failed" and (row.get("cut_off_early") or row.get("context_too_small")):
        return False
    start, end = row.get("started_ns"), row.get("ended_ns")
    if any(t is not None and (type(t) is not int or t <= 0) for t in (start, end)):
        return False
    if start is not None and end is not None and end < start:
        return False
    if outcome != "answered":
        return row.get("first_answer_ms") is None

    tokens, stop = row.get("tokens"), row.get("finish_reason")
    # Usage can be missing on a normal stop. A length stop must prove it reached the cap.
    if stop not in ("stop", "length") or (stop == "length" and tokens != limit):
        return False
    if tokens == 0 or (tokens or 0) > limit or (row.get("thinking_tokens") or 0) > (tokens or 0) or prompt == 0:
        return False
    times = [row.get(key) for key in ("first_token_ms", "first_answer_ms", "total_ms")]
    if times[1] is None or any(t is not None and (type(t) not in (int, float) or not math.isfinite(t) or t < 0) for t in times):
        return False
    for i, earlier in enumerate(times):
        if earlier is not None and any(later is not None and earlier > later + perf.CLOCK_TOLERANCE_MS for later in times[i + 1:]):
            return False
    if start is None or end is None:
        return not require_clocks  # comparisons can read partial clocks, tuning requires measured overlap
    latest = (end - start) / 1e6 + perf.CLOCK_TOLERANCE_MS
    return start < end and all(t is None or t <= latest for t in times)


def _in_turn(rows: Sequence[Mapping[str, Any]]) -> bool:
    """Every follow-up waits for earlier turns in its conversation. Different conversations may overlap."""
    for i, row in enumerate(rows):
        if row.get("kind") != perf.KINDS[i % len(perf.KINDS)]:
            return False
        for earlier in rows[i - i % len(perf.KINDS):i]:
            end, start = earlier.get("ended_ns"), row.get("started_ns")
            if end is not None and start is not None:
                if end > start:
                    return False
            elif earlier["outcome"] == row["outcome"] == "answered":
                left = end if end is not None else earlier.get("started_ns")
                right = start if start is not None else row.get("ended_ns")
                if left is not None and right is not None and left >= right:
                    return False
    return True


def check_level(asked: Mapping[str, Any], level: Mapping[str, Any], *, require_clocks: bool, stopped_here: bool) -> None:
    """Check request records and their totals for either offline reader."""
    rows, sessions = level["requests"], level["concurrency"]
    target, thinking = asked["first_answer_target_ms"], asked["reply"]["thinking"]
    limit, count = asked["reply"]["max_tokens"], asked["load"]["requests_per_level"]
    workload = asked["workload"]
    documents = workload in perf.CHATS
    reuse = level.get("unexpected_reuse")
    if type(sessions) is not int or sessions < 1 or sessions not in asked["load"]["concurrency"] \
            or type(limit) is not int or limit < 1 or type(count) is not int or count < 1 or len(rows) != count \
            or any(type(row["request"]) is not int or row["request"] != i or not _valid_row(row, limit, require_clocks)
                   for i, row in enumerate(rows)) or perf.peak_in_flight(rows) > sessions \
            or documents and (not _in_turn(rows) or "unexpected_reuse" not in level
                              or reuse is not None and (type(reuse) is not int or reuse != perf.unexpected_reuse(rows))):
        raise lane.HarnessError("a run's figures do not follow from its requests")

    # run() stops these workloads on the first level with a context error.
    if not stopped_here and (documents or asked["server"]["mode"] == vllm.MODE) and any(row.get("context_too_small") for row in rows):
        raise lane.HarnessError("a run continued or completed despite a context error that would have stopped it")

    # Client drain time is independent of the rows, but cannot shorten the observed span.
    drain = level["summary"]["seconds_to_drain"]
    if drain is not None and (type(drain) not in (int, float) or not math.isfinite(drain) or drain < 0):
        raise lane.HarnessError("a run's figures do not follow from its requests")
    shortened = perf.shortened_prompts(rows, workload)
    expected = [perf.summarize(rows, target, thinking, drain or 0.0), perf.by_kind(rows, target, thinking),
                perf.by_round(rows, target, thinking), shortened]
    # Use JSON types so a flag cannot stand in for a count. Older reports omitted shortened_prompts.
    recorded = [level["summary"], level["by_kind"], level.get("by_round"), level.get("shortened_prompts", shortened)]
    if lane._digest(expected) != lane._digest(recorded):
        raise lane.HarnessError("a run's figures do not follow from its requests")
