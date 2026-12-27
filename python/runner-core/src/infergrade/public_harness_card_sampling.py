"""Experimental: where a managed llama-server samples, on the graphics card or on the processor.

llama-server usually picks each token on the processor. With --backend-sampling it does so on the card, in the same
graph as the model. The request's sampler settings are the same either way, and so is what a reply is drawn from. With
many questions at once the processor is what a fast card waits for, so this only saves time.

The option is a wish. llama-server goes back to the processor for a request that needs a grammar or a reasoning budget.
A build that does not know the option ends, and is then started again without it. So where a run sampled is read from the server's own
log, reply by reply, and a run never loses its score over it. There is no prompt, parser or scorer here.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional

FIELD = "sampling_on_card"  # in a request's `server`, and in each attempt of a run that asked for it
SECTION = "sampling"  # in the report of such a run
FLAG = "--backend-sampling"
# Where a run sampled.
CARD, PROCESSOR, BOTH, UNKNOWN = "card", "processor", "both", "unknown"
# Why it sampled there.
ASKED, NOT_ASKED, TOOLS, SAMPLER = "asked", "not_asked", "not_asked_its_tools_need_a_grammar", "the_models_sampler_has_top_k_or_a_penalty"
UNKNOWN_OPTION, DID_NOT_START, ENDED, NOT_USED = ("asked_and_the_server_does_not_know_the_option", "asked_and_the_server_did_not_start_with_it",
                                                  "asked_and_an_attempt_with_it_broke_off", "asked_and_the_server_did_not_use_it")
NO_REPLY = "asked_and_no_reply_was_logged"
# How an attempt ends when the server may have broken down or refused its questions. Continued, the run goes on without the option.
_BROKE_OFF = ("server_exited", "harness_failed", "too_many_items_without_a_grade")
# The words of llama-server b13368: one chain for every request. "?" marks a sampler that does nothing, "+" one that runs on the card and
# "-" one that the card lacks an operation for. That one and every sampler after it, which has no mark, run on the processor.
_CHAIN = re.compile(rb"sampler chain: ([^\r\n]*)")
_SET = re.compile(rb"setting backend sampler for seq_id (\d+)")
_REFUSED = re.compile(rb"(?:invalid|unknown|unrecognized) (?:argument|option)[^\r\n]*--backend-sampling")
LEFT_LOG = "server-with-card-sampling.log"  # what a server wrote that did not start with the option


def asked(settings: Mapping[str, Any]) -> bool:
    """Whether a request, or a run's identity, asks for sampling on the card."""
    return bool(settings["server"].get(FIELD))


def plain_sampler(sent: Mapping[str, Any]) -> bool:
    """Whether these sampler settings, as they are sent, are ones that the card was seen to follow like the processor: top-k named and off, no
    penalty, no mirostat and no XTC. Temperature, top-p and min-p may be anything."""
    return sent.get("top_k") == 0 and sent.get("repeat_penalty", 1) == 1 and not any(
        sent.get(name) for name in ("frequency_penalty", "presence_penalty", "dry_multiplier", "mirostat", "xtc_probability"))


def arguments(server: Mapping[str, Any]) -> List[str]:
    return [FLAG] if server.get(FIELD) else []


def without(request: Mapping[str, Any]) -> Dict[str, Any]:
    return {**request, "server": {name: value for name, value in request["server"].items() if name != FIELD}}


def plain(chain: str) -> str:
    """A logged chain without the marks of where each sampler ran: the same samplers in the same order. Only a mark in front goes: names hold hyphens too."""
    return " -> ".join(name[1:] if name.startswith(("+", "-")) else name for name in chain.split(" -> "))


def read(log: bytes) -> Dict[str, int]:
    """What a server logged: for how many places it set the card's sampler while it loaded, and where it sampled each request's reply.
    `partly` is a chain of which the card ran the first samplers and the processor drew the token."""
    found = {"places_set": len(set(_SET.findall(log))), "on_card": 0, "partly": 0, "on_processor": 0}
    for chain in _CHAIN.findall(log):
        names = [name.strip() for name in chain.split(b"->")]
        found["on_card" if names[-1].startswith(b"+") else "partly" if any(name.startswith(b"+") for name in names) else "on_processor"] += 1
    return found


def left_off(attempts: List[Mapping[str, Any]]) -> Optional[str]:
    """Why a continued run starts its server without the option, or None: an earlier attempt could not start with it, or broke off with it."""
    for attempt in attempts:
        entry = attempt.get(FIELD) or {}
        if entry.get("left_off_because"):
            return str(entry["left_off_because"])
        if entry.get("option_given") and attempt.get("outcome") in _BROKE_OFF:
            return ENDED
    return None


def set_aside(log: Path, start: int) -> str:
    """After a server that did not start with the option: move what it wrote to a file of its own, so that server.log holds only the
    server that is asked. Returns why it did not start."""
    data = log.read_bytes()[start:] if log.is_file() else b""
    if data:
        log.with_name(LEFT_LOG).write_bytes(data)
        os.truncate(log, start)
    return UNKNOWN_OPTION if _REFUSED.search(data) else DID_NOT_START


def section(attempts: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """For the report of a run that asked: where its replies were sampled and why, from its attempts alone."""
    entries = [attempt[FIELD] for attempt in attempts if attempt.get(FIELD)]
    counts = {name: sum(entry.get(name) or 0 for entry in entries) for name in ("on_card", "partly", "on_processor")}
    ran = UNKNOWN if not any(counts.values()) else CARD if not counts["partly"] and not counts["on_processor"] else \
        PROCESSOR if not counts["partly"] and not counts["on_card"] else BOTH
    reason = next((entry["left_off_because"] for entry in entries if entry.get("left_off_because")), None)
    return {"asked": True, "ran_on": ran, "because": ASKED if ran == CARD else reason or (NO_REPLY if ran == UNKNOWN else NOT_USED), "requests": counts}


def recorded_problem(report: Mapping[str, Any], log: Optional[bytes] = None) -> Optional[str]:
    """Whether a report says of its sampling what its attempts say, and with `log` whether they say what server.log says."""
    if not asked(report["identity"]):
        return "it names a place of sampling that it did not ask for" if SECTION in report else None
    made = section(report["attempts"])
    if report.get(SECTION) != made:
        return "it does not say of its sampling what its attempts say"
    if log is not None and {name: value for name, value in read(log).items() if name != "places_set"} != made["requests"]:
        return "it does not say of its sampling what server.log says"
    return None


# Said in a report ------------------------------------------------------------------------------

_PLACES = {CARD: "on the graphics card", PROCESSOR: "on the processor", BOTH: "partly on the graphics card and partly on the processor", UNKNOWN: "in a place that no log shows"}
_REASONS = {NOT_ASKED: "not asked for the card", SAMPLER: "the model's sampler has a top-k or a penalty", TOOLS: "its tools need a grammar, which the card cannot apply", UNKNOWN_OPTION: "asked for the card, which this llama-server cannot do",
            DID_NOT_START: "asked for the card, and the server did not start with it", ENDED: "asked for the card, and an attempt with it broke off",
            NOT_USED: "asked for the card, and the server did not use it", NO_REPLY: "asked for the card, and no reply was logged"}


def in_words(rows: List[Mapping[str, Any]]) -> Optional[str]:
    """Where a report's rows were sampled, as one phrase: "on the graphics card", or the benchmarks by place and reason. None without any."""
    groups: Dict[Any, List[str]] = {}
    for row in rows:
        if row.get(SECTION):
            groups.setdefault((row[SECTION]["ran_on"], row[SECTION]["because"]), []).append(row["name"])
    return "; ".join("%s%s%s" % (_PLACES[place], " for %s" % ", ".join(names) if len(groups) > 1 else "", " (%s)" % _REASONS[why] if why in _REASONS else "")
                     for (place, why), names in groups.items()) or None
