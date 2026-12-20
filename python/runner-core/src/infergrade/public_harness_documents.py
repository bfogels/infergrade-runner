"""Document questions at a chosen load, for the public benchmark lane.

LongBench v2 asks one multiple-choice question about each whole document. This module
reads its data file, and checks that a run sent every document whole and really worked
on as many questions at once as it says. EvalScope writes the prompt and grades the
reply: there is no prompt, parser or scorer here. See docs/public_harness_lane.md.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Collection, Dict, Mapping, Optional, Sequence, Tuple

BENCHMARK = "longbench_v2"
MAX_CONCURRENCY = 8
# Token counts differ between models, but none reads English in much fewer tokens than o200k_base.
READ_AT_LEAST = 0.75
_LOAD = ("concurrency", "prompt_cache")


def records(path: Path, wanted: Collection[str]) -> Tuple[bytes, int]:
    """(the wanted records as JSON lines, how many records the file holds).

    The file is one 465 MB array, so it is read a line at a time. Its exact bytes are
    checked against a pinned digest first, which also fixes this layout.
    """
    total, found, record = 0, [], []
    with path.open("rb") as handle:
        for line in handle:
            if line == b"  {\n":
                record = [b"{"]
            elif line in (b"  },\n", b"  }\n"):
                total += 1
                if json.loads(b"{" + record[1].rstrip(b",\n") + b"}")["_id"] in wanted:
                    found.append(json.dumps(json.loads(b"".join(record) + b"}")).encode() + b"\n")
            elif record:
                record.append(line)
    return b"".join(found), total


def asked_whole(row: Mapping[str, Any], text: str) -> bool:
    """The message holds the whole document, and ends with this question and its choices."""
    choices = "\n".join("%s) %s" % (letter, row["choice_" + letter]) for letter in "ABCD")
    return "<text>\n%s\n</text>\n" % row["context"] in text and text.endswith("\n\n%s\n\n%s" % (row["question"], choices))


def with_load(request: Mapping[str, Any], panel: Mapping[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """(the request with its load spelled out, why it cannot run)."""
    if panel["benchmark"] != BENCHMARK:
        return dict(request), "only document panels take " + " and ".join(_LOAD) if set(_LOAD) & set(request) else None
    server, room = request["server"], max(panel["prompt_tokens"]) + request["limits"]["output_tokens_per_item"]
    problem = None
    if server["mode"] == "managed" and server["context_tokens"] < room:
        problem = "%s needs server.context_tokens of at least %d: its longest question and limits.output_tokens_per_item" % (panel["panel_id"], room)
    return {"concurrency": 1, "prompt_cache": False, **request}, problem


def load_of(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The load in a request or in a run's identity. Empty for every other panel."""
    return {name: settings[name] for name in _LOAD if name in settings}


def attached_problem(request: Mapping[str, Any], seen: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """What a server started by someone else says about itself. vLLM says neither."""
    if "concurrency" not in request or request["server"]["mode"] == "managed":
        return None
    if seen["slots"] is not None and seen["slots"] < request["concurrency"]:
        return "the server works on %d at a time, so %d questions would queue" % (seen["slots"], request["concurrency"])
    room = max(panel["prompt_tokens"]) + request["limits"]["output_tokens_per_item"]
    if seen["context_tokens_per_slot"] is not None and seen["context_tokens_per_slot"] < room:
        return "the server has %d tokens of context for each question, and %d are needed" % (seen["context_tokens_per_slot"], room)
    return None


def notes(usage: Mapping[str, Any], score: Mapping[str, Any]) -> Dict[str, Any]:
    """What else the harness saved about one item: prompt tokens the server reused, and whether it could read an answer."""
    return {"reused_input_tokens": usage.get("input_tokens_cache_read"), "answer_read": bool(score.get("extracted_prediction")) if score else None}


def most_at_once(log: bytes, starts: Sequence[int]) -> int:
    """The most questions llama-server worked on at the same moment. `starts` is where each attempt begins in its log."""
    most = 0
    for begin, end in zip(starts, [*starts[1:], len(log)]):
        busy = set()
        for event, slot in re.findall(rb"slot +(launch_slot_|release): id +(\d+) \|", log[begin:end]):
            (busy.add if event == b"launch_slot_" else busy.discard)(slot)
            most = max(most, len(busy))
    return most


def load_seen(request: Mapping[str, Any], panel: Mapping[str, Any], items: Sequence[Mapping[str, Any]], at_once: Optional[int]) -> Dict[str, Any]:
    """The report's account of the load. Null means nothing showed it."""
    answered = [item for item in items if item.get("model_reply")]
    reused = [item["reused_input_tokens"] for item in answered]
    return {**load_of(request), "most_at_once": at_once, "reused_input_tokens": sum(reused) if reused and None not in reused else None,
            "answers_not_read": sum(item["answer_read"] is False for item in answered), "same_letter_passes": panel["same_letter_passes"]}


def run_problem(request: Mapping[str, Any], panel: Mapping[str, Any], items: Sequence[Mapping[str, Any]], at_once: Optional[int]) -> Optional[str]:
    """Why a finished run gets no score although every question has a reply."""
    cap = request["limits"]["output_tokens_per_item"]
    for item, expected in zip(items, panel["prompt_tokens"]):
        if not item.get("model_reply"):
            continue
        if item["finish_reason"] == "max_tokens" and item["output_tokens"] < cap:
            return "context_was_full_before_a_reply_ended"
        if item["input_tokens"] is None or item["input_tokens"] < READ_AT_LEAST * expected:
            return "server_did_not_show_that_it_read_a_whole_document"
        if not request["prompt_cache"] and item["reused_input_tokens"]:
            return "server_reused_prompts_although_told_not_to"
    if at_once is not None and at_once < request["concurrency"]:
        return "load_was_not_reached"
    return None
