"""Document questions at a chosen load, for the public benchmark lane.

LongBench v2 asks one multiple-choice question about each whole document. This module
reads its data file, and checks that a run sent every document whole and really worked
on as many questions at once as it says. EvalScope writes the prompt and grades the
reply: there is no prompt, parser or scorer here. See runtime/public_harness/longbench_v2/README.md.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

BENCHMARK = "longbench_v2"
MAX_CONCURRENCY = 16
# Benchmarks of single, independent questions. Their harnesses take a number of questions to ask at once.
SEVERAL_AT_ONCE = ("ifbench", "mmlu_pro", "bbeh_mini", "super_gpqa", "gpqa_diamond", "live_code_bench")
# Token counts differ between models, but none reads English in much fewer tokens than o200k_base.
READ_AT_LEAST = 0.75
_LOAD = ("concurrency", "prompt_cache")
MAX_UNREAD = 0.10  # share of replies without an answer that EvalScope could read
# What a comparison of two model files on these panels has to say about itself.
NOTES = ["Replies in which EvalScope could not read an answer are counted like cut-off ones here.",
         "The first 24 questions serve to choose settings and are among these, so nothing chosen on them is confirmed here."]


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
        # Other panels may be asked several at once to save time. Nothing about their load is measured or checked,
        # and replies are then not reproducible from the seed. Only the harnesses' own option for it is used.
        if "prompt_cache" in request:
            return dict(request), "only document panels take prompt_cache"
        if request.get("concurrency", 1) > 1 and panel["benchmark"] not in SEVERAL_AT_ONCE:
            return dict(request), "%s is asked one question at a time" % panel["panel_id"]
        return dict(request), None
    server, room = request["server"], max(panel["prompt_tokens"]) + request["limits"]["output_tokens_per_item"]
    problem = None
    if server["mode"] != "attach" and server["context_tokens"] < room:
        problem = "%s needs server.context_tokens of at least %d: its longest question and limits.output_tokens_per_item" % (panel["panel_id"], room)
    return {"concurrency": 1, "prompt_cache": False, **request}, problem


def load_of(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The load in a request or in a run's identity. Empty for every other panel."""
    return {name: settings[name] for name in _LOAD if name in settings}


def attached_context(seen: Mapping[str, Any], models: Any, name: str) -> Optional[int]:
    """Tokens of context for each question, from llama-server's own report or vLLM's list of models."""
    listed = [model for model in (models or {}).get("data") or [] if model.get("id") == name]
    told = seen["context_tokens_per_slot"] if seen["context_tokens_per_slot"] is not None else listed[0].get("max_model_len") if listed else None
    return told if type(told) is int else None


def attached_problem(request: Mapping[str, Any], seen: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Why a server started by someone else cannot be used for documents."""
    if "concurrency" not in request or request["server"]["mode"] != "attach":
        return None
    if seen["slots"] is not None and seen["slots"] < request["concurrency"]:
        return "the server works on %d at a time, so %d questions would queue" % (seen["slots"], request["concurrency"])
    room = max(panel["prompt_tokens"]) + request["limits"]["output_tokens_per_item"]
    if seen["context_tokens_per_slot"] is None:
        return "the server does not say how much context each question gets, so it could cut documents without a word"
    if seen["context_tokens_per_slot"] < room:
        return "the server has %d tokens of context for each question, and %d are needed" % (seen["context_tokens_per_slot"], room)
    return None


def notes(usage: Mapping[str, Any], score: Mapping[str, Any]) -> Dict[str, Any]:
    """What else the harness saved about one item: prompt tokens the server reused, and whether it could read an answer."""
    return {"reused_input_tokens": usage.get("input_tokens_cache_read"), "answer_read": bool(score.get("extracted_prediction")) if score else None}


def work_at_once(log: bytes, starts: Sequence[int], full: int) -> Dict[str, Any]:
    """From llama-server's log: the most questions in progress at the same moment, and how much of its working time `full` were.

    `starts` is where each attempt begins. The share is null if the log's clock did not move.
    """
    most, working, loaded = 0, 0, 0
    for begin, end in zip(starts, [*starts[1:], len(log)]):
        busy, last = set(), None
        for clock, event, slot in re.findall(rb"(?m)^(?:(\d+\.\d\d\.\d{3}\.\d{3}) )?.*?slot +(launch_slot_|release): id +(\d+) \|", log[begin:end]):
            minutes, seconds, thousandths, millionths = map(int, (clock or b"0.0.0.0").split(b"."))
            now = ((minutes * 60 + seconds) * 1000 + thousandths) * 1000 + millionths
            if busy and last is not None:
                working += now - last
                loaded += (now - last) * (len(busy) >= full)
            last = now
            (busy.add if event == b"launch_slot_" else busy.discard)(slot)
            most = max(most, len(busy))
    return {"most_at_once": most, "share_of_time_at_full_load": round(loaded / working, 3) if working > 0 else None}


def running_at_once(log: bytes, full: int) -> Dict[str, Any]:
    """The same from vLLM's log, where it is a sample: about once a second the server writes how many requests are running.

    A load that lasted less than that can be missed, so this can be too low and never too high.
    """
    counts = [int(count) for count in re.findall(rb"Avg generation throughput: [\d.]+ tokens/s, Running: (\d+) reqs", log)]
    working = [count for count in counts if count]
    return {"most_at_once": max(working, default=0), "share_of_time_at_full_load": round(sum(count >= full for count in working) / len(working), 3) if working else None}


def unread(items: Sequence[Mapping[str, Any]]) -> List[str]:
    """Why a run with many unreadable replies cannot carry a verdict."""
    count = sum(not item["answer_read"] for item in items)
    return ["in %d of %d replies EvalScope could not read an answer" % (count, len(items))] if count > MAX_UNREAD * len(items) else []


def as_judged(before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Both runs' items, with an unreadable reply marked like one that was cut off: its grade says nothing about the answer.

    The same reply in both runs changed nothing, so it stays as graded even if it was unreadable.
    """
    sides: Tuple[List[Dict[str, Any]], List[Dict[str, Any]]] = ([], [])
    for pair in zip(before, after):
        same = pair[0]["reply_sha256"] == pair[1]["reply_sha256"]
        for side, item in zip(sides, pair):
            side.append({**item, "hit_token_cap": item["hit_token_cap"] or (not same and not item["answer_read"])})
    return sides


def guessing(score: Mapping[str, Any], size: int, same_letter: int, margin: float) -> List[str]:
    """Why this run could hide a loss: a model that guesses has none to show."""
    if score["wilson_95"][0] > same_letter / size and score["rate"] - same_letter / size >= margin:
        return []
    return ["it passed %d of %d. Always naming the same letter passes %d, and it must beat that clearly and by the margin, or a loss might not show" % (score["passed"], size, same_letter)]


def load_seen(request: Mapping[str, Any], panel: Mapping[str, Any], items: Sequence[Mapping[str, Any]], log: Optional[Path], attempts: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The report's account of the load, from the items and the log of a server that Runner started. Null means nothing showed it."""
    text = log.read_bytes() if log and log.is_file() else b""
    at_once = running_at_once(text, request["concurrency"]) if log and request["server"]["mode"] == "managed_vllm" else work_at_once(text, [one["server_log_start"] for one in attempts if one.get("asked")], request["concurrency"]) if log else {
        "most_at_once": None, "share_of_time_at_full_load": None}
    weights = dict(re.findall(r"(\S+?)(?:_Mapped)? model buffer size = +([\d.]+) MiB", text.decode("utf-8", errors="replace")))
    answered = [item for item in items if item.get("model_reply")]
    reused = [item["reused_input_tokens"] for item in answered]
    return {**load_of(request), **at_once, "model_mb_by_device": {name: float(size) for name, size in weights.items()} or None,
            "reused_input_tokens": sum(reused) if reused and None not in reused else None,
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
        if not request["prompt_cache"] and item["reused_input_tokens"] is None and request["server"]["mode"] == "managed":
            return "server_did_not_say_whether_it_reused_prompts"
    if at_once is not None and at_once != request["concurrency"]:
        return "load_was_not_reached" if at_once < request["concurrency"] else "server_did_more_at_once_than_asked"
    return None
