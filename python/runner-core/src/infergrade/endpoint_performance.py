"""Experimental: how fast does one local server answer a fixed set of requests?

Runner starts or attaches to the server, runs unmodified NVIDIA AIPerf at each load
level, and accounts for every scheduled request. The same session handling as the
public benchmark lane. Results stay local and feed no score or recommendation.
See docs/endpoint_performance.md.
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
import json
import math
import os
import uuid
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from infergrade import __version__
from infergrade import agent_tasks
from infergrade import card_readings
from infergrade import long_documents
from infergrade import managed_vllm as vllm
from infergrade import public_harness as lane
from infergrade.atomic_json import write_json_atomic
from infergrade.process_locks import file_lock

REQUEST_VERSION = "infergrade.endpoint_performance_request.experimental_v1"
REPORT_VERSION = "infergrade.endpoint_performance_report.experimental_v1"
# The prompts of one pinned panel, used only as ordinary chat requests. Nothing is graded.
WORKLOADS = {"short-chat-30-v1": "ifbench-30-v1"}
# Public conversations about retrieved documents, with the retrieval results and the earlier answers fixed. Each asks three questions.
DOCUMENTS = "document-chat-30-v1"
KINDS = ("first", "follow_up", "fresh")
DOCUMENT_ROOM = 6144  # tokens for the longest request, 2,700 by one tokenizer, with room for wordier ones
CHATS = {DOCUMENTS: DOCUMENT_ROOM, **long_documents.ROOM}  # every workload that asks in conversations, with the tokens to keep for its longest request
ROUND = 90  # requests of all 30 conversations. A longer level asks them again without a pause, each time with new marks
SHORTENED = 0.8  # of the known length: a server that counts less read a shortened prompt. Models count 4 to 25% more or fewer tokens than o200k_base
REUSED_TOO_MUCH = 0.25  # of a prompt that shares only the chat template with anything earlier
LIMITS = {"wall_seconds": (30, 24 * 3600), "request_timeout_seconds": (1, 7200)}
# AIPerf's first-answer time may differ from the raw stream events by at most this much.
CLOCK_TOLERANCE_MS = 5.0
_NS = 1_000_000
OUTCOMES = ("answered", "no_answer", "failed", "missing", "timing_disagrees")
# How llama.cpp and vLLM refuse a question that does not fit.
_TOO_LONG = re.compile(r"maximum context length|context size")
# Ways models mark thinking inside the answer text. Others exist; see the docs.
THINKING_MARKERS = ("<think", "</think", "[think]", "[/think]", "<reasoning>", "<|channel|>", "<seed:think>", "\u25c1think\u25b7")


def validate_request(payload: Any) -> Dict[str, Any]:
    request = lane._exact(payload, "request", {"request_version": str, "workload": str, "model": dict, "server": dict,
                                               "load": dict, "reply": dict, "limits": dict}, {"first_answer_target_ms": int})
    if request["request_version"] != REQUEST_VERSION:
        raise lane.HarnessError("request_version must be %s" % REQUEST_VERSION)
    documents = request["workload"] in CHATS
    if not documents and request["workload"] not in WORKLOADS:
        raise lane.HarnessError("workload must be one of: %s" % ", ".join(sorted([*WORKLOADS, *CHATS])))
    load = lane._exact(request["load"], "load", {"concurrency": list, "requests_per_level": int})
    levels = load["concurrency"]
    if not 1 <= len(levels) <= 8 or any(type(n) is not int or not 1 <= n <= 64 for n in levels) or sorted(set(levels)) != levels:
        raise lane.HarnessError("load.concurrency must be 1 to 8 increasing whole numbers from 1 to 64")
    if not max(levels) <= load["requests_per_level"] <= 10000:
        raise lane.HarnessError("load.requests_per_level must be at least the highest concurrency and at most 10000")
    if documents and (load["requests_per_level"] % (len(KINDS) if load["requests_per_level"] < ROUND else ROUND) or max(levels) * len(KINDS) > load["requests_per_level"]):
        raise lane.HarnessError("%s asks 3 questions per conversation and has 30 conversations: load.requests_per_level must be a multiple of 3 up to 90, "
                                "or a multiple of 90, and at least 3 times the highest concurrency" % request["workload"])
    if documents and request["server"].get("mode") in ("managed", vllm.MODE) and type(request["server"].get("context_tokens")) is int and type(request["reply"].get("max_tokens")) is int \
            and request["server"]["context_tokens"] < CHATS[request["workload"]] + request["reply"]["max_tokens"]:
        raise lane.HarnessError("%s needs server.context_tokens of at least %d plus reply.max_tokens" % (request["workload"], CHATS[request["workload"]]))
    reply = lane._exact(request["reply"], "reply", {"max_tokens": int, "thinking": bool})
    if not 1 <= reply["max_tokens"] <= 65536:
        raise lane.HarnessError("reply.max_tokens is out of range")
    limits = lane._exact(request["limits"], "limits", {name: int for name in LIMITS})
    for name, (low, high) in LIMITS.items():
        if not low <= limits[name] <= high:
            raise lane.HarnessError("limits.%s must be between %d and %d" % (name, low, high))
    if request.get("first_answer_target_ms", 1) < 1:
        raise lane.HarnessError("first_answer_target_ms must be above 0")
    if request["server"].get("mode") == "attach" and not str(request["server"].get("url", "")).rstrip("/").endswith("/v1"):
        raise lane.HarnessError("server.url must end in /v1")
    if request["server"].get("mode") == vllm.MODE:
        model, server = vllm.validate(request["model"], request["server"])
        if server["max_sessions"] < max(levels):
            raise lane.HarnessError("server.max_sessions must be at least the highest concurrency, or requests would wait for a free place")
        if server["context_tokens"] < vllm.PROMPT_ROOM + reply["max_tokens"]:
            raise lane.HarnessError("server.context_tokens must be at least %d plus reply.max_tokens" % vllm.PROMPT_ROOM)
        if server["prefix_caching"] and not documents:
            raise lane.HarnessError("%s repeats its prompts at every level, so server.prefix_caching must be false" % request["workload"])
        if reply["thinking"] and "reasoning_parser" not in server:
            raise lane.HarnessError("with reply.thinking, server.reasoning_parser must say how vLLM tells thinking from the answer")
        return {**request, "model": model, "server": server}
    # Model and server follow the benchmark lane's rules, so check them with its own code.
    checked = lane.validate_request({"request_version": lane.REQUEST_VERSION, "panel": WORKLOADS.get(request["workload"], "ifbench-30-v1"),
                                     "protocol": "paired_v1", "model": request["model"], "server": request["server"],
                                     "limits": {"output_tokens_per_item": 1, "total_output_tokens": 1, "wall_seconds": 10,
                                                "request_timeout_seconds": 5}}, cache_types=True)
    return {**request, "model": checked["model"], "server": checked["server"]}


def request_body(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Settings added to every request. The same plain greedy sampling as the paired protocol."""
    plain = lane.generation_config({"protocol": "paired_v1", "limits": {"output_tokens_per_item": 1, "request_timeout_seconds": 5}})
    extra = {**plain["extra_body"], "chat_template_kwargs": {"enable_thinking": request["reply"]["thinking"]}}
    if request.get("workload") in CHATS:  # a follow-up may reuse what the server has already read
        extra["cache_prompt"] = True
    return {"temperature": 0.0, "seed": plain["seed"], "max_tokens": request["reply"]["max_tokens"], **extra}


def model_name(request: Mapping[str, Any]) -> str:
    return request["server"].get("model_name") or request["model"]["label"]


def conversations(spec: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], count: int, salt: str) -> List[List[List[Dict[str, str]]]]:
    """Three growing message lists per conversation: a first question, a follow-up on the same documents, and one with new documents.

    Passages, questions and answers are the dataset's own text. The only addition is a short random mark in front of the documents,
    so that nothing an earlier level or run has read can be reused. It is the same for a first question and its follow-up.
    """
    turns = {(row["conversation_id"], int(row["turn"])): row for row in rows}
    found = []
    for conversation in spec["conversation_ids"][:count]:
        first, third = turns[(conversation, 1)], turns[(conversation, 3)]
        said = [{"role": "user" if part["speaker"] == "user" else "assistant", "content": part["text"]} for part in third["input"]]
        if [part["role"] for part in said] != ["user", "assistant"] * 2 + ["user"]:
            raise lane.HarnessError("a conversation in the dataset has an unexpected shape")

        def about(row: Mapping[str, Any], kind: str, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
            mark = lane._digest([salt, conversation, kind])[:16]
            documents = [mark, *(passage["text"] for passage in row["contexts"])]
            return [{"role": "user", "content": "\n\n".join([*documents, messages[0]["content"]])}, *messages[1:]]
        found.append([about(first, "same", said[:1]), about(first, "same", said[:3]), about(third, "new", said)])
    return found


def client_command(home: Path, request: Mapping[str, Any], root: str, prompts: Path, output: Path, concurrency: int) -> List[str]:
    """AIPerf's own command line. Only public options."""
    name, size = model_name(request), request["load"]["requests_per_level"]
    if request["workload"] in CHATS:  # whole requests, sent as they are; a conversation's next question waits for the last answer
        data = ["--input-file", str(prompts), "--custom-dataset-type", "inputs_json", "--num-conversations", str(size // len(KINDS))]
    else:
        data = ["--input-file", str(prompts), "--custom-dataset-type", "single_turn", "--request-count", str(size),
                "--extra-inputs", json.dumps(request_body(request))]
    return [str(home / "venv/bin/python"), "-I", str(home / "venv/bin/aiperf"), "profile", "--model-names", name, "--url", root,
            "--endpoint-type", "chat", "--streaming", *data, "--dataset-sampling-strategy", "sequential",
            "--concurrency", str(concurrency), "--request-timeout-seconds", str(request["limits"]["request_timeout_seconds"]),
            "--random-seed", "1", "--use-server-token-count",
            "--tokenizer", "builtin", "--profile-export-level", "raw", "--output-artifact-dir", str(output),
            "--ui-type", "none", "--no-gpu-telemetry", "--no-server-metrics"]


def write_conversations(path: Path, request: Mapping[str, Any], spec: Mapping[str, Any], rows: Any) -> List[List[Dict[str, str]]]:
    """Write one level's requests for the client, each complete with its settings. Returns the messages in order."""
    build, size = long_documents.conversations if request["workload"] in long_documents.WINDOWS else conversations, request["load"]["requests_per_level"]
    chats = [chat for start in range(0, size, ROUND) for chat in build(spec, rows, min(ROUND, size - start) // len(KINDS), uuid.uuid4().hex)]
    fixed = {"model": model_name(request), "stream": True, "stream_options": {"include_usage": True}, **request_body(request)}
    path.write_text(json.dumps({"data": [{"session_id": "chat-%d" % number, "payloads": [{**fixed, "messages": messages} for messages in chat]}
                                         for number, chat in enumerate(chats)]}), encoding="utf-8")
    return [messages for chat in chats for messages in chat]


def client_settings(home: Path, scratch: Path) -> Dict[str, str]:
    """Keep the client offline and its working copy of the prompts private. UTC, because it writes times without a zone."""
    return {"TIKTOKEN_CACHE_DIR": str(home / "tiktoken"), "AIPERF_DATASET_MMAP_BASE_PATH": str(scratch), "TZ": "UTC"}


def _context_error(error: Any) -> bool:
    return isinstance(error, dict) and error.get("code") == 400 and bool(_TOO_LONG.search(str(error.get("message"))))


def _events(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """What the raw stream shows: when answer text began, how it ended, and the server's token count."""
    first, visible, text, thinking, finish, usage = None, None, [], False, None, {}
    failed, too_long, completion, done = False, False, None, False

    def note_error(error: Any) -> None:
        nonlocal failed, too_long
        if error is not None:
            failed = True
            too_long = too_long or _context_error(error)

    note_error(raw.get("error"))
    for response in raw.get("responses") or []:
        note_error(response.get("error"))
        for packet in response.get("packets") or []:
            with contextlib.suppress(ValueError, TypeError, AttributeError, KeyError):
                note_error(packet.get("error"))
                # AIPerf stores the SSE field and its value separately.
                named_error = packet.get("name") == "error" or (packet.get("name") == "event" and packet.get("value") == "error")
                if named_error:  # Even plain text or a truncated error must count.
                    failed = True
                if packet.get("name") in (None, "data") and packet["value"].strip() == "[DONE]":
                    done = True
                    if not finish:
                        failed = True  # a later packet cannot supply a missing finish
                    continue
                event = json.loads(packet["value"])
                note_error(event.get("error"))
                if named_error or event.get("type") == "error" or event.get("object") == "error":
                    note_error(event)
                usage = event.get("usage") or usage
                # One completion is requested. Never splice visible text from
                # one choice to a successful finish from another.
                if event.get("id") is not None:
                    if completion is not None and completion != event["id"]:
                        failed = True
                    completion = event["id"]
                choices = event.get("choices") or []
                if len(choices) > 1:
                    failed = True
                for choice in choices:
                    note_error(choice.get("error"))
                    index = choice.get("index", 0)
                    reason = choice.get("finish_reason")
                    if type(index) is not int or index != 0 or (reason and finish and reason != finish):
                        failed = True
                    delta = choice.get("delta") or {}
                    # A final chunk can contain both the answer and its finish.
                    # Usage can follow a finish, but generation cannot resume.
                    if (done and delta) or (finish and any(delta.get(key) for key in
                                                          ("content", "reasoning_content", "reasoning", "tool_calls", "function_call"))):
                        failed = True
                    finish = reason or finish
                    thinking = thinking or bool(delta.get("reasoning_content") or delta.get("reasoning"))
                    if delta.get("content"):
                        now = (response["perf_ns"] - raw["start_perf_ns"]) / _NS
                        first = now if first is None else first
                        visible = now if visible is None and delta["content"].strip() else visible
                        text.append(delta["content"])
    answer = "".join(text).lower()
    details = usage.get("completion_tokens_details") or {}
    return {"failed": failed, "context_too_small": too_long,
            "first_content_ms": first, "first_answer_ms": visible, "finish_reason": finish, "separate_thinking": thinking,
            "inline_thinking": any(marker in answer for marker in THINKING_MARKERS),
            "tokens": usage.get("completion_tokens"), "thinking_tokens": details.get("reasoning_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"), "reused_prompt_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}


def _by_request(path: Path, scheduled: int, turns: int = 1) -> Dict[int, Dict[str, Any]]:
    found: Dict[int, Dict[str, Any]] = {}
    for row in lane._jsonl(path):
        if row.get("metadata", {}).get("benchmark_phase") != "profiling":
            continue
        number = row["metadata"]["session_num"]
        if turns > 1:  # for conversations that is only the sending order, so use the names given to them
            chat, turn = re.fullmatch(r"chat-(\d+)", str(row["metadata"].get("conversation_id"))), row["metadata"].get("turn_index")
            number = int(chat.group(1)) * turns + turn if chat and type(turn) is int and 0 <= turn < turns else -1
        if number in found or not 0 <= number < scheduled:
            raise lane.HarnessError("the client recorded a request twice, or one that was never scheduled")
        found[number] = row
    return found


def _check_request_clocks(measured: Mapping[str, Any], raw: Mapping[str, Any], number: int) -> None:
    """Check the timestamps supplied by either export without filling in missing measurements."""
    def clock(key: str) -> Optional[int]:
        metric, exported = measured.get(key), raw.get(key)
        if any(t is not None and (type(t) is not int or t <= 0) for t in (metric, exported)):
            raise lane.HarnessError("invalid %s for request %d" % (key, number))
        if metric is not None and exported is not None and metric != exported:
            raise lane.HarnessError("the client's two records of request %d disagree on %s" % (number, key))
        return metric if metric is not None else exported

    start, end = clock("request_start_ns"), clock("request_end_ns")
    if start is not None and end is not None and end < start:
        raise lane.HarnessError("request %d ends before it starts" % number)


def _matches_setting(actual: Any, wanted: Any) -> bool:
    """Keep flags and integers distinct. A sampler value such as 0.0 may arrive as 0."""
    if isinstance(wanted, dict):
        return isinstance(actual, dict) and actual.keys() == wanted.keys() and all(_matches_setting(actual[k], v) for k, v in wanted.items())
    if type(wanted) is float:
        return type(actual) in (int, float) and actual == wanted
    return type(actual) is type(wanted) and actual == wanted


def account(output: Path, request: Mapping[str, Any], planned: Sequence[Any]) -> List[Dict[str, Any]]:
    """One row per scheduled request. Anything without a complete, visible answer stays in the count.

    `planned` holds the messages of every request in order, and repeats if there are fewer of them.
    """
    turns = len(KINDS) if request.get("workload") in CHATS else 1
    scheduled, sent = request["load"]["requests_per_level"], {"model": model_name(request), **request_body(request)}
    timeout_ns = request["limits"]["request_timeout_seconds"] * 1_000_000_000
    records = _by_request(output / "profile_export.jsonl", scheduled, turns)
    raws = _by_request(output / "profile_export_raw.jsonl", scheduled, turns)
    request_ids = set()
    rows = []
    for number in range(scheduled):
        record, raw = records.get(number), raws.get(number)
        row: Dict[str, Any] = {"request": number, "outcome": "missing", "first_answer_ms": None}
        if turns > 1:
            row["kind"] = KINDS[number % turns]
        rows.append(row)
        if not record:
            continue
        metadata, error = record["metadata"], record.get("error")
        started, ended = metadata.get("request_start_ns"), metadata.get("request_end_ns")
        if started and isinstance(error, dict) and error.get("type") == "TimeoutError" and not error.get("code"):
            ended = max(ended or 0, started + timeout_ns)  # the client logs the last event, not the time it gave up
        row.update(started_ns=started, ended_ns=ended)
        request_id = metadata.get("x_request_id")
        if raw and raw["metadata"].get("x_request_id") != request_id:
            raise lane.HarnessError("the client's two records of request %d are for different requests" % number)
        if request_id is not None:
            if not isinstance(request_id, str) or not request_id.strip() or request_id in request_ids:
                raise lane.HarnessError("invalid or repeated client request ID at request %d" % number)
            request_ids.add(request_id)
        # The two exports can carry different parts of a failure. Preserve a
        # context stop even when the metrics record only shows cancellation.
        seen = _events(raw) if raw else None
        sources = (metadata, raw["metadata"]) if raw else (metadata,)
        skipped = any(source.get("context_overflow_skip") for source in sources)
        if skipped or _context_error(error) or (seen and seen["context_too_small"]):
            row["context_too_small"] = True
        if error or skipped or any(source.get("was_cancelled") for source in sources):
            row["outcome"] = "failed"
            continue
        if not raw or seen is None:
            continue
        _check_request_clocks(metadata, raw["metadata"], number)
        payload = raw.get("payload") or {}
        options, count = payload.get("stream_options", {}), payload.get("n", 1)
        if payload.get("stream", True) is not True or type(count) is not int or count != 1 \
                or not isinstance(options, dict) or options.get("include_usage", True) is not True \
                or any(not _matches_setting(payload.get(key), wanted) for key, wanted in sent.items()) \
                or payload.get("messages") != planned[number % len(planned)]:
            raise lane.HarnessError("request %d was not sent as requested" % number)
        metrics = record.get("metrics") or {}
        reported, first_token, total = [(metrics.get(name) or {}).get("value") for name in
                                        ("time_to_first_output_token", "time_to_first_token", "request_latency")]
        row.update({key: seen[key] for key in ("finish_reason", "separate_thinking", "inline_thinking", "tokens", "thinking_tokens", "prompt_tokens", "reused_prompt_tokens")},
                   first_token_ms=first_token, total_ms=total)
        if seen["failed"] or raw.get("status") != 200 or seen["finish_reason"] not in ("stop", "length") or (seen["tokens"] or 0) > request["reply"]["max_tokens"]:
            row["outcome"] = "failed"  # an error, a filtered or cut stream, or an ignored token limit
        elif seen["finish_reason"] == "length" and (seen["tokens"] or 0) < request["reply"]["max_tokens"]:
            row.update(outcome="failed", cut_off_early=True)  # or nothing shows that it was not; it would otherwise look fast
        elif seen["first_answer_ms"] is None:
            row["outcome"] = "no_answer"
        elif reported is None or abs(reported - seen["first_content_ms"]) > CLOCK_TOLERANCE_MS:
            row["outcome"] = "timing_disagrees"
        else:  # the client counts blank lines as output; a reader does not
            row.update(outcome="answered", first_answer_ms=seen["first_answer_ms"])
    return rows


def _client_time(value: str) -> datetime:
    # Python 3.8–3.10 require three or six fractional digits. Match newer
    # fromisoformat's microsecond precision for AIPerf's local timestamps.
    match = re.fullmatch(r"(.+[T ]\d{2}:\d{2}:\d{2})\.([0-9]+)", value)
    if match:
        value = match[1] + "." + match[2][:6].ljust(6, "0")
    return datetime.fromisoformat(value)


def client_seconds(output: Path) -> float:
    """How long the client worked on the level. A failed request's own record ends at its last event, which can be much earlier.

    Only the duration is used: the client writes both times without a time zone.
    """
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        totals = json.loads((output / "profile_export_aiperf.json").read_text(encoding="utf-8"))
        return (_client_time(totals["end_time"]) - _client_time(totals["start_time"])).total_seconds()
    return 0.0


# Error types worth naming when the client fails before any request. Anything else in its log stays private.
_KNOWN_ERRORS = re.compile(r"\b(ConnectionError|ProxyError|TimeoutError|PermissionError|FileNotFoundError|ModuleNotFoundError|ImportError|"
                           r"MemoryError|ZMQError|OSError|ValueError|KeyError|RuntimeError|ValidationError|ServiceError|SSLError)\b")


def client_errors(private: Path) -> List[str]:
    """Why requests failed: the type and HTTP code of each failed request, and known error types from the client's log.

    The log itself can hold prompts, paths and the model name, so nothing else is taken from it.
    """
    found = set()
    for path in private.glob("load-*/profile_export.jsonl"):
        for error in (row.get("error") for row in lane._jsonl(path)):
            if isinstance(error, dict):
                code, name = error.get("code"), str(error.get("type"))
                found.add("HTTP %d" % code if type(code) is int else name if re.fullmatch(r"[A-Z][A-Za-z]{2,40}", name) else "other")
    log = private / "client.log"
    found.update(_KNOWN_ERRORS.findall(log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""))
    return sorted(found)


def percentile(values: Sequence[Optional[float]], share: float) -> Optional[float]:
    """Nearest rank over every scheduled request. None if that rank is a request with no answer."""
    ranked = sorted(math.inf if value is None else value for value in values)
    found = ranked[max(0, math.ceil(share * len(ranked)) - 1)]
    return None if math.isinf(found) else found


def peak_in_flight(rows: Sequence[Mapping[str, Any]]) -> int:
    """The most requests open at one moment, so a load that was never reached is visible."""
    edges = [(row["started_ns"], 1) for row in rows if row.get("started_ns") and row.get("ended_ns")]
    edges += [(row["ended_ns"], -1) for row in rows if row.get("started_ns") and row.get("ended_ns")]
    open_now = most = 0
    for _, step in sorted(edges):
        open_now += step
        most = max(most, open_now)
    return most


def _total(rows: Sequence[Mapping[str, Any]], name: str) -> Optional[int]:
    """None if any answered request did not report it. Unknown is not zero."""
    values = [row.get(name) for row in rows if row["outcome"] == "answered"]
    return None if not values or None in values else sum(values)


def summarize(rows: List[Mapping[str, Any]], target_ms: Optional[int], thinking: bool = False,
              client_took: float = 0.0) -> Dict[str, Any]:
    count = {name: sum(row["outcome"] == name for row in rows) for name in OUTCOMES}
    starts, ends = ([row[key] for row in rows if row.get(key)] for key in ("started_ns", "ended_ns"))
    seconds = max((max(ends) - min(starts)) / 1e9, client_took) if starts and ends else None
    answered = [row for row in rows if row["outcome"] == "answered"]
    result: Dict[str, Any] = {"scheduled": len(rows), **count, "hit_token_cap": sum(row.get("finish_reason") == "length" for row in answered),
                              "cut_off_early": sum(bool(row.get("cut_off_early")) for row in rows),
                              "peak_in_flight": peak_in_flight(rows), "seconds_to_drain": seconds,
                              "tokens": _total(rows, "tokens"), "thinking_tokens": _total(rows, "thinking_tokens"),
                              "prompt_tokens": _total(rows, "prompt_tokens"), "reused_prompt_tokens": _total(rows, "reused_prompt_tokens"),
                              # A finished reply ended by itself. One that ran into max_tokens was answered but not finished, so here it is a miss.
                              "finished": sum(row.get("finish_reason") == "stop" for row in answered),
                              "finished_ms": {name: percentile([row.get("total_ms") if row["outcome"] == "answered" and row.get("finish_reason") == "stop" else None for row in rows], share)
                                              for name, share in (("p50", 0.5), ("p95", 0.95))},
                              "first_answer_ms": None, "withheld": None}
    if any(row.get("inline_thinking") for row in rows):
        result["withheld"] = "replies mix thinking into the answer text, so the first answer cannot be timed"
    elif thinking and not all(row["separate_thinking"] for row in answered):
        result["withheld"] = "thinking was requested but not reported separately, so the first text may not be an answer"
    elif count["timing_disagrees"] or count["missing"]:
        result["withheld"] = "the client's records are incomplete or disagree with the raw stream"
    else:
        times = [row["first_answer_ms"] for row in rows]
        result["first_answer_ms"] = {name: percentile(times, share) for name, share in (("p50", 0.5), ("p95", 0.95))}
        if target_ms is not None:
            on_time = sum(time_ms is not None and time_ms <= target_ms for time_ms in times)
            result.update(target_ms=target_ms, on_time=on_time, on_time_share=on_time / len(rows),
                          on_time_per_second=on_time / seconds if seconds else None)
    return result


def by_kind(rows: List[Mapping[str, Any]], target_ms: Optional[int], thinking: bool) -> Optional[Dict[str, Any]]:
    """The same figures for first questions, follow-ups and new documents. Rates belong to the whole level, so they are left out."""
    kinds = [kind for kind in KINDS if any(row.get("kind") == kind for row in rows)]
    parts = {kind: summarize([row for row in rows if row.get("kind") == kind], target_ms, thinking) for kind in kinds}
    return {kind: {key: value for key, value in part.items() if key not in ("peak_in_flight", "seconds_to_drain", "on_time_per_second")}
            for kind, part in parts.items()} or None


def by_round(rows: List[Mapping[str, Any]], target_ms: Optional[int], thinking: bool) -> Optional[List[Dict[str, Any]]]:
    """The same figures for each 90 requests of a long level, in the order they were planned, so that a server that slows down shows. None for a short one."""
    if len(rows) <= ROUND or not rows[0].get("kind"):
        return None
    found = []
    for start in range(0, len(rows), ROUND):
        part = rows[start:start + ROUND]
        begun, ended = ([row[key] for row in part if row.get(key)] for key in ("started_ns", "ended_ns"))
        figures = {key: value for key, value in summarize(part, target_ms, thinking).items() if key not in ("peak_in_flight", "seconds_to_drain", "on_time_per_second")}
        found.append({"started_ns": min(begun, default=None), "ended_ns": max(ended, default=None), **figures, "by_kind": by_kind(part, target_ms, thinking)})
    return found


def known_lengths(workload: str) -> Optional[Dict[str, Any]]:
    """The length of each planned request in o200k_base tokens, without the mark, and how far below the level's
    median ratio an honest model's count has been seen to go. None for a workload that has none."""
    return lane._load(lane._resources() / "workloads" / "request_tokens.json")["workloads"].get(workload)


def shortened_prompts(rows: List[Mapping[str, Any]], workload: str) -> Optional[int]:
    """Answered requests of which the server counted far fewer prompt tokens than were sent, as if it had cut them.

    A server that refuses a long request says so. One that silently drops the start of it answers very fast. Each request's
    count is compared with its known length, and that ratio with the level's median ratio, so that neither a wordier
    tokenizer nor a cut of every request hides one. llama.cpp and vLLM count the whole prompt, reused or not. None if the
    server did not count.
    """
    known = known_lengths(workload)
    answered = [row for row in rows if row["outcome"] == "answered"]
    if not known or not answered or any(type(row.get("prompt_tokens")) is not int for row in answered):
        return None
    lengths = known["lengths"]
    ratios = [row["prompt_tokens"] / lengths[row["request"] % len(lengths)] for row in answered]
    middle = sorted(ratios)[len(ratios) // 2]
    return sum(ratio < SHORTENED or ratio < known["least_of_median"] * middle for ratio in ratios)


def slower_at_the_end(rounds: Optional[Sequence[Mapping[str, Any]]]) -> Optional[str]:
    """The written rule for a long level: is its last round clearly slower than its first?

    Clearly slower means a median time to the first answer more than 1.5 times the first round's, a 95th percentile more
    than 2 times, a median time to a finished reply more than 1.5 times, or 5 points fewer on time. The first round
    includes a cold start, so the rule leans towards silence.
    """
    if not rounds or len(rounds) < 2:
        return None
    first, last = rounds[0], rounds[-1]
    found = []
    for field, share, name in (("first_answer_ms", "p50", "median first answer"), ("first_answer_ms", "p95", "95th percentile of the first answer"),
                               ("finished_ms", "p50", "median finished reply")):
        a, b = ((part.get(field) or {}).get(share) for part in (first, last))
        if a and b and b > (2.0 if share == "p95" else 1.5) * a:
            found.append("%s %.0f ms, against %.0f ms in the first" % (name, b, a))
        elif a and b is None:  # a percentile that falls on a failed request is null, which is worse than any time
            found.append("%s has none, because too many requests failed, against %.0f ms in the first" % (name, a))
    if first.get("on_time_share") is not None and last.get("on_time_share") is not None and last["on_time_share"] < first["on_time_share"] - 0.05:
        found.append("%d%% on time, against %d%%" % (round(100 * last["on_time_share"]), round(100 * first["on_time_share"])))
    if first.get("scheduled") and last.get("scheduled") and last["answered"] / last["scheduled"] < first["answered"] / first["scheduled"] - 0.05:
        found.append("%d of %d answered, against %d of %d" % (last["answered"], last["scheduled"], first["answered"], first["scheduled"]))
    if last.get("first_answer_ms") is None and first.get("first_answer_ms") is not None:
        found.append("no first answer could be timed")
    for kind in last.get("by_kind") or {}:  # follow-ups that lose what they reused hide among the others
        a, b = ((((side.get("by_kind") or {}).get(kind) or {}).get("first_answer_ms") or {}).get("p50") for side in (first, last))
        if a and b and b > 1.5 * a:
            found.append("median first answer of %s questions %.0f ms, against %.0f ms in the first" % (kind.replace("_", "-"), b, a))
    return "the last of %d rounds was clearly slower: %s" % (len(rounds), "; ".join(found)) if found else None


def unexpected_reuse(rows: List[Mapping[str, Any]]) -> Optional[int]:
    """First questions and new documents that the server had partly read before. Their times are then too good. None if the server did not say."""
    new = [row for row in rows if row.get("kind") in ("first", "fresh")]
    if _total(new, "reused_prompt_tokens") is None or _total(new, "prompt_tokens") is None:
        return None
    return sum(row["reused_prompt_tokens"] > REUSED_TOO_MUCH * row["prompt_tokens"] for row in new if row["outcome"] == "answered")


def level_problem(summary: Mapping[str, Any], exit_code: int) -> Optional[str]:
    """The client can exit 0 without sending anything, and non-zero because every request failed."""
    if summary["missing"]:
        return "client_records_incomplete"
    if summary["timing_disagrees"]:
        return "timing_disagrees"
    return "client_failed" if exit_code and summary["failed"] < summary["scheduled"] else None


def hardware() -> Dict[str, Any]:
    """What decides speed. A card is only called "named" if its number is not nvidia-smi's: chosen by serial number, or in CUDA's own order."""
    found, as_listed = agent_tasks.this_machine(), os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    visible = found["visible_gpus"]
    return {**found, "visible_gpus": visible and ",".join(card.strip() if card.strip().isdigit() and as_listed else "named" for card in visible.split(","))}


def runner_identity(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Which code made the report. A part is named only where the run used it."""
    return {"version": __version__, "performance_sha256": lane._sha256_file(Path(__file__)), "card_readings_sha256": lane._sha256_file(Path(card_readings.__file__)),
            **({"long_documents_sha256": lane._sha256_file(Path(long_documents.__file__))} if request["workload"] in long_documents.WINDOWS else {}),
            **({"managed_vllm_sha256": lane._sha256_file(Path(vllm.__file__))} if request["server"]["mode"] == vllm.MODE else {}),
            **({"kv_cache_sha256": lane._sha256_file(Path(lane.kv_cache.__file__))} if lane.kv_cache.FIELD in request["server"] else {})}


def run(payload: Any, output: Path, cache: Path, say: Callable[[str], None] = lambda line: None, beside_others: bool = False) -> Dict[str, Any]:
    """`beside_others` starts although another benchmark or model server is running, as the benchmark lane can. The report
    then says so: times measured beside another load are no timing evidence. Memory pressure still refuses."""
    request = validate_request(payload)
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise lane.HarnessError("the output folder is not empty; a performance run cannot be resumed")
    pins, documents = lane.load_pins(), request["workload"] in CHATS
    spec = lane.harness_pins(pins, "aiperf")
    home = lane.harness_home(spec, cache)
    client = lane.verify_prepared(home, spec)
    if documents:
        workload = lane._load(lane._resources() / "workloads" / (request["workload"] + ".json"))
        texts = long_documents.read(home, workload) if request["workload"] in long_documents.WINDOWS else lane._jsonl(home / "scorers" / workload["source"] / workload["file"])
    else:
        panel = lane.load_panel(WORKLOADS[request["workload"]])
        source = lane.harness_pins(pins, panel["harness"])
        lane.verify_prepared(lane.harness_home(source, cache), source, (panel["benchmark"],))
    managed, container = request["server"]["mode"] != "attach", request["server"]["mode"] == vllm.MODE
    slots = request["server"]["max_sessions"] if container else max(request["load"]["concurrency"])
    if managed and not container:
        lane.check_files(request)
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file_lock(cache / "benchmark.lock", blocking=False, busy_message="Another public benchmark run is active."):
        owner = vllm.owner_of(cache) if container else ""
        cards = vllm.check_machine(request, owner) if container else []
        before = lane.machine_sample()
        problem = lane.readiness_problem(before, not beside_others and lane.competing_benchmark(servers=managed))
        if problem:
            raise lane.HarnessError("not started: %s" % problem)
        private = output / "private"
        private.mkdir(parents=True, mode=0o700)
        (private / "home").mkdir(mode=0o700)
        if not documents:
            texts = [row["prompt"] for row in lane.read_rows(lane.harness_home(source, cache), panel)]
            prompts, planned = private / "prompts.jsonl", [[{"role": "user", "content": text}] for text in texts]
            prompts.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")
        port = lane._free_port() if managed else None
        base = "http://127.0.0.1:%d/v1" % port if managed else request["server"]["url"].rstrip("/")
        log, started, reason, seen = private / "server.log", time.monotonic(), None, None
        deadline, levels, confirmed = started + request["limits"]["wall_seconds"], [], False
        with lane._Stop() as stop, contextlib.ExitStack() as stack:
            process, log_start, count = None, 0, ""
            watch = stack.enter_context(card_readings.Watch())  # first in, so it leaves last and sees the server gone
            if container:
                process = stack.enter_context(vllm.container(request, cards, port, log, owner))
                watch.follow(lambda: vllm._docker("top", process.name, "-eo", "pid").stdout.split()[1:])
                say("loading the model")
                vllm.wait_ready(base, process, stop, min(deadline, time.monotonic() + vllm.LOAD_SECONDS), log)
                seen = vllm.observe(base, request, process, log)
                vllm.check_settings(request, seen)
                log_start, count = log.stat().st_size, vllm.metrics(base[:-3])
            else:
                if managed:
                    process = stack.enter_context(lane.leashed(lane.server_command(request, port, slots),
                                                               lane._base_env({"HOME": str(private / "home")}), log, private))
                    watch.follow(lambda: [process.pid])
                    say("loading the model")
                lane._wait_ready(base[:-3] + "/health" if managed else base + "/models", process, stop,
                                 min(deadline, time.monotonic() + (600 if managed else 10)), lambda: None)
                seen = lane.observe_server(base, request, log if managed else None)
                problem = lane.setting_problem(request, seen, slots)
                if problem:
                    raise lane.HarnessError(problem)
            first_count = count
            watch.mark("loaded")
            for concurrency in request["load"]["concurrency"]:
                say("%d at a time" % concurrency)
                folder, pressure = private / ("load-%d" % concurrency), 0
                if documents:
                    prompts = private / ("conversations-%d.json" % concurrency)
                    planned = write_conversations(prompts, request, workload, texts)
                with lane.leashed(client_command(home, request, base[:-3], prompts, folder, concurrency),
                                  lane.harness_env(home, private / "home", client_settings(home, private / "home")),
                                  private / "client.log", private) as child:
                    while child.poll() is None and reason is None:
                        time.sleep(0.5)
                        pressure = max(pressure, lane.machine_sample()["pressure_level"] or 0)
                        reason = stop.reason or ("server_exited" if managed and process.poll() is not None else None) \
                            or ("wall_time_limit" if time.monotonic() > deadline else None) \
                            or ("memory_pressure_critical" if pressure == 4 else None)
                requests = account(folder, request, planned)
                summary = summarize(requests, request.get("first_answer_target_ms"), request["reply"]["thinking"], client_seconds(folder))
                levels.append({"concurrency": concurrency, "peak_pressure_level": pressure or None, "summary": summary,
                               "by_kind": by_kind(requests, request.get("first_answer_target_ms"), request["reply"]["thinking"]),
                               "by_round": by_round(requests, request.get("first_answer_target_ms"), request["reply"]["thinking"]),
                               "unexpected_reuse": unexpected_reuse(requests) if documents else None,
                               "shortened_prompts": shortened_prompts(requests, request["workload"]), "requests": requests})
                if container:
                    count, earlier = vllm.metrics(base[:-3]), count
                    levels[-1]["preemptions"] = vllm.preemptions(earlier, count)
                if container and reason is None and (process.poll() is not None or not vllm.alive(base[:-3])):
                    reason = "server_exited"  # its web server can outlive the engine and fail every request politely
                if reason is None and (container or documents) and any(row.get("context_too_small") for row in requests):
                    reason = "context_too_small"
                reason = reason or level_problem(summary, child.returncode)
                if not managed and reason is None:
                    try:  # a dead server must not read as a server at its limit
                        lane._http_json(base + "/models", timeout=10)
                    except Exception:  # noqa: BLE001 - any failure means the same thing here
                        reason = "server_gone"
                if managed and reason is None:
                    replies = [row for level in levels for row in level["requests"] if row["outcome"] in ("answered", "no_answer")]
                    if replies:  # nothing to prove if the server refused every request
                        reason = vllm.evidence_problem(request, vllm._text(log, log_start), first_count, count, replies, sum(len(level["requests"]) for level in levels) - len(replies)) if container else lane.evidence_problem(
                            {"protocol": "paired_v1"}, lane._server_evidence(log), [{"model_reply": True, "output_tokens": row["tokens"]} for row in replies])
                        confirmed = reason is None
                if reason:
                    break
            watch.mark("finished")
            after = None
            if reason is None:
                after = vllm.observe(base, request, process, log) if container else lane.observe_server(base, request, log if managed else None)
            if after and (lane._replaced(seen, after) or container and not vllm.still_as_requested(request, after)):
                reason = "server_changed_during_the_run"
        if container and not process.stopped:
            reason = reason or "server_could_not_be_removed"
        report = {
            "report_version": REPORT_VERSION, "experimental": True, "publishable": False,
            "engine": "vllm" if container else "llama.cpp" if managed else None,
            "hardware": hardware(), "card_readings": watch.report(on_cards=container or managed and request["server"]["gpu_layers"] > 0),
            "state": "complete" if reason is None else "incomplete", "stopped_by": reason,
            "evidence_tier": "managed_local_run" if managed else "community_observation", "model_label": request["model"]["label"],
            "request": {**{key: request[key] for key in ("workload", "load", "reply", "limits")},
                        "first_answer_target_ms": request.get("first_answer_target_ms"), "body": request_body(request),
                        "model": {key: value for key, value in request["model"].items() if key not in ("path", "folder")},
                        "server": {key: value for key, value in request["server"].items() if key not in ("binary", "model_name")},
                        "model_name_sha256": lane._digest(request["server"]["model_name"]) if not managed else None,
                        "slots": slots if managed else None},
            "sampler_confirmed_by_server_log": confirmed and reason is None,
            "workload_sha256": lane._digest(workload) if documents else panel["rows_sha256"], "client": client, "reported_server": seen,
            "runner": runner_identity(request),
            "machine_before": before, "machine_after": lane.machine_sample(),
            "wall_seconds": round(time.monotonic() - started, 3), "levels": levels,
            "client_errors": client_errors(private) if reason else None}
        if beside_others:  # only where it says something
            report["beside_others"] = True
        if container:  # only where they say something
            pin = vllm.load_pin()
            report.update(engine_image={key: pin[key] for key in ("image", "digest", "engine_version", "cuda")}, server_removed=process.stopped,
                          server_failure=vllm.diagnose(vllm._text(log, log_start), loading=False) if reason == "server_exited" else None,
                          settings_not_used_by_the_engine=vllm.NOT_USED_BY_VLLM)
        write_json_atomic(str(output / "report.json"), report)
        return report


def add_arguments(parser: argparse.ArgumentParser) -> None:
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--request-file", help="Time the server this file describes.")
    action.add_argument("--compare", nargs=2, metavar=("FIRST", "SECOND"), help="Put two finished runs side by side. Takes their output folders and asks no model.")
    action.add_argument("--prepare-vllm", metavar="ORG/MODEL@COMMIT", help="Download the pinned vLLM image and one model. The only step that uses the network.")
    parser.add_argument("--output", help="A new folder for the run, or for the model files with --prepare-vllm.")
    parser.add_argument("--beside-others", action="store_true", help="Start although another benchmark or model server is running. The times are then no timing evidence.")


def command(args: argparse.Namespace) -> int:
    say = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731 - progress only; results go to stdout
    try:
        if not args.compare and not args.output:
            raise lane.HarnessError("--output is required")
        if args.prepare_vllm:
            print(json.dumps({"model": vllm.prepare(args.prepare_vllm, Path(args.output), say)}, indent=2))
            return 0
        if args.compare:
            from infergrade import endpoint_compare  # here, because it builds on this module
            print(json.dumps(endpoint_compare.run(*map(Path, args.compare)), indent=2))
            return 0
        payload = lane._load(Path(args.request_file))
        report = run(payload, Path(args.output), lane.default_cache(), say, beside_others=args.beside_others)
    except (lane.HarnessError, RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        print("error: a request or client file has an unexpected shape (%s)" % type(error).__name__, file=sys.stderr)
        return 2
    if report["state"] != "complete":
        print("details stay on this machine: %s" % (Path(args.output) / "private"), file=sys.stderr)
    print(json.dumps({"state": report["state"], "stopped_by": report["stopped_by"], "server_failure": report.get("server_failure"), "evidence_tier": report["evidence_tier"],
                      **({"beside_others": True} if report.get("beside_others") else {}),
                      "levels": [{"concurrency": level["concurrency"], **level["summary"], **({key: level[key] for key in ("by_kind", "unexpected_reuse")} if level["by_kind"] else {}),
                                  **{key: level.get(key) for key in ("shortened_prompts", "by_round")}, "slower_at_the_end": slower_at_the_end(level.get("by_round"))}
                                 for level in report["levels"]]}, indent=2))
    return lane.EXIT_CODES[report["state"]]
