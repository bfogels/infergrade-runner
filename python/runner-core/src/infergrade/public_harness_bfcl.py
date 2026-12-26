"""BFCL for the public benchmark lane: whole conversations with simulated tools, and single requests.

Lays out the pinned data where inspect_evals looks for it and reads whole conversations
from Inspect's native log. Contains no prompt, parser or scorer: inspect_evals asks,
runs the simulated tools and grades. A conversation is one item, never its turns.
A single-turn item is the shortest conversation: one request and one reply, and no tool is run.
See docs/bfcl_multi_turn.md and docs/bfcl_single_turn.md.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import hashlib
import http.server
import json
import math
from pathlib import Path
import re
import threading
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from infergrade import public_harness_inspect as inspect_log

BENCHMARK = "bfcl_multi_turn"
CATEGORIES = ("multi_turn_base", "multi_turn_long_context", "multi_turn_miss_func", "multi_turn_miss_param")
SINGLE_TURN = "bfcl_single_turn"
SINGLE_TURN_CATEGORIES = ("irrelevance", "live_irrelevance", "live_multiple", "live_parallel", "live_parallel_multiple", "live_simple",
                          "multiple", "parallel", "parallel_multiple", "simple_python")
BENCHMARKS = {BENCHMARK: CATEGORIES, SINGLE_TURN: SINGLE_TURN_CATEGORIES}
# A conversation that asks the model more often than this ends there, and the harness marks it
# wrong. The benchmark's authors stop a model too, after 20 steps in one user turn.
TURN_LIMIT = 50
_ANSWERED = ("stop", "max_tokens", "tool_calls")
_SCORER = "bfcl_scorer"
# How the checker's explanation starts, and the word a report uses for it.
_REASONS = {BENCHMARK: {"State mismatch": "state", "Response mismatch": "response"},
            SINGLE_TURN: {"Expected 1 function call": "number_of_calls", "Wrong number of function calls": "number_of_calls",
                          "Function name mismatch": "function_name", "No match found for": "no_expected_call_matches",
                          "Missing required parameter": "missing_parameter", "Missing parameter": "missing_parameter",
                          "Unexpected parameter": "unexpected_parameter", "Invalid value for": "value", "Invalid type for": "type",
                          "Nested type checking failed": "type", "Incorrectly produced a function call": "called_without_need"}}
# A single-turn item has one user turn, and no tool is run. These fields of a conversation say nothing there.
_MULTI_TURN_ONLY = ("user_turns", "user_turns_scheduled", "refused_tool_calls")
# The harness makes this replacement itself when it downloads the simulated tools.
_IMPORTS = ("from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.", "from ")
_progress: Dict[str, Any] = {}


def environment(home: Path, folder: Path, benchmark: str = BENCHMARK) -> Dict[str, str]:
    """Put a fresh copy of the benchmark's pinned files where the harness looks, so it never downloads."""
    pinned, cache = home / "scorers" / benchmark, folder / "inspect_evals"
    for source in sorted(path for path in pinned.rglob("*") if path.is_file()):
        rel = source.relative_to(pinned)
        tool = rel.parts[0] != "data"
        target = cache / "BFCL" / (Path("func_source_code") / rel.name if tool else Path(*rel.parts[1:]))
        target.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        target.write_bytes(data.replace(*(text.encode() for text in _IMPORTS)) if tool else data)
    return {"INSPECT_EVALS_CACHE_DIR": str(cache)}


def command(python: Path, panel: Mapping[str, Any], model: str, generation: Mapping[str, Any], logs: Path) -> List[str]:
    """Inspect's command, with the raw requests logged. A resume takes the turn limit from the earlier log.

    A single-turn item is asked once, so it gets no turn limit.
    """
    built = inspect_log.command(python, panel, model, generation, logs) + ["--log-model-api"]
    return built if "eval-retry" in built or panel["benchmark"] == SINGLE_TURN else built + ["--turn-limit", str(TURN_LIMIT)]


def server_problem(panel: Mapping[str, Any], seen: Mapping[str, Any]) -> Optional[str]:
    context = seen.get("context_tokens_per_slot")
    if context is not None and context < panel["min_context_tokens"]:
        return "this panel needs a context of at least %d tokens" % panel["min_context_tokens"]
    return None


# Reading conversations ----------------------------------------------------------------

def _canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _whole(value: Any, texts: Mapping[str, str]) -> Any:
    """Inspect keeps long texts once, beside the events that use them."""
    if isinstance(value, str) and value.startswith("attachment://"):
        return texts.get(value[len("attachment://"):], value)
    if isinstance(value, list):
        return [_whole(part, texts) for part in value]
    if isinstance(value, dict):
        return {key: _whole(part, texts) for key, part in value.items()}
    return value


def attempts(sample: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every request of a conversation as it was sent, with the reply or the error that came back.

    Inspect sends a failed request again, and logs each try.
    """
    texts, pool = sample.get("attachments") or {}, (sample.get("events_data") or {}).get("calls") or []
    found = []
    for event in sample.get("events") or []:
        if event.get("event") != "model":
            continue
        call, output = event.get("call") or {}, event.get("output") or {}
        request = dict(call.get("request") or {})
        if call.get("call_refs") is not None:
            request["messages"] = [message for start, end in call["call_refs"] for message in pool[start:end]]
        choice = (output.get("choices") or [{}])[0]
        found.append(_whole({
            "messages": request.get("messages") or [], "tools": request.get("tools"), "response": call.get("response"),
            "reply": choice.get("message") or {}, "stop": choice.get("stop_reason"), "usage": output.get("usage") or {},
            "seconds": output.get("time"), "error": event.get("error") or output.get("error") or call.get("error")}, texts))
    return found


def exchanges(sample: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The requests that got a reply. Only these belong to the conversation."""
    return [attempt for attempt in attempts(sample) if not attempt["error"]]


def _asked(messages: List[Mapping[str, Any]]) -> Tuple[int, List[Any]]:
    """(user turn, everything said to the model so far except its own replies and tool results)."""
    turn, before = -1, None
    for message in messages:
        role = message.get("role")
        turn += role == "user" and before != "user"
        before = role
    return turn, [message for message in messages if message.get("role") not in ("assistant", "tool")]


def sent_digests(conversation: List[Mapping[str, Any]], single: bool = False) -> List[str]:
    """For each user turn, one digest of what was asked so far and of the tools on offer.

    Raises ValueError unless every request repeats the one before it, unchanged, and adds to it.
    A `single` item is one request, taken whole: the benchmark can put a system message and earlier replies into it.
    """
    if single:
        if len(conversation) > 1:
            raise ValueError("more than one reply was asked for")
        return [_canonical({"asked": exchange["messages"], "tools": exchange["tools"]}) for exchange in conversation]
    digests: Dict[int, str] = {}
    before: List[Any] = []
    for exchange in conversation:
        messages = exchange["messages"]
        turn, asked = _asked(messages)
        if before and (messages[:len(before)] != before or len(messages) == len(before) or messages[len(before)].get("role") != "assistant"):
            raise ValueError("the history was changed between two requests")
        before = messages
        digest = _canonical({"asked": asked, "tools": exchange["tools"]})
        if digests.setdefault(turn, digest) != digest:
            raise ValueError("the question or the tools changed within one turn")
    if sorted(digests) != list(range(len(digests))):
        raise ValueError("a turn was never asked")
    return [digests[turn] for turn in range(len(digests))]


def item_digest(sample: Mapping[str, Any]) -> str:
    """Identity of the conversation, its starting state, tools and answer key, as Inspect loaded them."""
    metadata = {key: value for key, value in (sample.get("metadata") or {}).items() if not key.startswith("model_execution_")}
    given = sample.get("input")
    if isinstance(given, list):  # a single-turn item's question. Inspect gives each of its messages a new id in every run
        given = [{key: value for key, value in message.items() if key != "id"} for message in given]
    return _canonical({"id": sample.get("id"), "input": given, "target": sample.get("target"), "metadata": metadata})


def _said(message: Mapping[str, Any]) -> List[Any]:
    """A reply's visible text and its tool calls, without the random call ids."""
    content = message.get("content") or ""
    text = content if isinstance(content, str) else "".join(part.get("text") or "" for part in content if part.get("type") == "text")
    return [text, [[call.get("function"), call.get("arguments"), bool(call.get("parse_error"))] for call in message.get("tool_calls") or []]]


def _reasoning(message: Mapping[str, Any]) -> int:
    content = message.get("content") or ""
    return 0 if isinstance(content, str) else sum(len(part.get("reasoning") or "") for part in content if part.get("type") == "reasoning")


def _total(values: Sequence[Any]) -> Optional[float]:
    """The sum, or nothing at all if any part was not measured. A partial sum would look faster and shorter than it was."""
    if not values or any(type(value) not in (int, float) or not 0 < value < math.inf for value in values):
        return None
    return sum(values)


def _elapsed(sample: Mapping[str, Any], response_seconds: Optional[float]) -> Optional[float]:
    """Time per task: from the first question to the end, tool calls included, by Inspect's own clock.

    Unknown if a reply has no valid time, or if the replies together took longer than the whole.
    """
    whole = _total([sample.get("total_time")])
    if whole is None or response_seconds is None or whole < response_seconds - 0.05:  # both are rounded
        return None
    return whole


def _conversation(sample: Mapping[str, Any], panel: Mapping[str, Any], index: int, token_cap: int) -> Dict[str, Any]:
    """One outcome for one whole conversation. Holds no question, reply or tool text."""
    item, talk, single = sample["id"], exchanges(sample), panel["benchmark"] == SINGLE_TURN
    failed = [attempt["error"] for attempt in attempts(sample)]
    gave_up, failed = bool(failed and failed[-1]), [error for error in failed if error]
    if item_digest(sample) != panel["item_sha256"][index]:
        raise ValueError("saved conversation %s is not the pinned one" % item)
    try:
        sent = sent_digests(talk, single)
    except ValueError as error:
        raise ValueError("conversation %s: %s" % (item, error)) from None
    pinned = panel["sent_sha256"][index]
    if sent != pinned[:len(sent)]:
        raise ValueError("conversation %s was not asked as the benchmark asks it" % item)
    said = [_said(exchange["reply"]) for exchange in talk if exchange["reply"]]
    messages = sample.get("messages") or []
    given = sample.get("input")  # a single-turn item's question can hold earlier replies. They are not the model's
    own = len(given) if isinstance(given, list) else 0
    # The harness grades the calls of every assistant message, so what is skipped here has to be the pinned question itself.
    if [(message.get("role"), _said(message)) for message in messages[:own]] != [(message.get("role"), _said(message)) for message in given or [] if own]:
        raise ValueError("the saved conversation %s does not begin with the item's own messages" % item)
    if [_said(message) for message in messages[own:] if message.get("role") == "assistant"] != said:
        raise ValueError("the saved grade for conversation %s is for other replies" % item)
    tokens = [exchange["usage"].get("output_tokens") for exchange in talk]
    stopped = (sample.get("limit") or {}).get("type")
    real = not sample.get("error") and not gave_up and bool(talk) and stopped in (None, "turn") and all(
        exchange["stop"] in _ANSWERED and type(count) is int and 0 < count <= token_cap
        for exchange, count in zip(talk, tokens))
    # Only a conversation that reached its last turn, or was stopped by the turn limit, has an outcome.
    real = real and (len(sent) == len(pinned) or stopped == "turn")
    score = (sample.get("scores") or {}).get(_SCORER) or {}
    graded = real and len(sample.get("scores") or {}) == 1 and type(score.get("value")) in (int, float) and score["value"] in (0, 1)
    # The server's finish reason decides: a reply that ended by itself at exactly the limit is whole.
    cut = sum(exchange["stop"] == "max_tokens" or (count or 0) > token_cap or (count == token_cap and exchange["stop"] not in _ANSWERED)
              for exchange, count in zip(talk, tokens))
    texts = [text for text, _calls in said]
    read, response_seconds = [exchange["usage"].get("input_tokens") for exchange in talk], _total([exchange["seconds"] for exchange in talk])
    ended = stopped or ("stop" if real else "unfinished")
    if single and ended == "stop" and cut:  # one reply, so the item ends as its reply does
        ended = "max_tokens"
    outcome = {
        "item_id": item, "stratum": panel["strata"][index], "status": "graded" if graded else "ungraded", "model_reply": real,
        "scores": {"correct": float(score["value"])} if graded else None,
        # How the conversation ended. "error" and "unfinished" never count.
        "finish_reason": "error" if sample.get("error") else "turn_limit" if stopped == "turn" else ended,
        "hit_token_cap": cut > 0 or stopped is not None,
        # Null when any part is unknown, and then the conversation met no deadline. The grade stays.
        "input_tokens": _total(read), "output_tokens": _total(tokens),
        # Elapsed time of the task, tool calls included. A single-turn item has none, so it is the time of its reply.
        "seconds": response_seconds and round(response_seconds, 3) if single else _elapsed(sample, response_seconds),
        "response_seconds": response_seconds and round(response_seconds, 3),  # only the model's replies, summed
        "user_turns": len(sent), "user_turns_scheduled": len(pinned), "replies": len(talk), "reply_tokens": tokens,
        "largest_request_tokens": max(read) if _total(read) is not None else None,
        "tool_calls": sum(len(calls) for _text, calls in said),
        "refused_tool_calls": sum(bool(message.get("error")) for message in messages if message.get("role") == "tool"), "replies_cut_off": cut,
        # A user turn that got neither words nor a call back.
        "empty_answer": any(not text.strip() and not calls for text, calls in said),
        "reasoning_characters": sum(_reasoning(exchange["reply"]) for exchange in talk),
        "inline_think_tag": any("<think>" in text or "</think>" in text for text in texts),
        "grading_note": next((note for start, note in _REASONS[panel["benchmark"]].items() if str(score.get("explanation")).startswith(start)), None),
        "failed_attempts": len(failed), "gave_up": gave_up, "did_not_fit": gave_up and bool(re.search(r"context (size|length)", str(failed[-1]))),
        "reply_sha256": _canonical(said)}
    return {name: value for name, value in outcome.items() if not single or name not in _MULTI_TURN_ONLY}


def _samples(log: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [sample for sample in log.get("samples") or [] if sample.get("events")]


def ingest(logs: Path, panel: Mapping[str, Any], token_cap: int) -> List[Dict[str, Any]]:
    """One outcome per scheduled conversation, in panel order. Raises ValueError if any is not the pinned one."""
    path = inspect_log.latest_log(logs)
    positions = {item: index for index, item in enumerate(panel["item_ids"])}
    found: Dict[str, List[Dict[str, Any]]] = {}
    for sample in _samples(inspect_log._read(path)) if path else []:
        if sample["id"] not in positions:
            raise ValueError("the harness recorded items that were never scheduled")
        found.setdefault(sample["id"], []).append(_conversation(sample, panel, positions[sample["id"]], token_cap))
    return [found[item][0] if len(found.get(item, [])) == 1 else
            {"item_id": item, "stratum": panel["strata"][index], "status": "duplicated" if item in found else "missing", "scores": None}
            for item, index in positions.items()]


def progress(logs: Path) -> Tuple[int, int]:
    """(finished conversations, output tokens) saved so far. Reads the log again only when it changed, as it is large."""
    state = [(path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in sorted(logs.glob("*.json"))] if logs.is_dir() else []
    if _progress.get("state") != (str(logs), state):
        path = inspect_log.latest_log(logs)
        samples = inspect_log._finished(inspect_log._read(path)) if path else []
        tokens = sum(usage.get("output_tokens") or 0 for sample in samples for usage in (sample.get("model_usage") or {}).values())
        _progress.update(state=(str(logs), state), value=(len(samples), tokens))
    return _progress["value"]


def reply_lengths(item: Mapping[str, Any]) -> List[int]:
    return list(item["reply_tokens"])


def log_problem(logs: Path, items: List[Mapping[str, Any]], finished: bool) -> Optional[str]:
    """After a failed run: why, if known. After a finished one: was the declared limit used, and no other?"""
    if not finished:
        return "a_conversation_did_not_fit_the_context" if any(item.get("did_not_fit") for item in items) \
            else "the_server_kept_failing_on_one_reply" if any(item.get("gave_up") for item in items) else None
    path = inspect_log.latest_log(logs)
    config = ((inspect_log._read(path).get("eval") or {}).get("config") or {}) if path else {}
    others = [config.get(name) for name in ("message_limit", "token_limit", "time_limit", "working_limit", "cost_limit")]
    turns = None if owns(items) == SINGLE_TURN else TURN_LIMIT
    return None if config.get("turn_limit") == turns and not any(others) else "harness_used_other_settings"


def owns(items: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """The BFCL benchmark that all these items belong to, if any. Other benchmarks may use some of the same field names."""
    return next((name for name, categories in BENCHMARKS.items() if items and all(item.get("stratum") in categories for item in items)), None)


def summary(items: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """What the lane's own summary says differently here: totals are unknown if any conversation's are."""
    done = [item for item in items if "replies" in item]

    def total(name: str) -> Optional[float]:
        found = _total([item[name] for item in done])
        return found if found is None or type(found) is int else round(found, 3)

    single = owns(items) == SINGLE_TURN
    return {"input_tokens": total("input_tokens"), "output_tokens": total("output_tokens"), "generation_seconds": total("response_seconds"), "conversations": {
            **({} if single else {"elapsed_seconds_with_tool_calls": total("seconds")}), "model_response_seconds": total("response_seconds"),
            "without_known_time": sum(item["seconds"] is None for item in done), "ended": dict(sorted(Counter(item["finish_reason"] for item in done).items())),
            "replies": sum(item["replies"] for item in done), "tool_calls": sum(item["tool_calls"] for item in done),
            **({} if single else {"refused_tool_calls": sum(item["refused_tool_calls"] for item in done)}), "replies_cut_off": sum(item["replies_cut_off"] for item in done),
            "failed_attempts": sum(item["failed_attempts"] for item in done),
            "failed_because_of": dict(sorted(Counter(item["grading_note"] for item in done if item["grading_note"]).items())),
            "by_category": {name: {"scheduled": sum(item["stratum"] == name for item in items),
                                   "graded": sum(item["stratum"] == name and item["status"] == "graded" for item in items),
                                   "passed": int(sum(item["scores"]["correct"] for item in items if item["stratum"] == name and item["scores"]))}
                            for name in sorted({item["stratum"] for item in items})}}}


# Offline regrading --------------------------------------------------------------------

@contextlib.contextmanager
def replay(path: Path) -> Iterator[str]:
    """A loopback endpoint that repeats a saved reply only to exactly the same request."""
    saved: Dict[str, Any] = {}
    for sample in _samples(inspect_log._read(path)):
        for exchange in exchanges(sample):
            key = _canonical([exchange["messages"], exchange["tools"]])
            if saved.setdefault(key, exchange["response"]) != exchange["response"]:
                raise ValueError("two saved conversations asked the same and got different replies")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = saved.get(_canonical([asked.get("messages"), asked.get("tools")]))
            if reply is None:
                return self.send_error(404, "no saved reply to this request")
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d/v1" % server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
