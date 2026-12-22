"""Quality runs on the one pinned vLLM container, for the public benchmark lane.

managed_vllm starts, inspects and stops the server, as it does for speed runs. This module says which
requests the lane may send it, whether its log and counters account for the saved replies, and what the
report shows about the setup that really ran. It writes no prompt and grades nothing. See
docs/public_harness_lane.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import managed_vllm as vllm
from . import public_harness as lane

PROTOCOL = "paired_v1"  # the log check knows the plain greedy sampler and no other
# Where each harness saves the ID and the model name of the server's reply. Checked in the pinned releases:
# EvalScope 1.16.0 models/utils/openai.py, Inspect 0.3.298 model/_openai.py.
REPLY_ID = {"evalscope": "id", "inspect": "response_id"}


def request_problem(request: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Why this pair of server and questions is refused before anything starts."""
    server, cap = request["server"], request["limits"]["output_tokens_per_item"]
    if request["protocol"] != PROTOCOL:
        return "managed vLLM supports the %s protocol only" % PROTOCOL
    if panel["benchmark"] in lane.MANY_REPLIES:
        return "managed vLLM supports panels with one reply per item only"
    if panel["harness"] not in REPLY_ID:
        return "managed vLLM needs a harness that saves the server's ID of each reply, and %s is not known to" % panel["harness"]
    if server["max_sessions"] < request.get("concurrency", 1):
        return "server.max_sessions must be at least concurrency, or questions would wait for a free place"
    if server["prefix_caching"] != request.get("prompt_cache", False):
        return "vLLM decides about reuse when it starts, so server.prefix_caching must be the same as prompt_cache, which is false if left out"
    if server["context_tokens"] < vllm.PROMPT_ROOM + cap:
        return "server.context_tokens must be at least %d plus limits.output_tokens_per_item" % vllm.PROMPT_ROOM
    return None


def _sent(request: Mapping[str, Any]) -> Dict[str, Any]:
    return {"reply": {"max_tokens": request["limits"]["output_tokens_per_item"]}}


def _replies(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [{"tokens": item["output_tokens"]} for item in items if item.get("model_reply")]


def origins(work: Path, label: str, panel: Mapping[str, Any]) -> List[Tuple[Any, Any]]:
    """(ID, model name) of every reply, as the server sent them and the harness saved them. For checks only: IDs stay out of the report."""
    if panel["harness"] == "inspect":
        path = lane.inspect_log.latest_log(work)
        outputs = [sample["output"] for sample in lane.inspect_log._finished(lane.inspect_log._read(path))] if path else []
    else:
        outputs = [row.get("model_output") or {} for path in lane._native_files(work, "predictions", label, panel["benchmark"]) for row in lane._jsonl(path)]
    return [(output.get(REPLY_ID[panel["harness"]]), output.get("model")) for output in outputs]


def binding_problem(request: Mapping[str, Any], text: str, saved: Sequence[Tuple[Any, Any]]) -> Optional[str]:
    """vLLM returns the ID that it logs. So the saved replies and the logged requests must be the same IDs, each once, in any order."""
    if not saved or any(not isinstance(part, str) or not part for reply in saved for part in reply):
        return "replies_do_not_say_where_they_came_from"
    if {model for _, model in saved} != {request["model"]["label"]}:
        return "replies_name_another_model"
    asked, answered = [entry[0] if entry else None for entry in vllm.logged_requests(text)], [name for name, _ in saved]
    if len(set(asked)) < len(asked) or len(set(answered)) < len(answered) or set(asked) != set(answered):
        return "replies_are_not_from_this_server"
    return None


def early_problem(request: Mapping[str, Any], text: str) -> Optional[str]:
    """After the first replies: a wrong sampler stops the run. Passing proves nothing, because only the final check counts requests and tokens."""
    return vllm.sampler_problem(_sent(request), text[:text.rfind("\n") + 1])  # the server is still writing the last line


def evidence_problem(request: Mapping[str, Any], text: str, before: str, after: str, items: Sequence[Mapping[str, Any]], saved: Sequence[Tuple[Any, Any]]) -> Optional[str]:
    """The final check: every request and token of this server belongs to a saved reply, every reply to one request, and every request was greedy.

    A question that was asked twice, or got no usable reply, leaves more than the replies explain, and then nothing is scored.
    Still weaker than for llama-server, whose log gives the length of each single reply. See vllm.NOT_IN_THE_LOG.
    """
    return vllm.evidence_problem(_sent(request), text, before, after, _replies(items)) or binding_problem(request, text, saved)


def logged(text: str, before: str, after: str) -> Dict[str, Any]:
    """What vLLM itself recorded during the attempt. Null is unknown: a server that died answers no more questions."""
    counts = [vllm.counter(state, "generation_tokens") for state in (before, after)]
    return {"requests": len(vllm.logged_requests(text)),
            "output_tokens": None if None in counts else int(counts[1] - counts[0]),  # type: ignore[operator]
            "preemptions": vllm.preemptions(before, after)}


def operating_point(request: Mapping[str, Any], seen: Mapping[str, Any]) -> Dict[str, Any]:
    """The setup that ran, one line per property: what was asked for, what was observed and where.

    `observed` never comes from the request. Null means that nothing showed it, also where something was asked for.
    """
    settings = seen["settings"]

    def row(requested: Any, observed: Any, source: str) -> Dict[str, Any]:
        state = "unknown" if observed is None else "observed" if requested is None else "confirmed" if observed == requested else "differs"
        return {"requested": requested, "observed": observed, "state": state, "source": source}

    def setting(name: str) -> Dict[str, Any]:
        return row(settings[name]["requested"], settings[name]["effective"], settings[name]["source"])

    cache = seen["kv_cache_dtype"]
    return {
        # The server only says where it read the model. What lay there is what Runner itself read before the start.
        "model": {**setting("model"), "weights_sha256_read_by_runner": vllm.weights_sha256(request["model"])},
        "weight_format": setting("format"), "engine_build": setting("engine_version"), "engine_image": setting("image"),
        "chat_template_sha256": row(None, seen["chat_template_sha256"], "/tokenizer_info"),
        "cards": row(request["server"]["cards"], [card["card"] for card in seen["placement"]] or None, "nvidia-smi and docker top"),
        "context_tokens": setting("context_tokens"),
        # "auto" is a rule, not a precision: vLLM then follows the model's own type and does not print the result.
        "kv_cache_precision": {**row(None, None if cache == "auto" else cache, "start-up configuration"), "server_says": cache},
        "sessions": setting("max_sessions"), "tokens_per_batch": row(None, seen["tokens_per_batch"], "start-up log"),
        "prefix_caching": setting("prefix_caching")}


def report_fields(request: Mapping[str, Any], seen: Optional[Mapping[str, Any]], outcome: str, removed: Optional[bool], text: str,
                  items: Sequence[Mapping[str, Any]], recorded: Mapping[str, Any], saved: Sequence[Tuple[Any, Any]],
                  cards: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """What a report on vLLM holds besides the fields of every report."""
    pin, replies, names = vllm.load_pin(), _replies(items), [name for name, _ in saved]
    known = {entry[0] for entry in vllm.logged_requests(text) if entry}
    return {"engine": "vllm", "engine_image": {key: pin[key] for key in ("image", "digest", "engine_version", "cuda")},
            "requested_server": {"image": vllm.image_reference(pin), "arguments": vllm.serve_options(request)},  # holds no path of this machine
            "accounting": {"replies": len(replies), "requests_logged": recorded["requests"], "reply_tokens": sum(row["tokens"] or 0 for row in replies),
                           "tokens_counted": recorded["output_tokens"],
                           "reply_ids_in_the_log": len(known & {name for name in names if isinstance(name, str)}),
                           "reply_ids_sha256": lane._digest(sorted(names)) if names and all(isinstance(name, str) for name in names) else None,
                           "models_named": len({model for _, model in saved if isinstance(model, str) and model}), "not_shown_by_the_server": vllm.NOT_IN_THE_LOG},
            "operating_point": operating_point(request, seen) if seen else None, "server_removed": removed,
            # Read before the start. The driver in use cannot change while a container computes on the card.
            "cards": [{"card": int(card["index"]), "name": card["name"], "driver_version": card["driver_version"]} for card in cards],
            "server_failure": vllm.diagnose(text, loading=False) if outcome == "server_exited" else None,
            "settings_not_used_by_the_engine": vllm.NOT_USED_BY_VLLM}


def saved_problem(report: Mapping[str, Any], panel: Mapping[str, Any], text: str, saved: Sequence[Tuple[Any, Any]]) -> Optional[str]:
    """Why a finished report does not show the server that its settings ask for.

    The rules are those of the run, applied to what it saved. What the report says about vLLM is worked out again from the log, the
    replies and the attempt, by the code that wrote it. The counters before and after the questions are not saved, only their difference.
    """
    identity, (attempt, *others) = report["identity"], report["attempts"]
    problem = request_problem(identity, panel) or lane.documents.with_load(identity, panel)[1]
    if problem:
        return problem
    if others or lane._digest([attempt.get("number"), attempt.get("items_already_answered"), attempt.get("asked"), attempt.get("server_removed")]) != lane._digest([1, 0, True, True]):
        return "a run on managed vLLM has one attempt, carries nothing over and removes its container"
    server = identity["server"]
    asked = {name: server[name] for name in ("format", "context_tokens", "max_sessions", "memory_share", "prefix_caching", "reasoning_parser") if name in server}
    try:
        for state in (attempt["server"], attempt["server_after"]):
            wanted = {name: state["settings"][name]["requested"] for name in (*asked, "cards")}
            if lane._digest(wanted) != lane._digest({**asked, "cards": len(server["cards"])}) or not vllm.still_as_requested(identity, state):
                return "the server did not confirm the settings"
        if vllm._arguments(text).get("max_num_seqs") != server["max_sessions"]:
            return "vLLM's log names another session limit"
        recorded, cards = attempt["server_logged"], [{**card, "index": card["card"]} for card in report["cards"]]
        if [[card["card"], card["name"]] for card in cards] != [[card["card"], card["name"]] for card in attempt["server"]["placement"]]:
            return "the report names other cards than the server used"
        written = report_fields(identity, attempt["server"], "finished", True, text, report["items"], recorded, saved, cards)
        differs = [name for name, value in written.items() if name not in report or lane._digest(report[name]) != lane._digest(value)]
        if differs:
            return "its log and its attempt do not show this %s" % ", ".join(differs)
        accounted = written["accounting"]
        if len(vllm.logged_requests(text)) != recorded["requests"] or recorded["requests"] != accounted["replies"] or recorded["output_tokens"] != accounted["reply_tokens"]:
            return "requests or tokens are not accounted for"
        return vllm.sampler_problem(_sent(identity), text) or binding_problem(identity, text, saved)
    except KeyError as error:
        return "it does not hold %s, which every run on managed vLLM writes" % error
    except (TypeError, AttributeError):
        return "it does not show the server"
