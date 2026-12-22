"""Quality runs on the one pinned vLLM container, for the public benchmark lane.

managed_vllm starts, inspects and stops the server, as it does for speed runs. This module says which
requests the lane may send it, whether its log and counters account for the saved replies, and what the
report shows about the setup that really ran. It writes no prompt and grades nothing. See
docs/public_harness_lane.md.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import managed_vllm as vllm
from . import public_harness as lane

PROTOCOL = "paired_v1"  # the log check knows the plain greedy sampler and no other


def request_problem(request: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Why this pair of server and questions is refused before anything starts."""
    server, cap = request["server"], request["limits"]["output_tokens_per_item"]
    if request["protocol"] != PROTOCOL:
        return "managed vLLM supports the %s protocol only" % PROTOCOL
    if panel["benchmark"] in lane.MANY_REPLIES:
        return "managed vLLM supports panels with one reply per item only"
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


def early_problem(request: Mapping[str, Any], text: str) -> Optional[str]:
    """After the first replies: a wrong sampler stops the run. Passing proves nothing, because only the final check counts requests and tokens."""
    return vllm.sampler_problem(_sent(request), text[:text.rfind("\n") + 1])  # the server is still writing the last line


def evidence_problem(request: Mapping[str, Any], text: str, before: str, after: str, items: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """The final check: every request and token of this server belongs to a saved reply, and every request was greedy.

    A question that was asked twice, or got no usable reply, leaves more than the replies explain, and then nothing is scored.
    Weaker than for llama-server, whose log gives the length of each single reply. See vllm.NOT_IN_THE_LOG.
    """
    return vllm.evidence_problem(_sent(request), text, before, after, _replies(items))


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
                  items: Sequence[Mapping[str, Any]], recorded: Mapping[str, Any]) -> Dict[str, Any]:
    """What a report on vLLM holds besides the fields of every report."""
    pin, replies = vllm.load_pin(), _replies(items)
    return {"engine": "vllm", "engine_image": {key: pin[key] for key in ("image", "digest", "engine_version", "cuda")},
            "requested_server": {"image": vllm.image_reference(pin), "arguments": vllm.serve_options(request)},  # holds no path of this machine
            "accounting": {"replies": len(replies), "requests_logged": recorded["requests"], "reply_tokens": sum(row["tokens"] or 0 for row in replies),
                           "tokens_counted": recorded["output_tokens"], "not_shown_by_the_server": vllm.NOT_IN_THE_LOG},
            "operating_point": operating_point(request, seen) if seen else None, "server_removed": removed,
            "server_failure": vllm.diagnose(text, loading=False) if outcome == "server_exited" else None,
            "settings_not_used_by_the_engine": vllm.NOT_USED_BY_VLLM}
