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

PROTOCOL = "paired_v1"  # the plain greedy sampler, for two setups of one model
# reference_v1 as well: thinking on and the sampler from the model's card, as the capability index asks. default_v1 sends no thinking switch, and nobody has looked at what vLLM does then.
PROTOCOLS = (PROTOCOL, "reference_v1")
# Where each harness saves the ID and the model name of the server's reply. Checked in the pinned releases:
# EvalScope 1.16.0 models/utils/openai.py, Inspect 0.3.298 model/_openai.py.
REPLY_ID = {"evalscope": "id", "inspect": "response_id"}


def panel_problem(panel: Mapping[str, Any]) -> Optional[str]:
    """Why these questions cannot be asked on managed vLLM, whatever the request says."""
    if panel["benchmark"] in lane.MANY_REPLIES:
        return "managed vLLM supports panels with one reply per item only"
    if panel["benchmark"] == lane.bfcl.SINGLE_TURN:
        return "managed vLLM is started without a parser for tool calls, which this panel needs"
    if panel["harness"] not in REPLY_ID:
        return "managed vLLM needs a harness that saves the server's ID of each reply, and %s is not known to" % panel["harness"]
    return None


def request_problem(request: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Why this pair of server and questions is refused before anything starts."""
    server, cap = request["server"], request["limits"]["output_tokens_per_item"]
    if request["protocol"] not in PROTOCOLS:
        return "managed vLLM supports the %s protocols only" % " and ".join(PROTOCOLS)
    if panel_problem(panel):
        return panel_problem(panel)
    chosen = lane.sampler(request)
    if 0 < chosen["temperature"] < vllm.LEAST_TEMPERATURE or chosen.get("top_p") == 0:
        return "vLLM takes no top_p of 0, and raises a temperature between 0 and %s to that, so it would not use the requested sampler" % vllm.LEAST_TEMPERATURE
    if server["max_sessions"] < request.get("concurrency", 1):
        return "server.max_sessions must be at least concurrency, or questions would wait for a free place"
    if server["prefix_caching"] != request.get("prompt_cache", False):
        return "vLLM decides about reuse when it starts, so server.prefix_caching must be the same as prompt_cache, which is false if left out"
    if server["context_tokens"] < vllm.PROMPT_ROOM + cap:
        return "server.context_tokens must be at least %d plus limits.output_tokens_per_item" % vllm.PROMPT_ROOM
    return None


def _sent(request: Mapping[str, Any]) -> Dict[str, Any]:
    """What vLLM's log has to show. `request` can be a finished run's identity, which keeps the seed among the generation settings."""
    request = lane._asked(request) if "generation" in request else request
    return {"reply": {"max_tokens": request["limits"]["output_tokens_per_item"]}, **({} if _greedy(request) else {"sampler": vllm.sampled(lane.generation_config(request))})}


def _greedy(request: Mapping[str, Any]) -> bool:
    return request.get("protocol", PROTOCOL) == PROTOCOL or lane.sampler(request)["temperature"] == 0


def _replies(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [{"tokens": item["output_tokens"]} for item in items if item.get("model_reply")]


def origins(work: Path, label: str, panel: Mapping[str, Any]) -> List[Tuple[Any, Any]]:
    """(ID, model name) of every reply, as the server sent them and the harness saved them. For checks only: IDs stay out of the report.

    LiveCodeBench's are in the logs of the first pass, which asked: its relay passes the server's ID and model name on. The second pass only grades.
    """
    if lane.lcb.applies(panel):
        work = work.parent / lane.sandbox.COLLECT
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
    """The final check: every request and token of this server belongs to a saved reply, every reply to one request, and every request used the requested sampler.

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
            "settings_not_used_by_the_engine": vllm.NOT_USED_BY_VLLM if _greedy(request) else vllm.NOT_USED_WHEN_SAMPLING}


def report_problem(report: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Why a finished report does not show the server that its settings ask for, as far as the report alone can tell.

    A comparison asks this again about a run that `rescore` has held against its log and its replies. What the report says about vLLM is
    worked out again by the code that wrote it.
    """
    try:
        identity, (attempt, *others), server = report["identity"], report["attempts"], report["identity"]["server"]
        if report.get("engine") != "vllm" or server.get("mode") != vllm.MODE or report["evidence_tier"] != "managed_local_run":
            return "it is not clear which engine ran"
        if report["model_label"] != identity["model"]["label"] or not identity["model"]["files"]:
            return "it does not say which model it asked"
        problem = request_problem(identity, panel) or lane.documents.with_load(identity, panel)[1]
        if problem:
            return problem
        if others or lane._digest([attempt.get("number"), attempt.get("items_already_answered"), attempt.get("asked"), attempt.get("server_removed")]) != lane._digest([1, 0, True, True]):
            return "a run on managed vLLM has one attempt, carries nothing over and removes its container"
        problem = vllm.record_problem(identity, attempt["server"], attempt["server_after"])
        if problem:
            return problem
        if attempt["outcome"] != "finished" or lane._digest(report["reported_server"]) != lane._digest(attempt["server"]):
            return "its attempt did not finish, or on another server"
        recorded, cards = attempt["server_logged"], _cards(report)
        if [[card["card"], card["name"]] for card in cards] != [[card["card"], card["name"]] for card in attempt["server"]["placement"]]:
            return "the report names other cards than the server used"
        written = report_fields(identity, attempt["server"], "finished", True, "", report["items"], recorded, [], cards)
        # Only the log and the saved replies hold the IDs. A run with a score had all of them, each once.
        told, counted = report["accounting"] or {}, written["accounting"]
        counted.update(reply_ids_in_the_log=counted["replies"], models_named=1, reply_ids_sha256=told.get("reply_ids_sha256"))
        differs = [name for name, value in written.items() if name not in report or lane._digest(report[name]) != lane._digest(value)]
        if differs:
            return "its attempt does not show this %s" % ", ".join(differs)
        if not lane._SHA256.fullmatch(told["reply_ids_sha256"]) or server["image_digest"] != report["engine_image"]["digest"]:
            return "it does not say which replies or which image it is about"
        if recorded["requests"] != counted["replies"] or recorded["output_tokens"] != counted["reply_tokens"]:
            return "requests or tokens are not accounted for"
        return None
    except KeyError as error:
        return "it does not hold %s, which every run on managed vLLM writes" % error
    except (TypeError, AttributeError, ValueError):
        return "it does not show the server"


def _cards(report: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [{**card, "index": card["card"]} for card in report["cards"]]


def saved_problem(report: Mapping[str, Any], panel: Mapping[str, Any], text: str, saved: Sequence[Tuple[Any, Any]]) -> Optional[str]:
    """Why a finished report is not what this run left behind: first the report alone, then against the log and the saved replies.

    The counters before and after the questions are not saved, only their difference.
    """
    problem = report_problem(report, panel)
    if problem:
        return problem
    identity, attempt = report["identity"], report["attempts"][0]
    if vllm._arguments(text).get("max_num_seqs") != identity["server"]["max_sessions"]:
        return "vLLM's log names another session limit"
    other = [name for name, value in vllm.from_log(text).items() if name in attempt["server"] and lane._digest(attempt["server"][name]) != lane._digest(value)]
    if other:
        return "vLLM's log says something else about: " + ", ".join(other)
    written = report_fields(identity, attempt["server"], "finished", True, text, report["items"], attempt["server_logged"], saved, _cards(report))
    differs = [name for name, value in written.items() if lane._digest(report[name]) != lane._digest(value)]
    if differs:
        return "its log and its attempt do not show this %s" % ", ".join(differs)
    if len(vllm.logged_requests(text)) != attempt["server_logged"]["requests"]:
        return "requests or tokens are not accounted for"
    return vllm.sampler_problem(_sent(identity), text) or binding_problem(identity, text, saved)


# Two runs -----------------------------------------------------------------------------------------

_SAME = ("build", "chat_template_sha256", "context_tokens_per_slot", "slots", "tokens_per_batch", "cards_reach_each_other")
_WEIGHTS = (".safetensors", ".safetensors.index.json")
# What vLLM makes of a model folder and a format. Two starts with the same ones have to agree on it, or something else has changed.
_LOADED = ("architecture", "quantization_method", "compute_dtype", "kv_cache_dtype", "weight_format")


def unlike(first: Mapping[str, Any], second: Mapping[str, Any]) -> List[str]:
    """What the two servers did not have in common, although nobody asked for a difference."""
    one, two = first.get("reported_server") or {}, second.get("reported_server") or {}
    folders = [lane._digest([report["identity"]["model"].get("files"), report["identity"]["server"].get("format")]) for report in (first, second)]
    return [name for name in (*_SAME, *(_LOADED if folders[0] == folders[1] else ())) if one.get(name) != two.get(name)] + (["cards or their driver"] if first.get("cards") != second.get("cards") else [])


def compared(first: Mapping[str, Any], second: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """(what the comparison shows about the two model folders, notes). Nothing here changes a verdict."""
    files = [report["identity"]["model"]["files"] for report in (first, second)]
    other = sorted(name for name in set(files[0]) | set(files[1]) if files[0].get(name) != files[1].get(name))
    lengths = [[item.get("input_tokens") for item in report["items"]] for report in (first, second)]
    prompts = None if None in lengths[0] + lengths[1] else sum(a != b for a, b in zip(*lengths))

    def weights(report: Mapping[str, Any]) -> Dict[str, Any]:
        seen = report["reported_server"]
        return {"format": report["identity"]["server"]["format"], "described_by_the_model": seen["weight_format"], "computes_in": seen["compute_dtype"], "kv_cache": seen["kv_cache_dtype"]}
    sides = {name: weights(report) for name, report in (("comparator", first), ("candidate", second))}
    beside = [name for name in other if not name.endswith(_WEIGHTS)]
    notes = ["Two model folders were compared as vLLM loads them. The number type that it computes in and keeps its cache in is part of that."] if other or sides["comparator"] != sides["candidate"] else []
    if beside:
        notes.append("Besides the weights these files differ: %s. They can change how a prompt is split into tokens or where a reply ends, so a difference need not come from the weights." % ", ".join(beside))
    if prompts:
        notes.append("%d of %d prompts had another number of tokens on the two servers, so the models did not read the same input." % (prompts, len(lengths[0])))
    return {"engine_image": first["engine_image"], "cards": first["cards"], "same_on_both": {name: first["reported_server"][name] for name in _SAME}, "weights": sides,
            "model_files_that_differ": other, "prompts_with_another_token_count": prompts,
            "preemptions": {name: report["attempts"][0]["server_logged"]["preemptions"] for name, report in (("comparator", first), ("candidate", second))}}, notes
