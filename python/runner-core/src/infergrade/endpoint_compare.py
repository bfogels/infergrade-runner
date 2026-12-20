"""Experimental: put two finished endpoint performance runs side by side. Asks no model.

The caller cannot choose the label. `controlled` means the same model files, settings and
cards, so only the engine build differs. Anything else is a `practical_deployment`: two
whole setups, each in a format its engine supports. A GGUF file and safetensors are never the
same weights, so llama.cpp against vLLM is always the second. One run each names no winner.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from . import card_readings, endpoint_performance as perf, managed_vllm as vllm, public_harness as lane

COMPARE_VERSION = "infergrade.endpoint_compare.experimental_v1"
CONTROLLED, PRACTICAL = "controlled", "practical_deployment"
MAX_CUT_OFF = 0.10  # share of replies that ran into the reply limit
MAX_PROMPT_DIFFERENCE = 0.01  # the random mark in front of documents moves the count by far less
# Fields of `request.server` that name the engine build rather than a setting.
_BUILD = {"binary_sha256"}


def load(folder: Path) -> Dict[str, Any]:
    """A complete run whose figures follow from its own requests."""
    try:
        report = lane._load(folder / "report.json")
    except (OSError, ValueError):
        raise lane.HarnessError("each folder needs the report.json of a finished run") from None
    check(report)
    return report


def _nonmeasurement(value: Any) -> bool:
    """Refuse explicit provenance conflicts, including those on a single request."""
    if isinstance(value, list):
        return any(map(_nonmeasurement, value))
    if not isinstance(value, dict):
        return False
    # A cached reply was not made by the server now. A reused prompt prefix (`cached_tokens`, `reused_prompt_tokens`) is ordinary and stays apart.
    flags = ("replay", "replayed", "simulated", "simulate", "simulation", "synthetic", "estimated", "externally_reported", "cached", "response_cached", "cached_response")

    def word(text: Any) -> str:
        return str(text).strip().lower()
    return any((word(key) in flags and item is not False)
               or (word(key) in ("origin", "evidence_class") and word(item) != "observed")
               or (word(key) in ("source", "evidence_source", "evidence") and word(item) in flags)
               or _nonmeasurement(item) for key, item in value.items())


def _consistent(rows: List[Mapping[str, Any]], level: Mapping[str, Any], documents: bool, most_tokens: Optional[int] = None) -> bool:
    """Every request agrees with itself, and its outcome with the lane's own rules in `endpoint_performance.account`."""
    for n, row in enumerate(rows):
        if type(row["request"]) is not int or row["request"] != n:
            return False
        if documents and row["kind"] != perf.KINDS[n % len(perf.KINDS)]:
            return False
        if type(row.get("started_ns")) is int and type(row.get("ended_ns")) is int and row["ended_ns"] < row["started_ns"]:
            return False
        first, total = row.get("first_answer_ms"), row.get("total_ms")
        if row["outcome"] == "answered" and first is not None and total is not None and first > total + perf.CLOCK_TOLERANCE_MS:
            return False
        if row["outcome"] == "answered" and not _answered(row, most_tokens):
            return False
    return not documents or level["unexpected_reuse"] is None or level["unexpected_reuse"] == perf.unexpected_reuse(rows)


def _answered(row: Mapping[str, Any], most_tokens: Optional[int]) -> bool:
    """What account() requires of an answered request: a normal ending, no more tokens than allowed, and an answer inside its own time."""
    tokens, first, began, ended = row.get("tokens"), row.get("first_answer_ms"), row.get("started_ns"), row.get("ended_ns")
    if row.get("finish_reason") not in ("stop", "length") or (tokens is not None and (type(tokens) is not int or tokens < 0)):
        return False
    if most_tokens is not None and ((tokens or 0) > most_tokens or row["finish_reason"] == "length" and (tokens or 0) < most_tokens):
        return False
    if type(first) not in (int, float) or first < 0 or type(began) is not int or type(ended) is not int:
        return False
    return first <= (ended - began) / 1e6 + perf.CLOCK_TOLERANCE_MS


# A run is stopped at its time limit, then the client and server are shut down. Longer than this past the limit is not one run.
OVERRUN_SECONDS = 300
_REPORTED_COUNTS = ("slots", "context_tokens_per_slot", "gpu_layers_offloaded", "gpu_layers_total")


def check(report: Any) -> None:
    if not isinstance(report, dict) or report.get("report_version") != perf.REPORT_VERSION or report.get("state") != "complete":
        raise lane.HarnessError("only complete endpoint performance runs can be compared")
    if report.get("stopped_by") is not None or report.get("server_failure"):
        raise lane.HarnessError("a report is not a completed measurement")
    check_measurement(report)
    if [level["concurrency"] for level in report["levels"]] != report["request"]["load"]["concurrency"]:
        raise lane.HarnessError("a run does not hold every load level")


def check_measurement(report: Mapping[str, Any]) -> None:
    """What a run got to, finished or not, must be a measurement whose figures follow from its own requests. The endpoint tuner uses this too."""
    if report.get("publishable", False) is not False or _nonmeasurement(report):
        raise lane.HarnessError("a report is not a completed measurement")
    if not report.get("hardware"):
        raise lane.HarnessError("a run was made by an older Runner that did not record the hardware; run it again")
    try:
        asked, levels = report["request"], report["levels"]
        # The report's own fields must agree with what was asked and with each other.
        if "stopped_by" not in report or (report["state"] == "complete") != (report["stopped_by"] is None) or report.get("server_failure") and report["stopped_by"] != "server_exited":
            raise lane.HarnessError("a report contradicts itself about how the run ended")
        if report["model_label"] != asked["model"]["label"]:
            raise lane.HarnessError("a report names another model than its request")
        wall = report["wall_seconds"]
        if type(wall) not in (int, float) or not 0 <= wall <= asked["limits"]["wall_seconds"] + OVERRUN_SECONDS:
            raise lane.HarnessError("a run took longer than its time limit allows")
        seen = report.get("reported_server") or {}
        if any(seen.get(name) is not None and (type(seen[name]) is not int or seen[name] < 0) for name in _REPORTED_COUNTS):
            raise lane.HarnessError("a report's server figures are not counts")
        # The lane refuses to start the load when these differ (`setting_problem`), so a report that has both cannot be from it.
        if asked["server"]["mode"] == "managed" and any(seen.get(name) is not None and seen[name] != wanted
                                                        for name, wanted in (("context_tokens_per_slot", asked["server"]["context_tokens"]), ("slots", asked["slots"]))):
            raise lane.HarnessError("the server reported another context size or number of slots than the run asked for")
        tier = {"managed": "managed_local_run", vllm.MODE: "managed_local_run", "attach": "community_observation"}.get(asked["server"]["mode"])
        if not tier or report["evidence_tier"] != tier:
            raise lane.HarnessError("a run's evidence tier contradicts its server mode")
        for level in levels:
            rows, target, thinking = level["requests"], asked["first_answer_target_ms"], asked["reply"]["thinking"]
            # The client's own duration is not in the requests. A recorded one shorter than them changes the result here.
            again = perf.summarize(rows, target, thinking, level["summary"]["seconds_to_drain"] or 0.0)
            shortened = perf.shortened_prompts(rows, asked["workload"])
            # Compared as JSON, so that false is not 0 and 4.0 is not 4.
            if type(level["concurrency"]) is not int or level["concurrency"] not in asked["load"]["concurrency"] or len(rows) != asked["load"]["requests_per_level"] \
                    or lane._digest([again, perf.by_kind(rows, target, thinking), perf.by_round(rows, target, thinking), level.get("shortened_prompts", shortened)]) \
                    != lane._digest([level["summary"], level["by_kind"], level.get("by_round"), shortened]) \
                    or not _consistent(rows, level, asked["workload"] in perf.CHATS, asked["reply"]["max_tokens"]):
                raise lane.HarnessError("a run's figures do not follow from its requests")
        problem = card_readings.section_problem(report["card_readings"]) if "card_readings" in report else None
        if problem:
            raise lane.HarnessError(problem)
    except (KeyError, TypeError, AttributeError, ValueError):
        raise lane.HarnessError("a report has an unexpected shape") from None


def context_tokens(report: Mapping[str, Any]) -> Optional[int]:
    return report["request"]["server"].get("context_tokens") or (report.get("reported_server") or {}).get("context_tokens_per_slot")


def cards(report: Mapping[str, Any]) -> Optional[List[str]]:
    """The cards a run could use. Empty for a machine without NVIDIA cards, None for a server Runner did not start."""
    server, hardware = report["request"]["server"], report["hardware"]
    if server["mode"] == vllm.MODE:
        return [str(card) for card in server["cards"]]
    if server["mode"] != "managed":
        return None
    if not server["gpu_layers"]:
        return []
    visible = hardware.get("visible_gpus")
    return [card.strip() for card in visible.split(",") if card.strip()] if visible is not None else [str(card) for card in range(len(hardware.get("gpus") or []))]


def card_models(report: Mapping[str, Any]) -> Optional[List[Optional[str]]]:
    """The model of each card a run used, without the driver. None in the list for a card the report does not identify."""
    used, here = cards(report), [card.rsplit(",", 1)[0].strip() for card in report["hardware"].get("gpus") or []]
    if used is None:
        return None
    if len(set(here)) == 1:  # then it does not matter which one
        return here[:1] * len(used)
    return [here[int(card)] if card.isdigit() and int(card) < len(here) else None for card in used]


def unmatched(first: Mapping[str, Any], second: Mapping[str, Any]) -> List[str]:
    """What differs in the question itself, so that the figures would answer two different ones."""
    one, two = first["request"], second["request"]
    pairs = {
        "the workload": [(report["request"]["workload"], report["workload_sha256"]) for report in (first, second)],
        "the load levels": (one["load"], two["load"]),
        "the reply limit": (one["reply"]["max_tokens"], two["reply"]["max_tokens"]),
        "the thinking mode": (one["reply"]["thinking"], two["reply"]["thinking"]),
        "the first answer target": (one["first_answer_target_ms"], two["first_answer_target_ms"]),
        "the request timeout": (one["limits"]["request_timeout_seconds"], two["limits"]["request_timeout_seconds"]),
        "the settings sent with each request": (one["body"], two["body"]),
        "the client": (first["client"], second["client"]),
        "the hardware": [{key: value for key, value in report["hardware"].items() if key != "visible_gpus"} for report in (first, second)]}
    found = [name for name, (a, b) in pairs.items() if a != b]
    contexts, used = [context_tokens(report) for report in (first, second)], [cards(report) for report in (first, second)]
    if None not in contexts and contexts[0] != contexts[1]:
        found.append("the context per session")
    if None not in used and len(used[0]) != len(used[1]):  # type: ignore[arg-type]
        found.append("the number of cards")
    models = [card_models(report) for report in (first, second)]
    if all(made is not None and None not in made for made in models) and sorted(models[0]) != sorted(models[1]):  # type: ignore[arg-type,type-var]
        found.append("the card model")
    return found


def label(first: Mapping[str, Any], second: Mapping[str, Any]) -> Dict[str, Any]:
    """`controlled` has to be earned. Everything that speaks against it is listed."""
    why = []
    if any(report["evidence_tier"] != "managed_local_run" for report in (first, second)):
        why.append("Runner did not start both servers, so their files and settings are unproven")
    if not same_weights(first, second):
        why.append("the weight files are not the same")
    files = [report["request"]["model"].get("files") or {} for report in (first, second)]
    changed = sorted(name for name in {*files[0], *files[1]} if files[0].get(name) != files[1].get(name) and not name.endswith(".safetensors"))
    if all(files) and changed:  # settings, tokenizer and chat template decide what the same weights do
        why.append("these model files differ or exist on one side only: " + ", ".join(changed))
    used = [cards(report) for report in (first, second)]
    if any(one is None or not all(card.isdigit() for card in one) for one in used):
        why.append("it is not known which cards a run used")
    elif used[0] != used[1]:
        why.append("the runs used different cards")
    settings = [{key: value for key, value in report["request"]["server"].items() if key not in _BUILD} for report in (first, second)]
    other = sorted(key for key in {*settings[0], *settings[1]} if settings[0].get(key) != settings[1].get(key))
    if other:
        why.append("these settings differ or exist on one side only: " + ", ".join(other))
    seen = [report.get("reported_server") or {} for report in (first, second)]
    for key in ("chat_template_sha256", "slots", "gpu_layers_offloaded", "quantization_method", "kv_cache_dtype"):
        if seen[0].get(key) != seen[1].get(key):
            why.append("the servers reported a different %s" % key)
    return {"label": PRACTICAL if why else CONTROLLED, "not_controlled_because": why}


def same_weights(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """Byte for byte. Two unknown files are not the same file."""
    found = [vllm.weights_sha256(model) if "files" in model else model.get("sha256") for model in (report["request"]["model"] for report in (first, second))]
    return None not in found and found[0] == found[1]


def weak_spots(report: Mapping[str, Any]) -> List[str]:
    """What a reader must know before believing this side's figures."""
    found = []
    if report["evidence_tier"] != "managed_local_run":
        found.append("Runner did not start this server, so its model and settings are unproven")
    elif not report["sampler_confirmed_by_server_log"]:
        found.append("the server's log does not confirm the sampler")
    if context_tokens(report) is None:
        found.append("the context per session is unknown")
    seen = report.get("reported_server") or {}
    on_card, layers = seen.get("gpu_layers_offloaded"), seen.get("gpu_layers_total")
    if report["request"]["server"].get("gpu_layers") == 0:
        found.append("the model ran on the processor, not on a card")
    elif layers and (on_card or 0) < layers:
        found.append("only %d of %d layers ran on the card, which makes this side slower" % (on_card or 0, layers))
    for level in report["levels"]:
        summary, where = level["summary"], "at %d at a time, " % level["concurrency"]
        if summary["withheld"]:
            found.append(where + summary["withheld"])
        if summary["peak_in_flight"] < level["concurrency"]:
            found.append(where + "only %d requests were ever open at once" % summary["peak_in_flight"])
        if summary["hit_token_cap"] > MAX_CUT_OFF * summary["scheduled"]:
            found.append(where + "%d of %d replies ran into the reply limit" % (summary["hit_token_cap"], summary["scheduled"]))
        if level.get("preemptions"):
            found.append(where + "vLLM started requests over %d times because memory for contexts ran out" % level["preemptions"])
        if report["request"]["workload"] in perf.CHATS and level["unexpected_reuse"] != 0:
            found.append(where + ("nobody knows how much of new documents was reused" if level["unexpected_reuse"] is None else
                                  "%d new questions were partly read before" % level["unexpected_reuse"]))
        slower = perf.slower_at_the_end(level.get("by_round"))
        if slower:
            found.append(where + slower)
        shortened = perf.shortened_prompts(level["requests"], report["request"]["workload"])
        if shortened:
            found.append(where + "the server counted far fewer prompt tokens than were sent in %d requests, as if it had shortened them" % shortened)
        elif shortened is None and report["request"]["workload"] in perf.CHATS:
            found.append(where + "the server did not count every prompt, so a shortened one would not show")
    return found


def _figures(summary: Mapping[str, Any]) -> Dict[str, Any]:
    names = ("scheduled", "answered", "failed", "finished", "hit_token_cap", "first_answer_ms", "withheld", "finished_ms", "on_time", "on_time_share", "tokens", "prompt_tokens", "reused_prompt_tokens")
    return {name: summary.get(name) for name in names}


def _side(level: Mapping[str, Any]) -> Dict[str, Any]:
    return {**_figures(level["summary"]), "on_time_per_second": level["summary"].get("on_time_per_second"), "preemptions": level.get("preemptions"),
            "by_kind": {kind: _figures(part) for kind, part in level["by_kind"].items()} if level["by_kind"] else None,
            "by_round": [{**_figures(part), **{key: part[key] for key in ("started_ns", "ended_ns")}} for part in level["by_round"]] if level.get("by_round") else None}


def _read_alike(first: Mapping[str, Any], second: Mapping[str, Any]) -> Optional[bool]:
    """Whether both servers counted the same prompt length for the same questions. None if a side did not answer all of them, or did not count."""
    a, b = (level["summary"] for level in (first, second))
    if any(summary["answered"] != summary["scheduled"] or not summary["prompt_tokens"] for summary in (a, b)):
        return None
    return math.isclose(a["prompt_tokens"], b["prompt_tokens"], rel_tol=MAX_PROMPT_DIFFERENCE)


def compare(first: Mapping[str, Any], second: Mapping[str, Any]) -> Dict[str, Any]:
    for report in (first, second):
        check(report)
    if observed_sha256(first) == observed_sha256(second):
        raise lane.HarnessError("these are copies of one run")
    differ = unmatched(first, second)
    if differ:
        raise lane.HarnessError("these runs cannot be compared, because they differ in: " + ", ".join(differ))
    alike = [_read_alike(a, b) for a, b in zip(first["levels"], second["levels"])]
    notes = []
    if not same_weights(first, second):
        notes.append("the weight files differ or are unknown, and nothing here shows that they come from the same model")
    if False in alike:
        notes.append("the servers counted different prompt lengths for the same questions, so the tokenizer or the chat template differs, or even the model")
    elif None in alike:
        notes.append("it is not shown that both servers read the questions alike")
    used = [cards(report) for report in (first, second)]
    if None in used:
        notes.append("it is unknown which cards an attached server used")
    elif not all(card.isdigit() for one in used for card in one):  # type: ignore[union-attr]
        notes.append("a run chose its cards by serial number or in CUDA's own order, so it is not known which ones it used")
        if any(None in (card_models(report) or []) for report in (first, second)):
            notes.append("this machine has different card models, and it is not shown that both runs used the same")
    elif used[0] != used[1]:
        notes.append("the runs used different cards of the same machine")
    sides = {name: {"engine": report.get("engine"), "build": (report.get("reported_server") or {}).get("build"), "engine_image": report.get("engine_image"), "model": report["request"]["model"],
                    "server": report["request"]["server"], "cards": cards(report), "evidence_tier": report["evidence_tier"], "weak_spots": weak_spots(report),
                    "report_sha256": lane._digest(report)} for name, report in (("first", first), ("second", second))}
    return {"compare_version": COMPARE_VERSION, "experimental": True, "publishable": False, **label(first, second),
            "workload": first["request"]["workload"], "workload_sha256": first["workload_sha256"], "reply": first["request"]["reply"],
            "first_answer_target_ms": first["request"]["first_answer_target_ms"], "context_tokens": context_tokens(first) or context_tokens(second),
            "sides": sides, "notes": notes,
            "levels": [{"concurrency": a["concurrency"], "first": _side(a), "second": _side(b), "read_alike": same}
                       for a, b, same in zip(first["levels"], second["levels"], alike)],
            "winner": None, "winner_withheld": "one run of each setup cannot name a winner; repeat both in alternating order, each time on a fresh server"}


def observed_sha256(report: Mapping[str, Any]) -> str:
    """The requests are what was observed. Summaries, durations and notes are derived or added, so they cannot make a copy another run."""
    return lane._digest([level["requests"] for level in report["levels"]])


def run(first: Path, second: Path) -> Dict[str, Any]:
    if first.resolve() == second.resolve():
        raise lane.HarnessError("a run cannot be compared with itself")
    return compare(load(first), load(second))
