#!/usr/bin/env python3
"""How fast does this machine run one model file, and what fits? (experimental)

  python3 scripts/speed_grid.py plan   --model spark-x2.6-4b
  python3 scripts/speed_grid.py run    --model spark-x2.6-4b --cards 0
  python3 scripts/speed_grid.py run    --model spark-x2.6-4b --check
  python3 scripts/speed_grid.py report --output speed-runs/spark-x2.6-4b-q4_k_m-cards-0

One command measures a small grid of context length by requests in parallel. Each cell is one
endpoint-performance run on a fresh pinned llama-server: unmodified AIPerf sends the lane's own
workload, and this command only chooses the cell, reads the report and sets it beside what the memory
estimate of context_capacity had said. The same command again continues a stopped run. Nothing is
uploaded, and nothing here says anything about how capable the model is.
See docs/speed-and-capacity.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/runner-core/src")]
import capability_index as index  # noqa: E402 - model presets, the pinned server, the model file, the machine, waiting
import server_packet_a as packet  # noqa: E402 - card selection, as it ran on the two-GPU server
import speed_grid_html  # noqa: E402
from infergrade import context_capacity as capacity  # noqa: E402
from infergrade import endpoint_performance as perf  # noqa: E402
from infergrade import long_documents  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade.atomic_json import write_json_atomic  # noqa: E402
from infergrade.memory_fit import GIB, MIB  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402

VERSION = "infergrade.speed_grid.experimental_1"
RECORD, REPORT = "speed-grid-run.json", "speed-grid-report"
# The lane's own workloads. A contract workload fills most of the window it is named for; the short prompts fill none. The longest
# is for 32,768 tokens, so a longer context is asked with that load and its prompts fill little of it: such a cell says what fits,
# and its speed is the speed of those prompts. The reports say so, by the share of the context that the prompts filled
# (speed_grid_html.filled, memory_only).
SHORT = "short-chat-30-v1"
CONTRACTS = {4096: "contract-chat-30-4k-v2", 8192: "contract-chat-30-8k-v1", 16384: "contract-chat-30-16k-v1", 32768: "contract-chat-30-32k-v1"}
REPLY_TOKENS = 256
CHECK = "speed-check-v0.1"  # the short speed run: the same cells on every machine, in runtime/speed_check/
MEMORY_MARK = "  ‡"  # after a row of the text report whose prompts filled less than half of its context
LIMIT = "limit"  # the context the model was trained for
# What is measured when nothing is named: (contexts, requests in parallel), for the whole grid and for --quick.
DEFAULTS = {"cuda": {False: ((8192, 32768, LIMIT), (1, 2, 4, 8)), True: ((8192, 32768), (1, 4))},
            "metal": {False: ((8192, 32768, LIMIT), (1, 2, 4)), True: ((8192,), (1, 2))},
            "cpu": {False: ((4096, 8192), (1, 2)), True: ((4096,), (1, 2))}}
CELL_MINUTES = {False: 90, True: 30}  # the longest one cell may take
REQUEST_SECONDS = 900  # the longest one request may take before it counts as failed
BUSY_SHARE = 0.5  # of the processors already at work when the command starts
SETTLED = ("measured", "did_not_fit", "did_not_load", "failed")  # a cell in one of these states is not asked again
NO_ROOM = index.NO_ROOM  # how the lane says that the server did not survive loading
# How llama.cpp, CUDA, Metal and Vulkan say that memory ran out, in the server's own log.
_NO_MEMORY = re.compile(r"out of memory|failed to allocate|unable to allocate|alloc(?:ation)? failed|OutOfDeviceMemory|OutOfHostMemory|insufficient memory|not enough memory|"
                        r"cannot allocate memory|bad_alloc", re.IGNORECASE)
_BUFFER = re.compile(r"(\S+?)(?:_Mapped)? (model|KV|compute) buffer size =\s*([\d.]+) MiB")
_KV = re.compile(r"llama_kv_cache: size =\s*([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers,\s*(\d+)/(\d+) seqs\)")


class GridError(RuntimeError):
    """The message is for the person at the terminal."""


# What is measured --------------------------------------------------------------------------------------

def load_model(name: str, label: Optional[str] = None) -> Dict[str, Any]:
    """One of the index run's listed models, a GGUF file, or the index run's model JSON file. Speed needs no sampler."""
    if name in index.MODELS:
        return dict(index.MODELS[name])
    path = Path(name).expanduser()
    if path.is_file() and path.suffix.lower() == ".gguf":
        named = label or re.sub(r"[^a-z0-9._-]+", "-", path.stem.lower()).strip("-.")[:64]
        return {"label": named, "path": str(path), "file": path.name, "cards": "0,1" if path.stat().st_size >= 18e9 else "0"}
    try:
        return index.load_model(name)
    except index.IndexError_ as error:
        raise GridError(str(error)) from None


def numbers(words: str, what: str, low: int, high: int) -> List[int]:
    found = []
    for word in words.replace(" ", "").split(","):
        if not word.isdigit() or not low <= int(word) <= high:
            raise GridError("%s takes whole numbers from %d to %d, separated by commas" % (what, low, high))
        found.append(int(word))
    return sorted(set(found))


def contexts_from(words: Optional[str], kind: str, quick: bool) -> List[Any]:
    """Context lengths per request, in tokens. `limit` stands for the context the model was trained for."""
    if not words:
        return list(DEFAULTS[kind][quick][0])
    found: List[Any] = []
    for word in words.replace(" ", "").lower().split(","):
        if word == LIMIT:
            found.append(LIMIT)
        elif word.isdigit() and 1024 <= int(word) <= 1_048_576 and int(word) % 256 == 0:
            found.append(int(word))
        else:
            raise GridError("--contexts takes token counts from 1024 to 1048576 in steps of 256, or the word limit, separated by commas")
    return found


def trained_context(path: str) -> Optional[int]:
    """The context length the file says the model was trained for. None if it does not say."""
    try:
        values = capacity._scan_gguf_metadata(path)
    except (OSError, ValueError, capacity.BenchError):
        return None
    found = values.get("%s.%s" % (values.get("general.architecture"), capacity.TRAINED_CONTEXT_KEY))
    return found if type(found) is int and found > 0 else None


def resolved(contexts: Sequence[Any], trained: Optional[int]) -> List[int]:
    """The contexts in tokens, smallest first. The model's limit is rounded down to a step the server keeps exactly."""
    found = set()
    for context in contexts:
        if context == LIMIT:
            if not trained:
                raise GridError("the model file does not name the context it was trained for, so --contexts cannot take the word limit")
            context = trained // 1024 * 1024
        elif trained and context > trained:
            raise GridError("the model was trained for %s tokens of context, so %s is too long" % (format(trained, ","), format(context, ",")))
        found.add(context)
    return sorted(found)


def workload_for(context: int, reply: int) -> str:
    """The lane's contract workload for the largest window that fits beside the reply, or its short prompts.
    Beyond 32,768 tokens that is still the 32k load: the context is held, and not filled."""
    fitting = [window for window, name in CONTRACTS.items() if perf.CHATS[name] + reply <= context]
    return CONTRACTS[max(fitting)] if fitting else SHORT


def requests_for(workload: str, parallel: int, quick: bool) -> int:
    """How many requests one cell sends: enough that the load is reached, more when there is time.

    A contract conversation is three requests, and the lane takes them in threes up to 90, then in nineties.
    """
    if workload == SHORT:
        return max(2 * parallel, 6) if quick else max(4 * parallel, 12)
    count = 3 * (max(parallel, 2) if quick else max(2 * parallel, 6))
    return count if count <= perf.ROUND else perf.ROUND * math.ceil(count / perf.ROUND)


def name_of(context: int, parallel: int) -> str:
    return "%dx%d" % (context, parallel)


def request_for(cell: Mapping[str, Any], setup: Mapping[str, Any], found: Mapping[str, str]) -> Dict[str, Any]:
    """One endpoint-performance request: this many requests at once, each with this context, on a server of its own."""
    return {"request_version": perf.REQUEST_VERSION, "workload": cell["workload"],
            "model": {"label": setup["model"]["label"], "path": found["model"], "sha256": found["model_sha256"]},
            "server": {"mode": "managed", "binary": found["server"], "binary_sha256": found["server_sha256"],
                       "context_tokens": cell["context"], "gpu_layers": setup["gpu_layers"]},
            "load": {"concurrency": [cell["parallel"]], "requests_per_level": cell["requests"]},
            "reply": {"max_tokens": setup["reply_tokens"], "thinking": False},
            "limits": {"wall_seconds": setup["cell_minutes"] * 60, "request_timeout_seconds": setup["request_seconds"]}}


# The estimate ----------------------------------------------------------------------------------------

def memory_budget(kind: str, seen: Mapping[str, Any], cards: Optional[str], given: Optional[float]) -> Tuple[int, str]:
    """The memory a cell has to fit into, and what it is: the chosen cards, or the machine."""
    if given:
        return int(given * GIB), "given with --memory-gb"
    if kind == "cuda" and cards:
        sizes = {str(gpu.get("index")): gpu.get("memory.total") for gpu in seen.get("gpus") or []}
        missing = [card for card in cards.split(",") if not str(sizes.get(card) or "").strip().isdigit()]
        if missing:
            raise GridError("nvidia-smi shows no card %s here" % ", ".join(missing))
        return sum(int(sizes[card]) for card in cards.split(",")) * MIB, "the memory of card%s %s" % ("s" if "," in cards else "", cards)
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"), "this machine's memory"


def estimates(path: str, budget: int, parallel: Sequence[int]) -> Dict[str, Any]:
    """What context_capacity makes of this file and this budget: its table, or why it gives none."""
    try:
        return capacity.plan_context_capacity(capacity.read_gguf_context_metadata(path), os.path.getsize(path), budget, list(parallel))
    except (capacity.InputError, OSError) as error:
        return {"status": "refused", "rows": [], "refusal_reasons": [{"code": "unreadable", "detail": str(error)}]}


def predicted(plan: Mapping[str, Any], context: int, parallel: int) -> Dict[str, Any]:
    """What the estimate says about one cell, before anything is loaded.

    `fits`: even the estimate's high range is inside the budget. `does_not_fit`: even its low range is not.
    `may_fit`: the budget lies between the two. `no_estimate`: the estimator does not cover this file, and says why.
    """
    if plan.get("status") != "estimated":
        return {"verdict": "no_estimate", "why": "; ".join("%s: %s" % (reason["code"], reason["detail"]) for reason in plan.get("refusal_reasons") or []) or "no estimate"}
    row = next(row for row in plan["rows"] if row["sequences"] == parallel)
    sure, at_best = (row[key]["max_context_per_sequence_tokens"] or 0 for key in ("conservative", "optimistic"))
    # The estimate's own figures for exactly this cell, from what the planner read and published, under the policy it names:
    # one cache with the full context for every layer, or the two caches of a file with sliding-window layers.
    estimate = capacity.estimate_cell(plan["model_metadata"], plan["inputs"]["artifact_size_bytes"], context, parallel)
    return {"verdict": "fits" if context <= sure else "may_fit" if context <= at_best else "does_not_fit",
            "low_bytes": estimate["estimate_range_low_bytes"], "high_bytes": estimate["estimate_range_high_bytes"],
            "kv_cache_bytes": estimate["kv_cache_bytes"], "budget_bytes": plan["inputs"]["memory_budget_bytes"], "policy": estimate["cache_layout_policy"],
            "largest_context_sure": sure or None, "largest_context_at_best": at_best or None}


def planned(setup: Mapping[str, Any], plan: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every cell of the grid, smallest first, with its workload and what the estimate says."""
    cells = []
    for context in setup["contexts"]:
        for parallel in setup["parallel"]:
            workload = workload_for(context, setup["reply_tokens"])
            cells.append({"cell": name_of(context, parallel), "context": context, "parallel": parallel, "workload": workload,
                          "requests": requests_for(workload, parallel, setup["quick"]), "predicted": predicted(plan, context, parallel)})
    return cells


def why_not_tried(cell: Mapping[str, Any], cells: Mapping[str, Mapping[str, Any]], try_all: bool) -> Optional[str]:
    """A cell that cannot fit is not loaded: the estimate rules it out, or a smaller cell has already failed for memory."""
    if try_all:
        return None
    said = cell["predicted"]
    if said["verdict"] == "does_not_fit":
        return "not tried: the estimate needs at least %s and %s. --try-all loads it anyway" % (gib(said["low_bytes"]), gib(said["budget_bytes"], "the budget is "))
    for other in cells.values():
        if other.get("state") == "did_not_fit" and other["context"] <= cell["context"] and other["parallel"] <= cell["parallel"]:
            return "not tried: %s tokens for each of %d at once already did not fit, and this needs more" % (format(other["context"], ","), other["parallel"])
    return None


# Reading one cell's run ----------------------------------------------------------------------------------

def server_said(log: Path) -> Dict[str, Any]:
    """What the server's own log says it allocated, and its last word if memory ran out. Works on every machine."""
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    buffers: Dict[str, Dict[str, float]] = {}
    for device, what, size in _BUFFER.findall(text):
        buffers.setdefault(what.lower(), {})
        buffers[what.lower()][device] = round(buffers[what.lower()].get(device, 0.0) + float(size), 2)
    caches = [{"mib": float(size), "cells": int(cells), "layers": int(layers), "sequences": int(used)} for size, cells, layers, used, _ in _KV.findall(text)]
    errors = [line.strip()[-300:] for line in text.splitlines() if _NO_MEMORY.search(line)]
    total = sum(sum(sizes.values()) for sizes in buffers.values())
    return {"buffers_mib": buffers or None, "buffers_total_mib": round(total, 1) if buffers else None,
            "kv_cache_mib": round(sum(cache["mib"] for cache in caches), 2) if caches else None, "kv_caches": caches or None,
            "memory_error": errors[-1] if errors else None}


def memory_seen(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Memory on the cards as nvidia-smi read it, where there are cards to read."""
    section = report.get("card_readings") or {}
    if section.get("state") != "measured":
        return {"cards": None, "why_not": section.get("because") or "not_measured"}
    used = [card for card in section["cards"] if card.get("used_by_this_run")]
    ours = [card.get("ours_peak_mib") for card in used]
    return {"cards": [{key: card.get(key) for key in ("card", "name", "memory_total_mib", "ours_peak_mib", "used_peak_mib", "lowest_free_mib", "not_ours_peak_mib")} for card in used],
            "ours_peak_mib": sum(ours) if ours and None not in ours else None, "why_not": None}


def middle(values: Sequence[float]) -> Optional[float]:
    return statistics.median(values) if values else None


def figures(report: Mapping[str, Any], context: int) -> Dict[str, Any]:
    """The cell's numbers, all from the requests that endpoint-performance accounted for.

    `first_token_ms`: the client's time to the first token of any kind, over every scheduled request, so a percentile that
    falls on a request without an answer is null. The lane's stricter `first_answer_ms` waits for visible answer text and
    is withheld when a model mixes thinking into its answer; a machine's speed shows in the first token either way.
    `tokens_per_second_one`: the median, over answered requests, of reply tokens per second from the first token to the last.
    `tokens_per_second_total`: all reply tokens over the time the whole load took, reading included.
    `reading`: requests the server had not read before, so their time to the first token is the time to read them.
    """
    level = report["levels"][0]
    summary, rows = level["summary"], level["requests"]
    answered = [row for row in rows if row["outcome"] == "answered"]
    rates = [(row["tokens"] - 1) / ((row["total_ms"] - row["first_token_ms"]) / 1000) for row in answered
             if (row.get("tokens") or 0) > 1 and row.get("total_ms") and row.get("first_token_ms") is not None and row["total_ms"] > row["first_token_ms"]]
    seconds, tokens = summary.get("seconds_to_drain"), summary.get("tokens")
    new = [row for row in answered if row.get("kind") in ("first", "fresh") and row.get("prompt_tokens") and row.get("first_token_ms")
           and (row.get("reused_prompt_tokens") or 0) <= perf.REUSED_TOO_MUCH * row["prompt_tokens"]]
    reading = None
    if new:
        rate = middle([(row["prompt_tokens"] - (row.get("reused_prompt_tokens") or 0)) / (row["first_token_ms"] / 1000) for row in new])
        reading = {"requests": len(new), "prompt_tokens": middle([row["prompt_tokens"] for row in new]), "seconds": round(middle([row["first_token_ms"] for row in new]) / 1000, 3),
                   "tokens_per_second": round(rate, 1), "full_context_seconds": round(context / rate, 3) if rate else None}
    first = summary.get("first_answer_ms") or {}
    began = [row.get("first_token_ms") if row["outcome"] == "answered" else None for row in rows]
    return {"scheduled": summary["scheduled"], "answered": summary["answered"], "failed": summary["failed"] + summary["no_answer"] + summary["missing"] + summary["timing_disagrees"],
            "hit_token_cap": summary["hit_token_cap"], "peak_in_flight": summary["peak_in_flight"], "seconds": round(seconds, 3) if seconds else None,
            "first_token_ms": {"p50": perf.percentile(began, 0.5), "p95": perf.percentile(began, 0.95)},
            "first_answer_ms": {"p50": first.get("p50"), "p95": first.get("p95")}, "first_answer_withheld": summary.get("withheld"),
            "tokens": tokens, "prompt_tokens": summary.get("prompt_tokens"), "reused_prompt_tokens": summary.get("reused_prompt_tokens"),
            "tokens_per_second_one": round(middle(rates), 2) if rates else None, "requests_timed": len(rates),
            "tokens_per_second_total": round(tokens / seconds, 2) if tokens and seconds else None,
            "reading": reading, "shortened_prompts": level.get("shortened_prompts"), "unexpected_reuse": level.get("unexpected_reuse")}


def remarks(found: Mapping[str, Any], parallel: int, errors: Sequence[str]) -> List[str]:
    """What a reader has to know before using this cell's numbers. Each line is a fact of this run."""
    said = []
    if found["failed"]:
        said.append("%d of %d requests got no usable answer%s; the times are of the others" % (found["failed"], found["scheduled"], " (%s)" % ", ".join(errors) if errors else ""))
    if found["peak_in_flight"] < parallel:
        said.append("only %d of the %d requests %s ever open at once, so this load was never reached" % (found["peak_in_flight"], parallel, "was" if found["peak_in_flight"] == 1 else "were"))
    if found["first_answer_withheld"]:
        said.append("first-token time shown, not first visible answer: %s" % found["first_answer_withheld"])
    if found["shortened_prompts"]:
        said.append("the server counted far fewer prompt tokens than were sent in %d requests, as if it had shortened them; their times are too good" % found["shortened_prompts"])
    if found["unexpected_reuse"]:
        said.append("%d new documents had partly been read before, so their reading times are too good" % found["unexpected_reuse"])
    if found["answered"] and found["hit_token_cap"] == found["answered"]:
        said.append("every reply ran into the limit of reply tokens")
    return said


def not_evidence(setup: Mapping[str, Any], report: Optional[Mapping[str, Any]], before: Mapping[str, Any]) -> List[str]:
    """Why this cell's times are no speed evidence for this machine. Empty when nothing speaks against them."""
    said = []
    if setup["gpu_layers"] == 0:
        said.append("the model ran on the processor, not on a card or GPU")
    if before.get("others_running"):
        said.append("another model server or benchmark was running on this machine")
    elif setup.get("shared_machine"):
        said.append("the run was told that it shares this machine")
    if before.get("busy"):
        said.append("the processors were already busy with other work when the command started")  # how busy is in the cell's `before`
    for card in ((report or {}).get("card_readings") or {}).get("cards") or []:
        if card.get("used_by_this_run") and card.get("activity_attributable") is False:
            said.append("card %s was not this run's alone (%s)" % (card.get("card"), ", ".join(card.get("not_attributable_because") or ["unknown"])))
    return said


def load_now() -> Dict[str, Any]:
    """How busy the processors are, and whether that is too busy to time anything.

    Asked once, when the command starts. Later the load average holds this command's own last cell, which is no other work.
    """
    cpus = os.cpu_count() or 1
    try:
        load = os.getloadavg()[0]
    except (OSError, AttributeError):
        load = None
    return {"load_average": round(load, 2) if load is not None else None, "cpus": cpus, "busy": load is not None and load > BUSY_SHARE * cpus}


def measure(cell: Dict[str, Any], setup: Mapping[str, Any], found: Mapping[str, str], folder: Path, cache: Path, say: Callable[[str], None],
            load: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Run one cell and say how it ended. Never raises for a cell that failed: the reason goes into its record.

    `load` is what the processors were doing when the command started.
    """
    if folder.exists():  # what a stopped attempt left; a performance run cannot be continued, so the cell starts over
        shutil.rmtree(folder)
    before = {"others_running": bool(lane.competing_benchmark()), "shared_machine": setup["shared_machine"], **(load or load_now())}
    outcome: Dict[str, Any] = {**cell, "state": "failed", "reason": None, "fit": None, "before": before, "commit": setup["commit"]}
    report, started, request = None, time.monotonic(), request_for(cell, setup, found)
    try:
        report = packet.on_gpus(setup["cards"], lambda: perf.run(request, folder, cache, say=lambda line: say("   " + line), beside_others=setup["shared_machine"]))
    except (RuntimeError, OSError) as error:  # the lane's refusals, and what the command line would print as an error
        outcome["reason"] = str(error)
    except (ValueError, LookupError) as error:
        outcome["reason"] = "a client file has an unexpected shape (%s)" % type(error).__name__
    outcome["wall_seconds"] = round(time.monotonic() - started, 1)
    log = folder / "private" / "server.log"
    outcome["server_said"] = server_said(log)
    outcome["not_evidence"] = not_evidence(setup, report, before)
    no_memory = outcome["server_said"]["memory_error"]
    if report is None:
        reason = outcome["reason"]
        if reason.startswith("interrupted"):
            outcome["state"] = "stopped"
        elif reason.startswith("not started:") or "benchmark run is active" in reason:
            outcome["state"] = "not_started"
        elif reason.startswith(NO_ROOM):
            outcome.update(state="did_not_fit" if no_memory else "did_not_load", fit=False if no_memory else None,
                           reason="did not fit: the server gave up while loading. Its log: %s" % no_memory if no_memory
                           else "the server exited while loading, and its log names no memory error; see %s" % log)
        return outcome
    outcome["server"] = {key: (report.get("reported_server") or {}).get(key) for key in ("build", "context_tokens_per_slot", "slots", "gpu_layers_offloaded", "gpu_layers_total")}
    outcome["memory"] = memory_seen(report)
    outcome["fit"] = True  # the server loaded and confirmed this context for this many slots
    if not report["levels"]:
        outcome.update(state="stopped" if report["stopped_by"] == "interrupted" else "failed", reason="loaded, then stopped before any request: %s" % report["stopped_by"])
        return outcome
    outcome["figures"] = figures(report, cell["context"])
    errors = perf.client_errors(folder / "private") if outcome["figures"]["failed"] else []
    outcome["remarks"] = remarks(outcome["figures"], cell["parallel"], errors)
    stopped, beside = report["stopped_by"], before["others_running"] or setup["shared_machine"]
    if stopped == "interrupted":
        outcome.update(state="stopped", reason="interrupted")
    elif stopped == "memory_pressure_critical" and beside:  # whose memory it was cannot be told, so this is no verdict on the cell
        outcome.update(state="failed", figures=None, fit=None, reason="loaded, then this machine's memory pressure became critical while it was shared with other work, "
                                                                     "so this does not say whether the cell fits")
    elif stopped == "memory_pressure_critical" or (stopped == "server_exited" and no_memory):
        outcome.update(state="did_not_fit", fit=False, figures=None,
                       reason="did not fit: it loaded, then %s" % ("memory pressure became critical under the load" if stopped == "memory_pressure_critical" else "the server gave up. Its log: %s" % no_memory))
    elif stopped:
        outcome.update(state="failed", figures=None, reason="loaded, then the run stopped: %s%s" % (stopped, " (%s)" % ", ".join(report.get("client_errors") or []) if report.get("client_errors") else ""))
    elif not outcome["figures"]["answered"]:
        outcome.update(state="failed", reason="loaded, but none of the %d requests was answered%s" % (outcome["figures"]["scheduled"], " (%s)" % ", ".join(errors) if errors else ""))
    else:
        outcome["state"] = "measured"
    if outcome["state"] != "measured":  # remarks are about numbers, and this cell shows none
        outcome["remarks"] = []
    return outcome


# The report --------------------------------------------------------------------------------------------

def gib(value: Optional[float], before: str = "") -> str:
    return "-" if value is None else "%s%.1f GiB" % (before, value / GIB)


def seconds(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return "%.2f s" % value if value < 10 else "%.0f s" % value if value < 600 else "%.0f min" % (value / 60)


def estimate_words(said: Mapping[str, Any]) -> str:
    if said["verdict"] == "no_estimate":
        return "no estimate"
    return "%s (%.1f to %.1f GiB)" % (said["verdict"].replace("_", " "), said["low_bytes"] / GIB, said["high_bytes"] / GIB)


def estimate_check(cell: Mapping[str, Any]) -> Optional[str]:
    """The estimate against what happened, in one line. None where there is nothing to check."""
    said, fit = cell["predicted"], cell.get("fit")
    if said["verdict"] == "no_estimate" or fit is None:
        return None
    verdict = {("fits", True): "as estimated", ("may_fit", True): "fits, which the estimate left open", ("does_not_fit", True): "FITS, though the estimate ruled it out",
               ("fits", False): "DID NOT FIT, though the estimate was sure", ("may_fit", False): "did not fit, which the estimate left open",
               ("does_not_fit", False): "as estimated"}[(said["verdict"], fit)]
    parts = [verdict]
    cache = (cell.get("server_said") or {}).get("kv_cache_mib")
    if cache is not None:
        parts.append("context cache %s MiB by the server, %s MiB estimated" % (format(round(cache), ","), format(round(said["kv_cache_bytes"] / MIB), ",")))
    ours, buffers = (cell.get("memory") or {}).get("ours_peak_mib"), (cell.get("server_said") or {}).get("buffers_total_mib")
    low, high = said["low_bytes"] / MIB, said["high_bytes"] / MIB
    if ours is not None:
        parts.append("%.1f GiB on the cards at the peak, %s the estimated range" % (ours / 1024, "below" if ours < low else "above" if ours > high else "inside"))
    elif buffers is not None:  # no card to read: the server's own account of its buffers, which leaves out what the process needs besides
        parts.append("%.1f GiB in the server's own buffers, %s the estimated range" % (buffers / 1024, "below" if buffers < low else "above" if buffers > high else "inside"))
    return "; ".join(parts)


def notes(cells: Sequence[Mapping[str, Any]]) -> List[Tuple[str, str]]:
    """Each reason and remark once, with the cells it is about: (cells, line). What holds for every measured cell is said once."""
    found: Dict[str, List[str]] = {}
    for cell in cells:
        for line in ([cell["reason"]] if cell.get("reason") else []) + list(cell.get("remarks") or []):
            found.setdefault(line, []).append("%s x %d" % (format(cell["context"], ","), cell["parallel"]))
    measured = sum(cell["state"] == "measured" for cell in cells)
    return [("every measured cell" if len(names) == measured > 1 and not line.startswith(("did not", "not tried", "loaded")) else ", ".join(names), line) for line, names in found.items()]


def summary_of(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Everything the three reports show. Cells that were not asked yet are there too, with the reason."""
    setup, done = record["setup"], record["cells"]
    cells = []
    for cell in planned(setup, record["estimate"]):
        one = dict(done[cell["cell"]]) if cell["cell"] in done else {**cell, "state": "not_run", "reason": "not run yet; the same command continues", "fit": None}
        one["estimate_check"] = estimate_check(one)
        cells.append(one)
    measured = [cell for cell in cells if cell["state"] == "measured"]
    doubts = sorted({line for cell in cells for line in cell.get("not_evidence") or []})
    return {"version": VERSION, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "setup": setup, "estimate": {
        key: record["estimate"].get(key) for key in ("status", "estimator_version", "policy_id", "cache_layout_policy", "refusal_reasons", "model_metadata")},
        "cells": cells, "notes": [{"cells": names, "note": line} for names, line in notes(cells)], "complete": all(cell["state"] in SETTLED + ("skipped",) for cell in cells),
        "measured": len(measured), "speed_evidence": bool(measured) and not doubts, "not_evidence": doubts}


def text_report(summary: Mapping[str, Any]) -> str:
    setup = summary["setup"]
    seen = setup["machine"]
    lines = ["InferGrade speed grid, experimental (%s)" % summary["version"], "",
             "Model     %s  (sha256 %s...)  %s, trained for %s tokens of context%s" % (
                 setup["model"]["label"], setup["model"]["sha256"][:16], gib(setup["model"]["bytes"]), format(setup["model"]["trained_context"], ",") if setup["model"]["trained_context"] else "an unknown number of",
                 " · quant by %s" % setup["model"]["source"]["provider"] if (setup["model"].get("source") or {}).get("provider") else ""),
             "Machine   %s · %s · cards %s · %s" % (", ".join(gpu["name"] for gpu in seen["gpus"]) or seen.get("chip") or seen["system"],
                                                    "the model on the processor" if setup["gpu_layers"] == 0 else setup["accelerator"], setup["cards"] or "-", setup["runtime"]),
             "Load      unmodified AIPerf through endpoint-performance, on a fresh server for every cell · replies of up to %d tokens · plain greedy sampling, thinking off%s" % (
                 setup["reply_tokens"], " · quick" if setup["quick"] else ""),
             "Memory    %s: %s. Estimates are context_capacity's, from the file's header%s" % (
                 setup["memory_budget_is"], gib(setup["memory_budget_bytes"]), " (%s)" % summary["estimate"]["cache_layout_policy"] if summary["estimate"].get("cache_layout_policy") else ""),
             "Runner    %s" % (setup["commit"] or "unknown"),
             *(["Check     %s: the same cells on every machine, so compare it with other runs of this check" % setup["check"]["check"]] if setup.get("check") else []), ""]
    if summary["not_evidence"]:
        lines += ["NOT SPEED EVIDENCE for this machine. The path worked; the times say little:"] + ["  - %s" % line for line in summary["not_evidence"]] + [""]
    if summary["estimate"]["status"] != "estimated":
        lines += ["No memory estimate for this file: %s" % "; ".join("%s (%s)" % (reason["code"], reason["detail"]) for reason in summary["estimate"]["refusal_reasons"] or []),
                  "So nothing was ruled out beforehand, and whether a cell fits is only what loading it showed.", ""]
    head = ("context", "at once", "fits", "estimate said", "first token", "(p95)", "tok/s one", "tok/s all", "full context read", "requests")
    table = [head]
    for cell in summary["cells"]:
        found = cell.get("figures") or {}
        first, reading = found.get("first_token_ms") or {}, found.get("reading")
        table.append((format(cell["context"], ","), str(cell["parallel"]), {True: "yes", False: "NO", None: "-"}[cell.get("fit")], estimate_words(cell["predicted"]),
                      seconds(first["p50"] / 1000) if first.get("p50") else "-", seconds(first["p95"] / 1000) if first.get("p95") else "-",
                      "%.1f" % found["tokens_per_second_one"] if found.get("tokens_per_second_one") else "-",
                      "%.1f" % found["tokens_per_second_total"] if found.get("tokens_per_second_total") else "-",
                      "%s *" % seconds(reading["full_context_seconds"]) if reading and reading.get("full_context_seconds") else "-",
                      "%d of %d" % (found["answered"], found["scheduled"]) if found else "-"))
    widths = [max(len(row[column]) for row in table) for column in range(len(head))]
    lines += ["  ".join(value.rjust(width) if column != 3 else value.ljust(width) for column, (value, width) in enumerate(zip(row, widths))).rstrip()
              + (MEMORY_MARK if place and speed_grid_html.memory_only(summary["cells"][place - 1]) else "") for place, row in enumerate(table)]
    partly = {cell["context"]: cell for cell in summary["cells"] if speed_grid_html.memory_only(cell)}
    if partly:
        lines += ["", "%s A memory result, not a speed at that context. The longest pinned load fills a context of 32,768 tokens:" % MEMORY_MARK.strip()]
        lines += ["  %s tokens: the prompts were about %s tokens, %.0f%% of it. The row says that it fits; its speeds are those of %s-token prompts." % (
            format(context, ","), format(round(speed_grid_html.prompt_tokens(cell)), ","), 100 * speed_grid_html.filled(cell), format(round(speed_grid_html.prompt_tokens(cell)), ","))
            for context, cell in partly.items()]
    if summary["notes"]:
        lines += ["", "Cells without a number, and what to know about the others:"]
        lines += ["  %s: %s" % (note["cells"], note["note"]) for note in summary["notes"]]
    read = [cell for cell in summary["cells"] if (cell.get("figures") or {}).get("reading")]
    if read:
        lines += ["", "* Reading. A request the server had not seen before took this long to its first token (the median of such requests):"]
        for cell in read:
            reading = cell["figures"]["reading"]
            lines.append("  %7s x %-2d %s tokens (%.0f%% of the context) in %s, %s tokens a second. At that rate the whole context would take %s." % (
                format(cell["context"], ","), cell["parallel"], format(round(reading["prompt_tokens"]), ","), 100 * reading["prompt_tokens"] / cell["context"],
                seconds(reading["seconds"]), format(round(reading["tokens_per_second"]), ","), seconds(reading["full_context_seconds"])))
    checks = [(cell, cell["estimate_check"]) for cell in summary["cells"] if cell.get("estimate_check")]
    said = [cell for cell in summary["cells"] if not cell.get("estimate_check") and (cell.get("server_said") or {}).get("buffers_total_mib")]
    if checks or said:
        lines += ["", "The memory estimate against what happened:"]
        lines += ["  %7s x %-2d %s" % (format(cell["context"], ","), cell["parallel"], line) for cell, line in checks]
        lines += ["  %7s x %-2d no estimate. The server's log: %s MiB in its buffers, %s" % (
            format(cell["context"], ","), cell["parallel"], format(round(cell["server_said"]["buffers_total_mib"]), ","),
            "of which %s MiB of context cache" % format(round(cell["server_said"]["kv_cache_mib"]), ",") if cell["server_said"].get("kv_cache_mib") is not None
            else "and no context cache yet") for cell in said]
    lines += ["", "`at once` is the number of requests in parallel, each with `context` tokens of its own, so the server holds",
              "context x at once; how much of a context the prompts filled is said under Reading. `first token` is the median time from sending a",
              "request to its first token. `tok/s one` is what one request gets",
              "while it writes; `tok/s all` is every reply token over the time the whole load took, reading included.",
              "These numbers belong to this machine, this server build, this model file and this load. They say nothing about how",
              "capable the model is. One run of each cell names no winner: repeat before choosing between two close setups.", ""]
    return "\n".join(lines)


def write_report(output: Path, record: Mapping[str, Any]) -> Dict[str, Any]:
    summary = summary_of(record)
    write_json_atomic(str(output / (REPORT + ".json")), summary)
    (output / (REPORT + ".txt")).write_text(text_report(summary), encoding="utf-8")
    (output / (REPORT + ".html")).write_text(speed_grid_html.page(summary), encoding="utf-8")
    return summary


# Commands ----------------------------------------------------------------------------------------------

def prepare(workloads: Sequence[str], say: Callable[[str], None], cache: Path) -> None:
    """Install the pinned client, and the data of the workloads this grid uses. The only step that uses the network."""
    contracts = any(name in long_documents.WINDOWS for name in workloads)
    say("preparing aiperf%s" % (" and the contracts" if contracts else ""))
    lane.prepare(cache, name="aiperf", data=(long_documents.SOURCE,) if contracts else ())
    if SHORT in workloads:
        say("preparing evalscope, whose data holds the short prompts")
        lane.prepare(cache, name="evalscope")


def speed_check() -> Dict[str, Any]:
    """The cells of the speed check, which have to be what this command asks for them: one file says what two machines are compared on."""
    path = ROOT / "runtime/speed_check" / (CHECK + ".json")
    found = lane._load(path)
    contexts, parallel = ([sorted({cell[key] for cell in found["cells"]}) for key in ("context_tokens", "at_once")])
    asked = [{"context_tokens": context, "at_once": many, "workload": workload_for(context, found["reply_tokens"]), "requests": requests_for(workload_for(context, found["reply_tokens"]), many, False)}
             for context in contexts for many in parallel]
    if found["check"] != CHECK or found["cells"] != asked or found["client"]["lock_sha256"] != lane._load(ROOT / "runtime/public_harness/harnesses.json")["harnesses"][found["client"]["name"]]["lock_sha256"]:
        raise GridError("%s does not say what this version of the command asks. A changed load or client needs a new check" % path.name)
    return {"contexts": contexts, "parallel": parallel, "reply_tokens": found["reply_tokens"], "named": {"check": CHECK, "sha256": lane._sha256_file(path)}}


def chosen(args: argparse.Namespace) -> Tuple[Dict[str, Any], str, int, List[Any], List[int]]:
    model, kind = load_model(args.model, args.label), index.accelerator()
    layers = 0 if kind == "cpu" or args.cpu else 99
    if args.check:
        fixed = speed_check()
        if args.quick or args.contexts or args.parallel or args.reply_tokens != fixed["reply_tokens"]:
            raise GridError("--check asks the same cells everywhere, so it goes without --quick, --contexts, --parallel and --reply-tokens")
        return model, kind, layers, list(fixed["contexts"]), list(fixed["parallel"])
    grid = DEFAULTS["cpu" if layers == 0 else kind][bool(args.quick)]
    parallel = numbers(args.parallel, "--parallel", 1, 64) if args.parallel else list(grid[1])
    return model, kind, layers, contexts_from(args.contexts, "cpu" if layers == 0 else kind, bool(args.quick)), parallel


def show_plan(setup: Mapping[str, Any], cells: Sequence[Mapping[str, Any]], say: Callable[[str], None]) -> None:
    say("%-9s %-8s %-26s %-9s %s" % ("context", "at once", "workload", "requests", "the estimate says"))
    for cell in cells:
        said = cell["predicted"]
        say("%-9s %-8d %-26s %-9d %s" % (format(cell["context"], ","), cell["parallel"], cell["workload"], cell["requests"],
                                        estimate_words(said) + (", of %s" % gib(said["budget_bytes"]) if said["verdict"] != "no_estimate" else "")))
    if cells and cells[0]["predicted"]["verdict"] == "no_estimate":
        say("No memory estimate for this file: %s" % cells[0]["predicted"]["why"])


def plan(args: argparse.Namespace) -> int:
    model, kind, layers, contexts, parallel = chosen(args)
    path = Path(model["path"]).expanduser() if model.get("path") else Path(args.files or "speed-runs/files") / model["file"]
    print("%s on %s%s, replies of up to %d tokens%s" % (model["label"], kind, " (on the processor)" if layers == 0 and kind != "cpu" else "", args.reply_tokens, ", quick" if args.quick else ""))
    if not path.is_file():
        print("The model file is not here yet (%.1f GB to fetch), so its context limit and its memory estimate are not known." % (model["bytes"] / 1e9))
        print("Planned contexts: %s. Requests at once: %s." % (", ".join("the model's limit" if context == LIMIT else format(context, ",") for context in contexts), ", ".join(map(str, parallel))))
        return 0
    cards = cards_of(args, model, kind, layers)
    budget, what = memory_budget(kind if layers else "cpu", index.machine(kind), cards, args.memory_gb)
    setup = {"contexts": resolved(contexts, trained_context(str(path))), "parallel": parallel, "reply_tokens": args.reply_tokens, "quick": bool(args.quick)}
    print("Memory to fit into: %s, %s.\n" % (gib(budget), what))
    show_plan(setup, planned(setup, estimates(str(path), budget, parallel)), print)
    print("\nEvery cell starts its own server, so a cell that does not fit costs seconds. `fits` is the estimate, not a promise.")
    return 0


def cards_of(args: argparse.Namespace, model: Mapping[str, Any], kind: str, layers: int) -> Optional[str]:
    """The NVIDIA cards to use, as nvidia-smi numbers them. "1,0" and "0,1" are one setup."""
    if kind != "cuda" or layers == 0:
        return None
    return ",".join(sorted(set((args.cards or model["cards"]).replace(" ", "").split(","))))


def run(args: argparse.Namespace) -> int:
    def say(text: str) -> None:
        print(text, flush=True)

    load = load_now()  # before this command does any work of its own
    model, kind, layers, contexts, parallel = chosen(args)
    if not 16 <= args.reply_tokens <= 512:
        raise GridError("--reply-tokens is from 16 to 512: the contract workloads leave room for no more")
    cards, shared = cards_of(args, model, kind, layers), bool(args.share_machine)
    where = "cards-%s" % cards.replace(",", "-") if cards else "cpu" if layers == 0 else kind
    output = Path(args.output or "speed-runs/%s-%s%s" % (model["label"], where, "-check" if args.check else "-quick" if args.quick else "")).resolve()
    files = Path(args.files).resolve() if args.files else output.parent / "files"
    index.refuse_another_server(output, kind, args.server_binary, RECORD)
    output.mkdir(parents=True, exist_ok=True)
    files.mkdir(parents=True, exist_ok=True)
    say("speed grid: %s on %s -> %s" % (model["label"], where, output))
    cache = index.cache_for(cards, shared)
    with file_lock(files / ".fetch.lock", blocking=True):
        found = index.server_files(files, kind, args.server_binary, say)
        found["model"], found["model_sha256"] = index.model_file(model, files, say)
    seen = index.machine(kind)
    budget, budget_is = memory_budget(kind if layers else "cpu", seen, cards, args.memory_gb)
    trained = trained_context(found["model"])
    setup: Dict[str, Any] = {
        "accelerator": kind, "gpu_layers": layers, "cards": cards, "contexts": resolved(contexts, trained), "parallel": parallel, "quick": bool(args.quick),
        "reply_tokens": args.reply_tokens, "cell_minutes": args.cell_minutes or CELL_MINUTES[bool(args.quick)], "request_seconds": args.request_seconds,
        "runtime": found["runtime"], "server_sha256": found["server_sha256"], **index.libraries_in(found), "shared_machine": shared,
        "model": {"label": model["label"], "sha256": found["model_sha256"], "file": Path(found["model"]).name, "bytes": os.path.getsize(found["model"]), "trained_context": trained,
                  **({"source": index.model_source(model.get("url"))} if index.model_source(model.get("url")) else {})},  # where the file is from, when its address says so
        "memory_budget_bytes": budget, "memory_budget_is": budget_is, "machine": seen, "commit": index.commit(), **({"check": speed_check()["named"]} if args.check else {})}
    saved, cells = output / RECORD, {}
    if saved.is_file():
        before = json.loads(saved.read_text(encoding="utf-8"))
        same = ("accelerator", "gpu_layers", "cards", "quick", "reply_tokens", "server_sha256", "memory_budget_bytes", "request_seconds", "check")
        changed = [key for key in same if before["setup"].get(key) != setup.get(key)] + [key for key in ("sha256", "label") if before["setup"]["model"].get(key) != setup["model"][key]]
        other = index.another_server([before["setup"]], found)
        changed += ["llama-server"] if other and not any(name.startswith("server") for name in changed) else []
        if changed:
            raise GridError("%s holds a grid with another setup (%s). Choose another --output, or the same options as before%s" % (output, ", ".join(changed), ". " + other if other else ""))
        setup["runtime"] = before["setup"].get("runtime", setup["runtime"])  # the name that the folder has for this very server
        cells = before["cells"]
        # A grid can grow: the cells measured before stay, and the new ones are added.
        setup["contexts"] = sorted(set(before["setup"]["contexts"]) | set(setup["contexts"]))
        setup["parallel"] = sorted(set(before["setup"]["parallel"]) | set(setup["parallel"]))
    record = {"version": VERSION, "setup": setup, "estimate": estimates(found["model"], budget, setup["parallel"]), "cells": cells}
    todo = planned(setup, record["estimate"])
    show_plan(setup, todo, say)
    kept = SETTLED[:1] if args.retry_failed else SETTLED  # the cells that are not asked again
    if all(cells.get(cell["cell"], {}).get("state") in kept for cell in todo):
        say("\nevery cell has been measured before; nothing is asked again")
    else:
        prepare(sorted({cell["workload"] for cell in todo}), say, cache)
    write_json_atomic(str(saved), record)
    started, code = time.monotonic(), 0
    try:
        for number, cell in enumerate(todo, 1):
            name = cell["cell"]
            if cells.get(name, {}).get("state") in kept:
                continue
            say("[%d of %d] %s tokens of context, %d at once (%s, %d requests)" % (number, len(todo), format(cell["context"], ","), cell["parallel"], cell["workload"], cell["requests"]))
            skip = why_not_tried(cell, cells, args.try_all)
            if skip:
                cells[name] = {**cell, "state": "skipped", "reason": skip, "fit": None}
                say("   %s" % skip)
            else:
                for _ in range(index.MOST_BREAKDOWNS):
                    busy = index.wait_until_free(say, shared)
                    if busy:
                        break
                    cells[name] = measure(cell, setup, found, output / "cells" / name, cache, say, load)
                    if cells[name]["state"] != "not_started":
                        break
                    busy = cells[name]["reason"]  # something else began in the moment between the two looks
                    say("   %s; trying again" % busy)
                    time.sleep(index.BUSY_POLL)
                if busy:
                    cells.pop(name, None)
                    say("the machine stayed busy (%s), so the run ends here. The same command continues it later." % busy)
                    code = 2
                else:
                    one = cells[name]
                    found_here = one.get("figures") or {}
                    say("   %s" % ("first token %s, %s tokens a second for one request, %s in total" % (
                        seconds((found_here["first_token_ms"]["p50"] or 0) / 1000 or None), found_here.get("tokens_per_second_one") or "-", found_here.get("tokens_per_second_total") or "-")
                        if one["state"] == "measured" else one["reason"]))
            write_json_atomic(str(saved), record)
            write_report(output, record)
            if code or cells.get(name, {}).get("state") == "stopped":
                break
    except KeyboardInterrupt:  # between two cells, or before a cell's server began
        code = 3
    if code == 3 or any(cell.get("state") == "stopped" for cell in cells.values()):
        write_json_atomic(str(saved), record)
        write_report(output, record)
        say("stopped. The same command continues.")
        return 3
    summary = write_report(output, record)
    say("")
    say(text_report(summary))
    say("%s  (%s in this call)" % (output / (REPORT + ".txt"), index.duration(time.monotonic() - started)))
    if code:
        return code
    return 0 if all(cell["state"] in ("measured", "did_not_fit", "skipped") for cell in summary["cells"]) else 2


def report(args: argparse.Namespace) -> int:
    output = Path(args.output).resolve()
    saved = output / RECORD
    if not saved.is_file():
        raise GridError("there is no speed grid in %s" % output)
    print(text_report(write_report(output, json.loads(saved.read_text(encoding="utf-8")))))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--model", required=True, help="One of: %s. Or a GGUF file, or a model JSON file as the index run takes it." % ", ".join(sorted(index.MODELS)))
        sub.add_argument("--label", help="A short name for a GGUF file in reports. Default: from its file name.")
        sub.add_argument("--quick", action="store_true", help="A smaller grid with fewer requests, for minutes instead of an hour.")
        sub.add_argument("--check", action="store_true", help="The speed check: 8,192 tokens of context, one request and then four at once. The same on every machine.")
        sub.add_argument("--contexts", help="Context lengths in tokens for each request, such as 8192,32768,limit. limit is what the model was trained for. "
                                            "Default on NVIDIA cards and Apple GPUs: 8192,32768,limit.")
        sub.add_argument("--parallel", help="Requests at once, such as 1,2,4,8. Default on NVIDIA cards: 1,2,4,8.")
        sub.add_argument("--reply-tokens", type=int, default=REPLY_TOKENS, help="The most tokens of one reply. Default %d." % REPLY_TOKENS)
        sub.add_argument("--cards", help="NVIDIA cards to use, as nvidia-smi numbers them, such as 0 or 0,1. Default: the model's own.")
        sub.add_argument("--cpu", action="store_true", help="Keep the model on the processor. Shows that the path works; it is no speed evidence.")
        sub.add_argument("--memory-gb", type=float, help="The memory to fit into, in GiB. Default: the chosen cards' memory, or this machine's.")
        sub.add_argument("--files", help="Folder for the model and the server. Default: beside the run folder.")
        if name == "run":
            sub.add_argument("--output", help="Folder of this grid. Default: speed-runs/<model>-<cards>")
            sub.add_argument("--server-binary", help="A llama-server to use in place of the pinned one.")
            sub.add_argument("--share-machine", action="store_true", help="Start although another model server or benchmark is running. The times are then no speed evidence.")
            sub.add_argument("--try-all", action="store_true", help="Also load the cells that the estimate or a smaller cell rules out.")
            sub.add_argument("--retry-failed", action="store_true", help="Ask again the cells that ended without a number.")
            sub.add_argument("--cell-minutes", type=int, help="The longest one cell may take. Default %d, with --quick %d." % (CELL_MINUTES[False], CELL_MINUTES[True]))
            sub.add_argument("--request-seconds", type=int, default=REQUEST_SECONDS, help="The longest one request may take. Default %d." % REQUEST_SECONDS)
    shown = commands.add_parser("report")
    shown.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    def stop(*_: Any) -> None:  # while a cell runs the lane listens itself; at any other moment this ends the command in order
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGTERM, stop)
    try:
        return {"plan": plan, "run": run, "report": report}[args.command](args)
    except (GridError, index.IndexError_, lane.HarnessError, packet.PacketError) as error:
        print("speed grid: %s" % error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped. The same command continues.", file=sys.stderr)
        return 3
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == "__main__":
    sys.exit(main())
