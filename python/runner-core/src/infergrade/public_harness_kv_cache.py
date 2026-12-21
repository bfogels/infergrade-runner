"""Experimental: the precision of a managed llama-server's KV cache, as requested and as it took effect.

llama-server takes one data type for the keys (K) and one for the values (V) of its
attention cache. A request names both. Runner passes them on, asks for flash attention
by name, and then reads this attempt's part of the server's log: the types the server
says it allocated, their sizes, and whether flash attention stayed on. A run counts only
if the log confirms the request. There is no prompt, parser or scorer here.
See docs/kv_cache_precision.md.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional

FIELD = "kv_cache"
# Bits per stored value. A quantized block holds 32 values and one 16-bit scale.
BITS = {"f32": 32.0, "f16": 16.0, "q8_0": 8.5, "q4_0": 4.5}
# Asked for by name on every run that names cache types, so that the runs differ in the types alone.
FLASH_ATTENTION = "on"
# The words of llama-server b13368. A build that logs differently confirms nothing, and its runs get no score.
_CACHE = re.compile(rb"llama_kv_cache: size = +[\d.]+ MiB \( *(\d+) cells, +(\d+) layers, +\d+/\d+ seqs\), K \((\w+)\): +([\d.]+) MiB, V \((\w+)\): +([\d.]+) MiB")
_FLASH = re.compile(rb"llama_context: flash_attn += (\w+)")
_PROBE = re.compile(rb"resolve_fused_ops: Flash Attention (enabled|not supported, set to disabled)")
_ROTATION = {side: re.compile(rb"llama_kv_cache: n_rot_%s = (\d+)" % side.encode()) for side in "kv"}
_GRAPH = re.compile(rb"sched_reserve: graph[^:\n]*: nodes = [^,\n]*, splits = ([\d /]+),")
_EVIDENCE = ("k", "v", "flash_attention", "k_mib", "v_mib", "cells", "layers", "rotation_k", "rotation_v", "graph_splits")


def request_problem(value: Any) -> Optional[str]:
    if not isinstance(value, dict) or set(value) != {"k", "v"} or not all(isinstance(value[side], str) and value[side] in BITS for side in "kv"):
        return "server.%s must name k and v, each one of: %s" % (FIELD, ", ".join(BITS))
    return None


def arguments(server: Mapping[str, Any]) -> List[str]:
    """What is added to the server's command line. Nothing for a request that names no cache types."""
    if FIELD not in server:
        return []
    return ["-ctk", server[FIELD]["k"], "-ctv", server[FIELD]["v"], "-fa", FLASH_ATTENTION]


def megabytes(kind: str, cells: int, layers: int, values: int) -> float:
    """The size of one side of a cache: `values` is what one layer stores for one token, the model's n_embd_k_gqa or n_embd_v_gqa."""
    return cells * layers * values * BITS[kind] / 8 / 2 ** 20


def _only(found: List[bytes]) -> Optional[str]:
    """The one value every line gave. Null if there was no line, or two lines disagree."""
    values = {value.decode("ascii", errors="replace").strip() for value in found}
    return values.pop() if len(values) == 1 else None


def read(log: bytes) -> Dict[str, Any]:
    """What one attempt's part of the server's log says about its cache. Whatever the log does not settle stays null.

    A model can have two caches, one for layers that look at a short window. If they differ in type, no type is settled.
    """
    caches = _CACHE.findall(log)
    asked, probe = _only(_FLASH.findall(log)), {found.decode() for found in _PROBE.findall(log)}
    flash = None
    if asked == "disabled" or "not supported, set to disabled" in probe:
        flash = "disabled"
    elif asked == "enabled" or (asked == "auto" and probe == {"enabled"}):
        flash = "enabled"
    rotation = {side: _only(_ROTATION[side].findall(log)) for side in "kv"}
    return {"k": _only([cache[2] for cache in caches]), "v": _only([cache[4] for cache in caches]), "flash_attention": flash,
            "k_mib": round(math.fsum(float(cache[3]) for cache in caches), 2) if caches else None,
            "v_mib": round(math.fsum(float(cache[5]) for cache in caches), 2) if caches else None,
            "cells": [int(cache[0]) for cache in caches], "layers": [int(cache[1]) for cache in caches],
            # Above 0, the build rotates the values of that side before it quantizes them.
            "rotation_k": int(rotation["k"]) if rotation["k"] else None, "rotation_v": int(rotation["v"]) if rotation["v"] else None,
            # How many parts the work was cut into between devices. More parts than another run of the same model had means part of it moved.
            "graph_splits": _only(_GRAPH.findall(log))}


def problem(server: Mapping[str, Any], seen: Mapping[str, Any]) -> Optional[str]:
    """Why a server's own account does not confirm the requested cache types."""
    asked, found = server[FIELD], seen.get(FIELD) or {}
    if not found.get("k") or not found.get("v"):
        return "the server's log does not show one type for its K cache and one for its V cache"
    if (found["k"], found["v"]) != (asked["k"], asked["v"]):
        return "the server used a %s K cache and a %s V cache, not the requested %s and %s" % (found["k"], found["v"], asked["k"], asked["v"])
    if found.get("flash_attention") != "enabled":
        return "the server did not confirm flash attention, which every run that names cache types asks for"
    return None


def section(server: Mapping[str, Any], seen: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The report's own account: what was asked for, beside what the server said."""
    return {"requested": {**server[FIELD], "flash_attention": FLASH_ATTENTION}, "effective": (seen or {}).get(FIELD)}


def _well_formed(found: Any) -> bool:
    if not isinstance(found, dict) or set(found) != set(_EVIDENCE):
        return False
    sizes, lists = [found["k_mib"], found["v_mib"]], [found["cells"], found["layers"]]
    return (all(type(size) in (int, float) and math.isfinite(size) and size >= 0 for size in sizes)
            and all(isinstance(one, list) and one and all(type(n) is int and n > 0 for n in one) for one in lists) and len(lists[0]) == len(lists[1])
            and all(found[name] is None or (type(found[name]) is int and found[name] >= 0) for name in ("rotation_k", "rotation_v"))
            and (found["graph_splits"] is None or isinstance(found["graph_splits"], str)))


def recorded_problem(report: Mapping[str, Any]) -> Optional[str]:
    """Why a finished report's account of its cache cannot be believed.

    Each run is checked on its own: a mistake that two runs share survives any comparison of the two.
    """
    server, seen = report["identity"]["server"], report.get("reported_server") or {}
    if not isinstance(seen, dict):
        return "invalid server record"
    if FIELD not in server:
        return "the run reports cache types that it did not request" if FIELD in report or FIELD in seen else None
    if report.get("evidence_tier") != "managed_local_run" or request_problem(server[FIELD]):
        return "the run's requested cache types are invalid, or its server was not started by Runner"
    if not _well_formed(seen.get(FIELD)):
        return "the run does not record what the server said about its cache"
    if report.get(FIELD) != section(server, seen) or report.get("requested_server") is None:
        return "the run's account of its cache disagrees with its settings, or it does not record how the server was started"
    for attempt in report.get("attempts") or []:
        asked = isinstance(attempt, dict) and (attempt.get("asked") or (attempt.get("server_logged") or {}).get("generations"))
        if asked and (not isinstance(attempt.get("server"), dict) or attempt["server"].get(FIELD) != seen[FIELD]):
            return "an attempt that asked questions did not confirm the same cache"
    return problem(server, seen)


def saved_log_problem(report: Mapping[str, Any], log: Path) -> Optional[str]:
    """Why the report's server records are not what the saved server log says, attempt by attempt."""
    attempts, data = report["attempts"], log.read_bytes() if log.is_file() else b""
    starts = [attempt.get("server_log_start") for attempt in attempts]
    if any(type(start) is not int or start < 0 for start in starts) or starts != sorted(starts) or starts[-1] > len(data):
        return "the report does not say where each attempt begins in the server log"
    for attempt, begin, end in zip(attempts, starts, [*starts[1:], len(data)]):
        if attempt.get("asked") and (attempt.get("server") or {}).get(FIELD) != read(data[begin:end]):
            return "the report does not say what its saved server log says about the cache"
    return None


def pair_problem(first: Mapping[str, Any], second: Mapping[str, Any], one_reply_per_item: bool) -> Optional[str]:
    """Why two runs of one model file with different cache types still do not show the effect of those types alone.

    The sizes are the server's count of the bytes it allocated, so they check the type names: a cache of the
    same shape holds the same number of values, and its size must follow the bits of its type.
    """
    one, two = (report["reported_server"][FIELD] for report in (first, second))
    if one["cells"] != two["cells"] or one["layers"] != two["layers"]:
        return "the servers' caches differ in cells or layers, so more than their types differs"
    for side in "kv":
        bits = [BITS[found[side]] for found in (one, two)]
        # Each logged size is rounded to a hundredth of a MiB.
        slack = 0.0051 * len(one["cells"]) * (1 / bits[0] + 1 / bits[1])
        if abs(one[side + "_mib"] / bits[0] - two[side + "_mib"] / bits[1]) > slack:
            return "the sizes of the servers' %s caches do not follow their types" % side.upper()
    if one_reply_per_item and [item["input_tokens"] for item in first["items"]] != [item["input_tokens"] for item in second["items"]]:
        return "a question reached the two servers at different lengths"
    return None
