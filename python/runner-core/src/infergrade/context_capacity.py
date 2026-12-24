"""Experimental, offline: how much context per parallel sequence does the memory estimate allow?

Reads the metadata header of one local GGUF file (never the tensors, never a model load) and, for a memory budget
and a list of parallel sequence counts, searches for the largest per-sequence context at which the existing
``memory_fit_v1`` allocation estimate stays inside the budget. The answer is reported three ways for each sequence
count: against the estimator's high range (conservative), against the high range with the headroom ratio of the
``gguf_artifact_memory_fit_v1`` policy, and against the estimator's low range (optimistic).

Two named policies size the context cache, and every estimate says which one made it (``cache_layout_policy``):
``context_cache_layout_v1`` is one cache that holds the full context for every layer, the estimator's own formula;
``context_cache_layout_v2`` is the two caches llama.cpp keeps for a file whose header marks some layers as
sliding-window, for the architectures that were checked against llama.cpp's source and its own log.

Everything printed is an estimate from file metadata under named assumptions. It is not a measurement, not a
guaranteed bound and not proof that a setup loads or runs. It says nothing about speed, answer quality or how many
agents or users a machine can serve. Only a real load at that context and sequence count confirms it. When the
metadata is incomplete, uses per-layer arrays, or describes an architecture the policy excludes, the planner refuses
with a reason instead of guessing.

    python -m infergrade.context_capacity MODEL.gguf --memory-gb N [--sequences 1,2,4,8] [--json]

Exit status: 0 result printed (including a refusal with reasons), 2 invalid input.
The output is documented in docs/context_capacity.md.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infergrade.artifact_memory_fit import build_gguf_artifact_memory_fit, load_artifact_memory_fit_policy
from infergrade.gguf import normalize_architecture
from infergrade.memory_fit import GIB, estimate_memory_fit
# The bounded GGUF header helpers of the speed bench, reused unchanged: they seek past large arrays.
from infergrade.speed_bench import (BenchError, KV_CONTEXT_PAD, _FIXED_WIDTH, _STRUCT, _read_exact,
                                    _read_gguf_string, _skip_gguf_value)

FORMAT = "infergrade.experimental.context_capacity.v0"
DEFAULT_SEQUENCES = (1, 2, 4, 8)
MAX_SEQUENCES = 256
MAX_SEQUENCE_COUNTS = 16
MAX_METADATA_KEYS = 1000000
# Contexts are searched in the step llama.cpp pads a context to, so no false token-level precision is reported.
CONTEXT_STEP_TOKENS = KV_CONTEXT_PAD
_INTEGER_TYPES = (0, 1, 2, 3, 4, 5, 10, 11)
_ARRAY = "array"
_NOT_INTEGER = "not_integer"

# Estimator field -> GGUF key suffix under "<general.architecture>.".
ESTIMATOR_KEYS = (
    ("layer_count", "block_count"),
    ("embedding_length", "embedding_length"),
    ("attention_head_count", "attention.head_count"),
    ("attention_head_count_kv", "attention.head_count_kv"),
)
TRAINED_CONTEXT_KEY = "context_length"
DECLARED_HEAD_DIMENSION = "declared_key_and_value_length"
QUOTIENT_HEAD_DIMENSION = "embedding_length_over_head_count"

# Architectures the v1 policy text excludes (recurrent, hybrid, MLA) or that keep no causal KV cache at all.
# Names are compared after infergrade.gguf.normalize_architecture. The list is deliberately conservative: an
# architecture missing from it is still refused when one of the marker keys below is present.
EXCLUDED_ARCHITECTURES = {
    "rwkv6": "recurrent", "rwkv6qwen2": "recurrent", "rwkv7": "recurrent", "arwkv7": "recurrent",
    "mamba": "recurrent", "mamba2": "recurrent",
    "jamba": "hybrid", "granitehybrid": "hybrid", "nemotronh": "hybrid", "lfm2": "hybrid",
    "deepseek2": "mla",
    "bert": "encoder_only", "nomicbert": "encoder_only", "jinabertv2": "encoder_only",
    "t5": "encoder_decoder", "t5encoder": "encoder_only", "clip": "not_a_language_model",
}
WINDOW_KEY = "attention.sliding_window"
WINDOW_PATTERN_KEY = "attention.sliding_window_pattern"
# Key suffix (or prefix ending in ".") under the architecture -> refusal code. The two sliding-window keys are a
# refusal only when context_cache_layout_v2 below does not cover the file.
EXCLUDED_KEY_MARKERS = (
    (WINDOW_KEY, "sliding_window_attention"),
    (WINDOW_PATTERN_KEY, "sliding_window_attention"),
    ("attention.kv_lora_rank", "mla_attention"),
    ("ssm.", "recurrent_or_hybrid_state"),
    ("rwkv.", "recurrent_or_hybrid_state"),
)

# Phi-4 (14B) files declare attention.sliding_window = 0, which means no window. llama.cpp loads a "phi3" file with that
# value with an ordinary full-context KV cache (src/models/phi3.cpp at b9994 and b13368). Only an exact integer zero on
# this architecture is accepted; any other value, or a zero anywhere else, is still refused.
ZERO_WINDOW_ARCHITECTURES = ("phi3",)

# Which rule sized the context cache. v1 is the estimator's dense formula, unchanged: one cache, every layer, the
# full context. v2 is what llama.cpp b13368 (commit 7b923e60) allocates for a file with sliding-window layers:
#   src/llama-model.cpp:3603-3651        an architecture with a window type gets llama_kv_cache_iswa, two caches
#   src/llama-kv-cache-iswa.cpp:69-73    the full-context cache has n_ctx_seq cells; the window cache has
#                                        GGML_PAD(min(n_ctx_seq, n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256)
#   src/llama-kv-cache.cpp:85,233-234    each layer of a cache holds head_count_kv x key_length (and value_length)
#                                        x cells x streams elements, with one stream per sequence unless unified
#   src/llama-context.cpp:363-365,441-447  n_ubatch = min(n_ctx, n_batch, 512 by default); n_ctx_seq is the
#                                        context of one sequence padded to 256
#   src/llama-model-loader.cpp:396-400   a true entry of the pattern array marks a sliding-window layer
# llama-server started with an explicit -np keeps the cache not unified (tools/server/server.cpp:153-158), and
# --swa-full, which makes the window cache as large as the other, is off by default (common/common.h:606).
DENSE_CACHE_POLICY = "context_cache_layout_v1"
SLIDING_WINDOW_CACHE_POLICY = "context_cache_layout_v2"
TWO_CACHE_LAYOUT = "full_context_and_sliding_window_caches"
WINDOW_CACHE_MICRO_BATCH_TOKENS = 512
MAX_PATTERN_LAYERS = 4096
# llama.cpp chooses the cache class by architecture, and some architectures with these same two keys get another one
# (layers that share a cache, one masked cache, an indexer cache, recurrent state). Only architectures whose loader
# was read at b13368 and whose two cache sizes were checked against the server's own log are listed
# (src/models/spark2-5.cpp, src/models/muse-glimmer.cpp). The name is compared exactly, as llama.cpp does.
SLIDING_WINDOW_ARCHITECTURES = ("muse-glimmer", "spark2_5")
# Keys llama.cpp reads for every architecture that would change these caches, and that no checked file carries.
UNVERIFIED_WINDOW_KEYS = ("attention.key_length_swa", "attention.value_length_swa", "nextn_predict_layers")

ASSUMPTIONS = (
    ("total_context_is_sequences_times_per_sequence_context",
     "The KV cache is estimated for sequences x per-sequence context tokens. This is how llama-server behaves when "
     "parallel slots divide the context given with -c (builds without a unified KV cache); the Runner records the "
     "per-sequence value a server actually used as observed_context_per_sequence_tokens."),
    ("artifact_size_is_resident_tensor_proxy",
     "The GGUF file size stands in for resident model tensors. Runtime transforms, mappings and duplicated buffers "
     "can make the real allocation differ in either direction."),
    ("dense_transformer_kv_layout",
     "The KV formula assumes a dense transformer with the declared attention geometry and no sliding-window, "
     "recurrent, hybrid or MLA cache."),
    ("sliding_window_two_cache_layout",
     "The layers the file marks as sliding-window keep, for each sequence, a cache of the window plus one micro-batch "
     "of %d tokens, rounded up to %d cells, which does not grow with the context. The other layers keep the full "
     "context of each sequence. This is what llama.cpp b13368 allocates when started without --swa-full, without a "
     "unified KV cache and with its default micro-batch size; another build or those options give another size."
     % (WINDOW_CACHE_MICRO_BATCH_TOKENS, KV_CONTEXT_PAD)),
    ("f16_kv_elements",
     "KV elements are assumed to take two bytes. A runtime configured for another KV precision is outside this "
     "estimate."),
    ("runtime_overhead_uncalibrated_range",
     "Runtime overhead is the estimator's uncalibrated low/high range, not a measured or guaranteed bound."),
    ("memory_budget_is_one_combined_domain",
     "The budget is treated as one unified or combined memory pool that holds everything. Device VRAM alone, "
     "partial GPU offload and memory already used by other programs are not modelled."),
    ("trained_context_caps_each_sequence",
     "No sequence is planned beyond the trained context length in the file, however much memory is left."),
)
# Each cache policy names its own layout assumption; the others hold for both.
_LAYOUT_ASSUMPTION = {DENSE_CACHE_POLICY: "dense_transformer_kv_layout",
                      SLIDING_WINDOW_CACHE_POLICY: "sliding_window_two_cache_layout"}
CONFIRM_WITH = ("Only a real load confirms this: start the runtime with this model at sequences x per-sequence "
                "context tokens, with that many parallel sequences, and check the observed per-sequence context "
                "and peak memory.")
CANNOT_CLAIM = (
    "that the model loads or runs at any listed context on any machine",
    "measured RAM, unified-memory or VRAM use, or a guaranteed bound",
    "any speed, latency or throughput",
    "how many users or agents a machine can serve",
    "anything about answer quality",
)


class InputError(ValueError):
    """The command-line input was invalid; nothing was estimated."""


def _reason(code: str, detail: str) -> Dict[str, str]:
    return {"code": code, "detail": detail}


def _scan_gguf_metadata(path: str) -> Dict[str, Any]:
    """Return every scalar integer and the architecture string of a GGUF header; arrays become a sentinel."""
    values: Dict[str, Any] = {}
    with open(path, "rb") as handle:
        if handle.read(4) != b"GGUF":
            raise BenchError("not a GGUF file")
        _read_exact(handle, 4)  # version
        _read_exact(handle, 8)  # tensor count
        count = struct.unpack("<Q", _read_exact(handle, 8))[0]
        if count > MAX_METADATA_KEYS:
            raise BenchError("implausible metadata count")
        for _ in range(count):
            key = _read_gguf_string(handle)
            value_type = struct.unpack("<I", _read_exact(handle, 4))[0]
            if value_type in _INTEGER_TYPES:
                values[key] = struct.unpack(_STRUCT[value_type], _read_exact(handle, _FIXED_WIDTH[value_type]))[0]
            elif value_type == 8 and key == "general.architecture":
                values[key] = _read_gguf_string(handle)[:256]
            elif value_type == 9 and key.endswith("." + WINDOW_PATTERN_KEY):
                values[key] = _read_layer_flags(handle)
            else:
                _skip_gguf_value(handle, value_type)
                values[key] = _ARRAY if value_type == 9 else _NOT_INTEGER
    return values


def _read_layer_flags(handle) -> Any:
    """A true/false array with one entry per layer, as a tuple of bools; any other array stays the array sentinel."""
    item_type, count = struct.unpack("<IQ", _read_exact(handle, 12))
    if item_type != 7 or count > MAX_PATTERN_LAYERS:
        handle.seek(-12, os.SEEK_CUR)
        _skip_gguf_value(handle, 9)
        return _ARRAY
    return tuple(byte != 0 for byte in _read_exact(handle, count))


def _sliding_window_layout(values: Dict[str, Any],
                           architecture: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """What context_cache_layout_v2 makes of a file with sliding-window keys: (layout, None) or (None, why not)."""
    prefix = architecture + "."
    if architecture not in SLIDING_WINDOW_ARCHITECTURES:
        return None, ("it covers only the architectures checked against llama.cpp (%s), and llama.cpp chooses the "
                      "cache by architecture" % ", ".join(SLIDING_WINDOW_ARCHITECTURES))
    window, pattern, layers = (values.get(prefix + key) for key in (WINDOW_KEY, WINDOW_PATTERN_KEY, "block_count"))
    if type(window) is not int or window <= 0:
        return None, "%s%s is not a positive integer" % (prefix, WINDOW_KEY)
    if pattern is None:
        return None, ("%s%s is absent, so the file does not say which layers use the window"
                      % (prefix, WINDOW_PATTERN_KEY))
    if not isinstance(pattern, tuple):
        return None, "%s%s is not an array of true/false values, one for each layer" % (prefix, WINDOW_PATTERN_KEY)
    if type(layers) is not int or len(pattern) != layers:
        return None, "%s%s has %d entries, which is not one for each layer" % (prefix, WINDOW_PATTERN_KEY, len(pattern))
    if not any(pattern):
        return None, "%s%s marks no layer as sliding-window" % (prefix, WINDOW_PATTERN_KEY)
    for key in UNVERIFIED_WINDOW_KEYS:
        if prefix + key in values:
            return None, "%s%s is present, which changes the caches in a way that was not checked" % (prefix, key)
    return {"kind": TWO_CACHE_LAYOUT, "sliding_window_tokens": window,
            "full_context_layer_count": pattern.count(False), "sliding_window_layer_count": pattern.count(True)}, None


def read_gguf_context_metadata(path: str) -> Dict[str, Any]:
    """Read the GGUF header fields the KV estimator needs, or say why they cannot be used.

    Returns ``{"architecture", "metadata", "refusal_reasons"}``. ``metadata`` holds layer_count, embedding_length,
    attention_head_count, attention_head_count_kv, attention_head_dimension and trained_context_length only when
    ``refusal_reasons`` is empty, and ``cache_layout`` as well when the file has sliding-window layers that
    ``context_cache_layout_v2`` covers.
    Raises ``InputError`` only when the path is not a readable GGUF file at all.
    """
    try:
        values = _scan_gguf_metadata(path)
    except OSError as exc:
        raise InputError("cannot read the model file (%s)" % exc.__class__.__name__)
    except (BenchError, struct.error) as exc:
        raise InputError("not a readable GGUF metadata header (%s)" % exc)

    raw_architecture = values.get("general.architecture")
    if not isinstance(raw_architecture, str) or raw_architecture in ("", _ARRAY, _NOT_INTEGER):
        return {"architecture": None, "metadata": None, "refusal_reasons": [
            _reason("architecture_missing", "general.architecture is absent or not a string")]}

    reasons: List[Dict[str, str]] = []
    prefix = raw_architecture + "."
    kind = EXCLUDED_ARCHITECTURES.get(normalize_architecture(raw_architecture))
    if kind:
        reasons.append(_reason("excluded_architecture", "architecture is %s, outside the v1 policy" % kind))
    layout, not_covered = None, None
    for marker, code in EXCLUDED_KEY_MARKERS:
        full = prefix + marker
        present = any(key.startswith(full) for key in values) if marker.endswith(".") else full in values
        if (marker == WINDOW_KEY and raw_architecture in ZERO_WINDOW_ARCHITECTURES
                and type(values.get(full)) is int and values[full] == 0):
            present = False
        if present and code == "sliding_window_attention" and layout is None and not_covered is None:
            layout, not_covered = _sliding_window_layout(values, raw_architecture)
        if present and code == "sliding_window_attention" and layout is not None:
            continue
        if present and not any(item["code"] == code for item in reasons):
            shown = full + "*" if marker.endswith(".") else full
            detail = "%s is present; this cache layout is outside the v1 policy" % shown
            if code == "sliding_window_attention":
                detail += ", and %s does not apply: %s" % (SLIDING_WINDOW_CACHE_POLICY, not_covered)
            reasons.append(_reason(code, detail))
    if isinstance(values.get("split.count"), int) and values["split.count"] > 1:
        reasons.append(_reason("split_gguf_file", "the file is one part of a split GGUF, so its size is not the "
                                                  "model size"))

    metadata: Dict[str, Any] = {}
    for name, suffix in ESTIMATOR_KEYS + (("trained_context_length", TRAINED_CONTEXT_KEY),):
        value = values.get(prefix + suffix)
        if value is None:
            reasons.append(_reason("missing_key", "%s is absent" % (prefix + suffix)))
        elif value == _ARRAY:
            reasons.append(_reason("per_layer_array", "%s is an array, not one value for every layer"
                                   % (prefix + suffix)))
        elif isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            reasons.append(_reason("invalid_value", "%s is not a positive integer" % (prefix + suffix)))
        else:
            metadata[name] = value

    if not reasons:
        # llama.cpp sizes the cache from attention.key_length and attention.value_length per KV head, and takes
        # embedding_length / head_count only when a file does not declare them. Qwen3-4B declares 128 where the
        # quotient is 80, so the quotient would understate its cache by more than a third.
        quotient = metadata["embedding_length"] // metadata["attention_head_count"]
        declared: Dict[str, int] = {}
        for suffix in ("attention.key_length", "attention.value_length"):
            value = values.get(prefix + suffix)
            if value is None:
                continue
            if value == _ARRAY:
                reasons.append(_reason("per_layer_array", "%s is an array, not one value for every layer"
                                       % (prefix + suffix)))
            elif isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                reasons.append(_reason("invalid_value", "%s is not a positive integer" % (prefix + suffix)))
            else:
                declared[suffix] = value
        if not reasons:
            key_length = declared.get("attention.key_length", quotient)
            value_length = declared.get("attention.value_length", quotient)
            if key_length != value_length:
                reasons.append(_reason("head_dimension_differs_from_formula",
                                       "%sattention.key_length (%d) and %sattention.value_length (%d) differ after "
                                       "defaulting an absent one to embedding_length / attention.head_count; the KV "
                                       "formula takes one head dimension for both"
                                       % (prefix, key_length, prefix, value_length)))
            else:
                metadata["attention_head_dimension"] = key_length
                metadata["head_dimension_source"] = (DECLARED_HEAD_DIMENSION if len(declared) == 2
                                                     else QUOTIENT_HEAD_DIMENSION)
                if layout is not None:
                    metadata["cache_layout"] = layout
    return {"architecture": raw_architecture, "metadata": None if reasons else metadata,
            "refusal_reasons": reasons}


def _ratio(value: Any) -> Fraction:
    return Fraction(str(value))


def _padded(tokens: int) -> int:
    return -(-tokens // KV_CONTEXT_PAD) * KV_CONTEXT_PAD


def sliding_window_caches(layout: Dict[str, Any], context_per_sequence_tokens: int, sequences: int,
                          bytes_per_cell_and_layer: int) -> List[Dict[str, Any]]:
    """The two caches of ``context_cache_layout_v2``, as llama.cpp b13368 sizes them (see the policy's comment).

    Each sequence has its own cells. The full-context cache has the per-sequence context padded to 256. The window
    cache has the window plus one micro-batch, padded to 256, and never more cells than the full-context cache.
    """
    full = _padded(context_per_sequence_tokens)
    micro_batch = min(sequences * context_per_sequence_tokens, WINDOW_CACHE_MICRO_BATCH_TOKENS)
    window = _padded(min(full, layout["sliding_window_tokens"] + micro_batch))
    return [{"cache": name, "layers": layers, "cells_per_sequence": cells, "sequences": sequences,
             "bytes": layers * cells * sequences * bytes_per_cell_and_layer}
            for name, layers, cells in (("full_context", layout["full_context_layer_count"], full),
                                        ("sliding_window", layout["sliding_window_layer_count"], window))]


def estimate_cell(model_metadata: Dict[str, Any], artifact_size_bytes: int, context_per_sequence_tokens: int,
                  sequences: int) -> Dict[str, Any]:
    """The estimate for ``sequences`` at once with ``context_per_sequence_tokens`` each, and the policy that made it.

    ``model_metadata`` is the ``model_metadata`` of an estimated plan. Without a ``cache_layout`` it is
    ``context_cache_layout_v1``: the estimator's own figures for sequences x context tokens, exactly as before. With
    one it is ``context_cache_layout_v2``: the two caches above, with the estimator's weights and overhead range.
    """
    element_bytes = model_metadata["kv_element_bytes"]
    layout = model_metadata.get("cache_layout")
    if layout is None:
        # The estimator's formula is unchanged: layers x 2 x KV heads x (embedding / heads) x element bytes.
        # It is handed heads x head dimension as its embedding input, which is the true embedding length
        # unless the file declares its own key and value length.
        architecture = {"layer_count": model_metadata["layer_count"],
                        "embedding_length": model_metadata["attention_head_count"]
                        * model_metadata["attention_head_dimension"],
                        "attention_head_count": model_metadata["attention_head_count"],
                        "attention_head_count_kv": model_metadata["attention_head_count_kv"],
                        "kv_element_bytes": element_bytes}
        estimate = estimate_memory_fit(context_tokens=sequences * context_per_sequence_tokens,
                                       model_weights_bytes=artifact_size_bytes, architecture=architecture)
        return {"cache_layout_policy": DENSE_CACHE_POLICY, "caches": None,
                "kv_cache_bytes": estimate["components"]["kv_cache"]["estimate_bytes"],
                "estimate_range_low_bytes": estimate["required_memory"]["estimate_range_low_bytes"],
                "estimate_range_high_bytes": estimate["required_memory"]["estimate_range_high_bytes"]}
    caches = sliding_window_caches(layout, context_per_sequence_tokens, sequences,
                                   2 * model_metadata["attention_head_count_kv"]
                                   * model_metadata["attention_head_dimension"] * element_bytes)
    cache_bytes = sum(cache["bytes"] for cache in caches)
    # Weights and the overhead range are the estimator's; only its dense cache term is replaced.
    overhead = estimate_memory_fit(context_tokens=sequences * context_per_sequence_tokens,
                                   model_weights_bytes=artifact_size_bytes)["components"]["runtime_overhead"]
    return {"cache_layout_policy": SLIDING_WINDOW_CACHE_POLICY, "caches": caches, "kv_cache_bytes": cache_bytes,
            "estimate_range_low_bytes": artifact_size_bytes + cache_bytes + overhead["estimate_range_low_bytes"],
            "estimate_range_high_bytes": artifact_size_bytes + cache_bytes + overhead["estimate_range_high_bytes"]}


def _estimate_bytes(per_sequence: int, sequences: int, artifact_size: int, described: Dict[str, Any],
                    range_key: str) -> int:
    return estimate_cell(described, artifact_size, per_sequence, sequences)[range_key]


def _largest_context(sequences: int, artifact_size: int, described: Dict[str, Any], trained_context: int,
                     budget: int, ratio: Fraction, range_key: str) -> Dict[str, Any]:
    """Largest per-sequence context whose estimate / budget stays at or under ``ratio``, capped at training."""
    def within(per_sequence: int) -> bool:
        used = _estimate_bytes(per_sequence, sequences, artifact_size, described, range_key)
        return Fraction(used) <= ratio * budget

    if within(trained_context):
        best, binding = trained_context, "trained_context_length"
    else:
        # The estimate grows with context, so the largest step multiple inside the limit is found by bisection.
        low, high = 0, trained_context // CONTEXT_STEP_TOKENS + 1
        while high - low > 1:
            middle = (low + high) // 2
            if within(middle * CONTEXT_STEP_TOKENS):
                low = middle
            else:
                high = middle
        best = low * CONTEXT_STEP_TOKENS
        binding = "memory_budget" if best else "no_context_within_budget"
    if not best:
        return {"estimate_range": range_key, "max_context_per_sequence_tokens": None, "total_context_tokens": None,
                "estimated_allocation_bytes": None, "binding_limit": binding}
    return {"estimate_range": range_key, "max_context_per_sequence_tokens": best,
            "total_context_tokens": sequences * best,
            "estimated_allocation_bytes": _estimate_bytes(best, sequences, artifact_size, described, range_key),
            "binding_limit": binding}


def _validate_sequences(sequences: Sequence[int]) -> List[int]:
    counts = list(sequences)
    if not counts or len(counts) > MAX_SEQUENCE_COUNTS:
        raise InputError("sequences must list 1 to %d counts" % MAX_SEQUENCE_COUNTS)
    for count in counts:
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_SEQUENCES:
            raise InputError("each sequence count must be an integer from 1 to %d" % MAX_SEQUENCES)
    if len(set(counts)) != len(counts):
        raise InputError("sequence counts must not repeat")
    return sorted(counts)


def _valid_layout(layout: Any, layer_count: int) -> bool:
    """A cache layout the planner is handed describes whole layers of this file and a real window."""
    if not isinstance(layout, dict) or set(layout) != {"kind", "sliding_window_tokens", "full_context_layer_count",
                                                       "sliding_window_layer_count"}:
        return False
    window, full, windowed = (layout[key] for key in ("sliding_window_tokens", "full_context_layer_count",
                                                      "sliding_window_layer_count"))
    return (layout["kind"] == TWO_CACHE_LAYOUT and all(type(value) is int for value in (window, full, windowed))
            and window > 0 and full >= 0 and windowed > 0 and full + windowed == layer_count)


def plan_context_capacity(gguf: Dict[str, Any], artifact_size_bytes: int, memory_budget_bytes: int,
                          sequences: Sequence[int] = DEFAULT_SEQUENCES,
                          policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Estimate the largest per-sequence context inside a memory budget for each parallel sequence count.

    ``gguf`` is the result of ``read_gguf_context_metadata``. The allocation always comes from
    ``estimate_memory_fit``; this function only searches over its ``context_tokens`` input, and for a file with
    sliding-window layers replaces its dense cache term by the two caches of ``context_cache_layout_v2``. The result
    is an estimate with ``fit_verdict`` ``not_evaluated`` that names its ``cache_layout_policy``; a refusal carries
    reasons, no rows and no policy.
    """
    for value, name in ((artifact_size_bytes, "artifact_size_bytes"), (memory_budget_bytes, "memory_budget_bytes")):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise InputError("%s must be a positive integer" % name)
    counts = _validate_sequences(sequences)
    selected = policy or load_artifact_memory_fit_policy()
    thresholds = selected["fit_thresholds"]
    budget_ratio = _ratio(thresholds["tight_max_inclusive"])
    headroom_ratio = _ratio(thresholds["fits_max_inclusive"])

    reasons = list(gguf.get("refusal_reasons") or [])
    metadata = gguf.get("metadata") if not reasons else None
    described: Optional[Dict[str, Any]] = None
    element_bytes = selected["kv_cache_policy"]["element_bytes"]
    if metadata is not None:
        fields = {name: metadata[name] for name, _ in ESTIMATOR_KEYS}
        try:
            # The policy's own validation of attention geometry (divisibility, KV heads not above heads).
            build_gguf_artifact_memory_fit(artifact_size_bytes, fields, policy=selected)
        except ValueError as exc:
            reasons.append(_reason("architecture_rejected_by_policy", str(exc)))
        else:
            quotient = fields["embedding_length"] // fields["attention_head_count"]
            head_dimension = metadata.get("attention_head_dimension", quotient)
            source = metadata.get("head_dimension_source", QUOTIENT_HEAD_DIMENSION)
            if (isinstance(head_dimension, bool) or not isinstance(head_dimension, int) or head_dimension <= 0
                    or source not in (DECLARED_HEAD_DIMENSION, QUOTIENT_HEAD_DIMENSION)
                    or (source == QUOTIENT_HEAD_DIMENSION and head_dimension != quotient)
                    or (source == DECLARED_HEAD_DIMENSION and "attention_head_dimension" not in metadata)):
                reasons.append(_reason("invalid_value", "the head dimension and its source do not describe one "
                                                        "positive value read from the file"))
            elif "cache_layout" in metadata and not _valid_layout(metadata["cache_layout"], fields["layer_count"]):
                reasons.append(_reason("invalid_value", "the cache layout does not describe a sliding window and "
                                                        "every layer of the file once"))
            else:
                metadata = dict(metadata, attention_head_dimension=head_dimension, head_dimension_source=source)
                described = dict(metadata, kv_element_bytes=element_bytes)
    if described is not None and artifact_size_bytes >= memory_budget_bytes:
        reasons.append(_reason("artifact_size_exceeds_memory_budget",
                               "the model file alone is at least as large as the memory budget"))

    rows: List[Dict[str, Any]] = []
    if described is not None and not reasons:
        trained = metadata["trained_context_length"]
        for count in counts:
            common = (count, artifact_size_bytes, described, trained, memory_budget_bytes)
            rows.append({
                "sequences": count,
                "conservative": _largest_context(*common, budget_ratio, "estimate_range_high_bytes"),
                "conservative_with_policy_headroom": _largest_context(*common, headroom_ratio,
                                                                      "estimate_range_high_bytes"),
                "optimistic": _largest_context(*common, budget_ratio, "estimate_range_low_bytes"),
            })
    cache_policy = None
    if rows:
        cache_policy = SLIDING_WINDOW_CACHE_POLICY if "cache_layout" in metadata else DENSE_CACHE_POLICY
    # A refusal names no policy and keeps the first policy's list of assumptions, as it always did.
    left_out = _LAYOUT_ASSUMPTION[DENSE_CACHE_POLICY if cache_policy == SLIDING_WINDOW_CACHE_POLICY
                                  else SLIDING_WINDOW_CACHE_POLICY]
    return {
        "format": FORMAT,
        "estimator_version": selected["estimator_version"],
        "policy_id": selected["policy_id"],
        "cache_layout_policy": cache_policy,
        "status": "estimated" if rows else "refused",
        "evidence_tier": "artifact_estimated",
        "fit_verdict": "not_evaluated",
        "support_proof": False,
        "model_loaded": False,
        "inputs": {
            "artifact_size_bytes": artifact_size_bytes,
            "artifact_size_source": "local_file_stat",
            "memory_budget_bytes": memory_budget_bytes,
            "sequences": counts,
            "context_step_tokens": CONTEXT_STEP_TOKENS,
        },
        "model_metadata": dict(metadata, architecture=gguf.get("architecture"), source="gguf_metadata",
                               kv_element_bytes=element_bytes)
        if metadata is not None else {"architecture": gguf.get("architecture"), "source": "gguf_metadata"},
        "budget_ratios": {
            "ratio_basis": "estimated allocation bytes / memory_budget_bytes",
            "conservative_and_optimistic_max_inclusive": float(budget_ratio),
            "policy_headroom_max_inclusive": float(headroom_ratio),
            "source": "fit_thresholds of %s" % selected["policy_id"],
        },
        "assumptions": [{"id": key, "statement": text} for key, text in ASSUMPTIONS if key != left_out],
        "rows": rows,
        "refusal_reasons": reasons,
        "confirm_with": CONFIRM_WITH,
        "cannot_claim": list(CANNOT_CLAIM),
    }


def _gib(value: int) -> str:
    return "%.2f GiB" % (value / float(GIB))


def _cell(entry: Dict[str, Any]) -> str:
    tokens = entry["max_context_per_sequence_tokens"]
    if tokens is None:
        return "none"
    return "%d%s" % (tokens, "*" if entry["binding_limit"] == "trained_context_length" else "")


def render(result: Dict[str, Any]) -> str:
    """Render the plain-language table; every line is worded as an estimate."""
    inputs, meta = result["inputs"], result["model_metadata"]
    lines = ["Context capacity ESTIMATE from GGUF file metadata (experimental). The model was not loaded.",
             "Estimator %s under policy %s. Not a measurement and not proof that a setup loads."
             % (result["estimator_version"], result["policy_id"]),
             "File size %s. Memory budget %s." % (_gib(inputs["artifact_size_bytes"]),
                                                  _gib(inputs["memory_budget_bytes"]))]
    if result["status"] != "estimated":
        lines.append("")
        lines.append("No estimate: architecture %s." % (meta.get("architecture") or "unknown"))
        lines.extend("  - %s: %s" % (item["code"], item["detail"]) for item in result["refusal_reasons"])
        lines.append("Nothing was guessed. %s" % CONFIRM_WITH)
        return "\n".join(lines)
    lines.append("Architecture %s: %d layers, embedding %d, %d heads, %d KV heads, trained context %d."
                 % (meta["architecture"], meta["layer_count"], meta["embedding_length"],
                    meta["attention_head_count"], meta["attention_head_count_kv"], meta["trained_context_length"]))
    head_dimension = meta["attention_head_dimension"]
    if meta["head_dimension_source"] == DECLARED_HEAD_DIMENSION:
        lines.append("Head dimension %d, from the key and value length the file declares (embedding / heads is %d)."
                     % (head_dimension, meta["embedding_length"] // meta["attention_head_count"]))
    else:
        lines.append("Head dimension %d, from embedding / heads." % head_dimension)
    layout = meta.get("cache_layout")
    if layout is None:
        lines.append("Context cache: one cache that holds the full context for every layer (%s)."
                     % result["cache_layout_policy"])
    else:
        lines.append("Context cache: %d layers keep the full context; %d layers keep a sliding window of %d tokens, "
                     "in a cache that does not grow with the context (%s)."
                     % (layout["full_context_layer_count"], layout["sliding_window_layer_count"],
                        layout["sliding_window_tokens"], result["cache_layout_policy"]))
    headroom = int(round(100 * (1 - result["budget_ratios"]["policy_headroom_max_inclusive"])))
    header = ("sequences", "conservative", "with %d%% headroom" % headroom, "optimistic")
    table = [header] + [(str(row["sequences"]), _cell(row["conservative"]),
                         _cell(row["conservative_with_policy_headroom"]), _cell(row["optimistic"]))
                        for row in result["rows"]]
    widths = [max(len(line[index]) for line in table) for index in range(len(header))]
    lines.append("")
    lines.append("Largest estimated context per sequence, in tokens (steps of %d):" % inputs["context_step_tokens"])
    lines.extend("  " + "  ".join(cell.rjust(width) for cell, width in zip(line, widths)) for line in table)
    lines.append("")
    lines.append("conservative = the estimator's high range stays inside the budget; optimistic = its low range does.")
    lines.append("* = limited by the trained context length, not by memory. none = no context step stays inside.")
    lines.append("Assumptions:")
    lines.extend("  - %s" % item["statement"] for item in result["assumptions"])
    lines.append(CONFIRM_WITH)
    lines.append("This says nothing about speed, answer quality, or how many users or agents can be served.")
    return "\n".join(lines)


def _parse_sequences(text: str) -> List[int]:
    parts = text.split(",")
    if not all(part.strip().isdigit() and part.strip().isascii() for part in parts):
        raise InputError("--sequences must be comma-separated whole numbers, for example 1,2,4,8")
    return [int(part) for part in parts]


def _parse_budget(gigabytes: float) -> int:
    if not math.isfinite(gigabytes) or gigabytes <= 0 or gigabytes > 1 << 20:
        raise InputError("--memory-gb must be a positive number of GiB")
    budget = int(gigabytes * GIB)
    if budget <= 0:
        raise InputError("--memory-gb is too small")
    return budget


def run(path: str, memory_gb: float, sequences: str) -> Dict[str, Any]:
    """Read one GGUF file and plan against the budget; raises InputError on invalid input."""
    budget = _parse_budget(memory_gb)
    counts = _validate_sequences(_parse_sequences(sequences))
    gguf = read_gguf_context_metadata(path)
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise InputError("cannot read the model file (%s)" % exc.__class__.__name__)
    return plan_context_capacity(gguf, size, budget, counts)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infergrade.context_capacity",
        description="[experimental] Estimate, from GGUF file metadata and a memory budget, the largest context per "
                    "parallel sequence that the memory estimate allows. Offline; the model is never loaded and "
                    "nothing is measured or uploaded.")
    parser.add_argument("model", help="local GGUF model file")
    parser.add_argument("--memory-gb", type=float, required=True,
                        help="memory budget in GiB for weights, context and runtime overhead together")
    parser.add_argument("--sequences", default=",".join(str(count) for count in DEFAULT_SEQUENCES),
                        help="comma-separated parallel sequence counts (default %(default)s)")
    parser.add_argument("--json", action="store_true", help="print the derived estimate as JSON")
    args = parser.parse_args(argv)
    try:
        result = run(args.model, args.memory_gb, args.sequences)
    except InputError as exc:
        print("Invalid input: %s. Nothing was estimated." % exc, file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) if args.json else render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
