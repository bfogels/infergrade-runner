"""EXPERIMENTAL ``infergrade bench``: local speed of one exact GGUF file.

One command, no account, no Hub, no upload, no network. It hashes the file,
runs ``llama-batched-bench`` from the catalog-pinned managed llama.cpp build
(resolved and re-verified by ``infergrade.speed_bench_runtime``) one request
at a time, and returns an internal record dict plus a short human summary.
The record is not part of the Runner contract and has no exported schema.

What it measures (see docs/speed-and-capacity.md):

* A distinct, labelled experimental workload. A "depth" of D filled tokens is
  a D-token synthetic prompt processed from an empty cache (prompt tok/s),
  then n_gen generated tokens at D..D+n_gen (generation tok/s). It is raw
  engine throughput: no chat template, tokenization, sampling chain, HTTP
  server or scheduling. It is not any Runner deployment profile.
* One allocated context (``-c``) is requested for every depth. Equal
  allocation is claimed only when the runtime reports it: every measured row's
  ``n_kv_max`` must agree (and agree with the ``llama_context: n_ctx`` log
  line). Otherwise the record keeps the contexts the runtime reported and
  says the depths are not comparable with each other.
* A separate minimal load probe (same placement and allocated context) gives
  load time and the offload fit check; GPU layers step down on failure and
  the result is labelled partial. The file was just hashed, so the page cache
  is warm; load time is labelled accordingly.
* Memory is scoped to what is measured: peak resident set size (and, on
  macOS, the process peak memory footprint) of the benchmark child as
  reported by ``/usr/bin/time``. On Apple Silicon Metal buffers may be partly
  or not attributed to the process. Runtime-reported buffer sizes are kept
  separately and never added to the process figure.

Safety: children run in their own process group with ``--offline`` and with
LLAMA_ARG_*, HF_* and InferGrade token/Hub variables removed. Ctrl-C or
SIGTERM kills the whole group and nothing is printed as a result. Logs are
parsed from a private temporary directory removed on exit; records carry no
local paths. Windows would need a process-group replacement for
``os.killpg``.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from infergrade import speed_bench_runtime
from infergrade.utils import utcnow_iso

RECORD_TYPE = "infergrade.experimental.speed.v0"
DEFAULT_DEPTH = 1024
LONG_DEPTH = 8192
DEFAULT_N_GEN = 128
DEFAULT_REPETITIONS = 3
KV_CONTEXT_PAD = 256
WARMUP_PROMPT_TOKENS = 128
PROBE_PROMPT_TOKENS = 16
FULL_OFFLOAD_LAYERS = 999
PROPOSED_REPEATABILITY_THRESHOLD = 0.10
OFFLOAD_NOT_REPORTED = "not_reported"
OFFLOAD_CPU_ONLY = "cpu_only"
OFFLOAD_INVALID_REPORT = "invalid_report"  # e.g. 24/23 or 0/0: never evidence of placement
# Placement across the probe and measurement of every run, from the runtime's own reports.
PLACEMENT_CONFIRMED = "confirmed_consistent"
PLACEMENT_NOT_REPORTED = "not_reported"
PLACEMENT_CONFLICTING = "conflicting"
PLACEMENT_UNCONFIRMED_WARNING = (
    "GPU placement unconfirmed: the runtime did not report a valid offloaded-layer count for every load probe and "
    "measurement. Speed figures are valid "
    "for this run, but the repeatability verdict is withheld and the result is not comparable with "
    "confirmed-placement runs."
)
PLACEMENT_CONFLICT_WARNING = (
    "GPU placement differed between runs (or between a load probe and its measurement). The repeatability verdict "
    "is withheld and the result is not comparable with confirmed-placement runs."
)
CPU_ONLY_REQUESTED_GPU_WARNING = (
    "GPU layers were requested but the runtime offloaded no layers: these figures describe CPU inference."
)
MAX_STDOUT_BYTES = 16 * 1024 * 1024
MAX_STDERR_BYTES = 8 * 1024 * 1024
GIB = 1024 ** 3
MIB = 1024 ** 2

CONTEXT_CONFIRMED_EQUAL = "confirmed_equal"
CONTEXT_DIFFERS = "differs"
CONTEXT_NOT_CONFIRMED = "not_confirmed"

WORKLOAD = {
    "id": "infergrade.experimental.synthetic_speed.v0",
    "label": "EXPERIMENTAL synthetic speed workload",
    "tool": speed_bench_runtime.BENCH_TOOL,
    "description": (
        "One sequence. A synthetic prompt of D runtime-generated token ids is processed from an empty "
        "cache, then n_gen tokens are generated at that depth. No text, chat template, sampling chain, "
        "HTTP server or scheduling."
    ),
    "deployment_profile": None,
    "not_a_deployment_profile": (
        "This workload is not one of the Runner's deployment profiles and is not equivalent to them. "
        "Its numbers are not deployment-profile results and say nothing about end-to-end request latency."
    ),
}

_SCRUBBED_ENV_PREFIXES = ("LLAMA_ARG_", "HF_", "HUGGING_FACE_")
_SCRUBBED_ENV_EXACT = ("LLAMA_CACHE", "LLAMA_OFFLINE")
_INFERGRADE_SECRET_MARKERS = ("TOKEN", "API_URL", "HUB", "PAIR", "SECRET", "KEY")

GGUF_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0", 38: "MXFP4_MOE",
}

MEMORY_LIMITATION = (
    "Peak memory is the benchmark child's maximum resident set size as reported by /usr/bin/time "
    "(plus, on macOS, its peak memory footprint). Memory-mapped weights count only once resident, and on "
    "Apple Silicon Metal buffers (weights, KV cache, compute) may be partly or not attributed to the "
    "process, so the figures can under-count GPU-side unified memory. Runtime-reported buffer sizes are "
    "listed separately and are not added to the process figures."
)
MEMORY_SCOPE = (
    "Measured for this experimental speed workload at its allocated context only. It does not establish "
    "that another task, context or output length will fit; that remains unknown."
)
LOAD_BASIS = (
    "Wall-clock of a separate minimal process (runtime start, weight load, context allocation at the "
    "same allocated context and placement, 16 prompt tokens, 1 generated token). The file was read for "
    "hashing just before, so it was likely already in the OS page cache; page cache state is not controlled, "
    "and a file larger than free memory may not have stayed cached."
)
CONTEXT_COMPARABILITY = (
    "Results at the same filled depth are comparable only at the same allocated context: for example the 1k "
    "figures from a run with --long (8448-token context) and without it (1280-token context) must not be compared."
)
TTFT_BASIS = (
    "Derived, not measured: mean prompt-processing time at this depth plus one mean generation step. "
    "Excludes tokenization, chat template, sampling, HTTP and scheduling."
)


class BenchError(RuntimeError):
    """Bench could not produce a complete measurement."""

    def __init__(self, message: str, attempts: Optional[List[Dict[str, Any]]] = None):
        super().__init__(message)
        self.attempts = list(attempts or [])


class BenchDeferred(BenchError):
    """macOS reported elevated memory pressure at a readiness checkpoint; nothing further was launched."""

    def __init__(self, message: str, stage: str, checkpoints: List[Dict[str, Any]]):
        super().__init__(message)
        self.stage = stage
        self.checkpoints = list(checkpoints)


class RuntimeUnavailable(BenchError):
    """The pinned, verified benchmark tool is not available; nothing was measured."""

    kind = "build_unverified"
    guidance: Tuple[str, ...] = ()


# --------------------------------------------------------------------------
# Options


@dataclass
class BenchOptions:
    model_path: str
    depths: Tuple[int, ...] = (DEFAULT_DEPTH,)
    n_gen: int = DEFAULT_N_GEN
    repetitions: int = DEFAULT_REPETITIONS
    repeat: int = 1
    context: Optional[int] = None
    n_batch: int = 2048
    n_ubatch: int = 512
    n_threads: Optional[int] = None
    flash_attn: str = "auto"
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    max_gpu_layers: int = FULL_OFFLOAD_LAYERS
    runtime_build_id: Optional[str] = None
    child_timeout_s: float = 1800.0

    def validate(self) -> None:
        if "://" in str(self.model_path):
            raise BenchError("bench accepts a local GGUF path only. It never downloads or contacts a service.")
        if not self.depths or any(int(d) < 16 or int(d) > 131072 for d in self.depths):
            raise BenchError("Depths must be between 16 and 131072 tokens.")
        if len(set(self.depths)) != len(self.depths):
            raise BenchError("Depths must be distinct.")
        if not 1 <= int(self.n_gen) <= 4096:
            raise BenchError("--n-gen must be between 1 and 4096.")
        if not 1 <= int(self.repetitions) <= 20:
            raise BenchError("--repetitions must be between 1 and 20.")
        if not 1 <= int(self.repeat) <= 10:
            raise BenchError("--repeat must be between 1 and 10.")
        if self.flash_attn not in ("auto", "on", "off"):
            raise BenchError("--flash-attn must be auto, on or off.")
        if self.cache_type_k != "f16" or self.cache_type_v != "f16":
            raise BenchError("This experimental bench measures F16 K/V only.")
        if int(self.max_gpu_layers) < 0:
            raise BenchError("--max-gpu-layers must be zero or positive.")
        if int(self.n_batch) < 1 or int(self.n_ubatch) < 1:
            raise BenchError("--batch-size and --ubatch-size must be positive.")
        if self.n_threads is not None and int(self.n_threads) < 1:
            raise BenchError("--threads must be positive.")
        if float(self.child_timeout_s) <= 0:
            raise BenchError("--child-timeout must be positive.")


def allocated_context(depths: Sequence[int], n_gen: int, explicit: Optional[int] = None) -> int:
    """One requested allocation shared by every depth, with room for n_gen output tokens."""
    needed = max(int(d) for d in depths) + int(n_gen)
    if explicit is not None:
        if int(explicit) < needed:
            raise BenchError("--context %s is smaller than the deepest fill plus output (%s tokens)." % (explicit, needed))
        return int(explicit)
    return int(math.ceil(needed / float(KV_CONTEXT_PAD)) * KV_CONTEXT_PAD)


def gpu_layer_candidates(block_count: Optional[int], start: int = FULL_OFFLOAD_LAYERS) -> List[int]:
    """Descending GPU-layer settings to try; the first that fits is used."""
    start = int(start)
    if start <= 0:
        return [0]
    values = [start]
    if block_count:
        for fraction in (1.0, 0.75, 0.5, 0.25):
            values.append(int(math.ceil(int(block_count) * fraction)))
    values.append(0)
    return sorted({value for value in values if value <= start}, reverse=True)


# --------------------------------------------------------------------------
# GGUF metadata (bounded, seeks past large arrays, never reads tensor data)

_FIXED_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRUCT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _read_exact(handle, length: int) -> bytes:
    payload = handle.read(length)
    if len(payload) != length:
        raise BenchError("The GGUF metadata ended unexpectedly.")
    return payload


def _read_gguf_string(handle) -> str:
    length = struct.unpack("<Q", _read_exact(handle, 8))[0]
    if length > 16 * 1024 * 1024:
        raise BenchError("A GGUF metadata string is unexpectedly large.")
    return _read_exact(handle, length).decode("utf-8", errors="replace")


def _skip_gguf_value(handle, value_type: int) -> None:
    if value_type in _FIXED_WIDTH:
        handle.seek(_FIXED_WIDTH[value_type], os.SEEK_CUR)
        return
    if value_type == 8:
        length = struct.unpack("<Q", _read_exact(handle, 8))[0]
        handle.seek(length, os.SEEK_CUR)
        return
    if value_type == 9:
        item_type = struct.unpack("<I", _read_exact(handle, 4))[0]
        count = struct.unpack("<Q", _read_exact(handle, 8))[0]
        if count > 50000000:
            raise BenchError("A GGUF metadata array is unexpectedly large.")
        if item_type in _FIXED_WIDTH:
            handle.seek(_FIXED_WIDTH[item_type] * count, os.SEEK_CUR)
            return
        for _ in range(count):
            _skip_gguf_value(handle, item_type)
        return
    raise BenchError("Unsupported GGUF metadata value type %s." % value_type)


def _as_int(value: Any) -> Optional[int]:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def read_gguf_bench_metadata(path: str) -> Dict[str, Any]:
    """Read the few GGUF keys the bench records."""
    values: Dict[str, Any] = {}
    with open(path, "rb") as handle:
        if handle.read(4) != b"GGUF":
            raise BenchError("The selected file is not a GGUF model.")
        version = struct.unpack("<I", _read_exact(handle, 4))[0]
        _read_exact(handle, 8)  # tensor count
        count = struct.unpack("<Q", _read_exact(handle, 8))[0]
        if count > 1000000:
            raise BenchError("The GGUF metadata header is implausible.")
        for _ in range(count):
            key = _read_gguf_string(handle)
            value_type = struct.unpack("<I", _read_exact(handle, 4))[0]
            interesting = key.startswith("general.") or key.endswith((".block_count", ".context_length"))
            if interesting and value_type in _STRUCT:
                values[key] = struct.unpack(_STRUCT[value_type], _read_exact(handle, _FIXED_WIDTH[value_type]))[0]
            elif interesting and value_type == 8:
                values[key] = _read_gguf_string(handle)[:256]
            else:
                _skip_gguf_value(handle, value_type)
            arch = values.get("general.architecture")
            if arch and all(k in values for k in ("general.file_type", arch + ".block_count", arch + ".context_length")):
                break
    arch = values.get("general.architecture")
    file_type = _as_int(values.get("general.file_type"))
    return {
        "gguf_version": int(version),
        "architecture": arch,
        "file_type": file_type,
        "file_type_label": GGUF_FILE_TYPES.get(file_type) if file_type is not None else None,
        "block_count": _as_int(values.get("%s.block_count" % arch)) if arch else None,
        "context_length": _as_int(values.get("%s.context_length" % arch)) if arch else None,
    }


def sha256_file(path: str, progress: Optional[Callable[[str], None]] = None) -> Tuple[str, int]:
    """Stream the file once; returns (sha256, bytes read)."""
    digest = hashlib.sha256()
    total = 0
    size = os.path.getsize(path)
    next_report = 0.25
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            total += len(chunk)
            if progress and size and total / float(size) >= next_report:
                progress("Hashing: %d%%" % int(100 * total / size))
                next_report += 0.25
    return digest.hexdigest(), total


def _file_fingerprint(path: str) -> Tuple[int, int, int, int]:
    info = os.stat(path)
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


# --------------------------------------------------------------------------
# Child processes


@dataclass
class ChildResult:
    returncode: int
    stdout: str
    stderr: str
    wall_s: float
    time_metrics: Dict[str, Any] = field(default_factory=dict)
    timed_out: bool = False


def child_environment(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Environment for llama.cpp children: no overrides, no tokens, no Hub."""
    env = dict(os.environ if base is None else base)
    for key in list(env):
        upper = key.upper()
        if upper.startswith(_SCRUBBED_ENV_PREFIXES) or upper in _SCRUBBED_ENV_EXACT:
            del env[key]
        elif upper.startswith("INFERGRADE_") and any(marker in upper for marker in _INFERGRADE_SECRET_MARKERS):
            del env[key]
    return env


def time_wrapper(system: Optional[str] = None, exists: Callable[[str], bool] = os.path.exists) -> Tuple[List[str], str]:
    system = system or platform.system()
    if system == "Darwin" and exists("/usr/bin/time"):
        return ["/usr/bin/time", "-l", "-o"], "macos_usr_bin_time_l"
    if system == "Linux" and exists("/usr/bin/time"):
        return ["/usr/bin/time", "-v", "-o"], "linux_usr_bin_time_v"
    return [], "unavailable"


def parse_time_output(text: str, method: str) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {"method": method}
    if method.startswith("macos"):
        match = re.search(r"^\s*(\d+)\s+maximum resident set size", text, re.MULTILINE)
        if match:
            metrics["max_rss_bytes"] = int(match.group(1))
        match = re.search(r"^\s*(\d+)\s+peak memory footprint", text, re.MULTILINE)
        if match:
            metrics["peak_footprint_bytes"] = int(match.group(1))
    elif method.startswith("linux"):
        match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
        if match:
            metrics["max_rss_bytes"] = int(match.group(1)) * 1024
    return metrics


def _block_interrupts() -> Optional[Any]:
    """Defer SIGINT/SIGTERM so a second Ctrl-C cannot skip the SIGKILL step."""
    if os.name == "nt" or not hasattr(signal, "pthread_sigmask"):  # pragma: no cover - portability path
        return None
    try:
        return signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    except (OSError, ValueError):  # pragma: no cover - defensive
        return None


def terminate_process_group(proc: Any, grace_s: float = 5.0) -> None:
    """Kill the child and everything it started. Safe to call twice.

    Interrupt signals are deferred while this runs; a pending one is delivered
    afterwards, once the child group is gone.
    """
    if proc.poll() is not None:
        return
    previous_mask = _block_interrupts()
    try:
        _terminate_process_group(proc, grace_s)
    finally:
        if previous_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


def _terminate_process_group(proc: Any, grace_s: float) -> None:
    for sig, fallback in ((signal.SIGTERM, "terminate"), (getattr(signal, "SIGKILL", signal.SIGTERM), "kill")):
        try:
            if os.name == "nt":  # pragma: no cover - portability path
                getattr(proc, fallback)()
            else:
                os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                getattr(proc, fallback)()
            except OSError:
                pass
        try:
            proc.wait(timeout=grace_s)
            return
        except subprocess.TimeoutExpired:
            continue


def _read_bounded(path: Path, limit: int, tail: bool = False) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if tail and size > limit:
                handle.seek(size - limit)
            data = handle.read(limit)
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


class ChildRunner:
    """Run one llama.cpp child at a time inside a private scratch directory."""

    def __init__(self, workdir: Path, timeout_s: float, popen: Callable[..., Any] = subprocess.Popen):
        self.workdir = Path(workdir)
        self.timeout_s = float(timeout_s)
        self.popen = popen
        self.wrapper, self.memory_method = time_wrapper()
        self._counter = 0

    def __call__(self, command: List[str], label: str, measure_memory: bool = True) -> ChildResult:
        self._counter += 1
        stem = "%02d-%s" % (self._counter, re.sub(r"[^a-z0-9-]", "-", label.lower()))
        out_path = self.workdir / (stem + ".out")
        err_path = self.workdir / (stem + ".err")
        time_path = self.workdir / (stem + ".time")
        full = list(command)
        if measure_memory and self.wrapper:
            full = self.wrapper + [str(time_path)] + full
        timed_out = False
        with out_path.open("wb") as out, err_path.open("wb") as err:
            start = time.monotonic()
            try:
                proc = self.popen(
                    full,
                    stdout=out,
                    stderr=err,
                    stdin=subprocess.DEVNULL,
                    env=child_environment(),
                    start_new_session=(os.name != "nt"),
                )
            except OSError as exc:
                raise BenchError("The benchmark tool could not start (%s)." % exc.__class__.__name__) from exc
            try:
                try:
                    returncode = proc.wait(timeout=self.timeout_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    terminate_process_group(proc)
                    returncode = proc.returncode if proc.returncode is not None else -9
            except BaseException:
                terminate_process_group(proc)
                raise
            wall = time.monotonic() - start
        metrics: Dict[str, Any] = {"method": self.memory_method if (measure_memory and self.wrapper) else "unavailable"}
        if measure_memory and self.wrapper:
            metrics = parse_time_output(_read_bounded(time_path, 64 * 1024), self.memory_method)
        return ChildResult(
            returncode=int(returncode),
            stdout=_read_bounded(out_path, MAX_STDOUT_BYTES),
            stderr=_read_bounded(err_path, MAX_STDERR_BYTES, tail=True),
            wall_s=wall,
            time_metrics=metrics,
            timed_out=timed_out,
        )


# --------------------------------------------------------------------------
# Commands


def batched_command(binary: str, model: str, options: BenchOptions, context: int, n_gpu_layers: int,
                    prompts: Sequence[int], n_gen: int) -> List[str]:
    command = [
        binary, "-m", model,
        "-c", str(int(context)),
        "-b", str(int(options.n_batch)), "-ub", str(int(options.n_ubatch)),
        "-npp", ",".join(str(int(p)) for p in prompts),
        "-ntg", str(int(n_gen)),
        "-npl", "1",
        "-ngl", str(int(n_gpu_layers)),
        "-ctk", options.cache_type_k, "-ctv", options.cache_type_v,
        "-fa", options.flash_attn,
        "-fit", "off",
        "--output-format", "jsonl",
        "-lv", "4",
        "--offline",
    ]
    if options.n_threads:
        command += ["-t", str(int(options.n_threads))]
    return command


def batched_measure_prompts(depths: Sequence[int], repetitions: int) -> Tuple[List[int], int]:
    """Warmup entry first (discarded), then each depth ``repetitions`` times."""
    warmup = min(WARMUP_PROMPT_TOKENS, min(int(d) for d in depths))
    prompts = [warmup]
    for depth in depths:
        prompts.extend([int(depth)] * int(repetitions))
    return prompts, 1


# --------------------------------------------------------------------------
# Parsers

_LOG = {
    "offloaded": re.compile(r"offloaded (\d+)/(\d+) layers to GPU"),
    "n_ctx": re.compile(r"llama_context: n_ctx\s+=\s+(\d+)"),
    "flash_resolved": re.compile(r"Flash Attention (enabled|disabled)", re.IGNORECASE),
    "load_time": re.compile(r"llama_perf_context_print:\s+load time =\s+([\d.]+) ms"),
    "kv_size": re.compile(r"llama_kv_cache: size =\s+([\d.]+) MiB \(\s*(\d+) cells"),
    "kv_types": re.compile(r"K \((\w+)\):.*V \((\w+)\):"),
    "model_buffer": re.compile(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB"),
    "compute_buffer": re.compile(r"(\S+) compute buffer size =\s+([\d.]+) MiB"),
    "device": re.compile(r"using device \S+ \(([^)]+)\)"),
    "version": re.compile(r"version:\s*([0-9]{1,10})(?=$|[\s(])(.*)"),
    "alloc_failure": re.compile(
        r"failed to allocate|out of memory|insufficient memory|OutOfMemory|unable to allocate|"
        r"failed to create context|failed to load model|error loading model",
        re.IGNORECASE,
    ),
}


def parse_runtime_log(text: str) -> Dict[str, Any]:
    """Extract placement, context, K/V types and buffer facts from llama.cpp logs."""
    parsed: Dict[str, Any] = {
        "layers_offloaded": None,
        "offload_reports": [],
        "n_ctx_observed": [],
        "flash_attn_resolved": None,
        "load_time_ms": [],
        "kv_cache_mib": None,
        "kv_cache_cells": None,
        "kv_cache_types": None,
        "model_buffers_mib": {},
        "compute_buffers_mib": {},
        "device": None,
        "alloc_failure": False,
    }

    def observe_setting(name, value):
        # Preserve the established scalar report, but retain conflicts for strict measurements.
        if parsed[name] is not None and parsed[name] != value:
            parsed["conflicting_setting"] = name
        parsed[name] = value

    for line in (text or "").splitlines():
        reports = _LOG["offloaded"].findall(line)
        if reports:
            for used, total in reports:
                counts = [int(used), int(total)]
                if counts not in parsed["offload_reports"]:
                    parsed["offload_reports"].append(counts)
            continue
        match = _LOG["n_ctx"].search(line)
        if match:
            parsed["n_ctx_observed"].append(int(match.group(1)))
            continue
        match = _LOG["flash_resolved"].search(line)
        if match:
            observe_setting("flash_attn_resolved", match.group(1).lower())
            continue
        match = _LOG["load_time"].search(line)
        if match:
            parsed["load_time_ms"].append(float(match.group(1)))
            continue
        match = _LOG["kv_size"].search(line)
        if match:
            parsed["kv_cache_mib"] = float(match.group(1))
            parsed["kv_cache_cells"] = int(match.group(2))
            types = _LOG["kv_types"].search(line)
            if types:
                observe_setting("kv_cache_types", [types.group(1).lower(), types.group(2).lower()])
            continue
        match = _LOG["model_buffer"].search(line)
        if match:
            parsed["model_buffers_mib"][match.group(1)] = float(match.group(2))
            continue
        match = _LOG["compute_buffer"].search(line)
        if match:
            parsed["compute_buffers_mib"][match.group(1)] = float(match.group(2))
            continue
        match = _LOG["device"].search(line)
        if match and not parsed["device"]:
            parsed["device"] = match.group(1).strip()
        if _LOG["alloc_failure"].search(line):
            parsed["alloc_failure"] = True
    if len(parsed["offload_reports"]) == 1:
        parsed["layers_offloaded"] = parsed["offload_reports"][0]
    return parsed


def parse_version_output(text: str) -> Dict[str, Any]:
    reports = set()
    for line in (text or "").splitlines():
        line = line.strip()
        if not line.startswith("version:"):
            continue
        match = _LOG["version"].fullmatch(line)
        if not match:
            reports.add((None, None))
            continue
        # A numeric contradiction matters even if the commit is absent or opaque.
        commit = re.fullmatch(r"\(([0-9a-fA-F]+)\)", match.group(2).strip())
        reports.add((int(match.group(1)), commit.group(1).lower() if commit else None))
    if len(reports) > 1:
        raise BenchError("The bench tool reported conflicting versions.")
    number, commit_id = next(iter(reports), (None, None))
    return {"build_number": number, "commit": commit_id}


# Builds that are not the active catalog pin (an explicit unpinned managed build or the catalog
# rollback) are measured only for the tester's own machine. They must positively confirm their release
# before any probe and must run the identical workload; their records carry an own-machine scope.
PRIMARY_BASIS = "active_signed_catalog"
NONPRIMARY_LABELS = {
    "catalog_rollback": "the catalog rollback build",
    "explicit_managed_build_unpinned": "an explicitly selected unpinned managed build",
}


def _is_nonprimary(runtime: Dict[str, Any]) -> bool:
    return (runtime.get("identity") or {}).get("selection_basis") != PRIMARY_BASIS


def _require_confirmed_version(report: Dict[str, Any], release: Optional[str]) -> None:
    """Require a matching release number and a reported commit before probing."""
    if report.get("matches_release") is True:
        return
    if report.get("build_number") is None:
        why = "the bench tool reported no parseable version"
    elif not (isinstance(release, str) and re.fullmatch(r"b[0-9]{1,10}", release)):
        why = "the managed package has no numbered release label to compare with"
    elif not report.get("commit"):
        why = "the bench tool's version line has no commit"
    else:
        why = "the version could not be confirmed"
    raise BenchError("Bench needs a matching release number and a reported commit for this build, but "
                     "%s. Nothing was measured." % why)


def _context_contradiction(context_check: Dict[str, Any]) -> Optional[str]:
    """Contradictory context observations (not merely missing ones)."""
    if context_check.get("state") == CONTEXT_DIFFERS:
        return context_check.get("reason") or "The runtime reported different allocated contexts."
    reported = {v for item in context_check.get("reported_by_depth") or [] for v in item.get("reported") or []}
    logged = set(context_check.get("log_n_ctx") or [])
    if len(logged) > 1:
        return "The runtime logged different allocated contexts (%s)." % sorted(logged)
    if reported and logged and reported != logged:
        return "The runtime's JSON (%s) and log (%s) disagree on the allocated context." % (
            ", ".join(str(v) for v in sorted(reported)), ", ".join(str(v) for v in sorted(logged)))
    # A missing depth can hide a mismatch in the remaining rows or the log.
    observed = reported | logged
    if observed and observed != {context_check["requested"]}:
        return "The runtime reported an allocated context of %s for a request of %s." % (
            next(iter(observed)), context_check["requested"])
    return None


def _refuse_nonprimary_conflicts(requested: Dict[str, Any], reported: Dict[str, Any],
                                 context_check: Dict[str, Any]) -> None:
    confirmed = _settings_mismatches(requested, reported, context_check)
    flash = {"on": "enabled", "off": "disabled"}.get(requested.get("flash_attn"))
    resolved = reported.get("flash_attn_resolved")
    if flash and resolved and resolved != flash:
        raise BenchError("Requested Flash Attention %s but the runtime reported %s. No result was reported."
                         % (flash, resolved))
    if confirmed:
        raise BenchError("The runtime reported workload settings that differ from the request (%s). A build that "
                         "is not the catalog pin must run the identical workload, so no result was reported." % ", ".join(
                             "%s: requested %s, reported %s" % (m["setting"], m["requested"], m["reported"])
                             for m in confirmed))
    contradiction = _context_contradiction(context_check)
    if contradiction:
        raise BenchError("%s For a build that is not the catalog pin, contradictory context evidence means no "
                         "result was reported." % contradiction)


def _nonprimary_scope(identity: Dict[str, Any]) -> Dict[str, Any]:
    basis = identity.get("selection_basis")
    build_id = identity.get("runtime_build_id")
    statement = ("This measurement applies only to this machine and build %s (%s, release %s). Do not compare, pool "
                 "or rank these numbers with results from any other build, even one with the same release label."
                 % (build_id, NONPRIMARY_LABELS.get(basis, basis), identity.get("build") or "unknown"))
    return {
        "statement": statement,
        "own_machine_only": True,
        "selection_basis": basis,
        "catalog_rollback": basis == "catalog_rollback",
        "not_the_catalog_pin": True,
        "release_label": identity.get("build"),
        "comparable_only_with_runtime_build_id": build_id,
        "pool_rank_or_join_with_other_builds": False,
    }


def _checked_version(result: ChildResult, release: Optional[str]) -> Dict[str, Any]:
    if result.timed_out:
        raise BenchError("The bench tool version check timed out.")
    if result.returncode:
        raise BenchError("The bench tool version check failed (exit %d)." % result.returncode)
    report = parse_version_output(result.stdout + "\n" + result.stderr)
    # Only a numbered upstream tag can be compared with llama.cpp's version line.
    tag = re.fullmatch(r"b([0-9]{1,10})", release) if isinstance(release, str) else None
    number = report["build_number"]
    comparable = tag is not None and number is not None
    if comparable and int(tag.group(1)) != number:
        raise BenchError("The managed package identifies %s but the bench tool reports build %d." % (release, number))
    return dict(report, matches_release=True if comparable and report["commit"] else None)


def parse_batched_jsonl(text: str) -> List[Dict[str, Any]]:
    rows = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and {"pp", "tg", "speed_pp", "speed_tg", "t_pp", "t_tg"} <= set(row):
            rows.append(row)
    return rows


_ROW_SETTINGS = ("n_batch", "n_ubatch", "n_gpu_layers", "n_threads", "n_threads_batch",
                 "flash_attn", "is_pp_shared")


def _validate_row(row: Dict[str, Any], prompt: int, generated: int) -> None:
    """Validate the engine's single-sequence workload before any numeric conversion."""
    for key, expected in (("pp", prompt), ("tg", generated), ("pl", 1)):
        value = row.get(key)
        if type(value) is not int or value != expected:
            raise BenchError("Unexpected %s in benchmark output. Expected integer %d." % (key, expected))
    for key in ("speed_pp", "speed_tg", "t_pp", "t_tg", "t"):
        if key == "t" and key not in row:
            continue
        value = row.get(key)
        if (type(value) not in (int, float) or not 0 <= value <= sys.float_info.max
                or (key.startswith("speed_") and value == 0)):
            raise BenchError("Invalid %s in benchmark output." % key)
    for key in _ROW_SETTINGS:
        if key in row and type(row[key]) is not int:
            raise BenchError("Invalid %s in benchmark settings." % key)
    tokens = prompt + generated
    if "n_kv" in row and (type(row["n_kv"]) is not int or row["n_kv"] != tokens):
        raise BenchError("The reported KV token count disagrees with the workload.")
    context = row.get("n_kv_max")
    if context is not None and (type(context) is not int or context < tokens):
        raise BenchError("The reported n_kv_max must be an integer covering the prompt and generated tokens.")


def _summary(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    values = [float(v) for v in values]
    if not values:
        return None, None
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else None)


def measurements_from_batched(rows: List[Dict[str, Any]], depths: Sequence[int], repetitions: int,
                              n_gen: int, warmup_entries: int) -> List[Dict[str, Any]]:
    """Per-depth speed from one llama-batched-bench run. Refuses incomplete output.

    Context is recorded per depth as the runtime reported it; whether it was
    equal across depths is decided by ``assess_context``, not here.
    """
    expected = warmup_entries + len(depths) * repetitions
    if len(rows) != expected:
        raise BenchError("llama-batched-bench returned %d of %d expected rows; measurement incomplete." % (len(rows), expected))
    warmup = min(WARMUP_PROMPT_TOKENS, min(depths))
    for row in rows[:warmup_entries]:
        _validate_row(row, warmup, n_gen)
    for name in _ROW_SETTINGS:
        if any(row.get(name) != rows[0].get(name) for row in rows):
            raise BenchError("The runtime changed %s between benchmark rows." % name)
    measured = rows[warmup_entries:]
    results = []
    for index, depth in enumerate(depths):
        group = measured[index * repetitions:(index + 1) * repetitions]
        for row in group:
            _validate_row(row, depth, n_gen)
        pp, pp_sd = _summary([row["speed_pp"] for row in group])
        tg, tg_sd = _summary([row["speed_tg"] for row in group])
        t_pp = statistics.fmean(float(row["t_pp"]) for row in group)
        t_tg = statistics.fmean(float(row["t_tg"]) for row in group)
        reported = [row.get("n_kv_max") for row in group]
        results.append({
            "depth_tokens": int(depth),
            "pp_tokens_per_s": pp,
            "pp_stddev": pp_sd,
            "tg_tokens_per_s": tg,
            "tg_stddev": tg_sd,
            "prompt_processing_s": t_pp,
            "generation_s": t_tg,
            "tool_seconds": round(sum(float(row.get("t", float(row["t_pp"]) + float(row["t_tg"]))) for row in group), 4),
            "approx_ttft_s_derived": t_pp + t_tg / float(n_gen),
            "n_samples": len(group),
            "samples": {
                "pp_tokens_per_s": [round(float(row["speed_pp"]), 4) for row in group],
                "tg_tokens_per_s": [round(float(row["speed_tg"]), 4) for row in group],
            },
            "allocated_context_reported": sorted({value for value in reported if value is not None}),
            "allocated_context_missing_rows": sum(1 for value in reported if value is None),
        })
    return results


def assess_context(requested: int, depths: Sequence[int], runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Decide whether the runtime confirmed one equal allocated context for every depth.

    ``confirmed_equal`` needs every measured row to report ``n_kv_max``, one
    value across all depths and runs, and no disagreeing ``llama_context:
    n_ctx`` log line. ``differs`` means the runtime reported more than one
    value. Anything else is ``not_confirmed``.
    """
    per_depth = []
    values = set()
    missing = 0
    for depth in depths:
        reported = set()
        for run in runs:
            item = next(m for m in run["measurements"] if m["depth_tokens"] == depth)
            reported.update(item["allocated_context_reported"])
            missing += int(item["allocated_context_missing_rows"])
        per_depth.append({"depth_tokens": int(depth), "reported": sorted(reported)})
        values.update(reported)
    log_values = sorted({value for run in runs for value in run.get("n_ctx_observed") or []})
    reason = None
    if len(values) > 1:
        state = CONTEXT_DIFFERS
        reason = "The runtime reported different allocated contexts (%s)." % ", ".join(str(v) for v in sorted(values))
    elif missing or not values:
        state = CONTEXT_NOT_CONFIRMED
        reason = "The runtime did not report the allocated context for every measurement."
    elif log_values and set(log_values) != values:
        state = CONTEXT_NOT_CONFIRMED
        reason = "The runtime's JSON (%s) and log (%s) disagree on the allocated context." % (
            sorted(values)[0], ", ".join(str(v) for v in log_values))
    else:
        state = CONTEXT_CONFIRMED_EQUAL
    allocated = sorted(values)[0] if state == CONTEXT_CONFIRMED_EQUAL else None
    return {
        "state": state,
        "requested": int(requested),
        "allocated_context": allocated,
        "matches_request": (allocated == int(requested)) if allocated is not None else None,
        "reported_by_depth": per_depth,
        "log_n_ctx": log_values,
        "comparable_across_depths": (state == CONTEXT_CONFIRMED_EQUAL) if len(depths) > 1 else None,
        "reason": reason,
        "basis": "n_kv_max reported by llama-batched-bench for every measured row, cross-checked with the "
                 "'llama_context: n_ctx' log line",
    }


def spread(values: Sequence[float]) -> Optional[float]:
    """(max - min) / median, the proposed repeatability statistic."""
    values = [float(v) for v in values if v is not None]
    if len(values) < 2:
        return None
    median = statistics.median(values)
    return (max(values) - min(values)) / median if median else None


# --------------------------------------------------------------------------
# Host facts (local commands only)


def _capture(command: List[str], timeout: float = 5.0) -> Optional[str]:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                   env=child_environment(), stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return (completed.stdout or "").strip() or None


def capture_hardware(capture: Optional[Callable[..., Optional[str]]] = None) -> Dict[str, Any]:
    capture = capture or _capture  # resolved at call time so tests can patch _capture
    system = platform.system()
    chip = None
    memory_bytes = None
    os_label = system
    if system == "Darwin":
        chip = capture(["sysctl", "-n", "machdep.cpu.brand_string"])
        memory = capture(["sysctl", "-n", "hw.memsize"])
        memory_bytes = int(memory) if memory and memory.isdigit() else None
        os_label = "macOS %s" % (platform.mac_ver()[0] or "unknown")
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        chip = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
        try:
            memory_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError, AttributeError):
            memory_bytes = None
        os_label = "Linux %s" % platform.release()
    return {"chip": chip or platform.machine(), "memory_bytes": memory_bytes, "gpu": None, "os": os_label,
            "arch": platform.machine()}


def capture_machine_state(capture: Optional[Callable[..., Optional[str]]] = None) -> Dict[str, Any]:
    capture = capture or _capture  # resolved at call time so tests can patch _capture
    state: Dict[str, Any] = {}
    try:
        state["load_average_1m"] = round(os.getloadavg()[0], 2)
    except (OSError, AttributeError):
        state["load_average_1m"] = None
    if platform.system() == "Darwin":
        pressure = capture(["memory_pressure"], 10.0)
        match = re.search(r"free percentage:\s*([0-9]{1,3})%", pressure or "")
        state["memory_free_percent"] = int(match.group(1)) if match else None
        swap = capture(["sysctl", "-n", "vm.swapusage"])
        match = re.search(r"used = ([0-9]{1,12}(?:\.[0-9]{1,6})?)M", swap or "")
        state["swap_used_mib"] = float(match.group(1)) if match else None
        power = capture(["pmset", "-g", "batt"]) or ""
        state["power_source"] = "ac" if "AC Power" in power else "battery" if "Battery Power" in power else None
        state["memory_pressure_level"] = parse_pressure_level(capture(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]))
    return state


def parse_pressure_level(text: Optional[str]) -> Optional[int]:
    """1-3 ASCII digits only. Superscripts, other scripts' digits, huge digit strings or noise give None."""
    match = re.fullmatch(r"\s*([0-9]{1,3})\s*", text or "")
    return int(match.group(1)) if match else None


# --------------------------------------------------------------------------
# Readiness checkpoints (macOS kernel memory pressure)

READINESS_POLICY = "macos_memory_pressure_checkpoints_v1"
# kern.memorystatus_vm_pressure_level reports 1 (normal), 2 (warning) or 4 (critical).
PRESSURE_LEVELS = {1: "normal", 2: "warning", 4: "critical"}
READINESS_STAGES = {"before_hashing": "before hashing the model file",
                    "before_model_load": "after hashing, before loading the model"}
READINESS_MONITORS = ("macOS kernel memory pressure level before hashing, after hashing and immediately before "
                      "every model-bearing child launch, including GPU-layer fallbacks (defers when warning or critical)",
                      "memory free percentage, swap used and power source at each checkpoint (recorded only)")
READINESS_NOT_MONITORED = ("pressure while a model child is running",
                           "GPU memory, thermal state or other processes",
                           "memory pressure on Linux or Windows")


def _stage_phrase(stage: str, checkpoint: Optional[Dict[str, Any]] = None) -> str:
    if stage in ("before_load_probe", "before_measurement") and checkpoint:
        layers = checkpoint.get("n_gpu_layers")
        if layers is not None and layers >= FULL_OFFLOAD_LAYERS:
            layers = "all"
        what = "load probe" if stage == "before_load_probe" else "measurement"
        return "before the run %s %s%s" % (checkpoint.get("run"), what,
                                           " (%s GPU layers)" % layers if stage == "before_load_probe" else "")
    return READINESS_STAGES.get(stage, stage)


def _plain_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, int):
        return value if -10**15 <= value <= 10**15 else None  # never converted to float
    return value if math.isfinite(value) and abs(value) <= 1e15 else None


def assess_readiness(state: Dict[str, Any], stage: str, previous: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One checkpoint from a machine-state sample. Only an explicit warning or critical level is `elevated`.

    `not_monitored`: the sample has no pressure field (non-macOS, or a capture without it).
    `unknown`: the field is present but unavailable, unreadable or an unsupported value. Neither is a pass.
    """
    checkpoint: Dict[str, Any] = {"stage": stage}
    if not isinstance(state, dict):
        state = {"memory_pressure_level": None}  # an unreadable sample is unknown, never a pass
    if "memory_pressure_level" not in state:
        checkpoint["pressure"] = "not_monitored"
    else:
        level = state["memory_pressure_level"]
        if type(level) is not int or level not in PRESSURE_LEVELS:
            checkpoint["pressure"] = "unknown"
        elif level == 1:
            checkpoint["pressure"] = "normal"
        else:
            checkpoint["pressure"] = "elevated"
            checkpoint["level"] = PRESSURE_LEVELS[level]
    for key in ("memory_free_percent", "swap_used_mib"):
        checkpoint[key] = _plain_number(state.get(key))
    power = state.get("power_source")
    checkpoint["power_source"] = power if isinstance(power, str) and power in ("ac", "battery") else None
    if previous is not None:
        for key, out in (("memory_free_percent", "free_percent_change"), ("swap_used_mib", "swap_used_change_mib")):
            now, before = checkpoint[key], previous.get(key)
            checkpoint[out] = round(now - before, 1) if now is not None and before is not None else None
    return checkpoint


_STATE_NUMBERS = ("load_average_1m", "memory_free_percent", "swap_used_mib")


def _state_snapshot(raw: Any) -> Dict[str, Any]:
    """The recorded machine_state: legacy keys and values kept, known numbers bounded, never fatal to render."""
    if not isinstance(raw, dict):
        return {}
    snapshot = dict(raw)
    for key in _STATE_NUMBERS:
        if key in snapshot:
            snapshot[key] = _plain_number(snapshot[key])
    if "memory_pressure_level" in snapshot:
        level = snapshot["memory_pressure_level"]
        snapshot["memory_pressure_level"] = level if type(level) is int and 0 <= level <= 999 else None
    return snapshot


def readiness_deferral(checkpoint: Dict[str, Any], runs_completed: int) -> str:
    message = ("Bench deferred %s: macOS reports %s memory pressure. Nothing %s." % (
        _stage_phrase(checkpoint["stage"], checkpoint), checkpoint["level"],
        "more was launched. No result was recorded" if runs_completed == 0
        else "more was launched, and the %s completed run%s not reported" % (
            runs_completed, " was" if runs_completed == 1 else "s were")))
    return message


# --------------------------------------------------------------------------
# Orchestration


def _failure_class(result: ChildResult, log: Dict[str, Any]) -> str:
    if result.timed_out:
        return "timeout"
    if log.get("alloc_failure"):
        return "allocation_failure"
    return "runtime_failure"


def _valid_layers(value: Any) -> bool:
    """A usable runtime report: N of M layers with 0 <= N <= M and M > 0."""
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
        and value[1] > 0
        and 0 <= value[0] <= value[1]
    )


def _layers_text(value: Any) -> str:
    if not value:
        return "not reported"
    text = "/".join(str(v) for v in value)
    return text if _valid_layers(value) else "%s (invalid)" % text


def _offload_label(log: Dict[str, Any]) -> str:
    """Placement as reported by the runtime; never inferred from the requested layer count.

    An impossible count (more layers offloaded than exist, or zero layers in total) is
    ``invalid_report`` and is treated as unconfirmed placement, never as full offload.
    """
    if len(log.get("offload_reports", [])) > 1:
        return "mixed"
    layers = log.get("layers_offloaded")
    if not layers:
        return OFFLOAD_NOT_REPORTED
    if not _valid_layers(layers):
        return OFFLOAD_INVALID_REPORT
    if layers[0] == 0:
        return OFFLOAD_CPU_ONLY
    return "full" if layers[0] == layers[1] else "partial"


_PATHLIKE = re.compile(r"(?:[A-Za-z]:)?(?:~|\.{1,2})?[\\/][^\s'\"]+")
_HINT = re.compile(r"error|unknown|invalid|unrecognized|usage|failed", re.IGNORECASE)


def _stderr_hint(text: str, limit: int = 160) -> Optional[str]:
    """Last error-looking stderr line with path-like tokens removed, for a short diagnostic."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    matched = [line for line in lines if _HINT.search(line)]
    if not matched:
        return None
    line = _PATHLIKE.sub("<path>", matched[-1])
    return line[:limit]


class _Bench:
    def __init__(self, options: BenchOptions, binary: str, metadata: Dict[str, Any], depths: List[int],
                 context: int, runner: Callable[..., ChildResult], progress: Callable[[str], None],
                 gate: Optional[Callable[..., None]] = None):
        self.options = options
        # Called immediately before each model-bearing child. It may raise BenchDeferred; it never cancels a child.
        self.gate = gate or (lambda stage, run, n_gpu_layers: None)
        self.binary = binary
        self.depths = depths
        self.context = context
        self.runner = runner
        self.progress = progress
        self.model = str(Path(options.model_path).expanduser().resolve())
        self.attempts: List[Dict[str, Any]] = []
        self.candidates = gpu_layer_candidates(metadata.get("block_count"), options.max_gpu_layers)

    def _attempt(self, stage: str, n_gpu_layers: int, result: ChildResult, log: Dict[str, Any]) -> str:
        failure = _failure_class(result, log)
        self.attempts.append({"stage": stage, "n_gpu_layers": n_gpu_layers, "returncode": result.returncode,
                              "failure": failure})
        return failure

    def _stop_unless_allocation(self, stage: str, failure: str, result: ChildResult) -> None:
        """Only an allocation failure justifies trying fewer GPU layers."""
        if failure == "allocation_failure":
            return
        if failure == "timeout":
            detail = "it was stopped after %s s (--child-timeout)" % _fmt(self.options.child_timeout_s, 0)
        else:
            hint = _stderr_hint(result.stderr)
            detail = "exit %s%s" % (result.returncode, ("; last error line: %s" % hint) if hint else "")
        raise BenchError(
            "The benchmark tool failed during the %s (%s; %s). This was not a memory allocation failure, so no "
            "other GPU layer setting was tried; check the runtime build and flags." % (stage, failure, detail),
            self.attempts)

    def run_once(self, run_index: int, candidates: Sequence[int]) -> Dict[str, Any]:
        """Probe then measure at the same placement; step down only on allocation failure."""
        prompts, warmups = batched_measure_prompts(self.depths, self.options.repetitions)
        for layers in candidates:
            command = batched_command(self.binary, self.model, self.options, self.context, layers, [PROBE_PROMPT_TOKENS], 1)
            self.gate("before_load_probe", run_index + 1, layers)  # announce only launches that pass the gate
            self.progress("Run %d: load probe with %s GPU layers" % (run_index + 1, "all" if layers >= FULL_OFFLOAD_LAYERS else layers))
            probe = self.runner(command, "probe-r%d-ngl%d" % (run_index + 1, layers))
            probe_log = parse_runtime_log(probe.stderr)
            probe_rows = parse_batched_jsonl(probe.stdout)
            if not (probe.returncode == 0 and not probe.timed_out and len(probe_rows) == 1):
                self._stop_unless_allocation("load probe", self._attempt("probe", layers, probe, probe_log), probe)
                continue
            _validate_row(probe_rows[0], PROBE_PROMPT_TOKENS, 1)
            command = batched_command(self.binary, self.model, self.options, self.context, layers, prompts, self.options.n_gen)
            self.gate("before_measurement", run_index + 1, layers)
            self.progress("Run %d: measuring %s filled tokens" % (run_index + 1, ", ".join("{:,}".format(d) for d in self.depths)))
            result = self.runner(command, "measure-r%d-ngl%d" % (run_index + 1, layers))
            log = parse_runtime_log(result.stderr)
            if result.returncode != 0 or result.timed_out:
                # Retry at fewer layers re-probes too, so load time, memory and
                # throughput always describe one placement.
                self._stop_unless_allocation("measurement", self._attempt("measure", layers, result, log), result)
                continue
            rows = parse_batched_jsonl(result.stdout)
            measurements = measurements_from_batched(rows, self.depths, self.options.repetitions, self.options.n_gen, warmups)
            return {"layers": layers, "probe": probe, "probe_log": probe_log, "measurements": measurements,
                    "result": result, "log": log, "rows": rows}
        if len(candidates) == 1 and run_index > 0:
            raise BenchError("Run %d could not load the GPU placement used by run 1 (%s layers). The repeat was "
                             "stopped rather than mixing placements across runs." % (run_index + 1, candidates[0]),
                             self.attempts)
        raise BenchError("No GPU layer setting could load this model for the speed workload.", self.attempts)


def resolve_runtime(options: BenchOptions) -> Dict[str, Any]:
    try:
        return speed_bench_runtime.resolve_managed_bench_binary(options.runtime_build_id)
    except speed_bench_runtime.PinnedRuntimeError as exc:
        unavailable = RuntimeUnavailable(str(exc))
        unavailable.kind = getattr(exc, "kind", "build_unverified")
        unavailable.guidance = tuple(speed_bench_runtime.recovery_guidance(exc))
        raise unavailable from exc


def plan_depths(options: BenchOptions, metadata: Dict[str, Any]) -> Tuple[List[int], List[Dict[str, Any]]]:
    limit = metadata.get("context_length")
    kept, skipped = [], []
    for depth in sorted(int(d) for d in options.depths):
        if limit and depth + int(options.n_gen) > int(limit):
            skipped.append({"depth_tokens": depth, "reason": "exceeds the model's declared context_length (%s)" % limit})
        else:
            kept.append(depth)
    if not kept:
        raise BenchError("Every requested depth exceeds the model's declared context length (%s tokens)." % limit)
    return kept, skipped


def run_bench(
    options: BenchOptions,
    *,
    progress: Optional[Callable[[str], None]] = None,
    started_monotonic: Optional[float] = None,
    runner_factory: Optional[Callable[[Path], Callable[..., ChildResult]]] = None,
    runtime_resolver: Optional[Callable[[BenchOptions], Dict[str, Any]]] = None,
    hardware_capture: Optional[Callable[[], Dict[str, Any]]] = None,
    state_capture: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the whole bench and return a complete record, or raise."""
    # Defaults are looked up at call time (not bound at definition) so that
    # patching the module-level helpers takes effect.
    runtime_resolver = runtime_resolver or resolve_runtime
    hardware_capture = hardware_capture or capture_hardware
    state_capture = state_capture or capture_machine_state
    progress = progress or (lambda message: None)
    started = started_monotonic if started_monotonic is not None else time.monotonic()
    options.validate()
    model = Path(options.model_path).expanduser()
    if not model.is_file():
        raise BenchError("Select an existing local GGUF file.")
    metadata = read_gguf_bench_metadata(str(model))
    depths, skipped = plan_depths(options, metadata)
    context = allocated_context(depths, options.n_gen, options.context)
    stages: Dict[str, Any] = {}

    stage = time.monotonic()
    runtime = runtime_resolver(options)
    stages["runtime_verification_s"] = round(time.monotonic() - stage, 3)

    def sample() -> Any:
        # An optional diagnostic: a failing or malformed sample is recorded as unknown, never fatal.
        try:
            return state_capture()
        except Exception:  # noqa: BLE001
            return None

    raw_start = sample()
    state_start = _state_snapshot(raw_start)
    readiness: List[Dict[str, Any]] = []

    def check_readiness(stage: str, state: Any, runs_completed: int = 0, **where: Any) -> None:
        checkpoint = assess_readiness(state, stage, readiness[-1] if readiness else None)
        checkpoint.update(where)
        readiness.append(checkpoint)
        if checkpoint["pressure"] == "elevated":
            raise BenchDeferred(readiness_deferral(checkpoint, runs_completed), stage, readiness)

    check_readiness("before_hashing", raw_start)
    fingerprint = _file_fingerprint(str(model))
    stage = time.monotonic()
    progress("Hashing the model file (sha256)")
    file_sha256, size = sha256_file(str(model), progress)
    stages["hash_s"] = round(time.monotonic() - stage, 3)
    # A fresh observation after the heavy read and before any child: hashing can itself change memory state.
    check_readiness("before_model_load", sample())

    runs: List[Dict[str, Any]] = []
    hardware = hardware_capture()
    with tempfile.TemporaryDirectory(prefix="infergrade-bench-") as scratch:
        os.chmod(scratch, 0o700)
        runner = (runner_factory or (lambda path: ChildRunner(path, options.child_timeout_s)))(Path(scratch))
        stage = time.monotonic()
        version = runner([runtime["binary_path"], "--version"], "version", measure_memory=False)
        stages["version_s"] = round(time.monotonic() - stage, 3)
        runtime_version = _checked_version(version, runtime["identity"].get("build"))
        nonprimary = _is_nonprimary(runtime)
        if nonprimary:
            _require_confirmed_version(runtime_version, runtime["identity"].get("build"))
        def gate(stage: str, run: int, n_gpu_layers: int) -> None:
            check_readiness(stage, sample(), runs_completed=len(runs), run=run, n_gpu_layers=n_gpu_layers)

        bench = _Bench(options, runtime["binary_path"], metadata, depths, context, runner, progress, gate)
        for run_index in range(options.repeat):
            # Later runs are pinned to run 1's placement so run-to-run spread compares like with like.
            candidates = bench.candidates if run_index == 0 else [runs[0]["n_gpu_layers"]]
            outcome = bench.run_once(run_index, candidates)
            conflict = outcome["log"].get("conflicting_setting")
            if nonprimary and conflict:
                raise BenchError("The measurement log reports conflicting values for %s. No result was reported."
                                 % conflict)
            runs.append(_run_summary(run_index, outcome["layers"], outcome["probe"], outcome["probe_log"],
                                     outcome["measurements"], outcome["result"], outcome["log"], outcome["rows"]))
    if _file_fingerprint(str(model)) != fingerprint:
        raise BenchError("The model file changed during the bench; no result was reported.")
    if not hardware.get("gpu"):
        hardware["gpu"] = runs[0]["device"]
    return _build_record(options, metadata, file_sha256, size, model.name, runtime, runtime_version, hardware,
                         depths, skipped, context, runs, bench.attempts, stages, state_start, _state_snapshot(sample()), started,
                         readiness=readiness)


def _run_summary(run_index: int, layers: int, probe: ChildResult, probe_log: Dict[str, Any],
                 measurements: List[Dict[str, Any]], result: ChildResult, log: Dict[str, Any],
                 rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    children = [probe, result]
    rss = [c.time_metrics.get("max_rss_bytes") for c in children if c.time_metrics.get("max_rss_bytes")]
    footprint = [c.time_metrics.get("peak_footprint_bytes") for c in children if c.time_metrics.get("peak_footprint_bytes")]
    load_ms = probe_log.get("load_time_ms") or []
    warmup = rows[0]
    first = rows[1]  # First measured row, after the discarded warmup.
    return {
        "run_index": run_index + 1,
        "n_gpu_layers": layers,
        "offload": _offload_label(log),
        "layers_offloaded": log.get("layers_offloaded"),
        "probe_layers_offloaded": probe_log.get("layers_offloaded"),
        "offload_reports": log["offload_reports"],
        "probe_offload_reports": probe_log["offload_reports"],
        "load_probe_s": round(probe.wall_s, 3),
        "load_internal_s": round(load_ms[-1] / 1000.0, 3) if load_ms else None,
        "measure_s": round(result.wall_s, 3),
        "warmup_tool_s": round(float(warmup.get("t", warmup["t_pp"] + warmup["t_tg"])), 4),
        "measurements": measurements,
        "peak_rss_bytes": max(rss) if rss else None,
        "peak_footprint_bytes": max(footprint) if footprint else None,
        "memory_method": result.time_metrics.get("method") or "unavailable",
        "runtime_buffers_mib": {
            "model": log.get("model_buffers_mib") or {},
            "kv_cache": log.get("kv_cache_mib"),
            "kv_cache_cells": log.get("kv_cache_cells"),
            "compute": log.get("compute_buffers_mib") or {},
        },
        "n_ctx_observed": sorted(set(log.get("n_ctx_observed") or [])),
        "reported": {
            "n_batch": first.get("n_batch"),
            "n_ubatch": first.get("n_ubatch"),
            "n_gpu_layers": first.get("n_gpu_layers"),
            "n_threads": first.get("n_threads"),
            "n_threads_batch": first.get("n_threads_batch"),
            "flash_attn": first.get("flash_attn"),
            "flash_attn_resolved": log.get("flash_attn_resolved"),
            "kv_cache_types": log.get("kv_cache_types"),
            "is_pp_shared": first.get("is_pp_shared"),
            "parallel_sequences": first.get("pl"),
        },
        "device": log.get("device") or probe_log.get("device"),
    }


def _placement_state(runs: List[Dict[str, Any]]) -> str:
    """Classify placement from the runtime's own reports, never from the requested layer count.

    ``conflicting`` when any two reports differ (probe vs measurement, or across runs) or the
    requested layers differ across runs; otherwise ``not_reported`` when any probe or measurement
    lacks a valid report (even if every run lacks one; an impossible count such as 24/23 or
    0/0 counts as missing); otherwise ``confirmed_consistent``.
    """
    reports = []
    missing = False
    for run in runs:
        if len(run.get("offload_reports", [])) > 1 or len(run.get("probe_offload_reports", [])) > 1:
            return PLACEMENT_CONFLICTING
        for key in ("probe_layers_offloaded", "layers_offloaded"):
            value = run.get(key)
            if _valid_layers(value):
                reports.append(tuple(value))
            else:
                missing = True
    if len(set(reports)) > 1 or len({run["n_gpu_layers"] for run in runs}) > 1:
        return PLACEMENT_CONFLICTING
    if missing:
        return PLACEMENT_NOT_REPORTED
    return PLACEMENT_CONFIRMED


def _placement_consistent(runs: List[Dict[str, Any]]) -> bool:
    """True only when every run, and the probe and measurement inside each run, report one placement."""
    return _placement_state(runs) == PLACEMENT_CONFIRMED


def _withheld_reason(comparable: bool, placement_ok: bool, placement_state: Optional[str] = None) -> Optional[str]:
    if not comparable:
        return "context not confirmed"
    if not placement_ok:
        if placement_state == PLACEMENT_NOT_REPORTED:
            return "placement not reported by the runtime"
        return "placement differed between runs"
    return None


def _aggregate(depths: List[int], runs: List[Dict[str, Any]], comparable: bool,
               placement_ok: bool = True,
               placement_state: Optional[str] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    keep = ("depth_tokens", "pp_tokens_per_s", "pp_stddev", "tg_tokens_per_s", "tg_stddev", "prompt_processing_s",
            "generation_s", "tool_seconds", "approx_ttft_s_derived", "n_samples", "samples")
    if len(runs) == 1:
        return [dict({k: m[k] for k in keep}, stddev_basis="within_run_repetitions",
                     central_basis="mean_of_within_run_repetitions") for m in runs[0]["measurements"]], []
    aggregated, spreads = [], []
    for depth in depths:
        per_run = [next(m for m in run["measurements"] if m["depth_tokens"] == depth) for run in runs]
        pp = [m["pp_tokens_per_s"] for m in per_run]
        tg = [m["tg_tokens_per_s"] for m in per_run]
        tg_spread = spread(tg)
        aggregated.append({
            "depth_tokens": depth,
            "pp_tokens_per_s": statistics.median(pp),
            "pp_stddev": statistics.stdev(pp),
            "tg_tokens_per_s": statistics.median(tg),
            "tg_stddev": statistics.stdev(tg),
            "prompt_processing_s": statistics.median(m["prompt_processing_s"] for m in per_run),
            "generation_s": statistics.median(m["generation_s"] for m in per_run),
            "tool_seconds": round(sum(m["tool_seconds"] for m in per_run), 4),
            "approx_ttft_s_derived": statistics.median(m["approx_ttft_s_derived"] for m in per_run),
            "n_samples": len(runs),
            "stddev_basis": "across_runs_of_run_means",
            "central_basis": "median_of_run_means",
            "pp_run_means_min": min(pp),
            "pp_run_means_max": max(pp),
            "tg_run_means_min": min(tg),
            "tg_run_means_max": max(tg),
        })
        spreads.append({
            "depth_tokens": depth,
            "statistic": "(max - min) / median of per-run means",
            "tg_tokens_per_s_per_run": [round(v, 4) for v in tg],
            "tg_spread": tg_spread,
            "pp_tokens_per_s_per_run": [round(v, 4) for v in pp],
            "pp_spread": spread(pp),
            "proposed_threshold": PROPOSED_REPEATABILITY_THRESHOLD,
            # Withheld unless the runtime confirmed the allocated context and
            # reported one GPU placement for every probe and measurement.
            "tg_within_proposed_threshold": (tg_spread <= PROPOSED_REPEATABILITY_THRESHOLD)
            if (comparable and placement_ok and tg_spread is not None) else None,
            "withheld_reason": (_withheld_reason(comparable, placement_ok, placement_state)
                                if tg_spread is not None else None),
        })
    return aggregated, spreads


def _settings_mismatches(requested: Dict[str, Any], reported: Dict[str, Any], context: Dict[str, Any]) -> List[Dict[str, Any]]:
    pairs = [
        ("n_batch", requested["n_batch"], reported.get("n_batch")),
        ("n_ubatch", requested["n_ubatch"], reported.get("n_ubatch")),
        ("n_gpu_layers", requested["n_gpu_layers"], reported.get("n_gpu_layers")),
        ("allocated_context", requested["allocated_context"], context.get("allocated_context")),
    ]
    if requested.get("n_threads") is not None:
        pairs.append(("n_threads", requested["n_threads"], reported.get("n_threads")))
    types = reported.get("kv_cache_types")
    if types:
        pairs.append(("cache_types", [requested["cache_type_k"], requested["cache_type_v"]], types))
    return [{"setting": name, "requested": want, "reported": got} for name, want, got in pairs
            if got is not None and got != want]


def catalog_expiry_warning(identity: Dict[str, Any]) -> Optional[str]:
    """One disclosure line when the staged catalog is expired or its expiry is unknown; else None."""
    catalog = identity.get("catalog") if isinstance(identity.get("catalog"), dict) else {}
    expiry = catalog.get("expiry") if isinstance(catalog.get("expiry"), dict) else {}
    if expiry.get("state") == "expired":
        return ("The local catalog expired on %s according to this machine's clock. "
                "Bench verified the installed package. New installs need a renewed catalog."
                % (expiry.get("earliest_expires_utc") or "an earlier date"))
    if expiry.get("state") == "unknown":
        return ("Bench verified the installed package but could not establish the local catalog's expiry. "
                "The native installer checks expiry before a new installation.")
    return None


def _build_record(options, metadata, file_sha256, size, filename, runtime, runtime_version, hardware, depths,
                  skipped, context, runs, attempts, stages, state_start, state_end, started,
                  readiness=None) -> Dict[str, Any]:
    for run in runs[1:]:
        for name, value in run["reported"].items():
            if value != runs[0]["reported"][name]:
                raise BenchError("The runtime changed %s between repeated runs." % name)
    context_check = assess_context(context, depths, runs)
    comparable = context_check["state"] == CONTEXT_CONFIRMED_EQUAL
    placement_state = _placement_state(runs)
    placement_ok = placement_state == PLACEMENT_CONFIRMED
    measurements, spreads = _aggregate(depths, runs, comparable, placement_ok, placement_state)
    first = runs[0]
    rss = [r["peak_rss_bytes"] for r in runs if r["peak_rss_bytes"]]
    footprint = [r["peak_footprint_bytes"] for r in runs if r["peak_footprint_bytes"]]
    offloads = {r["offload"] for r in runs}
    method = first.get("memory_method") or "unavailable"
    requested = {
        "allocated_context": context,
        "n_gpu_layers": first["n_gpu_layers"],
        "cache_type_k": options.cache_type_k,
        "cache_type_v": options.cache_type_v,
        "flash_attn": options.flash_attn,
        "n_batch": options.n_batch,
        "n_ubatch": options.n_ubatch,
        "n_threads": options.n_threads,
        "n_prompt": list(depths),
        "n_gen": options.n_gen,
        "repetitions": options.repetitions,
        "warmup_entries": 1,
        "concurrency": 1,
    }
    reported = dict(first["reported"], allocated_context=context_check["allocated_context"],
                    layers_offloaded=first["layers_offloaded"])
    nonprimary = _is_nonprimary(runtime)
    if nonprimary:
        _refuse_nonprimary_conflicts(requested, reported, context_check)
    notes = [
        "Experimental record outside the Runner contract. Local only: nothing was uploaded and no Hub was contacted.",
        WORKLOAD["not_a_deployment_profile"],
        LOAD_BASIS,
        MEMORY_SCOPE,
        "One machine and one runtime build. Do not generalize these numbers to other devices or builds.",
        CONTEXT_COMPARABILITY,
    ]
    if method != "unavailable":
        notes.append(MEMORY_LIMITATION)
    if context_check["state"] != CONTEXT_CONFIRMED_EQUAL:
        notes.append("%s Each depth is reported alone with the context the runtime reported; depths are not "
                     "comparable with each other." % context_check["reason"])
    elif context_check["matches_request"] is False:
        notes.append("The runtime allocated %s tokens of context; %s were requested." % (
            context_check["allocated_context"], context))
    warnings: List[str] = []
    if runtime_version["matches_release"] is None:
        warnings.append("Could not compare the bench tool version with the managed package release.")
    expiry_warning = catalog_expiry_warning(runtime["identity"])
    if expiry_warning:
        warnings.append(expiry_warning)
    if placement_state == PLACEMENT_CONFLICTING:
        warnings.append(PLACEMENT_CONFLICT_WARNING)
        for run in runs:
            for key, stage in (("probe_offload_reports", "load probe"), ("offload_reports", "measurement")):
                if len(run[key]) > 1:
                    warnings.append("Run %d %s reported conflicting layer counts (%s)." % (
                        run["run_index"], stage, ", ".join(map(_layers_text, run[key]))))
    elif placement_state == PLACEMENT_NOT_REPORTED:
        warnings.append(PLACEMENT_UNCONFIRMED_WARNING)
    # Set-level offload statements only when one confirmed placement describes every figure.
    uniform = next(iter(offloads)) if placement_ok and len(offloads) == 1 else None
    if uniform == OFFLOAD_CPU_ONLY and first["n_gpu_layers"] > 0:
        warnings.append(CPU_ONLY_REQUESTED_GPU_WARNING)
    if uniform == "partial":
        notes.append("Partial GPU offload: some layers ran on the CPU. These numbers do not describe full offload.")
    if uniform == OFFLOAD_CPU_ONLY:
        notes.append("The runtime offloaded no layers to the GPU: these numbers describe CPU inference.")
    if not placement_ok:
        notes.append("Measured GPU offload by run: %s. No single placement describes these figures." % "; ".join(
            "run %d %s (probe %s)" % (r["run_index"], _layers_text(r["layers_offloaded"]),
                                      _layers_text(r["probe_layers_offloaded"])) for r in runs))
    invalid = sorted({_layers_text(v) for r in runs for v in (r["layers_offloaded"], r["probe_layers_offloaded"])
                      if v and not _valid_layers(v)})
    if invalid:
        notes.append("The runtime reported an impossible offloaded-layer count (%s); placement is treated as "
                     "unconfirmed, never as full offload." % ", ".join(invalid))
    if OFFLOAD_NOT_REPORTED in offloads:
        notes.append("The runtime did not report how many layers it offloaded to the GPU, so GPU offload is "
                     "unconfirmed; the requested layer count is not evidence of placement.")
    if placement_state == PLACEMENT_CONFLICTING:
        notes.append("Placement differed between runs (or between a run's load probe and its measurement); "
                     "run-to-run spread is not comparable and the repeatability verdict is withheld.")
    elif placement_state == PLACEMENT_NOT_REPORTED:
        notes.append("Placement was not reported for every load probe and measurement; the repeatability verdict "
                     "is withheld and the result is not comparable with confirmed-placement runs.")
    if not runtime["identity"].get("pinned"):
        notes.append("The runtime is not the active catalog pin (%s)." % runtime["identity"].get("selection_basis"))
    if runtime["identity"].get("differs_from_selected_runtime"):
        notes.append("The measured runtime build differs from the runtime currently selected for benchmark jobs.")
    identity = dict(runtime["identity"], version_reported=runtime_version)
    scope = _nonprimary_scope(identity) if nonprimary else None
    if scope:
        warnings.insert(0, scope["statement"])
    record = {
        "record_type": RECORD_TYPE,
        "experimental": True,
        "measured_at": utcnow_iso(),
        "status": "partial" if (skipped or "partial" in offloads) else "complete",
        "warnings": warnings,
        "workload": dict(WORKLOAD),
        "file": {"sha256": file_sha256, "size_bytes": int(size), "filename": filename, "gguf": metadata},
        "hardware": hardware,
        "runtime": identity,
        "context": context_check,
        "settings": {
            "requested": requested,
            "reported": reported,
            "mismatches": _settings_mismatches(requested, reported, context_check),
            "offload": (uniform if uniform is not None
                        else "mixed" if placement_state == PLACEMENT_CONFLICTING
                        else OFFLOAD_NOT_REPORTED),
            # True: one reported placement; False: reports conflict; None: not reported.
            "placement_consistent_across_runs": (True if placement_ok
                                                 else None if placement_state == PLACEMENT_NOT_REPORTED else False),
            "placement": {
                "state": placement_state,
                "basis": "runtime-reported offloaded layers for every load probe and measurement",
                "comparable_with_confirmed_placement": placement_ok,
                "repeatability_verdict_withheld": not placement_ok,
                "invalid_reports": invalid,
            },
            "placement_by_run": [{"run_index": r["run_index"], "n_gpu_layers": r["n_gpu_layers"],
                                  "layers_offloaded": r["layers_offloaded"],
                                  "probe_layers_offloaded": r["probe_layers_offloaded"]} for r in runs],
            "offload_attempts": attempts,
            "prompt_tokens": "synthetic token ids generated by the runtime; no text",
        },
        "measurements": measurements,
        "derived_fields": {"approx_ttft_s_derived": TTFT_BASIS},
        "skipped_depths": skipped,
        "load": {"probe_s": first["load_probe_s"], "runtime_reported_s": first["load_internal_s"], "basis": LOAD_BASIS},
        "wall_clock_s": round(time.monotonic() - started, 3),
        "stage_seconds": dict(stages, runs=[{
            "run_index": r["run_index"],
            "load_probe_s": r["load_probe_s"],
            "measure_s": r["measure_s"],
            "warmup_tool_s": r["warmup_tool_s"],
            "depths_tool_s": [{"depth_tokens": m["depth_tokens"], "tool_s": m["tool_seconds"]} for m in r["measurements"]],
        } for r in runs]),
        "memory": {
            "method": method,
            "peak_rss_bytes": max(rss) if rss else None,
            "peak_footprint_bytes": max(footprint) if footprint else None,
            "limitation": MEMORY_LIMITATION if method != "unavailable" else "No memory measurement tool was available.",
            "scope": MEMORY_SCOPE,
            "runtime_buffers_mib": first["runtime_buffers_mib"],
            "runtime_buffers_note": "Reported by llama.cpp; listed separately and never added to the process figures.",
        },
        "machine_state": {"start": state_start, "end": state_end},
        **({"readiness": {"policy": READINESS_POLICY, "checkpoints": readiness,
                          "monitors": list(READINESS_MONITORS), "not_monitored": list(READINESS_NOT_MONITORED),
                          "note": "No elevated pressure at a checkpoint is not a guarantee that a run fits."}}
           if readiness is not None else {}),
        "repeat": {
            "runs": len(runs),
            "per_run": [{k: v for k, v in r.items() if k not in ("memory_method", "reported")} for r in runs],
            "spread": spreads,
        },
        "network": {
            "hub_contacted": False,
            "uploads": 0,
            "child_offline_flag": True,
            "child_env_scrubbed": "LLAMA_ARG_*, HF_*, HUGGING_FACE_*, InferGrade token/Hub/API variables removed",
        },
        "notes": notes,
    }
    if scope:
        record["scope"] = scope
    return record


# --------------------------------------------------------------------------
# Presentation


def _fmt(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return "{:,.{d}f}".format(float(value), d=digits)


def _mib(value: Optional[float]) -> str:
    return "%s MiB" % _fmt(value / float(MIB), 0) if value else "n/a"


def _depth_list(depths: Sequence[int]) -> str:
    items = ["{:,}".format(int(d)) for d in depths]
    return items[0] if len(items) == 1 else "%s and %s" % (", ".join(items[:-1]), items[-1])


SUMMARY_WIDTH = 80
LABEL_WIDTH = 14


def _plural(count: int, word: str) -> str:
    return "%d %s%s" % (count, word, "" if count == 1 else "s")


def _measured_line(record: Dict[str, Any]) -> str:
    """What was measured, in plain words, with the tested prompt lengths and the generated tokens per iteration."""
    requested = record["settings"]["requested"]
    runs = (record.get("repeat") or {}).get("runs") or 1
    reps = requested.get("repetitions") or 1
    depths = requested["n_prompt"]
    prompt = ("A prompt of %s runtime-generated token ids" % _depth_list(depths) if len(depths) == 1
              else "Prompts of %s runtime-generated token ids" % _depth_list(depths))
    repeat = ("%s per length in one process." % _plural(reps, "repetition") if runs == 1
              else "%s per length in each of %d separate runs." % (_plural(reps, "repetition"), runs))
    return ("Measured      One synthetic sequence on this machine with %s, not a Runner deployment profile. "
            "%s, then %s per iteration. %s" % (WORKLOAD["tool"], prompt, _plural(requested["n_gen"], "generated token"),
                                               repeat))


NOT_MEASURED_LINE = (
    "Not measured  A chat turn through a server or chat template, contexts longer than tested, several requests at "
    "once, answer quality or memory fit beside other work. No verdict on whether this file suits your use.")


def _rate_limits(record: Dict[str, Any]) -> List[str]:
    """Reasons the rates must be read as details only, flagged before any figure."""
    settings, context = record["settings"], record["context"]
    limits = []
    if context.get("state") != CONTEXT_CONFIRMED_EQUAL:
        limits.append("Allocated context was not confirmed equal across the tested depths, so depths are not comparable.")
    placement = settings.get("placement_consistent_across_runs")
    if placement is False:
        limits.append("GPU placement differed between runs or between a probe and its measurement.")
    elif placement is None:
        limits.append("GPU placement was not confirmed by the runtime for every load probe and measurement.")
    if settings.get("offload") == "partial":
        limits.append("Partial GPU offload: some layers ran on the CPU.")
    if record.get("skipped_depths"):
        limits.append("Some requested depths were skipped (listed with the rates).")
    if settings.get("mismatches"):
        limits.append("The runtime reported settings different from the request (listed under Context).")
    want = (settings.get("requested") or {}).get("flash_attn")
    got = (settings.get("reported") or {}).get("flash_attn_resolved")
    if (want, got) in (("off", "enabled"), ("on", "disabled")):
        limits.append("Flash attention was requested %s but the runtime reported it %s." % (want, got))
    if record.get("status") != "complete" and not (settings.get("offload") == "partial" or record.get("skipped_depths")):
        limits.append("The record is partial. See notes in --json.")
    return limits


def _settings_lines(requested: Dict[str, Any], reported: Dict[str, Any]) -> List[str]:
    """Settings the runtime reported, kept apart from requested settings it did not report."""
    shown, missing = [], []
    for key, label in (("n_batch", "batch"), ("n_ubatch", "microbatch")):
        if reported.get(key):
            shown.append("%s %s" % (label, reported[key]))
        else:
            missing.append("%s (requested %s)" % (label, requested[key]))
    if reported.get("n_threads"):
        shown.append("threads %s" % reported["n_threads"])
    else:
        missing.append("threads (requested %s)" % (requested["n_threads"] or "default"))
    if reported.get("kv_cache_types"):
        shown.append("K/V %s" % "/".join(reported["kv_cache_types"]))
    else:
        missing.append("K/V cache types (requested %s/%s)" % (requested["cache_type_k"], requested["cache_type_v"]))
    if reported.get("flash_attn_resolved"):
        shown.append("flash attention %s (requested %s)" % (reported["flash_attn_resolved"], requested["flash_attn"]))
    else:
        missing.append("flash attention (requested %s)" % requested["flash_attn"])
    lines = ["Settings      One request at a time. Reported by the runtime: %s." % (", ".join(shown) or "none")]
    if missing:
        lines.append("              Not reported by the runtime, so unconfirmed: %s." % ", ".join(missing))
    return lines


def _wrap(lines: List[str], width: Optional[int]) -> List[str]:
    """Wrap each logical line at width with a hanging indent under its label (or its leading spaces)."""
    if not width:
        return lines
    out = []
    for line in lines:
        if len(line) <= width:
            out.append(line)
            continue
        body = line.lstrip(" ")
        lead = len(line) - len(body)
        if not lead and len(line) > LABEL_WIDTH and line[LABEL_WIDTH - 2:LABEL_WIDTH] == "  " and line[LABEL_WIDTH] != " ":
            prefix, indent, body = line[:LABEL_WIDTH], " " * LABEL_WIDTH, line[LABEL_WIDTH:]
        else:
            prefix = indent = " " * lead
        out += textwrap.wrap(body, width, initial_indent=prefix, subsequent_indent=indent,
                             break_long_words=False, break_on_hyphens=False) or [line]
    return out


def _spread_lines(record: Dict[str, Any], within: bool) -> List[str]:
    """Per-depth spread, labelled with its basis and sample size. Reported only, with no reliability verdict."""
    reps = record["settings"]["requested"]["repetitions"]
    if within and reps == 1:
        return ["Spread        Sample standard deviation is unavailable: one measurement per depth."]
    basis = ("the sample standard deviation of %d repetitions in one process" % reps if within else
             "the sample standard deviation of those per-run means (%d separate runs)" % record["repeat"]["runs"])
    lines = []
    for item in record["measurements"]:
        depth = "{:,}".format(item["depth_tokens"])
        if item.get("pp_stddev") is None or item.get("tg_stddev") is None:
            text = "%s filled: sample standard deviation unavailable." % depth
        else:
            text = "%s filled: prompt +/- %s, generation +/- %s tok/s, %s." % (
                depth, _fmt(item["pp_stddev"]), _fmt(item["tg_stddev"]), basis)
        lines.append(("Spread        " if not lines else "              ") + text)
        if item.get("central_basis") == "median_of_run_means":
            lines.append("              %s filled per-run means: prompt min %s / max %s tok/s, generation min %s / max "
                         "%s tok/s." % (depth, _fmt(item["pp_run_means_min"]), _fmt(item["pp_run_means_max"]),
                                        _fmt(item["tg_run_means_min"]), _fmt(item["tg_run_means_max"])))
    return lines


def _readiness_line(readiness: Optional[Dict[str, Any]]) -> Optional[str]:
    checkpoints = (readiness or {}).get("checkpoints") or []
    if not checkpoints:
        return None  # legacy record
    states = {c.get("pressure") for c in checkpoints}
    launches = sum(c.get("stage") in ("before_load_probe", "before_measurement") for c in checkpoints)
    where = ", ".join(READINESS_STAGES[c["stage"]] for c in checkpoints if c.get("stage") in READINESS_STAGES)
    if launches:
        where += " and before each of %d model launch%s" % (launches, "" if launches == 1 else "es")
    if states == {"normal"}:
        verdict = "macOS memory pressure normal at %s" % _plural(len(checkpoints), "check")
    elif states == {"not_monitored"}:
        return "Readiness     memory pressure not monitored on this platform."
    else:
        unknown = sum(c.get("pressure") != "normal" for c in checkpoints)
        verdict = "memory pressure unknown at %d of %s" % (unknown, _plural(len(checkpoints), "check"))
    return "Readiness     %s (%s). Not monitored while the model runs; not a guarantee." % (verdict, where)


def render_summary(record: Dict[str, Any], width: Optional[int] = None) -> str:
    """Plain-text summary. width=None gives one logical line per item. The CLI wraps at SUMMARY_WIDTH."""
    file_info = record["file"]
    runtime = record["runtime"]
    settings = record["settings"]
    requested = settings["requested"]
    reported = settings["reported"]
    context = record["context"]
    hardware = record["hardware"]
    memory = record["memory"]
    gguf = file_info.get("gguf") or {}
    version = runtime.get("version_reported") or {}
    lines = ["InferGrade bench (EXPERIMENTAL) - local only, nothing uploaded"]
    lines += ["WARNING       %s" % warning for warning in record.get("warnings") or []]
    if runtime.get("differs_from_selected_runtime"):
        lines.append("NOTE          This build differs from the runtime selected for your benchmark jobs (%s)." % (
            runtime.get("selected_runtime_id") or "unknown"))
    limits = _rate_limits(record)
    lines += ["LIMIT         %s" % item for item in limits]
    lines += [
        _measured_line(record), NOT_MEASURED_LINE,
        "Your file     %s, sha256 %s" % (file_info["filename"], file_info["sha256"][:16]),
        # The type is what the file's header says of itself. Published files exist whose header names another type
        # than their weights have, so it is shown as the header's word and not as a finding.
        "              %s, type in its header: %s, %s bytes" % (
            gguf.get("architecture") or "unknown architecture", gguf.get("file_type_label") or "unknown",
            "{:,}".format(file_info["size_bytes"])),
    ]

    rates = [
        ("Details       Rates measured under the LIMIT lines above. Read them as details, not as this file's speed."
         if limits else "Results       One synthetic sequence on this machine. Not a chat reply time."),
        "  %-14s %-18s %-18s %s" % ("filled tokens", "prompt tok/s", "generation tok/s", "prompt time (s)"),
    ]
    for item in record["measurements"]:
        rates.append("  %-14s %-18s %-18s %s" % (
            "{:,}".format(item["depth_tokens"]), _fmt(item["pp_tokens_per_s"]), _fmt(item["tg_tokens_per_s"]),
            _fmt(item["prompt_processing_s"], 2)))
    for item in record.get("skipped_depths") or []:
        rates.append("  %-14s skipped: %s" % ("{:,}".format(item["depth_tokens"]), item["reason"]))
    basis = record["measurements"][0].get("stddev_basis") if record["measurements"] else None
    within = basis == "within_run_repetitions"
    if within:
        rates.append("  One measurement per depth." if requested["repetitions"] == 1 else
                     "  Rates show the mean of %d repetitions in one process." % requested["repetitions"])
    else:
        rates.append("  Rates show the median of the per-run means across %d runs." % record["repeat"]["runs"])
    if context.get("comparable_across_depths") is False:
        rates.append("  Depths are NOT comparable with each other: allocated context was not confirmed equal.")
    rates.append("  Prompt time is prompt processing only. It excludes generation and is not the time to first "
                 "visible text.")
    if not limits:
        lines += [""] + rates

    setup = [
        "",
        "Device        %s, %s, %s" % (
            hardware.get("chip") or "unknown chip",
            ("%d GiB" % round(hardware["memory_bytes"] / float(GIB))) if hardware.get("memory_bytes") else "unknown memory",
            hardware.get("os") or "unknown OS"),
        "Runtime       llama.cpp %s (reported build %s), %s, build id %s" % (
            runtime.get("build") or "unknown build",
            version["build_number"] if version.get("build_number") is not None else "unknown",
            "pinned by the active catalog" if runtime.get("pinned")
            else NONPRIMARY_LABELS.get(runtime.get("selection_basis"), runtime.get("selection_basis")),
            (runtime.get("runtime_build_id") or "none")[:12] + (" (full id in the warning above)" if record.get("scope") else "")),
    ]
    setup += _settings_lines(requested, reported)
    if context["state"] == CONTEXT_CONFIRMED_EQUAL:
        setup.append("Context       %s tokens allocated, confirmed by the runtime%s. Room for %s." % (
            "{:,}".format(context["allocated_context"]),
            " for every depth" if len(requested["n_prompt"]) > 1 else "", _plural(requested["n_gen"], "output token")))
    else:
        setup.append("Context       NOT CONFIRMED EQUAL: %s Requested %s. Reported %s." % (
            context["reason"], "{:,}".format(context["requested"]),
            ", ".join("%s filled: %s" % ("{:,}".format(d["depth_tokens"]), d["reported"] or "not reported")
                      for d in context["reported_by_depth"])))
    for item in settings.get("mismatches") or []:
        setup.append("              Requested %s %s, runtime reported %s." % (item["setting"], item["requested"], item["reported"]))
    setup.append("GPU offload   %s (%s layers requested%s)" % (
        settings["offload"], "all" if requested["n_gpu_layers"] >= FULL_OFFLOAD_LAYERS else requested["n_gpu_layers"],
        (", %d/%d offloaded" % tuple(reported["layers_offloaded"]))
        if settings.get("placement_consistent_across_runs") is True and _valid_layers(reported.get("layers_offloaded"))
        else ", per-run counts below" if settings.get("placement_consistent_across_runs") is not True else ""))
    if settings.get("placement_consistent_across_runs") is not True:
        per_run = ["run %d %s layers requested, %s offloaded (probe %s)" % (
            p["run_index"], p["n_gpu_layers"], _layers_text(p["layers_offloaded"]), _layers_text(p["probe_layers_offloaded"]))
            for p in settings.get("placement_by_run") or []] or ["no per-run counts"]
        setup.append("Placement     %s: %s" % (
            "differed" if settings.get("placement_consistent_across_runs") is False else "not confirmed", per_run[0]))
        setup += ["              %s" % item for item in per_run[1:]]
        setup.append("              Run-to-run spread is not comparable.")
    lines += setup + [""]
    lines += rates if limits else ["Details"]
    lines += _spread_lines(record, within)
    lines += [
        "Rows          Prompt and generated token counts in every row were checked against the runtime.",
        "Load time     %ss in a separate minimal load process (runtime-reported %ss). The file was likely in the "
        "page cache after hashing. Not controlled." % (
            _fmt(record["load"]["probe_s"], 2), _fmt(record["load"].get("runtime_reported_s"), 2)),
    ]
    if memory["method"] == "unavailable" or not memory.get("peak_rss_bytes"):
        lines.append("Memory        unavailable (no measurement tool). Not estimated from file size.")
    else:
        lines.append("Memory        peak RSS %s%s of the benchmark process (%s). It may exclude GPU buffers on Metal." % (
            _mib(memory["peak_rss_bytes"]),
            (", peak footprint %s" % _mib(memory["peak_footprint_bytes"])) if memory.get("peak_footprint_bytes") else "",
            memory["method"]))
        lines.append("              Applies to this workload at this context only. Memory fit for other tasks or contexts: unknown.")
    buffers = memory.get("runtime_buffers_mib") or {}
    lines.append("Runtime bufs  model %s, KV %s MiB, compute %s. Reported by llama.cpp, separate and not added to the above." % (
        ", ".join("%s %s MiB" % (k, _fmt(v, 0)) for k, v in sorted((buffers.get("model") or {}).items())) or "n/a",
        _fmt(buffers.get("kv_cache"), 1),
        ", ".join("%s %s MiB" % (k, _fmt(v, 0)) for k, v in sorted((buffers.get("compute") or {}).items())) or "n/a"))
    start, end = record["machine_state"]["start"], record["machine_state"]["end"]
    lines.append("Machine       load average %s -> %s (1 min), power %s, memory free %s%%, swap used %s MiB" % (
        start.get("load_average_1m"), end.get("load_average_1m"), start.get("power_source") or "unknown",
        start.get("memory_free_percent") if start.get("memory_free_percent") is not None else "?",
        _fmt(start.get("swap_used_mib"), 0)))
    readiness_line = _readiness_line(record.get("readiness"))
    if readiness_line:
        lines.append(readiness_line)
    stages = record.get("stage_seconds") or {}
    for run in stages.get("runs", []):
        lines.append("%-14sload probe %ss, measure %ss. Tool-reported: warmup %ss, %s." % (
            "Run %d" % run["run_index"], run["load_probe_s"], run["measure_s"], run["warmup_tool_s"],
            ", ".join("%s filled %ss" % ("{:,}".format(d["depth_tokens"]), d["tool_s"]) for d in run["depths_tool_s"])))
    lines.append("Wall clock    %ss for the whole command (runtime check %ss, hash %ss, version %ss)" % (
        _fmt(record["wall_clock_s"], 1), stages.get("runtime_verification_s"), stages.get("hash_s"), stages.get("version_s")))
    for item in (record.get("repeat") or {}).get("spread") or []:
        verdict = item["tg_within_proposed_threshold"]
        lines.append("Run-to-run    %s filled: generation tok/s per run %s, spread (max-min)/median %s. Proposed target <= %d%%: %s." % (
            "{:,}".format(item["depth_tokens"]), item["tg_tokens_per_s_per_run"],
            ("%.1f%%" % (100 * item["tg_spread"])) if item["tg_spread"] is not None else "n/a",
            int(100 * item["proposed_threshold"]),
            ("withheld (%s)" % (item.get("withheld_reason") or "not enough runs")) if verdict is None
            else ("met" if verdict else "not met")))
        lines.append("              prompt tok/s per run %s, spread (max-min)/median %s. Reported only, no verdict." % (
            item.get("pp_tokens_per_s_per_run"),
            ("%.1f%%" % (100 * item["pp_spread"])) if item.get("pp_spread") is not None else "n/a"))
    if record["status"] != "complete":
        lines.append("Status        PARTIAL: partial offload or skipped depths. See notes in --json.")
    return "\n".join(_wrap(lines, width))


# --------------------------------------------------------------------------
# CLI

BENCH_HELP = "[experimental] Measure local speed of one GGUF file with the pinned runtime. Offline; nothing is uploaded."


def add_bench_parser(subparsers, help_text: str = BENCH_HELP) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "bench",
        help=help_text,
        description=(
            "EXPERIMENTAL. Hash a local GGUF file and measure prompt and generation speed with llama-batched-bench "
            "from the catalog-pinned managed llama.cpp build, one request at a time, F16 K/V, at about 1k filled "
            "tokens (optionally 8k). This is a synthetic engine-throughput workload, not a Runner deployment "
            "profile. Never contacts a Hub, never uploads, never downloads."
        ),
    )
    parser.add_argument("model_path", help="Local GGUF file. URLs and Hugging Face references are refused.")
    parser.add_argument("--long", action="store_true", help="Also measure about 8k filled tokens (8192).")
    parser.add_argument("--depths", help="Advanced: comma-separated filled-token depths, overriding --long.")
    parser.add_argument("--n-gen", type=int, default=DEFAULT_N_GEN, help="Generated tokens per measurement (default 128).")
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS, help="Repetitions per depth inside one process (default 3).")
    parser.add_argument("--repeat", type=int, default=1, help="Run the whole bench N times and report run-to-run spread.")
    parser.add_argument("--context", type=int, help="Advanced: requested allocated context (default: deepest fill + output, rounded up to 256).")
    parser.add_argument("--max-gpu-layers", type=int, default=FULL_OFFLOAD_LAYERS, help="Start of the GPU-layer step-down (default 999 = all).")
    parser.add_argument("--threads", type=int, help="CPU threads (default: runtime default, recorded).")
    parser.add_argument("--flash-attn", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--ubatch-size", type=int, default=512)
    parser.add_argument("--runtime-build-id", help="Advanced: an installed, verifiable managed build id instead of the catalog pin.")
    parser.add_argument("--child-timeout", type=float, default=1800.0, help="Seconds before a benchmark child is stopped.")
    parser.add_argument("--json", action="store_true", help="Print the internal experimental record instead of the summary.")
    return parser


def options_from_args(args: Any) -> BenchOptions:
    if args.depths:
        try:
            depths = tuple(int(part) for part in str(args.depths).split(",") if part.strip())
        except ValueError as exc:
            raise BenchError("--depths takes comma-separated token counts.") from exc
    else:
        depths = (DEFAULT_DEPTH, LONG_DEPTH) if args.long else (DEFAULT_DEPTH,)
    return BenchOptions(
        model_path=args.model_path,
        depths=depths,
        n_gen=args.n_gen,
        repetitions=args.repetitions,
        repeat=args.repeat,
        context=args.context,
        n_batch=args.batch_size,
        n_ubatch=args.ubatch_size,
        n_threads=args.threads,
        flash_attn=args.flash_attn,
        max_gpu_layers=args.max_gpu_layers,
        runtime_build_id=args.runtime_build_id,
        child_timeout_s=args.child_timeout,
    )


class _Terminated(KeyboardInterrupt):
    """SIGTERM is handled like Ctrl-C (child group stopped, nothing reported) but exits 143."""

EXIT_INTERRUPTED = 130  # SIGINT / Ctrl-C (128 + 2)
EXIT_TERMINATED = 143  # SIGTERM (128 + 15)
EXIT_DEFERRED = 75  # EX_TEMPFAIL: elevated memory pressure at a readiness checkpoint; safe to retry later
RECHECK_GUIDANCE = (
    "Wait until memory pressure returns to normal (Activity Monitor > Memory shows the pressure graph in green).",
    "If you choose, finish or pause other memory-heavy work first. Bench never closes apps or changes settings.",
    "Then run the same command again. Bench checks again before hashing, after hashing and immediately before "
    "each model launch.",
)


def _raise_terminated(signum, frame):
    raise _Terminated()


def cli_main(args: Any, run: Callable[..., Dict[str, Any]] = run_bench) -> int:
    """Entry point for ``infergrade bench``. Returns a process exit code."""
    started = time.monotonic()

    def progress(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGTERM, _raise_terminated)
    try:
        try:
            record = run(options_from_args(args), progress=progress, started_monotonic=started)
        except OverflowError as exc:
            raise BenchError("The benchmark returned values outside the supported numeric range.") from exc
        if args.json:
            try:
                output = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)
            except ValueError as exc:
                raise BenchError("The benchmark returned an invalid numeric result.") from exc
        else:
            output = render_summary(record, width=SUMMARY_WIDTH)
        print(output)
        return 0
    except KeyboardInterrupt as exc:
        print("Interrupted. The benchmark child was stopped and no result was reported.", file=sys.stderr)
        return EXIT_TERMINATED if isinstance(exc, _Terminated) else EXIT_INTERRUPTED
    except BenchDeferred as exc:
        print(str(exc), file=sys.stderr)
        print("To recheck safely:", file=sys.stderr)
        for line in RECHECK_GUIDANCE:
            print("  - %s" % line, file=sys.stderr)
        return EXIT_DEFERRED
    except RuntimeUnavailable as exc:
        print("Bench cannot run: the pinned, verified benchmark tool is unavailable. %s" % exc, file=sys.stderr)
        if exc.guidance:
            print("Next steps:", file=sys.stderr)
            for line in exc.guidance:
                print("  - %s" % line, file=sys.stderr)
        print("Nothing was measured. Bench does not fall back to another binary or build.", file=sys.stderr)
        return 1
    except OSError as exc:
        print("Bench could not finish: the model file could not be read (%s)." % exc.__class__.__name__, file=sys.stderr)
        print("No result was reported.", file=sys.stderr)
        return 1
    except BenchError as exc:
        print("Bench could not finish: %s" % exc, file=sys.stderr)
        for attempt in exc.attempts:
            print("  attempt: %s with %s GPU layers -> %s (exit %s)" % (
                attempt["stage"], attempt["n_gpu_layers"], attempt["failure"], attempt["returncode"]), file=sys.stderr)
        print("No result was reported.", file=sys.stderr)
        return 1
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
