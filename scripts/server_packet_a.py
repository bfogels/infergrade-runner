#!/usr/bin/env python3
"""Server packet A: first touch of a two-GPU Linux machine. No Hub, pairing or account needed.

  python3 scripts/server_packet_a.py run --output packet-a
  python3 scripts/server_packet_a.py verify packet-a/packet-a.tar.gz --commit <sha>

Runs bounded stages with pinned files and stops at the first failure, keeping what it has.
The same command again continues after an interruption or a fixed problem. The archive
holds reports, digests and a hardware summary. Questions, replies, logs, paths, host name
and GPU serial numbers stay in the output folder on this machine.
See docs/server_packet_a.md.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
from infergrade import card_readings  # noqa: E402
from infergrade import endpoint_performance as perf  # noqa: E402
from infergrade import measurement_provenance as provenance  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_compare as compare  # noqa: E402
from infergrade import public_harness_evidence as evidence  # noqa: E402
from infergrade.atomic_json import write_json_atomic  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402

PACKET_VERSION = "infergrade.server_packet_a.experimental_v1"
RUNTIMES = {"cuda": "llama-cpp-b13368-glibc228-x86_64-cuda", "cpu": "llama-cpp-b13368-glibc228-x86_64-cpu"}
MODEL = {"label": "lfm3-1.7b-q4_k_m", "file": "LFM3-1.7B-Q4_K_M.gguf", "size_bytes": 1099627808,
         "sha256": "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
         "url": "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-Q4_K_M.gguf"}
# Hard limits, fixed before any run. Downloads are about 2.1 GB, disk about 8 GB.
LIMITS = {"download_bytes": 2_500_000_000, "free_disk_gb": 12, "download_seconds": 3600, "active_seconds": 2700,
          "panel_wall_seconds": 900, "panel_output_tokens": 61440, "speed_wall_seconds": 420, "check_wall_seconds": 120}
# Every field the two kinds of report have. One more or one fewer means another program wrote it.
SHARED_FIELDS = {"report_version", "state", "experimental", "evidence_tier", "publishable", "model_label", "reported_server"}
PANEL_FIELDS = SHARED_FIELDS | {"identity", "identity_sha256", "requested_server", "thinking", "summary", "items", "observed", "attempts", "native_logs"}
SPEED_FIELDS = SHARED_FIELDS | {"stopped_by", "wall_seconds", "request", "sampler_confirmed_by_server_log", "workload_sha256", "client", "runner",
                                "levels", "machine_before", "machine_after", "client_errors",
                                "engine", "hardware", "card_readings"}
HARDWARE_FIELDS = {"system", "architecture", "cpus", "gpus", "chip", "visible_gpus"}
# A CPU is far slower, so a rehearsal shortens the replies. Every step is still real.
REHEARSAL = {"panel_tokens": 96, "requests": 6, "tokens": 32}
STAGES = ("inventory", "assets", "gpu0", "gpu1", "split", "panel", "speed")
ACTIVE = STAGES[2:]
# The most time a stage may take, regrading included. It is stopped then, and it starts only
# if this much still fits under active_seconds (downloads are not active testing).
CAPS = {"inventory": 120, "assets": 3600, "gpu0": 150, "gpu1": 150, "split": 150, "panel": 1020, "speed": 450}


HEARTBEAT = 5  # seconds between saving how long the running stage has taken
CLOCK_ROUNDING = 0.051  # stage seconds are rounded to tenths, lane reports to milliseconds


class PacketError(RuntimeError):
    """A stage failed. The message is safe to send back."""


class StageTimeout(BaseException):
    """Not an Exception, so no "ignore any error" in a library can swallow it."""


@contextlib.contextmanager
def time_limit(seconds: Optional[int]) -> Iterator[None]:
    """Stop whatever is running after this long. Raising lets every child process be cleaned up."""
    def stop(*_args: Any) -> None:
        raise StageTimeout("the stage took longer than its %d seconds" % (seconds or 0))

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds or 0)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def command_output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def inventory(accelerator: str) -> Dict[str, Any]:
    """Hardware facts that matter for later packets. No serials, UUIDs, host or user names."""
    fields = ("index", "name", "memory.total", "memory.free", "driver_version", "pcie.link.gen.max", "pcie.link.width.current",
              "power.limit", "compute_mode")
    listing = command_output("nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits")
    gpus = [dict(zip(fields, (value.strip() for value in line.split(",")))) for line in listing.splitlines() if line.strip()]
    release = Path("/etc/os-release").read_text() if Path("/etc/os-release").is_file() else ""
    named = re.search(r'^PRETTY_NAME="?([^"\n]+)', release, re.M)
    topology = [line for line in command_output("nvidia-smi", "topo", "-m").splitlines() if re.match(r"\s*GPU\d", line)]
    return {"accelerator": accelerator, "gpus": gpus, "topology": topology, "system": platform.system(), "machine": platform.machine(),
            "os": named.group(1) if named else None, "glibc": platform.libc_ver()[1], "cpu_count": os.cpu_count(),
            "memory_available_mb": lane.machine_sample()["available_mb"], "python": platform.python_version(),
            "docker": bool(command_output("docker", "info", "--format", "{{.ServerVersion}}").strip()),
            "nvidia_container_toolkit": shutil.which("nvidia-ctk") is not None}


def disk_problem(output: Path, ready: bool) -> Optional[str]:
    """What earlier attempts already downloaded counts toward the space needed."""
    def size(folder: Path) -> float:
        return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file() and not path.is_symlink()) / 1e9

    have = size(output / "assets") + min(1.5, size(lane.default_cache()))  # the cache may hold other tools too
    needed = 3.0 if ready else max(3.0, LIMITS["free_disk_gb"] - have)
    cache = lane.default_cache()
    while not cache.exists():
        cache = cache.parent
    for folder, least in ((output, needed), (cache, 1.0 if ready else 5.0)):
        if shutil.disk_usage(folder).free / 1e9 < least:
            return "less than %d GB of disk is free for %s" % (least, "the packet" if folder == output else "the benchmark tools")
    return None


def inventory_problem(found: Mapping[str, Any]) -> Optional[str]:
    if (found["system"], found["machine"]) != ("Linux", "x86_64"):
        return "this packet needs Linux on x86_64"
    if lane.competing_benchmark():
        return "another model server or benchmark is running; stop it first"
    try:
        python = lane._python_for(lane.load_pins()["harnesses"]["evalscope"], None)
    except lane.HarnessError:
        return "no Python 3.11, 3.12 or 3.13 was found; install one, then run this again"
    if not shutil.which("uv") and command_output(python, "-c", "import ensurepip, venv; print('ok')").strip() != "ok":
        return "this Python cannot create environments; install its venv package (on Ubuntu: python3-venv) or uv"
    if found["accelerator"] == "cuda":
        if len(found["gpus"]) < 2:
            return "nvidia-smi does not list two GPUs"
        if any(float(gpu["memory.free"]) < 4000 for gpu in found["gpus"][:2]):
            return "less than 4 GB is free on one of the first two GPUs"
    return None


def _asset_bytes(count: Any) -> int:
    if type(count) is not int or not 0 <= count <= LIMITS["download_bytes"]:
        raise PacketError("invalid asset download counter")
    return count


def _asset_counter(folder: Path) -> Optional[int]:
    try:
        count = _asset_bytes(json.loads((folder / "download-bytes.json").read_bytes()))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise PacketError("cannot read the asset download counter") from error
    if sum(path.stat().st_size for path in folder.glob("*.partial")) > count:
        raise PacketError("partial downloads exceed the asset download counter")
    return count


def _check_asset_counter(packet: Mapping[str, Any], current: Optional[int]) -> None:
    if "asset_bytes" in packet and (current is None or _asset_bytes(packet["asset_bytes"]) > current):
        raise PacketError("the asset counter is missing or went backwards. Preserve the folder and check the original files")


def _cached(target: Path, sha256: str, size: int) -> bool:
    return target.is_file() and target.stat().st_size == size and lane._sha256_file(target) == sha256


def download(url: str, target: Path, sha256: str, size: int, deadline: float) -> None:
    if _cached(target, sha256, size):
        return
    folder = target.parent
    used = _asset_counter(folder)
    if used is None:
        if (folder.parent / "packet.json").exists() or any(folder.glob("*.partial")):
            raise PacketError("missing asset counter. Only verified cached files can be used in this folder")
        used = 0
    room = LIMITS["download_bytes"] - used
    if size > room:
        raise PacketError("downloading %s again would exceed the asset byte budget" % target.name)
    # Reserve before opening the connection. A kill or uncertain read keeps
    # the reservation. A clean early EOF only costs the bytes actually read.
    counter = str(folder / "download-bytes.json")
    reserved = min(room, size + 1)  # one byte to detect an oversized response when there is room
    write_json_atomic(counter, used + reserved, durable=True)
    partial, digest, done = target.with_suffix(".partial"), hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as handle:
        length = getattr(response, "length", None)
        if type(length) is int and length > size:
            raise PacketError("a download was larger than allowed: %s" % target.name)
        while done < reserved:
            block = response.read(min(1 << 20, reserved - done))
            if not block:
                break
            done += len(block)
            if done > size or time.monotonic() > deadline:
                raise PacketError("a download was larger or slower than allowed: %s" % target.name)
            digest.update(block)
            handle.write(block)
    if done < reserved:
        write_json_atomic(counter, used + done, durable=True)
    if done != size or digest.hexdigest() != sha256:
        raise PacketError("a download is not the pinned file: %s" % target.name)
    partial.replace(target)


def unpack_server(archive: Path, folder: Path) -> Path:
    """Unpack the digest-checked runtime. Links may point only inside it."""
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            places = [folder / member.name] + ([(folder / member.name).parent / member.linkname] if member.issym() else [])
            if not (member.isfile() or member.isdir() or member.issym()) or any(
                    folder.resolve() not in [p.resolve(), *p.resolve().parents] for p in places):
                raise PacketError("the runtime archive has an unsafe entry")
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        bundle.extractall(folder, **safe)  # noqa: S202 - pinned digest and checked above
    found = sorted(folder.rglob("llama-server"))
    if len(found) != 1:
        raise PacketError("the runtime archive has no single llama-server")
    return found[0]


def _runtime_archive(accelerator: str) -> Mapping[str, Any]:
    releases = json.loads((ROOT / "runtime/llama_cpp_native_releases.json").read_text())["runtimes"]
    return next(entry["archive"] for entry in releases if entry["runtime_id"] == RUNTIMES[accelerator])


def _files_present(work: Path, accelerator: str) -> bool:
    """Recheck the space credit on retry. The assets stage still checks file digests."""
    folder = work / "assets"
    files = ((MODEL["file"], MODEL), (RUNTIMES[accelerator] + ".tar.gz", _runtime_archive(accelerator)))
    try:
        for filename, pin in files:
            path = folder / filename
            if not path.is_file() or path.stat().st_size != pin["size_bytes"]:
                return False
        pins = lane.load_pins()
        for name in ("evalscope", "aiperf"):
            spec = lane.harness_pins(pins, name)
            lane.verify_prepared(lane.harness_home(spec, lane.default_cache()), spec)
    except (OSError, lane.HarnessError):
        return False
    return True


def assets(work: Path, accelerator: str) -> Dict[str, str]:
    pin = _runtime_archive(accelerator)
    if pin["size_bytes"] + MODEL["size_bytes"] > LIMITS["download_bytes"]:
        raise PacketError("the pinned files are larger than this packet allows")
    folder, deadline = work / "assets", time.monotonic() + LIMITS["download_seconds"]
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / (RUNTIMES[accelerator] + ".tar.gz")
    # Do not re-fetch a runtime if that would leave too little for the model.
    files = ((archive, pin), (folder / MODEL["file"], MODEL))
    pending = [(path, spec) for path, spec in files if not _cached(path, spec["sha256"], spec["size_bytes"])]
    used = _asset_counter(folder)
    if used is not None and used + sum(spec["size_bytes"] for _, spec in pending) > LIMITS["download_bytes"]:
        raise PacketError("the remaining download budget cannot cover all missing pinned files")
    for path, spec in pending:
        download(spec["url"], path, spec["sha256"], spec["size_bytes"], deadline)
    server = unpack_server(archive, folder / RUNTIMES[accelerator])
    for name in ("evalscope", "aiperf"):
        lane.prepare(lane.default_cache(), name=name)
    return {"server": str(server), "server_sha256": lane._sha256_file(server), "model": str(folder / MODEL["file"])}


class GpuWatch:
    """Most memory added on each GPU while a stage runs, over what was in use before it."""

    def __init__(self) -> None:
        self.added_mb: Dict[str, int] = {}
        self._before: Dict[str, int] = {}
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        while not self._done.wait(0.5):
            self._sample()

    def _sample(self) -> None:
        listing = command_output("nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits")
        for line in listing.splitlines():
            index, _, used = line.partition(",")
            if used.strip().isdigit():
                first = self._before.setdefault(index.strip(), int(used))
                self.added_mb[index.strip()] = max(self.added_mb.get(index.strip(), 0), int(used) - first)

    def __enter__(self) -> "GpuWatch":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self._done.set()
        self._thread.join()


def devices_used(server_log: Path) -> Dict[str, float]:
    """Model weight buffers by device, in MiB, from llama-server's own log."""
    text = server_log.read_text(encoding="utf-8", errors="replace") if server_log.is_file() else ""
    return {name: float(size) for name, size in re.findall(r"(\S+?)(?:_Mapped)? model buffer size =\s+([\d.]+) MiB", text)}


def server_request(found: Mapping[str, str], accelerator: str, context: int) -> Dict[str, Any]:
    return {"mode": "managed", "binary": found["server"], "binary_sha256": found["server_sha256"], "context_tokens": context,
            "gpu_layers": 99 if accelerator == "cuda" else 0}


def speed_request(found: Mapping[str, str], accelerator: str, levels: List[int], requests: int, tokens: int, wall: int) -> Dict[str, Any]:
    return {"request_version": perf.REQUEST_VERSION, "workload": "short-chat-30-v1", "first_answer_target_ms": 2000,
            "model": {"label": MODEL["label"], "path": found["model"], "sha256": MODEL["sha256"]},
            "server": server_request(found, accelerator, 4096), "load": {"concurrency": levels, "requests_per_level": requests},
            "reply": {"max_tokens": tokens, "thinking": False}, "limits": {"wall_seconds": wall, "request_timeout_seconds": 60}}


def on_gpus(devices: Optional[str], action: Callable[[], Any]) -> Any:
    """Run with only these GPUs visible, numbered as nvidia-smi numbers them."""
    wanted = {} if devices is None else {"CUDA_VISIBLE_DEVICES": devices, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    before = {name: os.environ.get(name) for name in wanted}
    os.environ.update(wanted)
    try:
        return action()
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def check_load(accelerator: str, name: str) -> Dict[str, Any]:
    """What each timed stage asks for, in one place for running and verifying."""
    if name != "speed":
        return {"levels": [1], "requests": 4, "tokens": 48, "wall": LIMITS["check_wall_seconds"]}
    requests, tokens = (30, 128) if accelerator == "cuda" else (REHEARSAL["requests"], REHEARSAL["tokens"])
    return {"levels": [1, 4], "requests": requests, "tokens": tokens, "wall": LIMITS["speed_wall_seconds"]}


def panel_limits(accelerator: str) -> Dict[str, int]:
    return {"output_tokens_per_item": 2048 if accelerator == "cuda" else REHEARSAL["panel_tokens"],
            "total_output_tokens": LIMITS["panel_output_tokens"], "wall_seconds": LIMITS["panel_wall_seconds"], "request_timeout_seconds": 300}


def short_check(work: Path, found: Mapping[str, str], accelerator: str, name: str, devices: str) -> Dict[str, Any]:
    folder = work / name
    load = check_load(accelerator, name)
    request = speed_request(found, accelerator, load["levels"], load["requests"], load["tokens"], load["wall"])
    with GpuWatch() as watch:
        report = on_gpus(devices if accelerator == "cuda" else None, lambda: perf.run(request, folder, lane.default_cache()))
    return {"report": report, "devices": devices_used(folder / "private/server.log"), "gpu_memory_added_mb": watch.added_mb}


MISSING_PANEL = (
    "panel/run.json is missing. Preserve this folder. If a retry moved the completed panel aside "
    "and no new panel work started, copy panel.unfinished-1/run.json (or the matching numbered copy) "
    "back to panel/run.json. A kept archive may contain an older checkpoint. "
    "If you cannot recover the matching files, start in a new folder."
)


def _panel_record(work: Path, filename: str) -> Optional[Dict[str, Any]]:
    """A missing checkpoint can mean a fresh start only before the lane left evidence."""
    folder = work / "panel"
    path = folder / filename
    if not path.is_file():
        # The lane checkpoints before starting its server, even on the first try.
        receipts = (folder / "report.json", folder / "rescore.json", folder / "private/server.log", work / "panel-gpu.json")
        if filename == "run.json" and any(p.exists() for p in receipts):
            raise PacketError(MISSING_PANEL)
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise PacketError("cannot read panel/%s" % filename) from error
    if not isinstance(record, dict) or (filename == "run.json" and record.get("state") not in ("incomplete", "complete")):
        raise PacketError("invalid panel/%s" % filename)
    return record


def panel(work: Path, found: Mapping[str, str], accelerator: str) -> Dict[str, Any]:
    folder = work / "panel"
    request = {"request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1",
               "model": {"label": MODEL["label"], "path": found["model"], "sha256": MODEL["sha256"]},
               "server": server_request(found, accelerator, 8192),
               "limits": panel_limits(accelerator)}
    state = (_panel_record(work, "run.json") or {}).get("state")
    measured = work / "panel-gpu.json"
    regrade_only = state == "complete" and measured.is_file()
    if regrade_only:
        report, added = json.loads((folder / "report.json").read_text()), json.loads(measured.read_text())
    else:
        if state != "incomplete":
            set_aside(folder)
        elif measured.is_file():
            # A crash after lane.run completes must not pair the new report with an old sample.
            _preserve_unfinished(measured)
        with GpuWatch() as watch:
            report = on_gpus("0" if accelerator == "cuda" else None, lambda: lane.run(
                request, folder, lane.default_cache(), resume=state == "incomplete", say=lambda line: print("   " + line)))
        added = watch.added_mb
        write_json_atomic(str(measured), added)
    regrade = lane.rescore(folder, lane.default_cache()) if report["state"] == "complete" else None
    return {"report": report, "regrade": regrade, "devices": devices_used(folder / "private/server.log"), "gpu_memory_added_mb": added,
            **({"regrade_only": True} if regrade_only else {})}


def _asked_server(accelerator: str, server_sha256: Optional[str], context: int) -> Dict[str, Any]:
    asked = server_request({"server": "", "server_sha256": server_sha256 or ""}, accelerator, context)
    return {key: value for key, value in asked.items() if key != "binary"}


def _server_problem(seen: Optional[Mapping[str, Any]], accelerator: str, context: int, slots: int) -> Optional[str]:
    """What llama-server said about itself."""
    seen = seen or {}
    reported_context, reported_slots = seen.get("context_tokens_per_slot"), seen.get("slots")
    if (seen.get("engine", "llama.cpp") != "llama.cpp" or not str(seen.get("build")).startswith("b13368-")
            or not seen.get("chat_template_sha256") or type(reported_context) is not int or reported_context != context
            or type(reported_slots) is not int or reported_slots != slots):
        return "the server's own report does not match the pinned build and settings"
    total, offloaded = seen.get("gpu_layers_total"), seen.get("gpu_layers_offloaded")
    if accelerator == "cuda":
        if type(total) is not int or total <= 0 or type(offloaded) is not int or offloaded != total:
            return "the server did not report every layer on the GPU"
    elif accelerator == "cpu" and (total is not None or offloaded is not None):
        # The CPU build may omit the offload line. Runner parses both counts together.
        if type(total) is not int or total < 0 or type(offloaded) is not int or offloaded != 0:
            return "the server's layer counts contradict a CPU rehearsal"
    return None


def _same(a: Any, b: Any) -> bool:
    """Equal, except that two machines may round the last digits of a fraction differently."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) and type(b) in (int, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def _positive(*values: Any) -> bool:
    return all(type(value) in (int, float) and value > 0 for value in values)


def _valid_speed_measurements(row: Mapping[str, Any], limit: int) -> bool:
    start, end = row.get("started_ns"), row.get("ended_ns")
    token, answer, total = row.get("first_token_ms"), row.get("first_answer_ms"), row.get("total_ms")
    if type(start) is not int or type(end) is not int or not 0 < start < end or not _positive(token, answer, total):
        return False
    # A final usage event can extend the recorded span beyond the last content.
    # Check each clock directly so adjacent events cannot stack the tolerance.
    span = (end - start) / 1_000_000
    tolerance = perf.CLOCK_TOLERANCE_MS
    if total > span + tolerance or answer > min(total, span) + tolerance or token > min(answer, total, span) + tolerance:
        return False

    if any(flag in row and type(row[flag]) is not bool for flag in ("separate_thinking", "inline_thinking")):
        return False
    prompt, reused = row.get("prompt_tokens"), row.get("reused_prompt_tokens")
    for count, minimum in ((prompt, 1), (reused, 0), (row.get("thinking_tokens"), 0)):
        if count is not None and (type(count) is not int or count < minimum):
            return False
    if prompt is not None and reused is not None and reused > prompt:
        return False

    # As in endpoint_performance.account, a natural stop may finish early
    # but a length ending must have reached the requested token limit.
    tokens = row.get("tokens")
    return (type(tokens) is int and 0 < tokens <= limit and (row.get("thinking_tokens") or 0) <= tokens
            and row.get("cut_off_early", False) is False and row.get("context_too_small", False) is False
            and (row["finish_reason"] == "stop" or (row["finish_reason"] == "length" and tokens == limit)))


def _gpu_problem(stages: Mapping[str, Any]) -> Optional[str]:
    """Match the ordered nvidia-smi names across retries. Driver versions can change."""
    try:
        names = [gpu["name"] for gpu in stages["inventory"]["result"]["gpus"]]
        if len(names) < 2 or not all(isinstance(name, str) and name.strip() for name in names):
            return "the inventory is missing GPU names"
        for name in ACTIVE:
            stage = stages.get(name)
            if name == "panel" or not stage or stage["problem"]:
                continue
            cards = stage["result"]["report"]["hardware"]["gpus"]
            if [card.split(", ", 1)[0] for card in cards] != names:
                return "the GPUs in %s differ from the inventory. Resume on the original machine" % name
    except (KeyError, TypeError, AttributeError):
        return "cannot match GPU names to the inventory"
    return None


def _hardware_problem(name: str, report: Mapping[str, Any], accelerator: str) -> Optional[str]:
    """What the run says it ran on has to fit the stage."""
    if report["engine"] != "llama.cpp" or "managed_vllm_sha256" in (report["runner"] or {}):
        return "another engine wrote this report"
    found = report["hardware"]
    if not isinstance(found, dict) or set(found) != HARDWARE_FIELDS or found["system"] != "Linux" or not _positive(found["cpus"]) \
            or not isinstance(found["gpus"], list) or not all(isinstance(card, str) for card in found["gpus"]):
        return "the hardware is not described as expected"
    if accelerator == "cuda" and (len(found["gpus"]) < 2 or found["visible_gpus"] != {"gpu1": "1", "split": "0,1"}.get(name, "0")):
        return "the run did not see the cards of this stage"
    return None


def _cards_problem(name: str, report: Mapping[str, Any], accelerator: str) -> Optional[str]:
    """What nvidia-smi said during the run has to be well-formed, and must not speak against the stage."""
    found = report["card_readings"]
    problem = card_readings.section_problem(found)
    if problem or accelerator != "cuda":
        return problem
    if [card["name"] for card in found["cards"]] != [card.split(",")[0].strip() for card in report["hardware"]["gpus"]]:
        return "the card readings do not cover the cards of this machine"
    wanted, used = {"gpu1": {1}, "split": {0, 1}}.get(name, {0}), {card["card"] for card in found["cards"] if card["used_by_this_run"]}
    unused = {card["card"] for card in found["cards"] if card["used_by_this_run"] is False}
    if used - wanted or unused & wanted:
        return "nvidia-smi showed the server on cards %s, expected %s" % (sorted(used), sorted(wanted))
    return None


# Source identities of the separate CUDA prerequisite, computed from Git blobs.
# Select only on explicit verification of this exact commit. Never trust archive-provided pins.
PACKET_A_PREVIEW = "36c9adb809bf2ddc47c5ce84fdbf1563986ebe27"
_PREVIEW_SPEED = {
    "performance_sha256": "9a2e6df6f1ae8d75ab04b6acdd19e0971f25470d99c845c04a60884c70d984f1",
    "card_readings_sha256": "0bc907453daf6a7624e4b80218d9644df515ca6994400a12c1c6e80676c4a21c",
}
_PREVIEW_LANE = "4d16fb517ecd68d4873d91be39c9f8252dff20b0afdbcd48b23b91ccae54fa90"


def _speed_problem(name: str, report: Mapping[str, Any], accelerator: str, server_sha256: Optional[str], *, source_commit: Optional[str] = None) -> Optional[str]:
    if report["experimental"] is not True or report["publishable"] is not False:
        return "the speed result is not a private experimental report"
    if report["stopped_by"] is not None or report["client_errors"] not in (None, []):
        return "the speed run's completion conflicts with a stop or client error"
    if report.get("model_label") not in (None, MODEL["label"]):
        return "the speed report names a different model"
    if provenance.nonmeasurement(report):
        return "the speed report contains conflicting evidence labels"
    load, asked = check_load(accelerator, name), report.get("request") or {}
    wanted = {"workload": "short-chat-30-v1", "load": {"concurrency": load["levels"], "requests_per_level": load["requests"]},
              "reply": {"max_tokens": load["tokens"], "thinking": False}, "limits": {"wall_seconds": load["wall"], "request_timeout_seconds": 60},
              "model": {"label": MODEL["label"], "sha256": MODEL["sha256"]}, "slots": max(load["levels"]), "first_answer_target_ms": 2000}
    wanted["body"] = perf.request_body({"reply": wanted["reply"]})
    wanted["server"] = _asked_server(accelerator, server_sha256, 4096)
    # Pinned settings require exact JSON values. Python equality treats False as 0 and 1.0 as 1.
    if report.get("report_version") != perf.REPORT_VERSION or lane._digest({key: asked.get(key) for key in wanted}) != lane._digest(wanted):
        return "this is not the run the packet asks for"
    pin = lane.load_pins()["harnesses"]["aiperf"]
    expected = _PREVIEW_SPEED if source_commit == PACKET_A_PREVIEW else {
        "performance_sha256": lane._sha256_file(Path(perf.__file__)),
        "card_readings_sha256": lane._sha256_file(Path(card_readings.__file__)),
    }
    if (report["client"] or {}).get("lock_sha256") != pin["lock_sha256"] or any(
            (report["runner"] or {}).get(key) != value for key, value in expected.items()):
        return "another version of the code or the load generator wrote this report"
    if report["workload_sha256"] != lane.load_panel(perf.WORKLOADS["short-chat-30-v1"])["rows_sha256"] or report["sampler_confirmed_by_server_log"] is not True:
        return "the workload or the sampler is not the expected one"
    problem = _hardware_problem(name, report, accelerator) or _cards_problem(name, report, accelerator) or _server_problem(report["reported_server"], accelerator, 4096, max(load["levels"]))
    if problem:
        return problem
    if not _same(load["levels"], [level["concurrency"] for level in report["levels"]]):
        return "a load level is missing"
    first_start = previous_end = None
    drained = 0.0
    for level in report["levels"]:
        rows, summary = level["requests"], level["summary"]
        if not _same(list(range(load["requests"])), [row["request"] for row in rows]) or any(row["outcome"] != "answered" for row in rows):
            return "not every request was answered"
        if not all(_valid_speed_measurements(row, load["tokens"]) for row in rows):
            return "a request has no valid measurements"
        if not _positive(summary["seconds_to_drain"], report["wall_seconds"]) or summary["seconds_to_drain"] > report["wall_seconds"] \
                or not _same(perf.summarize(rows, 2000, False, summary["seconds_to_drain"]), summary):
            return "a summary does not match its requests"
        if summary["peak_in_flight"] != level["concurrency"]:
            return "the measured peak does not match the requested load"
        # A separate client finishes before the next load starts. The drain
        # times omit setup gaps, so check the outer request span as well.
        start = min(row["started_ns"] for row in rows)
        if previous_end is not None and start < previous_end:
            return "the load levels overlap or ran in the wrong order"
        if first_start is None:
            first_start = start
        previous_end = max(row["ended_ns"] for row in rows)
        drained += summary["seconds_to_drain"]
        if max(drained, (previous_end - first_start) / 1e9) > report["wall_seconds"] + perf.CLOCK_TOLERANCE_MS / 1000:
            return "the load levels took longer than the reported run"
    if report["wall_seconds"] > load["wall"] + 5:
        return "the timed run exceeded its wall time limit"
    return None


def _panel_problem(result: Mapping[str, Any], accelerator: str, server_sha256: Optional[str], *, source_commit: Optional[str] = None) -> Optional[str]:
    report, regrade, pinned = result["report"], result["regrade"] or {}, lane.load_panel("ifbench-30-v1")
    identity, items, limits = report.get("identity") or {}, report.get("items") or [], panel_limits(accelerator)
    wanted = {"request_version": lane.REQUEST_VERSION, "protocol": "paired_v1", "sampler": None, "limits": limits, "panel_id": "ifbench-30-v1",
              "panel_sha256": lane._digest(pinned), "model": {"label": MODEL["label"], "sha256": MODEL["sha256"]},
              "generation": lane.generation_config({"protocol": "paired_v1", "limits": limits})}
    server = {key: value for key, value in (identity.get("server") or {}).items() if key != "beside_binary_sha256"}
    if (report.get("report_version") != lane.REPORT_VERSION or {key: identity.get(key) for key in wanted} != wanted
            or server != _asked_server(accelerator, server_sha256, 8192) or report.get("identity_sha256") != lane._digest(identity)):
        return "this is not the run the packet asks for"
    code = _PREVIEW_LANE if source_commit == PACKET_A_PREVIEW else lane._digest([lane._sha256_file(Path(name)) for name in (lane.__file__, lane.inspect_log.__file__)])
    if identity["runner"]["lane_sha256"] != code or identity["harness"]["lock_sha256"] != lane.load_pins()["harnesses"]["evalscope"]["lock_sha256"]:
        return "another version of the code or the harness wrote this report"
    problem = _server_problem(report["reported_server"], accelerator, 8192, 1)
    if problem:
        return problem
    metrics = lane.METRICS[pinned["benchmark"]]
    if [item["item_id"] for item in items] != pinned["item_ids"] or any(item["status"] != "graded" or not item["model_reply"] for item in items):
        return "the panel was not fully answered and graded"
    if not all(_positive(item["output_tokens"], item["input_tokens"], item["seconds"]) and item["output_tokens"] <= limits["output_tokens_per_item"]
               and item["finish_reason"] in lane._ANSWERED and re.fullmatch(r"[0-9a-f]{64}", item["reply_sha256"]) for item in items):
        return "a panel item has no valid measurements"
    if not _same(lane.summarize(items, metrics), report["summary"]) or lane.reasoning_verdict(report["reported_server"], report["summary"]) != report["thinking"]["verdict"]:
        return "the panel's summary does not match its items"
    problem = evidence.observed_problem(report, metrics, lane._CONTINUOUS)
    if problem:
        return problem
    return regrade_problem(report, regrade)


def _panel_time_problem(report: Mapping[str, Any]) -> Optional[str]:
    """Both packets ask these questions sequentially, with one server slot."""
    attempts = report["attempts"]
    if not isinstance(attempts, list) or not attempts:
        return "its report is missing required parts"
    # Preserve Packet B's five-second allowance for clock rounding and the
    # interval since the last durable heartbeat of an interrupted attempt.
    tolerance = 5
    limit = report["identity"]["limits"]["wall_seconds"]
    times = [attempt["wall_seconds"] for attempt in attempts]
    if any(type(value) not in (int, float) or not 0 <= value <= limit + tolerance for value in times):
        return "its times do not add up"
    wall = sum(times)
    if attempts[-1]["outcome"] != "finished":
        return "the panel's last attempt did not finish and its times do not add up"
    if not times[-1] or wall > limit + tolerance \
            or sum(item["seconds"] or 0 for item in report["items"]) > wall + tolerance:
        return "its times do not add up"
    return None


def _attempt_server_problem(report: Mapping[str, Any]) -> Optional[str]:
    """Match supplied server observations for attempts that could have contributed replies."""
    seen = dict(report["reported_server"])
    server = report["identity"]["server"]
    accelerator = "cuda" if server["gpu_layers"] else "cpu"
    for attempt in report["attempts"]:
        if not attempt.get("asked") and not attempt["server_logged"]["generations"]:
            continue  # A refusal before asking has no replies to mix.
        observed = attempt.get("server")
        if observed is None:
            continue  # Earlier records may have only the final server observation.
        if not isinstance(observed, dict):
            return "invalid server record for a panel attempt"
        for key in (*lane._SERVER_IDENTITY, "engine"):
            value = observed.get(key)
            if value is None:
                continue
            if seen.get(key) is not None and (type(value) is not type(seen[key]) or value != seen[key]):
                return "the panel attempts disagree about the server's " + key
            seen[key] = value
    return _server_problem(seen, accelerator, server["context_tokens"], 1)


def regrade_problem(report: Mapping[str, Any], regrade: Mapping[str, Any]) -> Optional[str]:
    """Packets A and B apply the same offline checks as a local comparison."""
    if report["experimental"] is not True:
        return "the panel result is not a private experimental report"
    # Each packet has already checked the pinned model and server settings.
    # Check any recorded launch against the same single-slot command the writer used.
    identity, launch = report["identity"], report.get("requested_server")
    if report.get("model_label") not in (None, identity["model"]["label"]):
        return "the panel report names a different model"
    port = identity.get("port")
    if (port is not None or launch is not None) and (type(port) is not int or not 1 <= port <= 65535):
        return "the panel has an invalid server port"
    if launch is not None:
        request = {"model": {**identity["model"], "path": "<model>"},
                   "server": {**identity["server"], "binary": "<llama-server>"}}
        if launch != {"arguments": lane.server_command(request, port)}:
            return "the panel server arguments disagree with the requested settings"
    # Match validate_request for all four limits, including the whole-run budgets.
    limits = report["identity"]["limits"]
    if any(type(limits.get(key)) is not int for key in lane.LIMITS):
        return "the panel request limits must be integers"
    problem = _panel_time_problem(report)
    if problem:
        return problem
    try:
        compare.check_parity(report, regrade)
    except lane.HarnessError:
        return "a regrade is missing or disagrees"
    # Both packets use single-reply panels on managed servers.
    attempts, items = report["attempts"], report["items"]
    problem = evidence.generation_problem(attempts, items, many_replies=False) or _attempt_server_problem(report)
    if problem:
        return problem
    cap = limits["output_tokens_per_item"]
    generated = tokens = 0
    for attempt in attempts:
        logged = attempt["server_logged"]
        count, amount = logged["generations"], logged.get("output_tokens")
        if type(amount) is not int or not 0 <= amount <= count * cap:
            return "an attempt has no valid server output token count"
        generated += count
        tokens += amount
    # A killed attempt can leave a logged reply with no matching saved item.
    if any(type(item["output_tokens"]) is not int for item in items):
        return "a reply has no integer output token count"
    lengths = sorted(item["output_tokens"] for item in items)
    saved, surplus = sum(lengths), generated - len(items)
    if not saved <= tokens <= saved + surplus * cap or tokens > limits["total_output_tokens"]:
        return "the server output tokens do not match the saved replies or exceed the panel budget"

    # Item order need not be generation order. Bound each attempt by the
    # shortest and longest possible subsets, without guessing a partition.
    def fits(size: int, amount: int, allowance: int) -> bool:
        return 0 <= size <= len(lengths) and sum(lengths[:size]) <= amount <= sum(lengths[len(lengths) - size:]) + allowance

    required = possible = 0
    for attempt in attempts:
        logged = attempt["server_logged"]
        count, amount = logged["generations"], logged["output_tokens"]
        exact = fits(count, amount, 0)
        lost = surplus > 0 and attempt["outcome"] != "finished" and fits(count - 1, amount, cap)
        if not (exact or lost):
            return "an attempt's server tokens cannot account for its replies"
        required += int(not exact)
        possible += int(lost)
    if not required <= surplus <= possible:
        return "the missing replies cannot belong to the interrupted attempts"
    return None


def stage_problem(name: str, result: Mapping[str, Any], accelerator: str, server_sha256: Optional[str] = None, *, source_commit: Optional[str] = None) -> Optional[str]:
    """The acceptance rule for one stage. Used while running and again when verifying the archive."""
    if name == "inventory":
        return None if result["accelerator"] == accelerator and (accelerator != "cuda" or len(result["gpus"]) >= 2) else "inventory does not match"
    if name == "assets":
        return None if result.get("model_sha256") == MODEL["sha256"] and result.get("runtime_id") == RUNTIMES[accelerator] else "other files were used"
    report = result["report"]
    if set(report) != (PANEL_FIELDS if name == "panel" else SPEED_FIELDS):
        return "its report does not have the expected fields"
    if report["state"] != "complete":
        errors = ", ".join(report.get("client_errors") or [])
        return "the run is incomplete (%s)%s" % (report.get("stopped_by") or report.get("attempts", [{}])[-1].get("outcome"),
                                                 "; client errors: " + errors if errors else "")
    if report["evidence_tier"] != "managed_local_run":
        return "the server was not managed by Runner"
    if accelerator == "cuda":
        cuda = {device for device, size in result["devices"].items() if re.fullmatch(r"CUDA\d+", device) and size > 0}
        wanted = {"CUDA0", "CUDA1"} if name == "split" else {"CUDA0"}
        if cuda != wanted:
            return "the server log shows model weights on %s, expected %s" % (sorted(cuda) or "no GPU", sorted(wanted))
        busy = {index for index, added in result["gpu_memory_added_mb"].items() if added > 300}
        needed = {"gpu1": {"1"}, "split": {"0", "1"}}.get(name, {"0"})
        if not needed <= busy:
            return "nvidia-smi did not show memory use on GPU %s" % ", ".join(sorted(needed - busy))
    if name == "panel":
        return _panel_problem(result, accelerator, server_sha256, source_commit=source_commit)
    return _speed_problem(name, report, accelerator, server_sha256, source_commit=source_commit)


def _panel_times(record: Any, cap: float) -> Optional[List[float]]:
    attempts = record.get("attempts") if isinstance(record, dict) else None
    if not isinstance(attempts, list) or not all(isinstance(attempt, dict) for attempt in attempts):
        return None
    times = [attempt.get("wall_seconds") for attempt in attempts]
    return times if all(type(t) in (int, float) and 0 <= t <= cap for t in times) else None


def _prior_panel_time(result: Mapping[str, Any], times: List[float]) -> float:
    # A regrade is a separate stage. All of its attempts were charged earlier.
    return sum(times if result.get("regrade_only") is True else times[:-1])


def _time_problem(packet: Mapping[str, Any]) -> Optional[str]:
    """Check both live checkpoints and returned packets against the time the reports require."""
    def elapsed(value: Any, cap: float = math.inf) -> bool:
        return type(value) in (int, float) and 0 <= value < math.inf and value <= cap

    active, running = packet["active_seconds"], packet["running"]
    if not elapsed(active, LIMITS["active_seconds"]):
        return "active testing time is invalid or over budget"
    # Cleanup after the alarm can take a stage past its deadline. Charge
    # all that time for active work, but never keep a late success.
    if running is not None:
        if (packet["passed"] or not isinstance(running, dict) or not isinstance(running.get("name"), str)
                or running["name"] not in CAPS or not elapsed(running.get("seconds"))):
            return "invalid time on the unfinished stage"
        if running["name"] in ACTIVE and running["seconds"] > LIMITS["active_seconds"] - active - HEARTBEAT:
            return "the unfinished stage exhausted the active testing budget"

    spent, earlier = 0.0, 0.0
    for name, stage in packet["stages"].items():
        seconds = stage.get("seconds")
        if name not in CAPS or not elapsed(seconds) or (not stage["problem"] and seconds > CAPS[name]):
            return "invalid stage time"
        if name not in ACTIVE:
            continue
        if seconds > active:
            return "the stage exceeds the active time"
        spent += seconds
        if stage["problem"]:
            continue
        if not seconds:
            return "a completed stage has no elapsed time"
        report = stage["result"].get("report")
        if not isinstance(report, dict):
            return "missing report for a timed stage"
        if name == "panel":
            times = _panel_times(report, LIMITS["panel_wall_seconds"])
            if not times:
                return "invalid panel time"
            if stage["result"].get("regrade_only") is not True and times[-1] > seconds + CLOCK_ROUNDING:
                return "the panel stage time does not cover its final attempt"
            earlier = _prior_panel_time(stage["result"], times)
        elif not elapsed(report.get("wall_seconds"), seconds + CLOCK_ROUNDING):
            return "the stage time does not cover its speed report"
    if spent > active + 1e-6 or spent + earlier > active + CLOCK_ROUNDING:
        return "the active time does not cover all the stages and prior panel attempts"
    return None


def _check_stage_files(name: str, result: Mapping[str, Any], read: Callable[[str], Optional[bytes]]) -> None:
    # Formatting may differ, but ordinary Python equality also equates False and 0.
    for key, filename in (("report", "report.json"), ("regrade", "rescore.json")):
        if key in result:
            data = read(name + "/" + filename)
            try:
                saved = json.loads(data) if data is not None else None
            except ValueError as exc:
                raise PacketError("cannot read the %s %s" % (name, key)) from exc
            if data is None or lane._digest(saved) != lane._digest(result[key]):
                raise PacketError("the %s %s differs from the packet summary" % (name, key))


def _check_saved_speed(data: Optional[bytes], charge: float) -> float:
    """Check the timed report before a retry moves it to an unfinished folder."""
    if data is None:
        return 0.0
    try:
        report = json.loads(data)
    except ValueError as exc:
        raise PacketError("cannot read the interrupted speed report") from exc
    wall = report.get("wall_seconds") if isinstance(report, dict) else None
    if type(wall) not in (int, float) or not 0 <= wall <= charge + CLOCK_ROUNDING:
        raise PacketError("the stage clock does not cover the saved speed time")
    return wall


def _libraries(packet: Mapping[str, Any]) -> Optional[str]:
    """A retained panel can identify the libraries even in an older packet."""
    expected = packet.get("server_libraries_sha256")
    if "server_libraries_sha256" in packet and not (
            isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected)):
        raise PacketError("invalid packet library digest")
    panel = packet["stages"].get("panel")
    if not panel or panel["problem"]:
        return expected
    try:
        server = panel["result"]["report"]["identity"]["server"]
    except (KeyError, TypeError) as error:
        raise PacketError("cannot read the panel server libraries") from error
    if not isinstance(server, dict):
        raise PacketError("cannot read the panel server libraries")
    if "beside_binary_sha256" not in server:
        return expected
    digest = server["beside_binary_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise PacketError("invalid panel library digest")
    if expected is not None and expected != digest:
        raise PacketError("the panel libraries differ from the packet runtime")
    return digest


def _summary(data: bytes) -> Dict[str, Any]:
    try:
        packet = json.loads(data)
    except ValueError as error:
        raise PacketError("cannot read packet.json") from error
    if (not isinstance(packet, dict) or type(packet.get("passed")) is not bool
            or packet.get("rehearsal") is not (packet.get("accelerator") != "cuda")
            or not isinstance(packet.get("stages"), dict)):
        raise PacketError("invalid packet verdict, rehearsal flag or stages")
    if "asset_bytes" in packet:
        _asset_bytes(packet["asset_bytes"])
    if not {"running", "active_seconds"} <= packet.keys():
        raise PacketError("the packet is missing its stage clock")
    for stage in packet["stages"].values():
        if not isinstance(stage, dict) or not isinstance(stage.get("result"), dict) or "problem" not in stage:
            raise PacketError("the packet has an incomplete stage record")
        reason = stage["problem"]
        if reason is not None and (not isinstance(reason, str) or not reason.strip()):
            raise PacketError("invalid failure reason in the packet stage record")
    return packet


def start_packet(output: Path, accelerator: str, commit: Optional[str]) -> Dict[str, Any]:
    """A new packet, or the earlier one with its finished stages and the time it already used."""
    fresh: Dict[str, Any] = {"packet_version": PACKET_VERSION, "accelerator": accelerator, "rehearsal": accelerator != "cuda", "commit": commit,
                             "limits": LIMITS, "files_ready": False, "stages": {}, "running": None, "active_seconds": 0.0, "passed": False, "failed_stage": None, "problem": None}
    current = _asset_counter(output / "assets")
    if current is not None:
        fresh["asset_bytes"] = current
    path = output / "packet.json"
    if not path.is_file():
        # A kill can leave paid work without an archive. Only stage folders
        # and their saved retries count here, never preloaded assets.
        for entry in output.iterdir() if output.is_dir() else ():
            stage = re.sub(r"\.unfinished-[0-9]+$", "", entry.name)
            prior = stage in ACTIVE and entry.is_dir() and any(entry.iterdir())
            if prior or entry.name in ("packet-a.tar.gz", "panel-gpu.json"):
                raise PacketError("packet.json is missing beside earlier work. Preserve this folder and check the original checkpoint")
        return fresh
    earlier = _summary(path.read_bytes())
    _check_asset_counter(earlier, current)
    if any(earlier.get(key) != fresh[key] for key in ("packet_version", "accelerator", "commit", "limits")):
        raise PacketError("this folder holds a packet from another version or mode; choose a new folder")
    problem = _time_problem(earlier)
    if problem:
        raise PacketError(problem)

    def read(relative: str) -> Optional[bytes]:
        file = output / relative
        return file.read_bytes() if file.is_file() else None

    # A successful run can rebuild its archive without rerunning a stage.
    # Validate every retained file before either reusing it or replacing an archive.
    kept = {name: stage for name, stage in earlier["stages"].items() if name in ACTIVE and not stage["problem"]}
    libraries = _libraries(earlier)
    if kept and libraries is not None:
        fresh["server_libraries_sha256"] = libraries
    if not earlier["passed"]:
        for name, stage in kept.items():
            _check_stage_files(name, stage["result"], read)

    # A restored packet.json can predate the last successful retry. The archive
    # can veto a rollback, but cannot authorize work or add time.
    archive = output / "packet-a.tar.gz"
    if archive.is_file():
        try:
            archived = read_archive(archive)
            if "panel/run.json" in archived and not (output / "panel/run.json").is_file():
                raise PacketError(MISSING_PANEL)
            saved = json.loads(archived["packet.json"])
            _check_asset_counter(saved, current)
            active = saved["active_seconds"]
            finished = {name for name in ACTIVE if name in saved["stages"] and not saved["stages"][name]["problem"]}
            if (any(saved[key] != earlier[key] for key in ("packet_version", "accelerator", "commit"))
                    or type(active) not in (int, float) or not 0 <= active <= earlier["active_seconds"]
                    or (finished and "server_libraries_sha256" in saved and saved["server_libraries_sha256"] != libraries)
                    or not finished.issubset(kept)):
                raise PacketError("packet.json conflicts with the archive. Preserve the folder and check the original checkpoint")
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise PacketError("cannot read the archived checkpoint") from error
    if earlier["passed"]:
        # Only an interrupted packet can have a newer transfer reservation.
        if earlier.get("asset_bytes") != current:
            raise PacketError("the completed packet disagrees with its asset counter")
        _verdict(_archive_files(output), commit)
        return earlier
    # An older checkpoint may omit a speed report that the retry will move
    # aside. Neither a retained stage nor a previous panel attempt can pay for it.
    paid = earlier["active_seconds"] - sum(stage["seconds"] for stage in kept.values())
    if "panel" in kept:
        panel = kept["panel"]["result"]
        times = [attempt["wall_seconds"] for attempt in panel["report"]["attempts"]]
        paid -= _prior_panel_time(panel, times)
    running = earlier["running"]
    for name in ACTIVE:
        if name == "panel" or name in kept or (running and running["name"] == name):
            continue
        stage = earlier["stages"].get(name)
        if stage and "report" in (stage.get("result") or {}):
            # A failed report can itself have bad timing. Its parent already
            # charged the attempt, provided this is still the same report.
            if (output / name / "report.json").is_file():
                _check_stage_files(name, stage["result"], read)
            paid -= stage["seconds"]
        else:
            wall = _check_saved_speed(read(name + "/report.json"), paid)
            paid -= max(wall, stage["seconds"] if stage else 0.0)
    if paid < -CLOCK_ROUNDING:
        raise PacketError("the stage clock does not cover the saved speed time")
    if running and running["name"] in ACTIVE:
        charge = running["seconds"] + HEARTBEAT
        if running["name"] == "panel":
            paid += charge
        else:
            _check_saved_speed(read(running["name"] + "/report.json"), charge)
        earlier["active_seconds"] += charge
    # The panel can checkpoint before the packet does. Both files include
    # earlier attempts, so each must fit the same remaining, already paid time.
    if "panel" not in kept:
        for filename in ("report.json", "run.json"):
            record = _panel_record(output, filename)
            if record is None:
                continue
            times = _panel_times(record, paid + CLOCK_ROUNDING)
            if times is None or sum(times) > paid + CLOCK_ROUNDING:
                raise PacketError("the packet clock does not cover the saved panel time")
    ready = earlier.get("files_ready") is True and _files_present(output, accelerator)
    return {**fresh, "stages": kept, "active_seconds": earlier["active_seconds"], "files_ready": ready}


def _preserve_unfinished(path: Path) -> None:
    number = 1
    while path.with_name("%s.unfinished-%d" % (path.name, number)).exists():
        number += 1
    path.rename(path.with_name("%s.unfinished-%d" % (path.name, number)))


def set_aside(folder: Path) -> None:
    """A timed stage cannot be resumed, so an unfinished one moves out of the way."""
    if folder.is_dir() and any(folder.iterdir()):
        _preserve_unfinished(folder)


def portable(error: BaseException) -> str:
    """What may be sent back about an error. Text from another program stays on this machine."""
    if isinstance(error, (PacketError, StageTimeout)):
        return str(error)
    if isinstance(error, OSError) and not isinstance(error, subprocess.SubprocessError):
        return "system error %s" % errno.errorcode.get(error.errno or 0, type(error).__name__)
    if str(error) == "Another public benchmark run is active.":
        return "another public benchmark run is active; wait for it or stop it, then run this again"
    if isinstance(error, lane.HarnessError):  # fixed wording, then sometimes ": " and another program's output
        return str(error) if str(error).startswith("not started: ") else str(error).split(": ")[0]
    return "unexpected %s" % type(error).__name__


@contextlib.contextmanager
def heartbeat(packet: Dict[str, Any], save: Callable[[], None]) -> Iterator[None]:
    """Keep the time used on disk, so a kill cannot make it free and a break is not charged."""
    started, done = time.monotonic(), threading.Event()

    def beat() -> None:
        while not done.wait(HEARTBEAT):
            packet["running"]["seconds"] = round(time.monotonic() - started, 1)
            save()

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def run(output: Path, accelerator: str, force_failure: Optional[str] = None) -> Dict[str, Any]:
    output = output.resolve()
    commit = command_output("git", "-C", str(ROOT), "rev-parse", "HEAD").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise PacketError("git cannot name this checkout's commit; clone it with git as the same user who runs this")
    if command_output("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no").strip():
        raise PacketError("the checkout has local changes; check out the named commit again")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file_lock(output / ".lock", blocking=False, busy_message="this packet is already running"):
        packet = start_packet(output, accelerator, commit)
        if not packet["passed"]:
            folder = output / "assets"
            if ("asset_bytes" not in packet and not (output / "packet.json").exists()
                    and not any(folder.glob("*.partial"))):
                write_json_atomic(str(folder / "download-bytes.json"), 0, durable=True)
                packet["asset_bytes"] = 0
            run_stages(output, accelerator, packet, force_failure)
        write_archive(output)
    return packet


def run_stages(output: Path, accelerator: str, packet: Dict[str, Any], force_failure: Optional[str]) -> None:
    found: Dict[str, str] = {}

    def save() -> None:
        write_json_atomic(str(output / "packet.json"), packet)

    def work(name: str) -> Dict[str, Any]:
        if name == force_failure:
            raise PacketError("failure forced for a test")
        if name in ACTIVE and packet["active_seconds"] + CAPS[name] > LIMITS["active_seconds"]:
            raise PacketError("not enough active testing time is left for this stage; start again in a new folder")
        if name == "inventory":
            return inventory(accelerator)
        if name == "assets":
            found.update(assets(output, accelerator))
            libraries = lane._libraries_digest(Path(found["server"]))
            if packet.get("server_libraries_sha256", libraries) != libraries:
                raise PacketError("the server libraries changed since the retained measurements")
            packet["server_libraries_sha256"] = libraries
            return {"runtime_id": RUNTIMES[accelerator], "server_sha256": found["server_sha256"], "model_sha256": MODEL["sha256"]}
        if name == "panel":
            return panel(output, found, accelerator)
        set_aside(output / name)
        return short_check(output, found, accelerator, name, {"gpu1": "1", "split": "0,1"}.get(name, "0"))

    for name in STAGES:
        if name in packet["stages"]:
            print("%s ... done earlier" % name, flush=True)
            continue
        print("%s ..." % name, flush=True)
        started, problem, detail = time.monotonic(), None, None
        result: Dict[str, Any] = {}
        packet["running"] = {"name": name, "seconds": 0.0}
        save()
        try:
            with heartbeat(packet, save), time_limit(CAPS[name]):
                result = work(name)
                if name == "inventory":
                    problem = inventory_problem(result) or disk_problem(output, packet["files_ready"])
            problem = problem or stage_problem(name, result, accelerator, found.get("server_sha256"))
            if name == "assets" and not problem:
                # A retry reloads the server. Recheck earlier measurements against
                # that binary before spending the remaining time on another stage.
                for prior in ACTIVE:
                    if prior in packet["stages"] and stage_problem(
                            prior, packet["stages"][prior]["result"], accelerator, found["server_sha256"]):
                        problem = "the retained %s result does not match the current runtime or packet requirements" % prior
                        break
        except (Exception, StageTimeout) as error:  # noqa: BLE001 - any fault must still leave an archive to send back
            problem, detail = portable(error), str(error)
        if name == "assets":
            received = _asset_counter(output / "assets")
            _check_asset_counter(packet, received)
            if received is not None:
                packet["asset_bytes"] = received
        seconds = round(time.monotonic() - started, 1)
        if not problem and seconds > CAPS[name]:
            problem = "the stage took longer than its %d seconds" % CAPS[name]
        packet["active_seconds"] = round(packet["active_seconds"] + (seconds if name in ACTIVE else 0), 1)
        packet["stages"][name] = {"seconds": seconds, "problem": problem, "result": result}
        if not problem and name == "panel":
            try:
                _libraries(packet)
            except PacketError as error:
                problem = packet["stages"][name]["problem"] = str(error)
        if not problem and accelerator == "cuda":
            problem = packet["stages"][name]["problem"] = _gpu_problem(packet["stages"])
        packet["files_ready"] = packet["files_ready"] or (name == "assets" and not problem)
        packet["running"] = None
        if problem:
            packet.update(failed_stage=name, problem=problem)
        save()
        print("   %s in %.0f s" % ("failed: " + problem if problem else "ok", seconds), flush=True)
        if problem:
            if detail and detail != problem:
                (output / "problem.txt").write_text(detail + "\n", encoding="utf-8")
                print("   details, not sent back, are in %s" % (output / "problem.txt"), flush=True)
            return
    packet["problem"] = _time_problem(packet)
    packet["passed"] = packet["problem"] is None
    save()


ARCHIVED = ["packet.json"] + ["%s/report.json" % stage for stage in ACTIVE] + ["panel/rescore.json", "panel/run.json"]


def _archive_files(output: Path) -> Dict[str, bytes]:
    """Reports only, named one by one. Nothing is collected by pattern."""
    return {name: (output / name).read_bytes() for name in ARCHIVED if (output / name).is_file()}


def write_archive(output: Path) -> Path:
    target = output / "packet-a.tar.gz"
    files = _archive_files(output)
    # The checkpoint can disappear after preflight. Check the actual bytes to be sent.
    if "panel/run.json" not in files:
        # A retry can move the whole panel aside, then fail before the lane
        # starts. In that case archive the actual failure so a retry works.
        receipts = "panel/report.json" in files or "panel/rescore.json" in files or (output / "panel/private/server.log").exists()
        if (output / "panel-gpu.json").is_file() or (receipts and target.is_file() and "panel/run.json" in read_archive(target)):
            raise PacketError(MISSING_PANEL)
    # The reports hold no path by design. This is the last check that it stayed so.
    private = {str(path) for place in (output, Path.home(), ROOT, lane.default_cache()) for path in (place, place.resolve()) if len(str(path)) > 2}
    for name, data in files.items():
        if any(text in data.decode("utf-8") for text in private):
            raise PacketError("%s would reveal a local path, so no archive was written" % name)
    files["SHA256SUMS"] = "".join("%s  %s\n" % (hashlib.sha256(data).hexdigest(), name) for name, data in sorted(files.items())).encode()
    unfinished = output / ".packet-a.unfinished"
    with tarfile.open(unfinished, "w:gz") as bundle:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo("packet-a/" + name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    os.replace(unfinished, target)
    return target


def read_archive(archive: Path) -> Dict[str, bytes]:
    files: Dict[str, bytes] = {}
    try:
        with tarfile.open(archive) as bundle:
            for member in bundle:
                name = member.name[len("packet-a/"):]
                if not member.isfile() or member.name != "packet-a/" + name or name not in ARCHIVED + ["SHA256SUMS"] or name in files or member.size > 20_000_000:
                    raise PacketError("unexpected entry in the archive")
                files[name] = bundle.extractfile(member).read()  # type: ignore[union-attr]
    except (tarfile.TarError, EOFError, OSError, zlib.error):
        raise PacketError("the archive is damaged or is not a packet archive") from None
    sums = dict(reversed(line.split("  ", 1)) for line in files.pop("SHA256SUMS", b"").decode().splitlines())
    if sums != {name: hashlib.sha256(data).hexdigest() for name, data in files.items()} or "packet.json" not in files:
        raise PacketError("the archive does not match its digests")
    return files


def verify(archive: Path, commit: Optional[str] = None) -> Dict[str, Any]:
    """Offline check of a returned archive. Applies every acceptance rule again to the raw reports.

    This shows that the reports are complete, consistent and exactly the runs packet A asks
    for. It cannot show who wrote them: the archive is not signed.
    """
    try:
        return {"digests_match": True, **_verdict(read_archive(archive), commit)}
    except (KeyError, TypeError, IndexError, AttributeError, ValueError) as error:
        raise PacketError("the packet summary is missing required parts") from error


def _verdict(files: Mapping[str, bytes], commit: Optional[str]) -> Dict[str, Any]:
    packet = _summary(files["packet.json"])
    _libraries(packet)
    if packet.get("packet_version") != PACKET_VERSION or packet["accelerator"] not in RUNTIMES or packet["limits"] != LIMITS:
        raise PacketError("this is not a packet A archive of this version")
    if not re.fullmatch(r"[0-9a-f]{40}", packet["commit"] or "") or (commit and packet["commit"] != commit):
        raise PacketError("the archive does not come from the expected commit")
    server_sha256 = ((packet["stages"].get("assets") or {}).get("result") or {}).get("server_sha256")
    problems = {}
    for name in STAGES:
        stage = packet["stages"].get(name)
        if stage is None:
            problems[name] = "did not run"
            continue
        result = stage["result"]
        if name in ACTIVE and not stage["problem"]:
            _check_stage_files(name, result, files.get)
        try:
            problem = stage["problem"] or stage_problem(name, result, packet["accelerator"], server_sha256, source_commit=commit)
        except (KeyError, TypeError, IndexError, AttributeError):
            problem = "its report is missing required parts"
        if problem:
            problems[name] = problem
    problem = _time_problem(packet)
    if problem:
        problems["limits"] = problem
    if packet["accelerator"] == "cuda":
        mismatch = _gpu_problem(packet["stages"])
        if mismatch:
            problems["hardware"] = mismatch
    timed = [files[name] for name in ARCHIVED if name.endswith("report.json") and name in files]
    if len(set(timed)) != len(timed):
        problems["reports"] = "two stages have the same report"
    if packet["passed"] != (not problems) or (packet["passed"] and (packet.get("failed_stage") or packet.get("problem"))):
        raise PacketError("the packet's own verdict does not follow from its reports; is this a checkout of the packet's commit? %s" % json.dumps(problems))
    return {"commit": packet["commit"], "accelerator": packet["accelerator"], "passed": packet["passed"],
            "consistent_with_two_gpu_cuda": packet["passed"] and packet["accelerator"] == "cuda", "problems": problems}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    execute = actions.add_parser("run")
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--rehearse-cpu", action="store_true", help="Same steps on a CPU. Never counts as GPU evidence.")
    execute.add_argument("--force-failure", choices=STAGES, help="Fail at this stage, to test the partial archive.")
    check = actions.add_parser("verify")
    check.add_argument("archive", type=Path)
    check.add_argument("--commit", help="The commit the packet was handed over with.")
    args = parser.parse_args(argv)
    try:
        if args.action == "verify":
            outcome = verify(args.archive, args.commit)
            print(json.dumps(outcome, indent=2))
            return 0 if outcome["passed"] else 3
        packet = run(args.output, "cpu" if args.rehearse_cpu else "cuda", args.force_failure)
    except (RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    print("\n%s\nSend back: %s" % ("Packet A passed." if packet["passed"] else "Packet A stopped at %s: %s" % (
        packet["failed_stage"], packet["problem"]), args.output / "packet-a.tar.gz"))
    return 0 if packet["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
