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
from infergrade import public_harness as lane  # noqa: E402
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
PANEL_FIELDS = SHARED_FIELDS | {"identity", "identity_sha256", "requested_server", "thinking", "summary", "items", "attempts", "native_logs"}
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


def download(url: str, target: Path, sha256: str, size: int, deadline: float) -> None:
    if target.is_file() and target.stat().st_size == size and lane._sha256_file(target) == sha256:
        return
    partial, digest, done = target.with_suffix(".partial"), hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as handle:
        for block in iter(lambda: response.read(1 << 20), b""):
            done += len(block)
            if done > size or time.monotonic() > deadline:
                raise PacketError("a download was larger or slower than allowed: %s" % target.name)
            digest.update(block)
            handle.write(block)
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


def assets(work: Path, accelerator: str) -> Dict[str, str]:
    releases = json.loads((ROOT / "runtime/llama_cpp_native_releases.json").read_text())["runtimes"]
    runtime = next(entry for entry in releases if entry["runtime_id"] == RUNTIMES[accelerator])
    if runtime["archive"]["size_bytes"] + MODEL["size_bytes"] > LIMITS["download_bytes"]:
        raise PacketError("the pinned files are larger than this packet allows")
    folder, deadline = work / "assets", time.monotonic() + LIMITS["download_seconds"]
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / (RUNTIMES[accelerator] + ".tar.gz")
    download(runtime["archive"]["url"], archive, runtime["archive"]["sha256"], runtime["archive"]["size_bytes"], deadline)
    download(MODEL["url"], folder / MODEL["file"], MODEL["sha256"], MODEL["size_bytes"], deadline)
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


def panel(work: Path, found: Mapping[str, str], accelerator: str) -> Dict[str, Any]:
    folder = work / "panel"
    request = {"request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1",
               "model": {"label": MODEL["label"], "path": found["model"], "sha256": MODEL["sha256"]},
               "server": server_request(found, accelerator, 8192),
               "limits": panel_limits(accelerator)}
    state = json.loads((folder / "run.json").read_text())["state"] if (folder / "run.json").is_file() else None
    measured = work / "panel-gpu.json"
    if state == "complete" and measured.is_file():  # answered earlier; only the regrade is left
        report, added = json.loads((folder / "report.json").read_text()), json.loads(measured.read_text())
    else:
        if state != "incomplete":
            set_aside(folder)
        with GpuWatch() as watch:
            report = on_gpus("0" if accelerator == "cuda" else None, lambda: lane.run(
                request, folder, lane.default_cache(), resume=state == "incomplete", say=lambda line: print("   " + line)))
        added = watch.added_mb
        write_json_atomic(str(measured), added)
    regrade = lane.rescore(folder, lane.default_cache()) if report["state"] == "complete" else None
    return {"report": report, "regrade": regrade, "devices": devices_used(folder / "private/server.log"), "gpu_memory_added_mb": added}


def _asked_server(accelerator: str, server_sha256: Optional[str], context: int) -> Dict[str, Any]:
    asked = server_request({"server": "", "server_sha256": server_sha256 or ""}, accelerator, context)
    return {key: value for key, value in asked.items() if key != "binary"}


def _server_problem(seen: Optional[Mapping[str, Any]], accelerator: str, context: int, slots: int) -> Optional[str]:
    """What llama-server said about itself."""
    seen = seen or {}
    if not str(seen.get("build")).startswith("b13368-") or not seen.get("chat_template_sha256") \
            or (seen.get("context_tokens_per_slot"), seen.get("slots")) != (context, slots):
        return "the server's own report does not match the pinned build and settings"
    if accelerator == "cuda" and not (seen.get("gpu_layers_total") and seen.get("gpu_layers_offloaded") == seen["gpu_layers_total"]):
        return "the server did not report every layer on the GPU"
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


def _hardware_problem(name: str, report: Mapping[str, Any], accelerator: str) -> Optional[str]:
    """What the run says it ran on has to fit the stage."""
    if report["engine"] != "llama.cpp":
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


def _speed_problem(name: str, report: Mapping[str, Any], accelerator: str, server_sha256: Optional[str]) -> Optional[str]:
    load, asked = check_load(accelerator, name), report.get("request") or {}
    wanted = {"workload": "short-chat-30-v1", "load": {"concurrency": load["levels"], "requests_per_level": load["requests"]},
              "reply": {"max_tokens": load["tokens"], "thinking": False}, "limits": {"wall_seconds": load["wall"], "request_timeout_seconds": 60},
              "model": {"label": MODEL["label"], "sha256": MODEL["sha256"]}, "slots": max(load["levels"]), "first_answer_target_ms": 2000}
    wanted["body"] = perf.request_body({"reply": wanted["reply"]})
    wanted["server"] = _asked_server(accelerator, server_sha256, 4096)
    if report.get("report_version") != perf.REPORT_VERSION or {key: asked.get(key) for key in wanted} != wanted:
        return "this is not the run the packet asks for"
    pin = lane.load_pins()["harnesses"]["aiperf"]
    if (report["client"] or {}).get("lock_sha256") != pin["lock_sha256"] or any((report["runner"] or {}).get(key) != lane._sha256_file(Path(module.__file__))
                                                                                  for key, module in (("performance_sha256", perf), ("card_readings_sha256", card_readings))):
        return "another version of the code or the load generator wrote this report"
    if report["workload_sha256"] != lane.load_panel(perf.WORKLOADS["short-chat-30-v1"])["rows_sha256"] or not report["sampler_confirmed_by_server_log"]:
        return "the workload or the sampler is not the expected one"
    problem = _hardware_problem(name, report, accelerator) or _cards_problem(name, report, accelerator) or _server_problem(report["reported_server"], accelerator, 4096, max(load["levels"]))
    if problem:
        return problem
    if [level["concurrency"] for level in report["levels"]] != load["levels"]:
        return "a load level is missing"
    for level in report["levels"]:
        rows, summary = level["requests"], level["summary"]
        if [row["request"] for row in rows] != list(range(load["requests"])) or any(row["outcome"] != "answered" for row in rows):
            return "not every request was answered"
        if not all(_positive(*(row.get(key) for key in ("tokens", "first_token_ms", "first_answer_ms", "total_ms", "started_ns"))) and row["ended_ns"] > row["started_ns"]
                   and row["first_token_ms"] - perf.CLOCK_TOLERANCE_MS <= row["first_answer_ms"] <= row["total_ms"] + perf.CLOCK_TOLERANCE_MS
                   and row["tokens"] <= load["tokens"] and row["finish_reason"] in ("stop", "length") for row in rows):
            return "a request has no valid measurements"
        if not _positive(summary["seconds_to_drain"], report["wall_seconds"]) or summary["seconds_to_drain"] > report["wall_seconds"] \
                or not _same(perf.summarize(rows, 2000, False, summary["seconds_to_drain"]), summary):
            return "a summary does not match its requests"
    return None


def _panel_problem(result: Mapping[str, Any], accelerator: str, server_sha256: Optional[str]) -> Optional[str]:
    report, regrade, pinned = result["report"], result["regrade"] or {}, lane.load_panel("ifbench-30-v1")
    identity, items, limits = report.get("identity") or {}, report.get("items") or [], panel_limits(accelerator)
    wanted = {"request_version": lane.REQUEST_VERSION, "protocol": "paired_v1", "sampler": None, "limits": limits, "panel_id": "ifbench-30-v1",
              "panel_sha256": lane._digest(pinned), "model": {"label": MODEL["label"], "sha256": MODEL["sha256"]},
              "generation": lane.generation_config({"protocol": "paired_v1", "limits": limits})}
    server = {key: value for key, value in (identity.get("server") or {}).items() if key != "beside_binary_sha256"}
    if (report.get("report_version") != lane.REPORT_VERSION or {key: identity.get(key) for key in wanted} != wanted
            or server != _asked_server(accelerator, server_sha256, 8192) or report.get("identity_sha256") != lane._digest(identity)):
        return "this is not the run the packet asks for"
    code = lane._digest([lane._sha256_file(Path(name)) for name in (lane.__file__, lane.inspect_log.__file__)])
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
    if report["attempts"][-1]["outcome"] != "finished" or not _positive(*(attempt["wall_seconds"] for attempt in report["attempts"][-1:])):
        return "the panel's last attempt did not finish"
    passed = {name: report["summary"]["scores"][name]["passed"] for name in metrics}
    if (regrade.get("identity_sha256") != report["identity_sha256"] or regrade.get("items") != len(items) or not regrade.get("harness_regrade_identical")
            or not regrade.get("authors_scorer_identical") or any(
                (regrade["metrics"][name]["run"], regrade["metrics"][name]["authors_scorer"]) != (passed[name], passed[name]) for name in metrics)):
        return "a regrade is missing or disagrees"
    return None


def stage_problem(name: str, result: Mapping[str, Any], accelerator: str, server_sha256: Optional[str] = None) -> Optional[str]:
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
    return _panel_problem(result, accelerator, server_sha256) if name == "panel" else _speed_problem(name, report, accelerator, server_sha256)


def start_packet(output: Path, accelerator: str, commit: Optional[str]) -> Dict[str, Any]:
    """A new packet, or the earlier one with its finished stages and the time it already used."""
    fresh: Dict[str, Any] = {"packet_version": PACKET_VERSION, "accelerator": accelerator, "rehearsal": accelerator != "cuda", "commit": commit,
                             "limits": LIMITS, "files_ready": False, "stages": {}, "running": None, "active_seconds": 0.0, "passed": False, "failed_stage": None, "problem": None}
    path = output / "packet.json"
    if not path.is_file():
        return fresh
    earlier = json.loads(path.read_text(encoding="utf-8"))
    if any(earlier.get(key) != fresh[key] for key in ("packet_version", "accelerator", "commit", "limits")):
        raise PacketError("this folder holds a packet from another version or mode; choose a new folder")
    if earlier["passed"]:
        return earlier
    if earlier["running"] and earlier["running"]["name"] in ACTIVE:  # killed in the middle: that time was used
        earlier["active_seconds"] += earlier["running"]["seconds"] + HEARTBEAT
    # Keep finished stages, but look at the machine and the files again.
    kept = {name: stage for name, stage in earlier["stages"].items() if name in ACTIVE and not stage["problem"]}
    return {**fresh, "stages": kept, "active_seconds": earlier["active_seconds"], "files_ready": earlier["files_ready"]}


def set_aside(folder: Path) -> None:
    """A timed stage cannot be resumed, so an unfinished one moves out of the way."""
    if folder.is_dir() and any(folder.iterdir()):
        number = 1
        while folder.with_name("%s.unfinished-%d" % (folder.name, number)).exists():
            number += 1
        folder.rename(folder.with_name("%s.unfinished-%d" % (folder.name, number)))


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
        except (Exception, StageTimeout) as error:  # noqa: BLE001 - any fault must still leave an archive to send back
            problem, detail = portable(error), str(error)
        seconds = round(time.monotonic() - started, 1)
        packet["active_seconds"] = round(packet["active_seconds"] + (seconds if name in ACTIVE else 0), 1)
        packet["stages"][name] = {"seconds": seconds, "problem": problem, "result": result}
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
    if packet["active_seconds"] > LIMITS["active_seconds"]:
        packet["problem"] = "active testing took longer than allowed"
    else:
        packet["passed"] = True
    save()


ARCHIVED = ["packet.json"] + ["%s/report.json" % stage for stage in ACTIVE] + ["panel/rescore.json", "panel/run.json"]


def write_archive(output: Path) -> Path:
    """Reports only, named one by one. Nothing is collected by pattern."""
    files = {name: (output / name).read_bytes() for name in ARCHIVED if (output / name).is_file()}
    # The reports hold no path by design. This is the last check that it stayed so.
    private = {str(path) for place in (output, Path.home(), ROOT, lane.default_cache()) for path in (place, place.resolve()) if len(str(path)) > 2}
    for name, data in files.items():
        if any(text in data.decode("utf-8") for text in private):
            raise PacketError("%s would reveal a local path, so no archive was written" % name)
    files["SHA256SUMS"] = "".join("%s  %s\n" % (hashlib.sha256(data).hexdigest(), name) for name, data in sorted(files.items())).encode()
    target, unfinished = output / "packet-a.tar.gz", output / ".packet-a.unfinished"
    with tarfile.open(unfinished, "w:gz") as bundle:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo("packet-a/" + name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    os.replace(unfinished, target)
    return target


def verify(archive: Path, commit: Optional[str] = None) -> Dict[str, Any]:
    """Offline check of a returned archive. Applies every acceptance rule again to the raw reports.

    This shows that the reports are complete, consistent and exactly the runs packet A asks
    for. It cannot show who wrote them: the archive is not signed.
    """
    files: Dict[str, bytes] = {}
    try:
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                name = member.name[len("packet-a/"):]
                if not member.isfile() or member.name != "packet-a/" + name or name not in ARCHIVED + ["SHA256SUMS"] or name in files or member.size > 20_000_000:
                    raise PacketError("unexpected entry in the archive")
                files[name] = bundle.extractfile(member).read()  # type: ignore[union-attr]
    except (tarfile.TarError, EOFError, OSError, zlib.error):
        raise PacketError("the archive is damaged or is not a packet archive") from None
    sums = dict(reversed(line.split("  ", 1)) for line in files.pop("SHA256SUMS", b"").decode().splitlines())
    if sums != {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}:
        raise PacketError("the archive does not match its digests")
    packet = json.loads(files["packet.json"])
    if packet.get("packet_version") != PACKET_VERSION or packet["accelerator"] not in RUNTIMES or packet["limits"] != LIMITS \
            or packet["rehearsal"] != (packet["accelerator"] != "cuda"):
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
            for key, file in (("report", "report.json"), ("regrade", "rescore.json")):
                if key in result and json.loads(files.get("%s/%s" % (name, file), b"null")) != result[key]:
                    raise PacketError("the %s %s differs from the packet summary" % (name, key))
        try:
            problem = stage["problem"] or stage_problem(name, result, packet["accelerator"], server_sha256)
        except (KeyError, TypeError, IndexError, AttributeError):
            problem = "its report is missing required parts"
        if problem:
            problems[name] = problem
    if not packet["active_seconds"] <= LIMITS["active_seconds"] or packet["active_seconds"] < sum(
            stage["seconds"] for name, stage in packet["stages"].items() if name in ACTIVE) - 1:
        problems["limits"] = "active testing took longer than allowed, or its time does not add up"
    timed = [files[name] for name in ARCHIVED if name.endswith("report.json") and name in files]
    if len(set(timed)) != len(timed):
        problems["reports"] = "two stages have the same report"
    if packet["passed"] != (not problems):
        raise PacketError("the packet's own verdict does not follow from its reports; is this a checkout of the packet's commit? %s" % json.dumps(problems))
    return {"digests_match": True, "commit": packet["commit"], "accelerator": packet["accelerator"], "passed": packet["passed"],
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
