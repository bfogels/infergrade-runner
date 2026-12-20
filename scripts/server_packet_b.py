#!/usr/bin/env python3
"""Server packet B: what real capability tests cost on a Linux machine with two 24 GB GPUs.

  python3 scripts/server_packet_b.py limits
  python3 scripts/server_packet_b.py run --output packet-b
  python3 scripts/server_packet_b.py verify packet-b/packet-b.tar.gz --commit <sha>

Run it after packet A has passed. It measures a small and a strong model on public
benchmarks, one step after the other, for at most 10 hours. A failed step does not stop the
others. The same command again continues and keeps every finished step. The archive holds
reports, digests and a hardware summary. Questions, replies, logs, paths, host name and GPU
serial numbers stay in the output folder on this machine. See docs/server_packet_b.md.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/runner-core/src")]
import server_packet_a as first  # noqa: E402 - shared helpers; packet A itself is not changed
from infergrade import agent_tasks as agent  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade.atomic_json import write_json_atomic  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402

PACKET_VERSION = "infergrade.server_packet_b.experimental_v1"
PacketError = first.PacketError

# What is measured ---------------------------------------------------------------------------

SETUPS: Dict[str, Dict[str, Any]] = {
    "small": {"gpus": "0", "free_mb": 8000, "sampler": {
        "settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
        "source": "https://huggingface.co/XHToken/Spark-X2.6-4B/blob/12ccdad6047e5a42fc84915b73ec854b50b6cba5/README.md"}},
    "strong": {"gpus": "0,1", "free_mb": 18000, "sampler": {
        "settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0},
        "source": "https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md"}}}
MODELS: Dict[str, Dict[str, Any]] = {
    "small": {"label": "spark-x2.6-4b-q4", "file": "Spark-X2.6-4B-Q4_K_M.gguf", "size_bytes": 2600225280,
              "sha256": "4a4bc916769115e091a3c3703b61d68be382845284a5d316657c2b9e9ca32c6a",
              "url": "https://huggingface.co/Xylolabs/Spark-X2.6-4B-GGUF/resolve/51c4cb98f8a6177c32de8b520625a9e566fa5cdd/Spark-X2.6-4B-Q4_K_M.gguf"},
    "strong": {"label": "qwen4-35b-a3b-q4", "file": "Qwen4-35B-A3B-Q4_K_M.gguf", "size_bytes": 37308182816,
               "sha256": "e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7",
               "url": "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-Q4_K_M.gguf"}}
# SciCode plugs in here: name its six-problem panel and both of its steps run. It asks several
# times per problem, so it also needs its own limits in settings(), its container in assets(),
# and a check per reply in text_problem(). Until then both steps are skipped with the reason below.
PANELS: Dict[str, Optional[str]] = {"ifbench": "ifbench-30-v1", "mmlu": "mmlu-pro-28-v1", "bbeh": "bbeh-mini-46-v1", "scicode": None}
UNAVAILABLE, LEFT_OUT = "SciCode is not part of this packet yet", "left out by the owner"
NO_TIME = "not started: only"
# Standard: thinking off and greedy, the same for every model. Native: thinking on, as its makers recommend.
PROTOCOLS = {"standard": "paired_v1", "native": "reference_v1"}
TEXT = ("ifbench", "mmlu", "bbeh")
STEPS: Tuple[str, ...] = (
    *("%s-%s-%s" % (setup, suite, mode) for mode in ("standard", "native") for setup in ("small", "strong") for suite in TEXT),
    "small-scicode-native", "strong-scicode-native", "strong-agent-native", "small-agent-native")

# Hard limits, fixed before any run and shown before anything starts ---------------------------

HOURS, MOST_HOURS = 10, 24  # for the whole packet, downloads included; --hours changes it and is recorded
LIMITS = {"hours": HOURS, "download_bytes": 41_000_000_000, "received_per_file": 1.5, "download_seconds": 7200, "free_disk_gb": {"tools": 8, "agent_tasks": 30},
          "continued_at_most": 2, "seconds_beyond_the_run": 900, "agent_needs_seconds": 3600}
REPLY, CONTEXT = {"standard": 8192, "native": 32768}, {"standard": 24576, "native": 49152}
SECONDS = {"standard": {"ifbench": 1200, "mmlu": 1200, "bbeh": 3600}, "native": {"ifbench": 3600, "mmlu": 3600, "bbeh": 7200, "scicode": 3600}}
AGENT = {"turns_per_task": 100, "output_tokens_per_reply": 16384, "total_output_tokens": 4_000_000, "wall_seconds": 18000,
         "time_multiplier": 1, "free_disk_gb": LIMITS["free_disk_gb"]["agent_tasks"]}
# A CPU is far slower. A rehearsal uses one tiny model for both setups, short replies and one agent task.
REHEARSAL = {"model": first.MODEL, "reply": 24, "context": 8192, "panel_seconds": 900, "task": "log-summary-date-ranges",
             "agent": {"turns_per_task": 2, "output_tokens_per_reply": 64, "total_output_tokens": 20000, "wall_seconds": 900, "time_multiplier": 1, "free_disk_gb": 5}}
ASKED_AT_MOST = {"evalscope": 15, "inspect": 9}  # requests per question, when a server keeps failing
# Ends that are nobody's answer and may be continued. A limit or a stop never is.
_CONTINUE = (None, "a_task_image_could_not_be_fetched", "harness_failed", "server_exited")
PAUSE, GRACE = 30, 180  # seconds before continuing, and for an orderly stop

AGENT_FIELDS = {"report_version", "experimental", "publishable", "state", "stopped_by", "evidence_tier", "benchmark", "identity", "identity_sha256",
                "reported_server", "machine", "docker", "attempts", "wall_seconds", "machine_before", "machine_after", "summary", "trials", "set_aside"}


class OwnerStop(BaseException):
    """Ctrl-C or a kill signal. Not an Exception, so no library can swallow it."""


def model_for(setup: str, accelerator: str) -> Dict[str, Any]:
    return MODELS[setup] if accelerator == "cuda" else REHEARSAL["model"]


def settings(name: str, accelerator: str) -> Dict[str, Any]:
    """What one step asks for, with its limits. The one place for showing, running and verifying."""
    setup, suite, mode = name.split("-")
    real = accelerator == "cuda"
    gpus = len(SETUPS[setup]["gpus"].split(","))
    if suite == "agent":
        limits = dict(AGENT if real else REHEARSAL["agent"])
        tasks = "sample_12" if real else REHEARSAL["task"]
        count = len(agent.chosen_tasks(agent.load_tasks(), tasks))
        return {"gpus": gpus, "tasks": tasks, "items": count, "protocol": PROTOCOLS[mode], "context_tokens": 65536 if real else 20480, "limits": limits,
                "replies": None}  # Terminus 2 asks again for every reply that was cut off, so only tokens, turns and time are limited
    panel = lane.load_panel(PANELS[suite])
    reply, count = REPLY[mode] if real else REHEARSAL["reply"], len(panel["item_ids"])
    return {"gpus": gpus, "panel": PANELS[suite], "items": count, "protocol": PROTOCOLS[mode], "context_tokens": CONTEXT[mode] if real else REHEARSAL["context"],
            "limits": {"output_tokens_per_item": reply, "total_output_tokens": count * reply, "wall_seconds": SECONDS[mode][suite] if real else REHEARSAL["panel_seconds"], "request_timeout_seconds": 1800},
            "replies": count * ASKED_AT_MOST[panel["harness"]]}


def step_seconds(name: str, accelerator: str, used: float = 0.0) -> int:
    """The most time a step may still take, with checking the files and regrading. `used` is what it already took of its own limit."""
    return int(max(0.0, settings(name, accelerator)["limits"]["wall_seconds"] - used)) + LIMITS["seconds_beyond_the_run"]


def seconds_needed(name: str, accelerator: str, used: float = 0.0) -> int:
    """A step starts only if this much time is left. Agent tasks can be continued another night, so part of their time is enough."""
    whole = step_seconds(name, accelerator, used)
    return min(whole, LIMITS["agent_needs_seconds"]) if "-agent-" in name else whole


def unavailable(name: str) -> bool:
    return name.split("-")[1] in PANELS and not PANELS[name.split("-")[1]]


def reason_to_skip(name: str, skip: Sequence[str]) -> Optional[str]:
    if unavailable(name):
        return UNAVAILABLE
    return LEFT_OUT if any(word == name or word in name.split("-") for word in skip) else None


def planned(skip: Sequence[str]) -> List[str]:
    return [name for name in STEPS if not reason_to_skip(name, skip)]


def describe_limits(accelerator: str, skip: Sequence[str], hours: int) -> str:
    """The table shown before anything starts. Every number is a maximum, not an estimate."""
    row_format = "%-24s %-12s %8s %9s %9s %7s %10s"
    lines = [row_format % ("At most", "asks", "requests", "tokens in", "out", "hours", "GPU-hours")]
    steps, hours_in_all, gpu_hours, tokens_out = planned(skip), 0.0, 0.0, 0
    for name in STEPS:
        if name not in steps:
            lines.append("%-24s skipped: %s" % (name, reason_to_skip(name, skip)))
            continue
        asked = settings(name, accelerator)
        limits, requests, taken = asked["limits"], asked["replies"], step_seconds(name, accelerator) / 3600
        lines.append(row_format % (
            name, "%d %s" % (asked["items"], "task(s)" if "tasks" in asked else "questions"), requests or "*",
            "%.1fM" % (requests * (asked["context_tokens"] - limits["output_tokens_per_item"]) / 1e6) if requests else "*",
            "%.2fM" % (limits["total_output_tokens"] / 1e6), "%.1f" % taken, "%.1f" % (taken * asked["gpus"])))
        hours_in_all, gpu_hours, tokens_out = hours_in_all + taken, gpu_hours + taken * asked["gpus"], tokens_out + limits["total_output_tokens"]
    lines.append(row_format % ("whole packet", "", "", "", "%.2fM" % (tokens_out / 1e6), "%.1f" % min(hours, hours_in_all + LIMITS["download_seconds"] / 3600), "%.1f" % min(2 * hours, gpu_hours)))
    if any("-agent-" in name for name in steps):
        asked = settings("strong-agent-native", accelerator)
        lines += ["", "* Agent tasks: %d turns per task. The agent asks again for every reply that was cut off, so requests and tokens in have no limit" % asked["limits"]["turns_per_task"],
                  "  of their own. Tokens out and time stop the step. One request reads at most %d tokens." % (asked["context_tokens"] - asked["limits"]["output_tokens_per_reply"])]
    download, disk = needed_bytes(accelerator, skip)
    lines += ["", "The packet stops after %d hours in all, downloads included, whatever the steps add up to." % hours,
              "Downloads: %.0f GB of pinned files, at most %d hours. With every retry and new start, at most %.0f GB are received for them." % (
                  download / 1e9, LIMITS["download_seconds"] // 3600, download * LIMITS["received_per_file"] / 1e9),
              "Not counted there: the benchmark tools (about 1.5 GB) and the task images (about 2 GB for each agent step). Free disk needed: %.0f GB." % disk,
              "A step that broke off is continued at most %d times. A graded answer is never asked again. No paid service is used." % LIMITS["continued_at_most"]]
    return "\n".join(lines)


# Machine and files ----------------------------------------------------------------------------

def runtime_for(accelerator: str) -> Dict[str, Any]:
    releases = json.loads((ROOT / "runtime/llama_cpp_native_releases.json").read_text())["runtimes"]
    return next(entry for entry in releases if entry["runtime_id"] == first.RUNTIMES[accelerator])


def models_needed(accelerator: str, skip: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """By file name, so a rehearsal fetches its one model once."""
    found = [model_for(setup, accelerator) for setup in SETUPS if any(name.startswith(setup + "-") for name in planned(skip))]
    return {model["file"]: model for model in found}


def needed_bytes(accelerator: str, skip: Sequence[str]) -> Tuple[int, float]:
    """(bytes to download, GB of free disk for everything)."""
    models = sum(model["size_bytes"] for model in models_needed(accelerator, skip).values())
    agents = any("-agent-" in name for name in planned(skip))
    images = (AGENT if accelerator == "cuda" else REHEARSAL["agent"])["free_disk_gb"] if agents else 0
    return models + runtime_for(accelerator)["archive"]["size_bytes"], models / 1e9 + LIMITS["free_disk_gb"]["tools"] + images


def disk_problem(output: Path, accelerator: str, skip: Sequence[str], docker_root: Optional[Path] = None) -> Optional[str]:
    """What earlier attempts already downloaded counts toward the space needed."""
    def size(folder: Path) -> float:
        return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file() and not path.is_symlink()) / 1e9

    needed = needed_bytes(accelerator, skip)[1] - size(output / "assets") - min(3.0, size(lane.default_cache()))
    if shutil.disk_usage(output).free / 1e9 < needed:
        return "less than %d GB of disk is free for the packet" % math.ceil(needed)
    if docker_root:
        while not docker_root.exists():
            docker_root = docker_root.parent
        least = (AGENT if accelerator == "cuda" else REHEARSAL["agent"])["free_disk_gb"]
        if shutil.disk_usage(docker_root).free / 1e9 < least:
            return "less than %d GB of disk is free where Docker keeps its images" % least
    return None


def inventory_problem(found: Mapping[str, Any], output: Path, accelerator: str, skip: Sequence[str]) -> Optional[str]:
    """Everything that would otherwise fail in the middle of the night."""
    problem = first.inventory_problem(found)
    if problem:
        return problem
    steps, docker_root = planned(skip), None
    if not steps:
        return "every step is left out"
    if accelerator == "cuda":
        for setup, wanted in SETUPS.items():
            cards = found["gpus"][:len(wanted["gpus"].split(","))]
            if any(name.startswith(setup + "-") for name in steps) and any(float(gpu["memory.free"]) < wanted["free_mb"] for gpu in cards):
                return "the %s model needs %d MB free on GPU %s; close what uses it, or leave it out with --skip %s" % (setup, wanted["free_mb"], wanted["gpus"], setup)
    if any("-agent-" in name for name in steps):
        hint = "; fix it, or leave the agent tasks out with --skip agent"
        try:
            offered = agent.check_docker(agent.chosen_tasks(agent.load_tasks(), settings("small-agent-native", accelerator)["tasks"]))
            agent.docker("compose", "version")
            docker_root = Path(agent.docker("info", "--format", "{{.DockerRootDir}}"))
            lane._python_for(lane.load_pins()["harnesses"]["harbor"], None)
        except lane.HarnessError as error:
            return first.portable(error) + hint
        except (OSError, ValueError, subprocess.SubprocessError):
            return "Docker does not answer this account" + hint
        if offered["emulated"]:
            return "Docker does not run x86_64 containers itself" + hint
    return disk_problem(output, accelerator, skip, docker_root)


class Traffic:
    """Bytes received for one file, over all tries and all runs in this folder. They are booked on disk before they are read, so a kill cannot make them free."""

    AHEAD = 256 << 20

    def __init__(self, target: Path, size: int) -> None:
        self.path, self.most = target.with_name(target.name + ".received"), int(size * LIMITS["received_per_file"])
        self.used = self.booked = int(self.path.read_text()) if self.path.is_file() else 0

    def book(self, count: int) -> None:
        self.booked = count
        self.path.write_text(str(count))

    def blocks(self, response: Any) -> Iterator[bytes]:
        try:
            while self.used < self.most:
                wanted = min(1 << 20, self.most - self.used)
                if self.used + wanted > self.booked:
                    self.book(min(self.most, self.used + self.AHEAD))
                block = response.read(wanted)
                self.used += len(block)
                if not block:
                    return
                yield block
        finally:
            self.book(self.used)


def fetch(url: str, target: Path, sha256: str, size: int, deadline: float) -> None:
    """A pinned file. A broken connection continues where it stopped, because 37 GB are a lot to start over."""
    if target.is_file() and target.stat().st_size == size and lane._sha256_file(target) == sha256:
        return
    partial, traffic = target.with_suffix(".partial"), Traffic(target, size)
    for attempt in range(8):
        have = partial.stat().st_size if partial.is_file() else 0
        if have == size:
            break
        if size - have > traffic.most - traffic.used:
            raise PacketError("%s would need more traffic than this packet allows: %.1f GB were received for it already" % (target.name, traffic.used / 1e9))
        request = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if 0 < have < size else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("ab" if response.status == 206 else "wb") as handle:
                for block in traffic.blocks(response):
                    if handle.tell() + len(block) > size or time.monotonic() > deadline:
                        raise PacketError("a download was larger or slower than allowed: %s" % target.name)
                    handle.write(block)
        except (OSError, http.client.HTTPException):
            time.sleep(min(30, 2 ** attempt))
    if not partial.is_file() or partial.stat().st_size != size:
        raise PacketError("a download did not finish: %s; run the same command again to continue it" % target.name)
    if lane._sha256_file(partial) != sha256:
        partial.unlink()
        raise PacketError("a download is not the pinned file: %s" % target.name)
    partial.replace(target)


def assets(work: Path, accelerator: str, skip: Sequence[str]) -> Dict[str, Any]:
    """Every file the planned steps need, so nothing but Docker images is fetched later."""
    runtime, deadline = runtime_for(accelerator), time.monotonic() + LIMITS["download_seconds"]
    if needed_bytes(accelerator, skip)[0] > LIMITS["download_bytes"]:
        raise PacketError("the pinned files are larger than this packet allows")
    folder = work / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / (runtime["runtime_id"] + ".tar.gz")
    fetch(runtime["archive"]["url"], archive, runtime["archive"]["sha256"], runtime["archive"]["size_bytes"], deadline)
    server = first.unpack_server(archive, folder / runtime["runtime_id"])
    for model in models_needed(accelerator, skip).values():
        print("   %s, %.1f GB" % (model["file"], model["size_bytes"] / 1e9), flush=True)
        fetch(model["url"], folder / model["file"], model["sha256"], model["size_bytes"], deadline)
    for name in ("evalscope", "inspect"):
        lane.prepare(lane.default_cache(), name=name)
    if any("-agent-" in name for name in planned(skip)):
        agent.fetch_tasks(lane.prepare(lane.default_cache(), name="harbor"), agent.load_tasks()["source"])
    received = sum(int(path.read_text()) for path in folder.glob("*.received"))
    return {"server": str(server), "server_sha256": lane._sha256_file(server), "received_bytes": received}


class Watch(first.GpuWatch):
    """Packet A's memory watch, made for hours: it looks every 5 seconds and keeps its result on disk, so a kill cannot lose it."""

    def __init__(self, path: Path, fresh: bool) -> None:
        super().__init__()
        self.path = path
        if path.is_file() and not fresh:
            self.added_mb = json.loads(path.read_text())

    def _watch(self) -> None:
        while not self._done.wait(5):
            self._sample()

    def _sample(self) -> None:
        super()._sample()
        write_json_atomic(str(self.path), self.added_mb)


# Running one step ------------------------------------------------------------------------------

def request_for(name: str, found: Mapping[str, str], accelerator: str, work: Path) -> Dict[str, Any]:
    setup, _, mode = name.split("-")
    asked, model = settings(name, accelerator), model_for(setup, accelerator)
    request = {"protocol": asked["protocol"], "limits": asked["limits"],
               "model": {"label": model["label"], "path": str(work / "assets" / model["file"]), "sha256": model["sha256"]},
               "server": first.server_request(found, accelerator, asked["context_tokens"])}
    if mode == "native":
        request["sampler"] = SETUPS[setup]["sampler"]
    if "tasks" in asked:
        return {**request, "request_version": agent.REQUEST_VERSION, "tasks": asked["tasks"], "trials": 1}
    return {**request, "request_version": lane.REQUEST_VERSION, "panel": asked["panel"]}


def saved_state(folder: Path) -> Optional[str]:
    """None, "incomplete" or "complete", as the lane itself recorded it."""
    if not (folder / "run.json").is_file():
        return None
    saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    done = (saved.get("state") == "complete" or saved.get("complete") is True) and (folder / "report.json").is_file()
    return "complete" if done else "incomplete"


def used_seconds(folder: Path) -> float:
    """What a step already used of its own limit, as its lane recorded it. An answered one needs only its regrade."""
    state = saved_state(folder)
    if state != "incomplete":
        return math.inf if state else 0.0
    saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    return sum(attempt["wall_seconds"] for attempt in saved["attempts"]) if isinstance(saved["attempts"], list) else saved["wall_seconds"]


def ended(report: Mapping[str, Any]) -> Optional[str]:
    return report["stopped_by"] if "stopped_by" in report else report["attempts"][-1]["outcome"]


def may_continue(report: Mapping[str, Any]) -> bool:
    """Only what broke off. An agent task without a grade gets its one more try; a graded one is never run again."""
    if ended(report) is None:
        return report["summary"]["ungraded"] > report["summary"]["tries_used_up"]
    return ended(report) in _CONTINUE


def measure(work: Path, name: str, found: Mapping[str, str], accelerator: str, clock: Mapping[str, bool]) -> None:
    """Run or continue one step in its own folder. What happened is in its report."""
    setup, suite, _ = name.split("-")
    folder, module = work / name, agent if suite == "agent" else lane
    request, devices = request_for(name, found, accelerator, work), SETUPS[setup]["gpus"] if accelerator == "cuda" else None
    for attempt in range(LIMITS["continued_at_most"] + 1):
        state = saved_state(folder)
        if state == "complete":
            break
        if state is None:
            first.set_aside(folder)
        with Watch(work / (name + ".gpu.json"), fresh=state is None):
            report = first.on_gpus(devices, lambda: module.run(  # noqa: B023 - called at once
                request, folder, lane.default_cache(), resume=state is not None, say=lambda line: print("   " + line, flush=True)))
        if ended(report) == "interrupted":
            raise first.StageTimeout("") if clock["timed_out"] else OwnerStop()
        if report["state"] == "complete" or not may_continue(report) or attempt == LIMITS["continued_at_most"]:
            break
        print("   broke off (%s), continuing" % (ended(report) or "a task without a grade"), flush=True)
        time.sleep(PAUSE)
    if suite != "agent" and saved_state(folder) == "complete" and not (folder / "rescore.json").is_file():
        lane.rescore(folder, lane.default_cache())


@contextlib.contextmanager
def step_clock(seconds: float) -> Iterator[Dict[str, bool]]:
    """Stop a step when its time is up: first in order, like a kill signal, so that it can still write its report, then by force."""
    clock = {"timed_out": False}

    def stop(*_args: Any) -> None:  # while a lane is asking, its own handler is in place instead
        raise first.StageTimeout("") if clock["timed_out"] else OwnerStop()

    def alarm(*_args: Any) -> None:
        if clock["timed_out"]:
            raise first.StageTimeout("")
        clock["timed_out"] = True
        signal.alarm(GRACE)
        signal.raise_signal(signal.SIGTERM)

    before = {number: signal.signal(number, handler) for number, handler in ((signal.SIGINT, stop), (signal.SIGTERM, stop), (signal.SIGALRM, alarm))}
    signal.alarm(max(1, int(seconds)))
    try:
        yield clock
    finally:
        signal.alarm(0)
        for number, handler in before.items():
            signal.signal(number, handler)


# Acceptance: used while running and again on the returned archive ---------------------------------

def placement_problem(name: str, record: Mapping[str, Any], accelerator: str) -> Optional[str]:
    """Weights on exactly the expected GPUs by the server's log, and that much memory in use there by nvidia-smi."""
    if accelerator != "cuda":
        return None
    indices = SETUPS[name.split("-")[0]]["gpus"].split(",")
    weights = {device: size for device, size in record["devices"].items() if re.fullmatch(r"CUDA\d+", device) and size > 0}
    wanted = ["CUDA%d" % n for n in range(len(indices))]
    if sorted(weights) != wanted:
        return "the server log shows model weights on %s, expected %s" % (sorted(weights) or "no GPU", wanted)
    for device, index in zip(wanted, indices):
        if record["gpu_memory_added_mb"].get(index, 0) < 0.9 * weights[device]:
            return "nvidia-smi did not show the model's weights on GPU %s" % index
    return None


def text_fields() -> Set[str]:
    """Exactly what the benchmark lane of this checkout writes. The lane's own code decides whether `observed` has to be there, never the report."""
    return first.PANEL_FIELDS | ({"observed"} if hasattr(lane, "public_harness_evidence") else set())


def _whole(value: Any, least: int = 0) -> bool:
    return type(value) is int and value >= least


def question_is_sound(item: Mapping[str, Any], metrics: Sequence[str], cap: int) -> bool:
    """One answered question with real measurements, whose fields agree with each other."""
    return (first._positive(item["output_tokens"], item["input_tokens"]) and item["output_tokens"] <= cap and item["finish_reason"] in lane._ANSWERED
            and (item["seconds"] is None or first._positive(item["seconds"]))
            and item["hit_token_cap"] is (item["finish_reason"] == "max_tokens" or item["output_tokens"] >= cap)
            and set(item["scores"]) == set(metrics)
            and all(type(score) in (int, float) and (score in (0, 1) or (metric in lane._CONTINUOUS and 0 < score < 1)) for metric, score in item["scores"].items())
            and type(item["empty_answer"]) is bool and type(item["inline_think_tag"]) is bool and _whole(item["reasoning_characters"])
            and not (item["empty_answer"] and item["inline_think_tag"]) and re.fullmatch(r"[0-9a-f]{64}", item["reply_sha256"]) is not None
            and (item["empty_answer"] or item["reply_sha256"] != hashlib.sha256(b"").hexdigest()))


def regrade_agrees(report: Mapping[str, Any], regrade: Mapping[str, Any], metrics: Sequence[str], has_scorer: bool) -> bool:
    """The second grading is of this report, and every count and list of differences in it says the same."""
    graders = ("harness_regrade", "authors_scorer") if has_scorer else ("harness_regrade",)
    wanted = {"rescore_version": lane.RESCORE_VERSION, "identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report), "items": len(report["items"]),
              "model_server_used": False, "harness_regrade_identical": True, "authors_scorer_identical": True if has_scorer else None,
              "authors_scorer_commit": lane.load_pins()["scorers"]["ifbench"]["commit"] if has_scorer else None}
    if {key: regrade.get(key) for key in wanted} != wanted or set(regrade["metrics"]) != set(metrics):
        return False
    for metric, again in regrade["metrics"].items():
        passed = report["summary"]["scores"][metric]["passed"]
        if again["run"] != passed or any(again[grader + "_mismatches"] != [] for grader in graders) or (has_scorer and again["authors_scorer"] != passed):
            return False
    return True


def text_problem(name: str, report: Mapping[str, Any], regrade: Mapping[str, Any], accelerator: str, server_sha256: Optional[str]) -> Optional[str]:
    setup, _, mode = name.split("-")
    asked, model, panel = settings(name, accelerator), model_for(setup, accelerator), lane.load_panel(PANELS[name.split("-")[1]])
    identity, items, limits = report["identity"], report["items"], asked["limits"]
    request = request_for(name, {"server": "", "server_sha256": server_sha256 or ""}, accelerator, Path())
    started_with = lane.server_command({"model": {**request["model"], "path": "<model>"}, "server": {**request["server"], "binary": "<llama-server>"}}, identity["port"])
    del request["server"]["binary"]
    # Made by the lane itself, so it also names the code files that this panel's run depends on. The packet keeps no list of its own.
    wanted = lane._identity(request, panel, identity["harness"], identity["port"])
    given = {**identity, "server": {key: value for key, value in identity["server"].items() if key != "beside_binary_sha256"}}
    if given["runner"] != wanted["runner"] or identity["harness"]["lock_sha256"] != lane.load_pins()["harnesses"][panel["harness"]]["lock_sha256"]:
        return "another version of the code or the harness wrote this report"
    shown = {"report_version": lane.REPORT_VERSION, "experimental": True, "publishable": False, "model_label": model["label"], "requested_server": {"arguments": started_with}}
    if given != wanted or {key: report[key] for key in shown} != shown or report["identity_sha256"] != lane._digest(identity):
        return "this is not the run the packet asks for"
    problem = first._server_problem(report["reported_server"], accelerator, asked["context_tokens"], 1)
    if problem:
        return problem
    metrics = lane.METRICS[panel["benchmark"]]
    if [item["item_id"] for item in items] != panel["item_ids"] or any(item["status"] != "graded" or not item["model_reply"] for item in items):
        return "not every question was answered and graded"
    if not all(question_is_sound(item, metrics, limits["output_tokens_per_item"]) for item in items) or any(
            item["stratum"] != stratum for item, stratum in zip(items, panel.get("strata") or [])):
        return "a question has no valid measurements, or they contradict each other"
    thinking = {"requested": "on" if mode == "native" else "off", "verdict": lane.reasoning_verdict(report["reported_server"], report["summary"])}
    if not first._same(lane.summarize(items, metrics), report["summary"]) or report["thinking"] != thinking:
        return "the summary does not match its questions"
    problem = lane.public_harness_evidence.observed_problem(report, metrics, lane._CONTINUOUS) if "observed" in text_fields() else None
    if problem:
        return problem
    wall = sum(attempt["wall_seconds"] for attempt in report["attempts"])
    if report["attempts"][-1]["outcome"] != "finished" or not 0 < wall <= limits["wall_seconds"] + 5 or sum(item["seconds"] or 0 for item in items) > wall + 5:
        return "its times do not add up"
    logged = [attempt.get("server_logged") for attempt in report["attempts"]]  # a killed attempt left none
    if report["attempts"][-1]["server"] != report["reported_server"] or (None not in logged and (
            sum(each["output_tokens"] for each in logged) < report["summary"]["output_tokens"] or sum(each["generations"] for each in logged) < len(items))):
        return "the server's own log does not account for every reply"
    return None if regrade_agrees(report, regrade, metrics, panel["benchmark"] == "ifbench") else "a regrade is missing or disagrees"


def task_is_sound(row: Mapping[str, Any], turns: int) -> bool:
    """One graded task with real measurements. The server cannot have written less than the agent received."""
    return (type(row["passed"]) is bool and row["ending"] in ("finished", "out_of_time") and _whole(row["turns"], 1) and row["turns"] <= turns
            and all(row[part] is None or _whole(row[part]) for part in ("input_tokens", "output_tokens")) and _whole(row["unreadable_replies"])
            and _whole(row["server_output_tokens"], 0 if row["ending"] == "out_of_time" else 1) and row["server_output_tokens"] >= (row["output_tokens"] or 0)
            and all(row[part] is None or (type(row[part]) in (int, float) and row[part] >= 0) for part in ("agent_seconds", "setup_seconds", "test_seconds")))


def agent_problem(name: str, report: Mapping[str, Any], accelerator: str, server_sha256: Optional[str]) -> Optional[str]:
    asked, pins, identity, limits = settings(name, accelerator), agent.load_tasks(), report["identity"], settings(name, accelerator)["limits"]
    request = request_for(name, {"server": "", "server_sha256": server_sha256 or ""}, accelerator, Path())
    request["model"], request["server"] = ({key: value for key, value in request[part].items() if key not in ("path", "binary")} for part in ("model", "server"))
    shown = {"report_version": agent.REPORT_VERSION, "experimental": True, "publishable": False, "stopped_by": None, "benchmark": pins["benchmark"]}
    if {key: report[key] for key in shown} != shown or identity["request"] != request or identity["tasks_sha256"] != lane._digest(pins) \
            or report["identity_sha256"] != lane._digest(identity):
        return "this is not the run the packet asks for"
    guard = lane._resources() / "agent_tasks/network-guard.yaml"
    if identity["runner"]["code_sha256"] != [lane._sha256_file(Path(module.__file__)) for module in (agent, lane)] or identity["guard_sha256"] != lane._sha256_file(guard) \
            or identity["harness"]["lock_sha256"] != lane.load_pins()["harnesses"]["harbor"]["lock_sha256"]:
        return "another version of the code or the harness wrote this report"
    problem = first._server_problem(report["reported_server"], accelerator, asked["context_tokens"], 1)
    if problem:
        return problem
    if report["docker"]["emulated"] is not False or report["docker"]["architecture"] not in ("x86_64", "amd64"):
        return "the tasks did not run on x86_64 itself"
    if accelerator == "cuda" and report["machine"]["visible_gpus"] != SETUPS[name.split("-")[0]]["gpus"]:
        return "the tasks ran with other GPUs than this step uses"
    trials, summary = report["trials"], report["summary"]
    if sorted((row["task"], row["trial"]) for row in trials) != sorted((task["name"], 0) for task in agent.chosen_tasks(pins, asked["tasks"])) \
            or any(row["status"] != "graded" for row in trials):
        return "not every task was run and graded"
    again = [(row["task"], row["trial"]) for row in report["set_aside"]]  # first tries that ended without a grade
    if any(row["status"] == "graded" for row in report["set_aside"]) or not set(again) <= {(row["task"], row["trial"]) for row in trials} or len(set(again)) != len(again):
        return "a try was set aside that should have counted"
    if not all(task_is_sound(row, limits["turns_per_task"]) for row in trials):
        return "a task has no valid measurements, or they contradict each other"
    extra = {key: summary[key] for key in ("interrupted_tries", "unlogged_tokens_at_most")}
    if any(type(value) is not int or value < 0 for value in extra.values()) or not first._same({**agent.summarize(trials, asked["items"], report["set_aside"]), **extra}, summary):
        return "the summary does not match its tasks"
    if summary["server_output_tokens"] + extra["unlogged_tokens_at_most"] > limits["total_output_tokens"]:
        return "more output tokens were used than allowed"
    if not 0 < report["wall_seconds"] <= limits["wall_seconds"] + 60 or sum(task_seconds(row) or 0 for row in trials) > report["wall_seconds"] + 60:
        return "its times do not add up"
    return None


def step_problem(name: str, record: Mapping[str, Any], report: Optional[Mapping[str, Any]], regrade: Optional[Mapping[str, Any]], accelerator: str,
                 server_sha256: Optional[str]) -> Optional[str]:
    """Why a step does not count as measured, or None."""
    if report is None:
        return "it left no report"
    is_agent = "-agent-" in name
    if set(report) != (AGENT_FIELDS if is_agent else text_fields()):
        return "its report does not have the expected fields"
    if report["state"] != "complete":
        return "the run is incomplete (%s)" % (ended(report) or "a task has no grade")
    if report["evidence_tier"] != "managed_local_run":
        return "the server was not managed by Runner"
    return placement_problem(name, record, accelerator) or (agent_problem(name, report, accelerator, server_sha256) if is_agent else text_problem(
        name, report, regrade or {}, accelerator, server_sha256))


# Cost and forecast ---------------------------------------------------------------------------------

def task_seconds(row: Mapping[str, Any]) -> Optional[float]:
    """Setup, work and tests of one agent task. Unknown as soon as one part is."""
    parts = [row["setup_seconds"], row["agent_seconds"], row["test_seconds"]]
    return None if None in parts else round(sum(parts), 1)


def spread(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """A missing value ranks as the largest, so it can only make a step look more expensive, and it leaves no total."""
    known = sorted(value for value in values if value is not None)
    ranked = known + [math.inf] * (len(values) - len(known))
    found = {"median": statistics.median(ranked), "p95": ranked[math.ceil(0.95 * len(ranked)) - 1], "total": sum(ranked)}
    return {**{key: round(value, 1) if value < math.inf else None for key, value in found.items()}, "missing": len(values) - len(known)}


def cost(name: str, report: Mapping[str, Any]) -> Dict[str, Any]:
    """What one measured step cost, beside what it achieved."""
    if "-agent-" in name:
        rows, summary = report["trials"], report["summary"]
        return {"tasks": len(rows), "passed": summary["passed"], "passed_in_time": summary["passed_in_time"], "out_of_time": summary["out_of_time"],
                "unreadable_replies": summary["unreadable_replies"], "tries_interrupted_or_run_again": summary["interrupted_tries"] + summary["run_again"],
                "seconds_per_task": spread([task_seconds(row) for row in rows]), "output_tokens_per_task": spread([row["server_output_tokens"] for row in rows]),
                "wall_seconds": report["wall_seconds"]}
    items, metric = report["items"], lane.METRICS[lane.load_panel(report["identity"]["panel_id"])["benchmark"]][0]
    correct = [item for item in items if item["scores"][metric] == 1]
    finished = sum(not item["hit_token_cap"] and not item["empty_answer"] for item in correct)
    seconds = spread([item["seconds"] for item in items])
    return {"questions": len(items), "correct": len(correct), "correct_and_finished": finished, "cut_off": report["summary"]["hit_token_cap"],
            "empty_answers": report["summary"]["empty_answers"], "thinking": report["thinking"],
            "seconds_per_question": seconds, "output_tokens_per_question": spread([item["output_tokens"] for item in items]),
            "seconds_per_correct_and_finished": round(seconds["total"] / finished, 1) if finished and seconds["total"] else None}


_T95 = {12: 2.201, 28: 2.052}  # Student's t, 95%, for the two sample sizes a forecast is made from


def project(values: Sequence[float], more: int, known: float = 0.0) -> Dict[str, float]:
    """The total for `more` further cases like the measured ones. A rough 95% range: costs are skewed and the samples small."""
    mean, width = statistics.mean(values), _T95[len(values)] * statistics.stdev(values) * math.sqrt(1 / len(values) + 1 / more) * more
    return {"expected": known + mean * more, "low": known + max(0.0, mean * more - width), "high": known + mean * more + width}


def _scaled(totals: Mapping[str, float], by: float, digits: int) -> Dict[str, float]:
    return {key: round(value * by, digits) for key, value in totals.items()}


def forecast_agent(name: str, report: Mapping[str, Any]) -> Dict[str, Any]:
    """All 30 reference tasks, of which the 12 measured ones are part."""
    rows, pins = report["trials"], agent.load_tasks()
    times = [task_seconds(row) for row in rows]
    if None in times:
        return {"withheld": "the time of %d tasks is not known" % times.count(None)}
    rest = max(0.0, report["wall_seconds"] - sum(times)) / len(times)  # images, server start, tries that were repeated
    times = [value + rest for value in times]
    tokens, gpus = [row["server_output_tokens"] for row in rows], settings(name, "cuda")["gpus"]
    hours = _scaled(project(times, 30 - len(times), sum(times)), 1 / 3600, 2)
    worst = sum(task["agent_seconds"] for task in agent.chosen_tasks(pins, "sample_30")) + 30 * statistics.mean(
        [value - row["agent_seconds"] for value, row in zip(times, rows)])
    return {"hours": hours, "gpu_hours": _scaled(hours, gpus, 2), "output_tokens": _scaled(project(tokens, 30 - len(tokens), sum(tokens)), 1, 0),
            "hours_if_every_task_used_all_its_time": round(worst / 3600, 2)}


def forecast_matched(name: str, report: Mapping[str, Any]) -> Dict[str, Any]:
    """1,000 other MMLU-Pro questions, each asked in four runs: Q8, Q4, a low-bit control and Q4 again."""
    items, summary = report["items"], report["summary"]
    missing = sum(item["seconds"] is None for item in items)
    if missing:
        return {"withheld": "the time of %d questions is not known" % missing}
    if report["thinking"]["requested"] == "off" and summary["items_with_reasoning"]:
        return {"withheld": "the model kept thinking although it was switched off"}
    if summary["hit_token_cap"] > 0.1 * len(items):
        return {"withheld": "over 10% of the replies were cut off, so such a comparison would get no verdict at this limit"}
    questions, gpus = len(lane.load_panel("mmlu-pro-compare-1000-v1")["item_ids"]), settings(name, "cuda")["gpus"]
    hours = _scaled(project([item["seconds"] for item in items], questions), 4 / 3600, 1)
    return {"questions": questions, "runs": 4, "hours": hours, "gpu_hours": _scaled(hours, gpus, 1),
            "output_tokens": _scaled(project([item["output_tokens"] for item in items], questions), 4, 0)}


def forecast(reports: Mapping[str, Mapping[str, Any]], accelerator: str) -> Dict[str, Any]:
    """From measured steps only. What was not measured is withheld, never filled in."""
    if accelerator != "cuda":
        return {"withheld": "a rehearsal on a CPU says nothing about cost"}

    def make(name: str, build: Callable[[str, Mapping[str, Any]], Dict[str, Any]]) -> Dict[str, Any]:
        return build(name, reports[name]) if name in reports else {"withheld": "%s was not measured" % name}

    result: Dict[str, Any] = {"basis": "Rough. 95% ranges from 12 tasks or 28 questions. Assumes the other files of a model are as fast as the measured one; a Q8 file is slower."}
    for setup in SETUPS:
        tasks = make("%s-agent-native" % setup, forecast_agent)
        both = {"tasks": 30, "runs": 2, **{key: _scaled(tasks[key], 2, 2) for key in ("hours", "gpu_hours", "output_tokens")}} if "hours" in tasks else tasks
        result[setup] = {"agent_tasks_30": tasks, "matched_comparison": {
            "standard": make("%s-mmlu-standard" % setup, forecast_matched), "native": make("%s-mmlu-native" % setup, forecast_matched), "agent_tasks": both}}
    return result


# Packet --------------------------------------------------------------------------------------------

def start_packet(output: Path, accelerator: str, commit: str, hours: Optional[int]) -> Dict[str, Any]:
    """A new packet, or the earlier one with its steps and the time it already used.

    `hours` is the total for this folder. Left out, an earlier packet keeps its own. A total may be lower than what
    is used already. Then nothing more starts, and `highest_hours` still shows what the time was used under.
    """
    fresh: Dict[str, Any] = {"packet_version": PACKET_VERSION, "accelerator": accelerator, "rehearsal": accelerator != "cuda", "commit": commit, "limits": LIMITS,
                             "hours": hours or HOURS, "highest_hours": hours or HOURS, "inventory": None, "assets": None, "steps": {}, "running": None, "spent_seconds": 0.0, "problem": None,
                             "passed": False, "cost": {}, "forecast": None}
    path = output / "packet.json"
    if not path.is_file():
        return fresh
    earlier = json.loads(path.read_text(encoding="utf-8"))
    if any(earlier.get(key) != fresh[key] for key in ("packet_version", "accelerator", "commit", "limits")):
        raise PacketError("this folder holds a packet from another version or mode; choose a new folder")
    if earlier["running"]:  # killed in the middle: that time was used
        earlier["spent_seconds"] += earlier["running"]["seconds"] + first.HEARTBEAT
    total = earlier["hours"] if hours is None else hours
    return {**fresh, "hours": total, "highest_hours": max(total, earlier["highest_hours"]),
            **{key: earlier[key] for key in ("inventory", "assets", "steps", "spent_seconds", "problem")}}


def measured(record: Optional[Mapping[str, Any]]) -> bool:
    return bool(record) and not record["problem"] and not record["skipped"]


def evidence(work: Path, name: str) -> Dict[str, Any]:
    """What a step left behind, finished or not."""
    def digest(file: str) -> Optional[str]:
        return lane._sha256_file(work / name / file) if (work / name / file).is_file() else None

    gpu = work / (name + ".gpu.json")
    return {"devices": first.devices_used(work / name / "private/server.log"), "gpu_memory_added_mb": json.loads(gpu.read_text()) if gpu.is_file() else {},
            "report_sha256": digest("report.json"), "rescore_sha256": digest("rescore.json")}


def run(output: Path, accelerator: str, hours: Optional[int] = None, skip: Sequence[str] = (), force_failure: Optional[str] = None) -> Dict[str, Any]:
    output = output.resolve()
    commit = first.command_output("git", "-C", str(ROOT), "rev-parse", "HEAD").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise PacketError("git cannot name this checkout's commit; clone it with git as the same user who runs this")
    if first.command_output("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no").strip():
        raise PacketError("the checkout has local changes; check out the named commit again")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file_lock(output / ".lock", blocking=False, busy_message="this packet is already running"):
        packet = start_packet(output, accelerator, commit, hours)
        print(describe_limits(accelerator, skip, packet["hours"]) + "\n", flush=True)
        run_steps(output, packet, skip, force_failure)
        conclude(packet, lambda file: _load(output / file))
        write_json_atomic(str(output / "packet.json"), packet)
        write_archive(output)
    return packet


def run_steps(output: Path, packet: Dict[str, Any], skip: Sequence[str], force_failure: Optional[str]) -> None:
    accelerator, found = packet["accelerator"], {}

    def save() -> None:
        write_json_atomic(str(output / "packet.json"), packet)

    def left() -> float:
        return max(0.0, packet["hours"] * 3600 - packet["spent_seconds"])

    def fits(name: str) -> bool:
        return left() >= seconds_needed(name, accelerator, used_seconds(output / name))

    def timed(name: str, most: float, work: Callable[[Mapping[str, bool]], None]) -> Tuple[Optional[str], float, bool]:
        """(problem, seconds, whether the owner asked to stop). The time used is saved while it runs."""
        print("%s ..." % name, flush=True)
        started, problem, detail, stopped, clock = time.monotonic(), None, None, False, {"timed_out": False}
        packet["running"] = {"name": name, "seconds": 0.0}
        save()
        try:
            with first.heartbeat(packet, save), step_clock(min(most, left())) as clock:
                if name == force_failure:
                    raise PacketError("failure forced for a test")
                work(clock)
        except (Exception, first.StageTimeout, OwnerStop, KeyboardInterrupt) as error:  # noqa: BLE001 - any fault must still leave an archive to send back
            detail = str(error)
            stopped = not clock["timed_out"] and (isinstance(error, (OwnerStop, KeyboardInterrupt)) or detail.startswith("interrupted"))
            if stopped:
                problem = "stopped by the owner"
            elif clock["timed_out"]:
                problem = "the packet's %d hours were used up" % packet["hours"] if left() <= most else "the step took longer than its %d seconds" % most
            else:
                problem = first.portable(error)
        seconds = round(time.monotonic() - started, 1)
        packet["spent_seconds"], packet["running"] = round(packet["spent_seconds"] + seconds, 1), None
        if detail and detail != problem:
            with (output / "problems.txt").open("a", encoding="utf-8") as handle:
                handle.write("%s: %s\n" % (name, detail))
            print("   details, not sent back, are in %s" % (output / "problems.txt"), flush=True)
        return problem, seconds, stopped

    def prepare(name: str, most: float, work: Callable[[], Dict[str, Any]]) -> bool:
        def keep(_clock: Mapping[str, bool]) -> None:
            packet[name] = work()
            if name == "inventory":
                problem = inventory_problem(packet[name], output, accelerator, skip)
                if problem:
                    raise PacketError(problem)

        problem, seconds, _ = timed(name, most, keep)
        packet["problem"] = "%s: %s" % (name, problem) if problem else None
        save()
        print("   %s in %.0f s" % ("failed: " + problem if problem else "ok", seconds), flush=True)
        return not problem

    def fetched() -> Dict[str, Any]:
        found.update(assets(output, accelerator, skip))
        return {"runtime_id": first.RUNTIMES[accelerator], "server_sha256": found["server_sha256"], "received_bytes": found["received_bytes"]}

    remaining = [name for name in planned(skip) if not measured(packet["steps"].get(name))]
    if not remaining:
        packet["problem"] = None  # nothing is left that would need the machine
    elif not any(map(fits, remaining)):
        print("%.1f of %d hours are used, and no step fits into the rest. Nothing is started; what is here stays as it is." % (packet["spent_seconds"] / 3600, packet["hours"]), flush=True)
    elif not (prepare("inventory", 300, lambda: first.inventory(accelerator)) and prepare("assets", LIMITS["download_seconds"], fetched)):
        return
    for name in STEPS:
        record = packet["steps"].get(name)
        if measured(record):
            print("%s ... done earlier" % name, flush=True)
        elif name not in remaining:
            failed = record and record["problem"] and not record["problem"].startswith(NO_TIME)
            if not failed and (output / name).is_dir():  # killed in the middle, so nothing else is on record
                packet["steps"][name] = {**evidence(output, name), "skipped": None, "seconds": 0.0, "problem": "started, and left out before it was finished"}
            elif not failed:  # what was tried and failed stays on record as failed
                packet["steps"][name] = {"skipped": reason_to_skip(name, skip), "problem": None, "seconds": 0.0}
            print("%s ... skipped: %s" % (name, reason_to_skip(name, skip)), flush=True)
        else:
            before = record["seconds"] if record else 0.0
            if not fits(name):
                print("%s ... no time: %d minutes are left" % (name, left() // 60), flush=True)
                if not record or not record["problem"] or (record["problem"].startswith(NO_TIME) and not record["seconds"]):  # what a step already left behind stays on record
                    packet["steps"][name] = {**evidence(output, name), "skipped": None, "seconds": before, "problem": NO_TIME + " %d minutes of the packet's time were left" % (left() // 60)}
                save()
                continue
            problem, seconds, stopped = timed(name, step_seconds(name, accelerator, used_seconds(output / name)), lambda clock: measure(output, name, found, accelerator, clock))  # noqa: B023
            record = {**evidence(output, name), "skipped": None, "seconds": round(before + seconds, 1)}
            record["problem"] = problem or checked(name, record, lambda file: _load(output / name / file), accelerator, found["server_sha256"])  # noqa: B023
            packet["steps"][name] = record
            print("   %s in %.0f s, %.1f of %d hours used" % ("failed: " + record["problem"] if record["problem"] else "ok", seconds, packet["spent_seconds"] / 3600, packet["hours"]), flush=True)
            if stopped:
                return
        save()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def checked(name: str, record: Mapping[str, Any], load: Callable[[str], Any], accelerator: str, server_sha256: Optional[str]) -> Optional[str]:
    try:
        return step_problem(name, record, load("report.json"), load("rescore.json"), accelerator, server_sha256)
    except (KeyError, TypeError, IndexError, AttributeError, ValueError):
        return "its report is missing required parts"


def conclude(packet: Dict[str, Any], load: Callable[[str], Any]) -> None:
    """The verdict, the cost of each measured step and the forecast, all from the reports alone."""
    reports = {name: load(name + "/report.json") for name in STEPS if measured(packet["steps"].get(name))}
    packet["cost"] = {name: cost(name, report) for name, report in reports.items()}
    packet["forecast"] = forecast(reports, packet["accelerator"])
    packet["passed"] = bool(reports) and not packet["problem"] and all(name in packet["steps"] and not packet["steps"][name]["problem"] for name in STEPS)


# Archive -------------------------------------------------------------------------------------------

ARCHIVED = ["packet.json"] + ["%s/%s" % (name, file) for name in STEPS for file in ("report.json", "rescore.json")]


def write_archive(output: Path) -> Path:
    """Reports only, named one by one. Nothing is collected by pattern."""
    files = {name: (output / name).read_bytes() for name in ARCHIVED if (output / name).is_file()}
    # The reports hold no path by design. This is the last check that it stayed so.
    private: Set[str] = {str(path) for place in (output, Path.home(), ROOT, lane.default_cache()) for path in (place, place.resolve()) if len(str(path)) > 2}
    for name, data in files.items():
        if any(text in data.decode("utf-8") for text in private):
            raise PacketError("%s would reveal a local path, so no archive was written" % name)
    files["SHA256SUMS"] = "".join("%s  %s\n" % (hashlib.sha256(data).hexdigest(), name) for name, data in sorted(files.items())).encode()
    target, unfinished = output / "packet-b.tar.gz", output / ".packet-b.unfinished"
    with tarfile.open(unfinished, "w:gz") as bundle:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo("packet-b/" + name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    os.replace(unfinished, target)
    return target


def read_archive(archive: Path) -> Dict[str, bytes]:
    files: Dict[str, bytes] = {}
    try:
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                name = member.name[len("packet-b/"):]
                if not member.isfile() or member.name != "packet-b/" + name or name not in ARCHIVED + ["SHA256SUMS"] or name in files or member.size > 20_000_000:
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

    This shows that the reports are complete, consistent and exactly the runs packet B asks
    for. It cannot show who wrote them: the archive is not signed.
    """
    files = read_archive(archive)
    try:
        return _verdict(files, json.loads(files["packet.json"]), commit)
    except (KeyError, TypeError, IndexError, AttributeError, ValueError):
        raise PacketError("the packet summary is missing required parts") from None


def _verdict(files: Mapping[str, bytes], packet: Mapping[str, Any], commit: Optional[str]) -> Dict[str, Any]:
    if packet.get("packet_version") != PACKET_VERSION or packet["accelerator"] not in first.RUNTIMES or packet["limits"] != LIMITS \
            or packet["rehearsal"] != (packet["accelerator"] != "cuda") or not _whole(packet["hours"], 1) or not _whole(packet["highest_hours"], packet["hours"]) or packet["highest_hours"] > MOST_HOURS:
        raise PacketError("this is not a packet B archive of this version")
    if not re.fullmatch(r"[0-9a-f]{40}", packet["commit"] or "") or (commit and packet["commit"] != commit):
        raise PacketError("the archive does not come from the expected commit")
    accelerator, problems, skipped = packet["accelerator"], {}, {}
    load = lambda name: json.loads(files[name]) if name in files else None  # noqa: E731
    again = {**packet, "steps": {}}
    for name in STEPS:
        record = packet["steps"].get(name)
        if record is None:
            problems[name] = "did not run"
            continue
        for key, file in (("report_sha256", "report.json"), ("rescore_sha256", "rescore.json")):
            path = "%s/%s" % (name, file)
            if record.get(key) != (hashlib.sha256(files[path]).hexdigest() if path in files else None):
                raise PacketError("the %s of %s differs from the packet summary" % (file, name))
        if record["skipped"]:
            if record["skipped"] != (UNAVAILABLE if unavailable(name) else LEFT_OUT) or record["problem"] or record.get("report_sha256"):
                raise PacketError("%s is marked as skipped, and that cannot be right" % name)
            skipped[name] = record["skipped"]
            again["steps"][name] = record
            continue
        problem = record["problem"] or checked(name, record, lambda file: load("%s/%s" % (name, file)), accelerator, (packet["assets"] or {}).get("server_sha256"))  # noqa: B023
        again["steps"][name] = {**record, "problem": problem}
        if problem:
            problems[name] = problem
    if packet["problem"]:
        problems["packet"] = packet["problem"]
    received = (packet["assets"] or {}).get("received_bytes", 0)
    if not _whole(received) or received > needed_bytes(accelerator, [])[0] * LIMITS["received_per_file"]:
        problems["traffic"] = again["problem"] = "more was downloaded than allowed"
    ready = {"accelerator": (packet["inventory"] or {}).get("accelerator"), "runtime_id": (packet["assets"] or {}).get("runtime_id")}
    if any(measured(record) for record in again["steps"].values()) and (ready != {"accelerator": accelerator, "runtime_id": first.RUNTIMES[accelerator]}
                                                                       or (accelerator == "cuda" and len(packet["inventory"]["gpus"]) < 2)):
        problems["packet"] = again["problem"] = "the machine or the server file is not the one its steps need"
    seconds = sum(record["seconds"] for record in packet["steps"].values())
    if not seconds - 1 <= packet["spent_seconds"] <= packet["highest_hours"] * 3600 + GRACE + 60:
        problems["time"] = again["problem"] = "the packet took longer than allowed, or its time does not add up"
    conclude(again, load)
    if packet["passed"] != again["passed"] or not first._same(packet["cost"], again["cost"]) or not first._same(packet["forecast"], again["forecast"]):
        raise PacketError("the packet's own verdict, cost or forecast does not follow from its reports; is this a checkout of the packet's commit? %s" % json.dumps(problems))
    done = [name for name in STEPS if measured(again["steps"].get(name))]
    return {"digests_match": True, "commit": packet["commit"], "accelerator": accelerator, "passed": again["passed"], "measured": done, "skipped": skipped, "problems": problems,
            "consistent_with_two_gpu_cuda": again["passed"] and accelerator == "cuda" and any(name.startswith("strong-") for name in done),
            "hours_used": round(packet["spent_seconds"] / 3600, 2), "cost": again["cost"], "forecast": again["forecast"]}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    show = actions.add_parser("limits", help="Show every step and its limits, and start nothing.")
    execute = actions.add_parser("run")
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--force-failure", choices=("inventory", "assets", *STEPS), help="Fail at this step, to test the partial archive.")
    words = sorted({word for name in STEPS for word in (name, *name.split("-"))})
    for action in (show, execute):
        action.add_argument("--skip", nargs="+", default=[], choices=words, metavar="STEP", help="Leave out a step, or all steps with this word: small, strong, standard, native, ifbench, mmlu, bbeh, scicode, agent.")
        action.add_argument("--hours", type=int, choices=range(1, MOST_HOURS + 1), metavar="N", help="The most time for everything, counting all runs in this folder. Default: what the folder had before, or %d." % HOURS)
        action.add_argument("--rehearse-cpu", action="store_true", help="Same steps with a tiny model on a CPU. Never counts as GPU evidence.")
    check = actions.add_parser("verify")
    check.add_argument("archive", type=Path)
    check.add_argument("--commit", help="The commit the packet was handed over with.")
    args = parser.parse_args(argv)
    try:
        if args.action == "verify":
            outcome = verify(args.archive, args.commit)
            print(json.dumps(outcome, indent=2))
            return 0 if outcome["passed"] else 3
        accelerator = "cpu" if args.rehearse_cpu else "cuda"
        if args.action == "limits":
            print(describe_limits(accelerator, args.skip, args.hours or HOURS))
            return 0
        packet = run(args.output, accelerator, args.hours, args.skip, args.force_failure)
    except (RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    print("\n" + json.dumps({"cost": packet["cost"], "forecast": packet["forecast"]}, indent=2))
    failed = {name: record["problem"] for name, record in packet["steps"].items() if record["problem"]}
    print("\nPacket B %s" % ("passed." if packet["passed"] else "is not complete: %s" % (packet["problem"] or failed or "steps are missing")))
    if not packet["passed"]:
        print("Finished steps are kept. The same command continues the rest.")
    print("Send back: %s" % (args.output / "packet-b.tar.gz"))
    return 0 if packet["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
