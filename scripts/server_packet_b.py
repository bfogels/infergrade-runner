#!/usr/bin/env python3
"""Server packet B: what real capability tests cost on a Linux machine with two 24 GB GPUs.

  python3 scripts/server_packet_b.py limits
  python3 scripts/server_packet_b.py run --output packet-b
  python3 scripts/server_packet_b.py verify packet-b/packet-b.tar.gz --commit <sha>

Run it after packet A has passed. One command measures a small and a strong model on public
benchmarks, one step after the other, within 10 hours. A failed step does not stop the others.
The same command again continues and keeps every finished step. The archive is written after
every step. It holds reports, digests and a hardware summary. Questions, replies, logs, paths,
host name and GPU serial numbers stay in the output folder on this machine.
See docs/server_packet_b.md.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import stat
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
from infergrade import agent_protocol, agent_tasks as agent  # noqa: E402
from infergrade import measurement_provenance as provenance  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_evidence as observed  # noqa: E402
from infergrade.atomic_json import write_json_atomic  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402

PACKET_VERSION = "infergrade.server_packet_b.experimental_v1"
PacketError = first.PacketError

# What is measured ---------------------------------------------------------------------------

# `weights_mb` is the least the server must put on the GPUs, in MiB. It is the sum of the
# model's layers in the pinned file's own tensor list, rounded down. Left out, because
# llama.cpp may keep them elsewhere: embeddings, the output matrix and the strong model's
# extra layer for speculative decoding.
SETUPS: Dict[str, Dict[str, Any]] = {
    "small": {
        "gpus": "0", "free_mb": 8000, "weights_mb": 2200, "weights_mb_per_card": 2200,
        "sampler": {
            "settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
            "source": "https://huggingface.co/XHToken/Spark-X2.6-4B/blob/"
                      "12ccdad6047e5a42fc84915b73ec854b50b6cba5/README.md"}},
    "strong": {
        "gpus": "0,1", "free_mb": 18000, "weights_mb": 19500, "weights_mb_per_card": 4800,
        "sampler": {
            "settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
            "source": "https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/blob/"
                      "10fbf86fed7ecee4a061f8b499a618f46001cac1/README.md"}}}
MODELS: Dict[str, Dict[str, Any]] = {
    "small": {
        "label": "spark-x2.6-4b-q4", "file": "Spark-X2.6-4B-Q4_K_M.gguf", "size_bytes": 2600225280,
        "sha256": "4a4bc916769115e091a3c3703b61d68be382845284a5d316657c2b9e9ca32c6a",
        "url": "https://huggingface.co/Xylolabs/Spark-X2.6-4B-GGUF/resolve/"
               "51c4cb98f8a6177c32de8b520625a9e566fa5cdd/Spark-X2.6-4B-Q4_K_M.gguf"},
    "strong": {
        "label": "ornith-1.5-35b-a3b-q4", "file": "Ornith-1.5-35B-Q4_K_M.gguf", "size_bytes": 21713463040,
        "sha256": "42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f",
        "url": "https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/"
               "12393612fd4f730ff5aadc23e9b8f9648aa49ceb/Ornith-1.5-35B-Q4_K_M.gguf"}}
PANELS = {"ifbench": "ifbench-30-v1", "mmlu": "mmlu-pro-28-v1", "bbeh": "bbeh-mini-46-v1"}
# Standard: thinking off and greedy, the same for every model. Native: thinking on, as its makers recommend.
PROTOCOLS = {"standard": "paired_v1", "native": "reference_v1"}


def _panels(setup: str, mode: str) -> Tuple[str, ...]:
    return tuple("%s-%s-%s" % (setup, suite, mode) for suite in PANELS)


# The agent tasks of the strong model are the main purpose, so they come before everything long.
FIRST_NIGHT = (*_panels("small", "standard"), *_panels("strong", "standard"), "strong-agent-native")
SECOND_NIGHT = (*_panels("small", "native"), *_panels("strong", "native"), "small-agent-native")
STEPS = FIRST_NIGHT + SECOND_NIGHT

# Hard limits, fixed before any run and shown before anything starts ---------------------------

HOURS, MOST_HOURS = 10, 48  # for the whole folder, downloads included
LIMITS = {
    "hours": HOURS, "inventory_seconds": 300, "tools_seconds": 1200, "model_download_seconds": 10800,
    "received_per_file": 1.5, "tools_traffic_gb": 8, "agent_step_traffic_gb": 20, "free_disk_gb": {"tools": 8, "agent_tasks": 30},
    "continued_at_most": 2, "seconds_beyond_the_run": 300, "agent_needs_seconds": 3600}
# At this speed or faster, the first night fits even if every step, the model check included, takes its whole limit:
# 300 s inventory + 1,200 s tools and runtime + 900 s check + 29,100 s steps leave 4,500 s for 25.1 GB.
NEEDED_MBIT = 45
REPLY, CONTEXT = {"standard": 8192, "native": 32768}, {"standard": 24576, "native": 49152}
# With thinking on, even 46 replies of full length end in time at 95 tokens per second.
SECONDS = {
    "small-standard": {"ifbench": 900, "mmlu": 900, "bbeh": 1800},
    "strong-standard": {"ifbench": 900, "mmlu": 900, "bbeh": 3600},
    "small-native": {"ifbench": 7200, "mmlu": 7200, "bbeh": 10800},
    "strong-native": {"ifbench": 10800, "mmlu": 10800, "bbeh": 16200}}
AGENT = {
    "turns_per_task": 100, "output_tokens_per_reply": 16384, "total_output_tokens": 4_000_000,
    "wall_seconds": 18000, "time_multiplier": 1, "free_disk_gb": LIMITS["free_disk_gb"]["agent_tasks"],
    "traffic_gb": LIMITS["agent_step_traffic_gb"]}
# A CPU is far slower. A rehearsal uses one tiny model for both setups, short replies and one agent task.
REHEARSAL = {
    "model": first.MODEL, "reply": 24, "context": 8192, "panel_seconds": 900, "task": "log-summary-date-ranges",
    # Rehearsal settings only, never the real night's: the step's limit must exceed the task's own (900 s for the
    # agent, 900 s for its tests, and its setup), so that a slow machine ends with a graded "out of time" task
    # instead of a step cut off in the middle. Replies of 64 tokens make the agent ask again and again: GitHub's
    # machines have used 1,150 to 6,406 server tokens on this one task.
    "agent": {"turns_per_task": 2, "output_tokens_per_reply": 64, "total_output_tokens": 40000,
              "wall_seconds": 2100, "time_multiplier": 1, "free_disk_gb": 5, "traffic_gb": 5,
              # GitHub's runners state no card speed. The rehearsal says what it assumes instead of the 10 Gbit/s.
              "assumed_mbit": 100}}
TOOLS_AHEAD = 1_500_000_000  # booked before the tools are installed, because pip does not say how far it is
ASKED_AT_MOST = {"evalscope": 15, "inspect": 9}  # requests per question, when a server keeps failing
# Ends that are nobody's answer and may be continued. A limit or a stop never is.
_CONTINUE = (None, "a_task_image_could_not_be_fetched", "the_network_guard_image_could_not_be_fetched", "harness_failed", "server_exited")
# A killed attempt can lose the reply it was writing, which the server logged all the same. The panel's token
# budget has room for this many. Before an attempt could lose one more, the step starts again from the beginning.
LOST_REPLIES = 3
PAUSE, GRACE = 30, 180  # seconds before continuing, and for an orderly stop
TOOLS_COUNTER = "tools.traffic"
PREPARE = ("PYTHONPATH={src} python3 -m infergrade.cli public-benchmark prepare",
           "PYTHONPATH={src} python3 -m infergrade.cli agent-tasks prepare")
LEFT_OUT, LATER = "left out by the owner", "belongs to the second night"
NOT_STARTED = "not started: "
LIBRARY_MISMATCH = "the server libraries differ from the packet runtime"
LATE_RESULT = "finished after the time limit and cannot count in this folder"

AGENT_FIELDS = {
    "report_version", "experimental", "publishable", "state", "stopped_by", "evidence_tier", "benchmark", "agent", "protocol", "identity",
    "identity_sha256", "reported_server", "machine", "docker", "attempts", "wall_seconds", "machine_before",
    "machine_after", "summary", "traffic", "trials", "set_aside"}


class OwnerStop(BaseException):
    """Ctrl-C or a kill signal. Not an Exception, so no library can swallow it."""


def model_for(setup: str, accelerator: str) -> Dict[str, Any]:
    return MODELS[setup] if accelerator == "cuda" else REHEARSAL["model"]


def settings(name: str, accelerator: str) -> Dict[str, Any]:
    """What one step asks for, with its limits. The one place for showing, running and verifying."""
    setup, suite, mode = name.split("-")
    real = accelerator == "cuda"
    asked: Dict[str, Any] = {"gpus": len(SETUPS[setup]["gpus"].split(",")), "protocol": PROTOCOLS[mode]}
    if suite == "agent":
        tasks = "sample_12" if real else REHEARSAL["task"]
        return {**asked, "tasks": tasks, "items": len(agent.chosen_tasks(agent.load_tasks(), tasks)),
                "context_tokens": 65536 if real else 20480, "limits": dict(AGENT if real else REHEARSAL["agent"]),
                "requests": None}  # Terminus 2 asks again for every reply that was cut off
    panel = lane.load_panel(PANELS[suite])
    reply, count = REPLY[mode] if real else REHEARSAL["reply"], len(panel["item_ids"])
    seconds = SECONDS["%s-%s" % (setup, mode)][suite] if real else REHEARSAL["panel_seconds"]
    return {**asked, "panel": PANELS[suite], "items": count,
            "context_tokens": CONTEXT[mode] if real else REHEARSAL["context"],
            "limits": {"output_tokens_per_item": reply, "total_output_tokens": (count + LOST_REPLIES) * reply,
                       "wall_seconds": seconds, "request_timeout_seconds": 1800},
            "requests": count * ASKED_AT_MOST[panel["harness"]]}


def step_seconds(name: str, accelerator: str, used: float = 0.0) -> int:
    """The most time a step may still take, with checking the files and regrading.

    `used` is what it already took of its own limit.
    """
    rest = settings(name, accelerator)["limits"]["wall_seconds"] - used
    return int(max(0.0, rest)) + LIMITS["seconds_beyond_the_run"]


def seconds_needed(name: str, accelerator: str, used: float = 0.0) -> int:
    """A step starts only if this much time is left. Agent tasks can be continued, so part of their time is enough."""
    whole = step_seconds(name, accelerator, used)
    return min(whole, LIMITS["agent_needs_seconds"]) if "-agent-" in name else whole


def reason_to_skip(name: str, skip: Sequence[str], second_night: bool, attended: bool) -> Optional[str]:
    if any(word == name or word in name.split("-") for word in skip):
        return LEFT_OUT
    if name in SECOND_NIGHT and not second_night:
        return LATER
    return None


def planned(skip: Sequence[str], second_night: bool = True, attended: bool = False) -> List[str]:
    return [name for name in STEPS if not reason_to_skip(name, skip, second_night, attended)]


def describe_limits(accelerator: str, skip: Sequence[str], hours: int, second_night: bool, attended: bool = False) -> str:
    """Show file limits separately from estimated transfers for supervised operations."""
    row = "%-25s %-12s %8s %9s %8s %6s %9s"
    lines = [row % ("At most", "asks", "requests", "tokens in", "out", "hours", "GPU-hours")]
    allowed = attended or accelerator == "cpu"  # explicit, small CPU rehearsal
    steps = planned(skip, second_night, allowed)
    for name in STEPS:
        if name not in steps:
            lines.append("%-25s %s" % (name, reason_to_skip(name, skip, second_night, allowed)))
            continue
        asked = settings(name, accelerator)
        limits, requests, taken = asked["limits"], asked["requests"], step_seconds(name, accelerator) / 3600
        read = "*"
        if requests:
            read = "%.1fM" % (requests * (asked["context_tokens"] - limits["output_tokens_per_item"]) / 1e6)
        lines.append(row % (
            name, "%d %s" % (asked["items"], "task(s)" if "tasks" in asked else "questions"), requests or "*", read,
            "%.2fM" % (limits["total_output_tokens"] / 1e6), "%.1f" % taken, "%.1f" % (taken * asked["gpus"])))
    download, disk = needed_bytes(accelerator, steps)
    if any("-agent-" in name for name in steps):
        asked = settings("strong-agent-native", accelerator)
        lines += [
            "",
            "* Agent tasks: %d turns per task. The agent asks again for every reply that was cut off, so requests"
            % asked["limits"]["turns_per_task"],
            "  and tokens in have no limit of their own. Tokens out, time and traffic stop the step."]
    agents = sum("-agent-" in name for name in steps)
    files = download * LIMITS["received_per_file"] / 1e9
    lines += [
        "",
        "Everything stops after %d hours in all, downloads included." % hours,
        "TRAFFIC: at most %.2f GB of model and server file data (%.0f GB if nothing breaks off), retries included."
        % (math.ceil(files * 100) / 100, download / 1e9)]
    unlisted = cards_problem("strong-agent-native", accelerator) if agents else None
    if unlisted:
        lines += [
            "AGENT TASKS WILL NOT RUN HERE: %s, so nothing bounds what" % unlisted,
            "  could pass after a stop. Measure the agent steps on a machine whose cards can be listed, or add --skip agent."]
    elif agents:
        allowance = settings("strong-agent-native", accelerator)["limits"]["traffic_gb"]
        stop, beyond = agent_stop("strong-agent-native", accelerator)
        if stop < beyond:
            lines += [
                "AGENT TASKS WILL NOT RUN HERE: this machine's network cards are rated %d Mbit/s together, so %.1f GB"
                % (settings("strong-agent-native", accelerator)["limits"].get("assumed_mbit") or agent.rated_mbit(), beyond / 1e9),
                "  could pass after a stop, more than the %d GB allowance leaves. Nothing on this machine changes that;"
                % allowance,
                "  measure the agent steps on a machine whose cards are rated %d Mbit/s or less together, or add --skip agent."
                % fastest_card_for_agents(allowance)]
        else:
            lines += [
                "Agent tasks: at most %d GB of task traffic per agent step, images included. The counters are read"
                % allowance,
                "at least every %.0f s and removing a task takes up to %.0f s, so up to %.1f GB can pass after the stop;"
                % (agent.MAX_GAP, agent.CUT_SECONDS, math.ceil(beyond / 1e8) / 10),
                "  each step therefore stops at %.2f GB: %s." % (max(0, stop) / 1e9, overshoot_text(
                    settings("strong-agent-native", accelerator)["limits"].get("assumed_mbit") or agent.rated_mbit()))]
    lines.append("The benchmark tools must be installed before the night (see the guide); their installers retry on their own.")
    lines += [
        "Free disk needed: %d GB." % math.ceil(disk),
        "YOUR CONNECTION SHOULD MANAGE %d Mbit/s (%.0f GB in %.0f minutes). The speed is measured with the first"
        % (NEEDED_MBIT, download / 1e9, download * 8 / NEEDED_MBIT / 60e6),
        "files, a few minutes after the start, and you are told if it is too slow.",
        "A step that broke off is continued at most %d times by itself. No paid service is used."
        % LIMITS["continued_at_most"]]
    return "\n".join(lines)


# Machine and files ----------------------------------------------------------------------------

def overshoot_text(mbit: int) -> str:
    """The most that can pass beyond the stop, rounded up: both directions at the card's rated speed."""
    return "at most %.1f GB, both directions at the %.0f Mbit/s your plugged-in network cards are rated for together%s" % (
        math.ceil(agent.overshoot_bytes(mbit) / 1e8) / 10, mbit, "" if mbit != agent.ASSUMED_MBIT else " (or assumed, if none says)")


CARD_TOO_FAST = "this machine's network cards are"


def fastest_card_for_agents(allowance_gb: int) -> int:
    """The highest combined rated speed at which at least half the agent allowance is left before the stop."""
    return int(allowance_gb * 10**9 / 2 * 8 / 1e6 / (2 * (agent.MAX_GAP + agent.CUT_SECONDS)))


def agent_stop(name: str, accelerator: str) -> Tuple[int, int]:
    """(bytes at which the agent step stops, bytes that can pass beyond that). The two add up to the allowance.
    Raises if this machine's cards cannot be listed (`cards_problem`)."""
    limits = settings(name, accelerator)["limits"]
    beyond = agent.overshoot_bytes(limits.get("assumed_mbit") or agent.rated_mbit())
    return limits["traffic_gb"] * 10**9 - beyond, beyond


def cards_problem(name: str, accelerator: str) -> Optional[str]:
    """Why no speed is known for this machine's network cards, or None. Without one the agent steps cannot start,
    and that must not stop anything else."""
    try:
        agent_stop(name, accelerator)
    except lane.HarnessError as error:
        return str(error)
    return None


def runtime_for(accelerator: str) -> Dict[str, Any]:
    releases = json.loads((ROOT / "runtime/llama_cpp_native_releases.json").read_text())["runtimes"]
    return next(entry for entry in releases if entry["runtime_id"] == first.RUNTIMES[accelerator])


def _model_sizes(accelerator: str, steps: Sequence[str]) -> Dict[str, int]:
    """Count the CPU rehearsal's shared model just once."""
    setups = {name.split("-")[0] for name in steps}
    return {model_for(setup, accelerator)["file"]: model_for(setup, accelerator)["size_bytes"] for setup in setups}


def _pinned_sizes(accelerator: str) -> Dict[str, int]:
    runtime = runtime_for(accelerator)
    return {**_model_sizes(accelerator, STEPS), runtime["runtime_id"] + ".tar.gz": runtime["archive"]["size_bytes"]}


def needed_bytes(accelerator: str, steps: Sequence[str]) -> Tuple[int, float]:
    """(bytes to download, GB of free disk for everything)."""
    models = _model_sizes(accelerator, steps)
    disk = sum(models.values()) / 1e9 + LIMITS["free_disk_gb"]["tools"]
    if any("-agent-" in name for name in steps):
        disk += (AGENT if accelerator == "cuda" else REHEARSAL["agent"])["free_disk_gb"]
    return sum(models.values()) + runtime_for(accelerator)["archive"]["size_bytes"], disk


def folder_bytes(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file() and not path.is_symlink())


def disk_problem(output: Path, accelerator: str, steps: Sequence[str], images: Optional[Path] = None) -> Optional[str]:
    """Only count reusable files for the models that still need to run."""
    needed = round(needed_bytes(accelerator, steps)[1] * 1e9)
    needed -= min(3 * 10**9, folder_bytes(lane.default_cache()))
    for filename, size in _model_sizes(accelerator, steps).items():
        target = output / "assets" / filename
        partial = target.with_suffix(".partial")
        if target.is_file() and not target.is_symlink() and target.stat().st_size == size:
            needed -= size  # fetch still verifies the digest before reuse
        elif partial.is_file() and not partial.is_symlink():
            saved = partial.stat().st_size
            if saved <= size:
                needed -= saved
    if shutil.disk_usage(output).free < needed:
        return "less than %d GB of disk is free for the packet" % math.ceil(needed / 1e9)
    least = (AGENT if accelerator == "cuda" else REHEARSAL["agent"])["free_disk_gb"]
    if images and shutil.disk_usage(images).free / 1e9 < least:
        return "less than %d GB of disk is free where Docker keeps its images" % least
    return None


def docker_problem(accelerator: str) -> Optional[str]:
    tasks = settings("small-agent-native", accelerator)["tasks"]
    try:
        offered = agent.check_docker(agent.chosen_tasks(agent.load_tasks(), tasks))
        agent.docker("compose", "version")
    except lane.HarnessError as error:
        return first.portable(error)
    except (OSError, ValueError, subprocess.SubprocessError):
        return "Docker does not answer this account"
    if offered["emulated"]:
        return "Docker does not run x86_64 containers itself"
    try:
        lane._python_for(lane.load_pins()["harnesses"]["harbor"], None)
    except lane.HarnessError:
        return "the agent tasks need Python 3.12 or 3.13, and neither python3.12 nor python3.13 was found"
    return None


def inventory_problem(
        found: Mapping[str, Any], output: Path, accelerator: str, steps: Sequence[str]) -> Optional[str]:
    """Everything that would otherwise fail in the middle of the night."""
    problem, images = first.inventory_problem(found), None
    if problem:
        return problem
    for setup, wanted in SETUPS.items() if accelerator == "cuda" else ():
        cards = found["gpus"][:len(wanted["gpus"].split(","))]
        if any(name.startswith(setup + "-") for name in steps) and any(
                float(gpu["memory.free"]) < wanted["free_mb"] for gpu in cards):
            return "the %s model needs %d MB free on GPU %s; close what uses it, or leave it out with --skip %s" % (
                setup, wanted["free_mb"], wanted["gpus"], setup)
    if any("-agent-" in name for name in steps):
        problem = docker_problem(accelerator)
        if problem:
            return problem + "; fix it, or leave the agent tasks out with --skip agent"
        images = agent.image_disk()
    return disk_problem(output, accelerator, steps, images)


def _read_counter(path: Path, kind: str) -> int:
    try:
        count = json.loads(path.read_text())
    except FileNotFoundError:
        return 0
    except (OSError, ValueError) as error:
        raise PacketError("cannot read a %s counter" % kind) from error
    if not _whole(count):
        raise PacketError("invalid %s counter" % kind)
    return count


def _transfer_count(path: Path) -> int:
    return _read_counter(path, "transfer")


class Traffic:
    """Bytes received for one file, over all tries and all runs in this folder.

    They are booked on disk before they are read, so a kill cannot make them free.
    """

    AHEAD = 256 << 20

    def __init__(self, target: Path, size: int) -> None:
        self.path = target.with_name(target.name + ".received")
        self.most = int(size * LIMITS["received_per_file"])
        self.used = self.booked = _transfer_count(self.path)
        partial = target.with_suffix(".partial")
        saved = partial.stat().st_size if partial.is_file() else 0
        if saved > size:
            raise PacketError("partial download exceeds the pinned size of %s" % target.name)
        if not saved <= self.used <= self.most:
            raise PacketError("inconsistent transfer counter for %s" % target.name)

    def book(self, count: int) -> None:
        try:
            write_json_atomic(str(self.path), count)
        except OSError as error:  # must not be retried as a network error
            raise PacketError("cannot save a transfer reservation") from error
        self.booked = count

    def blocks(self, response: Any) -> Iterator[bytes]:
        try:
            while self.used < self.most:
                wanted = min(1 << 20, self.most - self.used)
                if self.used + wanted > self.booked:
                    self.book(min(self.most, self.used + self.AHEAD))
                self.used += wanted  # if a read fails, it may already have received up to this much
                block = response.read(wanted)
                self.used -= wanted - len(block)
                if not block:
                    return
                yield block
        finally:
            self.book(self.used)


def fetch(url: str, target: Path, sha256: str, size: int, deadline: float) -> Optional[float]:
    """Get a pinned file and return the speed in Mbit/s, or None if it was here already.

    A broken connection continues where it stopped. Only tries that bring nothing are counted.
    """
    traffic = Traffic(target, size)
    if target.is_file() and target.stat().st_size == size and lane._sha256_file(target) == sha256:
        return None
    partial, started, failures = target.with_suffix(".partial"), time.monotonic(), 0
    before = traffic.used

    def have() -> int:
        return partial.stat().st_size if partial.is_file() else 0

    def speed() -> float:
        return (traffic.used - before) * 8 / 1e6 / max(0.001, time.monotonic() - started)

    while have() != size and failures < 20:
        start, shown = have(), time.monotonic()
        if size - start > traffic.most - traffic.used:
            raise PacketError("%s would need more traffic than this packet allows: %.1f GB were received for it "
                              "already; start again in a new folder" % (target.name, traffic.used / 1e9))
        # Free space can fall after inventory. A same-size cache entry with a
        # wrong digest also needs a separate replacement until verification.
        if shutil.disk_usage(target.parent).free < size - start:
            raise PacketError("not enough disk space to finish %s" % target.name)
        request = urllib.request.Request(url, headers={"Range": "bytes=%d-" % start} if start else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, \
                    partial.open("ab" if response.status == 206 else "wb") as handle:
                for block in traffic.blocks(response):
                    if handle.tell() + len(block) > size:
                        raise PacketError("a download was larger than allowed: %s; start again in a new folder"
                                          % target.name)
                    if time.monotonic() > deadline:
                        raise PacketError("a download was too slow: %s at %.0f Mbit/s; the next run continues it"
                                          % (target.name, speed()))
                    handle.write(block)
                    if time.monotonic() - shown > 60:
                        shown = time.monotonic()
                        print("   %.1f of %.1f GB, %.0f Mbit/s" % (handle.tell() / 1e9, size / 1e9, speed()),
                              flush=True)
        except (OSError, http.client.HTTPException):
            pass
        failures = 0 if have() > start else failures + 1
        if have() != size:
            time.sleep(min(60, 2 ** failures))
    if have() != size:
        raise PacketError("a download brought nothing for %d tries: %s; the next run continues it"
                          % (failures, target.name))
    if lane._sha256_file(partial) != sha256:
        partial.unlink()
        raise PacketError("a download is not the pinned file: %s; start again in a new folder" % target.name)
    partial.replace(target)
    return speed()


def install_tools(folder: Path, steps: Sequence[str]) -> None:
    """Supervised or CPU rehearsal only. Installed size cannot bound pip retries."""
    counter, before = folder / TOOLS_COUNTER, folder_bytes(lane.default_cache())
    used = _transfer_count(counter)
    if used + TOOLS_AHEAD > LIMITS["tools_traffic_gb"] * 1e9:
        raise PacketError("installing the tools was tried too often for this packet's traffic limit; "
                          "start again in a new folder")
    write_json_atomic(str(counter), used + TOOLS_AHEAD)  # stays booked if this fails or is killed
    for name in ("evalscope", "inspect"):
        lane.prepare(lane.default_cache(), name=name)
    if any("-agent-" in name for name in steps):
        agent.fetch_tasks(lane.prepare(lane.default_cache(), name="harbor"), agent.load_tasks()["source"])
    charged = used + max(0, folder_bytes(lane.default_cache()) - before)
    write_json_atomic(str(counter), charged)
    if charged > LIMITS["tools_traffic_gb"] * 10**9:
        raise PacketError("the installed tools exceeded the transfer estimate")


def fetch_tools(work: Path, accelerator: str, steps: Sequence[str], attended: bool = False) -> Dict[str, Any]:
    """No implicit installations on an unattended server, even after an interrupted night."""
    folder, runtime, deadline = work / "assets", runtime_for(accelerator), time.monotonic() + LIMITS["tools_seconds"]
    folder.mkdir(parents=True, exist_ok=True)
    if attended or accelerator == "cpu":
        install_tools(folder, steps)
    else:
        missing = []
        names = ("evalscope", "inspect", "harbor") if any("-agent-" in name for name in steps) else ("evalscope", "inspect")
        for name in names:
            spec = lane.harness_pins(lane.load_pins(), name)
            try:
                lane.verify_prepared(lane.harness_home(spec, lane.default_cache()), spec)
            except (lane.HarnessError, OSError, ValueError):
                missing.append(name)
        if "harbor" in names and "harbor" not in missing:
            home = lane.harness_home(lane.harness_pins(lane.load_pins(), "harbor"), lane.default_cache())
            if not (home / "terminal-bench-2.1/.git").is_dir():
                missing.append("the Terminal-Bench tasks")
            else:
                agent.fetch_tasks(home, agent.load_tasks()["source"])  # checks the copy, fetches nothing
        if missing:
            src = shlex.quote(str(ROOT / "python/runner-core/src"))
            raise PacketError(
                "%s must be installed before the night. Their installers retry on their own and report nothing "
                "of it, so their traffic has no limit the packet could keep. Run these two commands, watch them "
                "finish (about 2 GB, a few minutes), then start the packet again:\n  %s\n  %s"
                % (", ".join(missing), *(command.format(src=src) for command in PREPARE)))
    archive, pin = folder / (runtime["runtime_id"] + ".tar.gz"), runtime["archive"]
    speed = fetch(pin["url"], archive, pin["sha256"], pin["size_bytes"], deadline)
    server = first.unpack_server(archive, folder / runtime["runtime_id"])
    return {"server": str(server), "server_sha256": lane._sha256_file(server), "speed": speed}


def fetch_model(work: Path, setup: str, accelerator: str, speed: Optional[float]) -> Optional[float]:
    """One model, just before its first step. Says how long it will take once a speed is known."""
    model = model_for(setup, accelerator)
    target = work / "assets" / model["file"]
    if speed and not target.is_file():
        minutes = model["size_bytes"] * 8 / 1e6 / speed / 60
        print("   %.1f GB, about %.0f minutes at the measured %.0f Mbit/s" % (
            model["size_bytes"] / 1e9, minutes, speed), flush=True)
        if minutes * 60 > LIMITS["model_download_seconds"]:
            print("   TOO SLOW: it may take %.0f hours at most. The next run continues it."
                  % (LIMITS["model_download_seconds"] / 3600), flush=True)
    deadline = time.monotonic() + LIMITS["model_download_seconds"]
    return fetch(model["url"], target, model["sha256"], model["size_bytes"], deadline) or speed


def received_bytes(work: Path) -> Dict[str, int]:
    """What was received for the pinned files and for the tools, over all runs in this folder."""
    folder = work / "assets"
    return {"files": sum(_transfer_count(path) for path in folder.glob("*.received")),
            "tools": _transfer_count(folder / TOOLS_COUNTER)}


def _check_transfers(saved: Any, current: Optional[Mapping[str, int]] = None) -> None:
    if not isinstance(saved, dict) or set(saved) != {"files", "tools"} or not all(map(_whole, saved.values())):
        raise PacketError("invalid packet transfer totals")
    # A kill can leave a larger reservation on disk, never a smaller one.
    if current is not None and any(current[key] < saved[key] for key in saved):
        raise PacketError("a transfer counter is missing or went backwards; choose a new folder")


def _pinned_transfers(work: Path, accelerator: str) -> Dict[str, int]:
    # A small file can exceed its own budget while the aggregate still fits.
    return {name: Traffic(work / "assets" / name, size).booked for name, size in _pinned_sizes(accelerator).items()}


def _check_pinned_transfers(packet: Mapping[str, Any], current: Optional[Mapping[str, int]] = None) -> None:
    if "pinned_file_bytes" not in packet:  # Older packets recorded only aggregate totals.
        return
    sizes, saved = _pinned_sizes(packet["accelerator"]), packet["pinned_file_bytes"]
    if (not isinstance(saved, dict) or saved.keys() != sizes.keys()
            or any(not _whole(count) or count > int(sizes[name] * LIMITS["received_per_file"]) for name, count in saved.items())
            or sum(saved.values()) > packet["received_bytes"]["files"]):
        raise PacketError("invalid pinned file transfer counters")
    if current is not None and any(current[name] < count for name, count in saved.items()):
        raise PacketError("a pinned file transfer counter is missing or went backwards; choose a new folder")


def _over_transfer_limit(received: Mapping[str, int], accelerator: str) -> bool:
    return (received["files"] > needed_bytes(accelerator, STEPS)[0] * LIMITS["received_per_file"]
            or received["tools"] > LIMITS["tools_traffic_gb"] * 10**9)


class Watch(first.GpuWatch):
    """Packet A's memory watch, made for hours: it looks every 5 seconds and keeps its result on disk."""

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

# The strong model's check before its long steps. Not graded: it shows only whether the server works.
CHECK = {"cuda": {"context": 65536, "prompt_tokens": 60000, "reply_tokens": 1024},
         "cpu": {"context": 8192, "prompt_tokens": 1500, "reply_tokens": 512}, "seconds": 900}
CHECK_ASKS = ("What is the largest number in the list above? Answer in one sentence.",
              "Write three sentences about the sea.", "Explain in two sentences what a prime number is.")


def one_character(text: str) -> bool:
    """A reply that is a run of one repeated character, as broken GPU kernels write."""
    shown = re.sub(r"\s", "", text)
    return len(shown) >= 8 and len(set(shown)) == 1


def check_model(work: Path, setup: str, found: Mapping[str, str], accelerator: str) -> Dict[str, Any]:
    """Load the model as its steps will, read one long prompt, write a few replies. Returns what was seen.

    It fails if the server dies, a reply is a run of one repeated character, or every reply is cut off.
    """
    shape, model = CHECK[accelerator], model_for(setup, accelerator)
    folder = work / (setup + "-check")
    folder.mkdir(exist_ok=True, mode=0o700)
    port = lane._free_port()
    request = {"model": {"label": model["label"], "path": str(work / "assets" / model["file"])},
               "server": {"binary": found["server"], "context_tokens": shape["context"], "gpu_layers": 99 if accelerator == "cuda" else 0}}
    seen: Dict[str, Any] = {"passed": False, "problem": None, "prompt_tokens": None, "replies": []}
    base = "http://127.0.0.1:%d" % port
    with lane._Stop() as stop, lane.leashed(lane.server_command(request, port), lane._base_env({"HOME": str(folder)}),
                                            folder / "server.log", folder) as process:
        try:
            lane._wait_ready(base + "/health", process, stop, time.monotonic() + 600, lambda: None)
            count = shape["prompt_tokens"] // 4
            for _ in range(3):  # sized with the model's own tokenizer, near the context the steps use
                numbers = ", ".join(str(n) for n in range(1, count))
                tokens = lane._http_json(base + "/tokenize", {"content": numbers}, timeout=120)["tokens"]
                # Every number needs a token at least, and no number needs ten. Anything else is a broken answer,
                # which must not decide how much text is built next.
                if not isinstance(tokens, list) or not count <= len(tokens) <= 10 * count:
                    raise ValueError("the tokenizer gave an impossible count")
                count = min(shape["prompt_tokens"], max(2, int(count * shape["prompt_tokens"] / len(tokens))))
            for n, ask in enumerate(CHECK_ASKS):
                text = ("Here is a list of numbers: %s.\n\n%s" % (numbers, ask)) if n == 0 else ask
                answer = lane._http_json(base + "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": text}], "max_tokens": shape["reply_tokens"], "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False}}, timeout=600)
                choice, used = answer["choices"][0], answer["usage"]
                written = (choice["message"].get("content") or "") + (choice["message"].get("reasoning_content") or "")
                if n == 0:
                    seen["prompt_tokens"] = used["prompt_tokens"]
                seen["replies"].append({"tokens": used["completion_tokens"], "finish": choice.get("finish_reason"),
                                        "one_character": one_character(written), "empty": not written.strip()})
        except (lane.HarnessError, OSError, ValueError, KeyError, IndexError, TypeError):
            seen["problem"] = "the server stopped or did not answer"
        if not seen["problem"] and process.poll() is not None:
            seen["problem"] = "the server stopped"
    seen["problem"] = seen["problem"] or check_problem(seen, accelerator)
    seen["passed"] = not seen["problem"]
    return seen


def strong_check_problem(packet: Mapping[str, Any], measured_steps: Sequence[str]) -> Optional[str]:
    """Measured strong steps need the strong model's passed check on record."""
    if not any(name.startswith("strong-") for name in measured_steps):
        return None
    checks = packet.get("checks")
    seen = checks.get("strong") if isinstance(checks, dict) else None
    problem = check_problem(seen, packet["accelerator"])
    if problem or not isinstance(seen, dict) or seen.get("passed") is not True or seen.get("problem") is not None:
        return "the strong model's check before its steps is missing or failed: %s" % (problem or "not passed")
    return None


def check_problem(seen: Any, accelerator: str) -> Optional[str]:
    """Why a recorded model check does not show a working server. The same rule while running and offline."""
    try:
        replies, prompt = seen["replies"], seen["prompt_tokens"]
        if len(replies) != len(CHECK_ASKS) or not _whole(prompt) or prompt < CHECK[accelerator]["prompt_tokens"] // 2:
            return "the long prompt or a reply is missing"
        if any(not _whole(reply["tokens"], 1) or reply["finish"] not in ("stop", "length") or reply["empty"] is not False
               or type(reply["one_character"]) is not bool for reply in replies):
            return "a reply is empty, has no token count, or did not end normally"
        if any(reply["one_character"] for reply in replies):
            return "a reply was a run of one repeated character"
        if all(reply["finish"] == "length" for reply in replies):
            return "every reply was cut off"
    except (KeyError, TypeError):
        return "the check's record is incomplete"
    return None


def request_for(name: str, found: Mapping[str, str], accelerator: str, work: Path) -> Dict[str, Any]:
    setup, _, mode = name.split("-")
    asked, model = settings(name, accelerator), model_for(setup, accelerator)
    request = {
        "protocol": asked["protocol"], "limits": asked["limits"],
        "model": {"label": model["label"], "path": str(work / "assets" / model["file"]), "sha256": model["sha256"]},
        "server": first.server_request(found, accelerator, asked["context_tokens"])}
    if mode == "native":
        request["sampler"] = SETUPS[setup]["sampler"]
    if "tasks" in asked:
        return {**request, "request_version": agent.REQUEST_VERSION, "tasks": asked["tasks"], "trials": 1}
    return {**request, "request_version": lane.REQUEST_VERSION, "panel": asked["panel"]}


def saved_state(folder: Path) -> Optional[str]:
    """None, "incomplete" or "complete", as the lane itself recorded it.

    The lane writes its checkpoint before it starts a server or a task. Without one, a fresh start is right only
    while nothing else of the step is there: beside a report, a regrade, a server log or a trial folder, a missing
    checkpoint would let answered work be asked again, so it is refused, as packet A does.
    """
    listed = _listing(folder, optional=True)
    if "run.json" not in listed:
        if listed and _has_evidence(folder, listed):
            raise PacketError("%s/run.json is missing beside the step's evidence. Preserve this folder and check the "
                              "original checkpoint" % folder.name)
        return None
    if not stat.S_ISREG(listed["run.json"].st_mode) or ("report.json" in listed and not stat.S_ISREG(listed["report.json"].st_mode)):
        raise PacketError("%s holds a checkpoint or report that is not a regular file. Preserve this folder and check it"
                          % folder.name)
    try:
        saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PacketError("cannot read %s/run.json" % folder.name) from error
    if not isinstance(saved, dict):
        raise PacketError("%s/run.json has no checkpoint state this version knows" % folder.name)
    known = saved.get("state") in ("incomplete", "complete") if "state" in saved else type(saved.get("complete")) is bool
    if not known:
        raise PacketError("%s/run.json has no checkpoint state this version knows" % folder.name)
    done = saved.get("state") == "complete" or saved.get("complete") is True
    return "complete" if done and "report.json" in listed else "incomplete"


def _listing(folder: Path, optional: bool = False) -> Dict[str, os.stat_result]:
    """A folder's entries, each with what it is itself, from a listing that raises on failure.

    Only an `optional` folder that is itself not there has none. A link in its place, a listing that cannot be
    opened, and an entry that cannot be looked at, also one that went away while the folder was listed, are all
    refused: an empty answer would let a step with work in it start afresh.
    """
    refuse = "cannot list %s; preserve the folder and check it" % folder.name
    try:
        itself = os.stat(folder, follow_symlinks=False)
    except FileNotFoundError as error:
        if optional:
            return {}
        raise PacketError(refuse) from error
    except OSError as error:
        raise PacketError(refuse) from error
    if not stat.S_ISDIR(itself.st_mode):
        raise PacketError("%s is not a folder (a link, or a file); preserve it and check it" % folder.name)
    try:
        with os.scandir(folder) as entries:
            return {entry.name: entry.stat(follow_symlinks=False) for entry in entries}
    except OSError as error:
        raise PacketError(refuse) from error


def _has_evidence(folder: Path, listed: Mapping[str, os.stat_result]) -> bool:
    """A report, a regrade, a server log or any trial folder: work that a fresh start would lose or repeat.

    A link under `private` may point at exactly that, and is never followed: it is refused instead of skipped.
    """
    if "report.json" in listed or "rescore.json" in listed:
        return True
    if "private" not in listed:
        return False
    private = _listing(folder / "private")
    if "server.log" in private:
        return True
    for name, info in private.items():
        if stat.S_ISLNK(info.st_mode):
            raise PacketError("%s/private/%s is a link. Preserve this folder and check what it points at" % (folder.name, name))
        if stat.S_ISDIR(info.st_mode) and "job" in _listing(folder / "private" / name):
            return True
    return False


def used_seconds(folder: Path) -> float:
    """What a step already used of its own limit, as its lane recorded it. An answered one needs only its regrade."""
    state = saved_state(folder)
    if state != "incomplete":
        return math.inf if state else 0.0
    saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    return _checkpoint_seconds(folder.name, saved)


def _checkpoint_seconds(name: str, saved: Mapping[str, Any]) -> float:
    """Use the same lane clock for the remaining step time and the packet budget."""
    if "-agent-" in name:
        if not _whole(saved["attempts"]):
            raise PacketError("invalid agent attempt count")
        return _seconds(saved["wall_seconds"])
    if not isinstance(saved["attempts"], list):
        raise PacketError("invalid panel attempts")
    return sum(_seconds(attempt["wall_seconds"]) for attempt in saved["attempts"])


def _attempts(folder: Path) -> int:
    saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    return len(saved["attempts"]) if isinstance(saved["attempts"], list) else int(saved["attempts"])


def ended(report: Mapping[str, Any]) -> Optional[str]:
    return report["stopped_by"] if "stopped_by" in report else report["attempts"][-1]["outcome"]


def may_continue(report: Mapping[str, Any]) -> bool:
    """Only what broke off. An agent task without a grade gets its one more try; a graded one is never run again."""
    if ended(report) is None:
        return report["summary"]["ungraded"] > report["summary"]["tries_used_up"]
    return ended(report) in _CONTINUE


def _continuations(path: Path) -> int:
    count = _read_counter(path, "continuation")
    if count > LIMITS["continued_at_most"]:
        raise PacketError("invalid continuation counter")
    return count


def measure(work: Path, name: str, found: Mapping[str, str], accelerator: str, clock: Mapping[str, bool]) -> None:
    """Run or continue one step in its own folder. What happened is in its report."""
    setup, suite, _ = name.split("-")
    folder, module = work / name, agent if suite == "agent" else lane
    request = request_for(name, found, accelerator, work)
    devices = SETUPS[setup]["gpus"] if accelerator == "cuda" else None
    counter = work / (name + ".continued")  # on disk, so that "at most twice" holds over all runs
    continued = _continuations(counter)
    while True:
        state = saved_state(folder)  # read once per round: what decides to go on also decides how
        if state == "complete":
            break
        if state == "incomplete" and suite != "agent" and _attempts(folder) > LOST_REPLIES:
            # Every broken attempt may have lost a reply that the budget has to cover. Starting over would not
            # undo them, so the checkpoint stays as it is.
            raise PacketError("the panel's reserve for replies lost in broken attempts is used up; "
                              "its checkpoint is kept, and it can only be measured again in a new folder")
        if state is None:
            first.set_aside(folder)
        if suite == "agent" and lane.competing_benchmark() is None:  # said before hours are spent: `agent_problem` accepts no such run
            raise PacketError("the list of running programs (ps) cannot be read, so nothing would show that no other model server runs beside this step")
        with Watch(work / (name + ".gpu.json"), fresh=state is None):
            report = first.on_gpus(devices, lambda: module.run(  # noqa: B023 - called at once
                request, folder, lane.default_cache(), resume=state is not None,
                say=lambda line: print("   " + line, flush=True)))
        if clock["timed_out"]:  # Grace is for shutdown, never another attempt or regrade.
            raise first.StageTimeout("")
        if ended(report) == "interrupted":
            raise OwnerStop()
        if report["state"] == "complete" or not may_continue(report) or continued >= LIMITS["continued_at_most"]:
            break
        continued += 1
        write_json_atomic(str(counter), continued, durable=True)
        print("   broke off (%s), continuing" % (ended(report) or "a task without a grade"), flush=True)
        time.sleep(PAUSE)
    if suite != "agent" and saved_state(folder) == "complete" and not (folder / "rescore.json").is_file():
        lane.rescore(folder, lane.default_cache())


@contextlib.contextmanager
def step_clock(seconds: float) -> Iterator[Dict[str, bool]]:
    """Stop a step when its time is up: first in order, so that it can still write its report, then by force."""
    clock = {"timed_out": False}

    def stop(*_args: Any) -> None:  # while a lane is asking, its own handler is in place instead
        raise first.StageTimeout("") if clock["timed_out"] else OwnerStop()

    def alarm(*_args: Any) -> None:
        if clock["timed_out"]:
            raise first.StageTimeout("")
        clock["timed_out"] = True
        signal.alarm(GRACE)
        signal.raise_signal(signal.SIGTERM)

    handlers = ((signal.SIGINT, stop), (signal.SIGTERM, stop), (signal.SIGALRM, alarm))
    before = {number: signal.signal(number, handler) for number, handler in handlers}
    signal.alarm(max(1, int(seconds)))
    try:
        yield clock
    finally:
        signal.alarm(0)
        for number, handler in before.items():
            signal.signal(number, handler)


# Acceptance: used while running and again on the returned archive ---------------------------------

def placement_problem(name: str, record: Mapping[str, Any], accelerator: str) -> Optional[str]:
    """The server's log and nvidia-smi must both show the model on exactly the expected GPUs.

    "All layers on the GPU" alone proves little. At least the size of the model's layers has to
    be there, on every card its part, and the memory measured on each card has to fit.
    """
    if accelerator != "cuda":
        return None
    setup = SETUPS[name.split("-")[0]]
    indices = setup["gpus"].split(",")
    starts = record["devices"] if isinstance(record["devices"], list) else [record["devices"]]
    if not starts:
        return "the server log shows no model load"
    for devices in starts:  # every server start on its own; a later one cannot inherit an earlier one's cards
        problem = _start_problem(setup, indices, devices, record["gpu_memory_added_mb"])
        if problem:
            return problem
    return None


def _start_problem(setup: Mapping[str, Any], indices: List[str], devices: Mapping[str, float],
                   added: Mapping[str, int]) -> Optional[str]:
    weights = {device: size for device, size in devices.items() if re.fullmatch(r"CUDA\d+", device) and size > 0}
    wanted = ["CUDA%d" % n for n in range(len(indices))]
    if sorted(weights) != wanted:
        return "the server log shows model weights on %s, expected %s" % (sorted(weights) or "no GPU", wanted)
    if sum(weights.values()) < setup["weights_mb"] or min(weights.values()) < setup["weights_mb_per_card"]:
        return "only %.0f MiB of the model are on the GPUs, expected at least %d, with %d on each" % (
            sum(weights.values()), setup["weights_mb"], setup["weights_mb_per_card"])
    for device, index in zip(wanted, indices):
        if added.get(index, 0) < 0.9 * weights[device]:
            return "nvidia-smi did not show the model's weights on GPU %s" % index
    return None


def _whole(value: Any, least: int = 0) -> bool:
    return type(value) is int and value >= least


def question_is_sound(item: Mapping[str, Any], metrics: Sequence[str], cap: int) -> bool:
    """One answered question with real measurements, graded right or wrong, and marked if it was cut off."""
    return (
        first._positive(item["output_tokens"], item["input_tokens"]) and item["output_tokens"] <= cap
        and (item["seconds"] is None or first._positive(item["seconds"]))
        and item["finish_reason"] in lane._ANSWERED
        and item["hit_token_cap"] is lane.cut_off(item["finish_reason"], item["output_tokens"], cap)
        and set(item["scores"]) == set(metrics) and all(score in (0, 1) for score in item["scores"].values()))


def is_pinned_harness(said: Any, name: str) -> bool:
    """Whether a report describes the pinned harness as the lane writes it after checking its files: the name, every
    package with its version and the number of files that matched, and the lock. The lock alone would let the rest say
    anything."""
    pin, packages = lane.load_pins()["harnesses"][name], said.get("packages") if isinstance(said, dict) else None
    return isinstance(packages, list) and set(said) == {"name", "packages", "lock_sha256"} and (said["name"], said["lock_sha256"]) == (name, pin["lock_sha256"]) \
        and len(packages) == len(pin["packages"]) and all(
            isinstance(one, dict) and set(one) == {"name", "version", "files_verified"} and (one["name"], one["version"]) == (wanted["name"], wanted["version"]) and _whole(one["files_verified"], 1)
            for one, wanted in zip(packages, pin["packages"]))


def text_problem(
        name: str, report: Mapping[str, Any], regrade: Mapping[str, Any], accelerator: str,
        server_sha256: Optional[str]) -> Optional[str]:
    setup, suite, mode = name.split("-")
    asked, panel = settings(name, accelerator), lane.load_panel(PANELS[suite])
    identity, items, limits = report["identity"], report["items"], asked["limits"]
    request = request_for(name, {"server": "", "server_sha256": server_sha256 or ""}, accelerator, Path())
    del request["server"]["binary"]
    # Made by the lane itself, so it also names the code files that this panel's run depends on.
    wanted = lane._identity(request, panel, identity["harness"], identity["port"])
    server = {key: value for key, value in identity["server"].items() if key != "beside_binary_sha256"}
    if identity["runner"] != wanted["runner"] or not is_pinned_harness(identity["harness"], panel["harness"]):
        return "another version of the code or the harness wrote this report"
    if {**identity, "server": server} != wanted or report["report_version"] != lane.REPORT_VERSION \
            or report["identity_sha256"] != lane._digest(identity):
        return "this is not the run the packet asks for"
    problem = first._server_problem(report["reported_server"], accelerator, asked["context_tokens"], 1)
    if problem:
        return problem
    metrics = lane.METRICS[panel["benchmark"]]
    if [item["item_id"] for item in items] != panel["item_ids"] or any(item["status"] != "graded" for item in items):
        return "not every question was answered and graded"
    if not all(question_is_sound(item, metrics, limits["output_tokens_per_item"]) for item in items):
        return "a question has no valid measurements, or they contradict each other"
    verdict = lane.reasoning_verdict(report["reported_server"], report["summary"])
    if not first._same(lane.summarize(items, metrics), report["summary"]) \
            or report["thinking"] != {"requested": "on" if mode == "native" else "off", "verdict": verdict}:
        return "the summary does not match its questions"
    problem = observed.observed_problem(report, metrics, lane._CONTINUOUS)
    if problem:
        return problem
    return first.regrade_problem(report, regrade)


def counts_are_sound(row: Mapping[str, Any]) -> bool:
    """What the row says of its tests, as the lane writes it: beside each grade, and beside a 1 that the tests do not bear out."""
    counts, rows = row.get("test_counts"), row.get("test_rows")
    if row["status"] != "graded" and row["ending"] != agent.NO_PASS_SHOWN:
        return not {"test_counts", "test_rows"} & set(row)
    return ("test_rows" in row and isinstance(counts, dict) and set(counts) == set(agent.TEST_COUNTS) and _whole(counts["tests"])
            and all(value is None or _whole(value) for value in counts.values())
            and (rows is None or isinstance(rows, dict) and set(rows) == set(agent.TEST_COUNTS) and all(map(_whole, rows.values())))
            and (row.get("harbor_wrote") == 0 or agent.shows_a_pass(counts, rows) is (row["status"] == "graded")))


def task_is_sound(row: Mapping[str, Any], turns: int) -> bool:
    """One graded task with real measurements. The server cannot have written less than the agent received, and what the
    row says of its grade, its agent and its deadline has to agree: the lane takes each pair from the same fact."""
    return (type(row["passed"]) is bool and counts_are_sound(row) and row["ending"] in ("finished", "out_of_time") and _whole(row["turns"], 1) and row["turns"] <= turns
            and type(row.get("harbor_wrote")) in (int, float) and row["harbor_wrote"] == int(row["passed"]) and row.get("agent_started") is True
            and row.get("agent_out_of_time") is (row["ending"] == "out_of_time") and not {"tests_lost_to", "never_asked", "requests_begun"} & set(row)
            and all(row[part] is None or _whole(row[part]) for part in ("input_tokens", "output_tokens", "unreadable_replies"))
            and _whole(row["server_output_tokens"], 0 if row["ending"] == "out_of_time" else 1) and row["server_output_tokens"] >= (row["output_tokens"] or 0)
            and all(row[part] is None or (type(row[part]) in (int, float) and row[part] >= 0) for part in ("agent_seconds", "setup_seconds", "test_seconds")))


def unproven_is_sound(row: Mapping[str, Any], turns: int) -> bool:
    """Its grade stands unproven, and the server's count may be short of the agent's: that is why it is unproven."""
    ungraded = {key: value for key, value in row.items() if key not in ("test_counts", "test_rows")}
    return type(row["passed"]) is bool and row.get("harbor_wrote") == int(row["passed"]) and counts_are_sound(row) and retry_is_sound({**ungraded, "status": "ungraded", "passed": None, "output_tokens": None}, turns)


# How the lane ends a try that it does not grade, beside an error by its name.
_ENDINGS = ("finished", "out_of_time", "no_result", "tests_did_not_start", agent.NO_REPLY, agent.NOT_IN_ITS_RECORD, agent.AFTER_ITS_WORK, agent.REMOVED, agent.NO_PASS_SHOWN, agent.TIME_RAN_ON)


def retry_is_sound(row: Mapping[str, Any], turns: int) -> bool:
    """A failed try can be missing Harbor metrics. The managed server still counted its tokens. If the agent received more
    than that, the log is short, which `log_is_short` says of the whole step."""
    if row.get("interrupted"):  # Harbor had not finished it, so nothing is known of its reward or its deadline
        agrees = {key for key in row if not key.endswith("_at_least")} <= {*agent.interrupted_row("", 0, 0, 0, ""), "no_network_seen", "another_sampler", "replies_without_an_end"}
    else:
        late, started, asked = row.get("agent_out_of_time") is True, row.get("agent_started"), row.get("requests_begun", 1)
        agrees = ((late or row["ending"] not in ("out_of_time", agent.TIME_RAN_ON)) and (not late or row["ending"] in ("out_of_time", "tests_did_not_start", agent.AFTER_ITS_WORK, agent.NO_PASS_SHOWN, agent.TIME_RAN_ON))
                  and (row["ending"] != agent.TIME_RAN_ON or row.get("harbor_wrote") in (0, 1) and row.get("agent_seconds", 0) is None
                       and type(row.get("harbors_clock_seconds")) in (int, float) and agent.SLEEP_ALLOWED <= row["harbors_clock_seconds"] < math.inf)
                  and counts_are_sound(row) and (row["ending"] != agent.NO_PASS_SHOWN or row.get("harbor_wrote") == 1)
                  and (not str(row["ending"]).startswith("error") or row.get("agent_out_of_time") is None) and (row["ending"] in _ENDINGS or re.fullmatch(r"error(:[^\W\d]\w*)?", str(row["ending"])) is not None)
                  and ("never_asked" not in row or row["never_asked"] is True and late and "replies_without_an_end" not in row and (not row.get("turns") or row["turns"] == 1 and asked == 0))
                  and ("requests_begun" not in row or type(asked) is int and asked == 0 and "never_asked" in row)
                  and ("tests_lost_to" not in row or row["tests_lost_to"] == "package_lock" and row["ending"] in ("tests_did_not_start", agent.AFTER_ITS_WORK))
                  and (started is not False or row.get("turns") is None and row.get("agent_seconds") is None))
    return (agrees and row["status"] == "ungraded" and row["passed"] is None and _whole(row["trial"]) and _whole(row.get("server_output_tokens"))
            and isinstance(row.get("ending"), str) and bool(row["ending"])
            and (row.get("harbor_wrote") is None or row["ending"] != "no_result" and type(row["harbor_wrote"]) in (int, float) and row["harbor_wrote"] in (0, 1))
            and all(row.get(key) is None or _whole(row[key]) for key in ("input_tokens", "output_tokens", "turns", "unreadable_replies"))
            and all(_whole(value) for key, value in row.items() if key.endswith("_at_least"))
            and (row.get("turns") or 0) <= turns
            and all(row.get(key) is None or (type(row[key]) in (int, float) and 0 <= row[key] < math.inf)
                    for key in ("agent_seconds", "setup_seconds", "test_seconds")))


def failed_pulls_are_sound(report: Mapping[str, Any], failed: Mapping[str, int], moved: Any, pins: Mapping[str, Any], asked: Mapping[str, Any]) -> bool:
    """Each one ended its start and keeps its 2 GB, and only this step's own images are ever fetched."""
    images = {agent.guard_image(), *(agent._pinned(task) for task in agent.chosen_tasks(pins, asked["tasks"]))}
    return (set(failed) <= images and type(report["attempts"]) is int and sum(failed.values()) <= report["attempts"]
            and type(moved) in (int, float) and moved >= sum(failed.values()) * agent.PULL_AHEAD)


def agent_problem(name: str, report: Mapping[str, Any], accelerator: str, server_sha256: Optional[str], cut_off: bool = False) -> Optional[str]:
    """A cut-off run may have fewer grades. All its tries still count against the budget."""
    if provenance.nonmeasurement(report):
        return "the agent report contains conflicting evidence labels"
    asked, pins, identity, limits = settings(name, accelerator), agent.load_tasks(), report["identity"], settings(name, accelerator)["limits"]
    request = request_for(name, {"server": "", "server_sha256": server_sha256 or ""}, accelerator, Path())
    request["model"], request["server"] = ({key: value for key, value in request[part].items() if key not in ("path", "binary")} for part in ("model", "server"))
    shown = {"report_version": agent.REPORT_VERSION, "experimental": True, "publishable": False, "stopped_by": report["stopped_by"] if cut_off else None, "benchmark": pins["benchmark"],
             "agent": agent.TERMINUS}
    # Verify the exact pinned request independently of the report's own identity digest.
    if not first._same(shown, {key: report[key] for key in shown}) or lane._digest(identity["request"]) != lane._digest(request) \
            or identity["tasks_sha256"] != lane._digest(pins) \
            or report["identity_sha256"] != lane._digest(identity):
        return "this is not the run the packet asks for"
    guard = lane._resources() / "agent_tasks/network-guard.yaml"
    runner = {"version": agent.__version__, "code_sha256": agent.code_digests()}
    if identity["runner"] != runner or identity["guard_sha256"] != lane._sha256_file(guard) or not is_pinned_harness(identity["harness"], "harbor"):
        return "another version of the code or the harness wrote this report"
    problem = first._server_problem(report["reported_server"], accelerator, asked["context_tokens"], 1)
    if problem:
        return problem
    seen = report["reported_server"]
    if "context_tokens_for_the_agent" in seen and not first._same(asked["context_tokens"], seen["context_tokens_for_the_agent"]):
        return "the agent's context does not match the server's own report"
    if report["docker"]["emulated"] is not False or report["docker"]["architecture"] not in ("x86_64", "amd64"):
        return "the tasks did not run on x86_64 itself"
    if accelerator == "cuda" and report["machine"]["visible_gpus"] != SETUPS[name.split("-")[0]]["gpus"]:
        return "the tasks ran with other GPUs than this step uses"
    traffic = report["traffic"]
    moved, gap, cut = traffic["bytes"], traffic["longest_gap_seconds"], traffic.get("longest_cut_seconds", 0.0)
    tails = traffic.get("tails_seconds", 0.0)
    rated, stop = traffic["rated_mbit"], traffic["stop_at_bytes"]
    failed = traffic.get("failed_pulls", {"": 1}) if cut_off else {"": 1}  # settled in a finished run. Until then its 2 GB stand for each
    if not {"bytes", "longest_gap_seconds", "rated_mbit", "stop_at_bytes"} <= set(traffic) <= {
            "bytes", "longest_gap_seconds", "rated_mbit", "stop_at_bytes", "longest_cut_seconds", "tails_seconds", *(["failed_pulls"] if cut_off else [])} \
            or not isinstance(failed, dict) or not failed or not all(_whole(count, 1) for count in failed.values()) \
            or ("failed_pulls" in traffic and not failed_pulls_are_sound(report, failed, moved, pins, asked)) \
            or report["stopped_by"] == "traffic_cannot_be_counted" \
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in (gap, cut, tails)) \
            or gap > agent.MAX_GAP or cut > agent.CUT_SECONDS or not _whole(rated, 1) \
            or rated != limits.get("assumed_mbit", rated) \
            or stop != limits["traffic_gb"] * 10**9 - agent.overshoot_bytes(rated) or stop < agent.overshoot_bytes(rated) \
            or not _whole(moved, 1) or moved >= (limits["traffic_gb"] * 10**9 if cut_off else stop) \
            or tails_problem(report, tails, moved, rated):
        return "its traffic was not counted, or was more than allowed"
    trials, summary = report["trials"], report["summary"]
    graded = [row for row in trials if row["status"] == "graded"]
    scheduled = {(task["name"], 0) for task in agent.chosen_tasks(pins, asked["tasks"])}
    seen = [(row["task"], row["trial"]) for row in trials]
    if not set(seen) <= scheduled or len(set(seen)) != len(seen) or (not cut_off and len(graded) != len(scheduled)):
        return "not every task was run and graded"
    # Flags and counts must be what they say: a boolean, a whole number, a count covering every recorded interruption.
    rows = [*trials, *report["set_aside"]]
    if any(type(row["trial"]) is not int or row["trial"] < 0 or type(row.get("interrupted", False)) is not bool for row in rows) \
            or type(report["attempts"]) is not int or report["attempts"] < 1 \
            or type(summary["interrupted_tries"]) is not int \
            or summary["interrupted_tries"] < sum(row.get("interrupted", False) for row in report["set_aside"]):
        return "the tries are not recorded as whole numbers and booleans"
    # A try for which no network was seen moved no traffic only if the agent did nothing in it and the server
    # never answered it. Otherwise it had a network that nobody counted.
    if any(type(row.get("no_network_seen", False)) is not bool for row in rows) \
            or any(row.get("server_output_tokens") or (not row.get("interrupted") and agent._agent_worked(row))
                   for row in rows if row.get("no_network_seen")):
        return "its traffic was not counted, or was more than allowed"
    # What only Pi's gate and session can say has no place in a run of Terminus 2.
    if any({"gate", "failed_replies", "last_stop_reason", "last_reply_empty", "late_replies", "tests_began_at"} & set(row)
           or not (row.get("context_summaries") is None or _whole(row["context_summaries"])) for row in rows):
        return "a try is recorded in a shape the lane does not write"
    # Each kind of row in the one shape the lane writes. An unproven grade: in `set_aside` only, graded, never
    # interrupted, with one of the lane's reasons, which also stopped this cut-off run; at most one, for a try
    # without a counted grade. An interrupted try: without a grade, ended "interrupted:<reason>". A first try
    # without a grade: neither.
    unproven = [row for row in report["set_aside"] if "unproven" in row]
    interrupted = [row for row in report["set_aside"] if row.get("interrupted")]
    if any("unproven" in row or (row["status"] == "graded" and row.get("interrupted")) for row in trials) \
            or len(unproven) > 1 or any(not cut_off or row["unproven"] not in agent.UNPROVEN or row["status"] != "graded"
                                        or type(row["passed"]) is not bool or row.get("interrupted") or row["unproven"] != report["stopped_by"]
                                        or (row["task"], row["trial"]) in seen for row in unproven) \
            or any("unproven" in row or row["status"] != "ungraded" or not str(row["ending"]).startswith("interrupted:") for row in interrupted) \
            or (report["attempts"] == 1 and any("unproven" not in row and (not row.get("interrupted") or (row["task"], row["trial"]) in seen) for row in report["set_aside"])) \
            or summary["interrupted_tries"] > report["attempts"] - (not cut_off):  # one per start at most, and the last start finished the run
        return "a try is recorded in a shape the lane does not write"
    # A start runs a task at most once, so no task has more tries than there were starts.
    if max(collections.Counter((row["task"], row["trial"]) for row in rows).values(), default=0) > report["attempts"]:
        return "a try is recorded in a shape the lane does not write"
    # First tries that ended without a grade, once per task, and interrupted tries, as many as there were.
    again = [(row["task"], row["trial"]) for row in report["set_aside"] if not row.get("interrupted") and "unproven" not in row]
    every = {(row["task"], row["trial"]) for row in report["set_aside"]}
    if any(row["status"] == "graded" and "unproven" not in row for row in report["set_aside"]) or not every <= scheduled \
            or len(set(again)) != len(again) \
            or not all(agent.never_answered(row) and row["ending"] not in ("finished", agent.NO_PASS_SHOWN) for row in report["set_aside"] if not row.get("interrupted") and "unproven" not in row):
        return "a try was set aside that should have counted"  # also one that the model had answered: its task got a second answer
    ungraded = [row for row in trials if row["status"] != "graded"]
    if not all(unproven_is_sound(row, limits["turns_per_task"]) for row in unproven):
        return "an unproven try has no valid measurements"
    if not all(retry_is_sound(row, limits["turns_per_task"]) for row in [*report["set_aside"], *ungraded] if "unproven" not in row):
        return "an ungraded try has no valid measurements, or they contradict each other"
    by_name = {task["name"]: task for task in agent.chosen_tasks(pins, asked["tasks"])}
    if not all(task_is_sound(row, limits["turns_per_task"]) for row in graded) \
            or any(row["ending"] == "out_of_time" and agent.time_ran_on(row, by_name[row["task"]], limits["time_multiplier"]) for row in graded):
        return "a task has no valid measurements, or they contradict each other"
    extra = {key: summary[key] for key in ("interrupted_tries", "unlogged_tokens_at_most")}
    expected = agent.summarize(trials, asked["items"], report["set_aside"], interrupted_tries=extra["interrupted_tries"])
    if cut_off:  # the lane gives an unfinished run no score, also if its last task was graded in the second it stopped
        expected.update(passed=None, passed_in_time=None, rate=None, wilson_95=None)
    log_total = {key: summary[key] for key in ("server_log_output_tokens",) if key in summary}
    if any(value is not None and (type(value) is not int or value < 0) for value in log_total.values()):
        return "the summary does not match its tasks"
    if not cut_off and log_total.get("server_log_output_tokens") is None:
        return "the server log's own token total is not known"  # a finished run settled it; without it nothing is concluded
    told = {key: value for key, value in summary.items() if key != "token_limit_kept"}
    if any(type(value) is not int or value < 0 for value in extra.values()) or not first._same({**expected, **extra, **log_total}, told):
        return "the summary does not match its tasks"
    attempts = [*trials, *report["set_aside"]]
    if any(not _whole(row.get("replies_without_an_end", 1), 1) for row in attempts) \
            or extra["unlogged_tokens_at_most"] < sum(max(row["ending"] != "finished", row.get("replies_without_an_end", 0)) for row in attempts) * limits["output_tokens_per_reply"]:
        return "the allowance does not cover unfinished replies"
    if not cut_off and log_total["server_log_output_tokens"] < summary["server_output_tokens"]:
        return "the summary does not match its tasks"  # each try was counted from that same log
    # The server log's own total, where the report carries it, counts against the budget as the tries' total does, and
    # so does what an agent received beyond the log.
    used = agent.least_spent(max([summary["server_output_tokens"], *(value for value in log_total.values() if value is not None)]), attempts)
    if used + extra["unlogged_tokens_at_most"] > limits["total_output_tokens"]:
        return "more output tokens were used than allowed"
    # What the report says of its limit has to follow from its counts, as the lane works it out. Null: nobody knows.
    logged = log_total.get("server_log_output_tokens")
    kept = agent.limit_kept(None if agent.output_known(attempts)[1] else logged, agent.least_spent(logged, attempts), extra["unlogged_tokens_at_most"], limits["total_output_tokens"])
    if summary.get("token_limit_kept", "missing") is not kept:
        return "the summary does not match its tasks"
    known_seconds = sum(row.get(key) or 0 for row in attempts for key in ("setup_seconds", "agent_seconds", "test_seconds"))
    if not 0 < report["wall_seconds"] <= limits["wall_seconds"] + 60 or known_seconds > report["wall_seconds"] + 60:
        return "its times do not add up"
    # The conditions once more, from the pinned request, this code and the recorded tries. The report's own record has to
    # say exactly this: another agent, task list, limit, network or number of retries is another experiment.
    conditions = agent_protocol.record(identity["request"], agent.TERMINUS, agent.chosen_tasks(pins, asked["tasks"]), pins, identity, report["reported_server"], trials,
                                       report["set_aside"], agent.MAX_TRIES, summary, False, report["machine"], report["docker"])
    if "rehearsal" in identity or not first._same(conditions, report["protocol"]):
        return "its record of the conditions does not match the run"
    if conditions["agent"]["version_seen"] is None or (not cut_off and conditions["sampler"]["seen_in_the_servers_log"] is not True):
        return "nothing shows which agent ran, or with which sampler"
    return None


def unfinished(name: str, report: Mapping[str, Any], accelerator: str) -> str:
    """How far a run came that did not finish. Nothing is left out without saying so."""
    if "-agent-" in name:
        done = [row["task"] for row in report["trials"] if row["status"] == "graded"]
        tasks = [task["name"] for task in agent.chosen_tasks(agent.load_tasks(), settings(name, accelerator)["tasks"])]
        missing = [task for task in tasks if task not in done]
        return "the run is incomplete (%s); %d of %d tasks have a grade, these have none: %s" % (
            ended(report) or "a task has no grade", len(done), len(tasks), ", ".join(missing) or "-")
    answered = sum("output_tokens" in item for item in report["items"])
    return "the run is incomplete (%s); %d of %d questions were answered" % (
        ended(report), answered, len(report["items"]))


def step_problem(
        name: str, record: Mapping[str, Any], report: Optional[Mapping[str, Any]],
        regrade: Optional[Mapping[str, Any]], accelerator: str, server_sha256: Optional[str]) -> Optional[str]:
    """Why a step does not count as measured, or None."""
    if report is None:
        return "it left no report"
    is_agent = "-agent-" in name
    if set(report) != (AGENT_FIELDS if is_agent else first.PANEL_FIELDS):
        return "its report does not have the expected fields"
    if report["state"] != "complete":
        return unfinished(name, report, accelerator)
    if report["evidence_tier"] != "managed_local_run":
        return "the server was not managed by Runner"
    problem = placement_problem(name, record, accelerator)
    if problem:
        return problem
    starts = record["devices"] if isinstance(record["devices"], list) else [record["devices"]]
    generating = [attempt for attempt in report["attempts"] if (attempt.get("server_logged") or {}).get("generations")] \
        if not is_agent else []
    if accelerator == "cuda" and len(starts) < len(generating):
        return "the server log shows fewer model loads than attempts that generated replies"
    if is_agent:
        return agent_problem(name, report, accelerator, server_sha256)
    return text_problem(name, report, regrade or {}, accelerator, server_sha256)


def tails_problem(report: Mapping[str, Any], tails: float, moved: int, rated: int) -> bool:
    """Whether the recorded network ends are impossible: longer than every try could have had, or charged more
    than all the traffic booked. The link's rate is known only for one attempt; earlier ones may have run slower."""
    tries = len(report["trials"]) + len(report["set_aside"])
    if tails > tries * (agent.CUT_SECONDS + 0.005) or tails > report["wall_seconds"]:
        return True
    return report["attempts"] == 1 and moved < math.floor((tails - 0.005 * tries) * rated * 1e6 / 8 * 2)


# Stops after which a step's spend or the state of a try is not known.
UNKNOWN_SPEND = ("server_log_could_not_be_read", "output_tokens_unknown", "a_trial_could_not_be_read",
                 "a_graded_try_cannot_be_found", "traffic_cannot_be_counted")


def finished_tasks(
        name: str, record: Mapping[str, Any], report: Optional[Mapping[str, Any]], accelerator: str,
        server_sha256: Optional[str]) -> Optional[Dict[str, Any]]:
    """The graded tasks of an agent step that was cut off, if they meet every rule a whole step has to meet."""
    if "-agent-" not in name or not report or set(report) != AGENT_FIELDS or report["state"] != "incomplete" \
            or report["evidence_tier"] != "managed_local_run" or placement_problem(name, record, accelerator) \
            or agent_problem(name, report, accelerator, server_sha256, cut_off=True):
        return None
    if report["stopped_by"] in UNKNOWN_SPEND or not tokens_agree(report):  # the step's spend is not known
        return None
    trials = [row for row in report["trials"] if row["status"] == "graded"]
    # Tries without a grade are not lost: their spend is charged once, beside the graded tasks.
    others = [row for row in report["trials"] if row["status"] != "graded"]
    return {**report, "trials": trials, "set_aside": [*report["set_aside"], *others]} if trials else None


# Cost and forecast ---------------------------------------------------------------------------------

def tokens_agree(report: Mapping[str, Any]) -> bool:
    """The rows' token total equals the server log's own, where the report carries it. Else no cost figure."""
    summary = report["summary"]
    return "server_log_output_tokens" not in summary or summary["server_log_output_tokens"] == summary["server_output_tokens"]


def log_is_short(report: Mapping[str, Any]) -> bool:
    """Whether an agent received more tokens than the log shows for its try. Then the log lost replies, and no token total is one."""
    return agent.output_known([*report["trials"], *report["set_aside"]])[1]


def uncharged(report: Mapping[str, Any]) -> int:
    """Interrupted tries without a recorded time and token count, as an older Runner left them."""
    return report["summary"]["interrupted_tries"] - sum(bool(row.get("interrupted")) for row in report["set_aside"])


def task_costs(report: Mapping[str, Any]) -> Tuple[List[Optional[float]], List[int]]:
    """Setup, work, tests and server tokens per task, including every recorded earlier try of it."""
    seconds, tokens = [], []
    for row in report["trials"]:
        tries = [old for old in report["set_aside"] if (old["task"], old["trial"]) == (row["task"], row["trial"])] + [row]
        parts = [attempt.get(key) for attempt in tries for key in ("setup_seconds", "agent_seconds", "test_seconds")]
        seconds.append(None if None in parts else round(sum(parts), 1))
        tokens.append(sum(attempt["server_output_tokens"] for attempt in tries))
    return seconds, tokens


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
        times, counts = task_costs(report)
        seconds, tokens = spread(times), spread(counts)
        if uncharged(report) or not tokens_agree(report):
            for recorded in (seconds, tokens):
                recorded.update(partial=True, total=None)
        elif log_is_short(report):
            tokens.update(partial=True, total=None)
        return {"tasks": len(rows), "passed": summary["passed"], "passed_in_time": summary["passed_in_time"], "out_of_time": summary["out_of_time"],
                "unreadable_replies": summary["unreadable_replies"], "tries_interrupted_or_run_again": summary["interrupted_tries"] + summary["run_again"],
                "seconds_per_task": seconds, "output_tokens_per_task": tokens,
                "wall_seconds": report["wall_seconds"]}
    items, metric = report["items"], lane.METRICS[lane.load_panel(report["identity"]["panel_id"])["benchmark"]][0]
    correct = [item for item in items if item["scores"][metric] == 1]
    finished = sum(not item["hit_token_cap"] and not item["empty_answer"] for item in correct)
    seconds = spread([item["seconds"] for item in items])
    return {"questions": len(items), "correct": len(correct), "correct_and_finished": finished, "cut_off": report["summary"]["hit_token_cap"],
            "empty_answers": report["summary"]["empty_answers"], "thinking": report["thinking"],
            "seconds_per_question": seconds, "output_tokens_per_question": spread([item["output_tokens"] for item in items]),
            "seconds_per_correct_and_finished": round(seconds["total"] / finished, 1) if finished and seconds["total"] else None}


# Student's t, 95%, by the number of measured tasks.
_T95 = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201}


def project(values: Sequence[float], more: int, known: float = 0.0) -> Dict[str, float]:
    """The total for `more` further cases like the measured ones. A rough 95% range: costs are skewed and the samples small."""
    mean, width = statistics.mean(values), _T95[len(values)] * statistics.stdev(values) * math.sqrt(1 / len(values) + 1 / more) * more
    return {"expected": known + mean * more, "low": known + max(0.0, mean * more - width), "high": known + mean * more + width}


def _scaled(totals: Mapping[str, float], by: float, digits: int) -> Dict[str, float]:
    return {key: round(value * by, digits) for key, value in totals.items()}


def forecast_agent(name: str, report: Mapping[str, Any]) -> Dict[str, Any]:
    """All 30 reference tasks, of which the 12 measured ones are part."""
    if uncharged(report):
        return {"withheld": "interrupted tries left only partial measurements"}
    if not tokens_agree(report):
        return {"withheld": "the tries' tokens differ from the server log's total"}
    if log_is_short(report):
        return {"withheld": "an agent received more tokens than the server's log shows"}
    rows, pins = report["trials"], agent.load_tasks()
    times, tokens = task_costs(report)
    if None in times:
        return {"withheld": "the time of %d tasks is not known" % times.count(None)}
    rest = max(0.0, report["wall_seconds"] - sum(times)) / len(times)  # images and server start, after charging every recorded try
    times = [value + rest for value in times]
    gpus = settings(name, "cuda")["gpus"]
    hours = _scaled(project(times, 30 - len(times), sum(times)), 1 / 3600, 2)
    worst = sum(task["agent_seconds"] for task in agent.chosen_tasks(pins, "sample_30")) + 30 * statistics.mean(
        [value - row["agent_seconds"] for value, row in zip(times, rows)])
    return {"hours": hours, "gpu_hours": _scaled(hours, gpus, 2), "output_tokens": _scaled(project(tokens, 30 - len(tokens), sum(tokens)), 1, 0),
            "hours_if_every_task_used_all_its_time": round(worst / 3600, 2)}


def forecast_finished(name: str, report: Mapping[str, Any]) -> Dict[str, Any]:
    """The 30 reference tasks from the finished part of a step that was cut off.

    Counts setup, work and tests of the finished tasks only. The task that was cut off is missing, and
    long tasks are the likeliest to be cut off, so this is rather too low.
    """
    rows = report["trials"]
    if uncharged(report):
        return {"withheld": "interrupted tries left only partial measurements"}
    times, tokens = task_costs(report)
    if len(rows) < 3 or None in times:
        known = len(times) - times.count(None)
        return {"withheld": "%d finished tasks with a known time are too few" % known}
    # Every try of a task without a grade is charged once too: interrupted, set aside, or simply ungraded.
    finished = {(row["task"], row["trial"]) for row in rows}
    cut = [old for old in report["set_aside"] if (old["task"], old["trial"]) not in finished]
    parts = [old.get(key) for old in cut for key in ("setup_seconds", "agent_seconds", "test_seconds")]
    if any(type(part) not in (int, float) for part in parts) or any(type(old.get("server_output_tokens")) is not int for old in cut):
        return {"withheld": "a try without a grade has no known time or token count"}
    spent = sum(times) + sum(parts)
    hours = _scaled(project(times, 30 - len(rows), spent), 1 / 3600, 2)
    return {"partial": True, "from": "a part", "from_tasks": len(rows), "hours": hours,
            "gpu_hours": _scaled(hours, settings(name, "cuda")["gpus"], 2),
            "output_tokens": None if log_is_short(report) else _scaled(project(tokens, 30 - len(rows), sum(tokens) + sum(old["server_output_tokens"] for old in cut)), 1, 0)}


def forecast(
        whole: Mapping[str, Mapping[str, Any]], parts: Mapping[str, Mapping[str, Any]],
        accelerator: str) -> Dict[str, Any]:
    """The 30 reference tasks for each model, from measured tasks only. What was not measured is withheld."""
    if accelerator != "cuda":
        return {"withheld": "a rehearsal on a CPU says nothing about cost"}
    result: Dict[str, Any] = {"basis": "Rough 95% ranges from a small sample of tasks, for all 30 reference tasks."}
    for setup in SETUPS:
        name = "%s-agent-native" % setup
        if name in whole:
            result[setup] = forecast_agent(name, whole[name])
        elif name in parts:
            result[setup] = forecast_finished(name, parts[name])
        else:
            result[setup] = {"withheld": "%s was not measured" % name}
    return result


# Packet --------------------------------------------------------------------------------------------

def _seconds(value: Any) -> float:
    if type(value) not in (int, float) or not 0 <= value <= MOST_HOURS * 3600 + GRACE + 60:
        raise PacketError("the packet time does not follow from valid durations")
    return value


def _check_time(
        packet: Mapping[str, Any], load: Callable[[str], Any], *,
        resume_read: Optional[Callable[[str], Optional[bytes]]] = None) -> Dict[str, float]:
    """A kill may charge the packet before the step checkpoint, so use the larger time per step."""
    def lane_seconds(name: str, report: Mapping[str, Any]) -> float:
        if "-agent-" in name:
            return _seconds(report["wall_seconds"])
        attempts = report["attempts"]
        if not isinstance(attempts, list) or not attempts:
            raise PacketError("invalid packet time for %s" % name)
        return sum(_seconds(a["wall_seconds"]) for a in attempts)

    elapsed = {}
    for name, record in packet["steps"].items():
        if name not in STEPS:
            raise PacketError("unknown step in the packet clock")
        elapsed[name] = _seconds(record["seconds"])
        # Cost includes partial agent reports used to make a forecast.
        if measured(record) or name in packet["cost"]:
            try:
                report = load(name + "/report.json")
                if not report:
                    raise PacketError("missing report for a timed step")
                elapsed[name] = max(elapsed[name], lane_seconds(name, report))
            except (KeyError, TypeError, ValueError) as error:
                raise PacketError("invalid packet time for %s" % name) from error
    if resume_read is not None:
        # A stale packet can omit a paid step or still list it as skipped.
        # Reports and interrupted lane checkpoints overlap, so take the maximum.
        interrupted = (packet["running"] or {}).get("name")
        for name in STEPS:
            record = packet["steps"].get(name)
            if name != interrupted and record and (measured(record) or record["problem"] == LATE_RESULT):
                continue
            for filename in ("run.json", "report.json"):
                data = resume_read(name + "/" + filename)
                if data is None:
                    continue
                # A failed report was already charged, but a later attempt
                # may have replaced it before the packet checkpoint advanced.
                receipt = record.get("report_sha256") if filename == "report.json" and record else None
                if name != interrupted and receipt and receipt == hashlib.sha256(data).hexdigest():
                    continue
                try:
                    saved = json.loads(data)
                    # An empty placeholder for a first regrade has no clock
                    # beyond run.json. A replacement must supply its own.
                    if saved or receipt:
                        used = _checkpoint_seconds(name, saved) if filename == "run.json" else lane_seconds(name, saved)
                        elapsed[name] = max(elapsed.get(name, 0.0), used)
                except (KeyError, TypeError, ValueError, PacketError) as error:
                    # Night blocks a damaged checkpoint on its own step. An
                    # interrupted step or a saved report must still account for time.
                    if filename == "run.json" and name != interrupted:
                        continue
                    raise PacketError("invalid packet time for %s" % name) from error
    seconds = sum(elapsed.values())
    if not seconds - 1 <= _seconds(packet["spent_seconds"]) <= packet["hours"] * 3600 + GRACE + 60:
        raise PacketError("the packet time does not follow from its reports or exceeds the budget")
    return elapsed


def _check_step_files(name: str, record: Mapping[str, Any], read: Callable[[str], Optional[bytes]]) -> None:
    for key, filename in (("report_sha256", "report.json"), ("rescore_sha256", "rescore.json")):
        data = read(name + "/" + filename)
        if record.get(key) != (hashlib.sha256(data).hexdigest() if data is not None else None):
            raise PacketError("the %s of %s differs from the packet summary" % (filename, name))


def _has_measurements(steps: Mapping[str, Any]) -> bool:
    # A stopped agent can still contribute graded tasks to the cost forecast.
    # Its receipt survives an interruption even before costs are recomputed.
    return any(measured(record) or ("-agent-" in name and record.get("report_sha256"))
               for name, record in steps.items())


def _inventory_gpus(inventory: Any, accelerator: str) -> List[str]:
    """Text steps rely on this inventory. Keep the ordered names stable across driver updates."""
    if not isinstance(inventory, dict) or inventory.get("accelerator") != accelerator:
        raise PacketError("the packet verdict does not follow from the machine inventory")
    if accelerator != "cuda":
        return []
    cards = inventory.get("gpus")
    if not isinstance(cards, list) or len(cards) < 2 or any(
            not isinstance(card, dict) or not isinstance(card.get("name"), str) or not card["name"].strip()
            for card in cards):
        raise PacketError("the packet verdict does not follow from the inventory. At least two named GPUs are required")
    return [card["name"] for card in cards]


def _libraries(expected: Optional[str], name: str, report: Mapping[str, Any]) -> Optional[str]:
    """Panel and agent identities store the same adjacent-library digest in different places."""
    identity = report["identity"]
    source = identity if "-agent-" in name else identity["server"]
    if "beside_binary_sha256" not in source:  # No library evidence in an older report.
        return expected
    digest = source["beside_binary_sha256"]
    if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or (expected is not None and digest != expected)):
        raise PacketError(LIBRARY_MISMATCH)
    return digest


def _summary(data: bytes) -> Dict[str, Any]:
    try:
        packet = json.loads(data)
    except ValueError as error:
        raise PacketError("cannot read packet.json") from error
    # A nonempty string such as "false" would schedule the second night on resume.
    if (not isinstance(packet, dict) or type(packet.get("passed")) is not bool
            or type(packet.get("second_night")) is not bool
            or packet.get("rehearsal") is not (packet.get("accelerator") != "cuda")):
        raise PacketError("invalid packet flags: this is not a packet B archive of this version")
    required = {"running", "spent_seconds", "problem", "inventory", "server_sha256"}
    if not required <= packet.keys() or not isinstance(packet.get("steps"), dict) or not isinstance(packet.get("cost"), dict):
        raise PacketError("the packet summary is missing required parts")

    if "server_libraries_sha256" in packet and not (
            isinstance(packet["server_libraries_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", packet["server_libraries_sha256"])):
        raise PacketError(LIBRARY_MISMATCH)

    def check_reason(value: Any) -> None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise PacketError("invalid failure or skip reason in the packet summary")

    check_reason(packet["problem"])
    for record in packet["steps"].values():
        if not isinstance(record, dict) or not {"problem", "skipped", "seconds"} <= record.keys():
            raise PacketError("the packet step is missing required parts")
        check_reason(record["problem"])
        check_reason(record["skipped"])
    return packet


def start_packet(
        output: Path, accelerator: str, commit: str, hours: Optional[int],
        second_night: bool = False) -> Dict[str, Any]:
    """A new packet, or the earlier one with its steps and the time it already used.

    `hours` is the total for this folder. It can be raised, never lowered. Left out, it stays as it was.
    """
    def check_hours(value: Any) -> None:
        if not _whole(value, 1) or value > MOST_HOURS:
            raise PacketError("the packet budget must be between 1 and %d whole hours" % MOST_HOURS)

    if hours is not None:
        check_hours(hours)
    fresh: Dict[str, Any] = {
        "packet_version": PACKET_VERSION, "accelerator": accelerator, "rehearsal": accelerator != "cuda",
        "commit": commit, "limits": LIMITS, "hours": hours or HOURS, "second_night": second_night, "inventory": None,
        "server_sha256": None, "received_bytes": received_bytes(output), "steps": {}, "running": None, "spent_seconds": 0.0,
        "problem": None, "passed": False, "cost": {}, "forecast": None, "checks": {}}
    if _over_transfer_limit(fresh["received_bytes"], accelerator):
        raise PacketError("the folder already exceeds the transfer limit")
    fresh["pinned_file_bytes"] = _pinned_transfers(output, accelerator)
    path = output / "packet.json"
    if not path.is_file():
        # A kill can leave paid work without an archive. Preloaded assets
        # and their transfer counters are checked separately above.
        receipts = {step + suffix for step in STEPS for suffix in (".continued", ".gpu.json")}
        for entry in output.iterdir() if output.is_dir() else ():
            step = re.sub(r"\.unfinished-[0-9]+$", "", entry.name)
            prior = step in STEPS and entry.is_dir() and any(entry.iterdir())
            if prior or entry.name in receipts or entry.name == "packet-b.tar.gz":
                raise PacketError("packet.json is missing beside earlier work. Preserve this folder and check the original checkpoint")
        return fresh
    earlier = _summary(path.read_bytes())
    if any(earlier.get(key) != fresh[key] for key in ("packet_version", "accelerator", "commit", "limits")):
        raise PacketError("this folder holds a packet from another version or mode; choose a new folder")
    check_hours(earlier.get("hours"))
    if hours and hours < earlier["hours"]:
        raise PacketError("this folder may already use %d hours in all; --hours can raise that, not lower it. "
                          "Nothing was changed" % earlier["hours"])

    def read(relative: str) -> Optional[bytes]:
        file = output / relative
        return file.read_bytes() if file.is_file() else None

    libraries = earlier.get("server_libraries_sha256")
    # An interrupted lane may have saved newer work. Completed steps, however,
    # are reused without another measurement and must still match their receipts.
    for name in STEPS:
        record = earlier["steps"].get(name)
        if measured(record):
            _check_step_files(name, record, read)
            problem = checked(name, record, lambda file: _load(output / name / file), earlier)  # noqa: B023
            if problem:
                raise PacketError("retained step %s no longer matches its reports: %s" % (name, problem))
        elif "-agent-" in name and name in earlier["cost"] and accelerator == "cuda":
            # A retry can leave a newer partial report. Its cost must still
            # describe this machine before another step can overwrite it.
            try:
                if not _agent_gpus_match(_load(output / name / "report.json"), earlier):
                    raise PacketError("the partial tasks ran on other GPUs than the inventory lists")
            except (KeyError, TypeError, AttributeError, ValueError) as error:
                raise PacketError("cannot read the partial task inventory for %s" % name) from error
        if measured(record) or name in earlier["cost"]:
            try:
                libraries = _libraries(libraries, name, _load(output / name / "report.json"))
            except (KeyError, TypeError, AttributeError, ValueError) as error:
                raise PacketError("cannot read the runtime identity for %s" % name) from error
    if libraries is not None:
        fresh["server_libraries_sha256"] = libraries
    retained = _has_measurements(earlier["steps"])
    gpus = _inventory_gpus(earlier.get("inventory"), accelerator) if retained else None
    _seconds(earlier["spent_seconds"])
    # A first-night checkpoint cannot erase work recorded by a later archive.
    # Compare before charging the interrupted step, which is additional work.
    archive = output / "packet-b.tar.gz"
    if archive.is_file():
        try:
            saved = json.loads(read_archive(archive)["packet.json"])
            if (any(saved[key] != earlier[key] for key in ("packet_version", "accelerator", "commit"))
                    or _seconds(saved["spent_seconds"]) > earlier["spent_seconds"]
                    or any(measured(saved["steps"].get(name)) and not measured(earlier["steps"].get(name)) for name in STEPS)):
                raise PacketError("the packet time or completed steps conflict with the archive. Preserve this folder and check the original checkpoint")
            if _has_measurements(saved["steps"]):
                if _inventory_gpus(saved["inventory"], accelerator) != gpus:
                    raise PacketError("the GPUs in the checkpoint differ from the archived measurements")
            _check_transfers(saved["received_bytes"], fresh["received_bytes"])
            _check_pinned_transfers(saved, fresh["pinned_file_bytes"])
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise PacketError("cannot read the archived checkpoint") from error
    running = earlier["running"]
    if running is not None:  # killed in the middle: that time was used
        timed = ("inventory", "tools", *(setup + "-model" for setup in SETUPS), "strong-check", *STEPS)
        if not isinstance(running, dict) or running.get("name") not in timed:
            raise PacketError("invalid running step in the packet time record")
        earlier["spent_seconds"] += _seconds(running.get("seconds")) + first.HEARTBEAT
    elapsed = _check_time(earlier, lambda file: _load(output / file), resume_read=read)
    if running and running["name"] in STEPS:
        # A kill between the lane write and packet publication can leave
        # yesterday's skip beside today's report. Even if preparation fails
        # next, the archive must describe those files without awarding a pass.
        name = running["name"]
        record = earlier["steps"].get(name)
        if (not measured(record) and (record or {}).get("problem") != LATE_RESULT
                and (output / name / "report.json").is_file()):
            earlier["steps"][name] = {**evidence(output, name), "skipped": None, "seconds": elapsed.get(name, 0.0),
                                      "problem": "interrupted before the packet recorded the result"}
    _check_transfers(earlier.get("received_bytes"), fresh["received_bytes"])
    _check_pinned_transfers(earlier, fresh["pinned_file_bytes"])
    kept = ("inventory", "server_sha256", "steps", "spent_seconds", "problem")
    fresh["checks"] = earlier.get("checks") or {}
    problem = strong_check_problem({**earlier, "checks": fresh["checks"]}, [name for name in STEPS if measured(earlier["steps"].get(name))])
    if problem:
        raise PacketError("retained strong steps have no valid check on record: %s" % problem)
    return {**fresh, "hours": hours or earlier["hours"], "second_night": second_night or earlier["second_night"],
            **{key: earlier[key] for key in kept}}


def measured(record: Optional[Mapping[str, Any]]) -> bool:
    return bool(record) and not record["problem"] and not record["skipped"]


def devices_by_start(server_log: Path) -> List[Dict[str, float]]:
    """Model weight buffers by device, in MiB, for each time the server loaded the model.

    Every start appends to the same log. Read as one, a later start that put everything on one card
    would keep the other card's value from an earlier start.
    """
    text = server_log.read_text(encoding="utf-8", errors="replace") if server_log.is_file() else ""
    starts = re.split(r"llama_model_loader: loaded meta data", text)[1:]
    pattern = r"(\S+?)(?:_Mapped)? model buffer size =\s+([\d.]+) MiB"
    return [{name: float(size) for name, size in re.findall(pattern, part)} for part in starts]


def evidence(work: Path, name: str) -> Dict[str, Any]:
    """What a step left behind, finished or not."""
    def digest(file: str) -> Optional[str]:
        return lane._sha256_file(work / name / file) if (work / name / file).is_file() else None

    gpu = work / (name + ".gpu.json")
    return {"devices": devices_by_start(work / name / "private/server.log"),
            "gpu_memory_added_mb": json.loads(gpu.read_text()) if gpu.is_file() else {},
            "report_sha256": digest("report.json"), "rescore_sha256": digest("rescore.json")}


def run(
        output: Path, accelerator: str, hours: Optional[int] = None, skip: Sequence[str] = (),
        second_night: bool = False, force_failure: Optional[str] = None, attended: bool = False) -> Dict[str, Any]:
    if type(attended) is not bool or type(second_night) is not bool:
        raise PacketError("attended and second_night must be booleans")
    output = output.resolve()
    commit = first.command_output("git", "-C", str(ROOT), "rev-parse", "HEAD").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise PacketError("git cannot name this checkout's commit; clone it with git as the same user who runs this")
    if first.command_output("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no").strip():
        raise PacketError("the checkout has local changes; check out the named commit again")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file_lock(output / ".lock", blocking=False, busy_message="this packet is already running"):
        packet = start_packet(output, accelerator, commit, hours, second_night)
        print(describe_limits(accelerator, skip, packet["hours"], packet["second_night"], attended) + "\n", flush=True)
        Night(output, packet, skip, force_failure, attended).run()
    return packet


class Night:
    """One run of the command: what is left of the plan, in order, with everything on disk after each step."""

    def __init__(self, output: Path, packet: Dict[str, Any], skip: Sequence[str], force_failure: Optional[str], attended: bool = False) -> None:
        self.output, self.packet, self.skip, self.force_failure = output, packet, skip, force_failure
        self.accelerator = packet["accelerator"]
        self.attended = attended or self.accelerator == "cpu"
        self.steps = planned(skip, packet["second_night"], self.attended)
        self.found: Dict[str, str] = {}
        self.models: Dict[str, Optional[str]] = {}  # setup: why its model is not here, or None
        self.speed: Optional[float] = None
        self.card_problems: Dict[str, Optional[str]] = {}
        self.stopped = False
        # Check local limits before preparing tools or fetching a model. A damaged
        # step cannot give itself extra time or prevent an independent panel.
        self.invalid_checkpoints = set()
        # A kill can leave reusable answers or a complete regrade before
        # the first packet receipt. Even a temporarily skipped lane pins
        # the original hardware if its checkpoint can still be resumed.
        self.keep_inventory = _has_measurements(packet["steps"])
        for name in STEPS:
            if measured(packet["steps"].get(name)):
                continue
            try:
                used_seconds(output / name)
                if (output / name / "run.json").is_file():
                    self.keep_inventory = True
                _continuations(output / (name + ".continued"))
            except (PacketError, OSError, ValueError, KeyError, TypeError, AttributeError):
                self.invalid_checkpoints.add(name)

    def save(self) -> None:
        write_json_atomic(str(self.output / "packet.json"), self.packet)

    def publish(self) -> None:
        """Verdict, cost, forecast and the archive to send back. After every step, so that a kill costs one step."""
        current = received_bytes(self.output)
        _check_transfers(self.packet["received_bytes"], current)
        # Checkpoint between downloads. An in-progress reservation can still shrink at EOF.
        pinned = _pinned_transfers(self.output, self.accelerator)
        _check_pinned_transfers(self.packet, pinned)
        self.packet.update(received_bytes=current, pinned_file_bytes=pinned)
        if _over_transfer_limit(current, self.accelerator):
            self.packet["problem"] = self.packet["problem"] or "more was downloaded than allowed"
            self.stopped = True
        conclude(self.packet, lambda file: _load(self.output / file))
        try:
            _check_time(self.packet, lambda file: _load(self.output / file))
        except PacketError as error:
            self.packet.update(passed=False, problem=str(error), cost={}, forecast={"withheld": str(error)})
            self.stopped = True
        self.save()
        write_archive(self.output)

    def left(self) -> float:
        return max(0.0, self.packet["hours"] * 3600 - self.packet["spent_seconds"])

    def fits(self, name: str) -> bool:
        return self.left() >= seconds_needed(name, self.accelerator, used_seconds(self.output / name))

    def open_steps(self, include_blocked: bool = False) -> List[str]:
        return [name for name in self.steps if not measured(self.packet["steps"].get(name))
                and (include_blocked or (name not in self.invalid_checkpoints
                                         and self.packet["steps"].get(name, {}).get("problem") != LATE_RESULT))]

    def timed(self, name: str, most: float, work: Callable[[Mapping[str, bool]], None]) -> Tuple[Optional[str], float, bool]:
        """(problem, seconds, timed out). A lane may finish writing a report during the grace period."""
        packet, clock = self.packet, {"timed_out": False}
        limit = min(most, self.left())
        print("%s ..." % name, flush=True)
        started, problem, detail = time.monotonic(), None, None
        packet["running"] = {"name": name, "seconds": 0.0}
        self.save()
        try:
            with first.heartbeat(packet, self.save), step_clock(limit) as clock:
                if name == self.force_failure:
                    raise PacketError("failure forced for a test")
                work(clock)
        except (Exception, first.StageTimeout, OwnerStop, KeyboardInterrupt) as error:  # noqa: BLE001
            # Whatever went wrong, there must still be an archive to send back.
            detail = str(error)
            by_hand = isinstance(error, (OwnerStop, KeyboardInterrupt)) or detail.startswith("interrupted")
            if clock["timed_out"] or isinstance(error, first.StageTimeout):
                clock["timed_out"] = True
            elif by_hand:
                problem, self.stopped = "stopped by the owner", True
            else:
                problem = first.portable(error)
        elapsed = time.monotonic() - started
        timed_out = clock["timed_out"] or elapsed > limit
        if timed_out and problem is None:
            problem = "the packet's %d hours were used up" % packet["hours"] if self.left() <= most \
                else "the step used its whole limit of %d minutes" % (most // 60)
        seconds = round(elapsed, 1)
        packet["spent_seconds"], packet["running"] = round(packet["spent_seconds"] + seconds, 1), None
        if detail and detail != problem:
            with (self.output / "problems.txt").open("a", encoding="utf-8") as handle:
                handle.write("%s: %s\n" % (name, detail))
            print("   details, not sent back, are in %s" % (self.output / "problems.txt"), flush=True)
        return problem, seconds, timed_out

    def prepare(self, name: str, most: float, work: Callable[[], None]) -> Optional[str]:
        problem, seconds, _ = self.timed(name, most, lambda _clock: work())
        print("   %s in %.0f s" % ("failed: " + problem if problem else "ok", seconds), flush=True)
        return problem

    def look(self) -> None:
        found = first.inventory(self.accelerator)
        gpus = _inventory_gpus(found, self.accelerator)
        if self.keep_inventory:
            if gpus != _inventory_gpus(self.packet["inventory"], self.accelerator):
                raise PacketError("the GPUs changed since the earlier measurements. Resume on the original machine")
        self.packet["inventory"] = found
        problem = inventory_problem(found, self.output, self.accelerator, self.open_steps())
        if problem:
            raise PacketError(problem)
        if (found.get("memory_available_mb") or 16000) < 16000:
            print("   WARNING: only %.0f GB of memory are free. The agent tasks and the server share it."
                  % (found["memory_available_mb"] / 1000), flush=True)

    def tools(self) -> None:
        started = time.monotonic()
        self.found.update(fetch_tools(self.output, self.accelerator, self.steps, self.attended))
        self.speed = self.found.pop("speed")
        previous = self.packet["server_sha256"]
        if previous is not None and previous != self.found["server_sha256"]:
            raise PacketError("the server binary changed between runs. Restore the original runtime before resuming")
        libraries = lane._libraries_digest(Path(self.found["server"]))
        if self.packet.get("server_libraries_sha256", libraries) != libraries:
            raise PacketError(LIBRARY_MISMATCH)
        self.packet["server_libraries_sha256"] = libraries
        self.packet["server_sha256"] = self.found["server_sha256"]
        print("   tools are ready after %.0f minutes" % ((time.monotonic() - started) / 60), flush=True)
        if any("-agent-" in name for name in self.open_steps()):
            unlisted = cards_problem("strong-agent-native", self.accelerator)
            if unlisted:
                print("   the agent steps will not start: %s" % unlisted, flush=True)
            else:
                rated = settings("strong-agent-native", self.accelerator)["limits"].get("assumed_mbit") or agent.rated_mbit()
                print("   agent traffic stops in time to keep its allowance, with room for %s" % overshoot_text(rated), flush=True)

    def model(self, setup: str) -> Optional[str]:
        """Fetch a model before the first step that needs it. Without it, only that model's steps are lost."""
        def work() -> None:
            self.speed = fetch_model(self.output, setup, self.accelerator, self.speed)
            if self.speed and self.speed < NEEDED_MBIT:
                print("   WARNING: %.0f Mbit/s is slower than the %d this night was planned for. Some steps may not "
                      "start." % (self.speed, NEEDED_MBIT), flush=True)

        def check() -> None:
            devices = SETUPS[setup]["gpus"] if self.accelerator == "cuda" else None
            seen = first.on_gpus(devices, lambda: check_model(self.output, setup, self.found, self.accelerator))
            checks = self.packet.setdefault("checks", {})
            earlier = any(measured(record) for name, record in self.packet["steps"].items() if name.startswith(setup + "-"))
            # A later failed check stops what is left; it does not take back what an earlier passed check allowed.
            checks[setup + "_failed_later" if earlier and not seen["passed"] else setup] = seen
            print("   %s, %s tokens read" % ("ok" if seen["passed"] else "FAILED: " + seen["problem"], seen["prompt_tokens"]), flush=True)
            if not seen["passed"]:
                raise PacketError("the model failed its check before its steps: %s" % seen["problem"])

        if setup not in self.models:
            self.models[setup] = self.prepare(setup + "-model", LIMITS["model_download_seconds"], work)
            if setup == "strong" and not self.models[setup] and not self.stopped:
                self.models[setup] = self.prepare("strong-check", CHECK["seconds"], check)
        return self.models[setup]

    def run(self) -> None:
        self.packet["problem"] = None
        if self.open_steps() and not any(map(self.fits, self.open_steps())):
            print("%.1f of %d hours are used, and no step fits into the rest. Nothing is started; what is here stays."
                  % (self.packet["spent_seconds"] / 3600, self.packet["hours"]), flush=True)
        elif self.open_steps():
            for name, most, work in (("inventory", LIMITS["inventory_seconds"], self.look),
                                     ("tools", LIMITS["tools_seconds"], self.tools)):
                problem = self.prepare(name, most, work)
                if problem:
                    self.packet["problem"] = "%s: %s" % (name, problem)
                    self.publish()
                    return
        for name in STEPS:
            self.step(name)
            self.publish()
            if self.stopped:
                return

    def step(self, name: str) -> None:
        record = self.packet["steps"].get(name)
        if measured(record):
            print("%s ... done earlier" % name, flush=True)
        elif record and record["problem"] == LATE_RESULT:
            # A complete checkpoint would otherwise become an instant success on resume.
            print("%s ... %s" % (name, LATE_RESULT), flush=True)
        elif name not in self.steps:
            self.leave_out(name, record)
        elif "-agent-" in name and self.card_problem(name):
            self.not_started(name, record, self.card_problems[name])
        elif name in self.invalid_checkpoints:
            self.not_started(name, record, "invalid time or continuation checkpoint")
        elif not self.fits(name):
            self.not_started(name, record, "only %d minutes of the packet's time were left" % (self.left() // 60))
        elif self.model(name.split("-")[0]):
            if not self.stopped:
                self.not_started(name, record, "its model is not ready (%s)" % self.models[name.split("-")[0]])
        elif not self.fits(name):  # the download took the time
            self.not_started(name, record, "only %d minutes of the packet's time were left" % (self.left() // 60))
        else:
            used = used_seconds(self.output / name)
            problem, seconds, timed_out = self.timed(
                name, step_seconds(name, self.accelerator, used),
                lambda clock: measure(self.output, name, self.found, self.accelerator, clock))
            new = {**evidence(self.output, name), "skipped": None,
                   "seconds": round((record["seconds"] if record else 0.0) + seconds, 1)}
            found = checked(name, new, lambda file: _load(self.output / name / file), self.packet)
            if found == LIBRARY_MISMATCH:
                self.stopped = True
            if timed_out and (not found or (not math.isinf(used) and saved_state(self.output / name) == "complete")):
                problem = LATE_RESULT
            elif problem and found and found.startswith("the run is incomplete"):
                problem = "%s; %s" % (problem, found.split("; ", 1)[-1])
            new["problem"] = problem or found
            self.packet["steps"][name] = new
            print("   %s in %.0f minutes, %.1f of %d hours used" % (
                "FAILED: " + new["problem"] if new["problem"] else "ok", seconds / 60,
                self.packet["spent_seconds"] / 3600, self.packet["hours"]), flush=True)

    def card_problem(self, name: str) -> Optional[str]:
        """Why this machine's network cards keep an agent step from starting, or None. Read once, and kept."""
        limits, why = settings(name, self.accelerator)["limits"], None
        try:
            rated = limits.get("assumed_mbit") or agent.rated_mbit()
            beyond = agent.overshoot_bytes(rated)
            if limits["traffic_gb"] * 10**9 - beyond < beyond:
                why = CARD_TOO_FAST + " rated %d Mbit/s together, so %.1f GB could pass after a stop, which leaves too little " \
                                      "of the traffic allowance" % (rated, beyond / 1e9)
        except lane.HarnessError as error:  # no figure at all: this step does not start, the others go on
            why = "%s, so nothing bounds what could pass after a stop" % error
        self.card_problems[name] = why
        return why

    def leave_out(self, name: str, record: Optional[Mapping[str, Any]]) -> None:
        """A step that was tried stays on record. Leaving it out cannot hide a failure."""
        reason = reason_to_skip(name, self.skip, self.packet["second_night"], self.attended)
        failed = record and record["problem"] and not record["problem"].startswith(NOT_STARTED)
        if not failed and (self.output / name).is_dir():  # killed in the middle, so nothing else is on record
            self.packet["steps"][name] = {**evidence(self.output, name), "skipped": None, "seconds": 0.0,
                                          "problem": "started, and left out before it was finished"}
        elif not failed:
            self.packet["steps"][name] = {"skipped": reason, "problem": None, "seconds": 0.0}
        print("%s ... %s" % (name, reason), flush=True)

    def not_started(self, name: str, record: Optional[Mapping[str, Any]], why: str) -> None:
        print("%s ... not started: %s" % (name, why), flush=True)
        if not record or not record["problem"] or record["problem"].startswith(NOT_STARTED):
            self.packet["steps"][name] = {**evidence(self.output, name), "skipped": None, "problem": NOT_STARTED + why,
                                          "seconds": record["seconds"] if record else 0.0}

    def command(self, hours: Optional[int] = None, second_night: bool = False, keep_skip: bool = True) -> str:
        """The exact command that goes on from here."""
        words = ["python3", str(Path(__file__).resolve()), "run", "--output", str(self.output)]
        words += ["--rehearse-cpu"] if self.accelerator != "cuda" else []
        words += ["--second-night"] if second_night else []
        words += ["--hours", str(hours)] if hours else []
        words += ["--skip", *self.skip] if self.skip and keep_skip else []
        return " ".join(map(shlex.quote, words))


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _agent_gpus_match(report: Mapping[str, Any], packet: Mapping[str, Any]) -> bool:
    if packet["accelerator"] != "cuda":
        return True
    # The driver may be updated between nights.
    names = [gpu["name"] for gpu in packet["inventory"]["gpus"]]
    cards = report["machine"]["gpus"]
    return isinstance(cards, list) and [line.split(", ")[0] for line in cards] == names


def checked(
        name: str, record: Mapping[str, Any], load: Callable[[str], Any], packet: Mapping[str, Any]) -> Optional[str]:
    try:
        report = load("report.json")
        problem = step_problem(
            name, record, report, load("rescore.json"), packet["accelerator"], packet["server_sha256"])
        if not problem:
            try:
                _libraries(packet.get("server_libraries_sha256"), name, report)
            except PacketError as error:
                return str(error)
        if not problem and "-agent-" in name and not _agent_gpus_match(report, packet):
            return "the tasks ran on other GPUs than the inventory lists"
        return problem
    except (KeyError, TypeError, IndexError, AttributeError, ValueError):
        return "its report is missing required parts"


def conclude(packet: Dict[str, Any], load: Callable[[str], Any]) -> None:
    """The verdict, the cost of each step and the forecast, all from the reports alone."""
    steps = packet["steps"]
    whole = {name: load(name + "/report.json") for name in STEPS if measured(steps.get(name))}
    # Older archives have no packet-level digest. Compare the identities
    # they do contain before using reports or partial costs together.
    libraries = packet.get("server_libraries_sha256")
    for name, report in whole.items():
        libraries = _libraries(libraries, name, report)
    parts = {}
    for name in STEPS:
        if name not in whole and (steps.get(name) or {}).get("report_sha256"):
            with contextlib.suppress(KeyError, TypeError, IndexError, AttributeError, ValueError):
                part = finished_tasks(
                    name, steps[name], load(name + "/report.json"), packet["accelerator"], packet["server_sha256"])
                if part and _agent_gpus_match(part, packet):
                    with contextlib.suppress(PacketError):
                        libraries = _libraries(libraries, name, part)
                        parts[name] = part
    packet["cost"] = {name: cost(name, report) for name, report in whole.items()}
    for name, part in parts.items():
        scheduled = part["summary"]["scheduled"]
        packet["cost"][name] = {
            **cost(name, part), "cut_off_after": "%d of %d tasks" % (len(part["trials"]), scheduled)}
    for name, report in {**whole, **parts}.items():
        if "-agent-" in name:
            packet["cost"][name]["traffic_gb"] = round(report["traffic"]["bytes"] / 1e9, 2)
    packet["forecast"] = forecast(whole, parts, packet["accelerator"])
    packet["passed"] = bool(whole) and not packet["problem"] and all(
        name in steps and not steps[name]["problem"] for name in STEPS)


# Archive -------------------------------------------------------------------------------------------

ARCHIVED = ["packet.json"] + ["%s/%s" % (name, file) for name in STEPS for file in ("report.json", "rescore.json")]


def write_archive(output: Path) -> Path:
    """Reports only, named one by one. Nothing is collected by pattern."""
    files = {name: (output / name).read_bytes() for name in ARCHIVED if (output / name).is_file()}
    # The reports hold no path by design. This is the last check that it stayed so.
    places = (output, Path.home(), ROOT, lane.default_cache())
    private: Set[str] = {str(path) for place in places for path in (place, place.resolve()) if len(str(path)) > 2}
    for name, data in files.items():
        if any(text in data.decode("utf-8") for text in private):
            raise PacketError("%s would reveal a local path, so no archive was written" % name)
    sums = ("%s  %s\n" % (hashlib.sha256(data).hexdigest(), name) for name, data in sorted(files.items()))
    files["SHA256SUMS"] = "".join(sums).encode()
    target, unfinished_file = output / "packet-b.tar.gz", output / ".packet-b.unfinished"
    with tarfile.open(unfinished_file, "w:gz") as bundle:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo("packet-b/" + name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    os.replace(unfinished_file, target)
    return target


def read_archive(archive: Path) -> Dict[str, bytes]:
    files: Dict[str, bytes] = {}
    try:
        with tarfile.open(archive) as bundle:
            for member in bundle:
                name = member.name[len("packet-b/"):]
                if not member.isfile() or member.name != "packet-b/" + name or name in files \
                        or name not in ARCHIVED + ["SHA256SUMS"] or member.size > 20_000_000:
                    raise PacketError("unexpected entry in the archive")
                files[name] = bundle.extractfile(member).read()  # type: ignore[union-attr]
    except (tarfile.TarError, EOFError, OSError, zlib.error):
        raise PacketError("the archive is damaged or is not a packet archive") from None
    lines = files.pop("SHA256SUMS", b"").decode().splitlines()
    sums = dict(reversed(line.split("  ", 1)) for line in lines)
    if sums != {name: hashlib.sha256(data).hexdigest() for name, data in files.items()} or "packet.json" not in files:
        raise PacketError("the archive does not match its digests")
    return files


def verify(archive: Path, commit: Optional[str] = None) -> Dict[str, Any]:
    """Offline check of a returned archive. Applies every acceptance rule again to the raw reports.

    This shows that the reports are complete, consistent and exactly the runs packet B asks
    for. It cannot show who wrote them: the archive is not signed.
    """
    try:
        files = read_archive(archive)
        return _verdict(files, _summary(files["packet.json"]), commit)
    except (KeyError, TypeError, IndexError, AttributeError, ValueError):
        raise PacketError("the packet summary is missing required parts") from None


def _verdict(files: Mapping[str, bytes], packet: Mapping[str, Any], commit: Optional[str]) -> Dict[str, Any]:
    if packet["running"] is not None:
        raise PacketError("an archive cannot contain an unfinished packet clock")
    accelerator = packet["accelerator"]
    if packet.get("packet_version") != PACKET_VERSION or accelerator not in first.RUNTIMES \
            or packet["limits"] != LIMITS or not _whole(packet["hours"], 1) \
            or packet["hours"] > MOST_HOURS:
        raise PacketError("this is not a packet B archive of this version")
    if not re.fullmatch(r"[0-9a-f]{40}", packet["commit"] or "") or (commit and packet["commit"] != commit):
        raise PacketError("the archive does not come from the expected commit")

    def load(name: str) -> Any:
        return json.loads(files[name]) if name in files else None

    again, problems, skipped = {**packet, "steps": {}}, {}, {}
    for name in STEPS:
        record = packet["steps"].get(name)
        if record is None:
            problems[name] = "did not run"
            continue
        _check_step_files(name, record, files.get)
        again["steps"][name] = dict(record)
        if record["skipped"]:
            allowed = (LEFT_OUT, LATER)
            if record["skipped"] not in allowed or record["problem"] or record.get("report_sha256"):
                raise PacketError("%s is marked as skipped, and that cannot be right" % name)
            skipped[name] = record["skipped"]
            continue
        problem = record["problem"] or checked(
            name, record, lambda file: load("%s/%s" % (name, file)), packet)  # noqa: B023
        again["steps"][name]["problem"] = problem
        if problem:
            problems[name] = problem
    if set(again["steps"]) != set(packet["steps"]):
        raise PacketError("the packet summary is missing required parts or has unknown steps")
    done = [name for name in STEPS if measured(again["steps"].get(name))]
    problem = strong_check_problem(packet, done)
    if problem:
        problems["check"] = again["problem"] = problem
    if _has_measurements(again["steps"]):
        _inventory_gpus(packet["inventory"], accelerator)
    if packet["problem"]:
        problems["packet"] = packet["problem"]
    received = packet["received_bytes"]
    _check_transfers(received)
    _check_pinned_transfers(packet)
    if _over_transfer_limit(received, accelerator):
        problems["traffic"] = again["problem"] = "more was downloaded than allowed"
    conclude(again, load)
    _check_time(again, load)
    if packet["passed"] != again["passed"] or not first._same(packet["cost"], again["cost"]) \
            or not first._same(packet["forecast"], again["forecast"]):
        raise PacketError("the packet's own verdict, cost or forecast does not follow from its reports; "
                          "is this a checkout of the packet's commit? %s" % json.dumps(problems))
    two_gpus = accelerator == "cuda" and any(name.startswith("strong-") for name in done)
    return {
        "digests_match": True, "commit": packet["commit"], "accelerator": accelerator, "passed": again["passed"],
        "consistent_with_two_gpu_cuda": again["passed"] and two_gpus, "measured": done, "skipped": skipped,
        "problems": problems, "hours_used": round(packet["spent_seconds"] / 3600, 2), "cost": again["cost"],
        "forecast": again["forecast"]}


# Command line --------------------------------------------------------------------------------------

def closing_words(night: Night) -> str:
    """What was reached, what was not, and the exact command for what comes next."""
    packet, steps = night.packet, night.packet["steps"]
    done = [name for name in night.steps if measured(steps.get(name))]
    lines = ["%d of %d planned steps are measured." % (len(done), len(night.steps))]
    lines += ["  not measured: %s: %s" % (name, steps[name]["problem"] if name in steps else "did not run")
              for name in night.steps if name not in done]
    for name in STEPS:
        if name not in night.steps and (steps.get(name) or {}).get("problem"):
            lines.append("An earlier failure remains on record for %s." % name)
    if any(isinstance(value, dict) and value.get("partial") for value in packet["forecast"].values()):
        lines.append("Partial forecasts can be too low because longer tasks are more likely to be missing.")
    if packet["problem"]:
        lines.append("Stopped at %s" % packet["problem"])
    blocked = [name for name in night.open_steps() if CARD_TOO_FAST in ((steps.get(name) or {}).get("problem") or "")]
    if blocked:
        lines += ["%s cannot run on this machine, and no command here changes that: its network cards are rated too fast"
                  % ", ".join(blocked),
                  "for the traffic limit to hold. Measure them on a machine whose cards are rated %d Mbit/s or less together."
                  % fastest_card_for_agents(settings(blocked[0], night.accelerator)["limits"]["traffic_gb"])]
    if [name for name in night.open_steps() if name not in blocked]:
        more = None if any(map(night.fits, night.open_steps())) else min(MOST_HOURS, packet["hours"] + HOURS)
        if more:
            lines.append("The %d hours of this folder are used up, so the same command would do nothing."
                         % packet["hours"])
        if more == packet["hours"]:
            lines.append("That is also the most a folder may use. Start again in a new folder.")
        else:
            lines += ["What is measured is kept. To go on%s:" % (" with %d more hours" % HOURS if more else ""),
                      "  " + night.command(more)]
    elif [name for name in night.open_steps(include_blocked=True) if name not in blocked]:
        lines.append("A step cannot safely resume. Keep this archive and use a new folder to repeat it.")
    elif not packet["second_night"]:
        lines += ["That was the first night. For the second one, with thinking on:",
                  "  " + night.command(min(MOST_HOURS, packet["hours"] + HOURS), second_night=True)]
    left_out = [name for name in STEPS if (steps.get(name) or {}).get("skipped") == LEFT_OUT]
    if left_out:
        lines += ["Left out as asked: %s. To measure them too:" % ", ".join(left_out),
                  "  " + night.command(None if any(map(night.fits, left_out)) else min(MOST_HOURS, packet["hours"] + HOURS),
                                       second_night=packet["second_night"], keep_skip=False)]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    show = actions.add_parser("limits", help="Show every step and its limits, and start nothing.")
    execute = actions.add_parser("run")
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--force-failure", choices=("inventory", "tools", "small-model", "strong-model", "strong-check", *STEPS),
                         help="Fail at this step, to test the partial archive.")
    words = sorted({word for name in STEPS for word in (name, *name.split("-"))})
    for action in (show, execute):
        action.add_argument("--skip", nargs="+", default=[], choices=words, metavar="STEP",
                            help="Leave out a step, or all steps with this word: %s." % ", ".join(
                                word for word in words if "-" not in word))
        action.add_argument("--second-night", action="store_true",
                            help="Also the steps with thinking on and the small model's agent tasks.")
        action.add_argument("--hours", type=int, choices=range(1, MOST_HOURS + 1), metavar="N",
                            help="The most time for this folder, all runs counted. Default %d. It can only be raised."
                            % HOURS)
        action.add_argument("--rehearse-cpu", action="store_true",
                            help="Same steps with a tiny model on a CPU. Never counts as GPU evidence.")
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
            print(describe_limits(accelerator, args.skip, args.hours or HOURS, args.second_night))
            return 0
        packet = run(args.output, accelerator, args.hours, args.skip, args.second_night, args.force_failure)
    except (RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    night = Night(args.output.resolve(), packet, args.skip, None)
    print("\n" + json.dumps({"cost": packet["cost"], "forecast": packet["forecast"]}, indent=2))
    print("\n%s\n\nSend back: %s" % (closing_words(night), args.output.resolve() / "packet-b.tar.gz"))
    return 3 if night.open_steps(include_blocked=True) or packet["problem"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
