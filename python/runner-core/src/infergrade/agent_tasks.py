"""Experimental: run pinned Terminal-Bench tasks against one local model server.

Terminal-Bench 2.1, or 4.1 if the request names it. Harbor starts each task in its own
container. Its agent writes every prompt and reads every reply: Terminus 2, or Pi if the
request names it. The task's own tests decide whether it passed. This module chooses nothing
but the pinned task list, the agent, the limits and the server settings, and counts outcomes.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import stat
import statistics
import tarfile
import tempfile
import urllib.parse
import urllib.request
import subprocess
import sys
import threading
import time
import uuid
from typing import Tuple, Any, Callable, Dict, Iterator, List, Mapping, Optional, Union

from . import __version__, agent_model_gate, agent_pi, agent_protocol, public_harness as lane
from .atomic_json import write_json_atomic
from .process_locks import file_lock
from .statistical_bounds import wilson_score_interval

REQUEST_VERSION = "infergrade.agent_task_request.experimental_v1"
REPORT_VERSION = "infergrade.agent_task_report.experimental_v1"
LIMITS = {"turns_per_task": (1, 1000), "output_tokens_per_reply": (16, 65536), "total_output_tokens": (1, 50_000_000),
          "wall_seconds": (60, 14 * 24 * 3600), "time_multiplier": (1, 10), "free_disk_gb": (5, 1000)}
# assumed_mbit: for a rehearsal on a machine whose cards state no speed; it replaces the card's rated speed.
# agent_seconds_per_task: the most time an agent gets for one task, where the task itself allows more.
OPTIONAL_LIMITS = {"traffic_gb": (1, 1000), "assumed_mbit": (1, 100000),  # image downloads, and everything the task containers send and receive
                   "agent_seconds_per_task": (60, 8 * 3600)}
BENCHMARKS = ("terminal-bench-2.1", "terminal-bench-4.1")  # the first runs if a request names none
PULL_AHEAD = 2 * 10**9  # booked while an image is fetched, because Docker does not say how far it is
# How a trial can end and still be a result of this setup. The task's tests ran in each case.
_SCORED_ENDINGS = {None: "finished", "AgentTimeoutError": "out_of_time"}
_LABEL = "infergrade.agent-run"
# What Harbor 0.30.0 writes into a trial's lock where a job file says nothing.
_HARBOR_ENVIRONMENT = {"cpu_enforcement_policy": "auto", "memory_enforcement_policy": "auto"}
_HARBOR_VERIFIER = {"environment_mode": "shared"}  # a task of Terminal-Bench 4.1 has "separate": its tests get a container of their own
_COMPOSE_PROJECT = "com.docker.compose.project"  # Docker Compose's own label on what it starts
_TESTS_NAME_LENGTH = 63  # Harbor 0.30.0 keeps the name of the tests' container set this short
TERMINUS = {"name": "terminus-2", "version": "2.0.0"}  # what runs if a request names no agent. The pinned Harbor fixes the version
NO_REPLY = "no_reply_on_record"  # the agent ended by itself, and neither it nor the server's log shows a reply
NOT_IN_ITS_RECORD = "the_agent_recorded_no_reply"  # the same, but the server's log shows one, or could not be read
CANCELLED = "error:CancelledError"
AFTER_ITS_WORK = "stopped_after_the_agents_work"  # by a stop or a kill, before or during the tests: the answer was given
REMOVED = "its_containers_were_removed"  # by a stop, before the try had ended. Harbor names whatever failed next
# How a try ends that was stopped before its answer was whole. Harbor's own resume runs exactly these again. A try that
# was stopped after its agent's work is stricter here: Harbor would run it again, but its answer was given.
CUT_SHORT = ("no_result", CANCELLED, REMOVED)
NO_PASS_SHOWN = "the_tests_show_no_pass"  # Harbor wrote 1, and the task's own test listing shows a failure, or no test that passed
TIME_RAN_ON = "time_ran_on_without_the_agent"  # the machine slept or its clock jumped, and Harbor counted that as the agent's time
SLEEP_ALLOWED = 30  # seconds. Harbor 0.30.0 lets its deadline pass by this much before it takes the clock's word for it
TERMINAL_GONE = b"Session has ended, breaking out of agent loop"  # Harbor's own line, in a file that no container can reach
TEST_COUNTS = ("tests", "passed", "failed", "skipped", "pending", "other")  # as the tests' own listing names them
GATE_LOG = "gate.jsonl"  # in a Pi try's folder: what the gate wrote down of each request
MAX_TRIES = 2  # for a trial that ended without a grade. A graded one is never run again.
# In the output of the tests' own setup: an install that the agent left running still holds the package manager.
_PACKAGE_LOCK = re.compile(rb"Could not get lock /var/(?:lib|cache)/(?:dpkg|apt)/|Unable to acquire the dpkg frontend lock")


def load_tasks(benchmark: str = BENCHMARKS[0]) -> Dict[str, Any]:
    if benchmark not in BENCHMARKS:
        raise lane.HarnessError("benchmark must be %s" % " or ".join(BENCHMARKS))
    listed = lane._resources() / ("agent_tasks/%s.json" % benchmark)
    if not listed.is_file():
        raise lane.HarnessError("this copy of Runner does not carry the task list of %s" % benchmark)
    return lane._load(listed)


def samples(pins: Mapping[str, Any]) -> List[str]:
    """The names of a benchmark's samples, smallest first."""
    return sorted((name for name in pins if re.fullmatch(r"sample_\d+", name)), key=lambda name: int(name[7:]))


def chosen_tasks(pins: Mapping[str, Any], name: str) -> List[Dict[str, Any]]:
    """The tasks of a named sample, in its fixed order, or of one task by name."""
    by_name = {task["name"]: task for task in pins["tasks"]}
    if name in samples(pins):
        return [by_name[task] for task in pins[name]]
    if name == "all":
        return list(pins["tasks"])
    if name in by_name:
        return [by_name[name]]
    left_out = next((task["why"] for task in pins.get("left_out", ()) if task["name"] == name), None)
    if left_out:
        raise lane.HarnessError("%s is left out of this lane: %s" % (name, left_out))
    raise lane.HarnessError("tasks must be %s, all or the name of one task" % ", ".join(samples(pins)))


def benchmark_of(request: Mapping[str, Any]) -> str:
    return request.get("benchmark", BENCHMARKS[0])


def separate_tests(tasks: Any) -> bool:
    """Whether any of these tasks has its tests run in a container of their own, which Harbor starts without the guard."""
    return any(task.get("verifier_mode") == "separate" for task in tasks)


def agent_cap(request: Mapping[str, Any], pins: Mapping[str, Any]) -> Optional[int]:
    """The most seconds an agent gets for one task: the request's, else the benchmark's own default here, else none."""
    return request["limits"].get("agent_seconds_per_task", pins.get("agent_seconds_per_task"))


def agent_deadline(task: Mapping[str, Any], multiplier: float, cap: Optional[float] = None) -> float:
    """As Harbor 0.30.0 works it out: the task's own time, cut to the cap, then stretched."""
    return min(task["agent_seconds"], cap or float("inf")) * multiplier


def validate_request(payload: Any) -> Dict[str, Any]:
    request = lane._exact(payload, "request", {"request_version": str, "tasks": str, "trials": int, "protocol": str, "model": dict,
                                               "server": dict, "limits": dict}, {"sampler": dict, "agent": dict, "benchmark": str})
    if request["request_version"] != REQUEST_VERSION:
        raise lane.HarnessError("request_version must be %s" % REQUEST_VERSION)
    if not 1 <= request["trials"] <= 5:
        raise lane.HarnessError("trials must be between 1 and 5")
    chosen = chosen_tasks(load_tasks(benchmark_of(request)), request["tasks"])
    agent = request.get("agent", TERMINUS)
    if separate_tests(chosen):
        # Harbor starts the tests' container without the guard's file, so it carries no label of this run and no
        # counted network. And nobody has looked at how Pi's gate closes before tests that start elsewhere.
        if agent.get("name") == agent_pi.NAME:
            raise lane.HarnessError("%s runs with %s only" % (benchmark_of(request), TERMINUS["name"]))
        if isinstance(request["limits"], dict) and "traffic_gb" in request["limits"]:
            raise lane.HarnessError("limits.traffic_gb cannot be kept for %s: the tests run in a container whose traffic is not counted" % benchmark_of(request))
    if agent.get("name") == agent_pi.NAME:
        agent_pi.check(agent, request)
    elif agent != TERMINUS:
        raise lane.HarnessError("agent must be %s %s or %s" % (TERMINUS["name"], TERMINUS["version"], agent_pi.NAME))
    needed = [name for name in LIMITS if name != "turns_per_task" or not _with_pi(request)]
    lane._exact(request["limits"], "limits", dict.fromkeys(needed, int), dict.fromkeys(OPTIONAL_LIMITS, int))
    for name, (low, high) in {**LIMITS, **OPTIONAL_LIMITS}.items():
        if name in request["limits"] and not low <= request["limits"][name] <= high:
            raise lane.HarnessError("limits.%s must be between %d and %d" % (name, low, high))
    checked = lane.validate_request({key: value for key, value in {**_as_panel(request), "request_version": lane.REQUEST_VERSION}.items()})
    if request["server"].get("mode") == "managed":
        _room(request["server"]["context_tokens"], request["limits"])
    return {**request, **{key: checked[key] for key in ("model", "server", "sampler") if key in checked}}


def _with_pi(request: Mapping[str, Any]) -> bool:
    return request.get("agent", TERMINUS)["name"] == agent_pi.NAME


def _room(context: int, limits: Mapping[str, int]) -> int:
    """Input tokens left beside one full reply. Terminus 2 summarizes when fewer than 8,000 are free."""
    room = context - limits["output_tokens_per_reply"]
    if room < 16384:
        raise lane.HarnessError("the server's context must be at least 16384 tokens larger than limits.output_tokens_per_reply")
    return room


def _as_panel(request: Mapping[str, Any]) -> Dict[str, Any]:
    """The same model, server, sampler and reply limit in the benchmark lane's form, to share its checks."""
    limits = {"output_tokens_per_item": request["limits"]["output_tokens_per_reply"], "total_output_tokens": request["limits"]["total_output_tokens"],
              "wall_seconds": min(request["limits"]["wall_seconds"], 7 * 24 * 3600), "request_timeout_seconds": 7200}
    return {"panel": "ifbench-30-v1", "limits": limits, **{key: request[key] for key in ("protocol", "model", "server", "sampler") if key in request}}


def job_config(request: Mapping[str, Any], task: Mapping[str, Any], dataset: Path, guard: Path, jobs: Path, base: str, context: int,
               cap: Optional[int] = None) -> Dict[str, Any]:
    """One Harbor job: one task, once, with no retry. `cap` is the most seconds the agent gets, in Harbor's own option."""
    settings, limits, room = lane.generation_config(_as_panel(request)), request["limits"], _room(context, request["limits"])
    # With Terminus 2, a client timeout inside a turn can make Harbor ask again without a logged generation.
    # Let the trial or Runner stop it first, including the one-second deadline polling interval.
    reply_timeout = max(settings["timeout"], limits["wall_seconds"] + 60)
    agent = agent_pi.block(request, context) if _with_pi(request) else {
             "name": "terminus-2", "model_name": "openai/" + (request["server"].get("model_name") or request["model"]["label"]), "base_url": base,
             "kwargs": {"max_turns": limits["turns_per_task"], "suppress_max_turns_warning": True, "record_terminal_session": False,
                        "temperature": settings["temperature"],
                        "model_info": {"max_input_tokens": room, "max_output_tokens": limits["output_tokens_per_reply"],
                                       "input_cost_per_token": 0, "output_cost_per_token": 0},
                        "llm_call_kwargs": {"max_tokens": limits["output_tokens_per_reply"], "seed": settings["seed"], "extra_body": settings["extra_body"],
                                            "timeout": reply_timeout}}}
    if cap is not None:
        agent = {**agent, "max_timeout_sec": float(cap)}
    return {"job_name": "job", "jobs_dir": str(jobs), "n_concurrent_trials": 1, "n_samples": 1, "quiet": True, "retry": {"max_retries": 0},
            "agent_timeout_multiplier": float(limits["time_multiplier"]), "agents": [agent],
            "environment": {"type": "docker", "delete": True, "extra_docker_compose": [str(guard), *([str(relay_file(guard))] if _with_pi(request) else [])]}, "tasks": [{"path": str(dataset / task["name"])}]}


def relay_file(guard: Path) -> Path:
    return guard.parent / "model-relay.yaml"


# Docker ---------------------------------------------------------------------------------------

def docker(*arguments: str, timeout: float = 60, tick: Callable[[], None] = lambda: None) -> str:
    """`tick` runs every second, so that a long download keeps its time on record."""
    with subprocess.Popen(["docker", *arguments], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as child:
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    output = child.communicate(timeout=1)[0]
                    break
                except subprocess.TimeoutExpired:
                    tick()
                    if time.monotonic() > deadline:
                        raise
        except BaseException:
            child.kill()
            raise
    if child.returncode:
        raise lane.HarnessError("docker %s failed" % arguments[0])
    return output.strip()


def check_docker(tasks: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """What Docker offers, refused early if a scheduled task needs more."""
    found = json.loads(docker("info", "--format", "{{json .}}"))
    offered = {"architecture": found.get("Architecture"), "cpus": found.get("NCPU") or 0, "memory_mb": (found.get("MemTotal") or 0) // 2**20, "version": found.get("ServerVersion")}
    if found.get("OSType") != "linux":
        raise lane.HarnessError("Docker must run Linux containers")
    # A task's tests can ask for more than its own container. The two never run at once.
    cpus, memory = (max(max(task[name], task.get("verifier_" + name, 0)) for task in tasks) for name in ("cpus", "memory_mb"))
    if offered["cpus"] < cpus or offered["memory_mb"] < 0.95 * memory:
        raise lane.HarnessError("Docker has %d CPUs and %d MB of memory, and a scheduled task needs more" % (offered["cpus"], offered["memory_mb"]))
    return {**offered, "emulated": offered["architecture"] not in ("x86_64", "amd64")}


def _pinned(task: Mapping[str, Any]) -> str:
    return "%s@%s" % (task["image"].rsplit(":", 1)[0], task["image_digest"])


def _image_id(name: str) -> Optional[str]:
    """None only if Docker says the image is not here. Any other trouble must not make a user's image look new."""
    done = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", name], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    if done.returncode and "no such image" not in done.stderr.lower():
        raise lane.HarnessError("docker image inspect failed")
    return done.stdout.strip() or None if done.returncode == 0 else None


def pull(task: Mapping[str, Any], timeout: float, note: Callable[[Dict[str, Any]], None] = lambda image: None, tick: Callable[[], None] = lambda: None) -> None:
    """Fetch the pinned image and give it the name the task asks for. `note` gets what was here before.

    A task whose tests run in a container of their own names that image too (`more_images`, each by digest). It is
    fetched now, so that Harbor finds it and fetches nothing itself."""
    pinned, more = _pinned(task), list(task.get("more_images", ()))
    before = {"pinned": pinned, "tag": task["image"], "was_here": _image_id(pinned) is not None, "tag_was": _image_id(task["image"])}
    if more:
        before["more"] = [{"pinned": name, "was_here": _image_id(name) is not None} for name in more]
    note(before)
    started = time.monotonic()
    docker("pull", "-q", "--platform", "linux/amd64", pinned, timeout=max(60, timeout), tick=tick)
    docker("tag", pinned, task["image"])
    for name in more:
        docker("pull", "-q", "--platform", "linux/amd64", name, timeout=max(60, timeout - (time.monotonic() - started)), tick=tick)


def put_back(image: Optional[Mapping[str, Any]]) -> None:
    """Leave this machine's images as they were before the task."""
    if not image:
        return
    with contextlib.suppress(lane.HarnessError, subprocess.SubprocessError):
        now = _image_id(image["tag"])
        if now is None or now != _image_id(image["pinned"]):
            pass  # someone gave the name to another image since, so it is no longer ours to move
        elif image["tag_was"]:
            docker("tag", image["tag_was"], image["tag"])
        elif not image["was_here"]:  # else it was here without a name, and removing the new name would delete it
            docker("rmi", image["tag"])
    with contextlib.suppress(lane.HarnessError, subprocess.SubprocessError):
        if not image["was_here"]:
            docker("rmi", image["pinned"])
    for other in image.get("more", ()):
        with contextlib.suppress(lane.HarnessError, subprocess.SubprocessError):
            if not other["was_here"]:
                docker("rmi", other["pinned"])


def image_disk() -> Path:
    """The nearest folder of this machine to where Docker keeps its images, to see how much room is left there."""
    folder = Path(docker("info", "--format", "{{.DockerRootDir}}") or "/")
    while not folder.exists():  # with Docker in a virtual machine there is no such folder here
        folder = folder.parent
    return folder


class Traffic:
    """What a run's tasks move over the network, over all its tries. Only with `limits.traffic_gb`.

    Read from this machine's own counters for the network bridge that Docker makes for the task, so nothing
    inside the task is touched. Sampled usage is a stop threshold, not a wire-level quota.
    An interrupted try or lost counter permanently disqualifies the run from completion.
    """

    COUNTERS = Path("/sys/class/net")

    def __init__(self, record: Dict[str, Any], run_id: str, limit_gb: Optional[int], assumed_mbit: Optional[int] = None) -> None:
        self.limit, self.run_id = limit_gb, run_id
        self.kept = record.get("traffic") or {"bytes": 0, "longest_gap_seconds": 0.0}
        if limit_gb:  # worked out again at every start: a resume may run on a faster link
            rated = assumed_mbit or rated_mbit()
            self.kept.update(rated_mbit=rated, stop_at_bytes=limit_gb * 10**9 - overshoot_bytes(rated))
        if limit_gb and (record.get("trying") or self.kept.get("pulling") or (record.get("attempts", 1) > 1 and not record.get("traffic"))):
            self.unknown()
        record["traffic"] = self.kept if limit_gb else None  # not counted is not zero
        self.new_task()

    def new_task(self) -> None:
        if getattr(self, "bridge", None) is not None:
            self.close()  # the last task's network must be seen gone, and its last unread moment charged
        self.bridge: Optional[Path] = None
        self.counted, self.reads, self.gone = (0, 0), 0, False
        self.looked = self.started = self.read_at = self.absent_at = time.monotonic()

    def book(self, count: int) -> None:
        self.kept["bytes"] += count

    def pull_failed(self, image: str) -> None:
        """What a failed or stopped pull moved is not known yet. Its reservation stays booked until the image is here."""
        failed = self.kept.setdefault("failed_pulls", {})
        failed[image] = failed.get(image, 0) + 1
        self.kept.pop("pulling", None)

    def pulled(self, image: str, was_here: bool, size: Callable[[], int]) -> Optional[str]:
        """Charge an image's unpacked size for this pull, and once more for each earlier one that failed."""
        failed = self.kept.get("failed_pulls", {}).get(image, 0)
        pulls = failed + (not was_here)
        moved = size() if pulls else 0
        if moved < 0:
            return self.unknown()
        self.book(moved * pulls - PULL_AHEAD * (1 + failed))
        if failed:
            del self.kept["failed_pulls"][image]
            if not self.kept["failed_pulls"]:
                del self.kept["failed_pulls"]
        del self.kept["pulling"]
        return self.over()

    def charge_tail(self, limit: float) -> Optional[str]:
        """The network was seen gone. What it carried since the last reading is charged at full rate, both ways."""
        tail = time.monotonic() - self.read_at
        self.gone = True
        if tail > limit:
            return self.unknown()
        self.book(int(math.ceil(tail * self.kept["rated_mbit"] * 1e6 / 8 * 2)))
        self.kept["tails_seconds"] = round(self.kept.get("tails_seconds", 0.0) + tail, 2)
        return self.over()

    def close(self) -> Optional[str]:
        """End the count for this task: its network must be verifiably gone. Otherwise the traffic is unknown."""
        if not self.limit or self.bridge is None or self.gone or self.kept.get("unknown"):
            return self.over()
        try:
            if self.bridge.parent.exists() or self._networks():
                return self.unknown()  # still there: what it carries from now on would go uncounted
        except (OSError, lane.HarnessError, subprocess.SubprocessError):
            return self.unknown()
        return self.charge_tail(CUT_SECONDS)

    def unknown(self) -> str:
        self.kept["unknown"] = True
        return "traffic_cannot_be_counted"

    def _networks(self) -> List[str]:
        return docker("network", "ls", "-q", "--no-trunc", "--filter", "label=%s=%s" % (_LABEL, self.run_id), timeout=1).split()

    def look(self) -> Optional[str]:
        """Count both directions independently. Never refund bytes after a reset, and book before judging."""
        if not self.limit:
            return None
        if self.kept.get("unknown"):
            return "traffic_cannot_be_counted"
        if self.gone:
            return self.over()  # the task's network is gone, and nothing moves over it any more
        try:
            if self.bridge is None:
                asked = time.monotonic()
                found = self._networks()
                if not found and time.monotonic() - self.started < NETWORK_WAIT:
                    self.absent_at = asked  # proven absent when this listing began, not when it answered
                    return None  # Harbor is still starting; the counters count from the network's creation
                if len(found) != 1:
                    return self.unknown()
                self.bridge = self.COUNTERS / ("br-" + found[0][:12]) / "statistics"
                self.read_at = self.absent_at  # the network may have carried traffic since then
            elif not self.bridge.parent.exists() and not self._networks():
                # Docker removed the network at the end of the task. What it moved after the last reading is
                # within the gap only if that reading was recent; from then on there is nothing to count.
                return self.charge_tail(MAX_GAP)
            began = time.monotonic()  # what is counted is what had passed when the reading began
            sent = int((self.bridge / "tx_bytes").read_text())
            received = int((self.bridge / "rx_bytes").read_text())
        except (OSError, ValueError, lane.HarnessError, subprocess.SubprocessError):
            return self.unknown()
        if sent < self.counted[0] or received < self.counted[1]:
            return self.unknown()
        self.book(sent + received - sum(self.counted))  # booked before anything is judged
        self.counted = sent, received
        now = time.monotonic()
        # From the start of the last reading (for the first one, of the last listing that proved the network absent)
        # to the end of this one: everything in between may have passed before it was booked.
        gap, self.read_at, self.looked = now - self.read_at, began, now
        self.kept["longest_gap_seconds"] = max(self.kept["longest_gap_seconds"], round(gap, 2))
        self.reads += 1
        if gap > MAX_GAP:
            return self.unknown()  # between readings this far apart, the limit could have been passed unseen
        return self.over()

    def over(self) -> Optional[str]:
        if self.limit and self.kept.get("unknown"):
            return "traffic_cannot_be_counted"
        return "traffic_limit" if self.limit and self.kept["bytes"] >= self.kept["stop_at_bytes"] else None


# How long Harbor may take before the task's network exists. Waiting costs the bound nothing, because a new
# network's counters start at its creation and the first reading takes all of it. Compose starts the containers
# from images that are already here (the task's, pulled and charged before, and the guard's, from preparation);
# a slow disk or a busy Docker can still take minutes.
NETWORK_WAIT = 600.0
MAX_GAP = 1.0  # seconds between two readings of the counters; a longer gap makes the traffic unknown
CUT_SECONDS = 5.0  # the most Docker may take to remove the task's containers; a longer removal makes it unknown
ASSUMED_MBIT = 10000  # when no network card states its speed


def _is_real_card(card: Path) -> bool:
    """A real card has a device; a bridge, a bond or a virtual link has none. Not being able to tell counts as real."""
    try:
        os.stat(card / "device")
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        pass
    return True


def _is_down(card: Path) -> bool:
    """Only what the kernel itself says: no carrier, switched off, or not operating. Anything unreadable, missing
    or blank says nothing, and a card that might carry traffic is counted."""
    try:
        carrier = (card / "carrier").read_text().strip()
    except (OSError, ValueError):
        carrier = None  # the kernel refuses to read the carrier of a card that is switched off, and of a broken one
    if carrier in ("0", "1"):
        return carrier == "0"
    with contextlib.suppress(OSError, ValueError):
        if not int((card / "flags").read_text().strip(), 16) & 1:  # IFF_UP is not set: switched off
            return True
    with contextlib.suppress(OSError, ValueError):
        if (card / "operstate").read_text().strip() == "down":
            return True
    return False


def rated_mbit() -> int:
    """The rated speeds of this machine's network cards that can carry traffic, added up: bonded or side by side,
    they can carry that much together. A card is left out only when the kernel says it is down; one whose state
    cannot be read counts. A counted card that states no speed is taken as 10 Gbit/s, and so is a machine with none.
    If the cards cannot be listed, there is no figure: it raises, and nothing that needs the figure starts."""
    try:
        with os.scandir(Traffic.COUNTERS) as listing:
            cards = sorted(Traffic.COUNTERS / entry.name for entry in listing)
    except FileNotFoundError:
        cards = []  # this system keeps no such folder: no card states a speed
    except OSError as error:  # some cards may be out of sight: no sum of the others is a bound
        raise lane.HarnessError("this machine's network cards cannot be listed (%s)" % type(error).__name__) from error
    total, plugged = 0, 0
    for card in cards:
        if not _is_real_card(card) or _is_down(card):
            continue
        plugged += 1
        try:
            speed = int((card / "speed").read_text())
        except (OSError, ValueError):
            speed = -1
        total += speed if speed > 0 else ASSUMED_MBIT
    return total if plugged else ASSUMED_MBIT


def overshoot_bytes(line_mbit: float) -> int:
    """The most that can pass beyond the stop: a gap between readings and the removal, both directions at full rated speed."""
    return int(math.ceil((MAX_GAP + CUT_SECONDS) * line_mbit * 1e6 / 8 * 2))


class TrafficWatch:
    """Reads the counters twice a second in its own thread, so that slow work elsewhere cannot widen the gap.

    When the allowance is used up, or the counters cannot be read, it removes the task's containers at once.
    """

    def __init__(self, traffic: "Traffic", run_id: str) -> None:
        self.traffic, self.run_id = traffic, run_id
        self.reason: Optional[str] = None
        self.removed_at: Optional[float] = None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        try:
            self._loop()
        except Exception:  # a watch that dies can no longer show anything: fail closed
            self.reason = self.traffic.unknown()

    def _loop(self) -> None:
        while not self._done.wait(0.2):
            self.reason = self.traffic.look()
            if self.reason:
                started, self.removed_at = time.monotonic(), time.time()
                if not clean_up(self.run_id):
                    self.reason = self.traffic.unknown()  # nothing is known to be removed
                taken = time.monotonic() - started
                self.traffic.kept["longest_cut_seconds"] = round(max(self.traffic.kept.get("longest_cut_seconds", 0.0), taken), 2)
                if taken > CUT_SECONDS:
                    self.reason = self.traffic.unknown()  # what passed during a longer removal is beyond the stated bound
                return

    def running(self) -> bool:
        return self._thread.is_alive()

    def __enter__(self) -> "TrafficWatch":
        if self.traffic.limit:
            self._thread.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self._done.set()
        if self._thread.is_alive():
            self._thread.join()


def guard_image() -> str:
    """The pinned image of the network guard that Compose starts beside every task."""
    text = (lane._resources() / "agent_tasks/network-guard.yaml").read_text(encoding="utf-8")
    return re.search(r"^\s*image:\s*(\S+@sha256:[0-9a-f]{64})\s*$", text, re.M).group(1)


_DOCKER_FAILED = (OSError, ValueError, lane.HarnessError, subprocess.SubprocessError)


def fetch_guard(traffic: "Traffic", save: Callable[[], None], seconds_left: float = 600) -> Optional[str]:
    """The guard's image before the first task. Normally already here from `agent-tasks prepare`; if not, it is
    fetched now and charged like a task image, so that Compose never fetches it unseen."""
    image, failed = guard_image(), "the_network_guard_image_could_not_be_fetched"
    try:
        here = _image_id(image) is not None
    except _DOCKER_FAILED:
        return failed
    if here and not (traffic.limit and image in traffic.kept.get("failed_pulls", {})):
        return None
    if seconds_left < 60:  # before anything is booked
        return "wall_time_limit"
    if traffic.limit:
        if traffic.kept["bytes"] + PULL_AHEAD > traffic.kept["stop_at_bytes"]:
            return "traffic_limit"
        traffic.book(PULL_AHEAD)
        traffic.kept["pulling"] = True
        save()
    if not here:
        try:
            docker("pull", "-q", "--platform", "linux/amd64", image, timeout=min(600, seconds_left), tick=save)
        except _DOCKER_FAILED:
            if traffic.limit:
                traffic.pull_failed(image)
                save()
            return failed
    if not traffic.limit:
        return None
    try:
        problem = traffic.pulled(image, here, lambda: int(docker("image", "inspect", "--format", "{{.Size}}", image)))
    except _DOCKER_FAILED:  # it is here, and Docker did not say how large it is
        problem = traffic.unknown()
    save()
    return problem


def image_bytes(task: Mapping[str, Any]) -> int:
    """An estimate from the unpacked image. Docker does not expose transfer retries here."""
    return int(docker("image", "inspect", "--format", "{{.Size}}", _pinned(task)))


def clean_up(run_id: str, label: str = _LABEL) -> bool:
    """Remove only what carries this run's label. Harbor removes its own, unless it was killed.

    False if Docker did not answer, so that nothing is known to be gone.
    """
    answered = True
    for _kind, list_command, remove in (("container", ("ps", "-aq"), ("rm", "-f", "-v")), ("network", ("network", "ls", "-q"), ("network", "rm"))):
        try:
            found = docker(*list_command, "--filter", "label=%s=%s" % (label, run_id)).split()
            if found:
                docker(*remove, *found)
        except (lane.HarnessError, subprocess.SubprocessError):
            answered = False
    return answered


def tests_project(trial: str) -> str:
    """The name Harbor 0.30.0 gives Docker Compose for the container in which a trial's tests run on their own.
    Read in its source (`_separate_verifier_session_id`, `_sanitize_docker_compose_project_name`), not seen in a run."""
    safe = "".join(char if char.isalnum() or char in "-._" else "_" for char in "%s__verifier__trial" % trial)
    if len(safe) > _TESTS_NAME_LENGTH:
        suffix = "__" + hashlib.sha1(safe.encode()).hexdigest()[:8]  # Harbor's own naming, and no secret
        safe = safe[:_TESTS_NAME_LENGTH - len(suffix)].rstrip("-._") + suffix
    name = safe.lower()
    return re.sub(r"[^a-z0-9_-]", "-", name if re.match(r"^[a-z0-9]", name) else "0" + name)


def clean_up_tests(jobs: Path) -> bool:
    """Remove the containers in which the tests of this try ran on their own. Harbor starts them without the guard's
    file, so they carry no label of this run, only Docker Compose's own with a name made from the trial's. Harbor
    removes them itself, unless it was stopped or killed during the tests. False if anything may be left."""
    try:
        trials = [name for name in os.listdir(jobs / "job") if (jobs / "job" / name).is_dir()]
    except FileNotFoundError:
        return True  # Harbor never made the folder, so it started nothing
    except OSError:
        return False
    return all([clean_up(tests_project(trial), _COMPOSE_PROJECT) for trial in trials])


def own_addresses() -> Dict[str, str]:
    """This machine's public addresses, and its IPv6 networks, for the guard to refuse."""
    import ipaddress
    v4, v6 = {"127.0.0.2"}, {"::1"}  # never empty: the rule needs at least one
    with contextlib.suppress(OSError, ValueError, KeyError, subprocess.SubprocessError):
        listing = json.loads(subprocess.run(["ip", "-j", "addr"], capture_output=True, text=True, timeout=10).stdout)
        for entry in (entry for link in listing for entry in link["addr_info"]):
            address = ipaddress.ip_interface("%s/%d" % (entry["local"], entry["prefixlen"]))
            if address.ip.is_global:
                (v4 if address.version == 4 else v6).add(str(address.ip) if address.version == 4 else str(address.network))
    return {"INFERGRADE_HOST_V4": ", ".join(sorted(v4)), "INFERGRADE_HOST_V6": ", ".join(sorted(v6))}


def environment(home: Path, scratch: Path, run_id: str) -> Dict[str, str]:
    """Harbor's own process reaches only the loopback server and Docker."""
    where = os.environ.get("DOCKER_HOST") or docker("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
    return lane.harness_env(home, scratch, {"HARBOR_TELEMETRY": "0", "LITELLM_LOCAL_MODEL_COST_MAP": "True", "OPENAI_API_KEY": "none", "DOCKER_HOST": where,
                                            "DOCKER_DEFAULT_PLATFORM": "linux/amd64", "INFERGRADE_AGENT_RUN": run_id, **own_addresses()})


# Tasks ----------------------------------------------------------------------------------------

def task_digest(folder: Path) -> str:
    """The digest of a task's files as Harbor 0.30.0 works it out (`Packager.compute_content_hash`), which it writes
    into every trial's lock: task.toml, instruction.md, README.md and all of environment, tests and solution, each as
    its path and the sha256 of its content. Harbor leaves out caches and editor files, and the pinned tasks hold none
    of its own ignore files. Its number in a lock is still what a result is held against."""
    names = [name for name in ("task.toml", "instruction.md", "README.md", "trajectory.json") if (folder / name).is_file()]
    for part in ("environment", "tests", "solution", "steps"):
        for here, _folders, files in os.walk(folder / part):
            names += [str((Path(here) / name).relative_to(folder).as_posix()) for name in files if (Path(here) / name).is_file()]
    kept = [name for name in names if "__pycache__" not in name.split("/") and not name.endswith((".pyc", ".swp", ".swo", "~")) and name.rsplit("/", 1)[-1] != ".DS_Store"]
    outer = hashlib.sha256()
    for name in sorted(kept):
        outer.update(("%s\0%s\n" % (name, lane._sha256_file(folder / name))).encode())
    return "sha256:" + outer.hexdigest()


def _fetch_bundle(folder: Path, bundle: Mapping[str, Any]) -> None:
    """Download the release's own archive of its tasks, check it against its pinned sha256, and unpack it beside
    where it belongs. Only folders and regular files with plain names are taken."""
    if urllib.parse.urlsplit(bundle["url"]).scheme != "https":
        raise lane.HarnessError("downloads must use https")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(folder.parent), prefix=".fetching-") as work:
        archive = Path(work) / "tasks.tar.gz"

        def get() -> Tuple[int, str]:
            digest, size = hashlib.sha256(), 0
            with urllib.request.urlopen(bundle["url"], timeout=60) as response, open(archive, "wb") as handle:  # https, checked above
                for block in iter(lambda: response.read(1 << 20), b""):
                    size += len(block)
                    if size > bundle["bytes"]:
                        break
                    digest.update(block)
                    handle.write(block)
            return size, digest.hexdigest()

        if lane.patiently(bundle["url"], get) != (bundle["bytes"], bundle["sha256"]):
            raise lane.HarnessError("%s is not the pinned file" % bundle["url"])
        unpacked = Path(work) / "unpacked"
        unpacked.mkdir()
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                parts = Path(member.name).parts
                if not (member.isfile() or member.isdir()) or member.name.startswith("/") or ".." in parts:
                    raise lane.HarnessError("the task archive holds something other than plain files and folders")
                target = unpacked.joinpath(*parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, open(target, "wb") as handle:
                    shutil.copyfileobj(source, handle)
                target.chmod(0o755 if member.mode & 0o100 else 0o644)  # nothing else of the archive's modes is kept
        (unpacked / ".bundle_sha256").write_text(bundle["sha256"] + "\n", encoding="utf-8")
        os.replace(unpacked, folder)


def fetch_tasks(home: Path, source: Mapping[str, Any], tasks: Any = ()) -> Path:
    """The pinned task files: the upstream repository at the pinned commit, where Git checks every file against that
    commit, or the release's own archive, checked against its sha256. Of an archive, each of `tasks` is then held
    against its pinned digest, worked out as Harbor does."""
    if "bundle" in source:
        folder = home / source["keep_as"]
        if not folder.is_dir():
            _fetch_bundle(folder, source["bundle"])
        mark = folder / ".bundle_sha256"
        if folder.is_symlink() or not mark.is_file() or mark.read_text(encoding="utf-8").strip() != source["bundle"]["sha256"] \
                or any(not (folder / source["folder"] / task["name"]).is_dir() or task_digest(folder / source["folder"] / task["name"]) != task["digest"] for task in tasks):
            raise lane.HarnessError("the task files are not the pinned ones; delete %s and prepare again" % folder.name)
        return folder / source["folder"]
    folder = home / "terminal-bench-2.1"

    def git(*arguments: str) -> str:
        done = lane.run_patiently(["git", "-c", "core.autocrlf=false", "-C", str(folder), *arguments], timeout=900)
        if done.returncode:
            raise lane.HarnessError("the task repository could not be fetched or checked")
        return done.stdout.strip()

    if not (folder / ".git").is_dir():
        folder.mkdir(parents=True, exist_ok=True)
        try:
            git("init", "-q")
            git("fetch", "-q", "--depth", "1", source["repository"], source["commit"])
            git("checkout", "-q", "FETCH_HEAD")
        except (lane.HarnessError, subprocess.SubprocessError):  # an empty repository would be taken for the tasks at the next call
            shutil.rmtree(folder / ".git", ignore_errors=True)
            raise
    if git("rev-parse", "HEAD") != source["commit"] or git("status", "--porcelain", "--ignored"):
        raise lane.HarnessError("the task files are not the pinned ones; delete %s and prepare again" % folder.name)
    return folder / source["folder"]


def read_trial(job: Path, task: Mapping[str, Any], seen: Any = (), answered: bool = False, asked: Optional[str] = None, removed_at: Optional[float] = None, signalled_at: Optional[float] = None,
               begun: Union[int, str, None] = None) -> Dict[str, Any]:
    """The outcome of one Harbor job, read right after Harbor ended. Only numbers and known names; no text from the
    model or the task.

    Read as strictly as after a kill (`_try_outcome`): it raises whenever it cannot tell, and then the try's outcome
    is not known. "No result" is an answer only when the listings prove that Harbor left none, and nothing the
    Runner already knows says otherwise: `seen` is what it saw of this try while it ran, `answered` whether the
    server logged replies for it (or that this is not known), `asked` the digest of the job file that it wrote.
    """
    if not _is_folder(os.stat(job.parent, follow_symlinks=False)):
        raise lane.HarnessError("the trial folder is not a folder")
    outcome = _try_outcome(job.parent, task, frozenset(seen), answered, job=job.name, at_once=True, asked=asked, removed_at=removed_at, signalled_at=signalled_at, begun=begun)
    if outcome:
        return outcome
    inside = _entries(job.parent)
    tried = job.name in inside and any(_is_folder(info) for info in _entries(job).values())
    return {"status": "ungraded", "passed": None, "ending": "no_result", "agent_started": None if tried else False}  # Harbor makes the folder first


def _entries(folder: Path) -> Dict[str, os.stat_result]:
    """A folder's entries, each with what it is itself and never what a link points at. Every failure raises."""
    with os.scandir(folder) as listing:
        return {entry.name: entry.stat(follow_symlinks=False) for entry in listing}


def _is_folder(info: os.stat_result) -> bool:
    if stat.S_ISLNK(info.st_mode):
        raise lane.HarnessError("a link where a trial folder belongs")
    return stat.S_ISDIR(info.st_mode)


def _no_link(path: str, flags: int) -> int:
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))  # a pipe in its place would block for good


def _read_bytes(path: Path, info: os.stat_result, most: int = -1) -> bytes:
    """One read of a regular file: so the listing said, and so says the file that was opened, without following a link."""
    if not stat.S_ISREG(info.st_mode):
        raise lane.HarnessError("%s is not a regular file" % path.name)
    with open(path, "rb", opener=_no_link) as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise lane.HarnessError("%s is not a regular file" % path.name)
        return handle.read(most)


def _read_json(path: Path, info: os.stat_result) -> Any:
    try:
        return json.loads(_read_bytes(path, info).decode("utf-8"))
    except RecursionError:  # the task's container can write some of these files, and nested brackets are enough
        raise ValueError("%s is nested too deeply" % path.name) from None


def _shaped(result: Any, lock: Any) -> None:
    """Only the shapes Harbor writes: a result with its three parts, and a lock naming the task."""
    if not isinstance(result, dict) or not {"exception_info", "verifier_result", "agent_result"} <= result.keys() \
            or any(result[key] is not None and not isinstance(result[key], dict) for key in ("exception_info", "verifier_result", "agent_result")):
        raise lane.HarnessError("a result of a shape Harbor does not write")
    if not isinstance(lock, dict) or not isinstance(lock.get("task"), dict) or not isinstance(lock["task"].get("digest"), str):
        raise lane.HarnessError("a lock of a shape Harbor does not write")


def _test_listing(run: Path, files: Mapping[str, os.stat_result], seen: frozenset) -> Any:
    """The test listing of a result that names rewards, read as strictly as the result, or None when listings prove
    there is none and the Runner never saw one. Harbor reads the rewards from the verifier's folder, so that folder
    was there."""
    if "verifier" not in files:
        raise lane.HarnessError("rewards without the verifier's folder they were read from")
    if not _is_folder(files["verifier"]):
        raise lane.HarnessError("the trial's verifier is not a folder")
    verifier = _entries(run / "verifier")
    if "ctrf.json" not in verifier:
        if "listing" in seen:
            raise lane.HarnessError("the try's test listing was there and is gone")
        return None
    listing = _read_json(run / "verifier/ctrf.json", verifier["ctrf.json"])
    summary = (listing.get("results") if isinstance(listing, dict) else None) or {}
    summary = summary.get("summary") if isinstance(summary, dict) else None
    if not isinstance(summary, dict) or type(summary.get("tests")) is not int:
        raise lane.HarnessError("a test listing of a shape Harbor does not write")
    if any(summary[name] is not None and _count(summary[name]) is None for name in TEST_COUNTS if name in summary):
        raise lane.HarnessError("a test listing with counts that are none")
    return listing


def _try_outcome(folder: Path, task: Mapping[str, Any], seen: frozenset = frozenset(), answered: bool = False,
                 job: str = "job", at_once: bool = False, asked: Optional[str] = None,
                 removed_at: Optional[float] = None, signalled_at: Optional[float] = None, begun: Union[int, str, None] = None) -> Optional[Dict[str, Any]]:
    """What Harbor left in one try's folder: the outcome of its one result, or None when listings prove it left none.

    The one reader of a try, for the first read and after a kill alike. Every folder is listed with a call that
    raises on failure, nothing may be a link, every file is a regular file of the shape Harbor writes and is read
    once, and every error propagates to the caller, for whom the answer is then not known.

    Absence proves nothing against what the Runner already knows. `seen` is what it saw of this try while it ran
    (the job folder, a trial folder, a result, a test listing): what was seen must be found, and the result read and
    graded, in this same pass; its name in a listing is no grade. `answered` says that the server logged replies
    for this try, or that this is not known: Harbor makes the job folder and the trial's folder before the agent
    asks anything, so an answered try without them lost them. `asked` is the digest that the Runner kept of this try's
    job file before Harbor started. `removed_at` is when a stop began to remove the try's containers, if one did,
    and `signalled_at` when Runner got a shutdown's signal, if there was one.
    `begun` is how many requests the server's log shows as begun in this try, and None if it cannot tell.

    The test listing decides only where the result itself names a reward for an agent that took a turn; a result
    that can earn no grade needs none. Where it decides, it must be read. Without it, a reward of 0 is the try whose
    test tools were not installed, and only `at_once`, right after Harbor ended and before anything can have been
    lost; a reward of 1 without the tests' own listing, and any reward without it later, is not known.

    Two losses cannot be told from honest endings by the files alone, and are not refused: a result that went away
    before the Runner ever saw it looks like Harbor ending without one, and a listing that went away beside a
    reward of 0 before the first read looks like test tools that were not installed.
    """
    inside = _entries(folder)
    if job not in inside:
        if "job" in seen or answered:
            raise lane.HarnessError("the try's job folder was there, or the server answered it, and is gone")
        return None  # Harbor never started here: nothing can have been graded
    if not _is_folder(inside[job]):
        raise lane.HarnessError("the trial's job is not a folder")
    outcome, trials, over = None, 0, None
    for run_name, run_info in sorted(_entries(folder / job).items()):
        if not _is_folder(run_info):
            continue
        trials += 1
        run = folder / job / run_name
        files = _entries(run)
        if "result.json" not in files:
            over = over or _went_on(run, files, removed_at, signalled_at)
            continue  # no result yet: Harbor writes it last
        if outcome is not None:
            raise lane.HarnessError("more than one result for one try")
        if "lock.json" not in files:
            raise lane.HarnessError("a result without its lock")
        result, lock = _read_json(run / "result.json", files["result.json"]), _read_json(run / "lock.json", files["lock.json"])
        _shaped(result, lock)
        settings = _job_settings(folder, asked)
        _ran_as_asked(settings, result, lock, task)
        session, requests, replied = None, None, answered
        if settings["agents"][0]["name"] == agent_pi.NAME:
            session = _pi_session(run, files, agent_pi.moment((result.get("agent_execution") or {}).get("finished_at")))
            gate = agent_model_gate.summarize(agent_model_gate.read(folder / GATE_LOG))
            requests, replied = gate["reached_the_server"], answered or gate["replies_begun"] > 0
        outcome = grade(result, lock, None, task, session, replied, requests, begun)
        if outcome["ending"] == "tests_did_not_start":  # all but the test listing says there is a grade: now it decides
            listing = _test_listing(run, files, seen)
            if listing is None and not (at_once and result["verifier_result"]["rewards"]["reward"] == 0):
                raise lane.HarnessError("rewards without their test listing")
            outcome = grade(result, lock, listing, task, session, replied, requests, begun)
            if listing is None and _package_lock_held(run / "verifier/test-stdout.txt"):
                outcome["tests_lost_to"] = "package_lock"
        if outcome["status"] != "graded" and outcome["ending"] != NO_PASS_SHOWN:  # its tests were over
            outcome["ending"] = _after_a_stop(result, outcome["ending"], removed_at, _written_error(run, files), signalled_at, _terminal_was_gone(run, files))
        if outcome["status"] == "graded" and outcome["ending"] == "out_of_time" and time_ran_on(outcome, task, settings["agent_timeout_multiplier"], settings["agents"][0].get("max_timeout_sec")):
            outcome = {**{key: value for key, value in outcome.items() if key not in ("test_counts", "test_rows")}, "status": "ungraded", "passed": None, "ending": TIME_RAN_ON,
                       "agent_seconds": None, "harbors_clock_seconds": outcome["agent_seconds"]}  # how long it was awake, nobody knows
        if outcome["status"] == "graded" and outcome["ending"] == "finished" and session is None and _terminal_was_gone(run, files):
            outcome["terminal_was_gone"] = True
    if not trials and ("trial" in seen or answered):
        raise lane.HarnessError("the try's trial folder was there, or the server answered it, and is gone")
    if outcome is None and "result" in seen:
        raise lane.HarnessError("the try's result was there and was not read")
    if outcome is None and over:
        hung = {"never_asked": True, "requests_begun": 0} if over.get("agent_out_of_time") and begun == 0 and not answered else {}
        return {"status": "ungraded", "passed": None, "ending": AFTER_ITS_WORK, **over, **hung}
    return outcome


def time_ran_on(row: Mapping[str, Any], task: Mapping[str, Any], multiplier: float, cap: Optional[float] = None) -> bool:
    """Whether a missed deadline was not the agent's. Harbor stops an agent at its limit while the machine is awake. Only
    where its clock ran on by more than `SLEEP_ALLOWED` without that, or where stopping took as long, is the agent's time
    longer. The agent then had less than its time, so the result is no grade, whatever it is. `cap` is the most seconds
    the job file gave the agent, if it named any."""
    return row["agent_seconds"] is not None and row["agent_seconds"] >= agent_deadline(task, multiplier, cap) + SLEEP_ALLOWED


def _terminal_was_gone(run: Path, files: Mapping[str, os.stat_result]) -> bool:
    """Whether Terminus 2 ended because its terminal was gone, which Harbor calls a normal end. The model can have closed
    it, or one Docker command failed. Nothing tells the two apart, so this is only said beside the grade."""
    with contextlib.suppress(OSError, lane.HarnessError):
        return "trial.log" in files and any(line.strip() == TERMINAL_GONE for line in _read_bytes(run / "trial.log", files["trial.log"]).splitlines())
    return False


def _job_settings(folder: Path, asked: Optional[str]) -> Mapping[str, Any]:
    """The job file that Runner wrote for this try, before Harbor started. A changed one says nothing about the request."""
    entries = _entries(folder)
    if "job.json" not in entries:
        raise lane.HarnessError("the try's job file is gone, so nothing says what was asked for")
    settings = _read_json(folder / "job.json", entries["job.json"])
    if asked is not None and lane._digest(settings) != asked:
        raise lane.HarnessError("the try's job file is not the one that was written for it")
    return settings


def _after_a_stop(result: Mapping[str, Any], ending: str, removed_at: Optional[float], written: str, signalled_at: Optional[float] = None, terminal_gone: bool = False) -> str:
    """The ending of a try without a grade, once a stop or a kill is counted in. `written` is its exception.txt.

    The next command into a container that is gone fails, and Harbor keeps that as the reason, not the stop. So the times
    decide: the try was cut short if both its error and the end of the agent's work came after the removal. Harbor can
    then still have begun the tests, so those say nothing yet. If only the error came later, the answer had been given.

    A try that Harbor calls cancelled can have been anywhere, and a kill or a signal to every process leaves no time to
    compare with. There Harbor's own traceback says whether the agent was still at work.

    A shutdown sends its signal to every process at once, so it can end the agent before Runner removes anything: a Docker
    command dies under it, or it takes that for a lost terminal, or Runner's own signal comes second and tears Harbor down.
    Each has its sign. An agent that ended without one, in the moment between the signal and the removal, was done. So was
    one whose deadline passed then. Ctrl-C reaches Runner alone, so `signalled_at` is not set for it.
    """
    error, agent = (result.get(name) or {} for name in ("exception_info", "agent_execution"))
    failed, done = agent_pi.moment(error.get("occurred_at")), agent_pi.moment(agent.get("finished_at"))
    late = removed_at is not None and failed is not None and failed >= removed_at
    trace = "%s\n%s" % (error.get("exception_traceback") or "", written)
    torn = terminal_gone or "in _run_agent_phase\n" in trace and error.get("exception_type") != "AgentTimeoutError" or "\nGeneratorExit\n" in trace
    if signalled_at is not None and done is not None and done >= signalled_at and not result.get("verifier") and torn:
        return CANCELLED if ending == CANCELLED else REMOVED
    if removed_at is not None and done is not None and done >= removed_at and error.get("occurred_at") is None:
        return REMOVED  # the agent can take the loss of its container for its own end
    if late and (done >= removed_at if done is not None else agent.get("finished_at") is None):
        return CANCELLED if ending == CANCELLED else REMOVED
    if ending == CANCELLED:
        return AFTER_ITS_WORK if result.get("verifier") or _was_past_the_agent(trace) else CANCELLED
    return AFTER_ITS_WORK if late and done is not None else ending


def _was_past_the_agent(traceback: str) -> bool:
    """Whether a trial was cancelled between the end of the agent's work and the end of the tests: in `_run` of Harbor
    0.30.0, and not in the part of it that waits for the agent. A traceback without either shows nothing."""
    return "in _run\n" in traceback and "in _run_agent_phase\n" not in traceback


def _written_error(run: Path, files: Mapping[str, os.stat_result]) -> str:
    return _read_bytes(run / "exception.txt", files["exception.txt"]).decode("utf-8", "replace") if "exception.txt" in files else ""


def _went_on(run: Path, files: Mapping[str, os.stat_result], removed_at: Optional[float] = None, signalled_at: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """What is known of the agent if Harbor had gone on from its work in a trial without a result. None if it had not.

    Harbor 0.30.0 keeps the tests' output in the container until they are over. What it writes on this machine is
    `exception.txt`, right after a deadline, an error or a cancel, and the list of artifacts, right after the agent's work
    and before the tests. A cancelled trial gets that list too, and so does one whose container or agent could not be
    set up. So where there is an error, its traceback decides. A list alone counts as done, because a second answer needs proof.

    After a stop began to remove the containers, the agent's next command fails, or it takes the loss for its own end. Both
    are the stop's doing. Terminus 2 writes its trajectory as it ends, so the time of that file is the end of its work. For Pi
    Harbor writes that file, and later.
    """
    error = _written_error(run, files)
    if removed_at is not None and "agent" in files and _is_folder(files["agent"]):
        left = _entries(run / "agent")
        if "pi" not in left and "trajectory.json" in left and left["trajectory.json"].st_mtime >= removed_at:
            return None
    last = next((line for line in reversed(error.split("\n")) if line.strip()), "")
    if last.startswith(("asyncio.exceptions.CancelledError", "KeyboardInterrupt")):
        return {"agent_started": True} if _was_past_the_agent(error) else None
    if "exception.txt" in files:
        at_work = "in _run_agent_phase\n" in error
        in_setup = "in _prepare\n" in error and not at_work and "in _run\n" not in error
        since = removed_at if signalled_at is None or "AgentTimeoutError" in last else signalled_at if removed_at is None else min(signalled_at, removed_at)
        if (at_work or in_setup) and since is not None and files["exception.txt"].st_mtime >= since:
            return None
        if in_setup:  # the container or the agent's install failed by itself, as in a try whose result was written
            return {"ending": "error", "agent_started": False}
        if "AgentTimeoutError" in last:
            return {"agent_started": True, "agent_out_of_time": True}
        return {"agent_started": True if at_work or "in _run\n" in error else None}
    there = "artifacts" in files and _is_folder(files["artifacts"]) and "manifest.json" in _entries(run / "artifacts")
    return {"agent_started": True} if there else None


def _added(found: Mapping[str, Any], asked: Mapping[str, Any]) -> Optional[str]:
    """The first setting in Harbor's own record that is not the one asked for, or that nobody asked for and is not empty."""
    for name in sorted({*found, *asked}):
        if found.get(name) != asked[name] if name in asked else found[name] not in (None, False, "", [], {}):
            return name
    return None


def _ran_as_asked(settings: Mapping[str, Any], result: Mapping[str, Any], lock: Mapping[str, Any], task: Mapping[str, Any] = {}) -> None:
    """Harbor's lock and result are the only witness of what ran. Every setting in them must be this try's, or Harbor's default.

    Harbor 0.30.0 writes the lock from the settings it was given. So this finds files of another run, another Harbor
    and a changed job file. It cannot show what the agent's code then did with a setting.
    """
    (agent,), environment = settings["agents"], settings["environment"]
    info = result.get("agent_info") or {}
    model = info.get("model_info") or {}
    parts = {"agent": (lock.get("agent"), agent), "environment": (lock.get("environment"), {**_HARBOR_ENVIRONMENT, **environment}), "verifier": (lock.get("verifier"), {"environment_mode": task.get("verifier_mode", _HARBOR_VERIFIER["environment_mode"])}),
             "extra_docker_compose": ({item["path"]: item["digest"] for item in lock.get("extra_docker_compose") or ()},
                                      {name: "sha256:" + lane._sha256_file(Path(name)) for name in environment["extra_docker_compose"]})}
    rest = {name: value for name, value in lock.items() if name not in parts and name != "task"}
    wrong = _added(rest, {"schema_version": 2, "timeout_multiplier": 1.0, "agent_timeout_multiplier": settings["agent_timeout_multiplier"]})
    for name, (found, asked) in parts.items():
        wrong = wrong or (_added(found, asked) if isinstance(found, dict) else name)
    version = agent["kwargs"].get("version", TERMINUS["version"])
    if wrong or lock["task"].get("name") != Path(settings["tasks"][0]["path"]).name or lock["task"].get("type") != "local" \
            or (info.get("name"), info.get("version")) != (agent["name"], version) or "%s/%s" % (model.get("provider"), model.get("name")) != agent["model_name"]:
        raise lane.HarnessError("Harbor's record of this try has another %s than the one asked for" % (wrong or "task, agent, version or model"))


def _pi_session(run: Path, files: Mapping[str, os.stat_result], until: Optional[float]) -> Optional[Dict[str, Any]]:
    """What Pi's own session file says of this try, or None if listings prove that it wrote none."""
    folder = run
    for name in ("agent", "pi", "sessions"):
        if name not in files:
            return None
        if not _is_folder(files[name]):
            raise lane.HarnessError("the trial's %s is not a folder" % name)
        folder = folder / name
        files = _entries(folder)
    written = [name for name in files if name.endswith(".jsonl")]
    if len(written) > 1:
        raise lane.HarnessError("more than one session of the agent in one try")
    return agent_pi.read_session(_read_bytes(folder / written[0], files[written[0]]), until) if written else None


def _package_lock_held(output: Path) -> bool:
    """Whether the tests' setup said that another process held the package manager. It explains a missing grade and never makes one."""
    with contextlib.suppress(OSError, lane.HarnessError):
        return bool(_PACKAGE_LOCK.search(_read_bytes(output, os.lstat(output), 1 << 20)))
    return False


def grade(result: Any, lock: Any, listing: Any, task: Mapping[str, Any], session: Optional[Mapping[str, Any]] = None,
          answered: bool = False, requests: Optional[int] = None, begun: Union[int, str, None] = None) -> Dict[str, Any]:
    """The outcome from what Harbor wrote, already read: its result, its lock and its test listing (None if absent).

    `session` is Pi's own account of the try. Harbor counts no turns for Pi and cannot see that its last reply failed.
    `answered` says that the server logged replies for this try, that Pi's gate saw one begin, or that this is not known.
    `requests` is how many of Pi's requests the gate passed on, and null for Terminus 2. `begun` is how many requests the
    server's log shows as begun, CANNOT_TELL, or None for an attached server, which has no log here.
    """
    row: Dict[str, Any] = {"status": "ungraded", "passed": None, "ending": "no_result"}
    if lock["task"]["digest"] != task["digest"]:
        raise lane.HarnessError("Harbor ran other files than the pinned task %s" % task["name"])
    error, rewards = (result.get("exception_info") or {}).get("exception_type"), (result.get("verifier_result") or {}).get("rewards") or {}
    used, details = result.get("agent_result") or {}, (result.get("agent_result") or {}).get("metadata") or {}
    row.update(ending=_SCORED_ENDINGS.get(error, "error:%s" % error if str(error).isidentifier() else "error"),
               # On its own, because `ending` has room for one reason. Null if another error hides it.
               agent_out_of_time=error == "AgentTimeoutError" if error in _SCORED_ENDINGS else None,
               input_tokens=_count(used.get("n_input_tokens")), output_tokens=_count(used.get("n_output_tokens")), turns=_count(details.get("n_episodes")),
               context_summaries=_count(details.get("summarization_count")), agent_seconds=_seconds(result.get("agent_execution"), 6),
               setup_seconds=_total(_seconds(result.get("environment_setup")), _seconds(result.get("agent_setup"))), test_seconds=_seconds(result.get("verifier")))
    late, reward = error == "AgentTimeoutError", rewards["reward"] if set(rewards) == {"reward"} and rewards["reward"] in (0, 1) else None
    # Whether Harbor started the agent at all, and the reward it wrote, also where that is no grade here.
    row.update(agent_started=bool(result.get("agent_execution") or result.get("agent_result")), harbor_wrote=reward)
    if requests is not None:  # also without a session file: Pi can miss its deadline before it wrote one
        row["tests_began_at"] = agent_pi.moment((result.get("verifier") or {}).get("started_at"))
    if session is not None:
        row.update(turns=session["turns"], context_summaries=session["compactions"], failed_replies=session["failed_replies"],
                   last_stop_reason=session["last_stop_reason"], last_reply_empty=session["last_reply_empty"], late_replies=session["late_replies"])
        if error is None and session["last_stop_reason"] not in (None, *agent_pi.ENDED) and (session["turns"] or answered):
            row["ending"] = agent_pi.FAILED
            return row
    # Terminus 2 counts a turn before it asks, and Harbor writes a clean 0 if its terminal was gone by then. Its second
    # turn needs a reply. A deadline without a reply is different if the model was asked: it had all the time left.
    replied = bool(session["turns"]) if session is not None else bool(row["turns"] and (row["turns"] > 1 or row["output_tokens"] or answered))
    # The agent's record, or Pi's gate, and the server's log can contradict each other. A second answer needs both on its side.
    # A counted turn alone is no request, so a managed server's log has to show one before its model gets a failed grade.
    was_asked = bool(row["turns"] and begun not in (0, CANNOT_TELL) if requests is None else requests)
    if late and not replied and not answered and begun in (0, None, CANNOT_TELL) and 0 in ((row["turns"], begun) if requests is None else (requests,)):
        row["never_asked"] = True  # the whole time went by before the first request, so the model had no turn
        if requests is None and begun == 0:  # Terminus 2 can hang after it counted the turn. The server's log shows it
            row["requests_begun"] = 0
    if error is None and not replied:
        row["ending"] = NOT_IN_ITS_RECORD if answered else NO_REPLY
        return row
    if error in _SCORED_ENDINGS and reward is not None and (replied or late and was_asked):
        counts = _test_counts(listing)
        if counts is None:
            row["ending"] = "tests_did_not_start"
        else:
            row.update(test_counts=counts, test_rows=_test_rows(listing))
            if reward and not shows_a_pass(counts, row["test_rows"]):
                row["ending"] = NO_PASS_SHOWN
            else:
                row.update(status="graded", passed=bool(reward))
    return row


def _count(value: Any) -> Optional[int]:
    """A whole number from 0 up, or None for anything else, which means unknown and never zero."""
    return value if type(value) is int and value >= 0 else None


def _test_counts(listing: Any) -> Optional[Dict[str, Optional[int]]]:
    """The test listing's own counts, or None if the tests never ran. Every task installs its test tools first and writes
    0 if even that fails. Its test listing tells the two apart.

    The listing is there, with 0 tests, even if the tests could not be read, for example because the agent broke a file
    they import. That is a failed task.
    """
    with contextlib.suppress(KeyError, TypeError):
        summary = listing["results"]["summary"]
        if _count(summary["tests"]) is not None:
            return {name: _count(summary.get(name)) for name in TEST_COUNTS}
    return None


def _test_rows(listing: Any) -> Optional[Dict[str, int]]:
    """The same counts, taken from the listing's row for each test. None if it has no such rows."""
    rows = listing["results"].get("tests")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return None
    return {"tests": len(rows), **{name: sum(row.get("status") == name for row in rows) for name in TEST_COUNTS[1:]}}


def shows_a_pass(counts: Mapping[str, Any], rows: Optional[Mapping[str, Any]]) -> bool:
    """Whether the listing bears out a reward of 1. The pinned tasks write 1 only if pytest ends without a failure, and
    pytest never does so without a test. The listing's counts add up, and are those of its rows, in all that those tasks
    wrote so far. Nothing is scored here: a reward that the listing contradicts is no grade."""
    return bool(rows == counts and counts["passed"] and counts["failed"] == 0 and sum(counts[name] for name in TEST_COUNTS[1:]) == counts["tests"])


def _seconds(span: Optional[Mapping[str, str]], digits: int = 1) -> Optional[float]:
    """A time that cannot be read, or runs backwards, is missing and never costs a grade. Most times are only shown. The
    agent's is also compared with its limit (`time_ran_on`), so it keeps every digit that Harbor wrote."""
    with contextlib.suppress(AttributeError, KeyError, TypeError, ValueError):
        start, end = (datetime.fromisoformat(span[key].replace("Z", "+00:00")) for key in ("started_at", "finished_at"))
        return round((end - start).total_seconds(), digits) if end >= start else None
    return None


def _total(*seconds: Optional[float]) -> Optional[float]:
    """The sum, or None as soon as one part is unknown."""
    return None if None in seconds else round(sum(seconds), 1)


def time_per_task(rows: List[Mapping[str, Any]], set_aside: List[Mapping[str, Any]], scheduled: int) -> Dict[str, Any]:
    """How long the agent worked on each task: waiting for replies, thinking, commands and repeated replies, but no setup and no tests.

    An earlier try of the same task counts too. A time that is missing is counted as missing, never as zero.
    """
    times = []
    for row in rows:
        spent = _total(row.get("agent_seconds"), *(old.get("agent_seconds") for old in set_aside if (old["task"], old.get("trial")) == (row["task"], row.get("trial"))))
        if spent is not None:
            times.append(spent)
    times.sort()
    return {"timed": len(times), "without_a_time": scheduled - len(times), "median_seconds": round(statistics.median(times), 1) if times else None,
            "p95_seconds": times[math.ceil(0.95 * len(times)) - 1] if times else None, "longest_seconds": times[-1] if times else None,
            "total_seconds": round(sum(times), 1) if len(times) == scheduled else None}


def unreadable_replies(job: Path) -> Optional[int]:
    """Replies the agent could not read and asked again for. A high count points at the model's format, not its skill.

    None if its own record of them cannot be read: the task's container can write there.
    """
    count = 0
    for path in job.glob("*/agent/trajectory*.json"):
        try:
            for step in _read_json(path, os.lstat(path)).get("steps") or []:
                if not step.get("is_copied_context") and "Previous response had parsing errors" in json.dumps(step.get("observation") or step.get("message") or ""):
                    count += 1
        except (OSError, ValueError, AttributeError, TypeError, lane.HarnessError):
            return None
    return count


def _own_count(row: Mapping[str, Any], name: str) -> Optional[int]:
    """All tokens of one try, or None if nobody knows them all.

    The agent counts no reply that broke off or was cut at the length limit. The server's log has the second kind, so
    the two counts have to agree. An attached server has no log here, and then nothing shows a missing reply.
    """
    if row.get("agent_started") is False and not row.get("server_output_tokens"):
        return 0
    gate = row.get("gate")
    if row.get("agent_out_of_time") is not False or row.get("replies_without_an_end") or row.get("output_tokens") is None or row["output_tokens"] != row.get("server_output_tokens") \
            or ("failed_replies" in row and not gate) or (gate and (gate[name] is None or gate["anything_passed_on"] is None)):
        return None
    return row.get(name)


def _may_have_been_answered(row: Mapping[str, Any]) -> bool:
    """An interrupted try in which the model had begun to answer, or may have. The server logs no reply that was cut."""
    gate = row.get("gate")  # one that ended with its Runner can miss the last request, so there a 0 shows nothing
    asked = gate["reached_the_server"] or (gate["anything_passed_on"] is None and row.get("agent_started") is not False) if gate else row.get("agent_started") is not False
    return bool(row.get("interrupted")) and bool(asked or row.get("server_output_tokens"))


def _both_counts(row: Mapping[str, Any]) -> Tuple[int, int]:
    """What the server's log and the agent's own record show of a try's output tokens, each at least."""
    logged, own = (max(row.get(name) or 0, row.get(name + "_at_least") or 0) for name in ("server_output_tokens", "output_tokens"))
    return logged, own


def beyond_the_log(rows: Any) -> int:
    """How many output tokens the agents received beyond what the server's log shows of the same tries."""
    return sum(max(0, own - logged) for logged, own in (_both_counts(row) for row in rows if row.get("server_output_tokens") is not None))


def output_known(rows: Any) -> Tuple[int, bool]:
    """(output tokens that are known for certain, whether the server's log misses some of them) over all tries.

    Each of the two counts of a try can miss replies, so the larger one is what is known. An agent that counted more than
    the log shows that the log is short, and then nobody has a full count."""
    rows = list(rows)
    return sum(max(_both_counts(row)) for row in rows), beyond_the_log(rows) > 0


def least_spent(total: Optional[int], rows: List[Mapping[str, Any]]) -> int:
    """The least that a run spent: its own total, and what its agents received beyond the server's log. The limit is held
    against this before each start, while a task runs and at the end, so that no start is judged more kindly than the end."""
    return max((total or 0) + beyond_the_log(rows), output_known(rows)[0])


def limit_kept(used: Optional[int], at_least: int, reserved: int, limit: int) -> Optional[bool]:
    """Whether a run kept its limit of output tokens, by its counts and not by why it stopped. None if nobody knows.

    `used` is the full count, or None. `at_least` is what is known in any case. `reserved` is the most that replies
    without a count can have been.
    """
    return False if max(at_least, used or 0) > limit else True if used is not None and used + reserved <= limit else None


def summarize(rows: List[Mapping[str, Any]], scheduled: int, set_aside: List[Mapping[str, Any]] = (), *, interrupted_tries: int = 0) -> Dict[str, Any]:
    """Counts over every scheduled trial. No score unless the tests ran for all of them."""
    graded = [row for row in rows if row["status"] == "graded"]
    result: Dict[str, Any] = {"scheduled": scheduled, "graded": len(graded), "ungraded": len(rows) - len(graded), "not_run": scheduled - len(rows),
                              "out_of_time": sum(row["ending"] == "out_of_time" for row in rows),
                              # Every scheduled trial whose agent missed its deadline in any try, graded or not.
                              "agent_out_of_time": len({(row["task"], row.get("trial")) for row in (*rows, *set_aside) if row.get("agent_out_of_time")}),
                              "run_again": sum(not row.get("interrupted") and not row.get("unproven") for row in set_aside), "tries_used_up": sum(row["status"] != "graded" and not may_run_again(row, set_aside) for row in rows), "passed": None, "passed_in_time": None, "rate": None, "wilson_95": None,
                              "time_per_task": time_per_task(rows, set_aside, scheduled)}
    if interrupted_tries > sum(bool(row.get("interrupted")) for row in set_aside):  # an old run kept no time for some of them
        result["time_per_task"].update(partial=True, total_seconds=None)
    # Count a task once for its grade, but charge every recorded try.
    attempts = [*rows, *set_aside]
    # Tries that a stop or a kill cut short after the model had begun to answer, or may have. Their trials started again.
    result["cut_short_after_replies"] = sum(_may_have_been_answered(row) for row in set_aside)
    # A total is null as soon as one try that had an agent does not say. Beside it is what is known in any case.
    for name in ("server_output_tokens", "turns", "unreadable_replies", "input_tokens", "output_tokens"):
        counts = [_own_count(row, name) for row in attempts] if name in ("input_tokens", "output_tokens") else [row.get(name) for row in attempts if row.get("agent_started") is not False or row.get(name)]
        result[name] = None if None in counts else sum(counts)
        result[name + "_at_least"] = sum(row.get(name) or row.get(name + "_at_least") or 0 for row in attempts)
    if len(graded) == scheduled:
        passed = sum(row["passed"] for row in graded)
        result.update(passed=passed, passed_in_time=sum(row["passed"] and row["ending"] != "out_of_time" for row in graded), rate=passed / scheduled)
        if len({row["task"] for row in graded}) == scheduled:  # repeated trials of one task are not independent
            result["wilson_95"] = list(wilson_score_interval(passed, scheduled, 0.95))
    return result


# Run ------------------------------------------------------------------------------------------

@contextlib.contextmanager
def _server(request: Mapping[str, Any], private: Path, stop: Any, deadline: float, tick: Callable[[], None] = lambda: None, go: Optional[lane.Go] = None) -> Iterator[Any]:
    """(base URL, process, what the server reports). An attached server is left running."""
    managed, panel = request["server"]["mode"] == "managed", _as_panel(request)
    with contextlib.ExitStack() as stack:
        port, log, process = lane._free_port() if managed else None, private / "server.log", None
        log_start = log.stat().st_size if log.is_file() else 0  # an earlier attempt's GPU line proves nothing about this server
        base = "http://127.0.0.1:%d/v1" % port if managed else request["server"]["url"].rstrip("/")
        if managed:
            # Unlike the question panels, an agent resends its whole history every turn, so prompts are cached.
            launch = [argument for argument in lane.server_command(panel, port) if argument != "--no-cache-prompt"]
            if _with_pi(request):
                launch = agent_pi.launch(launch, request, panel)
            process = stack.enter_context(lane.serving(panel, port, 1, lane._base_env({"HOME": str(private / "home")}), log, private, go=go, command=launch))
        lane._wait_ready(base[:-3] + "/health" if managed else base + "/models", process, stop, min(deadline, time.monotonic() + (600 if managed else 10)), tick)
        seen = lane.observe_server(base, panel, log if managed else None, log_start)
        problem = lane.setting_problem(panel, seen) or (agent_pi.setting_problem(panel, seen) if _with_pi(request) else None)
        if problem:
            raise lane.HarnessError(problem)
        yield base, process, seen


@contextlib.contextmanager
def _model_route(request: Mapping[str, Any], task: Mapping[str, Any], base: str, jobs: Path) -> Iterator[Any]:
    """(the gate, what Harbor's process needs to know of it) for an agent inside the task's container, else (None, {}).

    Harbor hands its own environment to Docker Compose, which fills in the relay's file, and the key to the agent.
    """
    if not _with_pi(request):
        yield None, {}
        return
    seconds = agent_deadline(task, request["limits"]["time_multiplier"], request["limits"].get("agent_seconds_per_task"))
    with agent_model_gate.ModelGate(base, request["agent"]["shown_model_name"], agent_pi.new_key(), seconds, jobs / GATE_LOG, lambda: _agent_ended(jobs)) as gate:
        yield gate, {"OPENAI_API_KEY": gate.key, "INFERGRADE_GATE_FOLDER": str(gate.folder), "INFERGRADE_GATE_USER": "%d:%d" % (os.getuid(), os.getgid())}


def _agent_ended(jobs: Path) -> bool:
    """Whether Harbor has gone on from the agent. It writes these next: what went wrong, the agent's trajectory if Pi took
    a step, and the list of artifacts. All come before the tests. A look that fails says no, and the next one follows soon."""
    try:
        return any(os.path.lexists(jobs / "job" / name / written) for name in os.listdir(jobs / "job") for written in ("exception.txt", "agent/trajectory.json", "artifacts/manifest.json"))
    except OSError:  # most often: Harbor has not made the job's folder yet
        return False


def run(payload: Any, output: Path, cache: Path, resume: bool = False, say: Callable[[str], None] = lambda line: None, rehearsal: bool = False,
        go: Optional[lane.Go] = None) -> Dict[str, Any]:
    request = validate_request(payload)
    problem = agent_pi.not_yet(rehearsal, platform.system()) or agent_model_gate.path_problem() if _with_pi(request) else None
    if problem:
        raise lane.HarnessError(problem)
    if output.is_symlink():
        raise lane.HarnessError("refusing a linked output folder")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file_lock(output / ".lock", blocking=False, busy_message="This output folder is in use."):
        if not resume and any(path.name != ".lock" for path in output.iterdir()):
            raise lane.HarnessError("choose an empty output folder for a new run")
        if any((output / name).is_symlink() for name in ("run.json", "report.json", "private", "private/home", "private/server.log")):
            raise lane.HarnessError("refusing linked run files")
        return _run_locked(request, output, cache, resume, say, rehearsal, go)


def _run_locked(request: Dict[str, Any], output: Path, cache: Path, resume: bool, say: Callable[[str], None], rehearsal: bool = False, go: Optional[lane.Go] = None) -> Dict[str, Any]:
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file_lock(cache / "benchmark.lock", blocking=False, busy_message="Another public benchmark run is active."):
        record_path, private = output / "run.json", output / "private"
        earlier = lane._load(record_path) if record_path.is_file() else None
        if earlier and not {"run_id", "image", "sessions"} <= set(earlier):
            raise lane.HarnessError("this folder holds another kind of run")
        if bool(earlier) != resume:
            raise lane.HarnessError("there is no earlier run to resume in this folder" if resume else "this folder already holds a run; resume it or choose a new folder")
        pins = load_tasks(benchmark_of(request))
        if earlier:  # before any refusal, so nothing of a killed run stays behind
            clean_up(earlier["run_id"])
            killed = (earlier.get("trying") or {}).get("folder")
            if killed and separate_tests(pins["tasks"]):  # its tests' own container carries no label of this run
                clean_up_tests(private / killed)
            put_back(earlier["image"])
            earlier["image"] = None
            write_json_atomic(str(record_path), earlier)
        spec = lane.harness_pins(lane.load_pins(), "harbor")
        home = lane.harness_home(spec, cache)
        harness, dataset = lane.verify_prepared(home, spec), fetch_tasks(home, pins["source"], chosen_tasks(pins, request["tasks"]))
        if request["server"]["mode"] == "managed":
            lane.check_files(_as_panel(request))
        guard = lane._resources() / "agent_tasks/network-guard.yaml"
        identity = {"request": {**request, "model": {key: value for key, value in request["model"].items() if key != "path"},
                                "server": {key: value for key, value in request["server"].items() if key not in ("binary", "model_name")}},
                    "model_name_sha256": lane._digest(request["server"]["model_name"]) if "model_name" in request["server"] else None,
                    "beside_binary_sha256": lane._libraries_digest(Path(request["server"]["binary"])) if "binary" in request["server"] else None,
                    "tasks_sha256": lane._digest(pins), "guard_sha256": lane._sha256_file(guard), "harness": harness,
                    "runner": {"version": __version__, "code_sha256": code_digests()}}
        if _with_pi(request):
            identity["relay_sha256"] = lane._sha256_file(relay_file(guard))
        if rehearsal:
            identity["rehearsal"] = True
        if earlier and earlier["identity"] != identity:
            raise lane.HarnessError("the earlier run used other settings or code; start a new folder")
        record = earlier or {"identity": identity, "run_id": uuid.uuid4().hex, "wall_seconds": 0.0, "output_tokens": 0, "attempts": 0, "server": None, "sessions": [], "complete": False, "tokens_unknown": False, "interrupted_tries": 0, "unlogged_tokens": 0, "trying": None, "docker": None, "trials": [], "set_aside": [], "image": None}
        before = lane.machine_sample()
        other_benchmark = lane.competing_benchmark(servers=request["server"]["mode"] == "managed")
        problem = lane.readiness_problem(before, other_benchmark)
        if problem:
            raise lane.HarnessError("not started: %s" % problem)
        offered = check_docker(chosen_tasks(pins, request["tasks"]))
        (private / "home").mkdir(parents=True, exist_ok=True, mode=0o700)
        record["attempts"] += 1
        previous = output / "report.json"
        if previous.exists():
            previous.rename(private / ("report-%s.json" % uuid.uuid4().hex))
        docker_before, starts_before = record["docker"], len(record["sessions"])
        if not record["complete"]:  # a finished run keeps the facts it was made with
            record["docker"] = offered
            record["nobody_looked"] = record.get("nobody_looked", False) or other_benchmark is None  # over every start
        reason = _run_trials(request, record, pins, dataset, guard, home, output, say, go)
        if len(record["sessions"]) == starts_before:  # refused, so no try has seen this Docker
            record["docker"] = docker_before or record["docker"]
        schedule = len(chosen_tasks(pins, request["tasks"])) * request["trials"]
        managed = request["server"]["mode"] == "managed"
        # After the server has stopped, its whole log once more, and only once: what it wrote as it shut down belongs
        # to the last try. This one value decides whether the run is complete, and it is the one the report shows.
        logged = log_count(output / "private/server.log", _asked(record)) if managed else None
        if not record["trying"]:
            if managed:
                # Also after a stop: the stop's reason stays when the count is known; unknown spend is said instead.
                problem = settle_log(record, logged) or settle_requests(record, output / "private/server.log", _as_panel(request))
                reason = problem or reason
                if not reason and least_spent(record["output_tokens"], [*record["trials"], *record["set_aside"]]) + record["unlogged_tokens"] > request["limits"]["total_output_tokens"]:
                    reason = "output_token_limit"
            if not reason and (record.get("traffic") or {}).get("unknown"):
                reason = "traffic_cannot_be_counted"  # the last replies went to a try whose network was never counted
            record["complete"] = reason is None and sum(row["status"] == "graded" for row in record["trials"]) == schedule
            write_json_atomic(str(output / "run.json"), record)
    summary = summarize(record["trials"], schedule, record["set_aside"], interrupted_tries=record["interrupted_tries"])
    summary.update(interrupted_tries=record["interrupted_tries"], unlogged_tokens_at_most=record["unlogged_tokens"])
    if record["trying"]:  # a try nobody could read yet is in no list, so no total is one
        summary.update(dict.fromkeys(("server_output_tokens", "turns", "unreadable_replies", "input_tokens", "output_tokens", "unlogged_tokens_at_most")), pending_tries=1)
    if record.get("unread_try"):  # how many replies the last try lost is still unread, so nobody knows the whole
        summary.update(output_tokens=None, unlogged_tokens_at_most=None)
    rows = [*record["trials"], *record["set_aside"]]
    if record["tokens_unknown"] or not managed and any(row.get("agent_started") is not False for row in rows):
        summary["unlogged_tokens_at_most"] = None  # without a whole log nobody knows how many replies are missing
    if managed:
        # The log's own total beside the rows' total, so that a reader sees when they differ (None: not readable).
        summary["server_log_output_tokens"] = logged
    # Runner counts an attached server's tokens from the agent alone, which can always miss some.
    short = output_known(rows)[1]
    used = (logged if managed else summary["output_tokens"]) if not (record["tokens_unknown"] or record["trying"] or record.get("unread_try") or short) else None
    summary["token_limit_kept"] = limit_kept(used, least_spent(logged, rows), record["unlogged_tokens"], request["limits"]["total_output_tokens"])
    reason = reason or ("rehearsal" if rehearsal else None)
    complete = reason is None and summary["graded"] == schedule
    if not complete:
        summary.update(passed=None, passed_in_time=None, rate=None, wilson_95=None)
    report = {"report_version": REPORT_VERSION, "experimental": True, "publishable": False, "state": "complete" if complete else "incomplete", "stopped_by": reason,
              "evidence_tier": "managed_local_run" if request["server"]["mode"] == "managed" else "community_observation", "benchmark": pins["benchmark"],
              "agent": dict(request.get("agent", TERMINUS)), "identity": identity, "identity_sha256": lane._digest(identity), "reported_server": record["server"], "machine": record["sessions"][-1]["machine"] if record["sessions"] else None, "docker": record["docker"], "attempts": record["attempts"],
              "wall_seconds": round(record["wall_seconds"], 1), "machine_before": before, "machine_after": lane.machine_sample(), "summary": summary, "traffic": record.get("traffic"), "trials": record["trials"], "set_aside": record["set_aside"]}
    report["protocol"] = agent_protocol.record(request, report["agent"], chosen_tasks(pins, request["tasks"]), pins, identity, record["server"], record["trials"], record["set_aside"], MAX_TRIES, summary, None if record.get("nobody_looked", True) else False, report["machine"], report["docker"])
    write_json_atomic(str(output / "report.json"), report)
    return report


_TIMING = rb"print_timing: [^\n]*\| +eval time = +[\d.]+ ms / +(\d+) tokens"


# What llama-server says of one request, by its number: that it begins, that its reply is finished, or that its prompt was
# too long for the context. And the start of each slot, before the first request, at a level that also shows every beginning.
_STEP = re.compile(rb"slot +launch_slot_: id +\d+ \| task +(?P<begins>\d+) \| processing task"
                   rb"|print_timing: (?:id +\d+ \| task +(?P<ends>\d+) )?[^\n]*\| +eval time = +[\d.]+ ms / +\d+ tokens"
                   rb"|srv +send_error: task id = +(?P<refused>\d+), error: request \(\d+ tokens\) exceeds the available context size"
                   rb"|slot +\w+: id +\d+ \| task +-1 \| (?P<starts>new slot), n_ctx")
CANNOT_TELL = "cannot tell"


def log_count(log: Path, asked: bool, kept: Optional[Dict[str, int]] = None) -> Optional[int]:
    """The server's own count of every reply in its log, or None when it cannot tell. The one reader of the log.

    A log that is missing after anything was asked, that cannot be opened or read, or that shrank is not known.
    With `kept` (an offset and the count up to it) only what was appended is read, so that a long log can be read
    every second; a line still being written is left for the next read. Without it, the whole log is read.
    """
    start = kept["offset"] if kept else 0
    try:
        with open(log, "rb") as handle:
            if os.fstat(handle.fileno()).st_size < start:
                return None  # shorter than what was already read from it
            handle.seek(start)
            data = handle.read()
    except FileNotFoundError:
        return None if (asked or start) else 0
    except OSError:
        return None
    if kept is None:
        return sum(int(n) for n in re.findall(_TIMING, data))
    whole = data[:data.rfind(b"\n") + 1]
    kept["offset"] += len(whole)
    kept["tokens"] += sum(int(n) for n in re.findall(_TIMING, whole))
    return kept["tokens"]


def log_requests(log: Path, start: Optional[int]) -> Optional[Dict[str, int]]:
    """How many requests this part of the server's log shows, and how many of those have both their beginning and their end.
    None if it cannot tell.

    llama-server says when it begins a request, before the first word, and only for a finished one how long it took. It also
    begins one whose prompt is too long for its context and then refuses it. That one ended too, without a word.
    An end belongs only to a beginning before it with the same number. Any other end shows that lines are missing. It is
    counted as one more request without both, so that nobody takes the log's tokens for all there were.
    The server's start already shows that it writes these lines, so the first task's log can say that nothing was asked.
    A log that names no beginning anywhere is another server's.
    """
    if start is None:
        return None
    try:
        return _read_requests(log, start)
    except OSError:
        return None


class _ShorterLog(OSError):
    """The server's log holds less than was already read from it, so lines are gone for good."""


def _read_requests(log: Path, start: int) -> Optional[Dict[str, int]]:
    """`log_requests` for a log that has to be readable. None then means that this server does not write such lines."""
    with open(log, "rb") as handle:
        if os.fstat(handle.fileno()).st_size < start:
            raise _ShorterLog("the log is shorter than it was")
        parts = handle.read(start), handle.read()
    tells, shown, matched, waiting = False, 0, 0, collections.Counter()  # `waiting` holds (in this part, number)
    for own, part in enumerate(parts):
        for step in _STEP.finditer(part):
            kind, number = step.lastgroup, step.group(step.lastgroup) if step.lastgroup else None
            if kind == "starts":
                tells = True
                waiting.clear()  # another server, which counts from 0 again
            elif kind == "begins":
                tells = True
                waiting[own, number] += 1
                shown += own
            elif waiting[own, number]:
                waiting[own, number] -= 1
                matched += own
            elif own and waiting[0, number]:  # the late end of a request from before
                waiting[0, number] -= 1
            else:
                shown += own
    return {"begun": shown, "finished": matched} if tells else None


def _begun(managed: bool, requests: Optional[Mapping[str, int]]) -> Union[int, str, None]:
    """What the server's log says of the requests in a try. An attached server has no log here."""
    return requests["begun"] if requests else CANNOT_TELL if managed else None


def settle_log(record: Dict[str, Any], count: Optional[int]) -> Optional[str]:
    """Charge what the server logged beyond what is counted to the last finished try. None, or why it cannot.

    While the answer is unknown nothing changes: the pointer to the last try stays, and the run cannot be complete.
    """
    if count is None:
        return "server_log_could_not_be_read"
    if count < record["output_tokens"]:
        record["tokens_unknown"] = True  # shorter than what was already counted from it: for good
        return "output_tokens_unknown"
    _charge_late(record, count - record["output_tokens"])
    record["output_tokens"] = count
    return None


def settle_requests(record: Dict[str, Any], log: Path, panel: Mapping[str, Any]) -> Optional[str]:
    """If the log could not be read when the last try ended, its replies without an end are still to be charged, and its
    row does not name them. This does both at the first good read, as if the log had been readable all along. Nothing else
    has run since, so what follows the try's start in the log is its own. None, or why it cannot."""
    unread, row = record.get("unread_try"), _last_try(record)
    if not unread or row is None:
        return None
    try:
        requests, sampler = _read_requests(log, unread["log_offset"]), _another_sampler(panel, log, unread["log_offset"])
    except _ShorterLog:
        record["tokens_unknown"] = True
        return "output_tokens_unknown"
    except (OSError, ValueError, lane.HarnessError):
        return "server_log_could_not_be_read"
    row.update({**sampler, **_broken_off(requests)})
    _asked_after_all(row, requests)
    if requests:
        record["unlogged_tokens"] += unread["longest_reply"] * max(0, requests["begun"] - requests["finished"] - unread["charged"])
    del record["unread_try"]
    return None


def _charge_late(record: Dict[str, Any], tokens: int) -> None:
    """Replies logged outside any try belong to the last try. If no network was seen for that try, the server has
    now answered a task whose traffic was never counted: the traffic is unknown from here on.

    A try whose log could not be read when it ended has only the part that was known then. Now it gets its count, unless
    the log has lost lines: then no later count can make up for them."""
    row = _last_try(record)
    if row is not None and (tokens or "server_output_tokens_at_least" in row):
        known = "server_output_tokens_at_least" if record["tokens_unknown"] and "server_output_tokens_at_least" in row else "server_output_tokens"
        row[known] = row.pop("server_output_tokens_at_least", row["server_output_tokens"] or 0) + tokens
        if not row[known]:
            return
        if row.get("no_network_seen") and record.get("traffic") is not None:
            record["traffic"]["unknown"] = True


def _last_try(record: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if not record.get("last_try"):
        return None
    kind, index = record["last_try"]
    if kind not in ("trials", "set_aside") or type(index) is not int or not 0 <= index < len(record[kind]):
        raise lane.HarnessError("run.json points at a try it does not hold; preserve the folder and check it")
    return record[kind][index]


def _point_to(record: Dict[str, Any], row: Optional[Mapping[str, Any]]) -> None:
    """Keep the pointer on the same row after rows moved between lists."""
    for kind in ("trials", "set_aside"):
        for index, candidate in enumerate(record[kind]):
            if candidate is row:
                record["last_try"] = [kind, index]
                return


def _asked(record: Mapping[str, Any]) -> bool:
    return any(session.get("asked") for session in record["sessions"])


def _run_trials(request: Mapping[str, Any], record: Dict[str, Any], pins: Mapping[str, Any], dataset: Path, guard: Path, home: Path, output: Path,
                say: Callable[[str], None], go: Optional[lane.Go] = None) -> Optional[str]:
    """Run what is left of the schedule, one task at a time. Returns why it stopped early, or None."""
    limits, private, managed, panel = request["limits"], output / "private", request["server"]["mode"] == "managed", _as_panel(request)
    traffic_was_unknown = bool((record.get("traffic") or {}).get("unknown"))  # on record, for good, before this attempt
    log, started, spent = private / "server.log", time.monotonic(), record["wall_seconds"]
    disks, traffic = (output, image_disk()), Traffic(record, record["run_id"], limits.get("traffic_gb"), limits.get("assumed_mbit"))
    deadline = started + limits["wall_seconds"] - spent
    log_start = log.stat().st_size if log.is_file() else 0
    schedule = [(task, trial) for trial in range(request["trials"]) for task in chosen_tasks(pins, request["tasks"])]
    logged_now = log_count(log, _asked(record)) if managed else None
    if managed and logged_now is None:
        return "server_log_could_not_be_read"  # nothing is changed, and the same read happens on the next resume
    if not record["trying"] and managed:
        problem = settle_log(record, logged_now) or settle_requests(record, log, panel)
        if problem:
            write_json_atomic(str(output / "run.json"), record)
            return problem
    by_name = {task["name"]: task for task in chosen_tasks(pins, request["tasks"])}
    if record["trying"]:  # Runner was killed during a try, so nothing else recorded it
        trying = record["trying"]
        # A log that lost lines no longer shows what was already counted from it for this try. That much is still known.
        lost_lines, requests = logged_now is not None and logged_now < record["output_tokens"], None
        if managed and trying.get("log_offset") is not None:
            try:
                requests = _read_requests(log, trying["log_offset"])
            except _ShorterLog:
                lost_lines = True
            except OSError:  # like the count above: nothing is changed, and the same read happens on the next resume
                return "server_log_could_not_be_read"
        intact = None if lost_lines else requests  # lines that are gone could have shown a request
        logged_for_try = None if logged_now is None or "output_tokens" not in trying else (record["output_tokens"] if lost_lines else logged_now) - trying["output_tokens"]
        # Tries already on record were read and proven when they ended: they are not judged again.
        answer, found = earlier_try(private, by_name[trying["task"]], trying["trial"], trying, logged_for_try if _own_answer(intact) else 0,
                                    skip=frozenset(record.get("folders") or ()), asked=record.get("job_files") or {}, request=request,
                                    begun=_begun(managed, intact))
        if answer == UNKNOWN:  # a grade may be there: nothing may run until it can be read, and nothing is changed
            # A run whose traffic is already unknown for good keeps saying so; it stays stopped either way.
            return "traffic_cannot_be_counted" if traffic_was_unknown else "a_trial_could_not_be_read"
        ended, found, cut = (found if answer == kind else None for kind in (ENDED, GRADED, EMPTY))
        began = (found or ended or cut or {}).get("agent_started")  # as Harbor's own result shows it, or None
        if not found and trying.get("graded"):
            return "a_graded_try_cannot_be_found"  # its grade was read once; it may never run again
        logged = logged_now if managed else None
        tokens = None if logged is None or "wall_seconds" not in trying or lost_lines else logged - trying["output_tokens"]
        if found:  # killed after Harbor wrote a grade: kept, never run again
            record["set_aside"].append(unproven_row(found, trying["task"], trying["trial"], tokens, "a_graded_try_was_not_proven"))
        elif ended:  # killed after it had ended without a grade. That is how it counts, so its answer is not replaced
            record["trials"].append({"task": trying["task"], "trial": trying["trial"], **ended, "server_output_tokens": tokens})
        else:
            record["interrupted_tries"] += 1
            if "wall_seconds" in trying:  # charged up to the last save, a second before the kill at most
                # While a stop is carried out nothing is saved, so after a kill in it nobody knows how long the try took.
                seconds = record["wall_seconds"] - trying["wall_seconds"] if trying.get("unread") or not trying.get("removed_at") else None
                record["set_aside"].append(interrupted_row(trying["task"], trying["trial"], seconds, tokens, "a_trial_could_not_be_read" if trying.get("unread") else "killed", began,
                                                           gate=_recovered_gate(private / trying["folder"], request) if trying.get("folder") else None, known=cut or {}))
        if ended:
            record["last_try"] = ["trials", len(record["trials"]) - 1]
        elif "wall_seconds" in trying or found:
            record["last_try"] = ["set_aside", len(record["set_aside"]) - 1]
        if requests:
            _last_try(record).update({**_another_sampler(panel, log, trying["log_offset"]), **_broken_off(requests)})
        if lost_lines and logged_for_try is not None:
            _last_try(record)["server_output_tokens_at_least"] = logged_for_try
        record["tokens_unknown"] = record["tokens_unknown"] or not managed and began is not False
        lost = _recovered_gate(private / trying["folder"], request) if trying.get("folder") else None
        # One reply can have been on its way at the kill. The agent can have lost others before.
        lost_replies = (began is not False) + (lost["replies_not_finished"] if lost else 0)
        record["unlogged_tokens"] += _longest_reply(request, lost) * max(lost_replies, requests["begun"] - requests["finished"] if requests else 0)
        record["trying"] = None
        if trying.get("folder"):
            record.setdefault("folders", []).append(trying["folder"])
        if lost_lines:
            record["tokens_unknown"] = True  # the log is shorter than what was already counted from it
        elif logged_now is not None:
            record["output_tokens"] = logged_now  # the killed try took everything logged since its start
    if record["complete"] and record["tokens_unknown"]:
        record["complete"] = False
    last = _last_try(record)
    # Resuming runs a trial again, once, if the model never answered in it. Trying until it passes would bias the score.
    again = [row for row in record["trials"] if may_run_again(row, record["set_aside"])]
    record["trials"] = [row for row in record["trials"] if row not in again]
    record["set_aside"] += again
    _point_to(record, last)  # the same row, wherever it is now
    done = {(row["task"], row["trial"]) for row in record["trials"]}
    # A grade that was read but never proven is final: running the task again could give the opposite grade.
    # This also finds it in a checkpoint an older Runner left, from the trial folder.
    recorded = {(row["task"], row["trial"]) for row in [*record["trials"], *record["set_aside"]] if row["status"] == "graded"}
    for name, trial in sorted({(task["name"], trial) for task, trial in schedule} - done - recorded):
        answer, found = earlier_try(private, by_name[name], trial, skip=frozenset(record.get("folders") or ()), asked=record.get("job_files") or {}, request=request)
        if answer == UNKNOWN:
            return "a_trial_could_not_be_read"
        if answer == GRADED:  # its tokens were counted for the run, but not for this try
            record["set_aside"].append(unproven_row(found, name, trial, None, "a_graded_try_was_not_proven"))
        elif answer == ENDED:
            record["trials"].append({"task": name, "trial": trial, **found, "server_output_tokens": None})
            done.add((name, trial))
    final = next((row["unproven"] for row in record["set_aside"] if row.get("unproven")), None)
    if final:
        record["complete"] = False
        write_json_atomic(str(output / "run.json"), record)
        return final
    if traffic.over():  # no server, task or retry can restore a missing measurement
        record["complete"] = False
        write_json_atomic(str(output / "run.json"), record)
        return traffic.over()
    if record["complete"]:  # nothing is left, and every limit already held
        return None
    if time.monotonic() > deadline:  # said in a report like any other stop. A server would only fail to get ready in no time
        return "wall_time_limit"

    def save() -> None:
        record["wall_seconds"] = spent + time.monotonic() - started
        write_json_atomic(str(output / "run.json"), record)

    # The earlier attempts' log is counted once, whole, even if a kill left its last line without an end. Only what
    # this attempt appends is read incrementally, by the same strict reader.
    read = {"offset": log_start, "tokens": logged_now or 0, "known": True}

    def refresh() -> Optional[str]:
        """The log's count now, or why it is not known. What it shows beyond the counted tokens belongs to the
        running try if there is one, otherwise to the last finished try. Nothing may spend on a remembered count."""
        if not managed:
            return None
        logged = log_count(log, True, read)
        read["known"] = logged is not None and logged >= record["output_tokens"]
        if logged is None:
            return "server_log_could_not_be_read"
        if logged < record["output_tokens"]:
            record["tokens_unknown"] = True
            return "output_tokens_unknown"
        if not record["trying"]:
            _charge_late(record, logged - record["output_tokens"])
        record["output_tokens"] = logged
        return None if record["trying"] else settle_requests(record, log, panel)

    def unread_log(row: Dict[str, Any]) -> None:
        """If the log cannot be read now, nobody knows what the server wrote in this try. The next good read tells."""
        if managed and not read["known"]:
            row.update(server_output_tokens=None, server_output_tokens_at_least=row["server_output_tokens"])

    def saw(jobs: Path) -> bool:
        """Note in `trying` what exists of the try: its job folder, a trial folder in it, a result, a test listing.
        True if anything new was seen. What was once seen can never again count as never there."""
        seen = record["trying"].setdefault("seen", [])
        before = len(seen)

        def note(name: str, there: bool) -> None:
            if there and name not in seen:
                seen.append(name)
        with contextlib.suppress(OSError):
            note("job", "job" in os.listdir(jobs))
            if "job" in seen and not {"trial", "result", "listing"} <= set(seen):
                for run_name in os.listdir(jobs / "job"):
                    with contextlib.suppress(OSError):  # the job's own files are no folders
                        files = os.listdir(jobs / "job" / run_name)
                        note("trial", True)
                        note("result", "result.json" in files)
                        note("listing", "verifier" in files and "ctrf.json" in os.listdir(jobs / "job" / run_name / "verifier"))
        return len(seen) > before

    def settle() -> None:
        if refresh() is None:
            save()

    def over(process: Any, stop: Any, starting: bool = False) -> Optional[str]:
        unknown = refresh()
        if unknown:  # a try in progress is stopped in order; no new one starts
            return unknown
        spent = least_spent(record["output_tokens"], [*record["trials"], *record["set_aside"]]) + record["unlogged_tokens"]
        # Before a task starts, a budget that is exactly used up leaves nothing it could spend.
        if starting and spent >= limits["total_output_tokens"]:
            return "output_token_limit"
        return stop.reason or ("server_exited" if managed and process.poll() is not None else None) or ("wall_time_limit" if time.monotonic() > deadline else None) \
            or ("output_tokens_unknown" if record["tokens_unknown"] else None) \
            or ("output_token_limit" if spent > limits["total_output_tokens"] else None) \
            or traffic.over() \
            or ("memory_pressure_critical" if lane.machine_sample()["pressure_level"] == 4 else None) \
            or ("disk_almost_full" if min(shutil.disk_usage(disk).free for disk in disks) / 1e9 < limits["free_disk_gb"] else None)

    def note(image: Optional[Dict[str, Any]]) -> None:
        record["image"] = image
        save()

    save()
    try:
        with lane._Stop() as stop, _server(request, private, stop, deadline, save, go) as (base, process, seen):
            context = seen["context_tokens_per_slot"] or _reported_context(base, request["server"])
            problem = lane.server_change(seen, record["sessions"], len(record["trials"]))
            if not problem and any(session["asked"] and session["context_tokens"] != context for session in record["sessions"]):
                problem = "the server's context size changed since the earlier attempt; start a new folder"
            if problem:
                say(problem)
                return "server_cannot_be_matched_to_the_earlier_attempt"
            machine = {**this_machine(), "docker_architecture": record["docker"].get("architecture")}
            if any(session["asked"] and session["machine"] != machine for session in record["sessions"]):
                return "machine_changed_since_the_earlier_attempt"
            session = {"server": seen, "server_after": None, "context_tokens": context, "asked": False, "machine": machine,
                       "listed_sha256": None if managed else _listed(base, request["server"])}
            record["sessions"].append(session)
            record["server"], env = {**seen, "context_tokens_for_the_agent": context}, environment(home, private / "home", record["run_id"])
            if not managed:  # its label is only what the request says
                record["server"]["lists_the_named_model"] = _lists(base, request["server"])
            reason = None
            if any((task["name"], trial) not in done for task, trial in schedule):
                reason = over(process, stop) or fetch_guard(traffic, save, deadline - time.monotonic())
            if reason:
                return reason
            for task, trial in schedule:
                if (task["name"], trial) in done:
                    continue
                settle()
                reason = over(process, stop, starting=True)
                if reason:
                    return reason
                say("%s (%d of %d)" % (task["name"], len(record["trials"]) + 1, len(schedule)))
                jobs = private / ("%s-%d" % (task["name"], trial))
                if jobs.is_symlink():
                    raise lane.HarnessError("refusing a linked trial folder")
                if jobs.exists():  # Preserve the interrupted attempt and its original paths.
                    jobs = private / ("%s-%s-%d" % (task["name"], uuid.uuid4().hex, trial))
                jobs.mkdir(mode=0o700)
                settings = job_config(request, task, dataset, guard, jobs, base, context, agent_cap(request, pins))
                write_json_atomic(str(jobs / "job.json"), settings)
                record.setdefault("job_files", {})[jobs.name] = lane._digest(settings)  # what was asked for, also if the file changes later
                fetched = False
                try:
                    try:
                        if traffic.limit:  # stays booked if this fails or is killed
                            if traffic.kept["bytes"] + PULL_AHEAD > traffic.kept["stop_at_bytes"]:
                                return "traffic_limit"
                            traffic.book(PULL_AHEAD)
                            traffic.kept["pulling"] = True
                            save()
                        pull(task, min(1800, deadline - time.monotonic()), note, save)
                        fetched = True
                        if traffic.limit:
                            problem = traffic.pulled(_pinned(task), bool((record["image"] or {}).get("was_here")), lambda: image_bytes(task))  # noqa: B023 - called at once
                            if problem:
                                return problem
                    except (OSError, ValueError, lane.HarnessError, subprocess.SubprocessError):
                        if traffic.limit and fetched:
                            traffic.unknown()  # it is here, and Docker did not say how large it is
                        elif traffic.limit:
                            traffic.pull_failed(_pinned(task))
                        return stop.reason or "a_task_image_could_not_be_fetched"
                    # The pull can take half an hour: the last task's final reply may be logged meanwhile, the time
                    # or the memory may run out, the log may become unreadable. Every limit is checked again, and only
                    # then does this try's count begin.
                    reason = over(process, stop, starting=True)
                    if reason:
                        return reason
                    tokens_before = record["output_tokens"]
                    traffic.new_task()
                    started_at = record["wall_seconds"]
                    session["asked"], record["trying"] = True, {"task": task["name"], "trial": trial, "wall_seconds": started_at, "output_tokens": tokens_before,
                                                            "folder": jobs.name, **({"log_offset": read["offset"]} if managed else {})}
                    save()  # before anything is asked, so that even a killed Runner leaves this try on record
                    with _model_route(request, task, base, jobs) as (gate, route), \
                            lane.leashed([str(home / "venv/bin/harbor"), "run", "-c", str(jobs / "job.json"), "--yes"], {**env, **route}, jobs / "harbor.log", private) as child, \
                            TrafficWatch(traffic, record["run_id"]) as watch:
                        code = child.poll()
                        while code is None and reason is None:
                            time.sleep(1.0)
                            if saw(jobs):  # what was once there can never again count as never there
                                save()
                            if gate:  # a request that waits for its first word asks nothing itself
                                gate.still_open()
                            reason = watch.reason or over(process, stop)
                            save()
                            code = child.poll()
                        if stop.at:
                            record["trying"]["signalled_at"] = stop.at
                        # The program that holds Harbor was killed: it says nothing of Harbor. Or a shutdown sent its signal to
                        # every process, and Harbor was not ready for it yet.
                        if code is not None and (code < 0 or code == 128 + signal.SIGTERM and stop.reason):
                            reason = reason or over(process, stop) or "harness_failed"
                        elif code is not None and not watch.removed_at:
                            record["trying"]["ended_by_itself"] = True  # a stop that came with it did not cut this try short
                            save()
                        if (code is None or code < 0) and reason or watch.removed_at:  # from here on, what fails in the try is this stop's doing
                            record["trying"]["removed_at"] = watch.removed_at or time.time()
                            save()
                        # Removed while the watch still reads, so that the network's last moment is charged too.
                        # Both accounting steps happen whatever stopped the try.
                        if not clean_up(record["run_id"]) and traffic.limit:
                            traffic.unknown()
                        waited = time.monotonic()
                        while traffic.limit and watch.running() and not traffic.gone and time.monotonic() - waited < CUT_SECONDS:
                            time.sleep(0.1)
                    closed = traffic.close() if traffic.limit else None
                    reason = reason or watch.reason or closed
                finally:
                    if not clean_up(record["run_id"]) and traffic.limit:
                        traffic.unknown()
                    if traffic.limit:
                        traffic.close()  # also after an interruption: the network must be seen gone, its end charged
                    if separate_tests([task]) and not clean_up_tests(jobs):
                        say("   the container of this task's tests may still be there; `docker ps` shows it")
                    put_back(record["image"])
                    note(None)
                if record["trying"] and saw(jobs):  # before the result is read, so that a kill cannot lose it
                    save()
                # What the server logged for this try is evidence too: an answered try had its folders. A log that
                # cannot be read now does not say it was not answered.
                log_problem = refresh()
                logged_here = managed and log_problem is None and record["output_tokens"] > tokens_before
                offset = record["trying"].get("log_offset")
                requests = log_requests(log, offset) if managed and log_problem is None else None
                try:
                    outcome = read_trial(jobs / "job", task, tuple(record["trying"].get("seen") or ()), bool(managed and (log_problem or logged_here and _own_answer(requests))), record["job_files"][jobs.name], *(record["trying"].get(name) for name in ("removed_at", "signalled_at")), _begun(managed, requests))
                except Exception as error:  # noqa: BLE001 - whatever failed, the outcome of this try is not known
                    # Not known is not "no result": a grade may be there. The try stays on record as begun, so that
                    # nothing runs and nothing is concluded until it can be read, exactly as after a kill.
                    record["trying"]["unread"] = True
                    if traffic.limit and traffic.bridge is None and logged_here:
                        traffic.unknown()  # the server answered a try whose network was never counted
                    save()
                    say("   the files of this try could not be read (%s); nothing more runs until they can" % type(error).__name__)
                    # A run whose traffic is unknown for good says so; it stays stopped either way.
                    return "traffic_cannot_be_counted" if traffic.limit and traffic.kept.get("unknown") else "a_trial_could_not_be_read"
                if outcome["status"] == "graded":  # from now on this try may never run again, even after a kill
                    record["trying"]["graded"] = True
                    save()
                reason = refresh() or reason  # replies logged while the task was cleaned up belong to this try
                if managed:
                    # The server never logs the length of a reply that broke off, so charge the most it can have been. Both
                    # agents can ask again after one. Pi's gate counts each, and the log shows each request that has no end.
                    counted, requests = gate.summary() if gate else None, log_requests(log, offset)
                    _asked_after_all(outcome, requests)
                    lost_replies = counted["replies_not_finished"] if counted else int(outcome["ending"] != "finished")
                    record["unlogged_tokens"] += _longest_reply(request, counted) * max(lost_replies, requests["begun"] - requests["finished"] if requests else 0)
                    if requests is None:  # the first good read of the log charges the rest
                        record["unread_try"] = {"log_offset": offset, "charged": lost_replies, "longest_reply": _longest_reply(request, counted)}
                if not managed:  # no server log to count from, so the agent's own number is charged, also for a stopped try
                    if never_answered(outcome):
                        pass  # Harbor never started the agent, so there is nothing to charge
                    elif outcome.get("output_tokens") is None:
                        record["tokens_unknown"] = True  # for good: this run can no longer show that it kept its limit
                    else:
                        record["output_tokens"] += outcome["output_tokens"]
                # A stop can come in the second in which a try ended. An ended one is recorded as what it is.
                interrupted = reason and outcome["ending"] in CUT_SHORT and not (outcome["ending"] == "no_result" and record["trying"].get("ended_by_itself"))
                # Without a network no task could move anything. But a try in which the agent worked, or which the
                # server answered, had one that was never counted. The row keeps the mark, for replies logged later.
                no_network = {"no_network_seen": True} if traffic.limit and traffic.bridge is None else {}
                if no_network and (_agent_worked(outcome) or (managed and record["output_tokens"] > tokens_before)):
                    reason = traffic.unknown()
                if interrupted:
                    sampled: Dict[str, str] = {}
                    with contextlib.suppress(OSError):  # an unreadable log is what stopped this try, and its row must not be lost
                        sampled = _another_sampler(panel, log, offset) if managed else {}
                    record["interrupted_tries"] += 1
                    record["set_aside"].append({**interrupted_row(task["name"], trial, record["wall_seconds"] - started_at,
                                                                  record["output_tokens"] - tokens_before if managed else None, reason, outcome.get("agent_started"),
                                                                  agent_pi.before_the_tests(gate.summary(), None) if gate else None, outcome), **no_network,
                                                **sampled, **_broken_off(requests)})
                    unread_log(record["set_aside"][-1])
                    record["last_try"], record["trying"] = ["set_aside", len(record["set_aside"]) - 1], None
                    record.setdefault("folders", []).append(jobs.name)  # this try is on record: never scanned again
                    save()
                    return reason
                reason = over(process, stop) or reason  # graded in the same second as a stop: it counts, and is never run again
                began = outcome.pop("tests_began_at", None)
                row = {"task": task["name"], "trial": trial, **outcome, **({"gate": agent_pi.before_the_tests(gate.summary(), began)} if gate else {}),
                       # Terminus 2 alone says so, and only in a record that it could write to its end.
                       "unreadable_replies": None if gate or outcome["ending"] == "no_result" and outcome.get("agent_started") is not False else unreadable_replies(jobs / "job"),
                       "server_output_tokens": record["output_tokens"] - tokens_before if managed else None, **no_network, **_broken_off(requests)}
                unread_log(row)
                if no_network and row["server_output_tokens"]:  # answered between the two reads of the log
                    reason = traffic.unknown()
                try:
                    problem = None if managed else _swapped(base, panel, request["server"], session)
                    if not problem and managed and row["status"] == "graded":
                        problem = _evidence_problem(panel, lane._server_evidence(log, offset), row) or (agent_pi.accounting_problem(row, row["gate"], request["agent"]["version"]) if gate else None)
                    elif managed:
                        row.update(_another_sampler(panel, log, offset))
                except (OSError, ValueError, lane.HarnessError):
                    problem = "server_log_could_not_be_read"
                if problem and row["status"] == "graded":
                    # Kept, with the first evidence, and final: the run stops here for good.
                    record["set_aside"].append(unproven_row(row, task["name"], trial, row["server_output_tokens"],
                                                            problem if problem in UNPROVEN else "a_graded_try_was_not_proven"))
                    record["last_try"], record["trying"] = ["set_aside", len(record["set_aside"]) - 1], None
                    record.setdefault("folders", []).append(jobs.name)  # this try is on record: never scanned again
                    save()
                    return problem
                record["trials"].append(row)
                record["last_try"], record["trying"] = ["trials", len(record["trials"]) - 1], None
                record.setdefault("folders", []).append(jobs.name)  # this try is on record: never scanned again
                save()
                say("   %s, %s" % ("passed" if row["passed"] else "not passed" if row["status"] == "graded" else "no result", row["ending"]))
                if problem or reason:
                    return problem or reason
            settle()
            reason = over(process, stop)  # a limit passed in the last task counts too
            record["complete"] = False  # set in `run` once the final log is settled
            return reason
    finally:
        save()


def _chip() -> Optional[str]:
    if platform.system() == "Darwin":
        return lane._output("sysctl", "-n", "machdep.cpu.brand_string").strip() or None
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return None


def code_digests() -> List[str]:
    """Every file of Runner's own that decides what a report of this lane says. A run goes on only with the same ones."""
    return [lane._sha256_file(Path(name)) for name in (__file__, *(module.__file__ for module in (lane, agent_pi, agent_model_gate, agent_protocol)))]


def this_machine() -> Dict[str, Any]:
    """What decides speed, and with it how many tasks run out of time."""
    gpus = lane._output("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").splitlines()
    return {"system": platform.system(), "architecture": platform.machine(), "cpus": os.cpu_count(), "gpus": [line.strip() for line in gpus if line.strip()],
            "chip": _chip(), "visible_gpus": os.environ.get("CUDA_VISIBLE_DEVICES")}


def _swapped(base: str, panel: Mapping[str, Any], server: Mapping[str, Any], session: Dict[str, Any]) -> Optional[str]:
    """Whether the attached server still is the one this session started with."""
    try:
        after = lane.observe_server(base, panel, None)
        context, listed = after["context_tokens_per_slot"] or _reported_context(base, server), _listed(base, server)
    except (lane.HarnessError, OSError, ValueError, KeyError, TypeError):
        return "server_gone"
    if lane._replaced(session["server"], after) or context != session["context_tokens"] or listed != session["listed_sha256"]:
        session["server_after"] = after
        return "server_changed_during_the_run"
    return None


def _lists(base: str, server: Mapping[str, Any]) -> Optional[bool]:
    """Whether the attached server names the model that the request names. None if its list cannot be read."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
        return any(model["id"] == server.get("model_name") for model in lane._http_json(base + "/models")["data"])
    return None


def _listed(base: str, server: Mapping[str, Any]) -> Optional[str]:
    """Digest of where the server says this model comes from. vLLM names the folder there."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
        for model in lane._http_json(base + "/models")["data"]:
            if model["id"] == server.get("model_name"):
                return lane._digest([model.get("root"), model.get("parent")])
    return None


def _reported_context(base: str, server: Mapping[str, Any]) -> int:
    """vLLM and SGLang name their context size in the model list."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
        for model in lane._http_json(base + "/models")["data"]:
            if model["id"] == server.get("model_name") and type(model["max_model_len"]) is int:
                return model["max_model_len"]
    raise lane.HarnessError("this server does not report its context size, which the agent needs")


EMPTY, GRADED, ENDED, UNKNOWN = "proven_empty", "has_a_grade", "ended_without_a_grade", "cannot_tell"


def earlier_try(private: Path, task: Mapping[str, Any], trial: int, trying: Optional[Mapping[str, Any]] = None,
                tokens: Optional[int] = None, skip: frozenset = frozenset(), asked: Optional[Mapping[str, str]] = None, request: Mapping[str, Any] = {},
                begun: Union[int, str, None] = None) -> Tuple[str, Any]:
    """Whether an earlier try of this task ended, and with a grade or without. The one place that decides that a task
    whose Runner was killed may run again.

    Returns (EMPTY, outcome or None), (GRADED, outcome), (ENDED, outcome) or (UNKNOWN, why). EMPTY is a try that was cut
    short, with what Harbor had counted in it if the killed Runner's own try left that, or one that Harbor never began. It needs positive proof: every directory that
    could hold a result was listed with a call that raises on failure, and every file there was read and parsed
    with errors propagating (`_try_outcome`, which also reads a try for the first time). Anything else, an error,
    an entry that cannot be listed, statted or read, a file half written or gone between listing and reading, is
    UNKNOWN: then nothing may run, nothing is changed, and the same check runs again on the next resume.
    """
    pattern = re.compile(r"^%s(-[0-9a-f]{32})?-%d$" % (re.escape(task["name"]), trial))
    # What the Runner itself saw while the try ran. Missing is proof of nothing only for what was never there.
    known = trying or {}
    seen, own = frozenset(known.get("seen") or ()), known.get("folder")
    found = ended = cut = None
    try:
        if not _is_folder(os.stat(private, follow_symlinks=False)):
            raise lane.HarnessError("the private folder is not a folder")
        names = _entries(private)
        if own and own not in names:
            raise lane.HarnessError("the try's own folder is gone")
        for name, info in sorted(names.items()):
            mine = name == own
            if not mine and (not pattern.match(name) or name in skip):
                continue  # another task's, or a try already on record
            if not _is_folder(info):
                if mine:
                    raise lane.HarnessError("the try's own folder is not a folder")
                continue
            outcome = _try_outcome(private / name, task, seen if mine else frozenset(), bool(tokens) if mine else False, asked=None if asked is None else asked.get(name, ""),
                                   removed_at=known.get("removed_at") if mine else None, signalled_at=known.get("signalled_at") if mine else None, begun=begun if mine else None)
            if outcome:
                outcome.pop("tests_began_at", None)  # says nothing without the gate's own times, which ended with its process
                gate = _recovered_gate(private / name, request)
                outcome.update({"gate": gate, "unreadable_replies": None} if gate else {"unreadable_replies": unreadable_replies(private / name / "job")})
            if outcome and outcome["status"] == "graded":
                if found:
                    raise lane.HarnessError("two grades for one task")
                found = outcome
            elif outcome and outcome["ending"] not in CUT_SHORT:
                ended = outcome
            elif outcome and mine:
                cut = outcome
            elif not outcome and mine and known.get("ended_by_itself"):  # Harbor's own end without a result, and no stop
                tried = "job" in _entries(private / name) and any(_is_folder(entry) for entry in _entries(private / name / "job").values())
                ended = {"status": "ungraded", "passed": None, "ending": "no_result", "agent_started": None if tried else False}
    except Exception as error:  # noqa: BLE001 - every failure means the answer is not known
        return UNKNOWN, "%s: %s" % (type(error).__name__, error)
    return (GRADED, found) if found else (ENDED, ended) if ended else (EMPTY, cut)


def _recovered_gate(folder: Path, request: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """What the gate of a Pi try wrote down before its Runner was killed, or None for Terminus 2. Its times are lost."""
    return agent_pi.before_the_tests(agent_model_gate.summarize(agent_model_gate.read(folder / GATE_LOG)), None) if _with_pi(request) else None


def glob_escape(text: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", text)


# The one shape of a graded try whose grade could not be proven: kept in `set_aside`, graded, never interrupted,
# with one of these reasons. It stops the run for good.
UNPROVEN = ("server_log_does_not_account_for_every_reply", "server_log_could_not_be_read", "server_gone",
            "server_changed_during_the_run", "a_graded_try_was_not_proven", "the_model_gate_failed", "the_gate_does_not_account_for_every_reply",
            "the_model_may_have_answered_during_the_tests", "another_version_of_the_agent_asked", *agent_protocol.ANOTHER_SAMPLER)


def unproven_row(outcome: Mapping[str, Any], task: str, trial: int, tokens: Optional[int], reason: str) -> Dict[str, Any]:
    if reason not in UNPROVEN:
        raise ValueError(reason)
    return {**outcome, "task": task, "trial": trial, "status": "graded", "server_output_tokens": tokens, "unproven": reason}


def interrupted_row(task: str, trial: int, seconds: Optional[float], tokens: Optional[int], reason: Optional[str], started: Optional[bool] = None, gate: Optional[Mapping[str, Any]] = None,
                    known: Mapping[str, Any] = {}) -> Dict[str, Any]:
    """An interrupted try, so that its time and tokens are charged. It is no try in the sense of MAX_TRIES.

    `started` says whether Harbor had started the agent, and None that nobody knows. `gate` is what a Pi try's gate counted.
    `known` is what Harbor counted before the stop: no total, but the least that it was."""
    least = {name + "_at_least": known[name] for name in ("turns", "input_tokens", "output_tokens") if known.get(name)}
    return {**least, "task": task, "trial": trial, "status": "ungraded", "passed": None, "interrupted": True, "ending": "interrupted:%s" % (reason or "unknown"),
            "agent_seconds": None if seconds is None else round(max(0.0, seconds), 1), "setup_seconds": 0.0, "test_seconds": 0.0, "server_output_tokens": tokens,
            "input_tokens": None, "output_tokens": None, "turns": None, "unreadable_replies": None, "agent_started": started, **({"gate": gate} if gate else {})}


def tries(row: Mapping[str, Any], set_aside: List[Mapping[str, Any]]) -> int:
    return sum(not old.get("interrupted") and (old["task"], old["trial"]) == (row["task"], row["trial"]) for old in set_aside)


def _reply_seen(row: Mapping[str, Any]) -> bool:
    """Whether anything shows a reply in this try, also one that broke off, or the model had all its time."""
    gate, own = row.get("gate") or {}, row.get("turns") or 0
    # Terminus 2 counts a turn before it asks, so a second one needs a reply. Pi's session counts replies. A log that shows
    # none beside them has a gap, or one of the two is wrong: that is no proof that the model never answered.
    counted = own >= (1 if "failed_replies" in row else 2) or bool(row.get("input_tokens") or row.get("output_tokens"))
    # A turn that Terminus 2 counted is no request. Only the server's log shows that it hung before it asked.
    never_asked = row.get("never_asked") and (not own or row.get("requests_begun") == 0)
    # No turn at all beside a request in the log: one of the two is wrong here too.
    counted = counted or bool(row.get("turns") == 0 and row.get("replies_without_an_end") and "failed_replies" not in row)
    unknown = gate.get("any_reply_passed_on", False) is None and row.get("agent_started") is not False  # its last request may be missing
    return bool(counted or row.get("server_output_tokens") or (row.get("agent_out_of_time") and not never_asked) or row.get("interrupted") or gate.get("replies_begun") or unknown)


def never_answered(row: Mapping[str, Any]) -> bool:
    """Whether the model gave this try no reply: Harbor never started the agent, or the server's own log has none. The
    log leaves out a reply that broke off. For Pi the gate shows that one. For Terminus 2 nothing does."""
    return not _reply_seen(row) and (row.get("agent_started") is False or row.get("server_output_tokens") == 0)


def may_run_again(row: Mapping[str, Any], set_aside: List[Mapping[str, Any]]) -> bool:
    """Whether a trial without a grade gets its one more try: only if the model never answered in it.

    A model that answered had its chance, whatever then took the grade: its deadline, an install of its own that
    blocked the tests, a network that failed under them, or tests out of time. A second answer would replace the first,
    and could pass where that had failed. Harbor's own error table does not retry a lost test result either.

    An attached server has no log here. Then an error and the agent's own record have to show it: no token, and no
    second turn. That is weaker, because Terminus 2 does not count a reply that was cut at the length limit.
    """
    silent = never_answered(row) or (not _reply_seen(row) and (row["ending"].startswith("error") or row["ending"] == AFTER_ITS_WORK) and row.get("output_tokens") == 0 and (row.get("turns") or 0) <= 1)
    return row["status"] != "graded" and row["ending"] != NO_PASS_SHOWN and silent and tries(row, set_aside) + 1 < MAX_TRIES


def _agent_worked(outcome: Mapping[str, Any]) -> bool:
    """Whether Harbor's own result shows the agent in the task's container: a grade, a turn, a time of execution,
    tokens asked or answered, or a finished setup (the environment was started and the agent installed in it, which
    needs the task's network). A task whose environment never came up shows none of these."""
    return bool(outcome["status"] == "graded" or outcome.get("turns") or outcome.get("agent_seconds") is not None
                or outcome.get("setup_seconds") is not None or outcome.get("input_tokens") or outcome.get("output_tokens"))


def _another_sampler(panel: Mapping[str, Any], log: Path, start: int) -> Dict[str, str]:
    """A mark for a try without a counted grade if the server's log shows another sampler in it. The run then cannot say
    that every reply had the one it asked for."""
    evidence = lane._server_evidence(log, start)
    looks = evidence["samplers"] or evidence["lengths"] and _own_answer(log_requests(log, start))  # else only the late end of the try before
    problem = lane.evidence_problem(panel, evidence, []) if looks else None
    return {"another_sampler": problem} if problem in agent_protocol.ANOTHER_SAMPLER else {}


def _asked_after_all(row: Dict[str, Any], requests: Optional[Mapping[str, int]]) -> None:
    """A try was judged before its part of the log could be read. If that shows a request, the model was asked."""
    if requests and requests["begun"]:
        row.pop("never_asked", None)
        row.pop("requests_begun", None)


def _own_answer(requests: Optional[Mapping[str, int]]) -> bool:
    """Whether what the server logged in a try can be an answer to it. Not if the log shows that no request began in it:
    then it is the late end of a request from the try before."""
    return not requests or bool(requests["begun"])


def _broken_off(requests: Optional[Mapping[str, int]]) -> Dict[str, int]:
    """How many replies of a try the server's log shows as begun and never as finished, if there is any."""
    lost = requests["begun"] - requests["finished"] if requests else 0
    return {"replies_without_an_end": lost} if lost else {}


def _longest_reply(request: Mapping[str, Any], gate: Optional[Mapping[str, Any]]) -> int:
    """The most tokens that one reply without a count can have had. The gate passes on a request that names a larger limit
    than the run's, and any program in the task's container can send one. No reply is longer than the context."""
    limit, named = request["limits"]["output_tokens_per_reply"], gate["largest_reply_limit_sent"] if gate else 0
    context = request["server"].get("context_tokens") or limit
    return context if named is None else max(limit, min(named, context))


def _evidence_problem(panel: Mapping[str, Any], evidence: Mapping[str, Any], row: Mapping[str, Any]) -> Optional[str]:
    """The server's own log must show the requested sampler and at least the tokens the agent reports."""
    if row["server_output_tokens"] is None:
        return "server_log_could_not_be_read"
    if row["server_output_tokens"] < (row["output_tokens"] or 0):
        return "server_log_does_not_account_for_every_reply"
    # A task can run out of time before its first reply ends. The server names the sampler as the reply begins.
    return lane.evidence_problem(panel, evidence, []) if evidence["lengths"] or evidence["samplers"] else None


# The benchmark's own solutions ----------------------------------------------------------------

ORACLE_VERSION = "infergrade.agent_task_oracle.experimental_v1"


def oracle_job(task: Mapping[str, Any], dataset: Path, guard: Path, jobs: Path) -> Dict[str, Any]:
    """The job of a real run with Harbor's `oracle` in the agent's place: it carries out the task's own solution. The
    same guard, the same pinned files and images, the task's own time limits, and no model."""
    return {"job_name": "job", "jobs_dir": str(jobs), "n_concurrent_trials": 1, "n_samples": 1, "quiet": True, "retry": {"max_retries": 0}, "agents": [{"name": "oracle"}],
            "environment": {"type": "docker", "delete": True, "extra_docker_compose": [str(guard)]}, "tasks": [{"path": str(dataset / task["name"])}]}


def read_oracle(jobs: Path, task: Mapping[str, Any]) -> Dict[str, Any]:
    """What one run of a task's own solution left, held against what a model's run needs for a pass here: the pinned
    files, tests in the container the pins name, a reward of exactly 1 and a test listing that bears it out."""
    row: Dict[str, Any] = {"task": task["name"], "passed": False, "harbor_wrote": None, "pinned_files": None, "tests_ran_where_pinned": None, "listing_shows_the_pass": None,
                           "test_counts": None, "error": None, "seconds": None}
    try:
        runs = [jobs / "job" / name for name, info in sorted(_entries(jobs / "job").items()) if _is_folder(info)]
        ended = [run for run in runs if "result.json" in _entries(run)]
        if len(ended) != 1:
            return {**row, "error": "no_result" if not ended else "more_than_one_result"}
        run, files = ended[0], _entries(ended[0])
        result, lock = _read_json(run / "result.json", files["result.json"]), _read_json(run / "lock.json", files["lock.json"])
        _shaped(result, lock)
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        listing = _test_listing(run, files, frozenset()) if rewards else None
        counts = _test_counts(listing)
        row.update(harbor_wrote=rewards.get("reward") if set(rewards) == {"reward"} else None, pinned_files=lock["task"]["digest"] == task["digest"],
                   tests_ran_where_pinned=(lock.get("verifier") or {}).get("environment_mode") == task.get("verifier_mode", _HARBOR_VERIFIER["environment_mode"]),
                   test_counts=counts, listing_shows_the_pass=bool(counts) and shows_a_pass(counts, _test_rows(listing)),
                   error=(result.get("exception_info") or {}).get("exception_type"), seconds=_total(_seconds(result.get("agent_execution")), _seconds(result.get("verifier"))))
        row["passed"] = bool(row["harbor_wrote"] == 1 and row["pinned_files"] and row["tests_ran_where_pinned"] and row["listing_shows_the_pass"] and row["error"] is None)
    except Exception as error:  # noqa: BLE001 - whatever cannot be read is no pass
        row["error"] = row["error"] or "unreadable:%s" % type(error).__name__
    return row


def oracle(benchmark: str, tasks: str, output: Path, cache: Path, times: int = 1, say: Callable[[str], None] = lambda line: None) -> Dict[str, Any]:
    """Run the pinned tasks' own solutions, one at a time, behind the same guard as a model's run. Nothing here is a
    result of a model. It shows which tasks can pass on this machine, and whether this lane reads their pass."""
    if not 1 <= times <= 5:
        raise lane.HarnessError("--times must be between 1 and 5")
    pins = load_tasks(benchmark)
    chosen = chosen_tasks(pins, tasks)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(output.iterdir()):
        raise lane.HarnessError("choose an empty output folder")
    output = output.resolve()
    spec = lane.harness_pins(lane.load_pins(), "harbor")
    home = lane.harness_home(spec, cache)
    lane.verify_prepared(home, spec)
    dataset, guard, offered, run_id = fetch_tasks(home, pins["source"], chosen), lane._resources() / "agent_tasks/network-guard.yaml", check_docker(chosen), uuid.uuid4().hex
    (output / "home").mkdir(mode=0o700)
    env, rows = environment(home, output / "home", run_id), []
    for task in chosen:
        for time_ in range(times):
            say("%s (%d of %d)" % (task["name"], len(rows) + 1, len(chosen) * times))
            jobs, kept = output / ("%s-%d" % (task["name"], time_)), []
            jobs.mkdir(mode=0o700)
            write_json_atomic(str(jobs / "job.json"), oracle_job(task, dataset, guard, jobs))
            try:
                pull(task, 1800, kept.append)
                with open(jobs / "harbor.log", "wb") as log:
                    # The solution has the task's own time, and so have the tests. Half an hour more covers the start and the end.
                    subprocess.run([str(home / "venv/bin/harbor"), "run", "-c", str(jobs / "job.json"), "--yes"], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=str(jobs), timeout=task["agent_seconds"] + task["verifier_seconds"] + 1800)
                row = read_oracle(jobs, task)
            except (OSError, lane.HarnessError, subprocess.SubprocessError) as error:
                row = {**read_oracle(jobs, task), "passed": False, "error": "not_run:%s" % type(error).__name__}
            finally:
                clean_up(run_id)
                clean_up_tests(jobs)
                put_back(kept[0] if kept else None)
            rows.append({**row, "time": time_})
            say("   %s" % ("passed" if row["passed"] else "not passed: %s" % json.dumps({key: row[key] for key in ("harbor_wrote", "pinned_files", "tests_ran_where_pinned", "listing_shows_the_pass", "error")})))
    report = {"report_version": ORACLE_VERSION, "benchmark": pins["benchmark"], "tasks_sha256": lane._digest(pins), "docker": offered, "machine": this_machine(), "runs": len(rows),
              "passed": sum(row["passed"] for row in rows), "all_passed": all(row["passed"] for row in rows), "not_passed": sorted({row["task"] for row in rows if not row["passed"]}), "rows": rows}
    write_json_atomic(str(output / "report.json"), report)
    return report


# Command line ---------------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="agent_action", required=True)
    ready = actions.add_parser("prepare", help="Install the pinned Harbor and fetch the pinned tasks. Uses the network.")
    ready.add_argument("--python", help="Python 3.12 or 3.13 to build the environment with.")
    ready.add_argument("--benchmark", choices=BENCHMARKS, default=BENCHMARKS[0], help="Whose tasks to fetch. Terminal-Bench 4.1 is a download of 460 MB.")
    solved = actions.add_parser("oracle", help="Run the benchmark's own solutions, without a model, to see that its tasks work on this machine. Needs Docker on Linux x86_64.")
    solved.add_argument("--benchmark", choices=BENCHMARKS, default=BENCHMARKS[0])
    solved.add_argument("--tasks", required=True, help="A sample, all, or one task's name.")
    solved.add_argument("--output", required=True, help="An empty folder.")
    solved.add_argument("--times", type=int, default=1, help="How often to run each task. Upstream suggests 5.")
    execute = actions.add_parser("run", help="Run one request. Needs Docker on Linux x86_64.")
    execute.add_argument("--request-file", required=True)
    execute.add_argument("--output", required=True)
    execute.add_argument("--resume", action="store_true", help="Continue an interrupted run with identical settings.")
    execute.add_argument("--rehearsal", action="store_true", help="Try the whole path. The run never gets a score.")


def command(args: argparse.Namespace) -> int:
    cache = lane.default_cache()
    say = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731
    try:
        if args.agent_action == "oracle":
            report = oracle(args.benchmark, args.tasks, Path(args.output), cache, args.times, say)
            print(json.dumps({key: report[key] for key in ("benchmark", "all_passed", "passed", "runs")}, indent=2, sort_keys=True))
            return 0 if report["all_passed"] else 1
        if args.agent_action == "prepare":
            home = lane.prepare(cache, args.python, "harbor")
            pins = load_tasks(args.benchmark)
            fetch_tasks(home, pins["source"], pins["tasks"])
            try:  # the network guard's image, so that no run has to fetch it
                docker("pull", "-q", "--platform", "linux/amd64", guard_image(), timeout=600)
                guard = "pulled"
            except (OSError, lane.HarnessError, subprocess.SubprocessError):
                guard = "not pulled: Docker is not available"
            print(json.dumps({"prepared": ["harbor"], "benchmark": pins["benchmark"], "tasks": len(pins["tasks"]), "guard_image": guard}))
            return 0
        report = run(json.loads(Path(args.request_file).read_text(encoding="utf-8")), Path(args.output), cache, args.resume, say, args.rehearsal)
    except (lane.HarnessError, RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    print(json.dumps({key: report[key] for key in ("state", "stopped_by", "evidence_tier", "summary")}, indent=2, sort_keys=True))
    return lane.EXIT_CODES[report["state"]]
