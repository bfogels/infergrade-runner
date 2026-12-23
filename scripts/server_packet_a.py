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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
from infergrade import endpoint_performance as perf  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade.atomic_json import write_json_atomic  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402

# Keep the original source API while the package owns all offline verdicts.
from infergrade.packet_a_verifier import (  # noqa: E402,F401
    card_readings, provenance, compare, evidence,
    PACKET_VERSION, RUNTIMES, MODEL, LIMITS, SHARED_FIELDS, PANEL_FIELDS, SPEED_FIELDS,
    HARDWARE_FIELDS, REHEARSAL, STAGES, ACTIVE, CAPS, HEARTBEAT, CLOCK_ROUNDING, PacketError,
    _asset_bytes, server_request, check_load, panel_limits, _asked_server, _server_problem, _same,
    _positive, _valid_speed_measurements, _gpu_problem, _hardware_problem, _cards_problem,
    PACKET_A_PREVIEW, _PREVIEW_SPEED, _PREVIEW_LANE, _speed_problem, _panel_problem,
    _panel_time_problem, _attempt_server_problem, regrade_problem, stage_problem, _panel_times,
    _prior_panel_time, _time_problem, _check_stage_files, _libraries, _summary, ARCHIVED,
    read_archive, verify, _verdict,
)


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
