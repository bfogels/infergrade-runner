"""Offline check of a Packet A archive, which `public-benchmark plan --packet-a` binds a frozen plan to.

Packet A was one bounded run on a two-GPU Linux machine. Its script, `scripts/server_packet_a.py`, is no longer in this
repository. To repeat the run behind `PACKET_A_PREVIEW`, check out that commit: it is tagged preview-4090-20261222.1.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import tarfile
from typing import Any, Callable, Dict, List, Mapping, Optional
import zlib

from . import card_readings
from . import endpoint_performance as perf
from . import measurement_provenance as provenance
from . import public_harness as lane
from . import public_harness_compare as compare
from . import public_harness_evidence as evidence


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


def _asset_bytes(count: Any) -> int:
    if type(count) is not int or not 0 <= count <= LIMITS["download_bytes"]:
        raise PacketError("invalid asset download counter")
    return count


def server_request(found: Mapping[str, str], accelerator: str, context: int) -> Dict[str, Any]:
    return {"mode": "managed", "binary": found["server"], "binary_sha256": found["server_sha256"], "context_tokens": context,
            "gpu_layers": 99 if accelerator == "cuda" else 0}


def check_load(accelerator: str, name: str) -> Dict[str, Any]:
    """What each timed stage asks for, in one place for running and verifying."""
    if name != "speed":
        return {"levels": [1], "requests": 4, "tokens": 48, "wall": LIMITS["check_wall_seconds"]}
    requests, tokens = (30, 128) if accelerator == "cuda" else (REHEARSAL["requests"], REHEARSAL["tokens"])
    return {"levels": [1, 4], "requests": requests, "tokens": tokens, "wall": LIMITS["speed_wall_seconds"]}


def panel_limits(accelerator: str) -> Dict[str, int]:
    return {"output_tokens_per_item": 2048 if accelerator == "cuda" else REHEARSAL["panel_tokens"],
            "total_output_tokens": LIMITS["panel_output_tokens"], "wall_seconds": LIMITS["panel_wall_seconds"], "request_timeout_seconds": 300}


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


ARCHIVED = ["packet.json"] + ["%s/report.json" % stage for stage in ACTIVE] + ["panel/rescore.json", "panel/run.json"]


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
