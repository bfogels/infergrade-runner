#!/usr/bin/env python3
"""Private, sequential IFBench pilot. See docs/ifbench_pilot.md for limits and trust boundaries."""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import http.client
import http.server
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/runner-core/src")]
import server_packet_a as packet
import server_packet_b as pins
from infergrade import card_readings, public_harness as lane
from infergrade.atomic_json import write_json_atomic
from infergrade.process_locks import file_lock

PREVIEW = "36c9adb809bf2ddc47c5ce84fdbf1563986ebe27"
MANIFEST_SHA = "229688a7819d1d10d64ae5e40a070cf88e340943ae12ad1120f936e4152972ae"
DATA = "ifbench/data/IFBench_test.jsonl"
DATA_SHA = "a2bf7b8e7ed11d39c65b4ec781da8b99663ed0121f97033d70fcecb61f8a9d85"
ORDER = (("small", 1), ("strong", 1), ("small", 2))
COUNT, CONTEXT, REPLY = 300, 49152, 32768
TRIES, WALL, PER_CALL, STALL = 3, 14400, 1200, 1500
DISK = 4 * 1024**3
METRICS = lane.METRICS["ifbench"]
digest = lane._digest
sha = lane._sha256_file


class Refused(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Refused(message)


def same(a, b, message):
    require(digest(a) == digest(b), message)


def natural(n):
    return type(n) is int and n >= 0


def save(path, value):
    write_json_atomic(str(path), value, durable=True)


def read(path):
    return json.loads(path.read_bytes())


def dataset(home):
    """Only the integrated raw-file pin determines membership and order."""
    short = lane.load_panel("ifbench-30-v1")
    pin = lane.load_pins()["scorers"]["ifbench"]["files"][DATA]
    raw = (home / "scorers/ifbench" / DATA).read_bytes()
    require(len(raw) == pin["size_bytes"] and hashlib.sha256(raw).hexdigest() == pin["sha256"] == DATA_SHA,
            "IFBench file differs from integrated pin")
    rows = [json.loads(line) for line in raw.split(b"\n") if line.strip()]
    keys = [row["key"] for row in rows]
    require(len(rows) == len(set(keys)) == len({r["prompt"] for r in rows}) == COUNT
            and all(isinstance(k, str) and k for k in keys), "incomplete or ambiguous panel")
    # Cross-check the integrated subset and its canonical row digest as well.
    lane.panel_rows(short, raw)
    panel = dict(short, panel_id="ifbench-all-pilot-v1", item_ids=keys,
                 selection_rule="all rows in pinned file order",
                 rows_sha256=hashlib.sha256("".join(map(lane._canonical_row, rows)).encode()).hexdigest())
    same(lane.read_rows(home, panel), rows, "dataset changed")
    return panel, rows


def prerequisite(archive):
    files = packet.read_archive(archive)
    verdict = packet._verdict(files, PREVIEW)
    require(verdict["consistent_with_two_gpu_cuda"] is True, "separate CUDA Packet A required")
    summary = packet._summary(files["packet.json"])
    server = summary["stages"]["assets"]["result"]["server_sha256"]
    libs = packet._libraries(summary)
    require(all(re.fullmatch("[0-9a-f]{64}", v or "") for v in (server, libs)), "missing runtime pins")
    return {"archive": sha(archive), "commit": PREVIEW, "binary": server, "libraries": libs}


def request(index, runtime, binary, models):
    name, seed = ORDER[index]
    model = pins.MODELS[name]
    return lane.validate_request({
        "request_version": lane.REQUEST_VERSION, "protocol": "reference_v1", "seed": seed,
        "panel": "ifbench-all-pilot-v1", "sampler": copy.deepcopy(pins.SETUPS[name]["sampler"]),
        "model": {"label": model["label"], "path": str(models / model["file"]), "sha256": model["sha256"]},
        "server": packet.server_request({"server": str(binary), "server_sha256": runtime["binary"]}, "cuda", CONTEXT),
        "limits": {"wall_seconds": WALL, "request_timeout_seconds": PER_CALL,
                   "output_tokens_per_item": REPLY, "total_output_tokens": COUNT * REPLY}})


def policy():
    return {"scope": "pilot_only", "confirmation": "none", "publishable": False,
            "protocol": "reference_v1", "thinking_requested": "on", "items_per_cell": COUNT,
            "context_tokens": CONTEXT, "reply_tokens": REPLY, "max_calls_per_cell": COUNT,
            "max_input_per_cell": COUNT * (CONTEXT - REPLY), "max_output_per_cell": COUNT * REPLY,
            "seconds_per_call": PER_CALL, "stall_seconds": STALL, "seconds_per_cell": WALL,
            "attempts_per_cell": TRIES, "max_gpu_hours": sum(
                len(pins.SETUPS[name]["gpus"].split(",")) * WALL / 3600 for name, _ in ORDER),
            "max_generation_wall_seconds": len(ORDER) * WALL, "grade_subprocess_seconds": 900, "disk_stop_bytes": DISK,
            "cells": [copy.deepcopy({"model": pins.MODELS[k], "seed": seed, **pins.SETUPS[k]}) for k, seed in ORDER]}


def validate_attempts(records, receipts, index, plan_digest):
    """Reconcile every checkpoint with the independently retained attempt and its predecessor."""
    require(0 < len(records) == len(receipts) <= TRIES, "missing or extra attempts")
    elapsed = calls = 0
    previous = None
    for number, (entry, receipt) in enumerate(zip(records, receipts), 1):
        same(entry, receipt, "checkpoint contradicts attempt")
        same(entry["reservation"], {"plan": plan_digest, "cell": index, "number": number,
                                    "previous": previous, "carried": calls, "spent": elapsed},
             "stale or reordered attempt")
        require(entry["outcome"] in ("interrupted", "failed", "finished", "deadline", "asset_check_failed",
                                     "server_check_failed", "harness_failed")
                and (entry["outcome"] != "finished" or number == len(records)), "invalid continuation")
        logged = entry["logged"]
        count = logged["generations"]
        require(natural(count) and natural(entry["calls"]) and entry["calls"] == count
                and entry.get("asked") is (count > 0), "WD-332 inconsistent asked flag or generations")
        require(natural(logged["output_tokens"]) and count <= logged["output_tokens"] <= count * REPLY,
                "invalid generation total")
        require(natural(entry["seconds"]) and entry["seconds"] > 0, "unknown elapsed time")
        elapsed += entry["seconds"]
        calls += count
        require(elapsed <= WALL and calls <= COUNT, "cumulative budget exceeded")
        previous = digest(entry)
    return elapsed, calls


def check_cuda(index, proof, data):
    """Require a distinct managed process and one load per attempt, including carried answers."""
    setup = pins.SETUPS[ORDER[index][0]]
    require(set(proof) == {"pid", "added_mb", "server", "mode"} and proof["mode"] == "managed"
            and natural(proof["pid"]) and proof["pid"] > 0, "not a managed CUDA process")
    seen = proof["server"]
    require(set(seen) == {"build", "served_model_sha256", "context_tokens_per_slot", "slots",
                          "chat_template_sha256", "gpu_layers_offloaded", "gpu_layers_total", "thinking_switch",
                          "prompt_without_switch"}, "unexpected or missing server evidence")
    require((seen["thinking_switch"] is None or type(seen["thinking_switch"]) is bool)
            and seen["prompt_without_switch"] in (*lane.PROMPT_WITHOUT_SWITCH, None), "invalid template observation")
    require(not packet._server_problem(seen, "cuda", CONTEXT, 1)
            and all(re.fullmatch("[0-9a-f]{64}", seen[k] or "")
                    for k in ("served_model_sha256", "chat_template_sha256")), "server mismatch")
    counts = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", data)
    layers = str(seen["gpu_layers_total"])
    require(counts == [(layers, layers)], "missing or mixed GPU offload")
    pairs = re.findall(r"(CUDA\d+)(?:_Mapped)? model buffer size =\s+([\d.]+) MiB", data)
    devices = {k: float(v) for k, v in pairs}
    added = proof["added_mb"]
    indices = setup["gpus"].split(",")
    require(len(pairs) == len(devices) == len(indices) and set(added) == set(indices)
            and all(natural(v) for v in added.values())
            and not pins._start_problem(setup, indices, devices, added), "missing CUDA weight or PID evidence")


def check_body(body, req, row):
    config = lane.generation_config(req)
    wanted = {"messages": [{"role": "user", "content": row["prompt"]}],
              "model": req["model"]["label"], "seed": config["seed"], "max_tokens": REPLY,
              "temperature": config["temperature"], **config["extra_body"]}
    # OpenAI clients can serialize e.g. 1.0 as 1. No extra generation or formatting switches.
    sent = dict(body)
    require(sent.pop("stream", False) is False and type(sent.get("n", 1)) is int and sent.pop("n", 1) == 1, "unexpected stream or samples")
    require(set(sent) == set(wanted) and sent == wanted and all(
        not isinstance(sent[k], bool) for k in sent if type(wanted[k]) in (int, float)),
        "wire prompt, model, sampler or limits changed")
    require(sent["chat_template_kwargs"]["enable_thinking"] is True and type(sent["seed"]) is int,
            "wrong thinking mode or seed")


def response(raw):
    choice, = raw["choices"]
    usage = raw["usage"]
    n, m = usage["prompt_tokens"], usage["completion_tokens"]
    require(natural(n) and 0 < n <= CONTEXT - REPLY and natural(m) and 0 < m <= REPLY
            and choice["finish_reason"] in ("length", "stop"), "context, reply or ending mismatch")
    msg = choice["message"]
    return (msg["content"] or "", msg.get("reasoning_content") or "", n, m,
            "max_tokens" if choice["finish_reason"] == "length" else "stop")


def native(folder, req, panel, rows, replies, complete):
    """EvalScope indices must be an ordered prefix, and bind to the actual HTTP exchanges."""
    work, label = folder / "harness", req["model"]["label"]
    for kind in ("predictions", "reviews"):
        paths = lane._native_files(work, kind, label, "ifbench")
        require(len(paths) <= 1, "extra native log")
        entries = [json.loads(b) for path in paths for b in path.read_bytes().split(b"\n") if b.strip()]
        require(len(entries) <= len(replies) and (len(entries) == len(replies)
                or (kind == "reviews" and not complete)), "missing or extra native records")
        for i, entry in enumerate(entries):
            require(natural(entry["index"]) and entry["index"] == i, "native order changed")
            meta = entry["metadata"] if kind == "predictions" else entry["sample_score"]["sample_metadata"]
            for field in ("instruction_id_list", "kwargs"):
                if field in rows[i]:
                    same(meta.get(field), rows[i][field], "answer key changed")
            if kind == "predictions":
                same(lane._reply(entry), replies[i][:2], "native answer changed")
    items = lane.ingest(work, label, panel, rows, REPLY)
    for item, reply in zip(items, replies):
        same([item["input_tokens"], item["output_tokens"], item["finish_reason"]], reply[2:], "usage changed")
        require(item["model_reply"] and type(item["seconds"]) in (int, float)
                and 0 <= item["seconds"] <= PER_CALL, "failed reply")
    require(all(item["status"] == "missing" for item in items[len(replies):]), "extra replies")
    if complete:
        require(len(replies) == COUNT and all(item["status"] == "graded" for item in items),
                "incomplete panel cannot score")
    return items


def tree(folder):
    paths = list(folder.rglob("*"))
    require(not any(p.is_symlink() for p in paths), "linked evidence")
    return {str(p.relative_to(folder)): sha(p) for p in paths if p.is_file()}


def audit_attempt(folder, entry, index, req, panel, rows, replies):
    require(set(entry) == {"reservation", "calls", "proof", "outcome", "asked", "logged", "files", "seconds"},
            "unrecognized attempt fields")
    same(tree(folder), entry["files"], "attempt files changed")
    same(read(folder / "start.json"), entry["reservation"], "reservation differs")
    calls = entry["calls"]
    require(sorted(p.name for p in (folder / "wire").iterdir()) ==
            ["%03d.json" % i for i in range(len(replies), len(replies) + calls)], "wire history mismatch")
    log = folder / "server.log"
    evidence = lane._server_evidence(log)
    same(lane._without_lengths(evidence), entry["logged"], "server counters changed")
    proof = entry["proof"]
    if proof is None:
        require(not calls and entry["outcome"] != "finished" and not (folder / "harness").exists(),
                "attempt missing managed server")
        return None
    require(log.is_file(), "server log missing")
    data = log.read_text(errors="replace")
    check_cuda(index, proof, data)
    require(data.count("sampler params:") == data.count("sampler chain:") == calls
            and not re.search(r"truncated\s*=\s*1\b", data), "hidden retry or truncation")
    if calls:
        require(not lane.evidence_problem(req, evidence, []), "server sampler mismatch")
    for size in evidence["lengths"]:
        i = len(replies)
        exchange = read(folder / "wire" / ("%03d.json" % i))
        require(natural(exchange["template_tokens"]) and 0 < exchange["template_tokens"] <= CONTEXT - REPLY,
                "insufficient prompt headroom")
        check_body(exchange["body"], req, rows[i])
        result = response(exchange["reply"])
        require(size == result[3], "server token count differs from reply")
        replies.append(result)
    require((folder / "dataset/default_train.jsonl").read_bytes() ==
            "".join(map(lane._canonical_row, rows)).encode(), "local answer file changed")
    items = native(folder, req, panel, rows, replies, entry["outcome"] == "finished")
    start = entry["reservation"]["carried"]
    require(math.fsum(item["seconds"] for item in items[start:len(replies)]) <= entry["seconds"] + 0.1,
            "serial reply time exceeds charged attempt")
    return items


def audit(cell, index, plan_digest, req, panel, rows, runtime):
    """Read only. Verify on every continuation, before scoring and on export."""
    require(req["server"]["mode"] == "managed" and req["server"]["gpu_layers"] == 99,
            "managed CUDA only")
    same(request(index, runtime, Path(req["server"]["binary"]), Path(req["model"]["path"]).parent),
         req, "setup substitution")
    state = read(cell / "checkpoint.json")
    require(set(state) == {"complete", "attempts"}, "unfinished checkpoint")
    entries = state["attempts"]
    require(entries and set(p.name for p in cell.iterdir()) ==
            {"checkpoint.json", *("try%d" % i for i in range(1, len(entries) + 1))},
            "missing or orphan attempt")
    folders = [cell / ("try%d" % i) for i in range(1, len(entries) + 1)]
    elapsed, calls = validate_attempts(entries, [read(f / "receipt.json") for f in folders], index, plan_digest)
    replies, server, items, work = [], None, None, None
    for folder, entry in zip(folders, entries):
        require(set(p.name for p in folder.iterdir()) == {"receipt.json", "private"}, "unknown attempt files")
        private = folder / "private"
        new = audit_attempt(private, entry, index, req, panel, rows, replies)
        if new is not None:
            seen = entry["proof"]["server"]
            if server is not None:
                same(seen, server, "server changed on resume")
            if items is not None:
                for i in range(entry["reservation"]["carried"]):
                    same({k: v for k, v in items[i].items() if k not in ("status", "scores")},
                         {k: v for k, v in new[i].items() if k not in ("status", "scores")},
                         "carried answer changed")
            server, items, work = seen, new, private
    require(len(replies) == calls, "call count differs")
    done = entries[-1]["outcome"] == "finished"
    require(state["complete"] is done, "phantom completion")
    return entries, elapsed, replies, server, items, work, done


def regrade(home, folder, req, panel, items):
    """Use only the prepared pinned source for both independent grading passes."""
    label = req["model"]["label"]
    with tempfile.TemporaryDirectory(prefix="ifbench-regrade-") as temp:
        scratch = Path(temp)
        again = lane._regrade_evalscope(home, folder, scratch, panel, label,
                                        dict(req, generation=lane.generation_config(req)))
        authors = lane._authors_grades(home, folder, scratch, panel, label)
    require(len(items) == len(again) == COUNT, "incomplete regrade")
    for metric in METRICS:
        grades = [item["scores"][metric] for item in items]
        require(grades == [a[metric] for a in again] == authors[metric], "regrade disagreement")


def result(index, entries, elapsed, replies, server, items, done):
    """Allowlist only. Never echo exceptions, machine strings, raw requests, paths or free text."""
    out = {"cell": index, "attempts": len(entries), "seconds_charged": elapsed, "answered": len(replies),
           "input_tokens": sum(r[2] for r in replies), "output_tokens": sum(r[3] for r in replies),
           "unfinished": COUNT - len(replies), "outcomes": [a["outcome"] for a in entries],
           "state": "complete" if done else "incomplete", "attempts_sha256": digest(entries)}
    out["gpu_seconds_charged"] = elapsed * len(pins.SETUPS[ORDER[index][0]]["gpus"].split(","))
    if done:
        summary = lane.summarize(items, METRICS)
        setup = pins.SETUPS[ORDER[index][0]]
        out.update(thinking_observed=lane.reasoning_verdict(server, summary), summary=summary,
                   template_switch_observed=server["thinking_switch"],
                   logged_sampler=lane.sampler({"protocol": "reference_v1", "sampler": setup["sampler"]}),
                   server_context=server["context_tokens_per_slot"], slots=server["slots"],
                   regrade="both_identical", evidence="consistent_with_managed_cuda_unsigned",
                   items=[{k: item[k] for k in ("item_id", "input_tokens", "output_tokens", "finish_reason",
                                               "hit_token_cap", "seconds", "scores")} for item in items])
    return out


class Deadline(BaseException):
    """Escape even a slow drip of bytes, or a library catching socket errors."""


@contextlib.contextmanager
def until(deadline):
    def expired(*_):
        raise Deadline()

    old = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def room(root):
    require(shutil.disk_usage(root).free > DISK, "insufficient free space")
    require(sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) < DISK, "output disk stop")


def owner(process, binary, port):
    """The Linux listener must belong to the pinned executable under Runner's leash."""
    require(process.poll() is None, "server exited")
    parent = Path("/proc") / str(process.pid)
    child, = (parent / "task" / str(process.pid) / "children").read_text().split()
    proc = Path("/proc") / child
    require((proc / "exe").samefile(binary), "unmanaged executable")
    sockets = set()
    for p in (proc / "fd").iterdir():
        # Transient health-check connections can close while the directory is read.
        with contextlib.suppress(FileNotFoundError):
            sockets.add(os.readlink(p))
    address = "0100007F:%04X" % port
    inodes = [fields[9] for line in (proc / "net/tcp").read_text().splitlines()[1:]
              if (fields := line.split())[1] == address and fields[3] == "0A"]
    require(len(inodes) == 1 and "socket:[%s]" % inodes[0] in sockets, "unmanaged listener")
    return int(child)


def cards(setup):
    listing = packet.command_output("nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits")
    found = {}
    for line in listing.splitlines():
        k, uuid, free = [s.strip() for s in line.split(",")]
        if k in setup["gpus"].split(","):
            require(int(free) >= setup["free_mb"] and uuid.startswith("GPU-"), "GPU unavailable")
            found[k] = uuid
    return {k: found[k] for k in setup["gpus"].split(",")}


def gpu_memory(visible, pid):
    records = card_readings.read_programs(packet.command_output(*card_readings.PROGRAMS))
    require(records, "GPU process list unavailable")
    memory = {}
    for index, gpu in visible.items():
        value, = [used for uuid, process, used in records if uuid == gpu and process == str(pid)]
        memory[index] = value
    return memory


class Relay(http.server.BaseHTTPRequestHandler):
    """One synchronous request at a time. Preserve the exact JSON bytes in both directions."""
    def log_message(self, *_):
        pass

    def do_POST(self):
        require(self.path == "/v1/chat/completions" and "Transfer-Encoding" not in self.headers, "wrong endpoint")
        n = int(self.headers["Content-Length"])
        require(0 < n <= 1024**2, "invalid request size")
        data = self.server.forward(self.rfile.read(n))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Gate(http.server.HTTPServer):
    def handle_error(self, *_):
        raise Refused("request refused")


class StopBeforeGeneration(BaseException):
    """Leave the synchronous HTTP handler without treating cancellation as a relay error."""


def forward(raw, req, rows, i, port, folder, stop=None):
    if stop is not None and stop.reason:
        raise StopBeforeGeneration()
    require(i < COUNT, "generation ceiling")
    body = json.loads(raw)
    check_body(body, req, rows[i])
    path = folder / "wire" / ("%03d.json" % i)
    require(not path.exists(), "duplicate generation")
    base = "http://127.0.0.1:%d" % port
    rendered = lane._http_json(base + "/apply-template", {"messages": body["messages"],
                                                         "chat_template_kwargs": body["chat_template_kwargs"]})
    tokens = lane._http_json(base + "/tokenize", {"content": rendered["prompt"], "add_special": True,
                                                  "parse_special": True})["tokens"]
    require(isinstance(tokens, list) and 0 < len(tokens) <= CONTEXT - REPLY, "insufficient reply headroom")
    # A stop can arrive while reading the request or waiting for template/token probes.
    # Once reserved, finish the exchange so resume never replaces an ambiguous draw.
    if stop is not None and stop.reason:
        raise StopBeforeGeneration()
    # Persist before forwarding. A missing reply is ambiguous spend and blocks continuation.
    save(path, {"body": body})
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=PER_CALL)) as client:
        client.request("POST", "/v1/chat/completions", raw, {"Content-Type": "application/json"})
        answer = client.getresponse()
        require(answer.status == 200, "server failed")
        data = answer.read(4 * 1024**2 + 1)
        require(len(data) <= 4 * 1024**2, "oversize reply")
    reply = json.loads(data)
    response(reply)
    save(path, {"body": body, "reply": reply, "template_tokens": len(tokens)})
    return data


def run_harness(home, folder, req, panel, rows, server, port, stop, deadline, entry, resume):
    binary, pid = req["server"]["binary"], entry["proof"]["pid"]
    first, work = entry["reservation"]["carried"], folder / "harness"

    def send(raw):
        require(owner(server, binary, port) == pid, "server changed")
        data = forward(raw, req, rows, first + entry["calls"], port, folder, stop)
        entry["calls"] += 1
        return data

    with Gate(("127.0.0.1", 0), Relay) as gate:
        gate.forward, gate.timeout = send, 0.25
        base = "http://127.0.0.1:%d/v1" % gate.server_port
        cmd = lane.harness_command(home, req, panel, base, folder / "dataset", work, reuse=resume)
        env = lane.harness_env(home, folder / "home")
        with lane.leashed(cmd, env, folder / "harness.log", folder) as child:
            last, inspected = time.monotonic(), -1
            while child.poll() is None:
                if stop.reason:
                    # Allow the harness to flush the just-delivered answer without serving the next.
                    end = min(deadline, time.monotonic() + 5)
                    while time.monotonic() < end and lane.progress(work, req["model"]["label"], panel)[0] < first + entry["calls"]:
                        time.sleep(0.1)
                    return "interrupted"
                require(server.poll() is None, "server exited")
                now = time.monotonic()
                require(now < min(deadline, last + STALL), "harness stalled")
                before = entry["calls"]
                if before != inspected:
                    room(folder.parents[2])
                    inspected = before
                    if before:
                        evidence = lane._server_evidence(folder / "server.log")
                        require(not lane.early_problem(req, evidence), "unconfirmed generation")
                with until(min(deadline, last + STALL, now + PER_CALL)):
                    try:
                        gate.handle_request()
                    except StopBeforeGeneration:
                        return "interrupted"
                if entry["calls"] != before:
                    last = time.monotonic()
            return "finished" if child.returncode == 0 and server.poll() is None else "failed"


def execute(folder, req, panel, rows, home, index, prior, expected, deadline, entry):
    binary, port = req["server"]["binary"], lane._free_port()
    setup = pins.SETUPS[ORDER[index][0]]
    for name in ("dataset", "home"):
        (folder / name).mkdir()
    lane._write_rows(folder / "dataset", rows)
    log = folder / "server.log"
    base = "http://127.0.0.1:%d" % port
    with lane._Stop() as stop:
        entry["outcome"] = "asset_check_failed"
        with until(deadline):
            lane.check_files(req)
            require(not lane.competing_benchmark(), "another benchmark is running")
            visible = cards(setup)
            if stop.reason:
                return "interrupted"
            env = lane._base_env({"HOME": str(folder / "home"), "CUDA_VISIBLE_DEVICES": ",".join(visible.values())})
            env.pop("LD_LIBRARY_PATH", None)
        entry["outcome"] = "server_check_failed"
        with lane.leashed(lane.server_command(req, port), env, log, folder) as server:
            with until(min(deadline, time.monotonic() + 600)):
                lane._wait_ready(base + "/health", server, stop, deadline, lambda: None)
                pid = owner(server, binary, port)
                seen = lane.observe_server(base + "/v1", req, log)
                proof = {"pid": pid, "mode": "managed", "added_mb": gpu_memory(visible, pid), "server": seen}
                check_cuda(index, proof, log.read_text(errors="replace"))
                if expected is not None:
                    same(seen, expected, "changed server on restart")
                if prior and (prior / "harness").exists():
                    shutil.copytree(prior / "harness", folder / "harness")
                entry["proof"] = proof
            entry["outcome"] = "harness_failed"
            return run_harness(home, folder, req, panel, rows, server, port, stop, deadline, entry,
                               (folder / "harness").exists())


def attempt(cell, index, plan_digest, entries, elapsed, replies, req, panel, rows, home, prior, server):
    require(len(entries) < TRIES and elapsed + 60 < WALL, "no retry or time budget")
    number = len(entries) + 1
    folder = cell / ("try%d" % number)
    private = folder / "private"
    start = {"plan": plan_digest, "cell": index, "number": number,
             "previous": digest(entries[-1]) if entries else None, "carried": len(replies), "spent": elapsed}
    (private / "wire").mkdir(parents=True)
    save(private / "start.json", start)
    # No invocation can retry an unclosed reservation. A SIGKILL leaves the balance encumbered.
    save(cell / "checkpoint.json", {"attempts": entries, "in_flight": start, "complete": False})
    entry = {"reservation": start, "calls": 0, "proof": None, "outcome": "failed"}
    began = time.monotonic()
    try:
        entry["outcome"] = execute(private, req, panel, rows, home, index, prior, server,
                                   began + WALL - elapsed - 45, entry)
    except Deadline:
        entry["outcome"] = "deadline"
    except (OSError, ValueError, RuntimeError, lane.HarnessError):
        # Preserve the stage, never the exception (it may contain a local path or a reply).
        pass
    finally:
        entry.update(asked=entry["calls"] > 0, logged=lane._without_lengths(lane._server_evidence(private / "server.log")),
                     files=tree(private), seconds=max(1, math.ceil(time.monotonic() - began)))
        save(folder / "receipt.json", entry)
        save(cell / "checkpoint.json", {"attempts": entries + [entry], "complete": entry["outcome"] == "finished"})


def campaign(args, *, first_only=False):
    runtime = prerequisite(args.packet)
    cache = args.cache.resolve(strict=True)
    require(lane._resources() == ROOT / "runtime/public_harness" and
            sha(lane._resources() / "harnesses.json") == MANIFEST_SHA, "use the reviewed Runner pins")
    spec = lane.harness_pins(lane.load_pins(), "evalscope")
    home = lane.harness_home(spec, cache)
    harness = lane.verify_prepared(home, spec)
    panel, rows = dataset(home)
    plan = {"policy": policy(), "packet_a": runtime, "panel": panel, "harness": harness,
            "dataset_sha256": DATA_SHA, "pins_sha256": digest(spec),
            "code": [sha(Path(module.__file__)) for module in (lane, packet, pins)] + [sha(Path(__file__))]}
    root, run = args.output.resolve(), args.command == "run"
    require(cache != root and root not in cache.parents and cache not in root.parents,
            "keep cache and evidence separate")
    if run:
        require(sys.platform == "linux" and args.binary and args.models, "run requires Linux and local assets")
        require(lane._libraries_digest(args.binary) == runtime["libraries"], "runtime libraries changed")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(root.is_dir() and not root.stat().st_mode & 0o077, "private output directory required")
    with file_lock(root / ".lock", blocking=False), file_lock(cache / "benchmark.lock", blocking=False):
        require(not any(p.is_symlink() for p in root.rglob("*")), "linked pilot file")
        if run and {p.name for p in root.iterdir()} == {".lock"}:
            save(root / "plan.json", dict(plan, pilot_id=secrets.token_hex(16)))
            save(root / "ledger.json", [])
        saved = read(root / "plan.json")
        pilot_id = saved["pilot_id"]
        require(re.fullmatch("[0-9a-f]{32}", pilot_id), "invalid pilot ID")
        same(saved, dict(plan, pilot_id=pilot_id), "plan changed")
        key = digest(saved)
        ledger = read(root / "ledger.json")
        require(type(ledger) is list and len(ledger) <= len(ORDER) and
                set(p.name for p in root.iterdir()) == {".lock", "plan.json", "ledger.json",
                                                       *("cell%d" % i for i in range(len(ledger)))},
                "missing or unexpected cells")
        # Limit the operator's first run under the same lock as reservations.
        # Recheck the original cell on retry without advancing the series.
        if first_only:
            require(len(ledger) <= 1, "campaign already advanced beyond the first cell")
        report, launched = [], False
        for index in range(len(ORDER)):
            cell = root / ("cell%d" % index)
            req = request(index, runtime, (args.binary or Path(".")).resolve(), (args.models or Path(".")).resolve())
            entries, elapsed, replies, server, items, prior, done = [], 0, [], None, None, None, False
            if index < len(ledger):
                same(ledger[index], sha(cell / "checkpoint.json"), "unclosed or changed checkpoint")
                entries, elapsed, replies, server, items, prior, done = audit(cell, index, key, req, panel, rows, runtime)
                require(done or index == len(ledger) - 1, "skipped incomplete cell")
            if run and not done and not launched:
                room(root)
                require(len(entries) < TRIES and elapsed + 60 < WALL, "exhausted")
                # Durable reservation before any executable is started. Refuse a missing checkpoint on return.
                ledger[index:] = [None]
                save(root / "ledger.json", ledger)
                attempt(cell, index, key, entries, elapsed, replies, req, panel, rows, home, prior, server)
                ledger[index] = sha(cell / "checkpoint.json")
                save(root / "ledger.json", ledger)
                launched = True
                entries, elapsed, replies, server, items, prior, done = audit(cell, index, key, req, panel, rows, runtime)
            if done:
                regrade(home, prior, req, panel, items)
                same(tree(prior), entries[-1]["files"], "evidence changed during regrade")
            if entries:
                report.append(result(index, entries, elapsed, replies, server, items, done))
            if first_only or not done or launched:
                break
        require(report, "no attempts")
        report.extend({"cell": i, "state": "not_started", "unfinished": COUNT} for i in range(len(report), len(ORDER)))
        payload = {"version": "private_ifbench_pilot_v1", "pilot_id": pilot_id,
                   "qualification": "insufficient_evidence", "plan_sha256": key, "policy": policy(),
                   "runtime": runtime, "data_sha256": DATA_SHA, "panel_sha256": digest(panel),
                   "scorer_commit": spec["scorers"]["ifbench"]["commit"], "harness": "evalscope",
                   "harness_version": spec["packages"][0]["version"], "cells": report,
                   "totals": {k: sum(row.get(k, 0) for row in report)
                              for k in ("answered", "unfinished", "attempts", "seconds_charged",
                                        "input_tokens", "output_tokens", "gpu_seconds_charged")}}
        if args.command == "verify" and args.destination:
            same(read(args.destination), {"report": payload, "sha256": digest(payload)}, "export differs")
        if args.command == "export":
            require(root not in args.destination.resolve().parents, "export outside the private output")
            # A fresh allowlisted artifact, never an archive of an input directory.
            with args.destination.open("x") as dest:
                json.dump({"report": payload, "sha256": digest(payload)}, dest, allow_nan=False)
        return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "verify", "export"))
    for name in ("packet", "cache", "output", "models", "binary", "destination"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args(argv)
    if args.command == "plan":
        print(json.dumps(policy(), indent=2))
        return 0
    if not all((args.packet, args.cache, args.output)) or (args.command == "export" and not args.destination):
        parser.error("provide --packet --cache --output and for export --destination")
    os.umask(0o077)
    try:
        payload = campaign(args)
    except (Refused, OSError, RuntimeError, ValueError, TypeError, AttributeError, LookupError,
            lane.HarnessError, packet.PacketError) as error:
        print(str(error) if isinstance(error, Refused) else "pilot refused, check private files and pins", file=sys.stderr)
        return 2
    for row in payload["cells"]:
        print("cell %d %s, %d unanswered" % (row["cell"], row["state"], row["unfinished"]))
        if row["state"] == "incomplete":
            print("  Attempts %s, %d seconds charged" % (", ".join(row["outcomes"]), row["seconds_charged"]))
        if row["state"] == "complete":
            strict = row["summary"]["scores"]["prompt_level_strict"]
            print("  Pilot strict %d/%d, Wilson 95%% %.3f to %.3f, thinking requested on, %s" %
                  (strict["passed"], COUNT, *strict["wilson_95"], row["thinking_observed"]))
    return 0 if all(row["state"] == "complete" for row in payload["cells"]) else 3


if __name__ == "__main__":
    sys.exit(main())
