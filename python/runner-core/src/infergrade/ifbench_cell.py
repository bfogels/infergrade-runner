"""Private Spark cell. Managed adapter remains disconnected pending field review."""
from __future__ import annotations

import contextlib
import http.client
import http.server
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from infergrade import card_readings, public_harness as lane
from infergrade.atomic_json import write_json_atomic
from infergrade.process_locks import file_lock
from . import public_benchmark_plans as plans
from .packet_a_verifier import BUILD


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


def _decode(raw):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON key")
        return result

    return json.loads(raw, object_pairs_hook=unique)


def read(path):
    return _decode(path.read_bytes())


def validate_attempts(records, receipts, index, plan_digest, *, wall_limit=WALL):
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
        require(elapsed <= wall_limit and calls <= COUNT, "cumulative budget exceeded")
        previous = digest(entry)
    return elapsed, calls


def check_cuda(index, proof, data):
    """Require a distinct managed process and one load per attempt, including carried answers."""
    setup = {"gpus": "0", "free_mb": 8000}
    require(set(proof) == {"pid", "added_mb", "server", "mode"} and proof["mode"] == "managed"
            and natural(proof["pid"]) and proof["pid"] > 0, "not a managed CUDA process")
    seen = proof["server"]
    require(set(seen) == {"build", "served_model_sha256", "context_tokens_per_slot", "slots",
                          "chat_template_sha256", "gpu_layers_offloaded", "gpu_layers_total", "thinking_switch",
                          "prompt_without_switch"}, "unexpected or missing server evidence")
    require((seen["thinking_switch"] is None or type(seen["thinking_switch"]) is bool)
            and seen["prompt_without_switch"] in (*lane.PROMPT_WITHOUT_SWITCH, None), "invalid template observation")
    require(seen["build"].startswith(BUILD + "-") and seen["thinking_switch"] is True
            and seen["context_tokens_per_slot"] == CONTEXT and natural(seen["slots"]) and seen["slots"] == 1
            and natural(seen["gpu_layers_total"]) and seen["gpu_layers_total"] > 0
            and seen["gpu_layers_total"] == seen["gpu_layers_offloaded"] and natural(seen["gpu_layers_offloaded"])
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
            and devices.get("CUDA0", 0) >= 2200 and added["0"] >= 0.9 * devices["CUDA0"], "missing CUDA weight or PID evidence")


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
    require("model" not in raw or raw["model"] == plans.SPARK, "wrong response model")
    choice, = raw["choices"]
    usage = raw["usage"]
    n, m = usage["prompt_tokens"], usage["completion_tokens"]
    require(natural(n) and 0 < n <= CONTEXT - REPLY and natural(m) and 0 < m <= REPLY
            and choice["finish_reason"] in ("length", "stop"), "context, reply or ending mismatch")
    msg = choice["message"]
    require(all(msg.get(k) is None or type(msg[k]) is str for k in ("content", "reasoning_content")),
            "invalid answer")
    return (msg["content"] or "", msg.get("reasoning_content") or "", n, m,
            "max_tokens" if choice["finish_reason"] == "length" else "stop")


def _validate_logs(work, label, rows, replies, complete, kinds):
    """Check original and fresh grade logs against the same pinned answer keys."""
    for kind in kinds:
        paths = lane._native_files(work, kind, label, "ifbench")
        require(len(paths) <= 1, "extra native log")
        entries = [_decode(b) for path in paths for b in path.read_bytes().split(b"\n") if b.strip()]
        require(len(entries) <= len(replies) and (len(entries) == len(replies)
                or (kind == "reviews" and not complete)), "missing or extra native records")
        for i, entry in enumerate(entries):
            require(natural(entry["index"]) and entry["index"] == i, "native order changed")
            if kind == "reviews":
                score = entry["sample_score"]["score"]
                require(score["status"] == "success" and all(
                    type(score["value"][m]) in (float, int) and score["value"][m] in (0, 1)
                    for m in METRICS), "invalid grade")
            meta = entry["metadata"] if kind == "predictions" else entry["sample_score"]["sample_metadata"]
            for field in ("instruction_id_list", "kwargs"):
                if field in rows[i]:
                    same(meta.get(field), rows[i][field], "answer key changed")
            if kind == "predictions":
                same(lane._reply(entry), replies[i][:2], "native answer changed")


def native(folder, req, panel, rows, replies, complete):
    """EvalScope indices must be an ordered prefix, and bind to the actual HTTP exchanges."""
    work, label = folder / "harness", req["model"]["label"]
    _validate_logs(work, label, rows, replies, complete, ("predictions", "reviews"))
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


def _check_log(req, evidence, data, calls):
    require(evidence["generations"] == calls, "generation count mismatch")
    require(data.count("sampler params:") == data.count("sampler chain:") == calls
            and not re.search(r"truncated\s*=\s*1\b", data), "hidden retry or truncation")
    if calls:
        require(not lane.evidence_problem(req, evidence, []), "server sampler mismatch")
        chains = evidence["sampler_chains"]
        require(len(chains) == 1, "inconsistent sampler chains")
        expected = lane.sampler(req)
        expected["temp"] = expected.pop("temperature")
        # b13368 prints disabled stages with a '?' and their parameters on
        # continuation lines. Pin even inactive values until separately reviewed.
        full = ("logits -> ?penalties -> ?dry -> ?top-n-sigma -> ?top-k -> ?typical"
                " -> top-p -> ?min-p -> ?xtc -> temp-ext -> dist")
        if chains[0] == full:
            expected.update(dry_base=1.75, dry_allowed_length=2, dry_penalty_last_n=64,
                            xtc_threshold=0.1, typical_p=1.0, top_n_sigma=-1,
                            mirostat_lr=0.1, mirostat_ent=5.0, adaptive_target=-1, adaptive_decay=0.9)
        else:
            require(chains[0] in ("logits -> top-k -> top-p -> temp-ext -> dist",
                                  "logits -> top-p -> temp-ext -> dist"), "unreviewed sampler chain")
        for block in re.findall(r"sampler params:([^|]*)", data):
            # The next timestamped record starts before its first pipe.
            lines = block.splitlines()
            if len(lines) > 1 and re.match(r"^\d+\.\d+\.\d+\.\d+ [A-Z] slot ", lines[-1]):
                lines.pop()
            values = {}
            for line in lines:
                if not line.strip():
                    continue
                for pair in line.split(","):
                    key, sep, value = pair.partition("=")
                    key = key.strip()
                    require(sep and key not in values and re.fullmatch(r"-?\d+(?:\.\d+)?", value.strip()),
                            "invalid or duplicate sampler")
                    values[key] = float(value)
            require(values == expected, "unreviewed sampler settings")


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
    _check_log(req, evidence, data, calls)
    for size in evidence["lengths"]:
        i = len(replies)
        exchange = read(folder / "wire" / ("%03d.json" % i))
        require(natural(exchange["template_tokens"]) and 0 < exchange["template_tokens"] <= CONTEXT - REPLY,
                "insufficient prompt headroom")
        check_body(exchange["body"], req, rows[i])
        result = response(exchange["reply"])
        require(result[2] == exchange["template_tokens"], "template token mismatch")
        require(size == result[3], "server token count differs from reply")
        replies.append(result)
    require((folder / "dataset/default_train.jsonl").read_bytes() ==
            "".join(map(lane._canonical_row, rows)).encode(), "local answer file changed")
    items = native(folder, req, panel, rows, replies, entry["outcome"] == "finished")
    start = entry["reservation"]["carried"]
    require(math.fsum(item["seconds"] for item in items[start:len(replies)]) <= entry["seconds"] + 0.1,
            "serial reply time exceeds charged attempt")
    return items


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


def _query(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True, timeout=30).stdout
    except subprocess.SubprocessError:
        raise Refused("GPU query failed") from None


def cards(setup):
    listing = _query("nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits")
    found = {}
    for line in listing.splitlines():
        k, uuid, free = [s.strip() for s in line.split(",")]
        if k in setup["gpus"].split(","):
            require(int(free) >= setup["free_mb"] and uuid.startswith("GPU-"), "GPU unavailable")
            found[k] = uuid
    return {k: found[k] for k in setup["gpus"].split(",")}


def gpu_memory(visible, pid):
    records = card_readings.read_programs(_query(*card_readings.PROGRAMS))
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
    body = _decode(raw)
    check_body(body, req, rows[i])
    path = folder / "wire" / ("%03d.json" % i)
    require(not path.exists(), "duplicate generation")
    base = "http://127.0.0.1:%d" % port
    rendered = lane._http_json(base + "/apply-template", {"messages": body["messages"],
                                                         "chat_template_kwargs": body["chat_template_kwargs"]})
    tokens = lane._http_json(base + "/tokenize", {"content": rendered["prompt"], "add_special": True,
                                                  "parse_special": True})["tokens"]
    require(isinstance(tokens, list) and all(map(natural, tokens)) and 0 < len(tokens) <= CONTEXT - REPLY, "insufficient reply headroom")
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
    reply = _decode(data)
    require(response(reply)[2] == len(tokens), "template token mismatch")
    save(path, {"body": body, "reply": reply, "template_tokens": len(tokens)})
    return data


def run_harness(home, folder, req, panel, rows, server, port, stop, deadline, entry, resume):
    binary, pid = req["server"]["binary"], entry["proof"]["pid"]
    first, work = entry["reservation"]["carried"], folder / "harness"

    # Private crash evidence only. A wire reply can precede the harness flush.
    # Never treat this marker as a closed receipt or permission to retry.
    began = time.monotonic()
    chain = digest(entry["reservation"])

    def send(raw):
        nonlocal chain
        require(owner(server, binary, port) == pid, "server changed")
        data = forward(raw, req, rows, first + entry["calls"], port, folder, stop)
        index = first + entry["calls"]
        entry["calls"] += 1
        chain = digest([chain, index, sha(folder / "wire" / ("%03d.json" % index))])
        save(folder / "wire-progress.json", dict(
            reservation=entry["reservation"], proof=entry["proof"], chain_sha256=chain,
            saved_replies=index + 1, harness_seconds_floor=int(time.monotonic() - began),
            closed=False, resume_authorized=False))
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
                        _check_log(req, evidence, (folder / "server.log").read_text(errors="replace"), before)
                with until(min(deadline, last + STALL, now + PER_CALL)):
                    try:
                        gate.handle_request()
                    except StopBeforeGeneration:
                        return "interrupted"
                if entry["calls"] != before:
                    last = time.monotonic()
            return "finished" if child.returncode == 0 and server.poll() is None else "failed"


def _managed_execute(folder, req, panel, rows, home, index, prior, expected, deadline, entry):
    binary, port = req["server"]["binary"], lane._free_port()
    setup = {"gpus": "0", "free_mb": 8000}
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


def _attempt(execute, cell, index, plan_digest, entries, elapsed, replies, req, panel, rows, home, prior, server,
             *, wall_limit=WALL):
    require(len(entries) < TRIES and elapsed + 60 < wall_limit, "no retry or time budget")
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
                                   began + wall_limit - elapsed - 45, entry)
    except Deadline:
        entry["outcome"] = "deadline"
    except (OSError, ValueError, RuntimeError, lane.HarnessError):
        # Preserve the stage, never the exception (it may contain a local path or a reply).
        pass
    finally:
        entry.update(asked=entry["calls"] > 0, logged=lane._without_lengths(lane._server_evidence(private / "server.log")),
                     files=tree(private), seconds=max(1, math.ceil(time.monotonic() - began)))
        save(folder / "receipt.json", entry)
        state = {"attempts": entries + [entry], "complete": entry["outcome"] == "finished"}
        if state["complete"]:
            state["regrade"] = "unstarted"
        save(cell / "checkpoint.json", state)


def audit(cell, index, plan_digest, req, panel, rows, *, wall_limit=WALL):
    """Read only. Verify on every continuation, before scoring and on export."""
    require(req["server"]["mode"] == "managed" and req["server"]["gpu_layers"] == 99,
            "managed CUDA only")
    state = read(cell / "checkpoint.json")
    fields = {"complete", "attempts"}
    if state.get("complete") is True:
        fields.add("regrade")
    require(set(state) == fields, "unfinished checkpoint or missing grade reservation")
    entries = state["attempts"]
    require(entries and set(p.name for p in cell.iterdir()) ==
            {"checkpoint.json", *("try%d" % i for i in range(1, len(entries) + 1))},
            "missing or orphan attempt")
    folders = [cell / ("try%d" % i) for i in range(1, len(entries) + 1)]
    elapsed, calls = validate_attempts(entries, [read(f / "receipt.json") for f in folders], index, plan_digest,
                                      wall_limit=wall_limit)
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
                    if items[i]["status"] == "graded":
                        same(items[i], new[i], "carried grade changed")
                    same({k: v for k, v in items[i].items() if k not in ("status", "scores")},
                         {k: v for k, v in new[i].items() if k not in ("status", "scores")},
                         "carried answer changed")
            server, items, work = seen, new, private
    require(len(replies) == calls, "call count differs")
    done = entries[-1]["outcome"] == "finished"
    require(state["complete"] is done, "phantom completion")
    return entries, elapsed, replies, server, items, work, done



def _regrade(home, private, req, panel, rows, replies, items, record, checkpoint):
    """A pending or negative verdict is terminal for this history, even after restart."""
    grades = {m: [float(item["scores"][m]) for item in items] for m in METRICS}
    history = {"state": "pending", "attempt": digest(tree(private)), "original": digest(grades)}
    state = read(checkpoint)
    if state["regrade"] != "unstarted":
        expected = dict(history, state="matched", evalscope=digest(grades), authors=digest(grades))
        require(state["regrade"] == digest(expected), "unresolved regrade")
        same(read(record), expected, "missing or changed verdict")
        return
    require(not record.exists(), "unbound regrade history")
    # Reserve before even creating the sidecar. A crash between writes withholds
    # the score rather than allowing another grading pass on the same answers.
    save(checkpoint, dict(state, regrade="pending"))
    save(record, history)
    label = req["model"]["label"]
    with tempfile.TemporaryDirectory(prefix="ifbench-regrade-") as temp:
        scratch = Path(temp)
        def check_reviews(work):
            _validate_logs(work, label, rows, replies, True, ("reviews",))

        again = lane._regrade_evalscope(home, private, scratch, panel, label,
                                        dict(req, generation=lane.generation_config(req)),
                                        fresh_reviews=True, validate_reviews=check_reviews)
        require(len(again) == COUNT and all(type(item[m]) in (int, float) and item[m] in (0, 1)
                                            for item in again for m in METRICS), "incomplete regrade")
        history["evalscope"] = digest({m: [float(item[m]) for item in again] for m in METRICS})
        save(record, history)
        history["authors"] = digest(lane._authors_grades(home, private, scratch, panel, label))
    matched = history["original"] == history["evalscope"] == history["authors"]
    history["state"] = "matched" if matched else "disagreement"
    save(record, history)
    save(checkpoint, dict(state, regrade=digest(history)))
    require(matched, "regrade disagreement")


def _advance(root, req, receipt, home, panel, rows, execute, *, component=False):
    """One locked reservation at most. Internal seam for offline adapter tests only."""
    if execute is None:
        require((root / "lock").is_file() and (root / "attempts").is_dir(), "no saved attempts")
    else:
        root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    require(stat.S_ISDIR(info.st_mode) and not info.st_mode & 0o077
            and hasattr(os, "geteuid") and info.st_uid == os.geteuid(),
            "expected a private owner-only output directory")
    with file_lock(root / "lock", blocking=False):
        cell = root / "attempts"
        plan = digest(plans.plan(plans.IFBENCH))
        binding = digest([plan, req, receipt, panel, rows])
        require(not any(path.is_symlink() for path in root.rglob("*")), "linked history")
        entries, elapsed, replies, server, items, work, done = [], 0, [], None, None, None, False
        if cell.exists():
            entries, elapsed, replies, server, items, work, done = audit(cell, 0, binding, req, panel, rows)
        if not done and execute is not None:
            require(not (root / "regrade.json").exists(), "grade history without completion")
            _attempt(execute, cell, 0, binding, entries, elapsed, replies, req, panel, rows, home, work, server)
            entries, elapsed, replies, server, items, work, done = audit(cell, 0, binding, req, panel, rows)
        result = dict(version=1, scope="pilot_only", plan_sha256=plan, state="incomplete",
                      attempts=len(entries), seconds_charged=elapsed, answered=len(replies),
                      inline_think=sum("<think>" in r[0] or "</think>" in r[0] for r in replies),
                      separate_reasoning=sum(bool(r[1]) for r in replies), strict_passed=None,
                      regrade="none")
        if done:
            try:
                if execute is None:
                    require(read(cell / "checkpoint.json")["regrade"] != "unstarted", "no completed regrade")
                _regrade(home, work, req, panel, rows, replies, items,
                         root / "regrade.json", cell / "checkpoint.json")
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, lane.HarnessError):
                result.update(state="refused", regrade="unresolved")
            else:
                result.update(state="complete", regrade="matched",
                              strict_passed=sum(int(item["scores"]["prompt_level_strict"]) for item in items))
        if component and result["state"] == "complete":
            result.update(version=2, loose_passed=sum(int(item["scores"]["prompt_level_loose"]) for item in items),
                          cut_off=sum(item["hit_token_cap"] for item in items),
                          output_tokens=sum(reply[3] for reply in replies))
        return result


def advance(root, setups, archive, cache, *, inspect_only=False, component=False):
    """Resolve from Runner pins every time. No public admission until reviewed."""
    executor = None if inspect_only else _admitted_executor()
    req, receipt = plans.bind_packet_a(plans.IFBENCH, setups, archive)
    home, panel, rows = plans.materialize_panel(plans.IFBENCH, cache)
    lane.verify_prepared(home, lane.harness_pins(lane.load_pins(), "evalscope"))
    lane.check_files(req)
    return _advance(root, req, receipt, home, panel, rows, executor, component=component)


def _admitted_executor():
    # A separate review must bind _managed_execute here. No caller/CLI override.
    raise Refused("managed execution pending protocol review")


def interrupted_cost(root, req, receipt, panel, rows):
    """Read closed receipts for an ambiguous last draw. Never grant resume or score.

    A reservation can reach the model even when the log or reply was lost. Report
    only charged seconds and attempt count, never infer zero cost or answer count.
    """
    cell = root / "attempts"
    require(not root.is_symlink() and not cell.is_symlink()
            and not any(p.is_symlink() for p in cell.rglob("*")), "linked history")
    checkpoint = cell / "checkpoint.json"
    state = read(checkpoint)
    require(set(state) == {"attempts", "complete"} and state["complete"] is False, "no closed interruption")
    entries = state["attempts"]
    require(1 <= len(entries) <= TRIES and set(p.name for p in cell.iterdir()) ==
            {"checkpoint.json", *("try%d" % i for i in range(1, len(entries) + 1))}, "unknown attempts")
    elapsed = carried = 0
    previous = None
    plan = digest([digest(plans.plan(plans.IFBENCH)), req, receipt, panel, rows])
    for number, entry in enumerate(entries, 1):
        folder = cell / ("try%d" % number)
        private = folder / "private"
        same(entry, read(folder / "receipt.json"), "contradictory receipt")
        same(entry["reservation"], dict(plan=plan, cell=0, number=number, previous=previous,
                                        carried=carried, spent=elapsed), "wrong reservation")
        same(read(private / "start.json"), entry["reservation"], "start changed")
        same(tree(private), entry["files"], "files changed")
        require(natural(entry["seconds"]) and entry["seconds"] > 0 and natural(entry["calls"])
                and entry["outcome"] != "finished", "invalid charge")
        elapsed += entry["seconds"]
        carried += entry["calls"]
        previous = digest(entry)
    require(carried < COUNT and 0 < elapsed <= 2**53, "invalid accounting")
    wire = read(private / "wire" / ("%03d.json" % carried))
    require(set(wire) == {"body"}, "no outstanding draw")
    same(state, read(checkpoint), "concurrent update")
    return dict(version=1, scope="pilot_only", state="ambiguous", attempts=len(entries),
                seconds_charged=elapsed, strict_passed=None, answered=None, regrade="none",
                inline_think=None, separate_reasoning=None, plan_sha256=digest(plans.plan(plans.IFBENCH)))
