"""Read-only accounting for a closed first Spark cell from the frozen 5dde1ca1 preview."""
from __future__ import annotations

import math
from pathlib import Path
import re

from . import ifbench_cell as cell, public_benchmark_plans as plans, public_harness as lane
from .ifbench_cell import digest, read, require, same, sha

# Canonical digests of policy() and the ordered four source hashes in campaign().
PREVIEW = "5dde1ca101edf42950389cbf914790962e5df3f5"
POLICY = "11dd856ce309686985ab589c9e4f1a10ee5374f0dc7445a2e6569c3a375f68dd"
CODE = "7b96b82f5da89dda5607e2b3cd8e79e0ccd44efa39404a7839715c2b4d2f2216"
PINS = "0ae48af8642739692d95fe9ed1cefca48141b541469314b6776ce77f8f8db69e"


def _inputs(plan, archive, dataset):
    short, spec, pin = plans._sources(plans.IFBENCH)
    raw = dataset.read_bytes()
    panel = plans._full_panel(short, raw, pin)
    rows = [cell._decode(line) for line in raw.splitlines() if line.strip()]
    receipt = plans.packet_receipt(archive)
    runtime = dict(archive=receipt["archive_sha256"], commit=receipt["commit"],
                   binary=receipt["binary_sha256"], libraries=receipt["beside_binary_sha256"])
    same(plan["packet_a"], runtime, "different Packet A")
    same(plan["panel"], panel, "different dataset")
    require(digest(plan["policy"]) == POLICY and digest(plan["code"]) == CODE
            and plan["pins_sha256"] == digest(spec) == PINS and plan["dataset_sha256"] == lane.IFBENCH_DATA_SHA
            and re.fullmatch("[0-9a-f]{32}", plan["pilot_id"]), "different producer")
    harness = plan["harness"]
    require(harness["lock_sha256"] == spec["lock_sha256"] and harness["name"] == spec["name"]
            and [(p["name"], p["version"]) for p in harness["packages"]] ==
            [(p["name"], p["version"]) for p in spec["packages"]], "different harness")
    return panel, rows


def inspect(root: Path, archive: Path, dataset: Path):
    """Reconcile hashes and answers only. No locks, writes, grader, cache access or retries."""
    require(not root.is_symlink() and not root.stat().st_mode & 0o077, "private copy required")
    before = cell.tree(root)
    require({p.name for p in root.iterdir()} == {".lock", "plan.json", "ledger.json", "cell0"}, "first cell only")
    plan = read(root / "plan.json")
    require(set(plan) == {"policy", "packet_a", "panel", "harness", "dataset_sha256", "pins_sha256",
                          "code", "pilot_id"}, "unknown plan")
    panel, rows = _inputs(plan, archive, dataset)
    definition = plans.plan(plans.IFBENCH)
    req = dict(definition["job"], model={"label": plans.SPARK}, sampler=definition["sampler"], seed=1)
    base = root / "cell0"
    checkpoint = base / "checkpoint.json"
    same(read(root / "ledger.json"), [sha(checkpoint)], "unclosed ledger")
    state = read(checkpoint)
    require(set(state) == {"attempts", "complete"} and state["complete"] is False, "expected closed partial cell")
    entries = state["attempts"]
    require(0 < len(entries) <= cell.TRIES, "unexpected attempts")
    folders = [base / f"try{i+1}" for i in range(len(entries))]
    require(set(base.iterdir()) == {checkpoint, *folders}, "orphan attempt")
    receipts = [read(folder / "receipt.json") for folder in folders]
    same(entries, receipts, "changed receipt")
    replies, previous, server = [], None, None
    charged = 0
    ambiguous = False
    protocol_review = False
    for number, (folder, entry) in enumerate(zip(folders, entries), 1):
        private = folder / "private"
        require(set(folder.iterdir()) == {private, folder / "receipt.json"}, "unknown attempt file")
        same(cell.tree(private), entry["files"], "changed files")
        start = dict(plan=digest(plan), cell=0, number=number, carried=len(replies), spent=charged,
                     previous=digest(entries[number-2]) if number > 1 else None)
        same(entry["reservation"], start, "changed reservation")
        same(read(private / "start.json"), start, "changed start")
        calls = entry["calls"]
        require(cell.natural(calls) and len(replies) + calls <= cell.COUNT and entry["asked"] is (calls > 0)
                and cell.natural(entry["seconds"]) and entry["seconds"] > 0
                and entry["outcome"] in ("interrupted", "deadline", "failed", "server_check_failed",
                                         "asset_check_failed", "harness_failed"), "invalid attempt")
        require(charged + 60 < cell.WALL, "attempt started without time")
        charged += entry["seconds"]
        wire = private / "wire"
        end = len(replies) + calls
        expected = {wire / f"{i:03}.json" for i in range(len(replies), end)}
        tail = wire / f"{end:03}.json"
        if tail.exists():
            pending = read(tail)
            require(number == len(entries) and end < cell.COUNT and set(pending) == {"body"}, "unknown tail")
            cell.check_body(pending["body"], req, rows[end])
            ambiguous = True
            expected.add(tail)
        require(set(wire.iterdir()) == expected, "wire gap")
        log = private / "server.log"
        evidence = lane._server_evidence(log)
        same(lane._without_lengths(evidence), entry["logged"], "changed counters")
        require(calls <= evidence["generations"] <= calls + int(ambiguous), "unaccounted generation")
        proof = entry["proof"]
        if proof is None:
            require(not calls and not ambiguous and not (private / "harness").exists(), "missing server proof")
            continue
        data = log.read_text(errors="replace")
        cell.check_cuda(0, proof, data)
        if server is not None:
            same(server, proof["server"], "server changed")
        server = proof["server"]
        require(not re.search(r"truncated\s*=\s*1\b", data), "truncated input")
        if calls:
            require(not lane.evidence_problem(req, evidence, []), "wrong sampler")
        try:
            cell._check_log(req, evidence, data, calls)
        except cell.Refused:
            protocol_review = True
        for i in range(len(replies), end):
            exchange = read(wire / f"{i:03}.json")
            cell.check_body(exchange["body"], req, rows[i])
            result = cell.response(exchange["reply"])
            require(result[3] == evidence["lengths"][i-start["carried"]], "wrong reply length")
            require(cell.natural(exchange["template_tokens"]) and
                    0 < exchange["template_tokens"] <= cell.CONTEXT-cell.REPLY, "invalid template")
            protocol_review |= result[2] != exchange["template_tokens"]
            replies.append(result)
        require((private / "dataset/default_train.jsonl").read_bytes() ==
                "".join(map(lane._canonical_row, rows)).encode(), "dataset changed")
        items = cell.native(private, req, panel, rows, replies, False)
        if previous is not None:
            for a, b in zip(previous[:start["carried"]], items):
                same(a, b if a["status"] == "graded" else dict(b, status=a["status"], scores=a["scores"]),
                     "carried answer changed")
        previous = items
        require(math.fsum(v["seconds"] for v in items[start["carried"]:end]) <= entry["seconds"] + 0.1,
                "undercharged attempt")
    same(before, cell.tree(root), "copy changed")
    return dict(producer=PREVIEW, scope="pilot_only", unsigned=True, evidence_sha256=digest(before),
                completed_prefix=len(replies), panel_size=cell.COUNT, attempts=len(entries),
                seconds_charged=charged, original_seconds_left=max(0, cell.WALL-charged),
                ambiguous_draw=ambiguous, outcome=entries[-1]["outcome"], protocol_review=protocol_review,
                completed_output_tokens=sum(reply[3] for reply in replies),
                remaining_draws=None if ambiguous else cell.COUNT-len(replies),
                score=None, continuation_authorized=False, additional_seconds=0)
