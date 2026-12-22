"""Experimental, offline: synthetic controls for ``infergrade.workload_capacity``.

Writes SYNTHETIC sessions of timestamped request waves from a built-in, deterministic stand-in for a server with a
fixed number of slots. The stand-in is invented and its behaviour is known, so every control has an expected reading:
- positive controls with a known boundary, separately per prompt size and for cold prompts and verified reuse, and
  one with no limit in the tested range;
- negative controls the reader must not pass: requests that never overlapped, a client that fell behind the
  intended send time, a different served model, prompt reuse the runtime did not confirm, one-token reuse in one
  request per wave, more requests receiving output at once than the declared slots, one timeout hidden under good
  medians, a truncated level, an extra wave, instant rejections and a lower level that fails while a higher one
  passes.

Every session it writes says "synthetic": true. There is no option to change that and no way to supply a server,
endpoint, subprocess or model file. It never loads a model, measures anything or contacts a service.

    python -m infergrade.workload_capacity_controls --list
    python -m infergrade.workload_capacity_controls --check
    python -m infergrade.workload_capacity_controls CONTROL OUT.json
    python -m infergrade.workload_capacity OUT.json

Exit status: 0 session written, or with --check every control read as expected; 1 a control read differently from
its expected result; 2 usage error or refused output file.
"""
import argparse
import hashlib
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from infergrade import workload_capacity as wc

# The invented stand-in: `slots` requests run together and share prefill throughput; each slot's decode rate drops by
# `batch_slowdown` per extra running request; requests beyond the slots wait for the whole running group. `queue`
# (when set) rejects requests beyond it at once. None of these numbers describe a real model or machine.
SERVER = {"slots": 4, "context_per_sequence": 8192, "prefill_tokens_per_s": 8000.0, "decode_tokens_per_s": 40.0,
          "batch_slowdown": 0.15, "overhead_s": 0.05, "deadline_s": 60.0, "queue": None}
DISPATCH_GAP_S = 0.001
JITTER_S = 0.02
OUTPUT_TOKENS = 128
WAVES_PER_LEVEL = 3
RUNTIME = "synthetic-runtime"
MODEL_BYTES = b"INFERGRADE SYNTHETIC CONTROL. NOT A MODEL.\n"
OTHER_BYTES = b"INFERGRADE SYNTHETIC CONTROL. A DIFFERENT FILE.\n"
LIMITS = {"first_visible_s": 2.0, "quantile": 0.95, "max_failed_requests": 0, "max_dispatch_skew_s": 0.05,
          "completion_s": 30.0}
COLD_4K = {"context_tokens": 4096, "cache": "cold", "concurrency": [1, 2, 4, 8]}
REUSE_4K = {"context_tokens": 4096, "cache": "reuse", "shared_prefix_tokens": 3584, "concurrency": [1, 2, 4, 8]}
COLD_1K = {"context_tokens": 1024, "cache": "cold", "concurrency": [1, 2, 4]}

Perturb = Callable[[Dict[str, Any], Dict[str, Any], int, int, Dict[str, Any]], None]


def _jitter(*key: Any) -> float:
    digest = hashlib.sha256(repr(key).encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2 ** 32 * JITTER_S


def simulate(context: int, reused: int, concurrency: int, wave: int, server: Dict[str, Any],
             gap: float = DISPATCH_GAP_S) -> List[Dict[str, Any]]:
    """Timestamped requests for one wave on the stand-in, on the wave's own clock (intended send at 0)."""
    processed = context - reused
    dispatch = [round(i * gap, 4) for i in range(concurrency)]
    admitted = concurrency if server["queue"] is None else min(concurrency, server["queue"])
    timings: Dict[int, Tuple[float, float]] = {}
    free_at = 0.0
    for start in range(0, admitted, server["slots"]):
        group = list(range(start, min(admitted, start + server["slots"])))
        begin = max(free_at, dispatch[group[-1]]) + server["overhead_s"]
        prefill = len(group) * processed / server["prefill_tokens_per_s"]
        rate = server["decode_tokens_per_s"] / (1 + server["batch_slowdown"] * (len(group) - 1))
        for i in group:
            j = _jitter(wave, i)
            timings[i] = (begin + prefill + 1 / rate + j, begin + prefill + OUTPUT_TOKENS / rate + j)
        free_at = max(timings[i][1] for i in group)
    requests = []
    for i in range(concurrency):
        r: Dict[str, Any] = {"id": i + 1, "dispatch_at_s": dispatch[i]}
        if i not in timings:
            r.update(outcome="failed", end_at_s=round(dispatch[i] + 0.002, 4))
        elif timings[i][0] - dispatch[i] > server["deadline_s"]:
            r.update(outcome="timeout", end_at_s=round(dispatch[i] + server["deadline_s"], 4))
        else:
            r.update(outcome="completed", first_visible_at_s=round(timings[i][0], 4), done_at_s=round(timings[i][1], 4),
                     prompt_processed=processed, prompt_reused=reused, output_tokens=OUTPUT_TOKENS)
        requests.append(r)
    return requests


# --------------------------------------------------------------------------------------------------------------------
# Perturbations that make a negative control


def _serialized(level: int) -> Perturb:
    """The client sent the level's requests one after another, each after the previous one finished."""
    def perturb(wave, series, at, round_no, server):
        if at != level:
            return
        one = simulate(series["context_tokens"], series.get("shared_prefix_tokens", 0), 1, wave["wave"], server)[0]
        first, done, t = one["first_visible_at_s"], one["done_at_s"], 0.0
        for r in wave["requests"]:
            r.update(dispatch_at_s=round(t, 4), first_visible_at_s=round(t + first, 4), done_at_s=round(t + done, 4),
                     outcome="completed", prompt_processed=one["prompt_processed"],
                     prompt_reused=one["prompt_reused"], output_tokens=OUTPUT_TOKENS)
            r.pop("end_at_s", None)
            t += done + 0.001
    return perturb


def _late_send(level: int) -> Perturb:
    """The client fell behind: each request left 20 ms after the previous one, so the last left 60 ms late."""
    def perturb(wave, series, at, rnd, server):
        if at == level:
            wave["requests"] = simulate(series["context_tokens"], series.get("shared_prefix_tokens", 0), at,
                                        wave["wave"], server, gap=0.02)
    return perturb


def _other_model(level: int, round_no: int) -> Perturb:
    def perturb(wave, series, at, rnd, server):
        if (at, rnd) == (level, round_no):
            wave["served_sha256"] = hashlib.sha256(OTHER_BYTES).hexdigest()
    return perturb


def _no_reuse(level: int) -> Perturb:
    """The runtime processed the whole prompt again: no reuse happened, whatever the plan declared."""
    def perturb(wave, series, at, rnd, server):
        if at == level:
            wave["requests"] = simulate(series["context_tokens"], 0, at, wave["wave"], server)
    return perturb


def _token_reuse(level: int) -> Perturb:
    """Counts only: the runtime reported reusing 1 token, not the whole shared prefix, for the first request of each
    wave at the level. The simulated timings are left unchanged; the reader must not count the level either way."""
    def perturb(wave, series, at, rnd, server):
        if at == level:
            wave["requests"][0].update(prompt_reused=1, prompt_processed=series["context_tokens"] - 1)
    return perturb


def _timeout(level: int, round_no: int, request: int) -> Perturb:
    def perturb(wave, series, at, rnd, server):
        if (at, rnd) == (level, round_no):
            r = wave["requests"][request - 1]
            for key in wc.COMPLETED_FIELDS:
                r.pop(key, None)
            r.update(outcome="timeout", end_at_s=round(r["dispatch_at_s"] + server["deadline_s"], 4))
    return perturb


CONTROLS: Dict[str, Dict[str, Any]] = {
    "boundary": {
        "about": "positive: known boundaries per prompt size and cache condition (cold 4096 2-4, reuse 4-8)",
        "series": [COLD_4K, REUSE_4K, COLD_1K],
        "expected": {(4096, "cold"): ("limit_bracketed", 2, 4), (4096, "reuse"): ("limit_bracketed", 4, 8),
                     (1024, "cold"): ("no_limit_in_range", 4, None)}},
    "no_limit": {
        "about": "positive: every tested level meets the limits; the top level is not a maximum",
        "series": [dict(REUSE_4K, concurrency=[1, 2, 4])],
        "expected": {(4096, "reuse"): ("no_limit_in_range", 4, None)}},
    "serial_only": {
        "about": "scope: one request at a time only; says nothing about simultaneous users",
        "series": [dict(COLD_1K, concurrency=[1])],
        "expected": {(1024, "cold"): ("no_limit_in_range", 1, None)}},
    "serialized": {
        "about": "negative: level 4 was sent one request after another, so the requests never overlapped",
        "series": [COLD_1K], "perturb": _serialized(4),
        "expected": {(1024, "cold"): ("unresolved", 2, None)}},
    "late_send": {
        "about": "negative: at level 4 the last request left 60 ms after the intended send time (50 ms allowed)",
        "series": [COLD_1K], "perturb": _late_send(4),
        "expected": {(1024, "cold"): ("unresolved", 2, None)}},
    "other_model": {
        "about": "negative: one wave at level 4 was served by a different model file",
        "series": [COLD_1K], "perturb": _other_model(4, 1),
        "expected": {(1024, "cold"): ("unresolved", 2, None)}},
    "unconfirmed_reuse": {
        "about": "negative: reuse declared, but at level 2 the runtime reused nothing",
        "series": [dict(REUSE_4K, concurrency=[1, 2, 4])], "perturb": _no_reuse(2),
        "expected": {(4096, "reuse"): ("unresolved", 1, None)}},
    "partial_reuse": {
        "about": "negative: reuse declared, but at level 4 one request per wave reused 1 token, not the whole prefix",
        "series": [REUSE_4K], "perturb": _token_reuse(4),
        "expected": {(4096, "reuse"): ("unresolved", 2, None)}},
    "oversubscribed": {
        "about": "negative: the session declares 4 server slots, but at level 8 all 8 requests receive output at once",
        "series": [dict(COLD_1K, concurrency=[1, 2, 4, 8])], "server": {"slots": 8}, "declared_slots": 4,
        "expected": {(1024, "cold"): ("unresolved", 4, None)}},
    "hidden_timeout": {
        "about": "negative: one timeout at level 4 under good medians still misses the limits",
        "series": [COLD_1K], "perturb": _timeout(4, 1, 2),
        "expected": {(1024, "cold"): ("limit_bracketed", 2, 4)}},
    "inconsistent": {
        "about": "negative: level 2 misses the limits (one timeout) while level 4 meets them",
        "series": [COLD_1K], "perturb": _timeout(2, 0, 1),
        "expected": {(1024, "cold"): ("inconsistent", None, 2)}},
    "truncated": {
        "about": "negative: level 4 has 2 of 3 planned waves",
        "series": [COLD_1K], "skip": (1024, "cold", 4, 2),
        "expected": {(1024, "cold"): ("unresolved", 2, None)}},
    "extra_wave": {
        "about": "negative: level 4 has one wave more than planned, as after a retry",
        "series": [COLD_1K], "extra": (1024, "cold", 4),
        "expected": {(1024, "cold"): ("unresolved", 2, None)}},
    "rejected": {
        "about": "negative: beyond 4 queued requests the stand-in rejects at once; fast rejections still fail",
        "series": [dict(COLD_1K, concurrency=[1, 2, 4, 8])], "server": {"queue": 4},
        "expected": {(1024, "cold"): ("limit_bracketed", 4, 8)}},
}


def build(name: str) -> Dict[str, Any]:
    """A complete synthetic session for one control, interleaving levels so no level runs as one late block."""
    control = CONTROLS[name]
    server = dict(SERVER, **control.get("server", {}))
    sha = hashlib.sha256(MODEL_BYTES).hexdigest()
    waves: List[Dict[str, Any]] = []
    perturb: Optional[Perturb] = control.get("perturb")

    def add(series: Dict[str, Any], level: int, round_no: int) -> None:
        number = len(waves) + 1
        wave = {"wave": number, "context_tokens": series["context_tokens"], "cache": series["cache"],
                "concurrency": level, "served_sha256": sha, "runtime": RUNTIME, "send_at_s": 0.0,
                "requests": simulate(series["context_tokens"], series.get("shared_prefix_tokens", 0), level, number,
                                     server)}
        if perturb is not None:
            perturb(wave, series, level, round_no, server)
        waves.append(wave)

    for round_no in range(WAVES_PER_LEVEL):
        for series in control["series"]:
            for level in series["concurrency"]:
                if control.get("skip") == (series["context_tokens"], series["cache"], level, round_no):
                    continue
                add(series, level, round_no)
    if "extra" in control:
        ctx, cache, level = control["extra"]
        add(next(s for s in control["series"] if (s["context_tokens"], s["cache"]) == (ctx, cache)), level,
            WAVES_PER_LEVEL)
    return {"format": wc.FORMAT, "synthetic": True,
            "model": {"label": "Synthetic control", "sha256": sha, "size_bytes": len(MODEL_BYTES)},
            "conditions": {"machine": "synthetic-machine", "runtime": RUNTIME, "backend": "synthetic",
                           "generation": "fixed-%d" % OUTPUT_TOKENS,
                           "server_slots": control.get("declared_slots", server["slots"]),
                           "observed_context_per_sequence_tokens": server["context_per_sequence"]},
            "limits": dict(LIMITS),
            "plan": {"waves_per_level": WAVES_PER_LEVEL, "output_tokens": OUTPUT_TOKENS,
                     "series": [dict(s) for s in control["series"]]},
            "waves": waves}


def encode(session: Dict[str, Any]) -> bytes:
    return (json.dumps(session, indent=1, allow_nan=False) + "\n").encode()


def read(name: str) -> Dict[str, Any]:
    """Build a control, then read it back through the same strict path as a session file."""
    return wc.derive(wc.validate(wc.load(encode(build(name)))))


def check() -> List[Tuple[str, str, Tuple[Any, ...], Tuple[Any, ...]]]:
    """(control, series, expected, observed) for every series of every control."""
    rows = []
    for name, control in CONTROLS.items():
        result = read(name)
        for s in result["series"]:
            key = (s["context_tokens"], s["cache"])
            observed = (s["verdict"], s["highest_passing"], s["first_failing"])
            rows.append((name, "%s %d" % (key[1], key[0]), control["expected"][key], observed))
    return rows


def _write_new(path: str, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infergrade.workload_capacity_controls",
        description="Experimental, offline. Write a SYNTHETIC session of request waves from a built-in stand-in "
                    "server with known behaviour, for python -m infergrade.workload_capacity, or check that every "
                    "control reads as expected. No model, server or real measurement.")
    parser.add_argument("control", nargs="?", help="a built-in control name (see --list)")
    parser.add_argument("output", nargs="?", help="a new JSON file to create (never overwritten)")
    parser.add_argument("--list", action="store_true", help="list the built-in controls")
    parser.add_argument("--check", action="store_true", help="read every control and compare with its expected result")
    args = parser.parse_args(argv)
    if args.list:
        for name, control in CONTROLS.items():
            print("%-18s %s" % (name, control["about"]))
        return 0
    if args.check:
        rows = check()
        failed = 0
        print("Synthetic accounting check of the reader against an invented stand-in server. Not a measurement.")
        print("     control            series      verdict/highest passing/first failing")
        for name, series, expected, observed in rows:
            ok = expected == observed
            failed += not ok
            print("%-4s %-18s %-11s %s  [synthetic]" % ("ok" if ok else "FAIL", name, series,
                                                        "/".join("-" if v is None else str(v) for v in observed)))
        print("SYNTHETIC CONTROLS: %d of %d series read as expected." % (len(rows) - failed, len(rows)))
        return 1 if failed else 0
    if args.control not in CONTROLS or not args.output:
        print("error: give a built-in control name and a new output file. See --list.", file=sys.stderr)
        return 2
    if os.path.lexists(args.output):
        print("error: the output file already exists. Nothing was written.", file=sys.stderr)
        return 2
    try:
        _write_new(args.output, encode(build(args.control)))
    except OSError:
        print("error: the output file could not be created. Nothing was written.", file=sys.stderr)
        return 2
    print("Wrote a SYNTHETIC session (control %s). Read it with: python -m infergrade.workload_capacity <your output "
          "file>" % args.control)
    return 0


if __name__ == "__main__":
    sys.exit(main())
