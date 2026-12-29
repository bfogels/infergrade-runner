"""Experimental: record simultaneous-request waves from an already running llama.cpp server.

The recording half of ``infergrade.workload_capacity``. It drives a llama-server that the user started on a loopback
address, with the slots (-np) and context (-c) they want to test, and writes one session file the offline reader
accepts unchanged. It never starts, stops or configures a server, and it never chooses or adjusts a limit.

- Identity and conditions: the model file is hashed here; the slot count, the context one slot can hold and the build
  come from the server's own report (/props and /slots), never from the plan.
- Prompts are lists of token ids, so each request presents exactly the planned number of prompt tokens. No prompt or
  answer text is ever stored or printed.
- A wave is prepared first (connections open, bodies encoded) and then released at one intended send time. Every
  streamed chunk is stamped as it arrives, on one monotonic clock per wave.
- Token counts are the server's own (timings: prompt_n, cache_n, predicted_n), copied and never estimated.
- Cold waves send unique prompts with prompt caching off. Reuse waves first prime every slot with the shared prefix
  (untimed, not part of the wave), then send that prefix plus a unique continuation.
- Readiness is checked before hashing and before every wave. On warning or critical memory pressure the run stops
  and nothing is written.

    python -m infergrade.workload_capacity_recorder --endpoint http://127.0.0.1:PORT --model-file MODEL.gguf \
        --plan PLAN.json --out SESSION.json
    python -m infergrade.workload_capacity SESSION.json

Exit status: 0 session written (including failed requests and levels the reader will not resolve), 2 usage error,
refused endpoint, plan, output file or output directory (checked before anything is sent), 75 memory pressure, 1 the
server could not be used, did not match the model file, changed or stopped answering during the session. Nothing is
written unless the status is 0; a write that fails part-way removes the partial file.
The plan file is what the checks below accept. tests/test_workload_capacity_recorder.py builds complete plans.
"""
from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import random
import re
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from infergrade import workload_capacity as wc
from infergrade.file_choice import LABEL, SAFE, InputError, _only, _safe
from infergrade.file_choice_recorder import visible
from infergrade.observed_runtime import ObservedRuntimeError, parse_local_endpoint
from infergrade.speed_bench import (EXIT_DEFERRED, BenchError, assess_readiness, capture_machine_state,
                                    read_gguf_bench_metadata, sha256_file)

EXIT_USAGE = 2
EXIT_SERVER = 1
DEFAULT_DEADLINE_S = 120.0
CONTROL_TIMEOUT_S = 30.0  # one /props, /slots, /tokenize or /v1/models call
PRIME_TIMEOUT_S = 600.0   # one untimed priming request
DRAIN_TIMEOUT_S = 60.0
DRAIN_POLL_S = 0.05
ABANDON_JOIN_S = 1.0      # how long an abandoned wave waits for each request thread to let go
MAX_CONTROL_BYTES = 8 << 20
MAX_LINE_BYTES = 1 << 20
MIN_POOL = 8
RUNTIME_PREFIX = "llama-server "
# Plain lower-case words. Their token ids, as the server's own tokenizer reports them, are the only tokens a prompt
# is built from, so a prompt never holds a control token and its length never depends on a guess about text.
WORDS = ("the quick brown fox jumps over a lazy dog while seven wizards mix big jars of quince jam and every good "
         "child packs my box with five dozen plain liquor jugs then waltz nymph for quick jigs vex bud how vexingly "
         "zebras jump under old stone bridges where quiet rivers bend past green hills yellow fields and narrow lanes")

Clock = Callable[[], float]
Sample = Callable[[str, Dict[str, Any]], Any]


class Stop(Exception):
    """The run cannot go on. Carries the exit status and one plain reason; nothing is written."""

    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


# --------------------------------------------------------------------------------------------------------------------
# The plan file


def read_plan(raw: bytes) -> Dict[str, Any]:
    """The plan file: labels, limits and plan, checked with the reader's own rules before anything is measured."""
    try:
        data = wc.load(raw)
        _only(data, "plan file", ("labels", "limits", "plan"), ("request_deadline_s",))
        labels = _only(data["labels"], "labels", ("machine", "backend", "generation"), ("model", "runtime"))
        for key in ("machine", "backend", "generation") + (("runtime",) if "runtime" in labels else ()):
            _safe(labels[key], "labels." + key, SAFE)
        if "model" in labels:
            _safe(labels["model"], "labels.model", LABEL)
        deadline = wc._exact(data.get("request_deadline_s", DEFAULT_DEADLINE_S), "request_deadline_s", positive=True)
        # Placeholders stand in for what only the server and the model file can say; the reader checks the rest.
        skeleton(data, {"label": "placeholder", "sha256": "0" * 64, "size_bytes": 1}, "placeholder",
                 wc.MAX_CONCURRENCY, wc.MAX_CONTEXT_TOKENS)
    except InputError as exc:
        raise Stop(EXIT_USAGE, "Invalid plan file: %s." % exc) from None
    return {"labels": dict(labels), "limits": data["limits"], "plan": data["plan"], "deadline_s": float(deadline)}


def skeleton(plan: Dict[str, Any], model: Dict[str, Any], runtime: str, slots: int, context: int) -> Dict[str, Any]:
    """A session with no waves yet, validated by the reader. Raises InputError exactly where the reader would,
    including a plan whose prompt plus reply cannot fit the context one slot holds."""
    session = {"format": wc.FORMAT, "synthetic": False, "model": dict(model),
               "conditions": {"machine": plan["labels"]["machine"], "runtime": runtime,
                              "backend": plan["labels"]["backend"], "generation": plan["labels"]["generation"],
                              "server_slots": slots, "observed_context_per_sequence_tokens": context},
               "limits": plan["limits"], "plan": plan["plan"], "waves": []}
    wc.validate(session)
    return session


def wave_order(plan: Dict[str, Any]) -> List[Tuple[Dict[str, Any], int]]:
    """Every (series, level) in the order it runs: whole rounds, so no level runs as one late block."""
    return [(series, level) for _ in range(plan["waves_per_level"]) for series in plan["series"]
            for level in series["concurrency"]]


# --------------------------------------------------------------------------------------------------------------------
# Talking to the server


def parse_endpoint(endpoint: str) -> Tuple[str, int, List[str]]:
    """Host, port and the loopback addresses to connect to, for a plain-HTTP loopback endpoint. Any other host is
    refused before a socket is opened."""
    try:
        parsed = parse_local_endpoint(endpoint)
    except ObservedRuntimeError as exc:
        if exc.args and exc.args[0] == "non_loopback_endpoint":
            raise Stop(EXIT_USAGE, "Refused: the endpoint is not a loopback address. This recorder only drives a "
                                   "server on this machine (127.0.0.1, localhost or ::1).") from None
        raise Stop(EXIT_USAGE, "Refused: the endpoint must look like http://127.0.0.1:PORT.") from None
    if parsed.scheme != "http" or parsed.base_path:
        raise Stop(EXIT_USAGE, "Refused: the endpoint must be plain http with no path, like http://127.0.0.1:PORT.")
    return parsed.host, parsed.port, loopback_addresses(parsed.host)


def _is_loopback(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return ip.packed[0] == 127 if ip.version == 4 else ip == ipaddress.IPv6Address("::1")


def loopback_addresses(host: str) -> List[str]:
    """The literal addresses every connection of the run goes to. A name (localhost) is resolved here, once; every
    address it gives must be loopback, and the name is never resolved again."""
    if _is_loopback(host):
        return [host]
    try:
        found = [info[4][0] for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]
    except OSError:
        found = []
    addresses = list(dict.fromkeys(found))
    if not addresses or not all(_is_loopback(address) for address in addresses):
        raise Stop(EXIT_USAGE, "Refused: the endpoint is not a loopback address. This recorder only drives a "
                               "server on this machine (127.0.0.1, localhost or ::1).")
    return addresses


class _Pinned(http.client.HTTPConnection):
    """A connection that goes to fixed literal addresses. The host is used for the Host header only."""

    def __init__(self, host: str, port: int, addresses: List[str], timeout: float):
        super().__init__(host, port, timeout=timeout)
        self.addresses = addresses

    def connect(self) -> None:
        error: OSError = OSError("no address")
        for address in self.addresses:
            try:
                self.sock = socket.create_connection((address, self.port), self.timeout)
            except OSError as exc:
                error = exc
                continue
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # as http.client does
            return
        raise error


class Server:
    """Direct connections to one loopback host and port. http.client never consults proxy settings."""

    def __init__(self, host: str, port: int, addresses: Optional[List[str]] = None):
        self.host, self.port = host, port
        self.addresses = loopback_addresses(host) if addresses is None else addresses

    def connection(self, timeout: float) -> http.client.HTTPConnection:
        """A new, not yet connected connection to the addresses validated at the start."""
        return _Pinned(self.host, self.port, self.addresses, timeout)

    def call(self, method: str, path: str, body: Any = None, timeout: float = CONTROL_TIMEOUT_S) -> Any:
        """One JSON exchange outside the timed waves. Raises OSError or ValueError when it cannot be used."""
        conn = self.connection(timeout)
        try:
            payload = None if body is None else json.dumps(body).encode()
            conn.request(method, path, payload, {"Content-Type": "application/json", "Connection": "close"})
            response = conn.getresponse()
            raw = response.read(MAX_CONTROL_BYTES + 1)
            if response.status != 200 or len(raw) > MAX_CONTROL_BYTES:
                raise ValueError("unusable reply")
            return json.loads(raw.decode("utf-8"))
        except http.client.HTTPException:
            raise ValueError("unusable reply") from None
        finally:
            conn.close()


def _count(value: Any, low: int = 0) -> Optional[int]:
    return value if type(value) is int and low <= value <= wc.MAX_CONTEXT_TOKENS else None


def read_report(server: Server) -> Dict[str, Any]:
    """What the server says about itself: build, model path, slot count and the context each slot holds."""
    try:
        props, slots = server.call("GET", "/props"), server.call("GET", "/slots")
    except (OSError, ValueError):
        raise Stop(EXIT_SERVER, "The server did not answer /props and /slots with a usable report. Is a llama-server "
                                "running on that port, with its slots endpoint enabled?") from None
    total = _count(props.get("total_slots"), 1) if isinstance(props, dict) else None
    contexts = [_count(s.get("n_ctx"), 1) if isinstance(s, dict) else None for s in slots] \
        if isinstance(slots, list) else []
    if total is None or total > wc.MAX_CONCURRENCY or len(contexts) != total or None in contexts:
        raise Stop(EXIT_SERVER, "The server's report does not give a slot count and a context size for every slot.")
    if len(set(contexts)) != 1:
        raise Stop(EXIT_SERVER, "The server reports slots with different context sizes; one session records one.")
    build, path = props.get("build_info"), props.get("model_path")
    if not isinstance(build, str) or not SAFE.fullmatch(RUNTIME_PREFIX + build):
        raise Stop(EXIT_SERVER, "The server did not report a usable build name.")
    if not isinstance(path, str) or not path or len(path) > 4096:
        raise Stop(EXIT_SERVER, "The server did not report which model file it loaded, so nothing can be checked "
                                "against the model file given here.")
    return {"runtime": RUNTIME_PREFIX + build, "model_path": path, "slots": total, "context": contexts[0],
            "busy": sum(isinstance(s, dict) and s.get("is_processing") is True for s in slots)}


def trained_context(server: Server) -> Optional[int]:
    """The trained context the server reports for its loaded model, when it reports one."""
    try:
        return _count(server.call("GET", "/v1/models")["data"][0]["meta"]["n_ctx_train"], 1)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def check_served_model(report: Dict[str, Any], served_trained: Optional[int], model_file: str,
                       gguf: Dict[str, Any]) -> List[str]:
    """Compare the server's report with the model file. Returns what was compared; raises Stop on a difference.

    The server reports a path and a few header values, never a digest, so this cannot prove the bytes in the
    server's memory are the hashed file. It refuses what it can see is different."""
    checked = ["file name"]
    path = report["model_path"]
    if os.path.basename(path.replace("\\", "/")) != os.path.basename(model_file):
        raise Stop(EXIT_SERVER, "Refused: the server reports a model file with a different name than --model-file.")
    if os.path.isabs(path) and os.path.exists(path):
        if not os.path.samefile(path, model_file):
            raise Stop(EXIT_SERVER, "Refused: the server's model path is a different file than --model-file.")
        checked.append("same file on disk")
    if served_trained is not None and gguf.get("context_length") is not None:
        if served_trained != gguf["context_length"]:
            raise Stop(EXIT_SERVER, "Refused: the server's model reports a different trained context than "
                                    "--model-file.")
        checked.append("trained context")
    return checked


def token_pool(server: Server) -> List[int]:
    """Distinct ids of ordinary word tokens, from the server's own tokenizer."""
    try:
        tokens = server.call("POST", "/tokenize", {"content": WORDS, "add_special": False})["tokens"]
    except (OSError, ValueError, KeyError, TypeError):
        raise Stop(EXIT_SERVER, "The server did not tokenize the built-in word list, so exact prompts cannot be "
                                "built.") from None
    if not isinstance(tokens, list) or any(_count(t) is None for t in tokens):
        raise Stop(EXIT_SERVER, "The server's tokenizer reply was not a list of token ids.")
    pool = sorted(set(tokens))
    if len(pool) < MIN_POOL:
        raise Stop(EXIT_SERVER, "The server's tokenizer gave fewer than %d distinct tokens for the built-in word "
                                "list." % MIN_POOL)
    return pool


def drain(server: Server, clock: Clock, sleep: Callable[[float], None] = time.sleep) -> None:
    """Wait until the server reports no slot at work, so one wave never runs into the next."""
    start = clock()
    while True:
        if read_report(server)["busy"] == 0:
            return
        if clock() - start > DRAIN_TIMEOUT_S:
            raise Stop(EXIT_SERVER, "The server still reported busy slots %d s after a wave ended." % DRAIN_TIMEOUT_S)
        sleep(DRAIN_POLL_S)


# --------------------------------------------------------------------------------------------------------------------
# Prompts: token ids only


class Prompts:
    """Builds token-id prompts of an exact length from the pool. Nothing here is text."""

    def __init__(self, pool: List[int], rng: random.Random):
        self.pool, self.rng = pool, rng
        self.primer, self.starts = pool[0], pool[1:]
        self.prefixes: Dict[int, List[int]] = {}
        self.turn = 0

    def tokens(self, n: int) -> List[int]:
        """n tokens drawn at random from the pool."""
        return [self.rng.choice(self.pool) for _ in range(n)]

    def prefix(self, series: Dict[str, Any]) -> List[int]:
        """The shared prefix of one reuse series, the same for every wave of the session."""
        key = series["context_tokens"]
        if key not in self.prefixes:
            self.prefixes[key] = self.tokens(series["shared_prefix_tokens"])
        return self.prefixes[key]

    def wave(self, series: Dict[str, Any], level: int) -> List[List[int]]:
        """One prompt per request. A reuse prompt is the shared prefix plus a continuation whose first token differs
        from every other request of the wave and from the priming request, so no slot can hold more than the prefix
        in common with it."""
        if series["cache"] == "cold":
            return [self.tokens(series["context_tokens"]) for _ in range(level)]
        prompts = []
        for _ in range(level):
            first = self.starts[self.turn % len(self.starts)]
            self.turn += 1
            rest = self.tokens(series["context_tokens"] - series["shared_prefix_tokens"] - 1)
            prompts.append(self.prefix(series) + [first] + rest)
        return prompts


def request_body(prompt: List[int], output_tokens: int, reuse: bool, slot: Optional[int] = None) -> bytes:
    """A /completion request for exactly `output_tokens` reply tokens: a fixed count that ignores end-of-sequence."""
    body: Dict[str, Any] = {"prompt": prompt, "n_predict": output_tokens, "ignore_eos": True, "cache_prompt": reuse,
                            "stream": slot is None}
    if slot is not None:
        body["id_slot"] = slot
    return json.dumps(body).encode()


def prime(server: Server, prompts: Prompts, series: Dict[str, Any], slots: int) -> None:
    """Make every slot hold the shared prefix. Untimed and not part of a wave. Each slot is addressed by id and must
    confirm it processed or already held the whole priming prompt."""
    prompt = prompts.prefix(series) + [prompts.primer]
    for slot in range(slots):
        conn = server.connection(PRIME_TIMEOUT_S)
        try:
            conn.request("POST", "/completion", request_body(prompt, 1, True, slot),
                         {"Content-Type": "application/json", "Connection": "close"})
            response = conn.getresponse()
            reply = json.loads(response.read(MAX_CONTROL_BYTES).decode("utf-8")) if response.status == 200 else None
        except (OSError, ValueError, http.client.HTTPException):
            reply = None
        finally:
            conn.close()
        counts = _counts(reply.get("timings")) if isinstance(reply, dict) else None
        if counts is None or reply.get("id_slot") != slot or counts[0] + counts[1] != len(prompt):
            raise Stop(EXIT_SERVER, "A slot could not be primed with the shared prefix, so the reuse condition could "
                                    "not be set up.")


# --------------------------------------------------------------------------------------------------------------------
# One timed request and one wave


def _counts(timings: Any) -> Optional[Tuple[int, int, int]]:
    """(prompt_n, cache_n, predicted_n) exactly as the server reported them, or None when any is missing."""
    if not isinstance(timings, dict):
        return None
    values = tuple(_count(timings.get(key)) for key in ("prompt_n", "cache_n", "predicted_n"))
    return None if None in values else values  # type: ignore[return-value]


def _event(line: bytes) -> Optional[Dict[str, Any]]:
    """The JSON object of one `data:` line of the stream; None for blank lines and anything else. A line that cannot
    be parsed, for whatever reason (not JSON, not UTF-8, nested too deeply), is a malformed event."""
    if not line.startswith(b"data:"):
        return None
    try:
        event = json.loads(line[5:].decode("utf-8"))
    except Exception:  # noqa: BLE001 - ValueError, RecursionError, MemoryError: all the same malformed event
        return {"error": True}
    return event if isinstance(event, dict) else {"error": True}


class TimedRequest:
    """One prepared request: connected before the wave, sent at the wave's release, stamped chunk by chunk."""

    def __init__(self, server: Server, body: bytes, deadline: float):
        self.body, self.deadline = body, deadline
        self.conn = server.connection(deadline)
        self.sock: Optional[socket.socket] = None
        self.result: Dict[str, Any] = {}
        try:
            self.conn.connect()
            self.sock = self.conn.sock
        except OSError:
            self.sock = None  # reported as a failed request when the wave is sent

    def cut(self) -> None:
        """End the exchange from outside once the deadline has passed; the blocked read then returns."""
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def run(self, release: threading.Barrier, clock: Clock, origin: List[float]) -> None:
        """Wait for the release, send, and read the stream. Times are seconds since the wave's intended send."""
        try:
            release.wait()
        except threading.BrokenBarrierError:  # the wave was abandoned before its release: nothing was sent
            self.conn.close()
            return

        def now() -> float:
            return clock() - origin[0]

        attempt = now()
        try:
            if self.sock is None:
                raise OSError("not connected")
            self.conn.request("POST", "/completion", self.body,
                              {"Content-Type": "application/json", "Connection": "close"})
            self.result = {"dispatch": now()}
            self.result.update(self._read(now))
        except Exception:  # noqa: BLE001 - whatever went wrong, the request failed and the wave still completes
            self.result = {"dispatch": self.result.get("dispatch", attempt), "outcome": "failed", "end": now()}
        finally:
            self.conn.close()

    def _read(self, now: Callable[[], float]) -> Dict[str, Any]:
        first: Optional[float] = None
        counts = None
        done: Optional[float] = None
        try:
            response = self.conn.getresponse()
            while response.status == 200:
                line = response.readline(MAX_LINE_BYTES)
                stamp = now()  # before any parsing: the chunk's arrival
                if not line or stamp > self.deadline:
                    break
                event = _event(line)
                if event is None:
                    continue
                if "error" in event:
                    break
                if first is None and visible(event.get("content")):
                    first = stamp
                if event.get("stop") is True:
                    done, counts = stamp, _counts(event.get("timings"))
                    break
        except (OSError, http.client.HTTPException):
            pass
        end = now()
        if done is None:
            return {"outcome": "timeout" if end >= self.deadline else "failed", "end": end}
        if first is None:
            return {"outcome": "no_visible_text", "end": done}
        if counts is None or counts[2] < 1:
            return {"outcome": "failed", "end": done}  # no counts to copy: never estimated, never completed
        return {"outcome": "completed", "first": first, "done": done, "counts": counts}


def _second(value: float) -> float:
    return round(max(value, 0.0), 6)


def _entry(number: int, result: Dict[str, Any]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"id": number, "dispatch_at_s": _second(result["dispatch"]), "outcome": result["outcome"]}
    if result["outcome"] == "completed":
        processed, reused, predicted = result["counts"]
        entry.update(first_visible_at_s=_second(result["first"]), done_at_s=_second(result["done"]),
                     prompt_processed=processed, prompt_reused=reused, output_tokens=predicted)
    else:
        entry["end_at_s"] = max(_second(result["end"]), entry["dispatch_at_s"])
    return entry


def run_wave(server: Server, bodies: List[bytes], deadline: float, clock: Clock) -> List[Dict[str, Any]]:
    """Send one wave as an open-loop burst and return its requests in dispatch order.

    Every request is connected and encoded first. All of them are then released at one instant, which is second 0
    of the wave's clock and its intended send time. The deadline also runs from that instant.

    If the wave is abandoned (an interrupt, a thread that cannot start), parked requests are let go unsent and every
    socket is cut before the exception goes on."""
    requests: List[TimedRequest] = []
    release = threading.Barrier(len(bodies) + 1)
    origin = [0.0]
    started: List[threading.Thread] = []
    finished = False
    try:
        for body in bodies:
            requests.append(TimedRequest(server, body, deadline))
        for request in requests:
            thread = threading.Thread(target=request.run, args=(release, clock, origin), daemon=True)
            thread.start()
            started.append(thread)
        while release.n_waiting < len(requests):
            time.sleep(0.0005)  # until every request is parked at the release
        origin[0] = clock()
        release.wait()
        for thread in started:
            thread.join(max(0.0, origin[0] + deadline - clock()))
        for request in requests:
            request.cut()  # only requests still open are affected
        for thread in started:
            thread.join()
        finished = True
    finally:
        if not finished:
            release.abort()
            for request in requests:
                request.cut()
            for thread in started:
                thread.join(ABANDON_JOIN_S)
            for request in requests[len(started):]:
                request.conn.close()  # no thread was started to close it
    ordered = sorted((r.result for r in requests), key=lambda result: result["dispatch"])
    return [_entry(number, result) for number, result in enumerate(ordered, 1)]


# --------------------------------------------------------------------------------------------------------------------
# The session


class Recorder:
    """Runs the planned waves against one server through an injected clock and machine-state sampler."""

    def __init__(self, server: Server, plan: Dict[str, Any], clock: Clock = time.monotonic,
                 sample: Optional[Sample] = None, rng: Optional[random.Random] = None):
        self.server, self.plan, self.clock = server, plan, clock
        self.sample = sample or (lambda stage, where: capture_machine_state())
        self.rng = rng or random.Random()
        self.checkpoints: List[Dict[str, Any]] = []
        self.checked: List[str] = []

    def ready(self, stage: str, **where: Any) -> None:
        """One readiness checkpoint. Warning or critical pressure stops the run; unknown samples are only counted."""
        try:
            state = self.sample(stage, dict(where))
        except Exception:  # noqa: BLE001 - an unreadable sample is unknown, never a pass or a crash
            state = None
        checkpoint = assess_readiness(state, stage, self.checkpoints[-1] if self.checkpoints else None)
        self.checkpoints.append(checkpoint)
        if checkpoint["pressure"] == "elevated":
            before = "hashing the model file" if stage == "before_hashing" else "wave %d" % where["wave"]
            raise Stop(EXIT_DEFERRED, "Deferred: %s memory pressure before %s. Nothing more was sent and nothing was "
                                      "written." % (checkpoint["level"], before))

    def identify(self, model_file: str) -> Dict[str, Any]:
        """Hash the model file, read the server's report and refuse a server that reports another model."""
        self.ready("before_hashing")
        try:
            gguf = read_gguf_bench_metadata(model_file)
            digest, size = sha256_file(model_file)
        except (OSError, BenchError):
            raise Stop(EXIT_USAGE, "Refused: --model-file could not be read as a GGUF model file.") from None
        report = read_report(self.server)
        self.checked = check_served_model(report, trained_context(self.server), model_file, gguf)
        label = self.plan["labels"].get("model") or re.sub(r"[^A-Za-z0-9 ._+()\-]", "-",
                                                           os.path.basename(model_file))[:60] or "model"
        declared = self.plan["labels"].get("runtime")
        if declared is not None and declared != report["runtime"]:
            raise Stop(EXIT_SERVER, "Refused: the plan names a different runtime than the server reports.")
        return {"model": {"label": label, "sha256": digest, "size_bytes": size}, "report": report}

    def run(self, model_file: str) -> Dict[str, Any]:
        """Record every planned wave. Returns the session; raises Stop, with nothing to write, when it cannot."""
        identity = self.identify(model_file)
        model, report = identity["model"], identity["report"]
        try:
            session = skeleton(self.plan, model, report["runtime"], report["slots"], report["context"])
        except InputError as exc:
            raise Stop(EXIT_USAGE, "Refused: the plan does not fit this server: %s." % exc) from None
        plan = self.plan["plan"]
        prompts = Prompts(token_pool(self.server), self.rng)
        top = max([max(s["concurrency"]) for s in plan["series"] if s["cache"] == "reuse"] or [0])
        if top > len(prompts.starts):
            raise Stop(EXIT_USAGE, "Refused: a reuse level of %d needs more distinct word tokens than this server's "
                                   "tokenizer gave for the built-in word list (%d)." % (top, len(prompts.starts)))
        for number, (series, level) in enumerate(wave_order(plan), 1):
            self.ready("before_measurement", wave=number)
            self._same_server(report, number)
            drain(self.server, self.clock)
            reuse = series["cache"] == "reuse"
            if reuse:
                prime(self.server, prompts, series, report["slots"])
            bodies = [request_body(p, plan["output_tokens"], reuse) for p in prompts.wave(series, level)]
            requests = run_wave(self.server, bodies, self.plan["deadline_s"], self.clock)
            session["waves"].append({"wave": number, "context_tokens": series["context_tokens"],
                                     "cache": series["cache"], "concurrency": level, "served_sha256": model["sha256"],
                                     "runtime": report["runtime"], "send_at_s": 0.0, "requests": requests})
            self._same_server(report, number, after=True)
        try:
            wc.validate(wc.load(encode(session)))  # what the reader accepts, or nothing is written
        except InputError as exc:
            raise Stop(EXIT_SERVER, "The recorded session would be rejected by the reader (%s). Nothing was "
                                    "written." % exc) from None
        return session

    def _same_server(self, first: Dict[str, Any], wave: int, after: bool = False) -> None:
        """Before and after every wave the server must still give the report the session declares."""
        when = "after" if after else "before"
        try:
            now = read_report(self.server)
        except Stop:
            raise Stop(EXIT_SERVER, "The server stopped answering with a usable report %s wave %d. A session cut "
                                    "short is not written, because the requests that failed with it would read as a "
                                    "missed limit."
                       % (when, wave)) from None
        if any(now[key] != first[key] for key in ("runtime", "model_path", "slots", "context")):
            raise Stop(EXIT_SERVER, "The server's report changed %s wave %d (build, model, slots or context). "
                                    "Nothing was written." % (when, wave))


def encode(session: Dict[str, Any]) -> bytes:
    """The session file's bytes."""
    return (json.dumps(session, indent=1, allow_nan=False) + "\n").encode()


# --------------------------------------------------------------------------------------------------------------------
# Command line


def summary(session: Dict[str, Any], recorder: Recorder) -> str:
    """Counts only: what was recorded, what was checked and what the counts say. Never a wait or a verdict."""
    plan, cond = wc.validate(session)["plan"], session["conditions"]
    requests = [(w, r) for w in session["waves"] for r in w["requests"]]
    done = [(w, r) for w, r in requests if r["outcome"] == "completed"]
    lines = ["Recorded %d waves (%d requests) from a running llama-server on a loopback address."
             % (len(session["waves"]), len(requests)),
             "Server report: %s, %d slots, %d context tokens per slot." % (
                 cond["runtime"], cond["server_slots"], cond["observed_context_per_sequence_tokens"]),
             "Model file: sha256 %s..., %d bytes. Compared with the server's report: %s. The server reports no "
             "digest, so the bytes it loaded were not verified." % (
                 session["model"]["sha256"][:12], session["model"]["size_bytes"], ", ".join(recorder.checked)),
             "Requests: %d completed, %s." % (len(done), ", ".join(
                 "%d %s" % (sum(r["outcome"] == kind for _, r in requests), wc.OUTCOME_TEXT[kind])
                 for kind in wc.FAILURES))]
    if any(r["outcome"] == "failed" for _, r in requests):
        lines.append("Why a request ended in an error is not recorded. The server's own log says, for example a "
                     "context shared between slots that ran out.")
    wrong = sum(r["prompt_processed"] + r["prompt_reused"] != w["context_tokens"]
                or r["output_tokens"] != plan["output_tokens"] for w, r in done)
    lines.append("Server token counts differed from the planned prompt or reply size in %d of %d completed requests."
                 % (wrong, len(done)))
    for series in plan["series"]:
        mine = [r for w, r in done if (w["context_tokens"], w["cache"]) == (series["context_tokens"], series["cache"])]
        unconfirmed = sum(not wc.cache_confirmed(series, {"reused": r["prompt_reused"]}) for r in mine)
        what = ("cold, nothing reused" if series["cache"] == "cold"
                else "reuse of the whole %d-token prefix" % series["shared_prefix_tokens"])
        lines.append("%s %d-token prompts: the server's counts did not confirm %s in %d of %d completed requests."
                     % (series["cache"].capitalize(), series["context_tokens"], what, unconfirmed, len(mine)))
    states = [c["pressure"] for c in recorder.checkpoints]
    lines.append("Readiness: memory pressure normal at %d of %d checks; %d could not be read or are not monitored on "
                 "this system." % (states.count("normal"), len(states),
                                   sum(s in ("unknown", "not_monitored") for s in states)))
    lines.append("Read it with: python -m infergrade.workload_capacity <your output file>")
    return "\n".join(lines)


def _output_directory_refusal(out: str) -> Optional[str]:
    """Why the output file could not be created in its directory, or None. Creates nothing."""
    parent = os.path.dirname(out) or os.curdir
    if not os.path.exists(parent):
        return "Refused: the output file's directory does not exist."
    if not os.path.isdir(parent):
        return "Refused: the output file's parent is not a directory."
    if not os.access(parent, os.W_OK | os.X_OK):
        return "Refused: the output file's directory is not writable."
    return None


def _write_new(path: str, data: bytes) -> None:
    """Create the file, which must not exist, and write all of it. A file this call created is removed again when
    the write fails, so a failure leaves nothing behind and does not block a retry."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
    except BaseException:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            raise Stop(EXIT_USAGE, "The output file could not be written, and the partial file could not be removed. "
                                   "Remove it before recording again.") from None
        raise


def record(endpoint: str, model_file: str, plan_file: str, out: str, clock: Clock = time.monotonic,
           sample: Optional[Sample] = None, rng: Optional[random.Random] = None) -> str:
    """Record one session and write it to a new file. Returns the summary; raises Stop when nothing was written."""
    if os.path.lexists(out):
        raise Stop(EXIT_USAGE, "Refused: the output file already exists. Nothing was recorded or written.")
    refusal = _output_directory_refusal(out)
    if refusal:
        raise Stop(EXIT_USAGE, refusal + " Nothing was recorded or written.")
    host, port, addresses = parse_endpoint(endpoint)
    try:
        with open(plan_file, "rb") as handle:
            raw = handle.read(wc.MAX_BYTES + 1)
    except OSError:
        raise Stop(EXIT_USAGE, "The plan file could not be read.") from None
    recorder = Recorder(Server(host, port, addresses), read_plan(raw), clock, sample, rng)
    session = recorder.run(model_file)
    try:
        _write_new(out, encode(session))
    except OSError:
        raise Stop(EXIT_USAGE, "The output file could not be written. Nothing was written.") from None
    return summary(session, recorder)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infergrade.workload_capacity_recorder",
        description="[experimental] Record waves of simultaneous requests from a llama-server you already started on "
                    "a loopback address, for python -m infergrade.workload_capacity. It never starts or configures "
                    "a server and never stores prompt or answer text.")
    parser.add_argument("--endpoint", required=True, help="the running server, like http://127.0.0.1:8080")
    parser.add_argument("--model-file", required=True, help="the GGUF file that server was started with")
    parser.add_argument("--plan", required=True, help="plan JSON: labels, limits and plan, declared before measuring")
    parser.add_argument("--out", required=True, help="a new session JSON file to create (never overwritten)")
    args = parser.parse_args(argv)
    try:
        text = record(args.endpoint, args.model_file, args.plan, args.out)
    except Stop as stop:
        print(stop.reason, file=sys.stderr)
        return stop.status
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
