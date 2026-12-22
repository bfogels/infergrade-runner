"""Experimental: record a document-chat timing session from two real model files on this machine.

The real driver for ``infergrade.file_choice_recorder``. It reuses that recorder's schedule and decisions unchanged
(blocks AB, BA, BA, AB; a fresh load per turn; a readiness check before hashing, every load and every request; no
session at all when a run stops after both models have results; a withheld reason instead of a number) and supplies
what the scripted fake stood in for:

- it starts one ``llama-server`` per turn on a loopback port with one slot, waits until it answers, and stops it
  after the follow-up;
- it checks what each server reports (build, model file, slot count, context) before any request is timed;
- it sends exact token-id prompts: a first question from an empty slot, then a follow-up that keeps the document
  prefix unchanged, and requires the server's own counts to be exactly the planned ones (nothing reused, then the
  whole document reused). The raw counts are kept and printed in the summary, never written to the session.

    python -m infergrade.file_choice_live --model-a A.gguf --model-b B.gguf --machine "MacBook Pro M1 Pro 16GB" \\
        --backend metal --out SESSION.json
    python -m infergrade.file_choice SESSION.json

The session says ``"synthetic": false``: the waits are local measurements. The prompts are synthetic (random
ordinary word tokens), so this measures how long a person waits for the first visible text with a document of
that size, never what the text says. Answer quality stays unknown. Not a top-level CLI command, not a Runner
contract or schema, and no Hub or upload path.

Exit status: 0 session written (including deferred and withheld results), 2 usage error or refused output file,
75 memory pressure before hashing or after both models had results (nothing written), 1 a failed load after both
models had results (nothing written), 130 interrupted, 128 + N stopped by signal N (SIGTERM, SIGHUP); in both the
running server is stopped first and nothing is written.
Every check and limit is documented in docs/file_choice_live.md.
"""
import argparse
import hashlib
import http.client
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from infergrade import file_choice
from infergrade import file_choice_recorder as fcr
from infergrade import workload_capacity_recorder as wave
from infergrade.speed_bench import (EXIT_DEFERRED, BenchError, capture_machine_state, read_gguf_bench_metadata,
                                    sha256_file)

SERVER = "llama-server"
OUTPUT_TOKENS = 32
DEFAULT_CONTEXT_TOKENS = 4096
DEFAULT_GPU_LAYERS = 99
HEALTH_POLL_S = 0.05
HEALTH_TIMEOUT_S = 2.0
STOP_WAIT_S = 15.0
EXIT_USAGE = 2
RUNTIME_UNKNOWN = "not reported"
DOCUMENT_TOKENS = fcr.PLAN["follow_up"]["max_reuse"]
WORKLOAD = "synthetic document %d tokens of random word tokens" % DOCUMENT_TOKENS
SAMPLING_SEED = 1
TEMPLATE_PREFIX = "raw token ids pool "
TEMPLATE_UNREAD = TEMPLATE_PREFIX + "not read"
# What the server must report for each request, exactly: (prompt tokens processed, prompt tokens reused). The prompts
# are built so the follow-up has the whole document, and nothing more, in common with what the slot holds.
EXPECTED_COUNTS = {"first_question": (fcr.PLAN["first_question"]["tokens"], 0),
                   "follow_up": (fcr.PLAN["follow_up"]["tokens"] - DOCUMENT_TOKENS, DOCUMENT_TOKENS)}
EXIT_INTERRUPTED = 130

Event = Tuple[Any, ...]


def tool_environment() -> Dict[str, str]:
    """The caller's environment without llama.cpp's and ggml's own variables, which could change an unrecorded
    setting (offload, device, threads, context) between the two models."""
    return {key: value for key, value in os.environ.items() if not key.upper().startswith(("LLAMA_", "GGML_"))}


def generation(gpu_layers: int) -> str:
    """The generation condition: everything about a request and its server that the other conditions do not say."""
    return "fixed %d tokens temperature 0 seed %d gpu-layers %d" % (OUTPUT_TOKENS, SAMPLING_SEED, gpu_layers)


def pool_template(pool: List[int]) -> str:
    """The template condition of one model: a short name for the exact token pool its prompts were drawn from, so
    two models whose tokenizers gave different pools are disclosed as differing."""
    return TEMPLATE_PREFIX + hashlib.sha256(",".join(str(token) for token in pool).encode()).hexdigest()[:8]


def file_stamp(path: str) -> Tuple[int, int, int]:
    """Size, modification time and inode: what must stay the same from hashing to the last load."""
    status = os.stat(path)
    return status.st_size, status.st_mtime_ns, status.st_ino


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def build_prompts(pool: List[int], rng: random.Random) -> Dict[str, List[int]]:
    """The two exact prompts of one turn: the same document prefix, then two different continuations.

    The follow-up's first token after the document differs from the first question's, so the slot can hold no more
    than the document in common with it and the reuse the server reports is the document's.
    """
    first_plan, follow_plan = fcr.PLAN["first_question"], fcr.PLAN["follow_up"]
    document = [rng.choice(pool) for _ in range(DOCUMENT_TOKENS)]
    question = [rng.choice(pool) for _ in range(first_plan["tokens"] - DOCUMENT_TOKENS)]
    follow = [rng.choice(pool) for _ in range(follow_plan["tokens"] - DOCUMENT_TOKENS)]
    follow[0] = next(token for token in pool if token != question[0])
    return {"first_question": document + question, "follow_up": document + follow}


class LiveDriver:
    """load / request / unload for ``file_choice_recorder.Recorder``, against real llama-server processes.

    One server runs at a time, on 127.0.0.1 only. ``models`` maps each key to its path, GGUF header values and
    the file stamp taken when it was hashed. ``conditions`` maps each key to that model's own conditions dict: the
    driver fills the runtime the first server reports into all of them, refuses a later server that reports
    another, and fills each model's template with the name of its own token pool.
    """

    def __init__(self, server_path: str, models: Dict[str, Dict[str, Any]], port: int, context_tokens: int,
                 gpu_layers: int, conditions: Dict[str, Dict[str, Any]], clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, popen: Callable[..., Any] = subprocess.Popen,
                 seed: int = 20261217, request_deadline_s: float = fcr.REQUEST_DEADLINE_S):
        self.server_path, self.models, self.port = server_path, models, port
        self.context_tokens, self.gpu_layers, self.conditions = context_tokens, gpu_layers, conditions
        self.clock, self.sleep, self.popen, self.seed = clock, sleep, popen, seed
        self.request_deadline_s = request_deadline_s
        self.server = wave.Server("127.0.0.1", port, ["127.0.0.1"])
        self.process: Any = None
        self.prompts: Dict[str, List[int]] = {}
        self.failure: Optional[str] = None
        self.checked: Optional[List[str]] = None  # what was compared on every load so far; None before the first
        self.counts: List[Dict[str, Any]] = []    # the server's raw counts for every request that completed
        self.loads = 0

    def command(self, path: str) -> List[str]:
        return [self.server_path, "-m", path, "--host", "127.0.0.1", "--port", str(self.port), "-np", "1",
                "-c", str(self.context_tokens), "-ngl", str(self.gpu_layers), "--cache-ram", "0", "--slots"]

    def _healthy(self) -> bool:
        try:
            self.server.call("GET", "/health", timeout=HEALTH_TIMEOUT_S)
            return True
        except (OSError, ValueError):
            return False

    def _listening(self) -> bool:
        """Whether anything accepts connections on the port right now."""
        try:
            socket.create_connection(("127.0.0.1", self.port), HEALTH_TIMEOUT_S).close()
            return True
        except OSError:
            return False

    def _verify(self, key: str) -> None:
        """Refuse a server that is not the one this turn asked for. Raises wave.Stop with the reason."""
        model = self.models[key]
        report = wave.read_report(self.server)
        if report["slots"] != 1 or report["context"] != self.context_tokens:
            raise wave.Stop(wave.EXIT_SERVER, "the server reports %d slot(s) of %d tokens, not 1 of %d"
                            % (report["slots"], report["context"], self.context_tokens))
        checked = wave.check_served_model(report, wave.trained_context(self.server), model["path"], model["gguf"])
        known = self.conditions[key]["runtime"]
        if known != RUNTIME_UNKNOWN and known != report["runtime"]:
            raise wave.Stop(wave.EXIT_SERVER, "the server reports a different build than the first load did")
        pool = wave.token_pool(self.server)
        self.prompts = build_prompts(pool, random.Random(self.seed))
        for conditions in self.conditions.values():
            conditions["runtime"] = report["runtime"]
        self.conditions[key]["template"] = pool_template(pool)
        # Only a check that every load could make is reported as made.
        self.checked = checked if self.checked is None else [name for name in self.checked if name in checked]

    def _own_server_running(self) -> bool:
        """Whether the process this driver started is still running. An answer on the port after it exited comes
        from something else."""
        return self.process is not None and self.process.poll() is None

    def load(self, key: str, block: int) -> Iterator[Event]:
        """Start a server for this model and yield ("ready",) once it answers and reports what was asked for."""
        self.unload(key)
        start = self.clock()
        try:
            unchanged = file_stamp(self.models[key]["path"]) == self.models[key]["stamp"]
        except OSError:
            unchanged = False
        if not unchanged:
            self.failure = "the model file changed after it was hashed, so no server was started"
            yield ("error",)
            return
        if self._listening():
            # Whatever answers there was not started by this turn: its replies would be timed as this model's.
            self.failure = "something else is already listening on the port, so no server was started"
            yield ("error",)
            return
        try:
            self.process = self.popen(self.command(self.models[key]["path"]), stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=tool_environment())
        except OSError as exc:
            self.failure = "the server could not be started (%s)" % exc.__class__.__name__
            yield ("error",)
            return
        self.loads += 1
        while True:
            healthy = self._healthy()
            # Checked even when something answers: an answer after this process exited is not from this process.
            if self.process.poll() is not None:
                self.failure = "the server exited while loading (status %s)" % self.process.returncode
                yield ("error",)
                return
            if healthy:
                break
            if self.clock() - start > fcr.LOAD_DEADLINE_S:
                self.failure = "the server did not answer within %d s" % fcr.LOAD_DEADLINE_S
                yield ("error",)
                return
            self.sleep(HEALTH_POLL_S)
        try:
            self._verify(key)
        except wave.Stop as stop:
            # The shared checks word their refusals for the wave recorder's --model-file option.
            self.failure = stop.reason.replace("--model-file", "the model file given for this model")
            yield ("error",)
            return
        if not self._own_server_running():
            self.failure = "the server exited while loading (status %s)" % self.process.returncode
            yield ("error",)
            return
        yield ("ready",)

    def request(self, key: str, block: int, step: str) -> Iterator[Event]:
        """Send one streamed request and yield its events as they arrive: content, then done with the counts.

        The counts are passed on only when they are exactly the planned ones; otherwise done carries None and the
        recorder withholds the wait as a count mismatch. Either way the raw counts are kept in ``self.counts``.
        Reading stops, with no completion, once the request deadline has passed on the driver's clock.
        """
        start = self.clock()
        body = json.dumps({"prompt": self.prompts[step], "n_predict": OUTPUT_TOKENS, "ignore_eos": True,
                           "cache_prompt": True, "stream": True, "temperature": 0, "seed": SAMPLING_SEED}).encode()
        conn = self.server.connection(self.request_deadline_s + 5.0)
        try:
            conn.request("POST", "/completion", body, {"Content-Type": "application/json", "Connection": "close"})
            response = conn.getresponse()
            if response.status != 200:
                yield ("error",)
                return
            while True:
                line = response.readline(wave.MAX_LINE_BYTES)
                if not line:
                    return  # the stream ended without a final chunk: no completion
                if self.clock() - start > self.request_deadline_s:
                    return  # whatever the server is still sending, it is too late to be a completion
                event = wave._event(line)
                if event is None:
                    continue
                if "error" in event:
                    yield ("error",)
                    return
                content = event.get("content")
                if isinstance(content, str) and content:
                    yield ("content", content)
                if event.get("stop") is True:
                    if not self._own_server_running():
                        yield ("error",)  # our server is gone: this reply came from something else on the port
                        return
                    counts = wave._counts(event.get("timings"))
                    # Exactly the planned request and nothing else: all of the prompt accounted for, the reuse the
                    # prompts were built to produce, and the reply length asked for. Otherwise no counts: withheld.
                    accepted = counts is not None and counts[:2] == EXPECTED_COUNTS[step] \
                        and counts[2] == OUTPUT_TOKENS
                    reported = counts if counts is not None else (None, None, None)
                    self.counts.append({"role": key, "block": block, "step": step, "prompt_n": reported[0],
                                        "cache_n": reported[1], "predicted_n": reported[2], "accepted": accepted})
                    yield ("done", {"prompt_n": counts[0], "cache_n": counts[1]} if accepted else None)
                    return
        except (OSError, http.client.HTTPException):
            return
        finally:
            conn.close()

    def unload(self, key: str = "") -> None:
        """Stop the server this driver started, if one is running. Never touches any other process.

        The process is forgotten only once it has stopped, so an interrupt while waiting for it cannot leave it
        running: it is killed there, and a later call still knows about it."""
        process = self.process
        if process is None:
            return
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=STOP_WAIT_S)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=STOP_WAIT_S)
        except BaseException:
            process.kill()
            raise
        self.process = None


class MeasuredRecorder(fcr.Recorder):
    """The scripted recorder's schedule and decisions, writing a measured session.

    ``file_choice_recorder.Recorder`` can only write synthetic sessions, by design and by test. This subclass is
    the one place that states otherwise, and it exists only for ``LiveDriver``: labels are not given the Synthetic
    prefix, and the finished session is marked as local measurements and checked by the reader again.
    """

    def _label(self, spec: Dict[str, Any]) -> str:  # type: ignore[override]
        return spec["label"][:60]

    def run(self, files: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        try:
            report = super().run(files)
            if report["session"] is not None:
                report["session"]["synthetic"] = False
                # A tokenizer difference is disclosed only when both tokenizers were read. With one model never
                # loaded, "read" beside "not read" would have the reader announce a difference nobody observed.
                entries = [entry["conditions"] for entry in report["session"]["files"]]
                if any(conditions.get("template") == TEMPLATE_UNREAD for conditions in entries):
                    for conditions in entries:
                        conditions["template"] = TEMPLATE_UNREAD
                file_choice.validate(file_choice.load(json.dumps(report["session"]).encode()))
        except file_choice.InputError as exc:
            raise wave.Stop(fcr.EXIT_STOPPED, "The recorded session would be rejected by the reader (%s). Nothing "
                                              "was written." % exc) from None
        return report


def _label(explicit: Optional[str], path: str) -> str:
    label = explicit if explicit is not None else re.sub(r"[^A-Za-z0-9 ._+()\-]", "-", os.path.basename(path))[:60]
    if not file_choice.LABEL.fullmatch(label or ""):
        raise wave.Stop(EXIT_USAGE, "Refused: a model label must be 1 to 60 letters, digits, spaces and . _ + ( ) -")
    if label.lower().startswith(fcr.SYNTHETIC_PREFIX.strip().lower()):  # with or without the space, in any case
        raise wave.Stop(EXIT_USAGE, "Refused: a measured model's label cannot start with 'Synthetic'. Pass "
                                    "--label-a or --label-b when the file name does.")
    return label


def _condition(value: str, name: str) -> str:
    if not isinstance(value, str) or not file_choice.SAFE.fullmatch(value):
        raise wave.Stop(EXIT_USAGE, "Refused: --%s must be 1 to 64 letters, digits, spaces and . _ + ( ) -" % name)
    return value


def record(model_a: str, model_b: str, out: str, machine: str, backend: str,
           context_tokens: int = DEFAULT_CONTEXT_TOKENS, server_path: Optional[str] = None,
           port: Optional[int] = None, gpu_layers: int = DEFAULT_GPU_LAYERS, label_a: Optional[str] = None,
           label_b: Optional[str] = None, clock: Callable[[], float] = time.monotonic,
           sample: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
           popen: Callable[..., Any] = subprocess.Popen, sleep: Callable[[float], None] = time.sleep
           ) -> Tuple[int, str]:
    """Record one session. Returns (exit status, summary text); raises wave.Stop for a refused request."""
    if os.path.lexists(out):
        raise wave.Stop(EXIT_USAGE, "Refused: the output file already exists. Nothing was recorded or written.")
    refusal = wave._output_directory_refusal(out)
    if refusal or not os.path.basename(out):
        raise wave.Stop(EXIT_USAGE, "%s Nothing was recorded or written."
                        % (refusal or "Refused: the output path names no file."))
    needed = fcr.PLAN["follow_up"]["tokens"] + OUTPUT_TOKENS
    if type(context_tokens) is not int or not needed <= context_tokens <= wave.wc.MAX_CONTEXT_TOKENS:
        raise wave.Stop(EXIT_USAGE, "Refused: --context must be an integer from %d to %d."
                        % (needed, wave.wc.MAX_CONTEXT_TOKENS))
    if type(gpu_layers) is not int or not 0 <= gpu_layers <= 10 ** 6:
        raise wave.Stop(EXIT_USAGE, "Refused: --gpu-layers must be a non-negative integer.")
    if port is not None and (type(port) is not int or not 1 <= port <= 65535):
        raise wave.Stop(EXIT_USAGE, "Refused: --port must be an integer from 1 to 65535.")
    binary = server_path or shutil.which(SERVER)
    if not binary or not os.path.isfile(binary):
        raise wave.Stop(EXIT_USAGE, "Refused: cannot find %s; pass --server-path." % SERVER)
    shared = {"machine": _condition(machine, "machine"), "runtime": RUNTIME_UNKNOWN,
              "backend": _condition(backend, "backend"), "context_tokens": context_tokens,
              "workload": WORKLOAD, "generation": generation(gpu_layers), "template": TEMPLATE_UNREAD}
    conditions = {"A": dict(shared), "B": dict(shared)}  # one dict per model: each discloses its own token pool
    labels = {"A": _label(label_a, model_a), "B": _label(label_b, model_b)}
    paths = {"A": os.path.abspath(model_a), "B": os.path.abspath(model_b)}
    models: Dict[str, Dict[str, Any]] = {}
    for role in ("A", "B"):
        try:
            models[role] = {"path": paths[role], "gguf": read_gguf_bench_metadata(paths[role])}
        except (OSError, BenchError):
            raise wave.Stop(EXIT_USAGE, "Refused: model %s could not be read as a GGUF model file." % role) from None
    if os.path.samefile(paths["A"], paths["B"]):
        raise wave.Stop(EXIT_USAGE, "Refused: model A and model B are the same file.")

    driver = LiveDriver(binary, models, port or free_loopback_port(), context_tokens, gpu_layers, conditions,
                        clock, sleep, popen)
    recorder = MeasuredRecorder(driver, clock, sample or (lambda stage, where: capture_machine_state()))
    if not recorder.ready("before_hashing"):
        return EXIT_DEFERRED, ("Deferred before hashing: memory pressure %s. Nothing was hashed, loaded or written."
                               % recorder.stop["level"])
    files: Dict[str, Dict[str, Any]] = {}
    for role in ("A", "B"):
        try:
            stamp = file_stamp(paths[role])
            digest, size = sha256_file(paths[role])
            changed = file_stamp(paths[role]) != stamp or size != stamp[0]
        except OSError:
            raise wave.Stop(EXIT_USAGE, "Refused: model %s could not be read while it was hashed." % role) from None
        if changed:
            raise wave.Stop(EXIT_USAGE, "Refused: model %s changed while it was being hashed." % role)
        models[role]["stamp"] = stamp  # compared again before every load
        # The driver writes into each model's own conditions: the runtime into both, the token pool into its own.
        files[role] = {"key": role, "label": labels[role], "sha256": digest, "size_bytes": size,
                       "conditions": conditions[role]}
    if files["A"]["sha256"] == files["B"]["sha256"]:
        raise wave.Stop(EXIT_USAGE, "Refused: model A and model B have the same content.")
    try:
        report = recorder.run(files)
    finally:
        driver.unload()  # whatever happened, no server this run started is left behind
    report.update(driver_failure=driver.failure, loads=driver.loads, checked=list(driver.checked or []),
                  runtime=conditions["A"]["runtime"], counts=list(driver.counts), context_tokens=context_tokens,
                  gpu_layers=gpu_layers)
    text = summary(report)
    session = report["session"]
    if session is not None:
        try:
            wave._write_new(out, (json.dumps(session, indent=1) + "\n").encode())
        except OSError:
            raise wave.Stop(EXIT_USAGE, "Refused: the output file could not be created. Nothing was written.") \
                from None
        return 0, text + "\nRead it with: python -m infergrade.file_choice <your output file>"
    return (EXIT_DEFERRED if report["stop"]["reason"] == "memory_pressure" else fcr.EXIT_STOPPED), text


def summary(report: Dict[str, Any]) -> str:
    """What happened, in plain lines. Never a path, a prompt or an answer."""
    session, stop, names = report["session"], report["stop"], report["names"]
    lines = ["Measured locally with %s (%s), one slot, loopback only. Prompts are synthetic word tokens; the waits "
             "are real." % (SERVER, report["runtime"]),
             "Settings, the same for both models: context %d tokens, gpu-layers %d, temperature 0, seed %d, "
             "%d reply tokens." % (report["context_tokens"], report["gpu_layers"], SAMPLING_SEED, OUTPUT_TOKENS),
             "Servers started: %d. Compared with its model file on every server that loaded: %s. The server "
             "reports no digest, so the bytes it loaded were not verified."
             % (report["loads"], ", ".join(report["checked"]) or "nothing")]
    if session is not None:
        lines.append("Blocks kept: %d of %d, orders %s." % (
            len(session["blocks"]), report["planned_blocks"],
            ", ".join("".join(b["order"]) for b in session["blocks"]) or "none"))
        lines.append("Models: %s." % "; ".join(
            "%s %s" % (names[f["role"]], f["status"] if f["status"] == "measured"
                       else "%s (%s)" % (f["status"], f["reason"].replace("_", " "))) for f in session["files"]))
        lines.append("Withheld waits: %d." % sum("withheld" in w for b in session["blocks"] for w in b["waits"]))
    lines.extend(count_lines(report["counts"], names))
    states = [c["pressure"] for c in report["checkpoints"]]
    lines.append("Readiness: memory pressure normal at %d of %d checks; %d could not be read or are not monitored "
                 "on this system." % (states.count("normal"), len(states),
                                      len(states) - states.count("normal") - states.count("elevated")))
    if stop:
        if stop["reason"] == "load_failed":
            what = "%s failed to load in block %d (%s)" % (names[stop["file"]], stop["block"],
                                                           report["driver_failure"] or "no reason reported")
        else:
            before = ("loading %s" % names[stop["file"]] if "step" not in stop
                      else "the %s of %s" % (fcr.STAGE_WORDS[stop["step"]], names[stop["file"]]))
            what = "memory pressure %s before %s in block %d" % (stop["level"], before, stop["block"])
        lines.append("Stopped: %s. Nothing more was launched." % what)
    if report.get("withheld_session"):
        lines.append("No session written, no verdict: both models already had results after %d of %d blocks, and a "
                     "session cut short could still show a verdict the full run would not." % (
                         report["completed_blocks"], report["planned_blocks"]))
        lines.append("Next: rerun the whole session %s." % (
            "after memory pressure subsides" if stop["reason"] == "memory_pressure"
            else "after finding why %s failed to load" % names[stop["file"]]))
    lines.append("Answer quality unknown: these are waits only.")
    return "\n".join(lines)


def count_lines(counts: List[Dict[str, Any]], names: Dict[str, str]) -> List[str]:
    """The server's own counts, one line per model and step: each distinct (processed, reused) pair and in how many
    blocks it was seen. A pair the plan does not accept is marked, so a withheld wait shows what it reused."""
    lines = []
    for role in sorted(names):
        for step in fcr.REQUESTS:
            seen: Dict[Tuple[Any, ...], int] = {}
            for entry in counts:
                if (entry["role"], entry["step"]) == (role, step):
                    pair = (entry["prompt_n"], entry["cache_n"], entry["predicted_n"], entry["accepted"])
                    seen[pair] = seen.get(pair, 0) + 1
            parts = []
            for (processed, reused, predicted, accepted), blocks in seen.items():
                if processed is None:
                    parts.append("no usable counts in %d block%s (withheld)" % (blocks, "" if blocks == 1 else "s"))
                    continue
                parts.append("%d processed / %d reused in %d block%s%s" % (
                    processed, reused, blocks, "" if blocks == 1 else "s",
                    "" if accepted else " (withheld: %s)" % (
                        "reply of %d tokens, not %d" % (predicted, OUTPUT_TOKENS)
                        if (processed, reused) == EXPECTED_COUNTS[step]
                        else "the plan is %d / %d" % EXPECTED_COUNTS[step])))
            if parts:
                lines.append("Server counts, %s, %s: %s." % (names[role], fcr.STAGE_WORDS[step], "; ".join(parts)))
            only = next(iter(seen.items())) if len(seen) == 1 else None
            if (step == "follow_up" and only is not None and only[1] >= 2 and only[0][0] is not None
                    and (only[0][0], only[0][1]) != EXPECTED_COUNTS[step]):
                lines.append("  Every block gave the same counts, so repeating the session will not change this: on "
                             "this server %s did not resume the whole document, and it has no follow-up wait under "
                             "this plan." % names[role])
    return lines


class _Signalled(BaseException):
    """A termination signal arrived. Raised in the main thread so every ``finally`` runs and the server is stopped."""

    def __init__(self, number: int):
        super().__init__(number)
        self.number = number


def _raise_signalled(number: int, frame: Any) -> None:
    raise _Signalled(number)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infergrade.file_choice_live",
        description="Experimental. Record a local document-chat timing session from two model files for "
                    "python -m infergrade.file_choice. Starts llama-server on a loopback port, one model at a time.")
    parser.add_argument("--model-a", required=True, help="GGUF file for Model A")
    parser.add_argument("--model-b", required=True, help="GGUF file for Model B")
    parser.add_argument("--out", required=True, help="a new JSON file to create (never overwritten)")
    parser.add_argument("--machine", required=True, help="display label for this machine")
    parser.add_argument("--backend", required=True, help="display label for the backend, for example metal")
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT_TOKENS,
                        help="context tokens for the one slot (default %d)" % DEFAULT_CONTEXT_TOKENS)
    parser.add_argument("--gpu-layers", type=int, default=DEFAULT_GPU_LAYERS,
                        help="layers to offload, the same for both models (default %d)" % DEFAULT_GPU_LAYERS)
    parser.add_argument("--server-path", help="path to %s (default: found on PATH)" % SERVER)
    parser.add_argument("--port", type=int, help="loopback port to use (default: a free one)")
    parser.add_argument("--label-a", help="display label for Model A (default: its file name)")
    parser.add_argument("--label-b", help="display label for Model B (default: its file name)")
    args = parser.parse_args(argv)
    # Python's default for these signals ends the process without running `finally`, which would leave the server
    # this run started. Turn them into an exception instead; the previous handlers are put back afterwards.
    previous: Dict[int, Any] = {}
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        # A signal the caller chose to ignore (nohup sets SIGHUP that way) stays ignored.
        if number is not None and signal.getsignal(number) is not signal.SIG_IGN:
            try:
                previous[number] = signal.signal(number, _raise_signalled)
            except ValueError:  # not the main thread: handlers cannot be installed there
                pass
    try:
        status, text = record(args.model_a, args.model_b, args.out, args.machine, args.backend, args.context,
                              args.server_path, args.port, args.gpu_layers, args.label_a, args.label_b)
    except wave.Stop as stop:
        print(stop.reason, file=sys.stderr)
        return stop.status
    except KeyboardInterrupt:
        print("Interrupted. The server this run started was stopped. Nothing was written.", file=sys.stderr)
        return EXIT_INTERRUPTED
    except _Signalled as stopped:
        print("Stopped by signal %d. The server this run started was stopped. Nothing was written."
              % stopped.number, file=sys.stderr)
        return 128 + stopped.number
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
    print(text)
    return status


if __name__ == "__main__":
    sys.exit(main())
