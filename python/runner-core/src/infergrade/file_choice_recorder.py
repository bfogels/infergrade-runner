"""Experimental, offline: record a document-chat timing session against a built-in scripted fake.

The recording half of ``infergrade.file_choice``. It makes the scheduling, timing and readiness decisions a future
real driver will need:
- balanced blocks in the order AB, BA, BA, AB, one fresh load per model per block;
- a readiness check before hashing, before every load and before every request, with nothing more launched for
  either model once memory pressure defers;
- no session at all when a run stops after both models have results, so a shortened session can never show a
  verdict; a model measured alone before the other's first turn completed still stands;
- time from request dispatch to the first visible answer content, ignoring roles, reasoning and whitespace;
- a withheld reason instead of a number when a reply never completes, shows no text, runs out of time or reports
  reuse counts that do not fit the plan.

Everything around those decisions is injected and fake: the clock, the streamed replies, the machine-state samples
and the stand-ins for Model A and Model B, which are private fake files whose digests are derived on the spot.
Every session it writes is synthetic and says so. There is no option to turn that off and no way to supply a
server, subprocess, script or model file. It never loads a model, measures anything real or contacts a service.

    python -m infergrade.file_choice_recorder --list
    python -m infergrade.file_choice_recorder SCENARIO OUT.json [--swap]
    python -m infergrade.file_choice OUT.json

Exit status: 0 session written (including deferred and withheld results), 2 usage error or refused output file,
75 memory pressure before hashing, or after both models had results (nothing written), 1 a failed load after both
models had results (nothing written).
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import unicodedata
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from infergrade import file_choice
from infergrade.speed_bench import EXIT_DEFERRED, assess_readiness, sha256_file

ORDERS = (("A", "B"), ("B", "A"), ("B", "A"), ("A", "B"))
REQUESTS = ("first_question", "follow_up")
REQUEST_DEADLINE_S = 120.0
LOAD_DEADLINE_S = 600.0
EXIT_STOPPED = 1  # a failed load stopped the run after both models had results; nothing written
# The synthetic workload: each request must account for exactly `tokens` prompt tokens. A first question starts from
# an empty slot; a follow-up must reuse part, and at most all, of the shared document prefix.
PLAN = {"first_question": {"tokens": 1200, "max_reuse": 0},
        "follow_up": {"tokens": 1240, "max_reuse": 1196}}
FAKE_HEADER = b"INFERGRADE SYNTHETIC FAKE FILE. NOT A MODEL.\n"
SYNTHETIC_PREFIX = "Synthetic "

Event = Tuple[Any, ...]


# --------------------------------------------------------------------------------------------------------------------
# Decisions a real driver will share


def visible(text: Any) -> bool:
    """Answer text a person would see: at least one character that is not whitespace, control or format."""
    return isinstance(text, str) and any(not ch.isspace() and unicodedata.category(ch)[0] != "C" for ch in text)


def reuse_counts_valid(step: str, counts: Any) -> bool:
    """Server counts fit the plan: every planned token processed or reused, and reuse only where it is possible."""
    plan = PLAN[step]
    if not isinstance(counts, dict):
        return False
    processed, reused = counts.get("prompt_n"), counts.get("cache_n")
    if type(processed) is not int or type(reused) is not int or processed < 0 or reused < 0:
        return False
    if processed + reused != plan["tokens"]:
        return False
    return reused == 0 if plan["max_reuse"] == 0 else 0 < reused <= plan["max_reuse"]


def _kind(event: Any) -> Optional[str]:
    return event[0] if isinstance(event, tuple) and event and isinstance(event[0], str) else None


def _close(iterator: Iterator[Event]) -> None:
    close = getattr(iterator, "close", None)
    if close is not None:
        close()  # a real stream is cancelled here


def time_request(clock: Callable[[], float], dispatch: Callable[[], Iterable[Event]], step: str,
                 deadline: float = REQUEST_DEADLINE_S) -> Dict[str, Any]:
    """Dispatch one request and clock it to the first visible answer content. Returns a session wait (no `file`)."""
    start = clock()
    iterator = iter(dispatch())
    first: Optional[float] = None
    counts: Any = None
    completed = False
    try:
        for event in iterator:
            elapsed = clock() - start
            if elapsed > deadline:
                return {"step": step, "withheld": "timeout" if first is None else "failed"}
            kind = _kind(event)
            if kind == "content" and first is None and len(event) > 1 and visible(event[1]):
                first = elapsed
            elif kind == "done":
                completed, counts = True, event[1] if len(event) > 1 else None
                break
            elif kind == "error":
                break
    finally:
        _close(iterator)
    if first is None and clock() - start > deadline:
        return {"step": step, "withheld": "timeout"}
    if not completed:
        return {"step": step, "withheld": "failed"}  # no completion: never report a number for it
    if first is None:
        return {"step": step, "withheld": "no_visible_text"}
    if not reuse_counts_valid(step, counts):
        return {"step": step, "withheld": "count_mismatch"}
    seconds = round(first, 4)
    if not 0 < seconds <= file_choice.MAX_SECONDS:
        return {"step": step, "withheld": "failed"}
    return {"step": step, "first_visible_s": seconds}


def time_load(clock: Callable[[], float], dispatch: Callable[[], Iterable[Event]],
              deadline: float = LOAD_DEADLINE_S) -> Optional[float]:
    """Seconds until the loaded file reports ready, 0.0 when ready but not measurable, None when the load failed."""
    start = clock()
    iterator = iter(dispatch())
    try:
        for event in iterator:
            elapsed = clock() - start
            if elapsed > deadline or _kind(event) == "error":
                return None
            if _kind(event) == "ready":
                seconds = round(elapsed, 4)
                return seconds if 0 < seconds <= file_choice.MAX_SECONDS else 0.0
    finally:
        _close(iterator)
    return None


class Recorder:
    """Runs the balanced blocks through an injected driver, clock and machine-state sampler.

    driver: load(key, block), request(key, block, step) -> events; unload(key).
    sample(stage, where) -> a machine-state dict as speed_bench.capture_machine_state returns.
    Only synthetic sessions are written. A real driver needs its own reviewed change, not a flag.
    """

    def __init__(self, driver: Any, clock: Callable[[], float], sample: Callable[[str, Dict[str, Any]], Any]):
        self.driver, self.clock, self.sample = driver, clock, sample
        self.checkpoints: List[Dict[str, Any]] = []
        self.stop: Optional[Dict[str, Any]] = None

    def ready(self, stage: str, **where: Any) -> bool:
        try:
            state = self.sample(stage, dict(where))
        except Exception:  # noqa: BLE001 - an unreadable sample is unknown, never a pass or a crash
            state = None
        checkpoint = assess_readiness(state, stage, self.checkpoints[-1] if self.checkpoints else None)
        checkpoint.update(where)
        self.checkpoints.append(checkpoint)
        if checkpoint["pressure"] == "elevated":
            self.stop = dict(where, reason="memory_pressure", stage=stage, level=checkpoint["level"])
            return False
        return True

    def _turn(self, block: int, role: str, key: str) -> Optional[List[Dict[str, Any]]]:
        """Load, first question, follow-up. None when the turn did not complete; the run then stops."""
        if not self.ready("before_model_load", block=block, file=role):
            return None
        waits: List[Dict[str, Any]] = []
        try:
            load_s = time_load(self.clock, lambda: self.driver.load(key, block))
            if load_s is None:
                self.stop = {"reason": "load_failed", "block": block, "file": role}
                return None
            if load_s > 0:
                waits.append({"file": role, "step": "load", "first_visible_s": load_s})
            for step in REQUESTS:
                if not self.ready("before_measurement", block=block, file=role, step=step):
                    return None
                waits.append(dict(time_request(self.clock, lambda: self.driver.request(key, block, step), step),
                                  file=role))
        finally:
            self.driver.unload(key)
        return waits

    def run(self, files: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """files: role -> {key, label, sha256, size_bytes, conditions}. Returns the session and what happened."""
        ran: List[List[Tuple[str, List[Dict[str, Any]]]]] = []
        for number, order in enumerate(ORDERS, 1):
            turns: List[Tuple[str, List[Dict[str, Any]]]] = []
            ran.append(turns)
            for role in order:
                waits = self._turn(number, role, files[role]["key"])
                if waits is None:
                    break
                turns.append((role, waits))
            if self.stop:
                break  # never launch anything after a deferral or a failed load
        # A file is measured when it completed a turn. The run stops at the first problem, so only its last block
        # can be partial, and a block is complete when every measured file completed in it.
        measured = {role for turns in ran for role, _ in turns}
        complete = [turns for turns in ran if measured and {role for role, _ in turns} == measured]
        report: Dict[str, Any] = {"session": None, "stop": self.stop, "checkpoints": self.checkpoints,
                                  "planned_blocks": len(ORDERS), "completed_blocks": len(complete),
                                  "names": {role: "Model %s (%s)" % (role, self._label(files[role])) for role in files}}
        if self.stop and measured == set(files):
            # Both files already have results: a session cut short here could still show a verdict that the full
            # run would not. Write none; the stop and its reason are the result.
            report["withheld_session"] = True
            return report
        # Without a stop every block is complete. With one, at most one file is measured, in block 1 only.
        blocks = [{"block": number, "order": [role for role, _ in turns], "waits": [w for _, ws in turns for w in ws]}
                  for number, turns in enumerate(complete, 1)]
        session = {"format": file_choice.FORMAT, "synthetic": True,
                   "files": [self._file(role, files[role], measured) for role in ("A", "B")], "blocks": blocks}
        file_choice.validate(file_choice.load(json.dumps(session).encode()))  # what the reader accepts, or a bug
        report["session"] = session
        return report

    @staticmethod
    def _label(spec: Dict[str, Any]) -> str:
        label = spec["label"] if spec["label"].startswith(SYNTHETIC_PREFIX) else SYNTHETIC_PREFIX + spec["label"]
        return label[:60]

    def _file(self, role: str, spec: Dict[str, Any], measured: set) -> Dict[str, Any]:
        entry = {"role": role, "label": self._label(spec), "sha256": spec["sha256"], "size_bytes": spec["size_bytes"],
                 "status": "measured", "conditions": dict(spec["conditions"])}
        if role not in measured:
            stop = self.stop or {"reason": "interrupted"}
            if stop["reason"] == "load_failed" and stop.get("file") == role:
                entry.update(status="failed", reason="load_failed")
            elif stop["reason"] == "memory_pressure":
                entry.update(status="deferred", reason="memory_pressure")
            else:
                entry.update(status="deferred", reason="interrupted")
        return entry


# --------------------------------------------------------------------------------------------------------------------
# The scripted fake: clock, streams, machine state and files


class FakeClock:
    """Injected monotonic clock in whole microseconds. Only the fake driver's `wait` events move it."""

    def __init__(self) -> None:
        self.micros = 0

    def __call__(self) -> float:
        return self.micros / 1e6

    def advance(self, seconds: float) -> None:
        step = int(round(seconds * 1e6))
        if step < 0:
            raise ValueError("a fake clock never runs backwards")
        self.micros += step


class ScriptedDriver:
    """Plays scripted events. `wait` advances the injected clock; every other event goes to the recorder."""

    def __init__(self, clock: FakeClock, script: Callable[[str, int, str], List[Event]]):
        self.clock, self.script = clock, script
        self.calls: List[Tuple[Any, ...]] = []

    def _play(self, events: List[Event]) -> Iterator[Event]:
        for event in events:
            if event[0] == "wait":
                self.clock.advance(event[1])
            else:
                yield event

    def load(self, key: str, block: int) -> Iterator[Event]:
        self.calls.append(("load", key, block))
        return self._play(self.script(key, block, "load"))

    def request(self, key: str, block: int, step: str) -> Iterator[Event]:
        self.calls.append(("request", key, block, step))
        return self._play(self.script(key, block, step))

    def unload(self, key: str) -> None:
        self.calls.append(("unload", key))


def answer(seconds: float, step: str, counts: Optional[Dict[str, Any]] = None) -> List[Event]:
    """A streamed reply whose first visible content arrives `seconds` after dispatch, after a role event, reasoning,
    whitespace and a zero-width space that must all be ignored."""
    plan = PLAN[step]
    if counts is None:
        counts = {"prompt_n": plan["tokens"] - plan["max_reuse"], "cache_n": plan["max_reuse"]}
    early = round(seconds / 4, 6)
    return [("wait", early), ("role",), ("reasoning", "Synthetic reasoning."), ("content", " \n"),
            ("content", "​"), ("wait", seconds - early), ("content", "Synthetic answer."), ("wait", 0.5),
            ("content", " More synthetic text."), ("done", counts)]


JITTER = (0.0, 0.02, -0.01, 0.01)  # per block, the same for both files
CONDITIONS = {"machine": "synthetic machine", "runtime": "fake runtime 0", "backend": "fake", "context_tokens": 4096,
              "workload": "synthetic document 1200 tokens", "generation": "fixed 32 tokens",
              "template": "fake template"}
FAKE_FILES = {"q4": {"label": "Synthetic fake Q4", "size_bytes": 3 * 2 ** 20},
              "q8": {"label": "Synthetic fake Q8", "size_bytes": 5 * 2 ** 20}}
SPLIT = {"q4": (2.0, 1.2, 0.4), "q8": (3.1, 2.2, 0.1)}  # seconds: load, first question, follow-up
SCENARIOS: Dict[str, Dict[str, Any]] = {
    "split": {"about": "Q4 starts sooner, Q8 follows up sooner", "times": SPLIT},
    "sooner_both": {"about": "Q4 is sooner for both questions",
                    "times": {"q4": (2.0, 1.2, 0.1), "q8": (3.1, 2.2, 0.4)}},
    "deferred_b": {"about": "memory pressure before B's first load: A stands, B deferred", "times": SPLIT,
                   "pressure_from": (1, "B", "before_model_load")},
    "runtime_mismatch": {"about": "Q8 reports a different runtime build", "times": SPLIT,
                         "conditions": {"q8": {"runtime": "fake runtime 1"}}},
    "inconsistent_follow_up": {"about": "one block reverses the follow-up direction", "times": SPLIT,
                               "replace": {("q8", 3, "follow_up"): answer(0.5, "follow_up")}},
    "adverse_streams": {"about": "missing completion, bad reuse counts, no visible text, timeout", "times": SPLIT,
                        "replace": {
                            ("q8", 1, "first_question"): answer(2.2, "first_question")[:-1],
                            ("q4", 2, "follow_up"): answer(0.4, "follow_up", {"prompt_n": 1240, "cache_n": 0}),
                            ("q8", 3, "follow_up"): [("wait", 0.3), ("content", " \n\t"), ("done", {})],
                            ("q4", 4, "first_question"): answer(130.0, "first_question")}},
    "pressure_late": {"about": "memory pressure in block 3 after both models had results: no session", "times": SPLIT,
                      "pressure_from": (3, "B", "before_measurement")},
}


def _script(scenario: Dict[str, Any]) -> Callable[[str, int, str], List[Event]]:
    def script(key: str, block: int, step: str) -> List[Event]:
        if (key, block, step) in scenario.get("replace", {}):
            return list(scenario["replace"][(key, block, step)])
        load, first, follow = scenario["times"][key]
        jitter = JITTER[block - 1]
        if step == "load":
            return [("wait", load + jitter), ("ready",)]
        return answer((first if step == "first_question" else follow) + jitter, step)
    return script


def _sampler(scenario: Dict[str, Any]) -> Callable[[str, Dict[str, Any]], Dict[str, Any]]:
    """Normal pressure until the scenario's trigger checkpoint, warning from then on."""
    trigger, raised = scenario.get("pressure_from"), []

    def sample(stage: str, where: Dict[str, Any]) -> Dict[str, Any]:
        if trigger and (where.get("block"), where.get("file"), stage) == trigger:
            raised.append(True)
        return {"memory_pressure_level": 2 if raised else 1, "memory_free_percent": 60, "swap_used_mib": 0.0,
                "power_source": "ac"}
    return sample


def fake_bytes(key: str, size: int) -> bytes:
    """Deterministic private bytes for one fake file. Never a model: no GGUF magic, a plain-text header."""
    block = hashlib.sha256(FAKE_HEADER + key.encode("ascii")).digest()
    return (FAKE_HEADER + block * (size // len(block) + 1))[:size]


def _fake_files(keys: Tuple[str, str], conditions: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Write each fake file privately, derive its digest and size with the Runner's hashing, then delete it."""
    files = {}
    with tempfile.TemporaryDirectory(prefix="infergrade-fake-") as tmp:  # created 0700
        for role, key in zip(("A", "B"), keys):
            path = os.path.join(tmp, key)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(fake_bytes(key, FAKE_FILES[key]["size_bytes"]))
            digest, size = sha256_file(path)
            files[role] = {"key": key, "label": FAKE_FILES[key]["label"], "sha256": digest, "size_bytes": size,
                           "conditions": dict(CONDITIONS, **conditions.get(key, {}))}
    return files


def run_scenario(name: str, swap: bool = False) -> Dict[str, Any]:
    """Record one built-in scenario. `swap` exchanges which fake file plays A and B. Nothing is written."""
    scenario = SCENARIOS[name]
    clock = FakeClock()
    driver = ScriptedDriver(clock, _script(scenario))
    recorder = Recorder(driver, clock, _sampler(scenario))
    report: Dict[str, Any]
    if not recorder.ready("before_hashing"):
        report = {"session": None, "stop": recorder.stop, "checkpoints": recorder.checkpoints,
                  "planned_blocks": len(ORDERS), "completed_blocks": 0, "names": {}}
    else:
        report = recorder.run(_fake_files(("q8", "q4") if swap else ("q4", "q8"), scenario.get("conditions", {})))
    report.update(scenario=name, swap=swap, driver_calls=list(driver.calls))
    return report


# --------------------------------------------------------------------------------------------------------------------
# Command line


STAGE_WORDS = {"first_question": "first question", "follow_up": "follow-up"}


def summary(report: Dict[str, Any]) -> str:
    session, stop, names = report["session"], report["stop"], report["names"]
    lines = ["SYNTHETIC session from a scripted fake: no model, no real measurement, labels cannot be turned off.",
             "Scenario %s%s." % (report["scenario"], ", with Model A and Model B swapped" if report["swap"] else "")]
    if session is not None:
        lines.append("Blocks kept: %d of %d, orders %s." % (
            len(session["blocks"]), report["planned_blocks"],
            ", ".join("".join(b["order"]) for b in session["blocks"]) or "none"))
        lines.append("Models: %s." % "; ".join(
            "%s %s" % (names[f["role"]], f["status"] if f["status"] == "measured"
                       else "%s (%s)" % (f["status"], f["reason"].replace("_", " "))) for f in session["files"]))
        withheld = sum("withheld" in w for b in session["blocks"] for w in b["waits"])
        lines.append("Withheld waits: %d." % withheld)
    states = [c["pressure"] for c in report["checkpoints"]]
    lines.append("Readiness: fake memory pressure normal at %d of %d checks." % (states.count("normal"), len(states)))
    if stop:
        if stop["reason"] == "load_failed":
            what = "%s failed to load in block %d" % (names[stop["file"]], stop["block"])
        elif stop["stage"] == "before_hashing":
            what = "Deferred before hashing: fake memory pressure %s" % stop["level"]
        else:
            before = ("loading %s" % names[stop["file"]] if "step" not in stop
                      else "the %s of %s" % (STAGE_WORDS[stop["step"]], names[stop["file"]]))
            what = "fake memory pressure %s before %s in block %d" % (stop["level"], before, stop["block"])
        lines.append("Stopped: %s. Nothing more was launched%s." % (
            what, "; nothing was hashed or written" if stop.get("stage") == "before_hashing" else ""))
    if report.get("withheld_session"):
        lines.append("No session written, no verdict: both models already had results after %d of %d blocks, and a "
                     "session cut short could still show a verdict the full run would not." % (
                         report["completed_blocks"], report["planned_blocks"]))
        lines.append("Next: rerun the whole session %s." % (
            "after memory pressure subsides" if stop["reason"] == "memory_pressure"
            else "after finding why %s failed to load" % names[stop["file"]]))
    if session is not None:
        lines.append("Read it with: python -m infergrade.file_choice <your output file>")
    return "\n".join(lines)


def _write_new(path: str, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infergrade.file_choice_recorder",
        description="Experimental, offline. Record a SYNTHETIC session to compare models for document chat, "
                    "from a built-in scripted fake, for python -m infergrade.file_choice. No model, server or real "
                    "measurement.")
    parser.add_argument("scenario", nargs="?", help="a built-in scenario name (see --list)")
    parser.add_argument("output", nargs="?", help="a new JSON file to create (never overwritten)")
    parser.add_argument("--swap", action="store_true",
                        help="exchange which synthetic stand-in plays Model A and Model B")
    parser.add_argument("--list", action="store_true", help="list the built-in scenarios")
    args = parser.parse_args(argv)
    if args.list:
        for name, scenario in SCENARIOS.items():
            print("%-24s %s" % (name, scenario["about"]))
        return 0
    if args.scenario not in SCENARIOS or not args.output:
        print("error: give a built-in scenario name and a new output file. See --list.", file=sys.stderr)
        return 2
    if os.path.lexists(args.output):
        print("error: the output file already exists. Nothing was recorded or written.", file=sys.stderr)
        return 2
    report = run_scenario(args.scenario, args.swap)
    if report["session"] is not None:
        try:
            _write_new(args.output, (json.dumps(report["session"], indent=1) + "\n").encode())
        except OSError:
            print("error: the output file could not be created. Nothing was written.", file=sys.stderr)
            return 2
    print(summary(report))
    if report["session"] is not None:
        return 0
    return EXIT_DEFERRED if report["stop"]["reason"] == "memory_pressure" else EXIT_STOPPED


if __name__ == "__main__":
    sys.exit(main())
