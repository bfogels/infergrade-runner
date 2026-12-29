#!/usr/bin/env python3
"""One command for a whole session on the two-GPU server (experimental).

  git pull
  python3 scripts/server_session.py            run the queue, or continue it
  python3 scripts/server_session.py plan       what would run, the downloads and the disk. Changes nothing
  python3 scripts/server_session.py status     what is done, running, failed and left, from any terminal
  python3 scripts/server_session.py summary    the text to paste back and the bundle, written again

What to run is in runtime/server_session/queue.json, in the repository. A step is one of a closed list of kinds,
and each kind is one of this repository's own scripts with checked arguments: nothing in a queue can name another
command, a Python, a server binary or a path outside the session folder. Every step has its own folder, log and
exit code under one session folder. The same command again continues: a finished step is never repeated, and a
step whose definition changed runs again in a new folder. See docs/server_session.md.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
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
import time
import unicodedata
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/runner-core/src")]
from infergrade.atomic_json import write_json_atomic  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402

VERSION = "infergrade.server_session.experimental_1"
QUEUE = ROOT / "runtime/server_session/queue.json"
FOLDER = "~/infergrade-4090/session"
# The whole list of what a queue can make this machine run: these files of this checkout, and nothing else.
SCRIPTS = {"index": ROOT / "scripts/capability_index.py", "index-batch": ROOT / "scripts/capability_index_batch.py",
           "setup-effects": ROOT / "scripts/setup_effects.py", "speed-grid": ROOT / "scripts/speed_grid.py", "reply-budget": ROOT / "scripts/reply_budget.py",
           "fetch": Path(__file__).resolve()}
POLL = 0.5  # seconds between two looks at a running step
MOST_TRIES = 2  # a step that failed is tried once more by a later call, and then left alone until --retry-failed
MOST_LINES = 40  # of one step in the text to paste back
MOST_BYTES = 64 << 20  # the largest single file the bundle takes
LAST_WAIT = 600  # seconds a step gets to stop in order after an error of this command itself, before it is left at work and recorded as running
DRIVER_LEAST, DRIVER_GOOD = 525, 570  # NVIDIA driver branches, as for server packet A
GB = 1e9
TOOLS_GB, SCICODE_GB, MRCR_GB, RESULTS_GB = 1.2, 1.0, 0.2, 1.0  # rough sizes, from the index run's guide; RESULTS is one step's replies and logs
PROGRAMS_GB = 0.1  # the one file that LiveCodeBench's panels are drawn from
# What a step's folder may give to the bundle, by name. Model files, servers and tool folders have other names.
REPORTS = {"index-report.json", "index-report.txt", "index-report.html", "index-run.json", "report.json", "rescore.json",
           "compare.json", "compare.html", "compare.txt", "effects-report.json", "effects-report.txt", "effects-report.html", "effects-run.json",
           "speed-grid-report.json", "speed-grid-report.txt", "speed-grid-report.html", "speed-grid-run.json",
           "budget-report.json", "budget-report.txt", "budget-report.html", "budget-run.json"}
REPORT_PATTERNS = ("compare-*.json", "compare-*.html")  # the batch's own comparison
NEVER = ("files", "private")  # folders the bundle does not enter: the shared files, and questions, replies and server logs


class QueueError(RuntimeError):
    """The queue file asks for something this command does not do. The message is for whoever wrote the queue."""


class StepError(RuntimeError):
    """A step cannot start. The message is for the person at the terminal."""


class CannotWrite(RuntimeError):
    """The session's state cannot be saved. Without it a finished step could run again, so the session ends."""


def say(text: str = "") -> None:
    """Print, and carry on when the terminal is gone: a lost terminal must not keep a step from being stopped in order."""
    with contextlib.suppress(OSError, ValueError):
        print(text, flush=True)


def tools() -> Any:
    """The index run's module, whose lists and checks this command reuses. Loaded late: reading a queue or a state needs none of it."""
    import capability_index
    return capability_index


def ladders() -> Any:
    """The reply budget's module, which says which panels have a ladder. Loaded late, as the index run's."""
    import reply_budget
    return reply_budget


# The queue ---------------------------------------------------------------------------------------------
# Every argument is checked against a pattern here, before it becomes a word of a command line. No value can
# start with a dash, hold a space, or name a path: files are plain names inside the session's files folder.

NAME = r"[a-z0-9][a-z0-9._-]{0,63}"
FILE = r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}\.gguf"
LINK = r"https://huggingface\.co/[A-Za-z0-9._~%/-]{1,400}"
Check = Callable[[Any], Optional[str]]


def word(pattern: str, takes: str) -> Check:
    return lambda value: None if isinstance(value, str) and re.fullmatch(pattern, value) else takes


def whole(low: int, high: int) -> Check:
    return lambda value: None if type(value) is int and low <= value <= high else "a whole number from %d to %d" % (low, high)


def number(low: float, high: float) -> Check:
    return lambda value: None if type(value) in (int, float) and low <= value <= high else "a number from %g to %g" % (low, high)


def yes_or_no(value: Any) -> Optional[str]:
    return None if type(value) is bool else "true or false"


def several(one: Check, least: int = 1, most: int = 16) -> Check:
    def check(value: Any) -> Optional[str]:
        if not isinstance(value, list) or not least <= len(value) <= most:
            return "a list of %d to %d entries" % (least, most)
        if len({json.dumps(entry, sort_keys=True) for entry in value}) != len(value):
            return "a list without repeats"
        return next(("a list in which each entry is %s" % problem for problem in map(one, value) if problem), None)
    return check


def named(keys: Check, values: Check) -> Check:
    def check(value: Any) -> Optional[str]:
        if not isinstance(value, dict) or not value:
            return "names with values, such as {\"ifbench\": 32768}"
        return next(("names with values; each name is %s" % problem for problem in map(keys, value) if problem), None) \
            or next(("names with values; each value is %s" % problem for problem in map(values, value.values()) if problem), None)
    return check


def fields(known: Mapping[str, Tuple[Check, bool]], what: str) -> Check:
    """A JSON object with exactly these fields. Each is (its check, whether it must be there)."""
    def check(value: Any) -> Optional[str]:
        if not isinstance(value, dict):
            return what
        unknown = sorted(set(value) - set(known))
        if unknown:
            return "%s. It has no field %s" % (what, ", ".join(map(json.dumps, unknown)))
        missing = [name for name, (_, needed) in known.items() if needed and name not in value]
        if missing:
            return "%s. It lacks %s" % (what, ", ".join(missing))
        return next(("%s, in which %s is %s" % (what, name, problem) for name, problem in ((name, known[name][0](value[name])) for name in value) if problem), None)
    return check


def either(plain: Check, other: Check, takes: Optional[str] = None) -> Check:
    """One of two forms. What is said about a value that is neither: about a JSON object what the second form lacks, otherwise `takes` or what the first form is."""
    def check(value: Any) -> Optional[str]:
        problems = [plain(value), other(value)]
        if None in problems:
            return None
        return problems[1] if isinstance(value, dict) else takes or problems[0]
    return check


def link(value: Any) -> Optional[str]:
    ok = isinstance(value, str) and re.fullmatch(LINK, value) and ".." not in value and "//" not in value[8:]
    return None if ok else "an https://huggingface.co/ link without a query"


def file_link(value: Any) -> Optional[str]:
    """A link that serves the file itself. Hugging Face serves a web page about the file under /blob/, and the file under /resolve/."""
    ok = not link(value) and re.fullmatch(r"https://huggingface\.co/[^/]+/[^/]+/resolve/[^/]+/.+", value)
    return None if ok else "an https://huggingface.co/ link to the file itself, ORG/REPO/resolve/REVISION/FILE, without a query. A /blob/ link is a web page"


def one_line(value: Any) -> Optional[str]:
    """A note is printed on a terminal and into the text to paste back, so it holds no control or formatting character."""
    ok = isinstance(value, str) and len(value) <= 400 and not any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in value)
    return None if ok else "one line of plain text of at most 400 characters, without control characters"


A_NAME = word(NAME, "a short lower-case name of letters, digits, dots, dashes and underscores")
A_FILE_NAME = word(FILE, "a plain .gguf file name in the session's files folder, without a folder")
CARDS = word(r"[0-9](,[0-9]){0,7}", "card numbers as nvidia-smi gives them, such as \"0\" or \"0,1\"")
A_FETCH = fields({"url": (file_link, True), "sha256": (word(r"[0-9a-f]{64}", "the file's sha256, 64 hex digits"), True),
                  "bytes": (whole(1, 200 * 10**9), True), "name": (A_FILE_NAME, False)},
                 "a file to fetch: url, sha256 and bytes, and a name if the link does not end in one")
A_FILE = either(A_FILE_NAME, A_FETCH)
A_SAMPLER = named(word(r"[a-z][a-z_]{0,31}", "a sampler setting's name"), number(0, 1000))
A_MODEL = either(A_NAME, fields({"file": (A_FILE, True), "sampler": (A_SAMPLER, True), "sampler_source": (link, True), "label": (A_NAME, False)},
                                "a listed model's name, or a file with its sampler: file, sampler, sampler_source and a label if wanted"))
A_SPEED_MODEL = either(A_NAME, fields({"file": (A_FILE, True), "label": (A_NAME, False)}, "a listed model's name, or a file: file, and a label if wanted"))
A_TIER = word(NAME, "one of the index's tiers, such as quick")
COMPONENTS = several(A_NAME)
REPLY_LIMITS = named(A_NAME, whole(64, 65536))
TASKS = word(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", "sample_12, sample_30, all, or one task's name")

# kind -> argument -> (its check, whether it must be there). An argument that is not here is refused.
ARGUMENTS: Dict[str, Dict[str, Tuple[Check, bool]]] = {
    "fetch": {"url": (file_link, True), "sha256": (word(r"[0-9a-f]{64}", "the file's sha256, 64 hex digits"), True), "bytes": (whole(1, 200 * 10**9), True),
              "name": (A_FILE_NAME, False)},
    "index": {"model": (A_MODEL, True), "tier": (A_TIER, False), "components": (COMPONENTS, False), "cards": (CARDS, False), "slots": (whole(1, 16), False),
              "seed": (whole(0, 2**31 - 1), False), "hours": (number(0.1, 48), False), "reply_limits": (REPLY_LIMITS, False), "share_machine": (yes_or_no, False),
              "tool_use_diagnostic": (yes_or_no, False), "bfcl_single_turn": (yes_or_no, False), "automation_bench": (whole(1, 9999), False),
              "terminal_bench": (TASKS, False), "terminal_bench_turns": (whole(1, 1000), False)},
    "index-batch": {"models": (several(A_NAME), True), "tier": (A_TIER, False), "components": (COMPONENTS, False), "slots": (whole(1, 16), False),
                    "reply_limits": (REPLY_LIMITS, False), "tool_use_diagnostic": (yes_or_no, False), "bfcl_single_turn": (yes_or_no, False),
                    "automation_bench": (whole(1, 9999), False), "terminal_bench": (TASKS, False), "one_at_a_time": (yes_or_no, False)},
    "compare": {"runs": (several(A_NAME), True)},
    "setup-effects": {"reference": (A_FILE, True), "variants": (several(A_FILE), False), "kv_cache": (several(word(r"[a-z0-9_]{1,12}(/[a-z0-9_]{1,12})?", "a KV cache type, such as q8_0 or q8_0/q4_0")), False),
                      "reference_label": (A_NAME, False), "panels": (several(A_NAME), False), "reply_limit": (whole(64, 65536), False), "slots": (whole(1, 16), False),
                      "hours": (number(0.1, 48), False), "cards": (CARDS, False), "margin": (number(0.001, 0.499), False)},
    "speed-grid": {"model": (A_SPEED_MODEL, True), "quick": (yes_or_no, False), "contexts": (several(either(whole(1024, 1048576), word("limit", ""), "a context length from 1024 to 1048576 tokens, or \"limit\"")), False),
                   "parallel": (several(whole(1, 64)), False), "reply_tokens": (whole(16, 512), False), "cards": (CARDS, False), "cpu": (yes_or_no, False),
                   "memory_gb": (number(1, 4096), False), "share_machine": (yes_or_no, False), "try_all": (yes_or_no, False), "retry_failed": (yes_or_no, False),
                   "cell_minutes": (whole(1, 600), False), "request_seconds": (whole(10, 7200), False)},
    "reply-budget": {"model": (A_MODEL, True), "panels": (several(A_NAME), True), "limits": (several(whole(64, 65536)), False), "slots": (whole(1, 16), False),
                     "seed": (whole(0, 2**31 - 1), False), "hours": (number(0.1, 48), False), "cards": (CARDS, False)},
}
KINDS = tuple(ARGUMENTS)
RUNS = ("index", "index-batch")  # the kinds that leave index runs, which `compare` can name
ON_REQUEST = ("tool_use_diagnostic", "bfcl_single_turn", "automation_bench", "terminal_bench")  # the index run's options that each bring one benchmark


def file_name(file: Any) -> str:
    """The name a file has in the session's files folder: as given, or the last part of its link."""
    return file if isinstance(file, str) else file.get("name") or file["url"].rsplit("/", 1)[-1]


def files_of(step: Mapping[str, Any]) -> List[Any]:
    """Every model file a step names that is not a listed model, as it stands in the queue."""
    args, kind = step["args"], step["kind"]
    if kind == "fetch":
        return [args]
    if kind == "setup-effects":
        return [args["reference"], *args.get("variants", [])]
    if kind in ("index", "speed-grid", "reply-budget") and isinstance(args["model"], dict):
        return [args["model"]["file"]]
    return []


def load_queue(path: Path) -> Dict[str, Any]:
    """The queue, checked. Every problem is named at once, and a queue with any problem runs nothing."""
    try:
        text = path.read_text(encoding="utf-8")
        queue = json.loads(text)
    except OSError as error:
        raise QueueError("there is no queue at %s (%s)" % (path, error.strerror or error)) from None
    except ValueError as error:
        raise QueueError("%s is not JSON: %s" % (path, error)) from None
    problems: List[str] = []
    top = fields({"version": (whole(1, 1), True), "session": (A_NAME, True), "note": (one_line, False),
                  "steps": (lambda value: None if isinstance(value, list) and 1 <= len(value) <= 64 else "a list of 1 to 64 steps", True)},
                 "a JSON object with version, session, steps and a note")(queue)
    if top:
        raise QueueError("%s has to be %s" % (path.name, top))
    steps: List[Dict[str, Any]] = []
    for place, given in enumerate(queue["steps"], 1):
        ident = given.get("id") if isinstance(given, dict) else None
        where = "step %s" % (ident if isinstance(ident, str) and not A_NAME(ident) else "number %d" % place)  # only a name that passed is printed as it is
        if not isinstance(given, dict) or A_NAME(ident) or len(ident) > 40:
            problems.append("%s: every step needs an id, a short lower-case name" % where)
            continue
        unknown = sorted(set(given) - {"id", "kind", "note", "args", "needs"})
        if unknown:
            problems.append("%s: a step has id, kind, args, needs and note. It has no %s" % (where, ", ".join(map(json.dumps, unknown))))
        kind = given.get("kind")
        if not isinstance(kind, str) or kind not in KINDS:
            problems.append("%s: unknown kind %s. The kinds are: %s. No kind runs a command of your own" % (where, json.dumps(kind), ", ".join(KINDS)))
            continue
        args, needs = given.get("args", {}), given.get("needs", [])
        if not isinstance(args, dict):
            problems.append("%s: args are names with values" % where)
            continue
        for name in sorted(set(args) - set(ARGUMENTS[kind])):
            problems.append("%s: unknown argument %s for %s. It takes: %s" % (where, json.dumps(name), kind, ", ".join(ARGUMENTS[kind])))
        for name, (check, needed) in ARGUMENTS[kind].items():
            problem = check(args[name]) if name in args else "missing" if needed else None
            if problem:
                problems.append("%s: %s %s" % (where, name, "is missing" if problem == "missing" else "has to be %s" % problem))
        if several(A_NAME, 0)(needs):
            problems.append("%s: needs is a list of step ids" % where)
            needs = []
        if given.get("note") is not None and one_line(given["note"]):
            problems.append("%s: note has to be %s" % (where, one_line(given["note"])))
        steps.append({"id": ident, "kind": kind, "args": args, "needs": list(needs), "note": given.get("note") if isinstance(given.get("note"), str) else ""})
    if problems:
        raise QueueError("\n".join(problems))
    by_id = {step["id"]: step for step in steps}
    if len(by_id) != len(steps):
        problems.append("two steps have the same id: %s" % ", ".join(sorted({step["id"] for step in steps if sum(other["id"] == step["id"] for other in steps) > 1})))
    fetched: Dict[str, Dict[str, Any]] = {}  # file name -> the `fetch` step that brings it
    digests: Dict[str, str] = {}  # file name -> sha256, wherever a link gives one
    for step in steps:
        for file in files_of(step):
            if isinstance(file, dict):
                name = file_name(file)
                if A_FILE_NAME(name):
                    problems.append("step %s: the link does not end in a plain .gguf file name, so give the file a name" % step["id"])
                elif digests.setdefault(name, file["sha256"]) != file["sha256"]:
                    problems.append("step %s: %s is named with two different sha256. One name is one file" % (step["id"], name))
                elif step["kind"] == "fetch":
                    fetched[name] = step
    for step in steps:
        args, kind = step["args"], step["kind"]
        # What a step works from. It waits for these, and its definition counts theirs: a new file or a new run makes it a new step.
        step["uses"] = sorted({fetched[file]["id"] for file in files_of(step) if isinstance(file, str) and file in fetched})
        step["compares"] = list(args["runs"]) if kind == "compare" else []
        for other in step["needs"] + step["compares"]:
            if other not in by_id:
                problems.append("step %s: there is no step %s" % (step["id"], other))
            elif kind == "compare" and other in step["compares"] and by_id[other]["kind"] not in RUNS:
                problems.append("step %s: %s is a %s step, and only index and index-batch steps leave runs to compare" % (step["id"], other, by_id[other]["kind"]))
        if kind == "compare" and not problems and sum(len(by_id[other]["args"]["models"]) if by_id[other]["kind"] == "index-batch" else 1 for other in step["compares"]) < 2:
            problems.append("step %s: a comparison needs two runs or more" % step["id"])
        if kind == "setup-effects" and not args.get("variants") and not args.get("kv_cache"):
            problems.append("step %s: give at least one variant or one kv_cache type" % step["id"])
    if problems:
        raise QueueError("\n".join(problems))
    # In the order of the file, a step after everything it waits for. A circle has no such order.
    ordered: List[Dict[str, Any]] = []
    left = list(steps)
    while left:
        ready = next((step for step in left if all(other in {one["id"] for one in ordered} for other in after(step))), None)
        if ready is None:
            raise QueueError("these steps wait for each other in a circle: %s" % ", ".join(step["id"] for step in left))
        left.remove(ready)
        ordered.append(ready)
    for step in ordered:
        mine = {"kind": step["kind"], "args": step["args"], "works_from": [by_id[other]["digest"] for other in sorted(set(step["uses"] + step["compares"]))]}
        step["digest"] = hashlib.sha256(json.dumps(mine, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        step["key"] = "%s-%s" % (step["id"], step["digest"][:8])
    return {"session": queue["session"], "note": queue.get("note") or "", "steps": ordered, "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text, "path": str(path)}


def after(step: Mapping[str, Any]) -> List[str]:
    """The ids of every step this one waits for."""
    return list(dict.fromkeys([*step["needs"], *step["uses"], *step["compares"]]))


def unknown_names(queue: Mapping[str, Any]) -> List[str]:
    """Names a queue uses that the scripts do not know: a model that is not listed, a tier, a component, a panel.
    The scripts would refuse them too, hours into a session. Here they are said before anything runs."""
    index, problems = tools(), []
    for step in queue["steps"]:
        args, kind, where = step["args"], step["kind"], "step %s" % step["id"]
        models = args.get("models", []) + ([args["model"]] if isinstance(args.get("model"), str) else [])
        problems += ["%s: %s is not a listed model. Listed: %s" % (where, name, ", ".join(sorted(index.MODELS))) for name in models if name not in index.MODELS]
        if kind in RUNS:
            if args.get("tier", "quick") not in index.TIERS:
                problems.append("%s: there is no tier %s. Tiers: %s" % (where, args["tier"], ", ".join(sorted(index.TIERS))))
            problems += ["%s: there is no component %s. Components: %s" % (where, name, ", ".join(index.COMPONENTS))
                         for name in [*args.get("components", []), *args.get("reply_limits", {})] if name not in index.COMPONENTS]
            # A tier asks its own set, and the script refuses a name from outside it unless that component's own option brings it.
            asks_for = index.TIERS.get(args.get("tier", "quick"))
            problems += ["%s: the %s tier does not ask %s. It asks: %s" % (where, args.get("tier", "quick"), name, ", ".join(asks_for))
                         for name in args.get("components", []) if asks_for is not None and name in index.COMPONENTS and name not in asks_for and name not in index.DEFINITION["on_request"]]
            # What runs only with an option of its own: the script refuses its name without the option, and the option without its name.
            for name, one in index.DEFINITION["on_request"].items():
                option, given, named = index.flag_of(name), args.get(index.flag_of(name)), args.get("components")
                if option not in ARGUMENTS[kind]:
                    problems += ["%s: %s runs only with the script's %s, and a queue has no argument for that yet" % (where, name, one["flag"].split()[0])] if name in (named or []) else []
                    continue
                if name in (named or []) and not given:
                    problems.append("%s: %s runs only with %s beside it, which is the script's %s" % (where, name, json.dumps(option), one["flag"]))
                if given and named and name not in named:
                    problems.append("%s: %s is given, but components leaves out %s. Name it there too, or drop %s" % (where, option, name, option))
                if given and "panels" in one and str(given) not in one["panels"]:
                    problems.append("%s: %s takes one of: %s" % (where, option, ", ".join(one["panels"])))
            problems += ["%s: %s is not an option of this index's definition" % (where, option) for option in ON_REQUEST
                         if args.get(option) and option not in {index.flag_of(name) for name in index.DEFINITION["on_request"]}]
        if kind == "reply-budget":  # the script's own word on its panels and limits: which benchmarks have a ladder, one panel for each
            budget = ladders()
            try:
                budget.chosen(argparse.Namespace(panels=",".join(args["panels"]), limits=",".join(map(str, args["limits"])) if args.get("limits") else None))
            except (budget.BudgetError, index.lane.HarnessError) as error:
                problems.append("%s: %s" % (where, error))
        for file in files_of(step):  # the listed models are kept in the same folder under their own names
            listed = next((name for name, model in index.MODELS.items() if isinstance(file, dict) and model["file"] == file_name(file) and model["sha256"] != file["sha256"]), None)
            if listed:
                problems.append("%s: %s is the file name of the listed model %s, which is another file. Give this one another name" % (where, file_name(file), listed))
        if kind == "setup-effects":
            for panel in args.get("panels", []):
                try:
                    index.lane.load_panel(panel)
                except index.lane.HarnessError:
                    problems.append("%s: the lane has no panel %s" % (where, panel))
    return list(dict.fromkeys(problems))


# Where things are -----------------------------------------------------------------------------------------

class Where:
    """One folder for a whole session: the state, the text to paste back, the bundle, every step's folder and log, and the
    model files and server that all steps share, so that nothing is fetched twice."""

    def __init__(self, folder: Any) -> None:
        self.folder = Path(folder).expanduser().resolve()
        self.files, self.steps, self.logs = self.folder / "files", self.folder / "steps", self.folder / "logs"
        self.state, self.summary, self.lock = self.folder / "state.json", self.folder / "summary.txt", self.folder / ".session.lock"

    def step(self, step: Mapping[str, Any]) -> Path:
        return self.steps / step["key"]

    def log(self, step: Mapping[str, Any]) -> Path:
        return self.logs / (step["key"] + ".log")

    def bundle(self, private: bool = False) -> Path:
        return self.folder / ("session-bundle-with-private.tar.gz" if private else "session-bundle.tar.gz")

    def short(self, path: Any) -> str:
        """A path as a person reads it: inside the session folder by its place there, elsewhere with ~ for the home folder."""
        path = Path(path)
        with contextlib.suppress(ValueError):
            return str(path.relative_to(self.folder)) if path != self.folder else tilde(path)
        return tilde(path)


def tilde(path: Any) -> str:
    text, home = str(path), str(Path.home())
    return "~" + text[len(home):] if text == home or text.startswith(home + os.sep) else text


# From a step to command lines --------------------------------------------------------------------------------

def run_folders(step: Mapping[str, Any], where: Where) -> List[Path]:
    """The index runs a step has left: its own folder, or for a batch one folder for each model."""
    folder = where.step(step)
    if step["kind"] == "index":
        return [folder] if (folder / "index-run.json").is_file() else []
    if not folder.is_dir():
        return []
    return sorted(child for child in folder.iterdir() if child.is_dir() and not child.is_symlink() and (child / "index-run.json").is_file())


def _tier_words(tier: str) -> List[str]:
    """--tier and the id, or --tier-name where the id alone could mean another tier of the current index."""
    from infergrade import capability_index as index

    definition, found = index.definition, index.DEFINITION
    try:
        definition.tier_by_id(found, tier)
    except definition.DefinitionError:
        return definition.tier_arguments(found, tier) if tier in found["tiers"] else ["--tier", tier]
    return ["--tier", tier]


def options_of(args: Mapping[str, Any], names: Sequence[str]) -> List[str]:
    """Checked arguments as the scripts' own options: `reply_limits` becomes `--reply-limit a=1 --reply-limit b=2`."""
    words: List[str] = []
    for name in names:
        value, option = args.get(name), "--" + name.replace("_", "-")
        if name == "tier" and value is not None:  # a queue names a tier by its stored id, which can be the name of another tier
            words += _tier_words(value)
            continue
        if value is True:
            words.append(option)
        elif isinstance(value, dict):
            for key, one in value.items():
                words += [option[:-1], "%s=%s" % (key, one)]
        elif isinstance(value, list):
            words += [option, ",".join(str(one) for one in value)]
        elif value is not None and value is not False:
            words += [option, "%g" % value if isinstance(value, float) else str(value)]
    return words


def commands_for(step: Mapping[str, Any], where: Where, queue: Mapping[str, Any], python: Optional[str] = None) -> List[List[str]]:
    """What a step runs: the fetches of the files it names by link, then one of the repository's scripts.

    `python` is the Python the person at the terminal named for the benchmark tools. The index run takes it as its own
    option. The other scripts have no such option and look first at the Python they run under, so all run under it.
    """
    args, kind, folder = step["args"], step["kind"], where.step(step)
    script = [python or sys.executable, str(SCRIPTS[kind if kind != "compare" else "index"])]
    here = ["--output", str(folder), "--files", str(where.files)]
    commands = [[sys.executable, str(SCRIPTS["fetch"]), "fetch-file", "--url", file["url"], "--sha256", file["sha256"], "--bytes", str(file["bytes"]),
                 "--to", str(where.files / file_name(file))] for file in files_of(step) if isinstance(file, dict)]
    if kind == "fetch":
        return commands
    model = args.get("model")
    chosen = ["--model", model] if isinstance(model, str) else [] if model is None else ["--model", str(where.files / file_name(model["file"]))] + (
        ["--sampler", ",".join("%s=%g" % pair for pair in model["sampler"].items()), "--sampler-source", model["sampler_source"]] if "sampler" in model else []) + (
        ["--label", model["label"]] if model.get("label") else [])
    with_python = ["--python", python] if python else []
    if kind == "index":
        words = ["run", *chosen, *options_of(args, ("tier", "components", "cards", "slots", "seed", "hours", "reply_limits", "share_machine", *ON_REQUEST,
                                                    "terminal_bench_turns")), *here, *with_python]
    elif kind == "index-batch":
        words = ["--models", ",".join(args["models"]), *options_of(args, ("tier", "components", "slots", "reply_limits", *ON_REQUEST, "one_at_a_time")),
                 "--folder", str(folder), *with_python]
    elif kind == "reply-budget":
        words = ["run", *chosen, *options_of(args, ("panels", "limits", "slots", "seed", "hours", "cards")), *here, *with_python]
    elif kind == "compare":
        by_id = {one["id"]: one for one in queue["steps"]}
        runs = [run for other in step["compares"] for run in run_folders(by_id[other], where)]
        if len(runs) < 2:
            raise StepError("there are not two index runs to compare yet: %s left %d" % (", ".join(step["compares"]), len(runs)))
        words = ["compare", *map(str, runs), "--json", str(folder / "compare.json"), "--html", str(folder / "compare.html")]
    elif kind == "setup-effects":
        words = ["run", "--reference", str(where.files / file_name(args["reference"]))]
        for file in args.get("variants", []):
            words += ["--variant", str(where.files / file_name(file))]
        for cache in args.get("kv_cache", []):
            words += ["--kv-cache", cache]
        words += [*options_of(args, ("reference_label", "panels", "reply_limit", "slots", "hours", "cards", "margin")), *here]
    else:
        words = ["run", *chosen, *options_of(args, ("quick", "contexts", "parallel", "reply_tokens", "cards", "cpu", "memory_gb", "share_machine", "try_all", "retry_failed",
                                                    "cell_minutes", "request_seconds")), *here]
    return commands + [script + words]


def plan_commands(step: Mapping[str, Any], where: Where) -> List[List[str]]:
    """The scripts' own `plan` for this step, where a script has one and the model is a listed one."""
    args, kind = step["args"], step["kind"]
    if kind == "index" and isinstance(args["model"], str):
        return [[sys.executable, str(SCRIPTS["index"]), "plan", "--model", args["model"], *options_of(args, ("tier", "components", "slots", "reply_limits", *ON_REQUEST))]]
    if kind == "index-batch":
        return [[sys.executable, str(SCRIPTS["index"]), "plan", "--model", name, *options_of(args, ("tier", "components", "slots", "reply_limits", *ON_REQUEST))]
                for name in args["models"]]
    if kind == "reply-budget" and isinstance(args["model"], str):
        return [[sys.executable, str(SCRIPTS["reply-budget"]), "plan", "--model", args["model"], *options_of(args, ("panels", "limits", "slots", "seed", "hours"))]]
    if kind == "speed-grid" and isinstance(args["model"], str):
        return [[sys.executable, str(SCRIPTS["speed-grid"]), "plan", "--model", args["model"], "--files", str(where.files),
                 *options_of(args, ("quick", "contexts", "parallel", "reply_tokens", "cards", "cpu", "memory_gb"))]]
    return []


def shown(command: Sequence[str], where: Where) -> str:
    """A command line as a person would type it from the checkout."""
    words = ["python3" if place == 0 and word == sys.executable and len(command) > 1 else word for place, word in enumerate(command)]
    words = [str(Path(word).relative_to(ROOT)) if word.startswith(str(ROOT) + os.sep) else tilde(word) for word in words]
    return " ".join(words)


# The state --------------------------------------------------------------------------------------------------
# state.json holds one record for each step that was ever started, under the step's key: its id and the first eight
# digits of its definition's digest. A step with a changed definition has another key, so the old record and the
# old folder stay as they are. Paths are kept as places inside the session folder.

def load_state(where: Where) -> Dict[str, Any]:
    if not where.state.is_file():
        return {"version": VERSION, "steps": {}}
    try:
        state = json.loads(where.state.read_text(encoding="utf-8"))
        state["steps"].items()
        return state
    except (ValueError, KeyError, AttributeError, TypeError):
        raise StepError("%s cannot be read. Move it away to start the session over; the step folders stay" % where.state) from None


def command_of(pid: Optional[int]) -> str:
    """The command line of a running process, or nothing."""
    if not pid:
        return ""
    try:
        return subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def session_running(state: Mapping[str, Any]) -> Optional[int]:
    """The process of the session that works in this folder now, if there is one."""
    pid = (state.get("session") or {}).get("pid")
    return pid if pid and pid != os.getpid() and Path(__file__).name in command_of(pid) else None


def outlived(record: Mapping[str, Any]) -> Optional[int]:
    """The process of a step that is still at work although no session is: a kill of the session alone leaves its step running."""
    return record["pid"] if record.get("state") == "running" and any(path.name in command_of(record.get("pid")) for path in SCRIPTS.values()) else None


def standing(queue: Mapping[str, Any], state: Mapping[str, Any], retry_failed: bool = False, live: bool = True) -> List[Dict[str, Any]]:
    """Every step of the queue with where it stands: done, running, stopped, failed, left, blocked or waiting, and why.

    `left` is a step that failed MOST_TRIES times and is not tried again. `blocked` is a step whose turn came or would
    come while a step it waits for has failed; `waiting` is one whose turn has not come.
    `live` says whether a session is at work: without one, a step recorded as running was cut off, and continues.
    """
    found: Dict[str, Dict[str, Any]] = {}
    for step in queue["steps"]:
        record = state["steps"].get(step["key"]) or {}
        was = record.get("state")
        if was == "running" and not live:
            was = "stopped"
        one = {"id": step["id"], "kind": step["kind"], "key": step["key"], "state": "waiting", "why": "", "waits": [], "record": record, "step": step}
        # Before it starts, a step waits for what it needs and for the files it works from to be done. A comparison waits only for
        # its runs to have ended: a run that ended without a full index can still be compared on what it has.
        firm = [other for other in after(step) if other not in step["compares"] or other in step["needs"]]
        waits = [other for other in firm if found[other]["state"] != "done"] + [
            other for other in step["compares"] if other not in firm and found[other]["state"] not in ("done", "failed", "left")]
        # What it worked from has run again since: a clock can be set back, so this goes by the number of tries.
        newer = [other for other, tries in (record.get("worked_from") or {}).items() if other in found and found[other]["record"].get("tries", 0) != tries]
        if was == "done" and not newer:
            one["state"] = "done"  # `needs` only says when a step may start: what is done stays done, whatever became of the steps before it
        elif was == "running":
            one["state"] = "running"
        elif waits:
            one["waits"] = waits  # nothing starts while it waits, whatever its own state was
            failed = [other for other in waits if found[other]["state"] in ("failed", "left", "blocked")]
            if failed:
                one.update(state="blocked", why="needs %s, which %s" % (failed[0], "did not run" if found[failed[0]]["state"] == "blocked" else "failed"))
            else:
                one["why"] = "after %s" % ", ".join(waits)
        elif was == "failed" and record.get("failures", 0) >= MOST_TRIES and not retry_failed:
            one.update(state="left", why="failed %d times and is not tried again. --retry-failed tries it once more" % record["failures"])
        elif was in ("failed", "stopped"):
            one.update(state=was, why="the same command tries it again" if was == "failed" else "the same command continues it")
        elif was == "done":
            one["why"] = "runs again: %s ran again since" % ", ".join(newer)
        found[step["id"]] = one
    return list(found.values())


def lasted(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    return "%d s" % seconds if seconds < 90 else "%d min" % round(seconds / 60) if seconds < 5400 else "%.1f h" % (seconds / 3600)


def so_far(record: Mapping[str, Any], running: bool) -> Optional[float]:
    """The time a step has taken over all its tries, with the try that is under way."""
    if not record:
        return None
    return (record.get("seconds") or 0) + (max(0.0, time.time() - record["started"]) if running and record.get("started") else 0)


# Running one step ---------------------------------------------------------------------------------------------

class Stop:
    """Ctrl-C, `kill` and a lost terminal ask the running step to stop in order, once. The step's script keeps what is
    finished and continues when called again. Python takes signals only in the main thread."""

    def __init__(self) -> None:
        self.asked = 0

    def __call__(self, *_args: Any) -> None:
        self.asked += 1

    @contextlib.contextmanager
    def listening(self) -> Iterator[None]:
        before = {number: signal.signal(number, self) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            yield
        finally:
            for number, handler in before.items():
                signal.signal(number, handler if handler is not None else signal.SIG_DFL)


def make_ready(step: Mapping[str, Any], where: Where) -> None:
    folder = where.step(step)
    folder.mkdir(parents=True, exist_ok=True)
    where.logs.mkdir(parents=True, exist_ok=True)
    where.files.mkdir(parents=True, exist_ok=True)
    if step["kind"] == "compare":  # a try that refuses or cannot start must not leave the verdict of an earlier try in its place
        for name in ("compare.json", "compare.html", "compare.txt"):
            with contextlib.suppress(FileNotFoundError):
                (folder / name).unlink()
    if step["kind"] == "index-batch":
        # The batch keeps models and the server in `files` inside its own folder, and has no option for another place.
        # A link there to the session's files lets it use what earlier steps fetched.
        inside = folder / "files"
        if not inside.is_symlink() and not inside.exists():
            inside.symlink_to(os.path.relpath(where.files, folder), target_is_directory=True)


def show_new(log: Path, read_to: Dict[str, int], before: str = "") -> None:
    """Print the whole lines that a log has gained since the last look."""
    try:
        with log.open("rb") as handle:
            handle.seek(read_to.get(str(log), 0))
            text = handle.read()
    except OSError:
        return
    whole_lines = text[:text.rfind(b"\n") + 1]
    read_to[str(log)] = read_to.get(str(log), 0) + len(whole_lines)
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.write("".join(before + line + "\n" for line in whole_lines.decode("utf-8", "replace").splitlines()))
        sys.stdout.flush()


def ended_in_order(process: Any, name: str) -> Optional[int]:
    """After an error of this command itself: ask the step's process to stop as Ctrl-C would, once, and wait for it.
    Returns how it ended, or None if it is still at work after LAST_WAIT seconds."""
    if process.poll() is None:
        say("\nstopping %s in order, after an error of this command. Its finished work is kept." % name)
        with contextlib.suppress(OSError):
            process.send_signal(signal.SIGINT)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=LAST_WAIT)
    return process.poll()


def run_step(step: Mapping[str, Any], where: Where, queue: Mapping[str, Any], record: Dict[str, Any], stop: Stop, save: Callable[[], None],
             python: Optional[str] = None, worked_from: Optional[Mapping[str, int]] = None) -> None:
    """Run or continue one step, each of its commands in a process of its own, and note how it ended in `record`.

    The process writes straight into the step's log, and this command reads the log to show it. So a step does not
    depend on this command staying alive, and its log is complete whatever happens to the terminal.
    `worked_from` is how often each step that this one works from had been tried when this one began.

    No way out of here leaves a step's process at work without a word: on any error after it started, a full disk
    when the state is saved for one, it is stopped in order first. If it does not stop, the record keeps it as running
    with its process, where the next call finds it.
    """
    record.update(id=step["id"], kind=step["kind"], digest=step["digest"], state="running", tries=record.get("tries", 0) + 1, started=time.time(), ended=None,
                  exit_code=None, problem=None, pid=None, folder=where.short(where.step(step)), log=where.short(where.log(step)), worked_from=dict(worked_from or {}))
    began, code, number, commands, process = time.monotonic(), None, 0, [], None
    try:
        make_ready(step, where)
        commands = commands_for(step, where, queue, python)
        save()
        with where.log(step).open("ab") as written:
            read_to = {str(where.log(step)): written.tell()}
            # Each run of a batch writes a log of its own beside its folder. What was there before this try is not shown again.
            read_to.update({str(log): log.stat().st_size for log in where.step(step).glob("*.log")})
            for number, command in enumerate(commands, 1):
                written.write(("\n== %s, try %d: %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), record["tries"], shown(command, where))).encode())
                written.flush()
                mark = written.tell()
                process = subprocess.Popen(command, stdout=written, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(where.folder), start_new_session=True,
                                           env={**os.environ, "PYTHONUNBUFFERED": "1"})
                try:
                    record["pid"] = process.pid
                    save()
                    told = 0
                    while True:
                        code = process.poll()
                        show_new(where.log(step), read_to)
                        if step["kind"] == "index-batch":
                            for log in sorted(where.step(step).glob("*.log")):
                                show_new(log, read_to, "[%s] " % log.stem)
                        if code is not None:
                            break
                        if stop.asked and not told:
                            process.send_signal(signal.SIGINT)  # once: every script takes it as Ctrl-C and stops in order
                            say("\nstopping %s in order. Its finished work is kept. This can take a minute." % step["id"])
                        elif stop.asked > told:
                            say("still stopping %s (process %d). Wait for it: a second signal could cut it off while it saves." % (step["id"], process.pid))
                        told = stop.asked
                        time.sleep(POLL)
                except BaseException:
                    code = ended_in_order(process, step["id"])
                    raise
                if step["kind"] == "compare" and number == len(commands):  # what the comparison printed is one of its outputs
                    with where.log(step).open("rb") as whole_log:
                        whole_log.seek(mark)
                        (where.step(step) / "compare.txt").write_bytes(whole_log.read())
                if code != 0 or stop.asked:
                    break
    except (StepError, OSError) as error:
        record["problem"] = ("was stopped after an error of this command: %s" if process else "did not start: %s") % error
    if process is not None and process.poll() is None:  # it did not stop when asked: it stays on record as running, with its process
        say("%s did not stop within %d minutes and is still at work as process %d." % (step["id"], LAST_WAIT // 60, process.pid))
        save()
        return
    # The scripts end with 0 when all is done, 3 when they were stopped, and 2 when something is missing or was refused.
    done = code == 0 and number == len(commands) and not record["problem"]
    record.update(state="done" if done else "stopped" if (stop.asked or code == 3) and not record["problem"] else "failed", exit_code=code, pid=None, ended=time.time(),
                  seconds=round((record.get("seconds") or 0) + time.monotonic() - began, 1))
    record["failures"] = 0 if done else record.get("failures", 0) + (record["state"] == "failed")
    save()


# What comes back ------------------------------------------------------------------------------------------------

def paragraphs(path: Path) -> List[List[str]]:
    """A text report as blocks of lines, split at its empty lines. Nothing if there is no report."""
    if not path.is_file():
        return []
    blocks: List[List[str]] = [[]]
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            blocks[-1].append(line.rstrip())
        elif blocks[-1]:
            blocks.append([])
    return [block for block in blocks if block]


def last_lines(path: Path, count: int) -> List[str]:
    """The end of a log, of its last try alone: a step's log keeps every try, and an earlier try's words are not this one's."""
    if not path.is_file():
        return []
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 16384))
        text = handle.read().decode("utf-8", "replace")
    lines: List[str] = []
    tries = None
    for line in text.splitlines():
        header = re.match(r"== .*?, try (\d+): ", line)
        if header:
            lines, tries = lines if header.group(1) == tries else [], header.group(1)
        elif line.strip():
            lines.append(line.rstrip())
    return lines[-count:]


def index_lines(folder: Path, where: Where) -> List[str]:
    """Of an index run's report, as the script printed them: the model, the setup, the headline with its categories and whether it is
    verified, and the component table, which says for each benchmark what share of its replies reached an answer and what share ran out."""
    blocks = paragraphs(folder / "index-report.txt")
    if not blocks:
        return []
    lines = [line for block in blocks for line in block if line.startswith(("Model ", "Setup "))]
    for start in ("INDEX", "component "):
        lines += next((block for block in blocks if block[0].startswith(start)), [])
        if start == "INDEX":  # whether the index is verified is said among what to read before using a score, in full: that one line belongs here
            lines += [line for block in blocks if block[0].startswith("Read before using a score") for line in block if line.startswith("  The index") and "erified: " in line[:40]]
    # Under the table: why a row has no share of replies that reached an answer, what the hours of the other tiers are, and what they lack.
    lines += [line for block in blocks for line in block if line.startswith((
        "No share that reached an answer", "At the speed and reply lengths seen here", "Not in those figures", "This run shared the machine"))]
    notes = next((len([line for line in block[1:] if line not in lines]) for block in blocks if block[0].startswith("Read before using a score")), 0)
    return lines + ["%sFull report: %s" % ("%d line%s under \"Read before using a score\" %s in the full report. " % (notes, "" if notes == 1 else "s", "is" if notes == 1 else "are")
                                           if notes else "", where.short(folder / "index-report.txt"))]


def compare_lines(folder: Path, where: Where) -> List[str]:
    """Of a comparison, as the script printed it: what it says about the runs under its table, and one verdict line for each pair.

    Left to the full comparison: the table, whose scores are in each run's own report, the differences by component, and the
    standing sentences. A comparison that refused has printed why, and that is all there is.
    """
    blocks = paragraphs(folder / "compare.txt")
    lines = [line.strip() for block in blocks if not block[0].startswith(("Capability index, tier", "model ")) for line in block
             if not line.startswith(("†", "* ", "Each interval treats", "      ", "/"))]
    if not blocks:
        return []
    return lines + ["Full comparison: %s%s" % (where.short(folder / "compare.txt"), " and compare.html beside it" if (folder / "compare.html").is_file() else "")]


def effects_lines(folder: Path, where: Where) -> List[str]:
    """Of a setup-effects report: the reference, and the result line of each variant."""
    try:
        found = json.loads((folder / "effects-report.json").read_text(encoding="utf-8"))
        lines = ["Reference   %s, tolerated loss %g points" % (found["reference"]["label"], 100 * found["margin"])]
        lines += ["%s: Against the reference: %s." % (variant["label"], variant["result"]["words"]) for variant in found["variants"]]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return lines + ["Full report: %s" % where.short(folder / "effects-report.txt")]


def budget_lines(folder: Path, where: Where) -> List[str]:
    """Of a reply-budget report: the result of each benchmark's ladder, in the report's own sentence."""
    try:
        found = json.loads((folder / "budget-report.json").read_text(encoding="utf-8"))
        lines = ["%s (%s): %s" % (one["name"], one["panel"], one["conclusion"]) for one in found["benchmarks"]]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return lines + ["Full report: %s" % where.short(folder / "budget-report.txt")]


def speed_lines(folder: Path, where: Where) -> List[str]:
    """Of a speed grid: the model, whether the times are evidence, the table, and the cells without a number."""
    blocks = paragraphs(folder / "speed-grid-report.txt")
    if not blocks:
        return []
    lines = [line for block in blocks for line in block if line.startswith(("Model ", "Machine "))]
    for start in ("NOT SPEED EVIDENCE", "context", "Cells without a number"):
        lines += next((block for block in blocks if block[0].lstrip().startswith(start)), [])
    return lines + ["Full report: %s" % where.short(folder / "speed-grid-report.txt")]


def step_lines(one: Mapping[str, Any], where: Where) -> List[str]:
    """What one step has to show, short enough to paste: its reports' own lines, and the end of its log if it did not finish."""
    step, folder = one["step"], where.step(one["step"])
    lines: List[str] = []
    if one["state"] in ("waiting", "blocked"):  # what an earlier try left is not what this step would find now, so it is named and not shown
        return ["It finished before, and what it works from has run again since. What it found then is under %s." % where.short(folder)] if one["record"].get("state") == "done" else []
    if step["kind"] == "index":
        lines = index_lines(folder, where)
    elif step["kind"] == "index-batch":  # one block for each model, each with its own limit and an empty line between two
        blocks = [at_most(index_lines(run, where), where.short(run)) for run in run_folders(step, where)] + [at_most(why_not_done(one, where, 6), where.short(folder))]
        return [line for block in blocks if block for line in ["", *block]][1:]
    elif step["kind"] == "fetch":
        file = where.files / file_name(step["args"])
        lines = ["%s, %s, in %s" % (file.name, size_words(file.stat().st_size), where.short(where.files))] if file.is_file() else []
    elif step["kind"] == "compare":  # what a comparison printed is its log, so a refusal is in these lines already
        return at_most(compare_lines(folder, where) or why_not_done(one, where, 14), where.short(folder))
    elif step["kind"] == "setup-effects":
        lines = effects_lines(folder, where)
    elif step["kind"] == "speed-grid":
        lines = speed_lines(folder, where)
    elif step["kind"] == "reply-budget":
        lines = budget_lines(folder, where)
    return at_most(lines + why_not_done(one, where, 8 if lines else 14), where.short(folder))


def why_not_done(one: Mapping[str, Any], where: Where, count: int) -> List[str]:
    """For a step that failed or was stopped: why it did not start, or the last lines of its log, and of a batch's log for each model."""
    step, record, folder = one["step"], one["record"], where.step(one["step"])
    if record.get("problem"):
        return [record["problem"][0].upper() + record["problem"][1:]]
    if one["state"] not in ("failed", "left", "stopped"):
        return []
    lines: List[str] = []
    for log in [where.log(step)] + (sorted(folder.glob("*.log")) if step["kind"] == "index-batch" and folder.is_dir() else []):
        tail = last_lines(log, count)
        if tail:
            lines += ["The end of %s:" % where.short(log)] + ["  | " + line for line in tail]
    return lines


def at_most(lines: List[str], folder: str) -> List[str]:
    if len(lines) <= MOST_LINES:
        return lines
    return lines[:MOST_LINES - 1] + ["... %d more lines, in the reports under %s" % (len(lines) - MOST_LINES + 1, folder)]


WORDS = {"done": "done", "running": "running", "stopped": "stopped", "failed": "FAILED", "left": "FAILED", "blocked": "not run", "waiting": "not run yet"}


def headline(one: Mapping[str, Any], number: int, of: int) -> str:
    record, state = one["record"], one["state"]
    words = WORDS[state]
    if state in ("failed", "left") and record.get("exit_code") is not None:
        words += " (exit %s)" % record["exit_code"]
    took = so_far(record, state == "running")
    parts = [words] + (["%s%s" % (lasted(took), " so far" if state in ("running", "stopped") else "")] if took is not None and state not in ("blocked", "waiting") else [])
    if record.get("tries", 0) > 1 and state not in ("blocked", "waiting"):
        parts.append("%d tries" % record["tries"])
    return "[%d/%d] %s · %s · %s%s" % (number, of, one["id"], one["kind"], " · ".join(parts), ": %s" % one["why"] if one["why"] else "")


def commit() -> str:
    try:
        done = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short=10", "HEAD"], capture_output=True, text=True, timeout=60)
        return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def summary_text(queue: Mapping[str, Any], where: Where, state: Mapping[str, Any], retry_failed: bool = False, live: bool = False) -> str:
    """The text to paste back: where every step stands, and the short form of what each finished one found."""
    steps = standing(queue, state, retry_failed, live)
    counts = {name: sum(one["state"] in states for one in steps) for name, states in (
        ("done", ("done",)), ("failed", ("failed", "left")), ("stopped", ("stopped",)), ("running", ("running",)), ("not run", ("blocked", "waiting")))}
    spent = sum(so_far(one["record"], one["state"] == "running") or 0 for one in steps)
    lines = ["======== InferGrade server session: paste from here ========",
             "Session   %s · queue %s at commit %s · written %s" % (queue["session"], queue["sha256"][:10], state.get("commit") or commit(), time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())),
             "Machine   %s" % (state.get("machine") or "not looked at yet"),
             "Steps     %s · %s of step time" % (" · ".join("%d %s" % (count, name) for name, count in counts.items() if count) or "none", lasted(spent)),
             "Folder    %s" % tilde(where.folder)]
    for number, one in enumerate(steps, 1):
        lines += ["", headline(one, number, len(steps))] + [("    " + line).rstrip() for line in step_lines(one, where)]
    kept = sorted(record.get("folder") or key for key, record in state["steps"].items() if key not in {one["key"] for one in steps})
    if kept:
        lines += ["", "Kept from earlier definitions of steps, untouched: %s" % ", ".join(kept)]
    lines += ["", "======== end. The bundle with every report: %s ========" % tilde(where.bundle())]
    return "\n".join(lines) + "\n"


def bundle_files(where: Where, private: bool = False) -> Tuple[Dict[str, Path], List[str]]:
    """What the bundle takes, by its name inside the bundle, and what it leaves out for its size.

    Reports by their names, the session's own logs, and a batch's log for each model. Never a link, never anything in
    the shared files folder, and nothing from a `private` folder, where questions, replies and server logs are, unless asked.
    """
    found: Dict[str, Path] = {}
    large: List[str] = []
    for top in (where.steps, where.logs):
        for folder, inside, names in os.walk(str(top)):
            here = Path(folder)
            kept_private = private and "private" in here.relative_to(where.folder).parts
            inside[:] = sorted(name for name in inside if not (here / name).is_symlink() and name != "files" and (private or name != "private"))
            for name in sorted(names):
                path = here / name
                at_top = top == where.logs or len(here.relative_to(where.steps).parts) == 1
                wanted = name in REPORTS or any(fnmatch.fnmatch(name, pattern) for pattern in REPORT_PATTERNS) or (name.endswith(".log") and at_top) or kept_private
                if not wanted or path.is_symlink() or not path.is_file() or name.lower().endswith(".gguf"):
                    continue
                if path.stat().st_size > MOST_BYTES:
                    large.append(where.short(path))
                    continue
                found[str(path.relative_to(where.folder))] = path
    return found, large


def write_bundle(queue: Mapping[str, Any], where: Where, private: bool = False) -> Tuple[Path, int, List[str]]:
    """One file to carry off the server: every report, the state, the text to paste back and the queue as it was read."""
    files, large = bundle_files(where, private)
    for name, path in (("state.json", where.state), ("summary.txt", where.summary)):
        if path.is_file():
            files[name] = path
    target, top = where.bundle(private), "session-%s" % queue["session"]
    unfinished = target.with_name(".%s.unfinished-%d" % (target.name, os.getpid()))
    sums = []
    try:
        with contextlib.suppress(FileNotFoundError):
            unfinished.unlink()
        # For its owner alone: it holds logs with this machine's paths, and with `private` the questions and the replies,
        # which the lane keeps in folders that no other account can read.
        with os.fdopen(os.open(str(unfinished), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle, tarfile.open(fileobj=handle, mode="w:gz") as bundle:
            def add(name: str, data: bytes) -> None:
                info = tarfile.TarInfo("%s/%s" % (top, name))
                info.size, info.mtime, info.mode = len(data), int(time.time()), 0o644
                bundle.addfile(info, io.BytesIO(data))
                sums.append("%s  %s\n" % (hashlib.sha256(data).hexdigest(), name))

            add("queue.json", queue["text"].encode())
            for name, path in sorted(files.items()):
                try:
                    data = path.read_bytes()
                except OSError:  # a file that a running step replaces at this moment is in the next bundle
                    continue
                add(name, data)
            add("SHA256SUMS", "".join(sorted(sums)).encode())
        os.replace(str(unfinished), str(target))
    finally:  # a bundle that could not be finished leaves nothing behind, least of all on a full disk
        with contextlib.suppress(OSError):
            unfinished.unlink()
    return target, target.stat().st_size, large


def size_words(count: float) -> str:
    return "%.1f GB" % (count / GB) if count >= GB / 10 else "%.1f MB" % (count / 1e6) if count >= 1e5 else "%d KB" % max(1, round(count / 1e3))


def write_back(queue: Mapping[str, Any], where: Where, state: Mapping[str, Any], private: bool = False, retry_failed: bool = False, live: bool = False) -> str:
    """Write the text to paste back and the bundle, and return the text with the bundle's size under it."""
    text = summary_text(queue, where, state, retry_failed, live)
    unfinished = where.summary.with_name(".summary.txt.unfinished-%d" % os.getpid())
    # Neither file is worth a session: if one cannot be written, a full disk for one, the text is still printed and says so.
    try:
        unfinished.write_text(text, encoding="utf-8")
        os.replace(str(unfinished), str(where.summary))
    except OSError as error:
        with contextlib.suppress(OSError):
            unfinished.unlink()
        text += "Not kept  %s could not be written (%s). The text above is whole.\n" % (tilde(where.summary), error.strerror or error)
    try:
        target, size, large = write_bundle(queue, where, private)
    except (OSError, tarfile.TarError) as error:
        return text + "Bundle    could not be written (%s). The reports themselves are under %s. `summary` writes it again.\n" % (
            getattr(error, "strerror", None) or error, tilde(where.steps))
    text += "Bundle    %s (%s)%s\n" % (tilde(target), size_words(size), ", with the private logs: questions and replies are in it" if private else "")
    if large:
        text += "          Left out for their size: %s\n" % ", ".join(large)
    return text


# Before anything runs ---------------------------------------------------------------------------------------------

def asks(step: Mapping[str, Any], index: Any) -> Dict[str, Any]:
    """What a step needs from the machine: its benchmark tools, Docker, the cards it names, and whether it has conversations with a customer."""
    args, kind = step["args"], step["kind"]
    found: Dict[str, Any] = {"harnesses": set(), "docker": None, "docker_for_shown_only": False, "programs": None, "cards": [], "customer": False, "without_customer": None}
    if kind in RUNS:
        tier = index.TIERS.get(args.get("tier", "quick"), {})
        # What the tier asks or the queue names, and what an option of its own brings: the definition says which option brings which benchmark.
        asked = list(args.get("components") or tier) + [name for name in index.DEFINITION["on_request"] if args.get(index.flag_of(name))]
        components = [name for name in dict.fromkeys(asked) if name in index.COMPONENTS]
        found["harnesses"] = {index.COMPONENTS[name]["harness"] for name in components}
        needy = [index.COMPONENTS[name]["name"] for name in components if index.COMPONENTS[name].get("needs_docker")]
        # A component that was asked for by name is refused without Docker. One that only the tier brings is left out.
        found["docker"] = None if not needy else ("refused" if args.get("components") or args.get("terminal_bench") else "left out", needy)
        # What needs Docker may be only shown beside the index. Then the index loses nothing without it.
        found["docker_for_shown_only"] = bool(needy) and all(index.COMPONENTS[name].get("diagnostic") for name in components if index.COMPONENTS[name].get("needs_docker"))
        found["customer"] = any(index.COMPONENTS[name].get("needs_customer") for name in components)
        found["without_customer"] = index.left_out_words([name for name in components if index.COMPONENTS[name].get("needs_customer")], components) if found["customer"] else None
        # A benchmark that is graded by running the model's programs needs a sandbox: refused without one when named, and otherwise left out.
        programs = [name for name in components if index.COMPONENTS[name].get("model_code")]
        found["programs"] = ("refused" if args.get("components") else "left out", index.left_out_words(programs, components)) if programs else None
    elif kind == "setup-effects":
        found["harnesses"] = {"evalscope", "inspect"}
    elif kind == "speed-grid":
        found["harnesses"] = {"aiperf", "evalscope"}
    elif kind == "reply-budget":
        components = []
        for panel in args["panels"]:
            with contextlib.suppress(Exception):  # a panel without a ladder is said with the queue's other unknown names
                components.append(ladders().supported(panel)[0])
        found["harnesses"] = {index.COMPONENTS[name]["harness"] for name in components}
        # A ladder names its benchmarks, so one that is graded by running the model's programs is refused where there is no sandbox.
        programs = [index.COMPONENTS[name]["name"] for name in components if index.COMPONENTS[name].get("model_code")]
        found["programs"] = ("refused", "%s has no ladder" % ", ".join(programs)) if programs else None
    if args.get("cards"):
        found["cards"] = args["cards"].split(",")
    elif isinstance(args.get("model"), str) and args["model"] in index.MODELS and not args.get("cpu"):
        found["cards"] = index.MODELS[args["model"]]["cards"].split(",")
    elif kind == "index-batch":
        found["cards"] = sorted({card for name in args["models"] if name in index.MODELS for card in index.MODELS[name]["cards"].split(",")})
    elif kind in ("setup-effects", "index", "speed-grid", "reply-budget") and not args.get("cpu"):
        found["cards"] = ["0"]
    return found


def tool_folders(step: Mapping[str, Any], index: Any, cards_here: Sequence[str]) -> List[Path]:
    """The folders a step keeps its benchmark tools in. A run that leaves a card to another run has a folder of its own."""
    args, kind, wants = step["args"], step["kind"], asks(step, index)
    if kind in ("fetch", "compare"):
        return []
    if kind == "index-batch":
        if args.get("one_at_a_time") or args.get("terminal_bench") or len(cards_here) < 2:
            return [index.cache_for(None, False)]
        small = [name for name in args["models"] if len(index.MODELS.get(name, {}).get("cards", "0").split(",")) < len(cards_here)]
        return [index.cache_for(card, True) for card in cards_here[:len(small)]] + ([index.cache_for(None, False)] if len(small) < len(args["models"]) else [])
    shared = bool(args.get("share_machine")) and kind in ("index", "speed-grid")
    return [index.cache_for(",".join(sorted(wants["cards"])) or None, shared)]


def needed(queue: Mapping[str, Any], where: Where, kind: str, cards_here: Sequence[str], docker: bool) -> Dict[str, Any]:
    """What a session fetches and how much disk it takes, as far as this command can know. Sizes are rough but the files' own."""
    index = tools()
    files: Dict[str, int] = {}
    tool_homes: Dict[str, Path] = {}
    scicode = mrcr = programs = False
    for step in queue["steps"]:
        args, wants = step["args"], asks(step, index)
        for name in args.get("models", []) + ([args["model"]] if isinstance(args.get("model"), str) else []) + ([index.CUSTOMER.get("model")] if wants["customer"] else []):
            if name in index.MODELS:
                files[index.MODELS[name]["file"]] = index.MODELS[name]["bytes"]
        for file in files_of(step):
            if isinstance(file, dict):
                files[file_name(file)] = file["bytes"]
        for folder in tool_folders(step, index, cards_here):
            tool_homes[str(folder)] = folder
        if step["kind"] in RUNS:
            tier = index.TIERS.get(args.get("tier", "quick"), {})
            mrcr = mrcr or "mrcr" in (args.get("components") or tier)
            scicode = scicode or (docker and "scicode" in (args.get("components") or tier))
            programs = programs or bool(wants["programs"])
    lines, here, tools_bytes = [], 0.0, 0.0
    for name, size in files.items():
        present = (where.files / name).is_file() and (where.files / name).stat().st_size == size
        here += 0 if present else size
        lines.append(("%s" % name, size, "already here" if present else "to fetch"))
    try:
        pin = index.runtime_pin(kind)
        present = (where.files / index.RUNTIMES[kind]).is_dir()
        here += 0 if present else 2 * pin["size_bytes"]
        lines.append(("the pinned llama-server", pin["size_bytes"], "already here" if present else "to fetch, and as much again unpacked"))
    except (index.IndexError_, KeyError, OSError, ValueError):
        lines.append(("the pinned llama-server", 0, "no pinned server is listed for this machine"))
    # A tool folder that is there is taken to be complete. One that is not is installed on first use, with the data of its benchmarks.
    new_homes = [folder for folder in tool_homes.values() if not folder.is_dir()]
    each = TOOLS_GB + (MRCR_GB if mrcr else 0) + (SCICODE_GB if scicode else 0) + (PROGRAMS_GB if programs else 0)
    if tool_homes:
        tools_bytes = len(new_homes) * each * GB
        lines.append(("benchmark tools", tools_bytes, "already here" if not new_homes else "to install: %d tool folder%s of about %.1f GB%s%s" % (
            len(new_homes), "" if len(new_homes) == 1 else "s", each, " with MRCR's conversations and SciCode's test data" if mrcr and scicode else " with SciCode's test data" if scicode else "",
            ". Runs that share the machine each keep their own" if len(new_homes) > 1 else "")))
    here += RESULTS_GB * GB * len(queue["steps"])
    return {"lines": lines, "session_bytes": here, "tools_bytes": tools_bytes, "tools_folder": index.lane.default_cache()}


def free_bytes(folder: Path) -> Tuple[int, int]:
    """Free disk where this folder is or will be, and the device it is on."""
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(str(folder)).free, folder.stat().st_dev


def look(queue: Mapping[str, Any], where: Where, state: Mapping[str, Any], python: Optional[str] = None) -> Dict[str, Any]:
    """Everything the checks go by, read from the machine once. A fact that could not be read is None, and the check says so."""
    index = tools()
    packet, lane = index.packet, index.lane
    facts: Dict[str, Any] = {"kind": None, "kind_problem": None, "gpus": [], "os": None, "docker": False, "competing": None, "tmux": bool(os.environ.get("TMUX") or os.environ.get("STY")),
                             "python": [], "customer": [], "sandbox": [], "left_running": [], "unknown": unknown_names(queue)}
    try:
        facts["kind"] = index.accelerator()
    except index.IndexError_ as error:
        facts["kind_problem"] = str(error)
    kind = facts["kind"] or "cpu"
    with contextlib.suppress(Exception):  # a missing nvidia-smi or /proc leaves the lists empty, and the checks say what that means
        seen = packet.inventory(kind)
        facts.update(gpus=seen["gpus"], os=seen["os"], docker=bool(seen["docker"]))
    facts["system"] = (platform.system(), platform.machine())
    facts["session"] = session_running(state)  # while one is at work, its own model server and its own running step are expected
    with contextlib.suppress(Exception):
        facts["competing"] = False if facts["session"] else lane.competing_benchmark()
    cards_here = [gpu["index"] for gpu in facts["gpus"]]
    if python and not index.python_version(python):  # every step is started with it, also when the tools are installed already
        facts["python"].append("--python %s is not a Python that runs. Give the path of a Python 3.11 to 3.13, or leave --python out" % python)
    for step in queue["steps"]:
        wants = asks(step, index)
        for folder in tool_folders(step, index, cards_here):
            with contextlib.suppress(Exception):
                problem = index.harness_python_problem(wants["harnesses"], python, folder)
                if problem and tool_free(problem) not in map(tool_free, facts["python"]):  # one line for one cause, whichever tool names it
                    facts["python"].append(problem)
        if wants["programs"]:  # the model's programs are tested in a sandbox or not at all
            with contextlib.suppress(Exception):
                problem = next((found for found in (index.sandbox_problem(folder) for folder in tool_folders(step, index, cards_here)) if found), None)
                if problem:
                    facts["sandbox"].append((wants["programs"][0], "%s in step %s: no sandbox for the programs that the model writes. %s" % (wants["programs"][1], step["id"], problem)))
        if wants["customer"] and step["kind"] == "index" and isinstance(step["args"]["model"], str):
            with contextlib.suppress(Exception):
                problem = index.customer_problem(kind, index.MODELS[step["args"]["model"]], bool(step["args"].get("share_machine")))
                if problem:
                    facts["customer"].append("%s: %s" % (step["id"], problem))
    facts["left_running"] = [(record.get("id") or key, record["pid"]) for key, record in state["steps"].items() if not facts["session"] and outlived(record)]
    facts["needed"] = needed(queue, where, kind, cards_here, facts["docker"])
    facts["free"], facts["free_tools"] = free_bytes(where.folder), free_bytes(facts["needed"]["tools_folder"])
    facts["wants"] = {step["id"]: asks(step, index) for step in queue["steps"]}
    return facts


def tool_free(problem: str) -> str:
    return re.sub(r"\(\w+\)", "", problem)


def machine_line(facts: Mapping[str, Any]) -> str:
    gpus = facts.get("gpus") or []
    names = sorted({gpu.get("name") or "card" for gpu in gpus})
    cards = "%d x %s (%s GB), driver %s" % (len(gpus), " / ".join(names), ", ".join(sorted({"%.0f" % (float(gpu.get("memory.total") or 0) / 1024) for gpu in gpus})),
                                           gpus[0].get("driver_version") or "unknown") if gpus else "no NVIDIA card (%s)" % (facts.get("kind") or "unknown")
    return "%s · %s · Docker %s" % (cards, facts.get("os") or "unknown system", "yes" if facts.get("docker") else "no")


def checks(queue: Mapping[str, Any], where: Where, facts: Mapping[str, Any]) -> List[Tuple[str, str, str]]:
    """Every check at once, as (level, what was found, the fix). Level `stop` keeps the session from starting, `note` does not."""
    found: List[Tuple[str, str, str]] = []
    steps = queue["steps"]
    for problem in facts["unknown"]:
        found.append(("stop", problem, "This is in the queue file, not on this machine. Say so to whoever wrote it."))
    if facts["kind_problem"]:
        found.append(("stop", facts["kind_problem"], "Run this on the Linux server."))
    gpus = facts["gpus"]
    used = sorted({card for wants in facts["wants"].values() for card in wants["cards"]})
    if facts["kind"] != "cuda":
        found.append(("stop", "nvidia-smi lists no card, so every step would run on %s." % ("this Mac's GPU" if facts["kind"] == "metal" else "the processor"),
                      "Check that `nvidia-smi` works for this user. Without it the driver is not loaded."))
    elif not gpus:
        found.append(("note", "The cards could not be read with nvidia-smi a second time, so the driver and the cards' memory are not checked.", ""))
    else:
        missing = [card for card in used if card not in {gpu["index"] for gpu in gpus}]
        branch = re.match(r"\d+", gpus[0].get("driver_version") or "")
        if missing:
            found.append(("stop", "The queue uses card %s, and nvidia-smi lists only %s." % (", ".join(missing), ", ".join(gpu["index"] for gpu in gpus) or "none"),
                          "Check `nvidia-smi`. If a card is really gone, say so: the queue has to change."))
        if not branch or int(branch.group()) < DRIVER_LEAST:
            found.append(("stop", "The NVIDIA driver is %s, and the pinned server needs R%d or newer." % (gpus[0].get("driver_version") or "unknown", DRIVER_LEAST),
                          "Install a newer driver (R%d or newer is best), reboot, and type the command again." % DRIVER_GOOD))
        elif int(branch.group()) < DRIVER_GOOD:
            found.append(("note", "The NVIDIA driver is %s. It works; R%d or newer is recommended." % (gpus[0]["driver_version"], DRIVER_GOOD), ""))
        else:
            found.append(("ok", "Cards: %s." % machine_line(facts).split(" · ")[0], ""))
        busy = [gpu["index"] for gpu in gpus if gpu["index"] in used and float(gpu.get("memory.total") or 0) and float(gpu.get("memory.free") or 0) < 0.9 * float(gpu["memory.total"])]
        if busy:
            found.append(("note", "Card %s already has memory in use by another program. A model may not fit, and times are no evidence." % ", ".join(busy),
                          "`nvidia-smi` shows which program holds it. Stop it if it is yours to stop."))
    if facts.get("system", ("Linux", "x86_64")) != ("Linux", "x86_64"):
        found += [("stop", "Step %s asks Terminal-Bench, which needs Linux on x86_64: its task containers are built for it." % step["id"], "Run it on the Linux server.")
                  for step in steps if step["args"].get("terminal_bench")]
    for problem in facts["python"]:
        found.append(("stop", problem[0].upper() + problem[1:] + ".", "As it says. This command takes the same --python and hands it to every step."))
    if not facts["python"]:
        found.append(("ok", "A Python for the benchmark tools is here, or the tools are installed already.", ""))
    refused = [(step["id"], wants["docker"][1]) for step, wants in ((step, facts["wants"][step["id"]]) for step in steps) if wants["docker"] and wants["docker"][0] == "refused"]
    left_out = [(step["id"], wants["docker"][1]) for step, wants in ((step, facts["wants"][step["id"]]) for step in steps) if wants["docker"] and wants["docker"][0] == "left out"]
    fix = "Start Docker and let this user use it: `docker info` has to work without sudo. Then type the command again."
    if facts["docker"]:
        if refused or left_out:
            found.append(("ok", "Docker is running.", ""))
    else:
        if refused:
            found.append(("stop", "Docker is not running, and %s asked for by name in %s. The script refuses that without Docker." % (
                " and ".join(sorted({name for _, names in refused for name in names})) + (" is" if len({name for _, names in refused for name in names}) == 1 else " are"),
                ", ".join("step %s" % ident for ident, _ in refused)), fix))
        if left_out:
            shown_only = all(facts["wants"][ident].get("docker_for_shown_only") for ident, _ in left_out)
            found.append(("note", "Docker is not running. %s is left out of %s%s" % (
                ", ".join(sorted({name for _, names in left_out for name in names})), ", ".join("step %s" % ident for ident, _ in left_out),
                ". It is only shown beside the index, which does not need it." if shown_only else ", coding is not measured there, and the index is an estimate without it."), fix))
    wanted = facts["needed"]
    (free, device), (free_tools, device_tools) = facts["free"], facts["free_tools"]
    together = device == device_tools
    need_here = wanted["session_bytes"] + (wanted["tools_bytes"] if together else 0)
    if free < need_here:
        found.append(("stop", "Disk: about %s are needed in %s and %s are free." % (size_words(need_here), tilde(where.folder), size_words(free)),
                      "Free some disk, or put the session on a larger disk with --folder."))
    elif not together and free_tools < wanted["tools_bytes"]:
        found.append(("stop", "Disk: the benchmark tools need about %s in %s and %s are free there." % (size_words(wanted["tools_bytes"]), tilde(wanted["tools_folder"]), size_words(free_tools)),
                      "Free some disk there, or set INFERGRADE_HARNESS_CACHE_DIR to a folder on a larger disk."))
    else:
        found.append(("ok", "Disk: about %s needed, %s free in %s." % (size_words(need_here), size_words(free), tilde(where.folder)), ""))
    if facts.get("session"):
        found.append(("note", "A session is at work in this folder now (process %d), so its own model server is not counted as another one." % facts["session"], ""))
    elif facts["competing"]:
        found.append(("stop", "Another model server or benchmark is running on this machine. Every step would wait 30 minutes for it and then give up.",
                      "Stop it first. `nvidia-smi` and `ps aux | grep llama` show what it is."))
    elif facts["competing"] is None:
        found.append(("note", "Could not look for another model server (`ps` gave nothing). If one is running, steps wait 30 minutes and give up.", ""))
    else:
        found.append(("ok", "No other model server or benchmark is running.", ""))
    for ident, pid in facts["left_running"]:
        found.append(("stop", "Step %s of an earlier call is still running as process %d: the session around it ended and it did not." % (ident, pid),
                      "Wait for it to end, or stop it in order with `kill -INT %d`. Then type the command again." % pid))
    for level, problem in facts.get("sandbox") or []:  # asked for by name, the script refuses it; brought by the tier, it is left out
        found.append(("stop" if level == "refused" else "note", problem + ".", "As it says: start Docker. Then type the command again."
                      if level == "refused" else "As it says. Nothing to do if an index without that benchmark is fine."))
    for problem in facts["customer"]:  # "step: why", for a benchmark in which a second model plays the customer
        words = (facts["wants"].get(problem.split(":")[0]) or {}).get("without_customer") or "A benchmark with a customer model is left out"
        found.append(("note", "%s in step %s." % (words, problem), "More memory, or fewer programs running. Nothing to do if that is fine."))
    if not facts["tmux"]:
        found.append(("note", "This is not inside tmux. If this terminal closes or the connection drops, the running step is stopped. Nothing is lost, "
                              "but nothing runs until the command is typed again.", "Start tmux first: `tmux new -s infergrade`. Come back later with `tmux attach -t infergrade`."))
    else:
        found.append(("ok", "Inside tmux: the session goes on when the connection drops.", ""))
    return found


def print_checks(found: Sequence[Tuple[str, str, str]]) -> bool:
    """Print the checks, the ones that stop the session first. Returns whether any does."""
    marks = {"stop": "STOP", "note": "note", "ok": "ok  "}
    say("Checks")
    for level in ("stop", "note", "ok"):
        for kind, text, fix in found:
            if kind == level:
                say("  %s  %s" % (marks[kind], text))
                if fix:
                    say("        Fix: %s" % fix)
    return any(kind == "stop" for kind, _, _ in found)


# Commands -----------------------------------------------------------------------------------------------------------

def plan(args: argparse.Namespace) -> int:
    queue, where = load_queue(Path(args.queue)), Where(args.folder)
    state = load_state(where)
    live = bool(session_running(state))
    say("Session   %s%s" % (queue["session"], ": " + queue["note"] if queue["note"] else ""))
    say("Queue     %s at commit %s, %d steps" % (shown([queue["path"]], where), commit(), len(queue["steps"])))
    say("Folder    %s%s" % (tilde(where.folder), "   (a session is running there now)" if live else ""))
    for number, one in enumerate(standing(queue, state, args.retry_failed, live), 1):
        step = one["step"]
        would = {"done": "done earlier, not run again", "running": "running now", "left": "not run: " + one["why"], "blocked": "not run: " + one["why"],
                 "failed": "failed before, runs again", "stopped": "was stopped, continues"}.get(one["state"], "runs" + (" " + one["why"] if one["why"] else ""))
        say("")
        say("%d. %s · %s · %s" % (number, one["id"], one["kind"], would))
        if step["note"]:
            say("   %s" % step["note"])
        try:
            for command in commands_for(step, where, queue, args.python):
                say("   $ %s" % shown(command, where))
        except StepError:
            say("   $ python3 scripts/capability_index.py compare <the runs of %s> ..." % ", ".join(step["compares"]))
        if one["state"] == "done":
            continue
        estimates = plan_commands(step, where)
        for command in estimates:
            try:
                done = subprocess.run(command, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL, cwd=str(ROOT))
                lines = [line for line in (done.stdout + done.stderr).splitlines() if line.strip()]
            except (OSError, subprocess.SubprocessError) as error:
                lines = ["its plan could not be read: %s" % error]
            say("   What its script plans:")
            for line in lines:
                say("     | " + line)
        if not estimates:
            say("   " + {"compare": "Reads finished runs and asks no model: seconds.", "fetch": "A download, checked against its sha256.",
                         "setup-effects": "Its script has no plan of its own. It asks the reference and every variant the same panels, one setup after another."}.get(
                             step["kind"], "Its script plans only for listed models, so there is no estimate until the file is here."))
    say("")
    facts = look(queue, where, state, args.python)
    say("Downloads and disk (rough)")
    for name, size, words in facts["needed"]["lines"]:
        say("  %-34s %9s   %s" % (name, size_words(size) if size else "-", words))
    say("  Room for each step's replies and logs: about %d GB a step." % RESULTS_GB)
    say("")
    stops = print_checks(checks(queue, where, facts))
    say("")
    say("Nothing was changed. %s" % ("The checks marked STOP have to be dealt with before a session starts." if stops else "To start: python3 scripts/server_session.py"))
    return 0


def status(args: argparse.Namespace) -> int:
    queue, where = load_queue(Path(args.queue)), Where(args.folder)
    state = load_state(where)
    pid = session_running(state)
    steps = standing(queue, state, live=bool(pid))
    say("Session %s in %s: %s" % (queue["session"], tilde(where.folder), "running, process %d" % pid if pid else "not running" if state["steps"] else "not started yet"))
    for one in steps:
        record, running = one["record"], one["state"] == "running"
        took = so_far(record, running)
        alone = None if pid else outlived(record)
        if alone:  # its session was killed and it was not
            one = {**one, "state": "running", "why": "without a session, as process %d. Wait for it, or stop it in order with `kill -INT %d`" % (alone, alone)}
        say("  %-8s %-24s %-14s %-12s %s" % ({"left": "FAILED", "failed": "FAILED", "blocked": "waits", "waiting": "waits"}.get(one["state"], one["state"]), one["id"], one["kind"],
                                          lasted(took) + (" so far" if running else "") if took is not None and one["state"] not in ("blocked", "waiting") else "", one["why"]))
        if running:
            folder = where.step(one["step"])
            for log in [where.log(one["step"])] + (sorted(folder.glob("*.log")) if one["kind"] == "index-batch" and folder.is_dir() else []):
                for line in last_lines(log, 1):
                    say("           %s: %s" % (where.short(log), line.strip()[:160]))
            say("           Follow it: tail -f %s" % tilde(where.log(one["step"])))
    if not pid and any(one["state"] in ("stopped", "failed", "waiting", "blocked") for one in steps):
        say("To go on: python3 scripts/server_session.py")
    if where.summary.is_file():
        say("The text to paste back: %s   (or: python3 scripts/server_session.py summary)" % tilde(where.summary))
    return 0


def summary(args: argparse.Namespace) -> int:
    queue, where = load_queue(Path(args.queue)), Where(args.folder)
    if not where.state.is_file():
        say("No session has run in %s yet. To start one: python3 scripts/server_session.py" % tilde(where.folder))
        return 2
    state = load_state(where)
    say(write_back(queue, where, state, args.with_private, live=bool(session_running(state))).rstrip())
    return 0


def run(args: argparse.Namespace) -> int:
    queue, where = load_queue(Path(args.queue)), Where(args.folder)
    state = load_state(where)
    say("Session %s: %d steps, in %s" % (queue["session"], len(queue["steps"]), tilde(where.folder)))
    busy = "A session is already running in %s. Look at it with: python3 scripts/server_session.py status" % tilde(where.folder)
    if session_running(state):
        say(busy)
        return 2
    facts = look(queue, where, state, args.python)
    # --anyway is for what the machine lacks. A name in the queue that the scripts do not know is the queue's own fault, and nothing overrides it:
    # a model that is not listed would otherwise reach the script as the path of a file.
    if print_checks(checks(queue, where, facts)) and (not args.anyway or facts["unknown"]):
        say("\nNot started: deal with the checks marked STOP and type the command again. Nothing was changed.")
        return 2
    where.folder.mkdir(parents=True, exist_ok=True)
    stop = Stop()
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(file_lock(where.lock, blocking=False))
        except RuntimeError:
            say("\n" + busy)
            return 2
        state = load_state(where)  # again, now that no other session can write it
        state.update(version=VERSION, session={"name": queue["session"], "pid": os.getpid(), "started": time.time()}, queue_sha256=queue["sha256"],
                     commit=commit(), machine=machine_line(facts))
        for record in state["steps"].values():
            if record.get("state") == "running":  # the session that ran it ended without a word: a reboot, or a kill
                record.update(state="stopped", pid=None, problem=None)

        def save() -> None:
            state["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state["steps_now"] = [{key: one[key] for key in ("id", "kind", "key", "state", "why")} for one in standing(queue, state, args.retry_failed)]
            try:
                write_json_atomic(str(where.state), state)
            except OSError as error:
                raise CannotWrite("%s cannot be written (%s), so the session ends here: without it a finished step could run again. "
                                  "Free some disk and type the command again" % (tilde(where.state), error.strerror or error)) from error

        save()
        with stop.listening():
            code, last_words = work(queue, where, state, stop, save, args)
            state["session"]["pid"] = None
            save()
            say("")
            say(write_back(queue, where, state, args.with_private, args.retry_failed).rstrip())
        for line in last_words:
            say(line)
        return code


def work(queue: Mapping[str, Any], where: Where, state: Dict[str, Any], stop: Stop, save: Callable[[], None], args: argparse.Namespace) -> Tuple[int, List[str]]:
    """Go through the queue once. Returns 0 when every step is done, 3 when stopped and 2 otherwise, with the last words to say."""
    count = len(queue["steps"])
    for number, step in enumerate(queue["steps"], 1):
        one = next(found for found in standing(queue, state, args.retry_failed) if found["id"] == step["id"])
        say("")
        if one["state"] in ("done", "left", "blocked") or one["waits"]:  # done, given up, or waiting for a step that did not finish
            say("%s%s" % (headline(one, number, count), ", earlier" if one["state"] == "done" else ""))
            continue
        if stop.asked:
            break
        say("[%d/%d] %s · %s%s" % (number, count, step["id"], step["kind"], " · " + one["why"] if one["why"] else ""))
        if step["note"]:
            say("   %s" % step["note"])
        say("   log: %s" % tilde(where.log(step)))
        tried = {other["id"]: state["steps"].get(other["key"], {}).get("tries", 0) for other in queue["steps"] if other["id"] in step["uses"] + step["compares"]}
        run_step(step, where, queue, state["steps"].setdefault(step["key"], {}), stop, save, args.python, tried)
        if stop.asked:
            break
        # After every step: the text to paste back and the bundle, so that both are whole whenever the session ends.
        say("")
        say(write_back(queue, where, state, args.with_private, args.retry_failed, live=True).rstrip())
    steps = standing(queue, state, args.retry_failed)
    if stop.asked:
        return 3, ["Stopped. Nothing is lost: type the same command to continue where it stopped."]
    if all(one["state"] == "done" for one in steps):
        return 0, ["The session is complete: all %d steps are done. Paste back the text between the two lines of ========." % count]
    again = [one["id"] for one in steps if one["state"] in ("failed", "stopped")]
    words = ["The session ended with %d of %d steps done. Not done: %s." % (
        sum(one["state"] == "done" for one in steps), count, ", ".join("%s (%s)" % (one["id"], WORDS[one["state"]].lower()) for one in steps if one["state"] != "done")),
        "Paste back the text between the two lines of ========."]
    if again:
        words.append("After that, the same command tries %s again and goes on to what waits for %s." % (", ".join(again), "it" if len(again) == 1 else "them"))
    return 2, words


def fetch_file(args: argparse.Namespace) -> int:
    """One model file by link into the files folder, checked against its sha256 and size. What a `fetch` step runs."""
    index = tools()
    problem = A_FETCH({"url": args.url, "sha256": args.sha256, "bytes": args.bytes})
    target = Path(args.to).expanduser().resolve()
    if problem or A_FILE_NAME(target.name):
        say("fetch: this takes %s" % (problem or "a plain .gguf file name to write to"))
        return 2
    try:
        index.fetch(args.url, target, args.sha256, args.bytes, say)
    except index.IndexError_ as error:
        say("fetch: %s" % error)
        return 2
    except KeyboardInterrupt:
        say("stopped. The same command continues the download where it stopped.")
        return 3
    say("%s is here and is the file its sha256 names (%s)" % (target.name, size_words(args.bytes)))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    known = {"run": run, "plan": plan, "status": status, "summary": summary, "fetch-file": fetch_file}
    if not argv or (argv[0] not in known and argv[0] not in ("-h", "--help")):
        argv.insert(0, "run")  # the one command: `python3 scripts/server_session.py`
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="Without a command: run. See docs/server_session.md.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "Run the queue, or continue it. The default."), ("plan", "What would run, with downloads and disk. Changes nothing."),
                       ("status", "What is done, running, failed and left."), ("summary", "Print the text to paste back again and write the bundle again.")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--queue", default=str(QUEUE), help="The queue file. Default: runtime/server_session/queue.json of this checkout.")
        sub.add_argument("--folder", default=FOLDER, help="The session's folder, for everything it writes and fetches. Default: %s" % FOLDER)
        if name in ("run", "plan"):
            sub.add_argument("--python", metavar="PATH", help="A Python 3.11 to 3.13 for the benchmark tools, where the system's python3 is older. Every step gets it.")
            sub.add_argument("--retry-failed", action="store_true", help="Also try the steps again that failed %d times." % MOST_TRIES)
        if name == "run":
            sub.add_argument("--anyway", action="store_true", help="Start although a check of this machine says STOP. A queue that names something unknown still does not start.")
        if name in ("run", "summary"):
            sub.add_argument("--with-private", action="store_true", help="Put the private logs into the bundle too: questions, replies and server logs.")
    fetching = commands.add_parser("fetch-file")  # what a `fetch` step runs; not for typing
    for name in ("--url", "--sha256", "--to"):
        fetching.add_argument(name, required=True)
    fetching.add_argument("--bytes", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        return known[args.command](args)
    except QueueError as error:
        say("The queue file cannot be used, so nothing was run:")
        for line in str(error).splitlines():
            say("  " + line)
        say("This is in the repository, not on this machine. Paste these lines back.")
        return 2
    except (StepError, CannotWrite) as error:
        say("server session: %s" % error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
