"""SciCode for the public benchmark lane: several replies per problem, tested in a closed container.

Adds what the other Inspect panels do not need: a test container built here from pinned
parts, a fresh copy of the problem file for every start of the harness, and a log reader
for problems with several steps. inspect_evals still writes every prompt, takes the code
out of every reply and decides every grade. See docs/public_harness_lane.md.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterator, List, Mapping, Optional, Set, Tuple
import urllib.request

from infergrade import public_harness as lane
from infergrade import public_harness_inspect as inspect_log
from infergrade.paired_difference import TooFewChanges, clustered_interval
from infergrade.process_locks import file_lock

STEPS, PROBLEMS = "subproblems", "main_problem"  # the headline, and the authors' stricter count
# With the scientists' background text in the prompt, and the harness's own time limit per step.
TASK_ARGS = {"provide_scientific_background": True, "timeout": 300}
# A problem is one conversation, and the harness's default sends the model all its earlier thinking again with every
# step. A model that thinks 10,000 tokens a step then outgrows any context after a few steps, the server refuses the
# request, and the problem has no grade. Inspect's own option leaves earlier thinking out, as chat templates and model
# cards do for earlier turns. The model still gets every earlier question and its own earlier answers.
# That holds for every model, also where the chat template would keep earlier thinking (tau2 sends it back): in a measured
# run a problem's third step would have needed 35,000 tokens before its reply, and the context holds 49,152 with a reply of 16,384.
GENERATE = {"reasoning_history": "none"}
HISTORY = {"sent": "none", "because": "the_context_would_not_hold_it"}  # as a report says it
# The harness appends its tests to the model's code and looks only at how the program ended. Code that ends it
# first passes untested, and so does every later step, because it runs the earlier code again. Our container's
# sitecustomize.py prints this line when the harness's module is loaded, just before the first test. Its absence shows
# that the program ended earlier. Its presence does not show that all tests ran. Grades never depend on it.
_LOADED = "infergrade: the harness's process_data is loaded"
# An exit can also hide in a function that a test calls. Only the text can hint at that. It can miss one or flag a harmless one.
_EXIT_CALL = re.compile(r"\b(?:exit|quit|_exit|abort)\s*\(|\bSystemExit\b|\bunittest\.main\b|\bos\.(?:kill|exec\w+)\b")
NO_SIGN, EXIT_CALL = "no sign that the program got as far as its tests", "its code holds a call that ends the program"
CHECK = ("InferGrade's own hint, not part of the benchmark. It counts passed steps whose tests may not have run, "
         "and gives the figure as if they had failed. A step that is not counted is no proof that all its tests ran")
PREPARE = "run `infergrade public-benchmark prepare --scicode`"
TIME_LABELS = {
    "generation_seconds": "model response time, added up over all replies. It is not how long the problems took",
    "problem_seconds": "how long the problems took, as the harness logged it: replies, tests and harness work, "
                       "without starting the container and copying the test data into it"}
_LABEL = "infergrade.scicode"
_CPUS, _MEMORY = 2, 8 * 2**30  # as in compose.yaml
# Every installed file except compiled copies, which hold build times. Equal for every build of one definition.
_CONTENTS = (
    "import hashlib,os\nfound=[]\n"
    "for top in ('/usr/local','/opt/scicode'):\n"
    "  for folder,_,names in os.walk(top):\n"
    "    for name in names:\n"
    "      path=os.path.join(folder,name)\n"
    "      if not name.endswith('.pyc'):\n"
    "        body=os.readlink(path).encode() if os.path.islink(path) else open(path,'rb').read()\n"
    "        found.append(path+' '+hashlib.sha256(body).hexdigest())\n"
    "print(hashlib.sha256('\\n'.join(sorted(found)).encode()).hexdigest())"
)


# Preparation ---------------------------------------------------------------------------

def _resources() -> Path:
    return lane._resources() / "scicode"


def load_pins() -> Dict[str, Any]:
    return lane._load(_resources() / "pins.json")


def definition_sha256() -> str:
    """Every file that decides what the container holds and how it runs."""
    return lane._digest({path.name: lane._sha256_file(path) for path in _resources().iterdir() if path.is_file()})


def folder(cache: Path) -> Path:
    return cache / ("scicode-" + definition_sha256()[:12])


def image() -> str:
    return "infergrade-scicode:" + definition_sha256()[:12]


def _docker(*arguments: str, timeout: float = 120) -> str:
    try:
        done = subprocess.run(["docker", *arguments], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as error:
        raise lane.HarnessError("SciCode needs Docker, which did not answer (%s)" % type(error).__name__) from None
    if done.returncode:
        raise lane.HarnessError("docker %s failed: %s" % (arguments[0], done.stderr.strip()[-600:]))
    return done.stdout.strip()


def _fetch(pin: Mapping[str, Any], target: Path) -> None:
    """Straight to disk: the test data is 1 GB."""
    if target.is_file() and lane._sha256_file(target) == pin["sha256"]:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")

    def get() -> None:
        with urllib.request.urlopen(pin["url"], timeout=60) as response, partial.open("wb") as handle:
            left = pin["size_bytes"] + 1
            while left > 0:
                block = response.read(min(1 << 20, left))
                if not block:
                    break
                handle.write(block)
                left -= len(block)
            lane.pinned_download.check_whole(response, pin["size_bytes"] + 1 - left, pin["size_bytes"] + 1)

    lane.patiently(pin["url"], get)
    if partial.stat().st_size != pin["size_bytes"] or lane._sha256_file(partial) != pin["sha256"]:
        raise lane.HarnessError("%s is not the pinned file" % pin["url"])
    os.replace(partial, target)


def _context(target: Path, harness: Path) -> None:
    """The build's input: our own files, the harness's own two test helpers, and the authors' comparison module."""
    pins = load_pins()
    for name in ("Dockerfile", "requirements.lock.txt", "sitecustomize.py"):
        shutil.copyfile(_resources() / name, target / name)
    for name, sha256 in pins["harness_modules"].items():
        shutil.copyfile(lane._site_packages(harness) / "inspect_evals/scicode" / name, target / name)
        if lane._sha256_file(target / name) != sha256:
            raise lane.HarnessError("the harness's %s is not the pinned file" % name)
    for name, sha256 in pins["authors_modules"]["files"].items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(lane._download(pins["authors_modules"]["base_url"] + name, sha256, 1 << 20))


def prepare(cache: Path, harness: Path) -> Path:
    """Fetch the problems and their test data, then build the container here and check what is in it."""
    pins, home = load_pins(), folder(cache)
    with file_lock(cache / "prepare.lock", blocking=False, busy_message="Another harness preparation is running."):
        _docker("version")
        for name, pin in pins["data"].items():
            _fetch(pin, home / name)
        with tempfile.TemporaryDirectory(dir=str(home), prefix="build-") as context:
            _context(Path(context), harness)
            _docker("build", "--quiet", "--tag", image(), context, timeout=3600)
        image_id, architecture = _docker("image", "inspect", "--format", "{{.Id}} {{.Architecture}}", image()).split()
        contents = _docker("run", "--rm", "--network", "none", "--read-only", "--pull", "never", image(), "python", "-c", _CONTENTS, timeout=600)
        if contents != pins["contents_sha256"].get(architecture):
            raise lane.HarnessError("the container built for %s does not hold the pinned files (found %s)" % (architecture, contents))
        lane.write_json_atomic(str(home / "ready.json"), {"image_id": image_id, "architecture": architecture, "contents_sha256": contents})
    return home


def verified(cache: Path) -> Dict[str, Any]:
    """Identity of the prepared container. Docker's image id covers every byte that was checked after the build."""
    home = folder(cache)
    try:
        ready = lane._load(home / "ready.json")
    except (OSError, ValueError):
        raise lane.HarnessError("SciCode is not prepared; %s" % PREPARE) from None
    for name, pin in load_pins()["data"].items():  # the harness itself checks the digest of both files at every start
        if not (home / name).is_file() or (home / name).stat().st_size != pin["size_bytes"]:
            raise lane.HarnessError("SciCode's data is missing; %s" % PREPARE)
    try:
        found = _docker("image", "inspect", "--format", "{{.Id}}", image())
    except lane.HarnessError as error:
        raise lane.HarnessError("SciCode's test container is not available; start Docker or %s (%s)" % (PREPARE, error)) from None
    if found != ready["image_id"]:
        raise lane.HarnessError("SciCode's test container was replaced; %s" % PREPARE)
    offered = json.loads(_docker("info", "--format", "{{json .}}"))
    if (offered.get("NCPU") or 0) < _CPUS:
        raise lane.HarnessError("SciCode's test container needs %d processors, and Docker offers %s" % (_CPUS, offered.get("NCPU")))
    if (offered.get("MemTotal") or 0) < _MEMORY:  # right code could then fail for lack of memory
        raise lane.HarnessError("SciCode's test container needs 8 GB of memory, and Docker has %d MB" % ((offered.get("MemTotal") or 0) // 2**20))
    return {"task_args": TASK_ARGS, "generate": GENERATE, "container": {"definition_sha256": definition_sha256(), "contents_sha256": ready["contents_sha256"], "architecture": ready["architecture"]}}


# One start of the harness ----------------------------------------------------------------

def _remove_containers(run_id: str) -> None:
    """Only those of this run folder. The harness removes its own, unless it was killed."""
    try:
        found = _docker("ps", "-aq", "--filter", "label=%s=%s" % (_LABEL, run_id)).split()
        if found:
            _docker("rm", "-f", "-v", *found)
    except lane.HarnessError as error:
        print("warning: a SciCode test container may still be running; see `docker ps --filter label=%s` (%s)" % (_LABEL, error), file=sys.stderr, flush=True)


@contextlib.contextmanager
def bench(private: Path, cache: Path, owner: Optional[Path] = None) -> Iterator[Dict[str, str]]:
    """The environment for one start of the harness. Leaves no container behind.

    If this process is killed, one can stay. The next start for the same `owner` folder removes it.

    The harness checks the digest of the problem file and then edits that same file. The next
    start no longer recognizes it and tries to download it again. So each start gets a new copy.
    """
    run_id = hashlib.sha256(str((owner or private).resolve()).encode()).hexdigest()[:16]
    scratch, home = private / "scicode", folder(cache)
    shutil.rmtree(str(scratch), ignore_errors=True)
    data = scratch / "cache/scicode/data"
    data.mkdir(parents=True)
    shutil.copyfile(home / "problems_all.jsonl", data / "problems_all.jsonl")
    (data / "test_data.h5").symlink_to(home / "test_data.h5")  # only ever read
    # A Docker configuration without the user's registry logins. It names the one folder Docker would not search.
    (scratch / "docker").mkdir()
    (scratch / "docker/config.json").write_text(json.dumps({"cliPluginsExtraDirs": [str(Path.home() / ".docker/cli-plugins")]}))
    where = os.environ.get("DOCKER_HOST") or _docker("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
    _remove_containers(run_id)
    try:
        yield {"INSPECT_EVALS_CACHE_DIR": str(scratch / "cache"), "DOCKER_CONFIG": str(scratch / "docker"), "DOCKER_HOST": where,
               "INFERGRADE_SCICODE_IMAGE": image(), "INFERGRADE_SCICODE_RUN": run_id}
    finally:
        _remove_containers(run_id)
        shutil.rmtree(str(scratch), ignore_errors=True)


def command(python: Path, panel: Mapping[str, Any], model: str, generation: Mapping[str, Any], logs: Path) -> List[str]:
    """Inspect's public --sandbox option swaps the container. A resume takes it from the log.

    The harness would start the tests of all steps at once. They would share two processors
    and could run out of time, so they run one after another.

    A resume is refused unless that log names our container: Inspect would run the model's code wherever the log says.
    """
    words = inspect_log.command(python, panel, model, generation, logs) + ["--max-subprocesses", "1"]
    if "eval-retry" in words:
        if resume_problem(logs):
            raise lane.HarnessError(resume_problem(logs))
        return words
    return words + ["--sandbox", "docker:%s" % (_resources() / "compose.yaml"), "--reasoning-history", GENERATE["reasoning_history"]]


def _shut_in(log: Mapping[str, Any]) -> bool:
    """Whether a log says that its code was tested in our container, as compose.yaml describes it, and in nothing else."""
    return (log.get("eval") or {}).get("sandbox") == {"type": "docker", "config": str(_resources() / "compose.yaml")}


def resume_problem(logs: Path) -> Optional[str]:
    """Why a stopped run cannot be continued. Asked of the very log that Inspect would continue from; without one, the run begins again.

    What compose.yaml says is part of the run's identity, which the lane compares before this.
    """
    path = inspect_log.latest_log(logs)
    if path is None or (_shut_in(inspect_log._read(path)) and (_resources() / "compose.yaml").is_file()):
        return None
    return "the saved log of this SciCode run does not name the closed container that the model's code has to run in, so it is not continued; start a new folder"


# The harness's log -----------------------------------------------------------------------

def _problems(logs: Path) -> List[Dict[str, Any]]:
    path = inspect_log.latest_log(logs)
    return inspect_log._finished(inspect_log._read(path)) if path else []


def progress(logs: Path) -> Tuple[int, int]:
    """(problems answered, output tokens) saved so far. A problem is saved when its last step is tested."""
    samples = _problems(logs)
    return len(samples), sum(used.get("output_tokens") or 0 for sample in samples for used in (sample.get("model_usage") or {}).values())


def record_digest(sample: Mapping[str, Any]) -> str:
    """Identity of a problem: every prompt part and every test, as the harness loaded them."""
    return lane._digest({name: sample.get(name) for name in ("id", "input", "target", "metadata")})


def sent_digest(messages: List[Mapping[str, Any]]) -> str:
    """Identity of everything the harness said: all messages but the model's own."""
    return lane._digest([[message["role"], inspect_log._text(message["content"])] for message in messages if message["role"] != "assistant"])


def _whole(value: Any, attachments: Mapping[str, str]) -> Any:
    """Inspect's event list stores long texts once and refers to them."""
    if isinstance(value, str) and value.startswith("attachment://"):
        return attachments.get(value[len("attachment://"):], value)
    if isinstance(value, list):
        return [_whole(part, attachments) for part in value]
    return {key: _whole(part, attachments) for key, part in value.items()} if isinstance(value, dict) else value


def _measured(value: Any) -> Optional[float]:
    """A time or count of zero, below zero or without an end was not measured."""
    return value if type(value) in (int, float) and 0 < value < math.inf else None


def _total(values: List[Any]) -> Optional[float]:
    """Unknown as soon as one part is. The sum of the rest would make a problem look faster or shorter than it was."""
    known = [_measured(value) for value in values]
    return None if not known or None in known else sum(known)  # type: ignore[arg-type]


def ingest(logs: Path, panel: Mapping[str, Any], token_cap: int) -> List[Dict[str, Any]]:
    """One outcome per scheduled problem, in panel order."""
    logged: Dict[str, List[Dict[str, Any]]] = {}
    for sample in _problems(logs):
        if sample["id"] not in panel["item_ids"]:
            raise lane.HarnessError("the harness recorded items that were never scheduled")
        logged.setdefault(sample["id"], []).append(sample)
    items = []
    for index, item_id in enumerate(panel["item_ids"]):
        found = logged.get(item_id, [])
        if len(found) == 1:
            items.append(_problem(found[0], panel["item_sha256"][index], panel["sent_sha256"][index], token_cap))
        else:
            items.append({"item_id": item_id, "status": "duplicated" if found else "missing", "scores": None})
    return items


def _got_to_tests(sample: Mapping[str, Any]) -> Set[str]:
    """Steps whose last run got as far as loading the harness's test module. Silence is never read as a good sign."""
    said: Dict[str, bool] = {}
    for event in sample.get("events") or []:
        if event.get("event") == "sandbox" and event.get("action") == "exec":
            words, output = (_whole(event.get(name), sample.get("attachments") or {}) or "" for name in ("cmd", "output"))
            # The harness's own line comes after the model's code. Inspect logs the command quoted for a shell.
            named = re.findall(r"targets = process_hdf5_to_tuple\('([\d.]+)'", words.replace("'\"'\"'", "'"))
            if named:
                said[named[-1]] = _LOADED in output
    return {step for step, loaded in said.items() if loaded}


def _problem(sample: Mapping[str, Any], record_sha256: str, sent_sha256: str, token_cap: int) -> Dict[str, Any]:
    item_id = sample["id"]
    if record_digest(sample) != record_sha256:
        raise lane.HarnessError("saved replies for problem %s do not answer the pinned problem" % item_id)
    steps, messages = sample["metadata"]["sub_steps"], sample.get("messages") or []
    replies = [message for message in messages if message["role"] == "assistant"]
    if sample.get("error") or len(replies) != len(steps):  # a resume asks the whole problem again
        return {"item_id": item_id, "status": "ungraded", "scores": None, "steps_answered": len(replies)}
    if [message["role"] for message in messages] != ["system", "user"] + ["user", "assistant"] * len(steps) or sent_digest(messages) != sent_sha256:
        raise lane.HarnessError("problem %s was not asked as the benchmark asks it" % item_id)
    made = {}
    for event in sample.get("events") or []:
        choices = (event.get("output") or {}).get("choices") if event.get("event") == "model" else None
        if choices:
            made[choices[0]["message"].get("id")] = event
    verdicts = list((sample.get("scores") or {}).values())
    grades = verdicts[0].get("value") if len(verdicts) == 1 else None
    if not isinstance(grades, dict) or set(grades) != {step["step_number"] for step in steps}:
        grades = {}
    rows, exit_call, reached = [], False, _got_to_tests(sample)
    for step, reply in zip(steps, replies):
        event = made.get(reply.get("id")) or {}
        output = event.get("output") or {"choices": [{"message": {"content": None}}]}
        choice, used = output["choices"][0], output.get("usage") or {}
        if _whole(choice["message"]["content"], sample.get("attachments") or {}) != reply["content"]:
            raise lane.HarnessError("the saved conversation of problem %s holds a reply the server did not give" % item_id)
        grade = grades.get(step["step_number"])
        row = lane._item(step["step_number"], reply["content"], choice.get("stop_reason"), used.get("input_tokens"), used.get("output_tokens"),
                         output.get("time"), event.get("error") or output.get("error"), None if grade is None else {"passed": grade}, ("passed",), token_cap)
        # The code of every step so far runs before this step's tests.
        exit_call = exit_call or bool(_EXIT_CALL.search(lane._split(reply["content"])[0]))
        doubt = None if grade != 1 else NO_SIGN if step["step_number"] not in reached else EXIT_CALL if exit_call else None
        rows.append({**row, "seconds": _measured(row["seconds"]), "tests": len(step["test_cases"]), "in_doubt": doubt})
    graded = all(row["status"] == "graded" for row in rows)
    passed = sum(int(row["scores"]["passed"]) for row in rows) if graded else 0
    endings = {row["finish_reason"] for row in rows}
    return {"item_id": item_id, "status": "graded" if graded else "ungraded", "model_reply": all(row["model_reply"] for row in rows),
            "scores": {STEPS: passed, PROBLEMS: float(passed == len(rows))} if graded else None,
            "finish_reason": "stop" if endings == {"stop"} else "max_tokens" if endings <= {"stop", "max_tokens"} else "mixed",
            "hit_token_cap": any(row["hit_token_cap"] for row in rows), "empty_answer": any(row["empty_answer"] for row in rows),
            "inline_think_tag": any(row["inline_think_tag"] for row in rows),
            "reasoning_characters": sum(row["reasoning_characters"] for row in rows),
            # `seconds` is model response time only, as in every panel. `problem_seconds` also holds the tests and the harness's work.
            **{name: _total([row[name] for row in rows]) for name in ("input_tokens", "output_tokens", "seconds")}, "problem_seconds": _measured(sample.get("total_time")),
            "reply_sha256": lane._digest([row["reply_sha256"] for row in rows]), "reply_tokens": [row["output_tokens"] for row in rows], "steps": rows,
            # Depends on this machine's speed, so it is counted apart from code that gave a wrong answer.
            "tests_out_of_time": sum(line == "execution timed out" for line in (verdicts[0].get("explanation") or "").split("\n")) if graded else None}


def rate(items: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """Steps passed, as the harness counts them. The interval resamples whole problems, never steps.

    The authors leave three of the 291 steps untested. The harness counts those as passed when the code runs.
    """
    steps = [step for item in items for step in item["steps"]]
    passed = sum(item["scores"][STEPS] for item in items)
    try:  # resampled intervals run narrow, so this one is built with half the error budget, as comparisons are
        low, high = clustered_interval({item["item_id"]: [step["scores"]["passed"] for step in item["steps"]] for item in items}, 0.025)
        interval: Optional[List[float]] = [max(0.0, low), min(1.0, high)]
    except TooFewChanges:
        interval = None
    return {"headline": True, "passed": passed, "steps": len(steps), "rate": passed / len(steps), "interval_95_by_problem": interval,
            "steps_without_a_test": sum(not step["tests"] for step in steps),
            "passed_without_a_test": sum(not step["tests"] and step["scores"]["passed"] == 1 for step in steps)}


def check(scores: Dict[str, Any], items: List[Mapping[str, Any]]) -> None:
    """Beside each score: how it was asked, and how much of it rests on steps whose tests may not have run."""
    steps = [step for item in items for step in item["steps"]]
    sure = _sure(items)
    for name, scheduled in ((STEPS, len(steps)), (PROBLEMS, len(items))):
        scores[name].update(scientific_background=TASK_ARGS["provide_scientific_background"], infergrade_check={
            "note": CHECK, "in_doubt": scores[name]["passed"] - sure[name], "passed_without_them": sure[name], "rate_without_them": sure[name] / scheduled})
    scores[STEPS]["infergrade_check"]["reasons"] = {reason: sum(step["in_doubt"] == reason for step in steps) for reason in (NO_SIGN, EXIT_CALL)}


def _sure(items: List[Mapping[str, Any]]) -> Dict[str, int]:
    """Passed steps and solved problems if every step in doubt had failed."""
    kept = [[step["scores"]["passed"] == 1 and step["in_doubt"] is None for step in item["steps"]] for item in items]
    return {STEPS: sum(map(sum, kept)), PROBLEMS: sum(map(all, kept))}


def comparison(sides: Mapping[str, List[Mapping[str, Any]]]) -> Dict[str, Any]:
    """What a comparison shows beside its verdicts, which rest on the harness's grades alone."""
    return {"scientific_background": TASK_ARGS["provide_scientific_background"],
            "infergrade_check": {"note": CHECK, "passed_without_steps_in_doubt": {name: _sure(items) for name, items in sides.items()}}}


def totals(items: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """Time and tokens of the answered problems. Replaces the lane's sums, which count a missing value as zero."""
    done = [item for item in items if "steps" in item]
    values = {"generation_seconds": "seconds", "problem_seconds": "problem_seconds", "input_tokens": "input_tokens", "output_tokens": "output_tokens"}
    return {**{name: _total([item.get(field) for item in done]) for name, field in values.items()},
            "problems_without_response_time": sum(_measured(item.get("seconds")) is None for item in done), "time_labels": TIME_LABELS}


def step_changes(reference: List[Mapping[str, Any]], candidate: List[Mapping[str, Any]]) -> Dict[str, List[float]]:
    """Change of every step, grouped by problem, for a comparison that resamples whole problems.

    With several seeds, each problem is in both lists once per seed, and all its changes stay in its one group.
    """
    changes: Dict[str, List[float]] = {}
    for one, two in zip(reference, candidate):
        changes.setdefault(one["item_id"], []).extend(b["scores"]["passed"] - a["scores"]["passed"] for a, b in zip(one["steps"], two["steps"]))
    return changes


def log_problem(logs: Path, items: List[Mapping[str, Any]], finished: bool) -> Optional[str]:
    """Was it tested in our container with the fixed settings, and does the harness count the same?"""
    if not finished:
        return None
    path = inspect_log.latest_log(logs)
    log = inspect_log._read(path) if path else {}
    used = log.get("eval") or {}
    if not _shut_in(log) or used.get("task_args") != {"include_dev_set": False, **TASK_ARGS}:
        return "harness_used_other_settings"
    if any(item["status"] != "graded" for item in items):
        return None  # already no score
    totals = {name: metric.get("value") for score in (log.get("results") or {}).get("scores") or [] for name, metric in score["metrics"].items()}
    ours = {"total_subproblems_solved": sum(item["scores"][STEPS] for item in items), "total_main_problems_solved": sum(item["scores"][PROBLEMS] for item in items)}
    return None if all(totals.get(name) == value for name, value in ours.items()) else "harness_counted_differently"


# Regrading --------------------------------------------------------------------------------

def _saved_replies(logs: Path) -> Dict[str, Dict[str, Any]]:
    """Everything the harness had said before a reply -> that reply."""
    saved = {}
    for sample in _problems(logs):
        made = {event["output"]["choices"][0]["message"].get("id"): event["output"] for event in sample["events"]
                if event.get("event") == "model" and (event.get("output") or {}).get("choices")}
        for place, message in enumerate(sample["messages"]):
            if message["role"] == "assistant":
                output = made[message["id"]]
                saved[sent_digest(sample["messages"][:place])] = {"content": message["content"], "stop": output["choices"][0].get("stop_reason"), "usage": output.get("usage") or {}}
    return saved


def regrade(home: Path, private: Path, scratch: Path, panel: Mapping[str, Any], label: str, identity: Mapping[str, Any], cache: Path) -> List[Dict[str, Any]]:
    """The whole upstream task again on the saved replies. No model, but the tests need the container."""
    cap, logs = identity["limits"]["output_tokens_per_item"], scratch / "harness"
    request = {**{key: identity[key] for key in ("protocol", "sampler", "limits", "model", "server")}, "seed": identity["generation"]["seed"]}
    (scratch / ".env").write_text("")
    before = ingest(private / "harness", panel, cap)
    allowed = sum(len(item["steps"]) for item in before) * (TASK_ARGS["timeout"] + 60) + 900 * len(before)
    # One at a time: a second regrade of this run would take the first one's container for a forgotten one.
    with file_lock(private / "scicode.lock", blocking=False, busy_message="This run is being regraded already."), \
            bench(scratch, cache, private) as extra, lane._replay(_saved_replies(private / "harness"), sent_digest) as base:
        lane._offline(command(home / "venv/bin/python", panel, label, lane.generation_config(request), logs),
                      lane.harness_env(home, scratch, {**inspect_log.environment(base, home, lane.LIMITS["request_timeout_seconds"][1]), **extra}), scratch,
                      "the harness could not regrade the saved replies", timeout=allowed)
    again = ingest(logs, panel, cap)
    if [item.get("reply_sha256") for item in again] != [item["reply_sha256"] for item in before]:
        raise lane.HarnessError("regrading did not see the saved replies")
    # As many passed steps is not enough: they must be the same steps.
    return [two["scores"] if two["scores"] and [step["scores"] for step in one["steps"]] == [step["scores"] for step in two["steps"]] else {}
            for one, two in zip(before, again)]
