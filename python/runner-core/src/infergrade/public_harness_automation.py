"""AutomationBench for the public benchmark lane: business tasks done by calling the tools of simulated apps.

Starts EvalScope's own AutomationBench adapter, reads what it saved for every task and counts what happened in it.
Contains no prompt, parser or scorer: Zapier's package writes the instructions, runs the simulated apps and checks
the end state, and EvalScope's adapter hands it the client of the model server. A task is one item.
See runtime/public_harness/automation_bench/README.md.
"""

from __future__ import annotations

import base64
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from infergrade import public_harness as lane

HARNESS, BENCHMARK = "automation", "automation_bench"  # the entry of the pins, and EvalScope's name for the benchmark
DOMAINS = ("sales", "marketing", "operations", "support", "finance", "hr")  # the public tasks, 100 in each, in the adapter's own order
# EvalScope's names. pass_rate is the benchmark's task_completed_correctly: 1 only if every scored check passed.
# partial_credit is the share of the scored checks that passed.
PASS, PARTIAL = "pass_rate", "partial_credit"
METRICS = (PASS, PARTIAL)
TOOLSET = "api"  # the adapter's default: three tools, a search over API descriptions, a call by URL, and a base64 encoder
TURNS = 50  # the adapter's default, and the budget that the benchmark's own instructions tell the model
TIMING = "the time of the model's replies and of the simulated tools, as the benchmark added them up, without waits between tries"
PREPARE = "run `infergrade public-benchmark prepare --harness %s`" % HARNESS
# How the harness's Python is started: alone, and reading and writing text as UTF-8 whatever the machine's locale says. The benchmark
# opens its API descriptions and its search index without naming an encoding, and they hold characters beyond ASCII. Left to
# the locale, the index would have other bytes on another machine, and so would the search results that the model reads.
ISOLATED = ("-I", "-X", "utf8")
# What can be wrong with a saved task, most telling first. The harness holds every saved task as finished and grades it as it stands.
# - The first is a caveat on a grade that stands: the benchmark graded the state that the task had reached when the context ended it.
# - The second is a server's failure and not the model's. It leaves the whole run without a score, and the same command continues
#   the run from that task (`ask_again`).
# - After the last three the task has no grade that the lane can use. It counts as not passed while there are few of them, by the
#   lane's rule for items without a grade (`public_harness.without_a_grade`).
NO_OUTCOME = (
    "a_task_did_not_fit_the_context", "the_server_kept_failing_on_one_reply", "server_log_does_not_account_for_every_reply",
    "a_task_ended_in_no_known_way", "the_harness_gave_a_task_no_single_grade")
OUTGREW_THE_CONTEXT, SERVER_FAILED = NO_OUTCOME[:2]
_CONTEXT = re.compile(r"context (size|length)|exceed_context_size|prompt_too_long")
# Errors that are the model's own and not a server's. A reply with no words, no call and no thinking, which the benchmark refuses.
# And llama-server's answer when its chat parser cannot read a finished reply, such as a broken tool call. The benchmark ends the
# task there and grades what was done, and that grade stands.
_MODELS_OWN = (("empty_reply", re.compile(r"EmptyModelResponseError|InvalidModelResponseError")),
               ("unreadable_reply", re.compile(r"Error code: 500 - .*Failed to parse input at pos \d+")))
# What llama-server logs for one request: the length of the prompt as it took it, and then the length of what it generated.
_LOGGED = re.compile(rb"task\.n_tokens = (\d+)|print_timing: [^\n]*\| +eval time = +[\d.]+ ms / +(\d+) tokens")
# Both scripts run in the harness's own environment, with the benchmark's and EvalScope's own functions.
# The tasks in the order in which EvalScope asks them: its own shuffle of each domain, and the first so many.
_TASKS = r'''
import hashlib, json, sys
from automationbench.runner import strip_none_values
from evalscope.api.dataset.loader import _shuffle_in_place
from evalscope.benchmarks.automation_bench.utils import load_automation_bench_records
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
seed, count, domains = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
for domain, rows in load_automation_bench_records(domains).items():
    total = len(rows)
    _shuffle_in_place(rows, seed)
    for row in rows[:count]:
        info = json.loads(row["info"]) if isinstance(row["info"], str) else row["info"]
        checks = [[one["type"], {key: value for key, value in one.items() if key != "type"}] for one in map(strip_none_values, info.get("assertions") or [])]
        print(json.dumps({"domain": domain, "rows": total, "task": row["task"], "item_sha256": digest({"task": row["task"], "assertions": checks}),
                          "sent_sha256": digest([[message["role"], message["content"]] for message in row["prompt"]])}))
'''
# The benchmark's own checks, run again on each saved end state. As its environment does when a task begins, the task's
# starting state and checks are taken without the empty fields that the dataset library adds.
_REGRADE = r'''
import json, sys
from automationbench.rubric import partial_credit, task_completed_correctly
from automationbench.runner import strip_none_values
from automationbench.schema.world import WorldState
from evalscope.benchmarks.automation_bench.utils import load_automation_bench_records
out, files = sys.argv[1], sys.argv[2:]
tasks = {}
with open(out, "w", encoding="utf-8") as found:
    for path in files:
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            domain, task = row["metadata"]["domain"], row["metadata"]["task"]
            if domain not in tasks:
                tasks[domain] = {one["task"]: one for one in load_automation_bench_records([domain])[domain]}
            info = tasks[domain][task]["info"]
            info = json.loads(info) if isinstance(info, str) else dict(info)
            info["assertions"] = [strip_none_values(one) for one in info.get("assertions") or []]
            end = (row["model_output"].get("metadata") or {}).get("end_state")
            grade = {}
            if end is not None:
                try:  # a simulated app can keep a value of the model's that the benchmark's own model of that app refuses to load again
                    state = {"info": info, "world": WorldState(**end), "initial_state": strip_none_values(info.get("initial_state") or {})}
                    grade = {"partial_credit": partial_credit(state), "pass_rate": task_completed_correctly(state)}
                except Exception as error:
                    grade = {"not_regradable": "%s: %s" % (type(error).__name__, " ".join(str(error).split())[:200])}
            found.write(json.dumps({"domain": domain, "index": row["index"], "task": task, **grade}) + "\n")
'''


# Request and preparation ---------------------------------------------------------------------

def per_domain(panel: Mapping[str, Any]) -> int:
    """EvalScope's limit: how many tasks of each domain the panel holds."""
    count, left = divmod(len(panel["item_ids"]), len(DOMAINS))
    if left or not count:
        raise lane.HarnessError("panel %s does not hold the same number of tasks of every domain" % panel["panel_id"])
    return count


def request_problem(request: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Why this request cannot run this panel. The replies of a task are counted from the log of a server that Runner started."""
    if panel["benchmark"] != BENCHMARK:
        return None
    if request["server"]["mode"] != "managed":
        return "%s needs a managed server: the harness saves no length of a single reply, so they are read from the server's log" % panel["panel_id"]
    return None


def server_problem(panel: Mapping[str, Any], seen: Mapping[str, Any]) -> Optional[str]:
    context = seen.get("context_tokens_per_slot")
    if context is not None and context < panel["min_context_tokens"]:
        return "this panel needs a context of at least %d tokens" % panel["min_context_tokens"]
    return None


def _pin() -> Dict[str, Any]:
    return lane.load_pins()["scorers"][BENCHMARK]


def _index(home: Path) -> Path:
    pin = _pin()
    return lane._site_packages(home) / pin["package"]["folder"] / pin["search_index"]["file"]


def prepare(home: Path) -> None:
    """Have the benchmark write the index of its API search once, so that no run writes into the prepared environment.

    The benchmark builds that file from its own API descriptions at the first search, beside them. It holds no more than they do.
    """
    if not _index(home).is_file():
        with tempfile.TemporaryDirectory(prefix="infergrade-automation-") as scratch:
            lane._offline([str(home / "venv/bin/python"), *ISOLATED, "-c", "from automationbench.tools.api.search import api_search; api_search('index')"],
                          lane.harness_env(home, Path(scratch)), Path(scratch), "the benchmark could not write its search index", 300)
    verified(home)


def verified(home: Path) -> Dict[str, Any]:
    """Prove that the benchmark's package is the pinned source, file by file, and say what the lane leaves at the adapter's defaults.

    Its distribution is called automation-bench and its folder automationbench, and it is built here from the pinned source
    archive, so its file list is compared with one made from that archive.
    """
    pin = _pin()
    package, site = pin["package"], lane._site_packages(home)
    record = site / ("%s-%s.dist-info" % (package["distribution"], package["version"])) / "RECORD"
    if not record.is_file():
        raise lane.HarnessError("the pinned AutomationBench is not installed; %s" % PREPARE)
    listing = []
    with record.open(newline="", encoding="utf-8") as handle:
        for name, digest, _size in csv.reader(handle):
            if not name.startswith(package["folder"] + "/") or not digest:
                continue
            path = site / name
            actual = base64.urlsafe_b64encode(bytes.fromhex(lane._sha256_file(path))).rstrip(b"=").decode() if path.is_file() else ""
            if digest != "sha256=" + actual:
                raise lane.HarnessError("the installed AutomationBench was modified: %s" % name)
            listing.append("%s,%s\n" % (name, digest))
    known = {line.split(",")[0] for line in listing} | {"%s/%s" % (package["folder"], pin["search_index"]["file"])}
    extra = sorted(path.relative_to(site).as_posix() for path in (site / package["folder"]).rglob("*")
                   if path.is_file() and path.suffix != ".pyc" and path.relative_to(site).as_posix() not in known)
    if extra:
        raise lane.HarnessError("the installed AutomationBench has unexpected files: %s" % ", ".join(extra[:3]))
    if hashlib.sha256("".join(sorted(listing)).encode()).hexdigest() != package["files_sha256"]:
        raise lane.HarnessError("the installed AutomationBench was modified: its file list differs from the pinned source")
    if not _index(home).is_file() or lane._sha256_file(_index(home)) != pin["search_index"]["sha256"]:
        raise lane.HarnessError("the benchmark's search index is missing or is not the pinned one; %s" % PREPARE)
    return {"benchmark": {"name": package["distribution"], "version": package["version"], "commit": pin["commit"], "files_verified": len(listing)},
            "toolset": TOOLSET, "turns": TURNS, "seed_sent_in": "extra_body"}


def tasks(home: Path, seed: int, count: int) -> List[Dict[str, Any]]:
    """The first `count` tasks of every domain in the order in which EvalScope asks them with this seed, each with its two digests."""
    with tempfile.TemporaryDirectory(prefix="infergrade-automation-") as scratch:
        done = subprocess.run([str(home / "venv/bin/python"), *ISOLATED, "-c", _TASKS, str(seed), str(count), *DOMAINS], env=lane.harness_env(home, Path(scratch)),
                              cwd=scratch, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    if done.returncode:
        raise lane.HarnessError("the benchmark's tasks could not be read: %s" % done.stderr.strip()[-300:])
    return [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]


def command(python: Path, panel: Mapping[str, Any], model: str, label: str, generation: Mapping[str, Any], base: str, work: Path, reuse: bool) -> List[str]:
    """EvalScope's own command line for its AutomationBench adapter. Only public options.

    The tasks are EvalScope's own choice: its shuffle of each domain with the panel's seed, and the first so many of each.
    The adapter passes the temperature, the reply limit and `extra_body` on to the server, and leaves the seed out. `extra_body`
    goes into every request as it is, so the seed is put there too. It also leaves out how long the server may be silent, and its
    client would wait 600 seconds whatever the request says. EvalScope hands `--model-args` to that client as they are, so the
    time goes there.
    """
    sent = {**generation, "extra_body": {**generation["extra_body"], "seed": generation["seed"]}}
    asked = {BENCHMARK: {"subset_list": list(DOMAINS), "shuffle": True, "extra_params": {"toolset": TOOLSET}}}
    return [str(python), *ISOLATED, "-m", "evalscope.cli.cli", "eval", "--model", model, "--model-id", label, "--eval-type", "openai_api",
            "--api-url", base, "--api-key", "none", "--datasets", BENCHMARK, "--dataset-args", json.dumps(asked),
            "--limit", str(per_domain(panel)), "--seed", str(panel["shuffle_seed"]), "--eval-batch-size", "1",
            "--generation-config", json.dumps(sent), "--model-args", json.dumps({"timeout": generation["timeout"]}),
            "--work-dir", str(work), "--no-timestamp", *(["--use-cache", str(work)] if reuse else [])]


def report_fields(panel: Mapping[str, Any]) -> Dict[str, Any]:
    """What a report says beside its scores: what the panel's tasks score when nothing is done at all."""
    return {"passes_when_nothing_is_done": panel["passes_when_nothing_is_done"],
            "partial_credit_when_nothing_is_done": math.fsum(panel["partial_credit_when_nothing_is_done"].values()) / len(panel["item_ids"])}


# Reading tasks -------------------------------------------------------------------------------

def _canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _total(values: Sequence[Any]) -> Optional[float]:
    """The sum, or nothing at all if any part was not measured. A partial sum would look faster and shorter than it was."""
    if not values or any(type(value) not in (int, float) or not 0 < value < math.inf for value in values):
        return None
    return sum(values)


def _calls(message: Mapping[str, Any]) -> List[List[Any]]:
    """A reply's tool calls without their random ids. A call whose arguments are not JSON is kept apart by the adapter."""
    read = [[(call.get("function") or {}).get("name"), (call.get("function") or {}).get("arguments"), False] for call in message.get("tool_calls") or []]
    return read + [[(call.get("function") or {}).get("name"), (call.get("function") or {}).get("arguments"), True]
                   for call in (message.get("metadata") or {}).get("unparsed_tool_calls") or [] if isinstance(call, dict)]


def _files(work: Path, kind: str) -> List[Path]:
    """EvalScope's own files, one for each domain. The folder between is the run's model label."""
    found = sorted((work / kind).glob("*/%s_*.jsonl" % BENCHMARK))
    if len({path.parent for path in found}) > 1:
        raise ValueError("the harness saved tasks under more than one model name")
    return found


def facts(row: Mapping[str, Any]) -> Dict[str, Any]:
    """What the lane keeps of one saved task: counts, lengths, times, endings and digests. No question, reply or tool text."""
    output, messages = row.get("model_output") or {}, row.get("messages") or []
    saved, named = output.get("metadata") or {}, row.get("metadata") or {}
    replies = [message for message in messages if message.get("role") == "assistant"]
    said = [[lane._split(message.get("content") or "")[0], _calls(message)] for message in replies]
    usage, debug, perf = (saved.get(name) or {} for name in ("usage", "debug", "perf"))
    error = saved.get("error") or output.get("error")  # the benchmark's own record of what ended the task early, if anything did
    failed = str(error.get("error_chain_repr") or json.dumps(error, sort_keys=True)) if isinstance(error, dict) else str(error or "")
    last = messages[-1] if messages else {}
    return {
        "task": named.get("task"), "domain": named.get("domain"), "index": row.get("index"),
        "sent_sha256": _canonical([[message.get("role"), lane._split(message.get("content") or "")[0]] for message in messages if message.get("source") == "input"]),
        "item_sha256": _canonical({"task": named.get("task"), "assertions": [[one.get("type"), one.get("params")] for one in saved.get("assertion_results") or []]}),
        "metrics": saved.get("metrics") or {}, "graded_an_end_state": saved.get("end_state") is not None,
        "checks": {"scored": sum(not one.get("excluded") for one in saved.get("assertion_results") or []),
                   "passed": sum(bool(one.get("passed")) and not one.get("excluded") for one in saved.get("assertion_results") or []),
                   "not_scored": sum(bool(one.get("excluded")) for one in saved.get("assertion_results") or [])},
        "error": failed, "replies": len(replies), "ends_with_calls": last.get("role") == "assistant" and bool(_calls(last)),
        "ends_with_words": last.get("role") == "assistant" and not _calls(last),
        # What the benchmark itself counted. It adds a reply's tokens and its ending when it runs the reply's calls, so the last
        # reply of a task, which has none, is in neither.
        "counted": {"replies": len(debug.get("finish_reasons") or []), "endings": list(debug.get("finish_reasons") or []),
                    "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")},
        "model_calls": perf.get("model_calls"), "model_seconds": perf.get("model_time_s"), "tool_seconds": perf.get("tool_time_s"),
        "tool_calls": sum(len(calls) for _text, calls in said), "tool_calls_not_json": sum(broken for _text, calls in said for _name, _given, broken in calls),
        "empty": any(not text.strip() and not calls for text, calls in said),
        "reasoning_characters": sum(len(lane._split(message.get("content") or "")[1]) for message in replies),
        "inline_think_tag": any("<think>" in text or "</think>" in text for text, _calls_made in said),
        "said_sha256": _canonical(said), "talk_sha256": _canonical([[message.get("role"), message.get("content"), _calls(message)] for message in messages])}


def generations(log: bytes) -> List[Tuple[Optional[int], int]]:
    """Every generation in a piece of llama-server's log, in order: (tokens of the request, tokens generated).

    The first is null where the server did not log it.
    """
    found: List[Tuple[Optional[int], int]] = []
    request: Optional[int] = None
    for prompt, made in _LOGGED.findall(log):
        if prompt:
            request = int(prompt)
        else:
            found.append((request, int(made)))
            request = None
    return found


Generation = Tuple[Optional[int], int]  # (tokens of the request, tokens generated), as the server logged them


def _read(tasks: Sequence[Mapping[str, Any]], logged: Sequence[Generation], whole: bool, retried: Mapping[int, bool]) -> Tuple[List[Tuple[List[Generation], int]], Optional[int], List[int], Optional[int]]:
    """Give one attempt's generations to its tasks in order, under one reading of the places that can be read two ways.

    Returns (each task's generations and how many were passed over for it, as far as the reading holds; the number of the task
    where it stops holding, or None if it holds to the end; the tasks whose last reply can be read two ways; the first task for
    which a generation was passed over).

    What is certain about a task: its requests grow, because the conversation only grows. A request that was asked again has the
    length of the try before it, so of several generations in a row with one request length only the last can be a reply that the
    benchmark took, as long as the task has replies to come. At a task's last reply that is open: the generation after it can be
    another try, or the next task's first request with the same length by chance. `retried` says for which tasks it is read as a
    try. After a reply that the server could not read, the tries of that request follow and belong to no reply.
    """
    def asked_again(at: int) -> bool:
        return at + 1 < len(logged) and logged[at][0] is not None and logged[at][0] == logged[at + 1][0]

    blocks, place, open_at, doubt = [], 0, [], None  # type: List[Tuple[List[Generation], int]], int, List[int], Optional[int]
    for number, task in enumerate(tasks):
        count, counted = task["model_calls"], task["counted"]
        if type(count) is not int or count < max(1, task["replies"]) or counted["replies"] > count:
            return blocks, number, open_at, doubt
        taken, passed = [], 0  # type: List[Generation], int
        for reply in range(count):
            last = reply == count - 1
            while asked_again(place) and (not last or retried.get(number)):
                place, passed = place + 1, passed + 1
            if last and asked_again(place):
                open_at.append(number)
            if place >= len(logged):
                return blocks, number, open_at, doubt
            taken.append(logged[place])
            place += 1
        if _ending(task) == "unreadable_reply" and place < len(logged) and logged[place][0] is not None and (taken[-1][0] is None or logged[place][0] > taken[-1][0]):
            tries = logged[place][0]
            while place < len(logged) and logged[place][0] == tries:
                place, passed = place + 1, passed + 1
        requests = [request for request, _made in taken if request is not None]
        if any(before >= after for before, after in zip(requests, requests[1:])) or sum(made for _request, made in taken[:counted["replies"]]) != (counted["output_tokens"] or 0):
            return blocks, number, open_at, doubt
        if passed and doubt is None:
            doubt = number
        blocks.append((taken, passed))
    # An attempt that asked everything leaves nothing behind. One that was stopped leaves what its last task had generated.
    return blocks, (len(tasks) if whole and place != len(logged) else None), open_at, doubt


def _assign(tasks: Sequence[Mapping[str, Any]], logged: Sequence[Generation], whole: bool) -> List[Tuple[List[Generation], int]]:
    """One attempt's generations for its tasks in order, for as many tasks as the log leaves no doubt about.

    Every reading of the open places is tried, the plain one first, in which no generation is passed over at a last reply. If one
    reading alone holds to the end, that is the answer. If several do, they agree up to the first place that was read two ways,
    and nothing is said from that task on. If none does, nothing is said from the first task where the plain reading stops
    holding, or where it passed a generation over or left a place open, and nothing at all if what does not fit is a generation
    left over at the end.
    """
    budget = [200]  # readings tried. Open places are rare, and a log with more than this many readings is not one to trust

    def first_that_holds(fixed: Dict[int, bool]) -> Optional[Tuple[List[Tuple[List[Generation], int]], List[int], Dict[int, bool]]]:
        """The first reading that holds to the end among those that agree with `fixed`, trying the plain choice first at every later place."""
        chosen, low = dict(fixed), max(fixed, default=-1)
        while budget[0] > 0:
            budget[0] -= 1
            blocks, failed, open_at, _doubt = _read(tasks, logged, whole, chosen)
            if failed is None:
                return blocks, open_at, chosen
            still = [number for number in open_at if low < number <= failed and not chosen.get(number)]
            if not still:
                return None
            chosen = {number: value for number, value in chosen.items() if number < still[-1]}
            chosen[still[-1]] = True
        return None

    found = first_that_holds({})
    if found is None:
        blocks, failed, open_at, doubt = _read(tasks, logged, whole, {})
        if failed == len(tasks):  # every task could be read, and a generation is left over that none of them owns: it can lie anywhere
            return []
        return blocks[:min(place for place in (failed, doubt, open_at[0] if open_at else None) if place is not None)]
    blocks, open_at, chosen = found
    for number in open_at:  # can this last reply also be read as a try that was asked again, with everything before it read as it is?
        if budget[0] <= 0 or first_that_holds({**{earlier: value for earlier, value in chosen.items() if earlier < number}, number: True}) is not None:
            return blocks[:number]
    return blocks


def _accounted(work: Path, order: List[Dict[str, Any]], scheduled: int = 0) -> Dict[int, Tuple[List[Generation], int]]:
    """The server's own record of each saved task's replies, by the task's place in `order`, which is the order in which they were asked.

    For each such task: its replies' generations, and how many generations were passed over for it.
    The harness saves no length of a single reply. A managed server logs every generation, tasks are asked one at a time, and
    run.json says where each attempt begins in that log and how many tasks were saved before it. So the generations of an attempt
    belong to its tasks in order, as many to each as the benchmark says it made calls for. That is held against what is certain:
    a task's requests grow, the lengths of the replies that the benchmark counted add up to its figure, a request that was asked
    again left a generation that no reply owns, and an attempt that asked every task leaves nothing over (`_read`, `_assign`).
    From the first task about which the log leaves a doubt, nothing of that attempt is taken, and those tasks have no outcome.
    A task that was under way when an attempt was stopped left generations behind and was not saved. They come last and are left over.
    So do those of tasks that a later attempt asked again (`ask_again`): an attempt's tasks end where the next one's begin.
    """
    record, log = work.parent.parent / "run.json", work.parent / "server.log"
    if not record.is_file() or not log.is_file():
        return {}
    attempts = [attempt for attempt in lane._load(record)["attempts"] if type(attempt.get("server_log_start")) is int and type(attempt.get("items_already_answered")) is int]
    data, found = log.read_bytes(), {}  # type: bytes, Dict[int, Tuple[List[Generation], int]]
    for number, attempt in enumerate(attempts):
        later = attempts[number + 1] if number + 1 < len(attempts) else {"server_log_start": len(data)}
        end = min([one["items_already_answered"] for one in attempts[number + 1:]] + [len(order)])  # a later attempt can begin before this one did
        first = attempt["items_already_answered"]
        # Only the last attempt can have asked every task to its end, and only if every scheduled task is saved.
        whole = number + 1 == len(attempts) and scheduled > 0 and len(order) == scheduled
        for offset, block in enumerate(_assign(order[first:end], generations(data[attempt["server_log_start"]:later["server_log_start"]]), whole)):
            found[first + offset] = block
    return found


def _ending(found: Mapping[str, Any]) -> str:
    """How a saved task ended. The benchmark stops a task when a reply holds no call, after its 50th reply, and at an error.

    A request that a server refused as too long ends it too, with or without an error, and then it holds fewer replies.
    The model's own errors are looked for first: llama-server's error for a reply that it cannot read quotes the reply, and words
    of the model's such as "context length" must not pass for a server's refusal.
    """
    if found["error"]:
        own = next((name for name, pattern in _MODELS_OWN if pattern.search(found["error"])), None)
        return own or ("context" if _CONTEXT.search(found["error"]) else "error")
    return "stop" if found["ends_with_words"] else "turn_limit" if found["ends_with_calls"] and found["replies"] >= TURNS else \
        "context" if found["ends_with_calls"] or not found["replies"] else "unfinished"


def _outcome(found: Mapping[str, Any], logged: Optional[List[Tuple[Optional[int], int]]], panel: Mapping[str, Any], index: int, token_cap: int,
             context: Any, review: Optional[Mapping[str, Any]], passed_over: int = 0) -> Dict[str, Any]:
    """One outcome for one whole task. Raises ValueError if it is not the pinned task, asked and graded as the benchmark does.

    `passed_over` is how many generations of the server's log belong to this task and to none of its replies: tries of a request
    that was asked again.
    """
    item = panel["item_ids"][index]
    if found["task"] != item or found["sent_sha256"] != panel["sent_sha256"][index]:
        raise ValueError("saved task %s is not the pinned one, or was not asked as the benchmark asks it" % item)
    if found["graded_an_end_state"] and found["item_sha256"] != panel["item_sha256"][index]:
        raise ValueError("saved task %s was not graded with the benchmark's pinned checks" % item)
    metrics = found["metrics"]
    grade = ((review or {}).get("sample_score") or {}).get("score") or {}
    value = grade.get("value") or {}
    if review is not None and ((review["sample_score"].get("sample_metadata") or {}).get("task") != item or _review_talk(review) != found["talk_sha256"]
                               or (value.get(PASS), value.get(PARTIAL)) != (metrics.get("task_completed_correctly"), metrics.get("partial_credit"))):
        raise ValueError("the saved grade for task %s is for another record" % item)
    ended = _ending(found)
    lengths = [made for _request, made in logged or []]
    read = [request for request, _made in logged or []]
    endings = found["counted"]["endings"] + [None] * (len(lengths) - found["counted"]["replies"])  # the benchmark kept no ending for the rest
    # A reply was cut off if the server said so, or without its word if it is as long as the limit. One that the server cut
    # below the limit ended where the context did, and so did one whose request and reply together fill the context.
    cut = sum((ending == "length" or (ending is None and made >= token_cap)) and made >= token_cap for ending, made in zip(endings, lengths))
    full = sum((ending == "length" and made < token_cap) or (type(context) is int and request is not None and request + made >= context)
               for ending, made, request in zip(endings, lengths, read))
    known = all(ending in ("stop", "length", "tool_calls", None) and 0 < made <= token_cap for ending, made in zip(endings, lengths))
    single = (review is None or grade.get("status") == "success") and metrics.get("task_completed_correctly") in (0.0, 1.0) and type(metrics.get("partial_credit")) in (int, float) \
        and 0 <= metrics["partial_credit"] <= 1 and (metrics["task_completed_correctly"] == 1) == (metrics["partial_credit"] == 1) and found["graded_an_end_state"]
    # The context ended the task, or one of its replies. The benchmark graded the state that the task had reached, and that grade stands.
    outgrew = ended == "context" or full > 0
    missing = (False, ended == "error", logged is None, ended == "unfinished" or not known, not single)
    why = next((name for name, holds in zip(NO_OUTCOME, missing) if holds), None)
    graded = why is None and review is not None
    seconds = _total([found["model_seconds"]])
    return {
        "item_id": item, "stratum": panel["strata"][index], "status": "graded" if graded else "ungraded", "model_reply": why is None,
        "scores": {PASS: float(metrics["task_completed_correctly"]), PARTIAL: float(metrics["partial_credit"])} if graded else None,
        "finish_reason": ended, "hit_token_cap": cut > 0 or full > 0 or ended in ("turn_limit", "context"),
        # From the server's log, and null where it does not show them. What the benchmark itself counted is below.
        "input_tokens": _total(read), "output_tokens": _total(lengths),
        "seconds": None if seconds is None or type(found["tool_seconds"]) not in (int, float) else round(seconds + found["tool_seconds"], 3),
        "response_seconds": seconds and round(seconds, 3),
        "replies": len(lengths) if logged is not None else found["replies"], "reply_tokens": lengths,
        "largest_request_tokens": max(read) if _total(read) is not None else None,
        "tool_calls": found["tool_calls"], "tool_calls_not_json": found["tool_calls_not_json"],
        "replies_cut_off": cut, "replies_cut_by_the_context": full,
        "generations_passed_over": passed_over,  # what the server generated for a request of this task that was then asked again
        "empty_answer": found["empty"] or ended == "empty_reply", "reasoning_characters": found["reasoning_characters"], "inline_think_tag": found["inline_think_tag"],
        "checks": found["checks"],  # how many of the task's checks counted and passed. The benchmark leaves out a check that already held before the task began
        "counted_by_the_benchmark": {name: found["counted"][name] for name in ("replies", "input_tokens", "output_tokens")},
        "no_outcome": why,  # why it is not graded, by name. Null for a graded task and for one whose grade is still to come
        "caveat": OUTGREW_THE_CONTEXT if outgrew and why is None else None,  # what a reader has to know beside a grade that stands
        "reply_sha256": found["said_sha256"]}


def _review_talk(review: Mapping[str, Any]) -> str:
    return _canonical([[message.get("role"), message.get("content"), _calls(message)] for message in review.get("messages") or []])


def ingest(work: Path, panel: Mapping[str, Any], token_cap: int) -> List[Dict[str, Any]]:
    """One outcome per scheduled task, in panel order. Raises ValueError if a saved task is not the pinned one.

    EvalScope numbers the tasks of each domain from 0 and asks one domain after another. The panel lists them the other way
    round, every domain's first task, then every domain's second, so that a smaller panel is the start of a larger one.
    """
    count = per_domain(panel)
    logged: Dict[str, Dict[Tuple[int, int], List[Dict[str, Any]]]] = {"predictions": {}, "reviews": {}}
    for kind, rows in logged.items():
        for path in _files(work, kind):
            domain = path.stem[len(BENCHMARK) + 1:]
            for row in lane._jsonl(path):
                if domain not in DOMAINS or type(row.get("index")) is not int or not 0 <= row["index"] < count:
                    raise ValueError("the harness recorded items that were never scheduled")
                rows.setdefault((DOMAINS.index(domain), row["index"]), []).append(row)
    places = sorted(logged["predictions"])  # the order in which the tasks were asked
    single = [place for place in places if len(logged["predictions"][place]) == 1 and len(logged["reviews"].get(place, [])) <= 1]
    read = {place: facts(logged["predictions"][place][0]) for place in single}
    record = work.parent.parent / "run.json"
    context = lane._load(record)["identity"]["server"].get("context_tokens") if record.is_file() else None
    # Only a start of the asking order can be told apart in the server's log.
    order = [read[place] for place in places] if places == single and places == sorted((d, i) for d in range(len(DOMAINS)) for i in range(count))[:len(places)] else []
    accounted = _accounted(work, order, len(panel["item_ids"]))
    items = []
    for index, item in enumerate(panel["item_ids"]):
        place = (index % len(DOMAINS), index // len(DOMAINS))
        if place not in single:
            items.append({"item_id": item, "stratum": panel["strata"][index], "status": "duplicated" if place in places else "missing", "scores": None})
            continue
        review = (logged["reviews"].get(place) or [None])[0]
        taken, passed_over = accounted.get(places.index(place), (None, 0)) if order else (None, 0)
        items.append(_outcome(read[place], taken, panel, index, token_cap, context, review, passed_over))
    return items


def no_outcome(items: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """The most telling reason among the tasks that have no grade, or None."""
    found = {item.get("no_outcome") for item in items}
    return next((name for name in NO_OUTCOME if name in found), None)


def log_problem(logs: Path, items: List[Mapping[str, Any]], finished: bool) -> Optional[str]:
    """Why a run that ended has no score whatever its other tasks did: a server's failure ended a task. The same command continues it.

    Every other task without a grade is left to the lane's rule for items without a grade.
    """
    return SERVER_FAILED if any(item.get("no_outcome") == SERVER_FAILED for item in items) else None


def _most_without_a_grade(panel: Mapping[str, Any]) -> int:
    """The most tasks without a grade that a score of this panel could stand beside, whatever the score turns out to be."""
    return max(1, int(lane.MOST_WITHOUT_A_GRADE * len(panel["item_ids"])))


def stop_asking(work: Path, panel: Mapping[str, Any], token_cap: int) -> Optional[str]:
    """While a run is under way: why it can no longer have a score, by the name its attempt then ends with. None while it still can.

    A task that a server's failure ended leaves the run without a score at once, and the same command continues the run from
    that task. So do more tasks without a usable grade than a score can stand beside: the harness holds them as finished. Only
    what cannot change any more is counted. What the server's log says about a task can still change while the run goes on.
    """
    try:
        items = ingest(work, panel, token_cap)
    except ValueError:
        return None  # not the pinned tasks. The run reads them again when it ends, and refuses with the reason
    if any(item.get("no_outcome") == SERVER_FAILED for item in items):
        return SERVER_FAILED
    settled = sum(item.get("no_outcome") in NO_OUTCOME[3:] for item in items)
    return lane.TOO_MANY_WITHOUT_A_GRADE if settled > _most_without_a_grade(panel) else None


def resume_problem(work: Path, panel: Mapping[str, Any], token_cap: int) -> Optional[str]:
    """Why the run in this folder cannot be continued to a score: too many of its saved tasks have no grade that can be used.

    The harness holds each of them as finished and would not ask it again, so every continued run would end the same way.
    Called after `ask_again`, which has taken out the tasks that a server's failure ended.
    """
    try:
        items = ingest(work, panel, token_cap)
    except ValueError:
        return None
    lost = Counter(item["no_outcome"] for item in items if item.get("no_outcome"))
    if sum(lost.values()) <= _most_without_a_grade(panel):
        return None
    return ("this run cannot have a score any more: %d of its saved tasks have no grade that can be used (%s), a score of this panel can stand beside at most %d, "
            "and the harness would not ask them again. Start again in a new folder" % (
                sum(lost.values()), ", ".join("%d %s" % (count, name) for name, count in sorted(lost.items())), _most_without_a_grade(panel)))


def ask_again(work: Path, panel: Mapping[str, Any], token_cap: int) -> int:
    """Before a continued run starts: forget what the harness saved from the first task that a server's failure ended, so that it is asked again.

    The harness holds every saved task as finished, so a continued run would never ask such a task again and would end as before.
    Every task that was asked after it is forgotten too, because the server's log can only be told apart for a start of the asking
    order: what the dropped tasks generated then lies at the end of their attempt's part of the log and is left over, as for a
    task that was under way when a run was stopped. Only the lines of those tasks are taken out of the harness's own files, and
    every other line stays as the harness wrote it. Returns how many saved tasks were forgotten.
    """
    try:
        items = ingest(work, panel, token_cap)
    except ValueError:
        return 0  # not the pinned tasks. The run reads them again and refuses with the reason
    failed = [(index % len(DOMAINS), index // len(DOMAINS)) for index, item in enumerate(items) if item.get("no_outcome") == SERVER_FAILED]
    if not failed:
        return 0
    first, forgotten = min(failed), 0  # in the order in which the tasks are asked
    for kind in ("predictions", "reviews"):
        for path in _files(work, kind):
            domain, kept = DOMAINS.index(path.stem[len(BENCHMARK) + 1:]), []
            lines = path.read_bytes().split(b"\n")
            for line in lines:
                try:
                    place = (domain, json.loads(line.decode("utf-8", errors="replace"))["index"])
                except (ValueError, LookupError, TypeError):
                    place = None  # no saved task: left as it is
                if place is None or place < first:
                    kept.append(line)
                else:
                    forgotten += kind == "predictions"
            if len(kept) < len(lines):
                partial = path.with_name(path.name + ".partial")
                partial.write_bytes(b"\n".join(kept))
                os.replace(partial, path)
    return forgotten


def owns(items: Sequence[Mapping[str, Any]]) -> bool:
    """Whether all these items are AutomationBench tasks. Other benchmarks may use some of the same field names."""
    return bool(items) and all(item.get("stratum") in DOMAINS and str(item.get("item_id")).startswith(item["stratum"] + ".") for item in items)


def summary(items: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """What the lane's own summary says differently here: totals are unknown if any task's are."""
    done = [item for item in items if "replies" in item]

    def total(name: str) -> Optional[float]:
        found = _total([item[name] for item in done])
        return found if found is None or type(found) is int else round(found, 3)

    graded = [item for item in done if item["scores"]]
    return {"input_tokens": total("input_tokens"), "output_tokens": total("output_tokens"), "generation_seconds": total("response_seconds"), "tasks": {
            "seconds_of_replies_and_tools": total("seconds"), "model_response_seconds": total("response_seconds"),
            "without_known_time": sum(item["seconds"] is None for item in done), "ended": dict(sorted(Counter(item["finish_reason"] for item in done).items())),
            **{name: sum(item[name] for item in done) for name in ("replies", "tool_calls", "tool_calls_not_json", "replies_cut_off", "replies_cut_by_the_context")},
            "largest_request_tokens": max((item["largest_request_tokens"] for item in done), default=None) if all(item["largest_request_tokens"] for item in done) else None,
            "without_an_outcome": dict(sorted(Counter(item["no_outcome"] for item in done if item["no_outcome"]).items())),
            # Only where there is one, so that a report without such a task keeps its exact fields.
            **({"graded_where_the_context_ended": sum(item.get("caveat") == OUTGREW_THE_CONTEXT for item in graded)}
               if any(item.get("caveat") == OUTGREW_THE_CONTEXT for item in graded) else {}),
            # A task that ended at an error of the model's own keeps the grade the benchmark gave to what was done until then.
            "graded_after_an_error_of_the_model": sum(item["finish_reason"] in ("empty_reply", "unreadable_reply") for item in graded),
            "with_some_credit": sum(item["scores"][PARTIAL] > 0 for item in graded),
            "checks": {name: sum(item["checks"][name] for item in graded) for name in ("scored", "passed", "not_scored")},
            "by_category": {name: {"scheduled": sum(item["stratum"] == name for item in items),
                                   "graded": sum(item["stratum"] == name for item in graded),
                                   "passed": int(sum(item["scores"][PASS] for item in graded if item["stratum"] == name)),
                                   PARTIAL: (lambda values: math.fsum(values) / len(values) if values else None)([item["scores"][PARTIAL] for item in graded if item["stratum"] == name])}
                            for name in sorted({item["stratum"] for item in items})}}}


def caveats(summary: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What a reader has to know beside this benchmark's scores, from the summary alone: a name for programs, the count and a sentence."""
    count = (summary.get("tasks") or {}).get("graded_where_the_context_ended")
    if not count:
        return []
    return [{"caveat": "tasks_graded_where_the_context_ended", "items": count, "of": summary["scheduled"],
             "words": "%d of %d tasks outgrew the server's context: a request was refused as too long, or a reply ended where the context did. The benchmark graded "
                      "each on the state it had reached, and that grade is kept. With more context such a task could have gone on" % (count, summary["scheduled"])}]


# Offline regrading ---------------------------------------------------------------------------

def regrade(home: Path, private: Path, scratch: Path, panel: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Run the benchmark's own checks again on every saved end state, with the checks of the pinned package and no model server.

    The harness saves the state of the simulated apps as each task left it, and grades nothing but that state. The simulated apps
    make up ids and read the clock, so the saved calls cannot be played again on fresh apps: a later call would name an id
    that no longer exists. What this shows is that each grade follows from its saved end state. Whether that state is what the
    saved calls lead to is not shown.
    """
    files, out = _files(private / "harness", "predictions"), scratch / "regrade.jsonl"
    lane._offline([str(home / "venv/bin/python"), *ISOLATED, "-c", _REGRADE, str(out), *map(str, files)], lane.harness_env(home, scratch), scratch,
                  "the benchmark could not check the saved end states again", 900 + 10 * len(panel["item_ids"]))
    found = {(row["domain"], row["index"]): row for row in lane._jsonl(out)}
    grades = []
    for index, item in enumerate(panel["item_ids"]):
        row = found.get((DOMAINS[index % len(DOMAINS)], index // len(DOMAINS))) or {}
        if row.get("task") != item:
            raise lane.RescoreError("regrading did not see the saved task %s" % item, lane.REGRADE_CONTRADICTED)
        # One task that cannot be loaded again must not cost the others their regrade. The lane leaves it out and says so.
        grades.append({lane.NOT_REGRADABLE: row["not_regradable"]} if "not_regradable" in row else {name: float(row[name]) for name in METRICS if name in row})
    return grades
