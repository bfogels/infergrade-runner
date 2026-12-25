"""LiveCodeBench for the public benchmark lane: programs that the model writes are run against hidden tests.

EvalScope writes the prompt, takes the code out of the reply and runs it with its port of the benchmark's own
test runner. There is no prompt, parser or scorer here. That runner executes the model's code in the harness's
own processes, behind the benchmark's own guard, which is no sandbox. So a request has to say where that code
may run, in a field of its own, and nothing here runs without it: in a sandbox (public_harness_sandbox.py), or
on this machine as the user who started Runner. See docs/livecodebench.md.
"""
from __future__ import annotations

import collections
import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence

BENCHMARK = "live_code_bench"  # EvalScope's name for it
SUBSET = "v6"  # the problems added in release 6, as the harness names them
METRIC = "acc"  # the harness's name: 1 if the program passed every test of the problem
# Where the model's code may run. The request names it, the run's identity keeps it, and a regrade needs it again.
FIELD, IN_A_SANDBOX, ON_THIS_MACHINE = "model_code", "runs_in_a_sandbox", "runs_on_this_machine"
WHERE = (IN_A_SANDBOX, ON_THIS_MACHINE)
FOLDER = "model_code"  # the harness's working folder inside the run's private folder
PLATFORMS, DIFFICULTIES = ("atcoder", "leetcode"), ("easy", "medium", "hard")
# How the harness says a program ended, in its notes on a grade. LiveCodeBench's own numbers.
ENDINGS = {-2: "wrong_answer", -3: "out_of_time", -4: "runtime_error"}
# A failed program about which the harness noted nothing: its process crashed, was killed, or could not be started.
NO_RESULT = "no_result"
# Why a problem has no grade although the model replied, by the name in its `sandbox_problem`, in words that follow a count.
# The first is the harness's own word for it, which it records as a failed program. The others are public_harness_sandbox.py's.
UNTESTED = "the_grader_could_not_test_the_program"
NOT_GRADED = {UNTESTED: "whose program the grader could not test",
              "program_left_a_process_running": "whose program left a process running, so nothing was read from its sandbox",
              "sandbox_folder_over_limit": "whose program filled its sandbox's folder",
              "grading_failed": "whose test ended with an error in its sandbox",
              "grading_left_no_plain_logs": "whose sandbox left no log that could be taken"}
# The harness gives each test 6 seconds and a problem 7 seconds for each test before it gives up on all of them.
SECONDS_PER_TEST = 7
# Runs in the harness's own environment, which has a Parquet reader. Prints the file's row count and the digest of the
# wanted rows, in the wanted order, as the lane writes rows. With a target it also writes those rows there, with the
# file's own column types, and the digest is then of what it wrote.
ROWS = (
    "import hashlib,json,sys,pyarrow as pa,pyarrow.parquet as pq\n"
    "table=pq.read_table(sys.argv[1]); wanted=json.loads(sys.argv[3]); place={}\n"
    "for n,name in enumerate(table[sys.argv[2]].to_pylist()): place.setdefault(name,[]).append(n)\n"
    "if any(len(place.get(name,()))!=1 for name in wanted): sys.exit('the file does not hold each wanted row once')\n"
    "chosen=table.take(pa.array([place[name][0] for name in wanted]))\n"
    "if len(sys.argv)>4:\n"
    "    pq.write_table(chosen,sys.argv[4]); chosen=pq.read_table(sys.argv[4])\n"
    "digest=hashlib.sha256()\n"
    "for row in chosen.to_pylist(): digest.update((json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\\n').encode())\n"
    "print(table.num_rows,digest.hexdigest())\n"
)


# The same check, and each wanted row written alone to the file named for its place: {"<place>": "<file>"}. A row is read
# again after it was written and has to be the pinned row.
PARTS = (
    "import hashlib,json,sys,pyarrow as pa,pyarrow.parquet as pq\n"
    "table=pq.read_table(sys.argv[1]); wanted=json.loads(sys.argv[3]); targets=json.loads(sys.argv[4]); place={}\n"
    "for n,name in enumerate(table[sys.argv[2]].to_pylist()): place.setdefault(name,[]).append(n)\n"
    "if any(len(place.get(name,()))!=1 for name in wanted): sys.exit('the file does not hold each wanted row once')\n"
    "chosen=table.take(pa.array([place[name][0] for name in wanted]))\n"
    "digest=hashlib.sha256()\n"
    "for n,row in enumerate(chosen.to_pylist()):\n"
    "    digest.update((json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\\n').encode())\n"
    "    if str(n) in targets:\n"
    "        pq.write_table(chosen.slice(n,1),targets[str(n)])\n"
    "        if pq.read_table(targets[str(n)]).to_pylist()!=[row]: sys.exit('a row was not written as it is')\n"
    "print(table.num_rows,digest.hexdigest())\n"
)

# What a run's report says about how far its grades can be trusted. The benchmark's test runner executes a program
# inside the process that holds the expected outputs and decides the result (EvalScope 1.16.0, live_code_bench:
# testing_util.py compile_code and grade_stdio, evaluate_utils.py _temp_run). No sandbox around it changes that.
OWN_GRADE = ("A program can pass its own problem without solving it: the benchmark's test runner executes it inside the process "
             "that holds the expected outputs and records the result.")
OTHER_GRADES = {
    IN_A_SANDBOX: "Each problem's program is tested in a sandbox of its own, so it cannot read or change another problem's tests, program or grade.",
    ON_THIS_MACHINE: "The programs ran on the open machine, where one program can change any other problem's grade, and the machine itself."}
UNCHECKED = "Nobody independent has checked this arrangement. Do not use these grades as a trusted public score."


def integrity(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """For the report of a LiveCodeBench run: what its grades are protected against, in words and as yes or no. Empty for every other panel."""
    if settings.get(FIELD) not in WHERE:
        return {}
    alone = settings[FIELD] == IN_A_SANDBOX
    return {"grade_integrity": {"own_grade_protected": False, "other_grades_protected": alone, "one_sandbox_per_problem": alone, "independently_checked": False,
                                "open_points": [OWN_GRADE, *([] if alone else [OTHER_GRADES[ON_THIS_MACHINE]]), UNCHECKED],
                                "closed_points": [OTHER_GRADES[IN_A_SANDBOX]] if alone else []}}


def part(panel: Mapping[str, Any], place: int) -> Dict[str, Any]:
    """The panel of one problem: every list that has one entry for each problem keeps the entry of this one."""
    size = len(panel["item_ids"])
    return {name: [value[place]] if isinstance(value, list) and len(value) == size else value for name, value in panel.items()}


def applies(panel: Mapping[str, Any]) -> bool:
    return panel["benchmark"] == BENCHMARK


def value_problem(request: Mapping[str, Any]) -> Optional[str]:
    if FIELD in request and request[FIELD] not in WHERE:
        return "%s must be one of: %s" % (FIELD, ", ".join(WHERE))
    return None


def request_problem(request: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Why this request cannot run. `request` can also be a finished run's identity, for a regrade."""
    if not applies(panel):
        return "only LiveCodeBench panels take %s" % FIELD if FIELD in request else None
    if request.get(FIELD) not in WHERE:
        return ("%s is graded by running code that the model wrote, so the request has to say where that code may run. \"%s\": \"%s\" tests it "
                "without network and with one folder to write in, in macOS's own sandbox or in a container on Linux. \"%s\": \"%s\" tests it "
                "on this machine, as your user, where only the benchmark's own guard stands between that code and your files and network, and "
                "that guard is no sandbox. See docs/livecodebench.md" % (panel["panel_id"], FIELD, IN_A_SANDBOX, FIELD, ON_THIS_MACHINE))
    if request.get("concurrency", 1) > 1 and not confined(request):
        # In a sandbox the first program is tested after the last reply, alone. On the open machine the harness tests programs
        # while other questions are asked: they would run beside each other and against their time limits.
        return "%s is asked one question at a time where the programs run on this machine. Several at once need %s: \"%s\"" % (panel["panel_id"], FIELD, IN_A_SANDBOX)
    return None


def regrade_problem(identity: Mapping[str, Any], panel: Mapping[str, Any], here: bool) -> Optional[str]:
    """Why a finished run cannot be regraded as asked. That a folder says its programs ran on the open machine is no leave to run them on this one."""
    if applies(panel) and identity.get(FIELD) == ON_THIS_MACHINE and not here:
        return ("this run tested the model's programs on the open machine, and a regrade runs the saved programs again: on this machine, as your user, behind the "
                "benchmark's own guard only, which is no sandbox. The folder cannot allow that for you. Say so yourself with --model-code-on-this-machine. See docs/livecodebench.md")
    return None


def confined(settings: Mapping[str, Any]) -> bool:
    """Whether the model's code may only run in a sandbox. `settings` is a request or a run's identity."""
    return settings.get(FIELD) == IN_A_SANDBOX


def where(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The field in a request or in a run's identity. Empty for every other panel."""
    return {FIELD: settings[FIELD]} if FIELD in settings else {}


def dataset_args(folder: Any) -> Dict[str, Any]:
    """Where the harness finds the panel's rows, and under which of its own subset names."""
    return {"local_path": str(folder), "subset_list": [SUBSET]}


def card() -> str:
    """A dataset card that names the one subset. The harness's dataset library needs it to find a subset in a folder."""
    return "---\nconfigs:\n- config_name: %s\n  data_files:\n  - split: test\n    path: %s\n---\n" % (SUBSET, data_file())


def data_file() -> str:
    return "%s/test-00000-of-00001.parquet" % SUBSET


def log_name() -> str:
    return "%s_%s.jsonl" % (BENCHMARK, SUBSET)


def room_problem(panel: Mapping[str, Any], reply: int, context: Any) -> Optional[str]:
    """Why a server with this context cannot be asked. The longest question is counted with o200k_base, so this is a floor."""
    if not applies(panel) or type(context) is not int:
        return None
    longest = max(panel["prompt_tokens"])
    if context >= longest + reply:
        return None
    return "%s does not fit: its longest question has %d tokens, counted with o200k_base, and a reply may take %d, so server.context_tokens must be at least %d and is %d" % (
        panel["panel_id"], longest, reply, longest + reply, context)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text") or "" for part in content if isinstance(part, dict) and part.get("type") == "text")


def sent_digest(messages: Any) -> Optional[str]:
    """Identity of everything the harness said to the model for one item: every message but the model's own."""
    if not isinstance(messages, list) or not all(isinstance(message, dict) and isinstance(message.get("role"), str) for message in messages):
        return None
    said = [[message["role"], _text(message.get("content") or "")] for message in messages if message["role"] != "assistant"]
    return hashlib.sha256(json.dumps(said, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def binding_problem(panel: Mapping[str, Any], index: int, messages: Any) -> bool:
    """True unless a log row holds exactly what the unmodified harness sends for the pinned item at this place.

    The harness saves no item id with a reply here, because the tests are large. The whole request is pinned instead.
    """
    roles = [message.get("role") for message in messages] if isinstance(messages, list) and all(isinstance(m, dict) for m in messages) else []
    return roles[:2] != ["system", "user"] or roles[2:] not in ([], ["assistant"]) or sent_digest(messages) != panel["sent_sha256"][index]


def notes(score: Mapping[str, Any]) -> Dict[str, Any]:
    """What the harness wrote beside a grade: whether it found code in the reply, and how a failed program ended.

    These are the harness's own notes, read and not judged. `grader_failed` means that the harness could not test the
    program at all and still recorded a failure.
    """
    noted = score.get("metadata") if isinstance(score.get("metadata"), dict) else {}
    code = score.get("extracted_prediction")
    ending = None
    for group in noted.get("final_metadata") or []:
        for entry in group if isinstance(group, list) else []:
            try:
                found = json.loads(entry) if isinstance(entry, str) else entry
            except ValueError:
                continue
            if isinstance(found, dict) and found.get("error_code") in ENDINGS:
                ending = ENDINGS[found["error_code"]]
    failed = "final_metadata" not in noted
    if ending is None and not failed and (score.get("value") or {}).get(METRIC) == 0:
        ending = NO_RESULT
    return {"code_found": bool(code.strip()) if isinstance(code, str) else None, "program_ended": ending, "grader_failed": failed}


def without_the_untested(item: Mapping[str, Any]) -> Dict[str, Any]:
    """An item that was graded in a sandbox of its own. If the harness says that it could not test the program, the failure it recorded is no grade."""
    if not item.get("grader_failed"):
        return dict(item)
    return {**item, "status": "ungraded", "scores": None, "sandbox_problem": UNTESTED}


def run_problem(items: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Why a run gets no score whatever the count of grades says: a failure of the grader is not a wrong answer.

    In a sandbox each problem is graded by a start of the harness of its own. So one that the grader could not test has lost
    its grade already (`without_the_untested`), and the lane's rule for items without a grade decides. On the open machine one start graded
    them all, and one such failure is this one's.

    The harness records a program that it could not start like one that crashed. One such program proves nothing. If
    none of two or more programs gave a result, the cause is where they ran, in a sandbox as outside one.
    """
    programs = [item for item in items if item.get("code_found") or item.get("grader_failed")]
    if any(item.get("grader_failed") and not item.get("sandbox_problem") for item in programs) or (
            len(programs) > 1 and all(item.get("grader_failed") or item.get("program_ended") == NO_RESULT for item in programs)):
        return "the_grader_could_not_test_a_program"
    return None


def owns(items: Sequence[Mapping[str, Any]]) -> bool:
    return bool(items) and all("contest_month" in item for item in items)


def _counted(items: Sequence[Mapping[str, Any]], field: str, names: Sequence[str]) -> Dict[str, Dict[str, int]]:
    return {name: {"scheduled": sum(item[field] == name for item in items),
                   "graded": sum(item[field] == name and item["status"] == "graded" for item in items),
                   "passed": int(sum(item["scores"][METRIC] for item in items if item[field] == name and item["scores"]))}
            for name in names}


def summary(items: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """Counts by where a problem is from, how hard its authors call it and when its contest was, and how failed programs ended."""
    graded = [item for item in items if item["status"] == "graded"]
    return {"by_platform": _counted(items, "platform", PLATFORMS), "by_difficulty": _counted(items, "difficulty", DIFFICULTIES),
            "by_contest_month": _counted(items, "contest_month", sorted({item["contest_month"] for item in items})),
            "no_code_found": sum(item.get("code_found") is False for item in graded),
            # Depends on this machine's speed and on what else it was doing.
            "programs_out_of_time": sum(item.get("program_ended") == "out_of_time" for item in graded),
            "programs_without_result": sum(item.get("program_ended") == NO_RESULT for item in graded),
            # Problems whose own sandbox gave no grade that could be taken, and why. Only there when there are any.
            **({"not_graded_in_the_sandbox": dict(collections.Counter(item["sandbox_problem"] for item in items if item.get("sandbox_problem")))}
               if any(item.get("sandbox_problem") for item in items) else {})}


def labels(panel: Mapping[str, Any], index: int) -> Dict[str, str]:
    """An item's place in the benchmark's own mix, from the panel file."""
    platform, difficulty = panel["strata"][index].split("/")
    return {"stratum": panel["strata"][index], "platform": platform, "difficulty": difficulty, "contest_month": panel["contest_dates"][index][:7]}


def regrade_seconds(panel: Mapping[str, Any]) -> int:
    """The longest a regrade may take: every test of every problem at the harness's own limit, and time to start."""
    return 900 + SECONDS_PER_TEST * sum(panel["tests"])
