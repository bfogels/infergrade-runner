"""Experimental: may a new llama.cpp build be offered in place of the one in use?

Runs both builds on this machine with one pinned model file per architecture and compares
loading, device, memory, chat template, tool calls, thinking, answers and speed. A check
passes, fails or is not proven, and only a full set of passes makes a build "qualified",
for exactly those files on that platform. The outcome is written to a record. Nothing else
changes: no pin, catalog, selection, score or ranking. See docs/engine_qualification.md.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
from pathlib import Path
import platform as host
import re
from statistics import NormalDist, mean, median, stdev
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error

from infergrade import __version__
from infergrade import endpoint_performance as perf
from infergrade import paired_difference as paired
from infergrade import public_harness as lane
from infergrade import public_harness_compare as graded_runs
from infergrade.atomic_json import write_json_atomic
from infergrade.paths import runner_root
from infergrade.process_locks import file_lock
from infergrade.statistical_bounds import wilson_score_interval

RECORD_VERSION = "infergrade.engine_qualification_record.experimental_v1"
# Fixed before any build is tried, and part of every record. docs/engine_qualification.md gives the reasons.
RULES: Dict[str, Any] = {
    "context_tokens": 8192, "load_tries": 2,
    "short_questions": 30, "long_questions": 4, "answer_tokens": 256, "alternatives": 10,
    "near_tie": 0.5,       # where two answers part, each build gives the other's token at least this share of its own choice's probability
    "mean_drift": 0.01,    # nats, over all tokens both builds wrote alike
    "tool_tokens": 512, "thinking_tokens": 2048,
    "memory_growth": 0.05,
    "speed_pairs": 6, "speed_requests": 15, "speed_tokens": 128, "speed_tolerance": 0.05,
    "graded_panel": "mmlu-pro-compare-350-v1", "graded_margin": 0.05, "graded_tokens": 4096,
    "graded_floor": 0.2,   # guessing gets about 0.1, and a build that can only guess has nothing left to lose
}
CHECKS = ("load", "device", "settings", "memory", "template", "tools", "thinking", "answers", "speed")
# How llama.cpp names this platform's own memory. CUDA_Host is ordinary memory, so it is not a GPU.
PLATFORMS = {"metal": re.compile(r"(?i)(mtl|metal)"), "cuda": re.compile(r"(?i)cuda\d"), "cpu": re.compile(r"(?i)(cpu|amx|blas)")}
EXIT_CODES = {"qualified": 0, "rejected": 4, "not_proven": 5}
LOAD_SECONDS, REQUEST_SECONDS, SETTLE_SECONDS = 600, 900, 120
# One-sided 95% points of Student's t for 1 to 11 degrees of freedom.
_T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796)
_BUFFER = re.compile(r"\w:\s+(\S+)\s+([\w ]+?)\s+buffer size\s*=\s*([\d.]+) MiB")
_HOST_REASONS = {"interrupted", "memory_pressure_critical"}


class Stopped(RuntimeError):
    """Stopped for a reason that says nothing about a build. --resume continues."""


# Data and files -----------------------------------------------------------------

def load_data() -> Dict[str, Any]:
    return lane._load(runner_root() / "runtime" / "engine_qualification.json")


def build_files(binary: Path, which: str) -> Dict[str, str]:
    """Digests of the server and of the shared libraries beside it, which hold most of llama.cpp."""
    if not binary.is_file():
        raise lane.HarnessError("the %s build has no llama-server at the given path" % which)
    libraries = lane._libraries_digest(binary)
    if libraries == lane._digest([]):
        raise lane.HarnessError("the %s build has no libraries beside its llama-server, so a record could not be tied to them" % which)
    return {"binary_sha256": lane._sha256_file(binary), "libraries_sha256": libraries}


def questions(cache: Path) -> Dict[str, List[Dict[str, str]]]:
    """Public text only: the prompts of a pinned panel, and pinned conversations about documents (about 2,700 tokens each)."""
    pins, panel = lane.load_pins(), lane.load_panel(perf.WORKLOADS["short-chat-30-v1"])
    homes = {}
    for name in (panel["harness"], "aiperf"):
        spec = lane.harness_pins(pins, name)
        homes[name] = lane.harness_home(spec, cache)
        lane.verify_prepared(homes[name], spec)
    asked = {"short-%d" % number: [{"role": "user", "content": row["prompt"]}]
             for number, row in enumerate(lane.read_rows(homes[panel["harness"]], panel)[:RULES["short_questions"]])}
    work = lane._load(lane._resources() / "workloads" / (perf.DOCUMENTS + ".json"))
    rows = lane._jsonl(homes["aiperf"] / "scorers" / work["source"] / work["file"])
    for number, chat in enumerate(perf.conversations(work, rows, RULES["long_questions"], "engine qualification")):
        asked["long-%d" % number] = chat[2]  # new documents after two earlier turns: the longest of the three
    return asked


def server_request(sentinel: Mapping[str, Any], model: Path, binary: Path, files: Mapping[str, str], platform: str) -> Dict[str, Any]:
    return {"model": {"label": sentinel["family"], "path": str(model), "sha256": sentinel["sha256"]},
            "server": {"mode": "managed", "binary": str(binary), "binary_sha256": files["binary_sha256"],
                       "context_tokens": RULES["context_tokens"], "gpu_layers": 0 if platform == "cpu" else 999}}


# One server session ---------------------------------------------------------------

def _calm(say: Callable[[str], None]) -> None:
    """Give this run's own last server time to leave memory, then insist on the lane's quiet machine."""
    deadline, told = time.monotonic() + SETTLE_SECONDS, False
    while True:
        problem = lane.readiness_problem(lane.machine_sample(), lane.competing_benchmark())
        if not problem:
            return
        if time.monotonic() > deadline:
            raise Stopped("the machine is not ready: %s" % problem)
        if not told:
            say("waiting up to %d seconds: %s" % (SETTLE_SECONDS, problem))
            told = True
        time.sleep(5)


class _Died(RuntimeError):
    """The server went away while it was working."""


@contextlib.contextmanager
def _host_trouble():
    """Turn the lanes' own refusals over a busy machine into Stopped. Everything else passes through."""
    try:
        yield
    except lane.HarnessError as error:
        if re.match(r"not started|interrupted|port \d+, which", str(error)):
            raise Stopped(str(error)) from None
        raise
    except (Stopped, _Died):
        raise
    except RuntimeError as error:  # one benchmark at a time: another one holds the lock
        raise Stopped(str(error)) from None


def _ask(url: str, payload: Any, process: Any, stop: Any) -> Tuple[Any, Optional[str]]:
    """(answer, error) of one request. Given up as soon as the server dies, memory runs short or someone stops the run."""
    found: Dict[str, Any] = {}

    def work() -> None:
        try:
            found["body"] = lane._http_json(url, payload, timeout=REQUEST_SECONDS)
        except urllib.error.HTTPError as error:
            found["error"] = "HTTP %d" % error.code
        except Exception as error:  # noqa: BLE001 - the kind is all that is kept
            found["error"] = type(error).__name__

    thread, looked = threading.Thread(target=work, daemon=True), time.monotonic()
    thread.start()
    while thread.is_alive():
        thread.join(0.05)
        if stop.reason:
            raise Stopped("interrupted")
        if time.monotonic() - looked > 5:
            looked = time.monotonic()
            if lane.machine_sample()["pressure_level"] == 4:
                raise Stopped("memory pressure became critical")
    if found.get("error") and not found["error"].startswith("HTTP"):
        with contextlib.suppress(subprocess.TimeoutExpired):  # a dying server drops the connection just before it is gone
            process.wait(timeout=2)
            raise _Died()
    return found.get("body"), found.get("error")


def _reply(body: Any, error: Optional[str]) -> Dict[str, Any]:
    """What one chat request returned, with each token's probability and the runners-up."""
    if error:
        return {"error": error}
    try:
        choice = body["choices"][0]
        message, tokens = choice["message"], (choice.get("logprobs") or {}).get("content") or []
        return {"error": None, "content": message.get("content") or "", "reasoning": message.get("reasoning_content") or "",
                "calls": message.get("tool_calls") or [], "finish": choice["finish_reason"], "tokens": body["usage"]["completion_tokens"],
                "ids": [token["id"] for token in tokens], "logprobs": [float(token["logprob"]) for token in tokens],
                "others": [{str(other["id"]): float(other["logprob"]) for other in token["top_logprobs"]} for token in tokens]}
    except (LookupError, TypeError, ValueError, AttributeError):
        return {"error": "an unexpected answer"}


def memory_by_kind(log: str) -> Dict[str, Dict[str, float]]:
    """MiB the server reports at load: {kind: {device: size}}. A compute buffer that is made again replaces the earlier one."""
    found: Dict[str, Dict[str, float]] = {}
    for device, kind, size in _BUFFER.findall(log):
        sizes, name = found.setdefault(kind, {}), re.sub(r"_Mapped$", "", device)
        sizes[name] = float(size) + (0.0 if kind == "compute" else sizes.get(name, 0.0))
    return found


def session(request: Mapping[str, Any], folder: Path, asked: Mapping[str, Any], requests: Optional[Mapping[str, Any]], cache: Path) -> Dict[str, Any]:
    """Start one build, look at what it reports and ask it everything. `requests` is None for the repeat, which only answers."""
    folder.mkdir(parents=True, mode=0o700)
    (folder / "home").mkdir(mode=0o700)
    port, log = lane._free_port(), folder / "server.log"
    root = "http://127.0.0.1:%d" % port
    with file_lock(cache / "benchmark.lock", blocking=False, busy_message="another public benchmark run is active"), lane._Stop() as stop, \
            lane.leashed(lane.server_command(request, port), lane._base_env({"HOME": str(folder / "home")}), log, folder) as process:
        try:
            lane._wait_ready(root + "/health", process, stop, time.monotonic() + LOAD_SECONDS, lambda: None)
        except lane.HarnessError:
            if stop.reason:
                raise Stopped("interrupted") from None
            return {"state": "did not load", "why": "it exited while loading the model" if process.poll() is not None else "it was not ready in %d seconds" % LOAD_SECONDS}
        seen, text = lane.observe_server(root + "/v1", request, log), log.read_text(encoding="utf-8", errors="replace")
        found: Dict[str, Any] = {"state": "finished", "server": seen, "setting_problem": lane.setting_problem(request, seen), "memory": memory_by_kind(text),
                                 "gpu": sorted(set(re.findall(r"using device \S+ \(([^)\n]{1,80})\)", text))), "renders": {}, "tools": {}, "thinking": {}, "answers": {}}
        sent = []

        def chat(messages: Any, tokens: int, thinking: bool, **more: Any) -> Dict[str, Any]:
            body = {"model": request["model"]["label"], "messages": messages, **perf.request_body({"reply": {"max_tokens": tokens, "thinking": thinking}}), **more}
            for _ in range(2):  # one dropped request is not a finding
                reply = _reply(*_ask(root + "/v1/chat/completions", body, process, stop))
                if not reply["error"]:
                    sent.append({"model_reply": True, "output_tokens": reply["tokens"]})
                    break
            return reply

        try:
            if requests:
                for case in requests["conversations"]:
                    for on in (False, True):
                        body, error = _ask(root + "/apply-template", {"messages": case["messages"], **({"tools": case["tools"]} if "tools" in case else {}),
                                                                      "chat_template_kwargs": {"enable_thinking": on}}, process, stop)
                        prompt = body.get("prompt") if isinstance(body, dict) else None
                        found["renders"]["%s, thinking %s" % (case["name"], "on" if on else "off")] = prompt if isinstance(prompt, str) and not error else None
                for case in requests["tools"]:
                    found["tools"][case["name"]] = chat(case["messages"], RULES["tool_tokens"], False, **{key: case[key] for key in ("tools", "tool_choice") if key in case})
                for case in requests["thinking"]:
                    found["thinking"][case["name"]] = chat(case["messages"], RULES["thinking_tokens"], True)
            for name, messages in asked.items():
                found["answers"][name] = chat(messages, RULES["answer_tokens"], False, logprobs=True, top_logprobs=RULES["alternatives"])
        except _Died:
            return {"state": "died", "why": "it stopped while answering"}
        found["sampler_problem"] = lane.evidence_problem({"protocol": "paired_v1"}, lane._server_evidence(log), sent) if sent else "it answered nothing"
        return found


# Judging. Only these rules decide, and each is a plain function of what was seen ---------

def _verdict(status: str, why: Optional[str] = None, **figures: Any) -> Dict[str, Any]:
    return {"status": status, "why": why, **figures}


def _on_device(step: Mapping[str, Any], platform: str) -> Tuple[Optional[float], float]:
    """(share of the model's weights on this platform's device, all weights in MiB), or None without a report."""
    sizes = step["memory"].get("model") or {}
    total = sum(sizes.values())
    return (sum(size for name, size in sizes.items() if PLATFORMS[platform].match(name)) / total if total else None), total


def check_device(before: Mapping[str, Any], after: Mapping[str, Any], platform: str) -> Dict[str, Any]:
    shares = [_on_device(step, platform)[0] for step in (before, after)]
    layers = [[step["server"]["gpu_layers_offloaded"], step["server"]["gpu_layers_total"]] for step in (before, after)]
    figures = {"share_of_weights": shares, "layers": layers, "gpu": sorted({name for step in (before, after) for name in step["gpu"]})}
    if None in shares:
        return _verdict("unproven", "the server does not say where the model's weights are", **figures)
    if platform == "cpu":
        away = [any(not PLATFORMS["cpu"].match(name) for sizes in step["memory"].values() for name in sizes) for step in (before, after)]
        if any(away):
            return _verdict("unproven", "a build also uses a GPU, so this is not a CPU result; use CPU builds", **figures)
        return _verdict("pass", **figures)
    short = [not share or done == 0 or (done is not None and done < total) for share, (done, total) in zip(shares, layers)]
    if short[0]:
        return _verdict("unproven", "the build in use does not run fully on %s here, so there is nothing to compare with" % platform, **figures)
    if short[1]:
        return _verdict("fail", "it runs the model on the CPU, at least in part", **figures)
    if layers[0][0] is None or layers[1][0] is None:
        return _verdict("unproven", "the server does not say how many layers run on the GPU", **figures)
    if shares[1] < shares[0] * (1 - RULES["memory_growth"]):
        return _verdict("fail", "it leaves more of the model's weights on the CPU", **figures)
    return _verdict("pass", **figures)


def check_settings(before: Mapping[str, Any], after: Mapping[str, Any]) -> Dict[str, Any]:
    for which, step in (("the build in use", before), ("the new build", after)):
        problem = step["setting_problem"] if "GPU" not in (step["setting_problem"] or "") else None  # check_device judges that
        problem = problem or (step["sampler_problem"] and "its log does not confirm the requested sampling (%s)" % step["sampler_problem"])
        if problem:
            return _verdict("unproven", "%s: %s" % (which, problem))
    return _verdict("pass")


def check_memory(before: Mapping[str, Any], after: Mapping[str, Any], platform: str) -> Dict[str, Any]:
    if any(not step["memory"].get(kind) for step in (before, after) for kind in ("model", "compute")):
        return _verdict("unproven", "the server does not report its memory buffers")
    totals = [sum(size for sizes in step["memory"].values() for size in sizes.values()) for step in (before, after)]
    device = [sum(size for sizes in step["memory"].values() for name, size in sizes.items() if PLATFORMS[platform].match(name)) for step in (before, after)]
    growth = max(new / old - 1 for old, new in (totals, device) if old)
    figures = {"total_mib": [round(size, 1) for size in totals], "on_device_mib": [round(size, 1) for size in device], "growth": round(growth, 4),
               "by_kind": [step["memory"] for step in (before, after)]}
    if growth > RULES["memory_growth"]:
        return _verdict("fail", "it reserves %.1f%% more memory for the same settings" % (100 * growth), **figures)
    return _verdict("pass", **figures)


def _parts(case: Mapping[str, Any]) -> List[str]:
    """Text that has to be in any rendering of this conversation."""
    return [message["content"] for message in case["messages"] if message.get("content")] + [tool["function"]["name"] for tool in case.get("tools", [])]


def check_template(before: Mapping[str, Any], after: Mapping[str, Any], requests: Mapping[str, Any]) -> Dict[str, Any]:
    changed, lost, shown = [], [], 0
    for case in requests["conversations"]:
        for switch in ("off", "on"):
            name = "%s, thinking %s" % (case["name"], switch)
            old, new = before["renders"].get(name), after["renders"].get(name)
            if old is None:
                continue  # the template refuses this conversation, in both builds or only in the old one
            shown += 1
            if new is None or any(part in old and part not in new for part in _parts(case)):
                lost.append(name)
            elif new != old:
                changed.append(name)
    figures = {"conversations": shown, "changed": changed, "lost": lost}
    if lost:
        return _verdict("fail", "it fails to put part of a conversation into the prompt", **figures)
    if not any(name.startswith("one_question") for name in before["renders"] if before["renders"][name]):
        return _verdict("unproven", "the build in use cannot render a plain question", **figures)
    return _verdict("graded" if changed else "pass", "it writes the prompt differently" if changed else None, **figures)


def tool_outcome(case: Mapping[str, Any], reply: Mapping[str, Any]) -> str:
    """"call" only for a structured call of an offered tool with every required argument."""
    if reply["error"]:
        return "error"
    offered = {tool["function"]["name"]: tool["function"]["parameters"]["required"] for tool in case["tools"]}
    if not reply["calls"]:
        # A distinctive tool name in the text means a call that was not recognised as one.
        return "call left in the text" if any("_" in name and name in reply["content"] for name in offered) else "no call"
    for call in reply["calls"]:
        try:
            given = call["function"]["arguments"]
            given = json.loads(given) if isinstance(given, str) else given
            if not isinstance(given, dict) or any(name not in given for name in offered[call["function"]["name"]]):
                return "unusable call"
        except (LookupError, TypeError, ValueError):
            return "unusable call"
    return "call"


def check_tools(before: Mapping[str, Any], after: Mapping[str, Any], requests: Mapping[str, Any]) -> Dict[str, Any]:
    cases = requests["tools"]
    old, new = ({case["name"]: tool_outcome(case, step["tools"][case["name"]]) for case in cases} for step in (before, after))
    figures = {"in_use": old, "candidate": new}
    if not any(value == "call" for value in old.values()):
        return _verdict("unproven", "the build in use makes no usable tool call with this model", **figures)
    worse = [case for case in cases if old[case["name"]] == "call" and new[case["name"]] != "call"]
    # Answering in words instead can be a close decision by the model. A broken call, or none when one was required, cannot.
    if any(new[case["name"]] != "no call" or case.get("tool_choice") == "required" for case in worse):
        return _verdict("fail", "it breaks tool calls that work in the build in use", **figures)
    if worse:
        return _verdict("unproven", "it answers in words where the build in use calls a tool", **figures)
    return _verdict("pass", **figures)


def _thinks(reply: Mapping[str, Any]) -> str:
    """How thinking came back: "mixed in" with the answer, "separate" from it, or "none"."""
    if any(marker in reply["content"].lower() for marker in perf.THINKING_MARKERS):
        return "mixed in"
    return "separate" if reply["reasoning"].strip() else "none"


def check_thinking(before: Mapping[str, Any], after: Mapping[str, Any]) -> Dict[str, Any]:
    switches = [step["server"]["thinking_switch"] for step in (before, after)]
    on = {name: [_thinks(step["thinking"][name]) if not step["thinking"][name]["error"] else "error" for step in (before, after)] for name in before["thinking"]}
    complete = [all(step["thinking"][name].get("finish") == "stop" and step["thinking"][name]["content"].strip() for step in (before, after))
                for name in on if on[name] == ["separate", "separate"]]
    off = [(old, after["answers"][name]) for name, old in before["answers"].items() if not old["error"] and not after["answers"].get(name, {"error": 1})["error"]]
    shown = [[_thinks(reply) != "none" for reply in both] for both in off]
    # The same tokens split differently between thinking and answer: only the server's reading of them changed.
    leaked = sum(old["ids"] == new["ids"] and bool(old["ids"]) and _thinks(new) == "mixed in" and _thinks(old) != "mixed in" for old, new in off)
    figures = {"switch": switches, "on": on, "off_replies": len(off), "off_with_thinking": [sum(column) for column in zip(*shown)] if shown else None, "newly_leaked": leaked}
    if switches[0] is True and switches[1] is False:
        return _verdict("fail", "switching thinking on or off no longer changes the prompt", **figures)
    if any(old != "error" and new == "error" for old, new in on.values()):
        return _verdict("fail", "it fails on a question with thinking on", **figures)
    if any(old == "separate" and new != "separate" for old, new in on.values()) or leaked:
        return _verdict("fail", "it no longer keeps thinking apart from the answer", **figures)
    if shown:
        more, fewer = sum(new and not old for old, new in shown), sum(old and not new for old, new in shown)
        if paired.score_interval(more, fewer, len(shown))[0] > 0:
            return _verdict("fail", "it thinks more often although thinking is off", **figures)
    if None in switches or not shown:
        return _verdict("unproven", "the server does not show whether thinking can be switched", **figures)
    if not any(complete):
        return _verdict("unproven", "no question was thought about and then answered by both builds", **figures)
    return _verdict("pass", **figures)


def _near_tie(one: Mapping[str, Any], other: Mapping[str, Any], at: int) -> bool:
    """Both builds nearly chose the other's token. False where that is unknown."""
    if at >= min(len(one["ids"]), len(other["ids"])):
        return False
    rated = [(a["others"][at].get(str(b["ids"][at])), a["logprobs"][at]) for a, b in ((one, other), (other, one))]
    return all(theirs is not None and theirs >= own + math.log(RULES["near_tie"]) for theirs, own in rated)


def compare_answers(before: Mapping[str, Any], after: Mapping[str, Any]) -> Dict[str, Any]:
    """Where two sets of answers part ways, and how far the probabilities of the tokens before that moved."""
    same, near, apart, returned, unreadable, tokens, moved = 0, 0, [], [], [], 0, []
    for name, one in before.items():
        two = after.get(name) or {"error": "missing"}
        if one["error"] or two["error"] or not one["ids"] or not two["ids"]:
            unreadable.append(name)
            continue
        at = next((n for n, (a, b) in enumerate(zip(one["ids"], two["ids"])) if a != b), min(len(one["ids"]), len(two["ids"])))
        moved += [abs(a - b) for a, b in zip(one["logprobs"][:at], two["logprobs"][:at])]
        tokens += at
        if one["ids"] == two["ids"]:
            same += 1
            if any(one[key] != two[key] for key in ("content", "reasoning", "finish")):
                returned.append(name)
        elif _near_tie(one, two, at):
            near += 1
        else:
            apart.append(name)
    return {"questions": len(before), "same": same, "parted_at_a_near_tie": near, "parted_clearly": apart, "same_tokens_returned_differently": returned,
            "unreadable": unreadable, "shared_tokens": tokens, "mean_drift": math.fsum(moved) / tokens if tokens else None, "largest_drift": max(moved, default=None)}


def is_noise(found: Mapping[str, Any]) -> bool:
    return not (found["parted_clearly"] or found["same_tokens_returned_differently"] or found["unreadable"]) \
        and found["mean_drift"] is not None and found["mean_drift"] <= RULES["mean_drift"]


def check_answers(before: Mapping[str, Any], after: Mapping[str, Any], again: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    old, new = before["answers"], after["answers"]
    difference = compare_answers(old, new)
    figures: Dict[str, Any] = {"candidate_against_in_use": difference}
    failed = [name for name in old if not old[name]["error"] and (new.get(name) or {"error": 1})["error"]]
    if failed:
        return _verdict("fail", "it fails on %d of %d questions that the build in use answers" % (len(failed), len(old)), **figures)
    empty = sum(bool(reply["error"]) or not (reply["content"] + reply["reasoning"]).strip() for reply in old.values())
    if not old or empty > 0.1 * len(old):
        return _verdict("unproven", "the build in use leaves %d of %d questions without an answer" % (empty, len(old)), **figures)
    if not again:
        return _verdict("not_run", "the build in use was not repeated", **figures)
    if again["state"] != "finished":
        return _verdict("unproven", "the build in use failed when it was repeated", **figures)
    figures["in_use_against_itself"] = floor = compare_answers(old, again["answers"])
    if not difference["shared_tokens"] and len(difference["unreadable"]) == len(old):
        return _verdict("unproven", "the server returns no token probabilities", **figures)
    if not is_noise(floor):
        return _verdict("graded", "the build in use does not repeat its own answers closely enough to compare", **figures)
    if not is_noise(difference):
        return _verdict("graded", "its answers differ by more than rounding explains", **figures)
    return _verdict("pass", **figures)


# Speed ------------------------------------------------------------------------------

def pair_slowdown(in_use: Mapping[str, Any], candidate: Mapping[str, Any]) -> Dict[str, Any]:
    """The new build's time over the old one's, as the middle value over the same questions. Above 1 is slower."""
    ratios: Dict[str, List[float]] = {"per_token": [], "first_token": []}
    rows = [report["levels"][0]["requests"] for report in (in_use, candidate)]
    for both in zip(*rows):
        if any(row["outcome"] != "answered" or not row.get("first_token_ms") or not row.get("total_ms") or (row.get("tokens") or 0) < 16 for row in both) \
                or both[0]["prompt_tokens"] != both[1]["prompt_tokens"]:
            continue
        paces = [(row["total_ms"] - row["first_token_ms"]) / (row["tokens"] - 1) for row in both]
        if min(paces) > 0:
            ratios["per_token"].append(paces[1] / paces[0])
            ratios["first_token"].append(both[1]["first_token_ms"] / both[0]["first_token_ms"])
    used = len(ratios["per_token"])
    if len(rows[0]) != len(rows[1]) or used < 0.8 * len(rows[0]) or not used:
        return {"problem": "only %d of %d questions could be timed on both builds" % (used, len(rows[0]))}
    return {"problem": None, "questions": used, **{name: median(values) for name, values in ratios.items()}}


def chance_above(threshold: float, pairs: int, shift: float) -> float:
    """Probability that Student's t with a true shift exceeds the threshold. Exact up to the sum over the spread."""
    freedom, steps = pairs - 1, 400
    width, total, weight = (1 + 10 / math.sqrt(2 * freedom)) / steps, 0.0, 0.0
    for n in range(1, steps):
        spread = n * width
        density = math.exp((freedom - 1) * math.log(spread) - freedom * (spread * spread - 1) / 2)
        total, weight = total + density * NormalDist().cdf(shift - threshold * spread), weight + density
    return total / weight


def rejected_from(spread: float, pairs: int) -> float:
    """The smallest real slowdown that this many pairs would reject 4 times out of 5, if pairs differ by this much."""
    if not spread:
        return 1 + RULES["speed_tolerance"]
    low, high = 0.0, 10.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if chance_above(_T95[pairs - 2], pairs, middle * math.sqrt(pairs)) < 0.8 else (low, middle)
    return (1 + RULES["speed_tolerance"]) * math.exp(high * spread)


def check_speed(pairs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not pairs:
        return _verdict("not_run", "speed was not measured")
    problem = next((pair["problem"] for pair in pairs if pair["problem"]), None)
    if problem:
        return _verdict("unproven", problem)
    if len(pairs) != RULES["speed_pairs"]:
        return _verdict("unproven", "only %d of %d pairs were measured" % (len(pairs), RULES["speed_pairs"]))
    figures: Dict[str, Any] = {"pairs": len(pairs), "tries_thrown_away": sum(pair["tries"] - 1 for pair in pairs)}
    limit = 1 + RULES["speed_tolerance"]
    for name in ("per_token", "first_token"):
        logs = [math.log(pair[name]) for pair in pairs]
        reach = _T95[len(logs) - 2] * stdev(logs) / math.sqrt(len(logs))
        figures[name] = {"slowdown": math.exp(mean(logs)), "interval_90": [math.exp(mean(logs) - reach), math.exp(mean(logs) + reach)],
                         "each_pair": [pair[name] for pair in pairs], "spread": stdev(logs), "would_reject_from": rejected_from(stdev(logs), len(logs))}
    words = {"per_token": "writing", "first_token": "the first token"}
    slower = [words[name] for name in words if figures[name]["interval_90"][0] > limit]
    unsure = [words[name] for name in words if figures[name]["interval_90"][1] >= limit]
    if slower:
        return _verdict("fail", "it is more than %d%% slower at %s" % (100 * RULES["speed_tolerance"], " and ".join(slower)), **figures)
    if unsure:
        return _verdict("unproven", "a slowdown of %d%% or more at %s is not ruled out" % (100 * RULES["speed_tolerance"], " and ".join(unsure)), **figures)
    return _verdict("pass", **figures)


# Graded panel --------------------------------------------------------------------------

def compare_graded(folders: Mapping[str, Path], builds: Mapping[str, Mapping[str, str]]) -> Dict[str, Any]:
    """The lane's own paired comparison, for two runs that differ in the build and in nothing else."""
    reports = []
    for role in ("in_use", "candidate"):
        report = copy.deepcopy(graded_runs.load(folders[role]))
        server = report["identity"]["server"]
        if [server.pop("binary_sha256"), server.pop("beside_binary_sha256")] != [builds[role]["binary_sha256"], builds[role]["libraries_sha256"]]:
            raise lane.HarnessError("a graded run was made with another build")
        # What the build itself decides. With the same model file these are the difference under test.
        report["reported_server"].update(build=None, chat_template_sha256=None)
        reports.append(report)
    found = graded_runs.compare(reports[0], reports[1], RULES["graded_margin"])
    if not found["same_model_file"]:
        raise lane.HarnessError("the graded runs used different model files")
    answer = next(iter(found["metrics"].values()))
    return {"panel": found["panel_id"], "margin": found["margin"], "weak_spots": found["weak_spots"], "replies_that_differ": found["replies_that_differ"],
            **{key: answer[key] for key in ("items", "passed", "gains", "losses", "interval", "verdict", "change_detected", "items_to_clear")}}


def settle(check: Dict[str, Any], graded: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Answers or prompts changed. That can be a fix or a fault, so only graded questions decide."""
    if check["status"] != "graded":
        return check
    if not graded:
        return {**check, "status": "unproven", "why": check["why"] + ", and the graded panel has not been run (--graded)"}
    if graded.get("problem"):
        return {**check, "status": "unproven", "why": "%s, and the graded panel did not finish: %s" % (check["why"], graded["problem"])}
    if graded["verdict"] == "damage_beyond_margin":
        return {**check, "status": "fail", "why": "%s, and it gets fewer graded questions right" % check["why"]}
    low = wilson_score_interval(int(graded["passed"]["reference"]), graded["items"], 0.95)[0]
    if low <= RULES["graded_floor"]:
        return {**check, "status": "unproven", "why": "%s, and this model answers too few graded questions to show a loss" % check["why"]}
    if graded["verdict"] != "no_damage_beyond_margin" or graded["change_detected"] == "loss":
        return {**check, "status": "unproven", "why": "%s, and the graded panel does not rule out a loss (%s)" % (check["why"], graded["verdict"])}
    return {**check, "status": "pass", "why": "%s, but the graded panel shows no loss" % check["why"]}


def judge(steps: Mapping[str, Any], platform: str, requests: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Every check, in order. Whatever could not be looked at is "not_run", never a pass."""
    before, after = steps.get("in_use"), steps.get("candidate")
    checks = {name: _verdict("not_run", "an earlier check ended the run") for name in CHECKS}
    if not before or not after:
        return checks
    if before["state"] != "finished":
        opens = "opens" if after["state"] == "finished" else "cannot open"
        checks["load"] = _verdict("unproven", "the build in use cannot run this model (%s), so there is nothing to compare with; the new build %s it" % (before["why"], opens))
        return checks
    if after["state"] != "finished":
        checks["load"] = _verdict("fail", "%s, %d times" % (after["why"], after["tries"]))
        return checks
    shy = [which for which, step in (("the build in use", before), ("the new build", after)) if not all(step["server"][key] for key in ("build", "chat_template_sha256", "served_model_sha256"))]
    checks["load"] = _verdict("unproven", "%s does not identify itself" % shy[0]) if shy else \
        _verdict("unproven", "it worked only on the second try: %s" % after["earlier_failures"][0]) if after["earlier_failures"] else _verdict("pass", tries=[before["tries"], after["tries"]])
    graded = steps.get("graded")
    checks.update(device=check_device(before, after, platform), settings=check_settings(before, after), memory=check_memory(before, after, platform),
                  template=settle(check_template(before, after, requests), graded), tools=check_tools(before, after, requests), thinking=check_thinking(before, after),
                  answers=settle(check_answers(before, after, steps.get("in_use_again")), graded), speed=check_speed(steps.get("pairs") or []))
    return checks


def outcome(checks: Mapping[str, Mapping[str, Any]]) -> str:
    statuses = [(checks.get(name) or {}).get("status") for name in CHECKS]
    return "rejected" if "fail" in statuses else "qualified" if all(status == "pass" for status in statuses) else "not_proven"


# Run ------------------------------------------------------------------------------------

def _free(folder: Path) -> Path:
    """The next unused try-N. Earlier tries stay for inspection."""
    return folder / ("try-%d" % (1 + sum(1 for _ in folder.glob("try-*"))))


def _hold(role: str, request: Mapping[str, Any], private: Path, asked: Mapping[str, Any], requests: Optional[Mapping[str, Any]], cache: Path,
          say: Callable[[str], None]) -> Dict[str, Any]:
    """A session, tried again if the server fails, because one crash on a busy machine proves nothing."""
    failures: List[str] = []
    while True:
        _calm(say)
        lane.check_files(request)
        with _host_trouble():
            found = session(request, _free(private / "sessions" / role), asked, requests, cache)
        if found["state"] == "finished" or len(failures) + 1 == RULES["load_tries"]:
            return {**found, "tries": len(failures) + 1, "earlier_failures": failures}
        problem = lane.readiness_problem(lane.machine_sample(), False)
        if problem:
            raise Stopped("a server failed while %s" % problem)
        failures.append(found["why"])
        say("%s: %s; trying once more" % (role, found["why"]))


def _measure_pair(number: int, requests: Mapping[str, Mapping[str, Any]], private: Path, cache: Path, say: Callable[[str], None]) -> Dict[str, Any]:
    """Both builds one after the other, the new one first in every second pair. A pair is measured whole or not at all."""
    folder, order = private / "speed" / ("pair-%d" % number), ("in_use", "candidate") if number % 2 else ("candidate", "in_use")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    problem = None
    for _ in range(RULES["load_tries"]):
        attempt, reports = _free(folder), {}
        attempt.mkdir(mode=0o700)
        for role in order:
            _calm(say)
            say("speed, pair %d of %d, %s" % (number, RULES["speed_pairs"], role))
            wanted = {"request_version": perf.REQUEST_VERSION, "workload": "short-chat-30-v1", **requests[role],
                      "load": {"concurrency": [1], "requests_per_level": RULES["speed_requests"]}, "reply": {"max_tokens": RULES["speed_tokens"], "thinking": False},
                      "limits": {"wall_seconds": 3600, "request_timeout_seconds": 300}}
            try:
                with _host_trouble():
                    report = perf.run(wanted, attempt / role, cache)
            except lane.HarnessError as error:
                problem = "%s could not be timed: %s" % (role, error)
                break
            if report["stopped_by"] in _HOST_REASONS:
                raise Stopped(report["stopped_by"])
            if any((level["peak_pressure_level"] or 1) > 1 for level in report["levels"]):
                raise Stopped("memory pressure rose while speed was measured")
            if report["state"] != "complete":
                problem = "%s could not be timed: %s" % (role, report["stopped_by"])
                break
            reports[role] = report
        else:
            found = pair_slowdown(reports["in_use"], reports["candidate"])
            problem = found["problem"]
            if not problem:
                return {**found, "order": list(order), "tries": sum(1 for _ in folder.glob("try-*"))}
    return {"problem": problem, "order": list(order), "tries": sum(1 for _ in folder.glob("try-*"))}


def _grade(requests: Mapping[str, Mapping[str, Any]], builds: Mapping[str, Mapping[str, str]], private: Path, cache: Path, say: Callable[[str], None]) -> Dict[str, Any]:
    """The same public questions to both builds, graded and regraded by the pinned harness."""
    folders = {role: private / "graded" / role for role in requests}
    items = len(lane.load_panel(RULES["graded_panel"])["item_ids"])
    for role, folder in folders.items():
        if (folder / "rescore.json").is_file():
            continue
        done = (folder / "report.json").is_file() and lane._load(folder / "report.json")["state"] == "complete"
        if not done:
            _calm(say)
            say("graded panel, %s" % role)
            payload = {"request_version": lane.REQUEST_VERSION, "panel": RULES["graded_panel"], "protocol": "paired_v1", **requests[role],
                       "limits": {"output_tokens_per_item": RULES["graded_tokens"], "total_output_tokens": items * RULES["graded_tokens"], "wall_seconds": 24 * 3600, "request_timeout_seconds": 1800}}
            try:
                with _host_trouble():
                    report = lane.run(payload, folder, cache, resume=(folder / "run.json").is_file(), say=say)
            except lane.HarnessError as error:
                return {"problem": "%s: %s" % (role, error)}
            if report["state"] != "complete":
                stopped = report["attempts"][-1]["outcome"]
                if stopped in _HOST_REASONS:
                    raise Stopped(stopped)
                return {"problem": "%s: %s" % (role, stopped)}
        lane.rescore(folder, cache)
    try:
        return {"problem": None, **compare_graded(folders, builds)}
    except lane.HarnessError as error:
        return {"problem": str(error)}


def _pinned(build: Optional[str]) -> Optional[bool]:
    """Is this the release that Runner installs by default? None if that cannot be told."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        release = lane._load(runner_root() / "runtime" / "llama_cpp_native_releases.json")["binary_release"]
        return bool(build) and build.split("-")[0].lstrip("b") == release.lstrip("b")
    return None


def qualify(sentinel: Mapping[str, Any], model: Path, binaries: Mapping[str, Path], platform: str, output: Path, cache: Path, *, graded: bool = False,
            resume: bool = False, say: Callable[[str], None] = lambda line: None) -> Dict[str, Any]:
    """One family on one platform. Finished steps are on disk, so a stopped run goes on where it was."""
    data = load_data()
    if not model.is_file() or model.stat().st_size != sentinel["size_bytes"] or lane._sha256_file(model) != sentinel["sha256"]:
        raise lane.HarnessError("the model file for %s is missing or is not the pinned %s" % (sentinel["family"], sentinel["file"]))
    builds = {role: build_files(path, role.replace("_", " ")) for role, path in binaries.items()}
    if builds["in_use"] == builds["candidate"]:
        raise lane.HarnessError("both paths hold the same build")
    identity = {"platform": platform, "family": sentinel["family"], "model": {key: sentinel[key] for key in ("architecture", "repository", "revision", "file", "sha256", "size_bytes")},
                "in_use": builds["in_use"], "candidate": builds["candidate"], "rules": RULES, "requests_sha256": lane._digest(data["requests"]),
                "machine": {"system": host.system(), "arch": host.machine()},
                "runner": {"version": __version__, "gate_sha256": lane._digest([lane._sha256_file(Path(module)) for module in (__file__, perf.__file__, lane.__file__)])}}
    folder, private = output / ("%s-%s" % (platform, sentinel["family"])), output / ("%s-%s" % (platform, sentinel["family"])) / "private"
    if (folder / "identity.json").is_file():
        if not resume:
            raise lane.HarnessError("this folder already holds a run of %s; pass --resume to continue it, or choose a new folder" % sentinel["family"])
        if lane._load(folder / "identity.json") != json.loads(json.dumps(identity)):
            raise lane.HarnessError("the earlier run had other files, rules or Runner code; start a new folder")
    asked = questions(cache)
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json_atomic(str(folder / "identity.json"), identity)
    requests = {role: server_request(sentinel, model, binaries[role], builds[role], platform) for role in binaries}
    steps: Dict[str, Any] = {}

    def step(name: str, make: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        path = private / (name + ".json")
        if not path.is_file():
            write_json_atomic(str(path), make())
        return lane._load(path)

    def verdicts() -> Dict[str, Dict[str, Any]]:
        return judge(steps, platform, data["requests"])

    for role in ("in_use", "candidate"):
        say("%s: %s" % (sentinel["family"], role))
        steps[role] = step(role, lambda role=role: _hold(role, requests[role], private, asked, data["requests"], cache, say))
    checks = verdicts()
    comparable = outcome(checks) != "rejected" and all(checks[name]["status"] == "pass" for name in ("load", "device", "settings"))
    if comparable:
        say("%s: in_use again, for the noise floor" % sentinel["family"])
        steps["in_use_again"] = step("in_use_again", lambda: _hold("in_use_again", requests["in_use"], private, asked, None, cache, say))
        steps["pairs"] = []
        while outcome(verdicts()) != "rejected" and len(steps["pairs"]) < RULES["speed_pairs"] and not any(pair["problem"] for pair in steps["pairs"]):
            number = len(steps["pairs"]) + 1
            steps["pairs"].append(step("pair-%d" % number, lambda: _measure_pair(number, requests, private, cache, say)))
        needs = [check["why"] for check in (check_template(steps["in_use"], steps["candidate"], data["requests"]),
                                           check_answers(steps["in_use"], steps["candidate"], steps["in_use_again"])) if check["status"] == "graded"]
        if needs and graded and outcome(verdicts()) != "rejected":
            steps["graded"] = step("graded", lambda: _grade(requests, builds, private, cache, say))
    if {role: build_files(path, role) for role, path in binaries.items()} != builds:
        raise lane.HarnessError("a build's files changed during the run; nothing was recorded")
    checks = verdicts()
    named = {role: (steps[role].get("server") or {}).get("build") for role in ("in_use", "candidate")}
    record = {"record_version": RECORD_VERSION, "experimental": True, "publishable": False, "outcome": outcome(checks),
              "why": ["%s: %s" % (name, checks[name]["why"]) for name in CHECKS if checks[name]["status"] != "pass"],
              "valid_for": "exactly these two builds, this model file and this platform", "identity": identity, "identity_sha256": lane._digest(identity),
              "reported_builds": named, "in_use_is_the_pinned_release": _pinned(named["in_use"]), "checks": checks, "graded": steps.get("graded"), "not_covered": data["not_covered"],
              "memory_pressure_watched": lane.machine_sample()["pressure_level"] is not None, "finished_unix": int(time.time())}
    write_json_atomic(str(folder / "record.json"), record)
    return record


# Records --------------------------------------------------------------------------------

def readable(record: Any) -> bool:
    """Is this a record whose outcome still follows from its own checks, under today's rules and requests?"""
    with contextlib.suppress(LookupError, TypeError, AttributeError):
        return record["record_version"] == RECORD_VERSION and record["identity_sha256"] == lane._digest(record["identity"]) \
            and record["identity"]["rules"] == RULES and record["identity"]["requests_sha256"] == lane._digest(load_data()["requests"]) \
            and record["outcome"] == outcome(record["checks"])
    return False


def standing(records: Sequence[Mapping[str, Any]], candidate: Mapping[str, str], in_use: Mapping[str, str], platform: str) -> Dict[str, Dict[str, Any]]:
    """What these records say about exactly this build, per sentinel family. Silence is "not_proven"."""
    found = {}
    for sentinel in load_data()["sentinels"]:
        mine = [record for record in records if readable(record) and record["identity"]["candidate"] == candidate and record["identity"]["in_use"] == in_use
                and record["identity"]["platform"] == platform and record["identity"]["family"] == sentinel["family"] and record["identity"]["model"]["sha256"] == sentinel["sha256"]]
        outcomes = {record["outcome"] for record in mine} - {"not_proven"}
        if len(outcomes) == 1:
            result, why = outcomes.pop(), []
        else:
            result, why = "not_proven", ["the records disagree"] if outcomes else [] if mine else ["no valid record"]
        found[sentinel["family"]] = {"outcome": result, "records": len(mine), "not_proven_records": sum(record["outcome"] == "not_proven" for record in mine), "why": why or [line for record in mine if record["outcome"] == result for line in record["why"]]}
    return found


# Command line ---------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="qualification_action", required=True)
    run = actions.add_parser("run", help="Compare a new build with the one in use, one model family after the other.")
    show = actions.add_parser("show", help="What saved records say about a build. Starts nothing.")
    for action in (run, show):
        action.add_argument("--candidate", required=True, help="llama-server of the new build, with its libraries beside it.")
        action.add_argument("--in-use", help="llama-server of the build in use. Default: the managed runtime that is selected.")
        action.add_argument("--platform", required=True, choices=sorted(PLATFORMS))
    run.add_argument("--model", action="append", required=True, metavar="FAMILY=FILE", help="A sentinel family and its pinned GGUF file. Repeat for more families.")
    run.add_argument("--output", required=True, help="A folder for the records. Each family gets its own folder inside.")
    run.add_argument("--graded", action="store_true", help="If answers or prompts changed, also run a graded panel on both builds. This can take hours.")
    run.add_argument("--resume", action="store_true", help="Continue a stopped run with the same files.")
    show.add_argument("--records", required=True, help="A folder that holds records, at any depth.")


def _in_use(given: Optional[str]) -> Path:
    if given:
        return Path(given)
    from infergrade.runtimes import managed_llama_cpp_binary_path
    selected = managed_llama_cpp_binary_path("server")
    if not selected:
        raise lane.HarnessError("no managed runtime is selected; name the build in use with --in-use")
    return Path(selected)


def _chosen(models: Sequence[str]) -> List[Tuple[Dict[str, Any], Path]]:
    known = {sentinel["family"]: sentinel for sentinel in load_data()["sentinels"]}
    pairs = [entry.partition("=") for entry in models]
    if any(family not in known or not path for family, _, path in pairs) or len({family for family, _, _ in pairs}) != len(pairs):
        raise lane.HarnessError("--model takes FAMILY=FILE, once per family, for: %s" % ", ".join(known))
    return [(known[family], Path(path)) for family, _, path in pairs]


def command(args: argparse.Namespace) -> int:
    say = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731 - progress only; results go to stdout
    try:
        binaries = {"in_use": _in_use(args.in_use), "candidate": Path(args.candidate)}
        if args.qualification_action == "show":
            records = []
            for path in sorted(Path(args.records).rglob("record.json")):
                with contextlib.suppress(OSError, ValueError):
                    records.append(lane._load(path))
            files = {role: build_files(path, role.replace("_", " ")) for role, path in binaries.items()}
            print(json.dumps(standing(records, files["candidate"], files["in_use"], args.platform), indent=2))
            return 0
        if os.name != "posix":
            raise lane.HarnessError("this experimental command supports macOS and Linux only")
        results, codes = {}, [0]
        for sentinel, model in _chosen(args.model):
            try:
                record = qualify(sentinel, model, binaries, args.platform, Path(args.output).resolve(), lane.default_cache(), graded=args.graded, resume=args.resume, say=say)
                results[sentinel["family"]] = {"outcome": record["outcome"], "why": record["why"], "in_use_is_the_pinned_release": record["in_use_is_the_pinned_release"]}
                codes.append(EXIT_CODES[record["outcome"]])
            except (lane.HarnessError, OSError) as error:  # such as a missing file; the other families can still run
                results[sentinel["family"]] = {"outcome": "not_proven", "why": ["not tested: %s" % error]}
                codes.append(2)
            say("%s: %s" % (sentinel["family"], results[sentinel["family"]]["outcome"]))
    except (Stopped, KeyboardInterrupt) as error:
        print("stopped: %s. Nothing is proven yet; the same command with --resume continues." % (error or "interrupted"), file=sys.stderr)
        return 3
    except (RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    print(json.dumps(results, indent=2))
    say("Nothing was installed, selected or offered. Promotion is a separate, reviewed step.")
    return next((code for code in (2, 4, 5) if code in codes), 0)
