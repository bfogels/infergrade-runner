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

RECORD_VERSION = "infergrade.engine_qualification_record.experimental_v4"
# Fixed before any build is tried, and part of every record. docs/engine_qualification.md gives the reasons.
RULES: Dict[str, Any] = {
    "context_tokens": 8192, "load_tries": 2,
    "short_questions": 30, "long_questions": 4, "answer_tokens": 256, "alternatives": 10,
    "near_tie": 0.5,        # where two answers part, each build gives the other's token at least this share of its own choice's probability
    "mean_drift": 0.01,     # nats, over the tokens both builds wrote alike, for every question by itself
    "compared_share": 0.5,  # of the old build's tokens, for short and for long questions. After two answers part, nothing can be compared
    "tool_tokens": 512, "thinking_tokens": 2048,
    "thinking_compared": 256,  # first tokens of a thinking reply. Deep in a long thought, a harmless rounding change leads elsewhere
    "memory_growth": 0.05, "moved_to_cpu": 0.05, "cpu_growth_mib": 16,
    "speed_looks": [[6, 2.571], [12, 2.201]],  # pairs, and the two-sided 95% point of Student's t for them. Two looks share the 5% risk
    "speed_tolerance": 0.05, "timed_share": 0.75, "reuse_lost": 0.05, "follow_up_slowdown": 1.5,
    "guard_slowdown": 1.10,  # summed times and writing after a long prompt: coarse checks beside the 5% rule
    "speed_short": {"requests": 15, "tokens": 128}, "speed_long": {"requests": 6, "tokens": 32},
    "graded_panel": "mmlu-pro-compare-350-v1", "graded_margin": 0.05, "graded_tokens": 4096,
    "graded_comparison": graded_runs.COMPARE_VERSION,
    "graded_floor": 0.2,    # guessing gets about 0.1, and a build that can only guess has nothing left to lose
}
NOTE = "The limits for what counts as noise are reasoned, not calibrated on real builds."
CHECKS = ("load", "device", "settings", "memory", "template", "tools", "thinking", "answers", "speed")
# How llama.cpp names this platform's own memory. CUDA_Host is ordinary memory, so it is not a GPU.
HOST = re.compile(r"(?i)(cpu|amx|blas|\w+_host)")
PLATFORMS = {"metal": re.compile(r"(?i)(mtl|metal)"), "cuda": re.compile(r"(?i)cuda\d"), "cpu": HOST}
EXIT_CODES = {"qualified": 0, "rejected": 4, "not_proven": 5, "baseline_steady": 0, "baseline_not_steady": 5}
LOAD_SECONDS, REQUEST_SECONDS, SETTLE_SECONDS = 600, 900, 120
GUARDS = {"follow_up": "follow-up questions", "summed_writing": "all short questions together, writing", "summed_first_token": "all short questions together, first tokens",
          "long_writing": "writing after a long prompt"}
MEASURES = {"per_token": "writing", "first_token": "the first token", "reading": "reading long prompts"}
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
        lane.verify_prepared(homes[name], spec, (panel["benchmark"],) if name == panel["harness"] else None)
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
                "ids": [token["id"] for token in tokens], "texts": [token.get("token") for token in tokens], "logprobs": [float(token["logprob"]) for token in tokens],
                "others": [{str(other["id"]): float(other["logprob"]) for other in token["top_logprobs"]} for token in tokens]}
    except (LookupError, TypeError, ValueError, AttributeError):
        return {"error": "an unexpected answer"}


def _prompt(body: Any, error: Optional[str]) -> Dict[str, Any]:
    prompt = body.get("prompt") if isinstance(body, dict) else None
    return {"error": error or (None if isinstance(prompt, str) else "an unexpected answer"), "prompt": prompt}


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
        # Device, name and, where there is one, its address, so that two equal cards are told apart. Records keep the names only.
        gpus = sorted(set(re.findall(r"using device (\S+ \([^)\n]{1,80}\) \([^)\n]{1,80}\))", text)))
        found: Dict[str, Any] = {"state": "finished", "server": seen, "setting_problem": lane.setting_problem(request, seen), "memory": memory_by_kind(text),
                                 "gpu": gpus, "failed_first": {}, "template": {}, "tools": {}, "thinking": {}, "answers": {}}
        sent = []

        def ask(kind: str, name: str, path: str, body: Any, read: Callable[[Any, Optional[str]], Dict[str, Any]]) -> Dict[str, Any]:
            """Tried twice, so that one dropped request does not reject a build. It is remembered, so that it cannot pass unseen either."""
            reply = read(*_ask(root + path, body, process, stop))
            if reply["error"]:
                found["failed_first"].setdefault(kind, []).append(name)
                reply = read(*_ask(root + path, body, process, stop))
            found[kind][name] = reply
            return reply

        def chat(kind: str, name: str, messages: Any, tokens: int, thinking: bool, **more: Any) -> None:
            reply = ask(kind, name, "/v1/chat/completions", {"model": request["model"]["label"], "messages": messages,
                                                            **perf.request_body({"reply": {"max_tokens": tokens, "thinking": thinking}}), **more}, _reply)
            if not reply["error"]:
                sent.append({"model_reply": True, "output_tokens": reply["tokens"]})

        listed = {"logprobs": True, "top_logprobs": RULES["alternatives"]}
        try:
            for case in requests["conversations"] if requests else ():
                for on in (False, True):
                    ask("template", "%s, thinking %s" % (case["name"], "on" if on else "off"), "/apply-template",
                        {"messages": case["messages"], **({"tools": case["tools"]} if "tools" in case else {}), "chat_template_kwargs": {"enable_thinking": on}}, _prompt)
            for case in requests["tools"] if requests else ():
                chat("tools", case["name"], case["messages"], RULES["tool_tokens"], False, **{key: case[key] for key in ("tools", "tool_choice") if key in case})
            for case in requests["thinking"] if requests else ():
                chat("thinking", case["name"], case["messages"], RULES["thinking_tokens"], True, **listed)
            for name, messages in asked.items():
                chat("answers", name, messages, RULES["answer_tokens"], False, **listed)
        except _Died:
            return {"state": "died", "why": "it stopped while answering"}
        found["sampler_problem"] = lane.evidence_problem({"protocol": "paired_v1"}, lane._server_evidence(log), sent) if sent else "it answered nothing"
        return found


# Judging. Only these rules decide, and each is a plain function of what was seen ---------

def _verdict(status: str, why: Optional[str] = None, **figures: Any) -> Dict[str, Any]:
    return {"status": status, "why": why, **figures}


def _split(step: Mapping[str, Any], kind: str, platform: str) -> Tuple[float, float]:
    """(MiB on this platform's device, MiB elsewhere) of one kind of buffer."""
    sizes = step["memory"].get(kind) or {}
    device = sum(size for name, size in sizes.items() if PLATFORMS[platform].match(name))
    return device, sum(sizes.values()) - device


def check_device(before: Mapping[str, Any], after: Mapping[str, Any], platform: str) -> Dict[str, Any]:
    weights = [_split(step, "model", platform) for step in (before, after)]
    layers = [[step["server"]["gpu_layers_offloaded"], step["server"]["gpu_layers_total"]] for step in (before, after)]
    figures = {"share_of_weights": [on / (on + off) if on + off else None for on, off in weights], "layers": layers,
               "gpu": [[re.sub(r"^\S+ \(([^)]*)\).*", r"\1", name) for name in step["gpu"]] for step in (before, after)]}
    if None in figures["share_of_weights"]:
        return _verdict("unproven", "the server does not say where the model's weights are", **figures)
    names = [sorted({name for sizes in step["memory"].values() for name in sizes if not HOST.match(name)}) for step in (before, after)]
    foreign = [name for both in names for name in both if platform == "cpu" or not PLATFORMS[platform].match(name)]
    if foreign:
        return _verdict("unproven", "a build uses %s, so this is not a %s result; use %s builds" % (foreign[0], platform, platform), **figures)
    if platform == "cpu":
        return _verdict("pass", **figures)
    short = [not on or done == 0 or (done is not None and done < total) for (on, _), (done, total) in zip(weights, layers)]
    if short[0]:
        return _verdict("unproven", "the build in use does not run fully on %s here, so there is nothing to compare with" % platform, **figures)
    if short[1]:
        return _verdict("fail", "it runs the model on the CPU, at least in part", **figures)
    unseen = []
    for kind in before["memory"]:  # weights, cache, compute and whatever else the build in use reports
        (old, old_rest), (new, new_rest) = (_split(step, kind, platform) for step in (before, after))
        if old - new > RULES["moved_to_cpu"] * old and new_rest - old_rest >= (old - new) / 2:
            return _verdict("fail", "it keeps %s memory on the CPU that the build in use keeps on the GPU" % kind, **figures)
        if old and not new:
            unseen.append(kind)
    if unseen:
        return _verdict("unproven", "it does not say where its %s memory is" % unseen[0], **figures)
    for kind in sorted({*before["memory"], *after["memory"]}):
        old_rest, new_rest = (_split(step, kind, platform)[1] for step in (before, after))
        if new_rest - old_rest > max(RULES["cpu_growth_mib"], RULES["memory_growth"] * old_rest):
            return _verdict("unproven", "its %s memory on the CPU grew from %.0f to %.0f MiB" % (kind, old_rest, new_rest), **figures)
    if layers[0][0] is None or layers[1][0] is None:
        return _verdict("unproven", "the server does not say how many layers run on the GPU", **figures)
    if not before["gpu"] or before["gpu"] != after["gpu"]:
        return _verdict("unproven", "the builds did not run on the same GPU" if before["gpu"] and after["gpu"] else "the server does not name its GPU", **figures)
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
    unseen = sorted(kind for kind, sizes in before["memory"].items() if any(sizes.values()) and not any(after["memory"].get(kind, {}).values()))
    if unseen:  # a missing line is not zero memory
        return _verdict("unproven", "it does not report its %s memory, which the build in use does" % " and ".join(unseen), by_kind=[step["memory"] for step in (before, after)])
    new_kinds = sorted(kind for kind, sizes in after["memory"].items() if any(sizes.values()) and not any(before["memory"].get(kind, {}).values()))
    totals = [sum(size for sizes in step["memory"].values() for size in sizes.values()) for step in (before, after)]
    device = [sum(_split(step, kind, platform)[0] for kind in step["memory"]) for step in (before, after)]
    growth = max(new / old - 1 for old, new in (totals, device) if old)
    figures = {"total_mib": [round(size, 1) for size in totals], "on_device_mib": [round(size, 1) for size in device], "growth": round(growth, 4),
               "by_kind": [step["memory"] for step in (before, after)]}
    if growth > RULES["memory_growth"]:
        return _verdict("fail", "it reserves %.1f%% more memory for the same settings" % (100 * growth), **figures)
    if new_kinds:
        return _verdict("unproven", "it reports %s memory, which the build in use does not have" % " and ".join(new_kinds), **figures)
    return _verdict("pass", **figures)


def _plain(text: str) -> str:
    """Undo JSON escapes, so that two ways of writing the same text are equal."""
    return re.sub(r'\\u([0-9a-fA-F]{4})|\\(["/])', lambda found: chr(int(found[1], 16)) if found[1] else found[2], text)


def _parts(case: Mapping[str, Any]) -> List[str]:
    """Text that has to be in any rendering of this conversation: messages, earlier calls with their arguments, and tools with their parameters."""
    parts = [message["content"] for message in case["messages"] if message.get("content")]
    for call in (call["function"] for message in case["messages"] for call in message.get("tool_calls", [])):
        parts += [call["name"], *map(str, json.loads(call["arguments"]).values())]
    for tool in (tool["function"] for tool in case.get("tools", [])):
        parts += [tool["name"], tool["description"]]
        parts += [text for name, about in tool["parameters"]["properties"].items() for text in (name, about["description"])]
    return parts


PLAIN = "one_question, thinking off"  # the only prompt that the graded panel uses as well


def check_template(before: Mapping[str, Any], after: Mapping[str, Any], requests: Mapping[str, Any]) -> Dict[str, Any]:
    changed, lost, shown = [], [], 0
    for case in requests["conversations"]:
        for switch in ("off", "on"):
            name = "%s, thinking %s" % (case["name"], switch)
            old, new = before["template"][name], after["template"][name]
            if old["error"]:
                continue  # the template refuses this conversation, in both builds or only in the old one
            shown += 1
            if new["error"] or any(part in _plain(old["prompt"]) and part not in _plain(new["prompt"]) for part in _parts(case)):
                lost.append(name)
            elif new["prompt"] != old["prompt"]:
                changed.append(name)
    figures = {"conversations": shown, "changed": changed, "lost": lost}
    if lost:
        return _verdict("fail", "it fails to put part of a conversation into the prompt", **figures)
    if before["template"][PLAIN]["error"]:
        return _verdict("unproven", "the build in use cannot render a plain question", **figures)
    if set(changed) - {PLAIN}:
        return _verdict("unproven", "it writes prompts with history, tools or thinking differently, and no graded panel covers those", **figures)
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


def _called(reply: Mapping[str, Any]) -> List[Any]:
    """All that came back, with the arguments read, so that spacing inside them does not matter."""
    if reply["error"]:
        return [reply["error"]]
    calls = []
    for call in reply["calls"]:
        given = call["function"]["arguments"]
        with contextlib.suppress(ValueError, TypeError):
            given = json.loads(given)
        calls.append((call["function"]["name"], given))
    return [reply["content"].strip(), reply["reasoning"].strip(), reply["finish"], calls]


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
    if any(new[name] not in ("call", "no call") and new[name] != old[name] for name in old):
        return _verdict("unproven", "it makes a broken tool call where the build in use makes none", **figures)
    # Anything else that differs counts too, unless the build in use got it wrong and the new one gets it right.
    if any(_called(before["tools"][name]) != _called(after["tools"][name]) for name in old if old[name] in ("call", "no call") or new[name] != "call"):
        return _verdict("unproven", "its tool calls come back differently, and no graded panel covers that", **figures)
    return _verdict("pass", **figures)


def _thinks(reply: Mapping[str, Any]) -> str:
    """How thinking came back: "mixed in" with the answer, "separate" from it, or "none"."""
    if any(marker in reply["content"].lower() for marker in perf.THINKING_MARKERS):
        return "mixed in"
    return "separate" if reply["reasoning"].strip() else "none"


def check_thinking(before: Mapping[str, Any], after: Mapping[str, Any]) -> Dict[str, Any]:
    switches = [step["server"]["thinking_switch"] for step in (before, after)]
    on = {name: [_thinks(step["thinking"][name]) if not step["thinking"][name]["error"] else "error" for step in (before, after)] for name in before["thinking"]}
    replies = compare_answers(before["thinking"], after["thinking"], RULES["thinking_compared"])
    finished = {name: [step["thinking"][name].get("finish") == "stop" and bool(step["thinking"][name]["content"].strip()) for step in (before, after)] for name in on}
    complete = [finished[name] == [True, True] for name in on if on[name] == ["separate", "separate"]]
    off = [(old, after["answers"][name]) for name, old in before["answers"].items() if not old["error"] and not after["answers"].get(name, {"error": 1})["error"]]
    shown = [[_thinks(reply) != "none" for reply in both] for both in off]
    # The same tokens split differently between thinking and answer: only the server's reading of them changed.
    leaked = sum(old["ids"] == new["ids"] and bool(old["ids"]) and _thinks(new) == "mixed in" and _thinks(old) != "mixed in" for old, new in off)
    figures = {"switch": switches, "on": on, "off_replies": len(off), "off_with_thinking": [sum(column) for column in zip(*shown)] if shown else None, "newly_leaked": leaked,
               "finished": finished, "replies": replies}
    if switches[0] is True and switches[1] is False:
        return _verdict("fail", "switching thinking on or off no longer changes the prompt", **figures)
    if any(old != "error" and new == "error" for old, new in on.values()):
        return _verdict("fail", "it fails on a question with thinking on", **figures)
    if any((old == "separate" and new != "separate") or (old == "none" and new == "mixed in") for old, new in on.values()) or leaked:
        return _verdict("fail", "it no longer keeps thinking apart from the answer", **figures)
    if shown:
        more, fewer = sum(new and not old for old, new in shown), sum(old and not new for old, new in shown)
        if paired.score_interval(more, fewer, len(shown))[0] > 0:
            return _verdict("fail", "it thinks more often although thinking is off", **figures)
    if None in switches or not shown:
        return _verdict("unproven", "the server does not show whether thinking can be switched", **figures)
    if not any(complete) or ["mixed in", "none"] in on.values():
        return _verdict("unproven", "no question was thought about and then answered by both builds" if not any(complete) else "it shows no thinking where the build in use does", **figures)
    if [True, False] in finished.values():
        return _verdict("unproven", "with thinking on it does not finish a question that the build in use finishes", **figures)
    if not is_noise(replies):
        return _verdict("unproven", "with thinking on it answers differently by more than rounding explains, and no graded panel covers that", **figures)
    return _verdict("pass", **figures)


def _near_tie(one: Mapping[str, Any], other: Mapping[str, Any], at: int) -> bool:
    """Both builds nearly chose the other's token. False where that is unknown."""
    if at >= min(len(one["ids"]), len(other["ids"])):
        return False
    rated = [(a["others"][at].get(str(b["ids"][at])), a["logprobs"][at]) for a, b in ((one, other), (other, one))]
    return all(theirs is not None and theirs >= own + math.log(RULES["near_tie"]) for theirs, own in rated)


def compare_answers(before: Mapping[str, Any], after: Mapping[str, Any], first: Optional[int] = None) -> Dict[str, Any]:
    """Where two sets of answers part ways, and how far the probabilities of the tokens before that moved, question by question.

    With `first`, only that many tokens of each answer are compared.
    """
    same, near, apart, returned, unreadable, shared, written, moved = 0, 0, [], [], [], 0, 0, {}
    for name, one in before.items():
        two = after.get(name) or {"error": "missing"}
        if one["error"] or two["error"] or not one["ids"] or not two["ids"]:
            unreadable.append(name)
            continue
        mine, theirs = one["ids"][:first], two["ids"][:first]
        at = next((n for n, (a, b) in enumerate(zip(mine, theirs)) if a != b), min(len(mine), len(theirs)))
        shared, written = shared + at, written + len(mine)
        if at:
            moved[name] = math.fsum(abs(a - b) for a, b in zip(one["logprobs"][:at], two["logprobs"][:at])) / at
        if mine == theirs:
            same += 1
            if one["ids"] == two["ids"] and any(one[key] != two[key] for key in ("content", "reasoning", "finish")):
                returned.append(name)
        elif _near_tie(one, two, at):
            near += 1
        else:
            apart.append(name)
    return {"questions": len(before), "same": same, "parted_at_a_near_tie": near, "parted_clearly": apart, "same_tokens_returned_differently": returned, "unreadable": unreadable,
            "compared_tokens": shared, "compared_share": shared / written if written else 0.0, "worst_mean_drift": max(moved.values(), default=None)}


def is_noise(found: Mapping[str, Any]) -> bool:
    return not (found["parted_clearly"] or found["same_tokens_returned_differently"] or found["unreadable"]) and found["worst_mean_drift"] is not None \
        and found["worst_mean_drift"] <= RULES["mean_drift"] and found["compared_share"] >= RULES["compared_share"]


def _by_length(before: Mapping[str, Any], after: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Short and long questions apart, so that thirty short ones cannot hide four long ones."""
    return {length: compare_answers({name: reply for name, reply in before.items() if name.startswith(length)}, after) for length in ("short", "long")}


def check_answers(before: Mapping[str, Any], after: Mapping[str, Any], again: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    old, new = before["answers"], after["answers"]
    difference = _by_length(old, new)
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
    figures["in_use_against_itself"] = floor = _by_length(old, again["answers"])
    if not any(found["compared_tokens"] for found in difference.values()) and not any(reply.get("ids") for reply in new.values()):
        return _verdict("unproven", "the server returns no token probabilities", **figures)
    if any(found["same_tokens_returned_differently"] for found in difference.values()):
        return _verdict("unproven", "it returns other text for the same tokens, and no graded panel covers that", **figures)
    for length, status, after_all in (("long", "unproven", ", and no graded panel covers long conversations"), ("short", "graded", "")):
        if not is_noise(floor[length]):
            return _verdict(status, "the build in use does not repeat its own %s answers closely enough to compare%s" % (length, after_all), **figures)
        if not is_noise(difference[length]):
            return _verdict(status, "its %s answers differ by more than rounding explains%s" % (length, after_all), **figures)
    return _verdict("pass", **figures)


# Speed ------------------------------------------------------------------------------

def _streamed(output: Path, asked: int) -> Dict[int, Dict[str, str]]:
    """The text of every streamed reply, from the client's raw record."""
    found = {}
    for number, raw in perf._by_request(output / "private" / "load-1" / "profile_export_raw.jsonl", asked).items():
        text = {"content": "", "reasoning": ""}
        for response in raw.get("responses") or []:
            for packet in response.get("packets") or []:
                with contextlib.suppress(ValueError, TypeError, AttributeError, KeyError):
                    for choice in json.loads(packet["value"]).get("choices") or []:
                        delta = choice.get("delta") or {}
                        text["content"] += delta.get("content") or ""
                        text["reasoning"] += delta.get("reasoning_content") or delta.get("reasoning") or ""
        found[number] = text
    return found


def _same_streamed(row: Mapping[str, Any], own: Optional[Mapping[str, Any]]) -> bool:
    """Is a streamed reply what the same build answered to the same question without streaming, up to the shorter limit?"""
    if not own or own["error"] or not row.get("streamed") or (row.get("inline_thinking") and _thinks(own) != "mixed in"):
        return False
    limit, whole = RULES["speed_short"]["tokens"], own["tokens"] <= RULES["speed_short"]["tokens"]
    if not whole:  # a cut stream must be exactly the first tokens of the answer; that needs each token's text, and an answer without thinking
        pieces = own.get("texts") or []
        if own["reasoning"].strip() or len(pieces) < limit or not all(isinstance(piece, str) for piece in pieces[:limit]):
            return False
        return (row["tokens"], row["finish_reason"], row["streamed"]["reasoning"].strip(), row["streamed"]["content"].strip()) == \
            (limit, "length", "", "".join(pieces[:limit]).strip())
    texts = [(row["streamed"][part].strip(), own[part].strip()) for part in ("content", "reasoning")]
    return (row["tokens"], row["finish_reason"]) == (own["tokens"], own["finish"]) and all(streamed == said for streamed, said in texts)


def pair_slowdown(in_use: Mapping[str, Any], candidate: Mapping[str, Any], answers: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The new build's time over the old one's, as the middle value over the same questions. Above 1 is slower.

    Each build gives a "short" and a "long" report. The long one times reading: the first token after about 2,700 new ones.
    `answers` holds each build's own answers without streaming. People read streams, so a fast stream of something else is no result.
    """
    ratios: Dict[str, List[float]] = {name: [] for name in (*MEASURES, "follow_up", "long_writing")}
    sums: Dict[str, List[float]] = {"writing": [0.0, 0.0], "first_token": [0.0, 0.0]}
    failed, lost, left_out, asked, matched, strayed, thinks, reuse, shorter = [0, 0], 0, 0, 0, 0, 0, 0, 0, [0, 0]
    for length in ("short", "long"):
        rows = [run[length]["levels"][0]["requests"] for run in (in_use, candidate)]
        if len(rows[0]) != len(rows[1]):
            return {"problem": "the two builds were not asked the same number of questions"}
        for number, both in enumerate(zip(*rows)):
            answered = [row["outcome"] == "answered" for row in both]
            failed, lost = [count + (not fine) for count, fine in zip(failed, answered)], lost + (answered == [True, False])
            follow_up = length == "long" and both[0].get("kind") == "follow_up"
            asked += not follow_up
            if not all(answered) or any(not row.get("first_token_ms") or not row.get("total_ms") or not row.get("tokens") for row in both):
                left_out += not follow_up
                continue
            if length == "short":
                kept = [_same_streamed(row, own.get("short-%d" % number)) for row, own in zip(both, answers)]
                matched, strayed = matched + kept[0], strayed + (kept == [True, False])
            elif any(both[0].get(key) != both[1].get(key) for key in ("inline_thinking", "separate_thinking")):
                thinks += 1
            else:  # a random mark in front differs, so single replies may too. check_speed looks at all of them together
                shorter = [count + (mine["tokens"] < other["tokens"]) for count, mine, other in zip(shorter, both, reversed(both))]
            prompts = [(row.get("prompt_tokens") or 0) - (row.get("reused_prompt_tokens") or 0) for row in both]
            if follow_up:
                shares = [(row.get("reused_prompt_tokens") or 0) / max(row.get("prompt_tokens") or 0, 1) for row in both]
                reuse += shares[1] < shares[0] - RULES["reuse_lost"]
                ratios["follow_up"].append(both[1]["first_token_ms"] / both[0]["first_token_ms"])
                continue
            if length == "long":
                if min(prompts) > 0 and abs(prompts[1] / prompts[0] - 1) < 0.02:  # the mark is all that differs
                    ratios["reading"].append((both[1]["first_token_ms"] / prompts[1]) / (both[0]["first_token_ms"] / prompts[0]))
                    if min(row["tokens"] for row in both) >= 8:
                        ratios["long_writing"].append(((both[1]["total_ms"] - both[1]["first_token_ms"]) / (both[1]["tokens"] - 1)) /
                                                      ((both[0]["total_ms"] - both[0]["first_token_ms"]) / (both[0]["tokens"] - 1)))
                else:
                    left_out += 1
                continue
            paces = [(row["total_ms"] - row["first_token_ms"]) / max(row["tokens"] - 1, 1) for row in both]
            if min(row["tokens"] for row in both) < 16 or prompts[0] != prompts[1] or min(paces) <= 0:
                left_out += 1
                continue
            ratios["per_token"].append(paces[1] / paces[0])
            ratios["first_token"].append(both[1]["first_token_ms"] / both[0]["first_token_ms"])
            for role, (pace, row) in enumerate(zip(paces, both)):  # a middle value hides anything wrong with under half of the questions
                sums["writing"][role] += pace
                sums["first_token"][role] += row["first_token_ms"]
    found = {"problem": None, "asked": asked, "left_out": left_out, "failed": failed, "long_replies_shorter": shorter}
    if lost:
        return {**found, "problem": "the new build failed %d timed requests that the build in use answered" % lost}
    if strayed or thinks:
        return {**found, "problem": "%d replies of the new build are not the same when they are streamed" % strayed if strayed else
                "thinking comes back differently in %d streamed replies to long prompts" % thinks}
    if matched < RULES["timed_share"] * len(in_use["short"]["levels"][0]["requests"]):
        return {**found, "problem": "streamed replies of the build in use do not match its own answers, so streaming could not be checked"}
    if reuse:
        return {**found, "problem": "in %d follow-up questions the new build reuses less of the earlier conversation" % reuse}
    if left_out > (1 - RULES["timed_share"]) * asked or not all(ratios.values()):
        return {**found, "problem": "%d of %d questions could not be timed on both builds" % (left_out, asked)}
    return {**found, **{name: median(values) for name, values in ratios.items()}, **{"summed_" + name: new / old for name, (old, new) in sums.items()}}


def chance_above(threshold: float, pairs: int, shift: float) -> float:
    """Probability that Student's t with a true shift exceeds the threshold. Exact up to the sum over the spread."""
    freedom, steps = pairs - 1, 400
    width, total, weight = (1 + 10 / math.sqrt(2 * freedom)) / steps, 0.0, 0.0
    for n in range(1, steps):
        spread = n * width
        density = math.exp((freedom - 1) * math.log(spread) - freedom * (spread * spread - 1) / 2)
        total, weight = total + density * NormalDist().cdf(shift - threshold * spread), weight + density
    return total / weight


def rejected_from(spread: float, pairs: int, threshold: float) -> float:
    """The smallest real slowdown that this many pairs would reject 4 times out of 5, if pairs differ by this much."""
    if not spread:
        return 1 + RULES["speed_tolerance"]
    low, high = 0.0, 10.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if chance_above(threshold, pairs, middle * math.sqrt(pairs)) < 0.8 else (low, middle)
    return (1 + RULES["speed_tolerance"]) * math.exp(high * spread)


def speed_side(logs: Sequence[float], threshold: float) -> Tuple[str, float, float]:
    """("faster than the limit", "slower" or "open"), and the interval of the slowdown."""
    reach = threshold * stdev(logs) / math.sqrt(len(logs))
    low, high = math.exp(mean(logs) - reach), math.exp(mean(logs) + reach)
    limit = 1 + RULES["speed_tolerance"]
    return "slower" if low > limit else "fine" if high < limit else "open", low, high


def check_speed(pairs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not pairs:
        return _verdict("not_run", "speed was not measured")
    problem = next((pair["problem"] for pair in pairs if pair["problem"]), None)
    if problem:
        return _verdict("unproven", problem)
    threshold = dict(map(tuple, RULES["speed_looks"])).get(len(pairs))
    if not threshold:
        return _verdict("unproven", "only %d pairs were measured; it is judged after %s" % (len(pairs), " and ".join(str(count) for count, _ in RULES["speed_looks"])))
    figures: Dict[str, Any] = {"pairs": len(pairs), "tries_thrown_away": sum(pair["tries"] - 1 for pair in pairs),
                               "questions_left_out": sum(pair["left_out"] for pair in pairs), "failed_requests": [sum(column) for column in zip(*(pair["failed"] for pair in pairs))],
                               "long_replies_shorter": [sum(column) for column in zip(*(pair["long_replies_shorter"] for pair in pairs))],
                               **{name: math.exp(mean(math.log(pair[name]) for pair in pairs)) for name in GUARDS}}
    sides = {}
    for name in MEASURES:
        logs = [math.log(pair[name]) for pair in pairs]
        sides[name], low, high = speed_side(logs, threshold)
        figures[name] = {"slowdown": math.exp(mean(logs)), "interval_95": [low, high], "each_pair": [pair[name] for pair in pairs],
                         "spread": stdev(logs), "would_reject_from": rejected_from(stdev(logs), len(logs), threshold)}
    for side, status, words in (("slower", "fail", "it is more than %d%% slower at %s"), ("open", "unproven", "a slowdown of %d%% or more at %s is not ruled out")):
        named = [MEASURES[name] for name in MEASURES if sides[name] == side]
        if named:
            return _verdict(status, words % (100 * RULES["speed_tolerance"], " and ".join(named)), **figures)
    sooner, later = figures["long_replies_shorter"][1], figures["long_replies_shorter"][0]
    if paired.score_interval(sooner, later, len(pairs) * RULES["speed_long"]["requests"])[0] > 0:
        return _verdict("unproven", "its streamed replies to long prompts end sooner", **figures)
    if figures["follow_up"] > RULES["follow_up_slowdown"]:
        return _verdict("unproven", "follow-up questions take %.1f times as long" % figures["follow_up"], **figures)
    slow = [words for name, words in GUARDS.items() if name != "follow_up" and figures[name] > RULES["guard_slowdown"]]
    if slow:
        return _verdict("unproven", "%s take%s over %d%% longer" % (" and ".join(slow), "" if len(slow) > 1 else "s", 100 * (RULES["guard_slowdown"] - 1)), **figures)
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
    found = graded_runs.compare([reports[0]], [reports[1]], RULES["graded_margin"])
    if not found["same_model_file"]:
        raise lane.HarnessError("the graded runs used different model files")
    answer = next(iter(found["metrics"].values()))
    return {"panel": found["panel_id"], "margin": found["margin"], "weak_spots": found["weak_spots"], "replies_that_differ": found["replies_that_differ"],
            **{key: answer[key] for key in ("items", "passed", "gains", "losses", "interval", "verdict", "change_detected", "items_to_clear",
                                              "items_for_equivalence", "method_check", "budget_specific", "budget_label", "cut_off_check")}}


def settle(check: Dict[str, Any], graded: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Answers or prompts changed. That can be a fix or a fault, so only graded questions decide."""
    if check["status"] != "graded":
        return check
    if not graded:
        return {**check, "status": "unproven", "why": check["why"] + ", and the graded panel has not been run (--graded, once nothing else is open)"}
    if graded.get("problem"):
        return {**check, "status": "unproven", "why": "%s, and the graded panel did not finish: %s" % (check["why"], graded["problem"])}
    if graded["verdict"] == "damage_beyond_margin":
        return {**check, "status": "fail", "why": "%s, and it gets fewer graded questions right" % check["why"]}
    if graded.get("budget_specific") is not False:
        return {**check, "status": "unproven", "why": "%s, and the graded panel does not establish a result independent of the token limit" % check["why"]}
    low = wilson_score_interval(int(graded["passed"]["comparator"]), graded["items"], 0.95)[0]
    if low <= RULES["graded_floor"]:
        return {**check, "status": "unproven", "why": "%s, and this model answers too few graded questions to show a loss" % check["why"]}
    if graded["verdict"] != "no_damage_beyond_margin" or graded["change_detected"] == "loss":
        return {**check, "status": "unproven", "why": "%s, and the graded panel does not rule out a loss (%s)" % (check["why"], graded["verdict"])}
    return {**check, "status": "pass", "why": "%s, but the graded panel rules out a loss beyond the margin" % check["why"]}


def _look(steps: Mapping[str, Any], platform: str, requests: Mapping[str, Any], baseline: bool = False) -> Dict[str, Dict[str, Any]]:
    """Every check, in order. Whatever could not be looked at is "not_run", never a pass. "graded" needs the graded panel to decide.

    In a baseline the build in use plays both parts, so one name for both is right.
    """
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
    problem = "%s does not identify itself" % shy[0] if shy else \
        "both builds call themselves %s, so it is not shown that two different ones ran" % after["server"]["build"] if before["server"]["build"] == after["server"]["build"] and not baseline else \
        "it worked only on the second try: %s" % after["earlier_failures"][0] if after["earlier_failures"] else None
    checks["load"] = _verdict("unproven" if problem else "pass", problem, tries=[before["tries"], after["tries"]])
    checks.update(device=check_device(before, after, platform), settings=check_settings(before, after), memory=check_memory(before, after, platform),
                  template=check_template(before, after, requests), tools=check_tools(before, after, requests), thinking=check_thinking(before, after),
                  answers=check_answers(before, after, steps.get("in_use_again")), speed=check_speed(steps.get("pairs") or []))
    for name in ("template", "tools", "thinking", "answers"):
        first = [step["failed_first"].get(name, []) for step in (before, after)]
        checks[name]["failed_first"] = [len(names) for names in first]
        if set(first[1]) - set(first[0]) and checks[name]["status"] in ("pass", "graded"):
            checks[name].update(status="unproven", why="%d requests failed and worked only on the second try, which the build in use did not need" % len(set(first[1]) - set(first[0])))
    return checks


def judge(steps: Mapping[str, Any], platform: str, requests: Mapping[str, Any], baseline: bool = False) -> Dict[str, Dict[str, Any]]:
    return {name: settle(check, steps.get("graded")) for name, check in _look(steps, platform, requests, baseline).items()}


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


def _measure_pair(number: int, requests: Mapping[str, Mapping[str, Any]], answers: Sequence[Mapping[str, Any]], private: Path, cache: Path, say: Callable[[str], None]) -> Dict[str, Any]:
    """Both builds one after the other, the new one first in every second pair. A pair is measured whole or not at all.

    It is tried again only if the build in use failed. What the new build fails at stays.
    """
    folder, order = private / "speed" / ("pair-%d" % number), ("in_use", "candidate") if number % 2 else ("candidate", "in_use")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    problem = None
    for _ in range(RULES["load_tries"]):
        attempt, reports = _free(folder), {}
        attempt.mkdir(mode=0o700)
        for role, length in [(role, length) for role in order for length in ("short", "long")]:
            _calm(say)
            say("speed, pair %d, %s, %s prompts" % (number, role, length))
            load = RULES["speed_" + length]
            wanted = {"request_version": perf.REQUEST_VERSION, "workload": "short-chat-30-v1" if length == "short" else perf.DOCUMENTS, **requests[role],
                      "load": {"concurrency": [1], "requests_per_level": load["requests"]}, "reply": {"max_tokens": load["tokens"], "thinking": False},
                      "limits": {"wall_seconds": 3600, "request_timeout_seconds": 300}}
            try:
                with _host_trouble():
                    report = perf.run(wanted, attempt / role / length, cache)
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
            if length == "short":
                streamed = _streamed(attempt / role / length, load["requests"])
                for row in report["levels"][0]["requests"]:
                    row["streamed"] = streamed.get(row["request"])
            reports.setdefault(role, {})[length] = report
        else:
            return {**pair_slowdown(reports["in_use"], reports["candidate"], answers), "order": list(order), "tries": sum(1 for _ in folder.glob("try-*"))}
        if role == "candidate":
            break  # trying again would hide that the new build failed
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
    """One family on one platform. Finished steps are on disk, so a stopped run goes on where it was.

    One build in both parts is a baseline: it shows whether this machine is steady enough, and says nothing about any build.
    """
    if os.environ.get("LD_LIBRARY_PATH"):
        raise lane.HarnessError("LD_LIBRARY_PATH is set, so both builds could load the same other libraries; unset it and start again")
    data = load_data()
    if not model.is_file() or model.stat().st_size != sentinel["size_bytes"] or lane._sha256_file(model) != sentinel["sha256"]:
        raise lane.HarnessError("the model file for %s is missing or is not the pinned %s" % (sentinel["family"], sentinel["file"]))
    builds = {role: build_files(path, role.replace("_", " ")) for role, path in binaries.items()}
    baseline = binaries["in_use"] == binaries["candidate"]
    if builds["in_use"] == builds["candidate"] and not baseline:
        raise lane.HarnessError("both paths hold the same build")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")  # may hold a card's serial, so records keep a digest
    identity = {"platform": platform, "family": sentinel["family"], "model": {key: sentinel[key] for key in ("architecture", "repository", "revision", "file", "sha256", "size_bytes")},
                "in_use": builds["in_use"], "candidate": builds["candidate"], "rules": RULES, "requests_sha256": lane._digest(data["requests"]),
                "machine": {"system": host.system(), "arch": host.machine(), "visible_gpus_sha256": lane._digest(visible) if visible is not None else None},
                "runner": {"version": __version__, "gate_sha256": lane._digest([lane._sha256_file(Path(module)) for module in (__file__, perf.__file__, lane.__file__)])}}
    folder, private = output / ("%s-%s" % (platform, sentinel["family"])), output / ("%s-%s" % (platform, sentinel["family"])) / "private"
    if (folder / "identity.json").is_file():
        if not resume:
            raise lane.HarnessError("this folder already holds a run of %s; pass --resume to continue it, or choose a new folder" % sentinel["family"])
        if lane._load(folder / "identity.json") != json.loads(json.dumps(identity)):
            raise lane.HarnessError("the earlier run had other files, rules, visible GPUs or Runner code; start a new folder")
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
        return judge(steps, platform, data["requests"], baseline)

    for role in ("in_use", "candidate"):
        say("%s: %s" % (sentinel["family"], role))
        steps[role] = step(role, lambda role=role: _hold(role, requests[role], private, asked, data["requests"], cache, say))
    checks = verdicts()
    comparable = outcome(checks) != "rejected" and all(checks[name]["status"] == "pass" for name in ("load", "device", "settings"))
    if comparable:
        say("%s: in_use again, for the noise floor" % sentinel["family"])
        steps["in_use_again"] = step("in_use_again", lambda: _hold("in_use_again", requests["in_use"], private, asked, None, cache, say))
        steps["pairs"] = []
        answers = [steps[role]["answers"] for role in ("in_use", "candidate")]
        for pairs, _ in RULES["speed_looks"]:
            checks = _look(steps, platform, data["requests"], baseline)
            if outcome(checks) == "rejected" or (steps["pairs"] and (checks["speed"]["status"] == "pass" or any(
                    check["status"] not in ("pass", "graded") for name, check in checks.items() if name != "speed"))):
                break  # decided, or a second look could not change the outcome
            while len(steps["pairs"]) < pairs and not any(pair["problem"] for pair in steps["pairs"]):
                number = len(steps["pairs"]) + 1
                steps["pairs"].append(step("pair-%d" % number, lambda: _measure_pair(number, requests, answers, private, cache, say)))
        raw = {check["status"] for check in _look(steps, platform, data["requests"], baseline).values()}
        if raw == {"pass", "graded"} and graded:  # with anything else open, hours of grading could not change the outcome
            steps["graded"] = step("graded", lambda: _grade(requests, builds, private, cache, say))
    if {role: build_files(path, role) for role, path in binaries.items()} != builds:
        raise lane.HarnessError("a build's files changed during the run; nothing was recorded")
    checks = verdicts()
    named = {role: (steps[role].get("server") or {}).get("build") for role in ("in_use", "candidate")}
    record = {"record_version": RECORD_VERSION, "experimental": True, "publishable": False, "outcome": {"qualified": "baseline_steady"}.get(outcome(checks), "baseline_not_steady") if baseline else outcome(checks),
              "why": ["%s: %s" % (name, checks[name]["why"]) for name in CHECKS if checks[name]["status"] != "pass"],
              "notes": [NOTE, *("%s: %s" % (name, checks[name]["why"]) for name in CHECKS if checks[name]["status"] == "pass" and checks[name]["why"])],
              "valid_for": "no build: one build was compared with itself" if baseline else "exactly these two builds, this model file and this platform", "identity": identity, "identity_sha256": lane._digest(identity),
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
    """What these records say about exactly this build, per sentinel family. Silence is "not_proven".

    Every run counts. If one pass were enough, trying again would let a build exactly at the speed limit through
    10% of the time in two runs and 23% in five, instead of 5%. So one run against a build outweighs any number for it.
    """
    found = {}
    for sentinel in load_data()["sentinels"]:
        wanted = {"candidate": candidate, "in_use": in_use, "platform": platform, "family": sentinel["family"]}
        about = [record for record in records if isinstance(record, dict) and isinstance(record.get("identity"), dict) and all(record["identity"].get(key) == value for key, value in wanted.items())]
        unfinished = [record for record in about if record.get("unfinished") and record["identity"].get("rules") == RULES]
        mine = [record for record in about if readable(record) and record["identity"]["model"]["sha256"] == sentinel["sha256"]]
        against = [{"outcome": record["outcome"], "why": record.get("why"), "finished_unix": record.get("finished_unix")} for record in mine if record["outcome"] != "qualified"]
        if unfinished:  # perhaps it was given up because it looked bad
            against.append({"outcome": "unfinished", "why": ["%d runs were started and never finished; finish them with --resume" % len(unfinished)], "finished_unix": None})
        outcomes = {record["outcome"] for record in mine} | ({"unfinished"} if unfinished else set())
        if outcomes == {"qualified"}:
            result, why = "qualified", []
        elif "rejected" in outcomes and "qualified" not in outcomes:
            result, why = "rejected", []
        else:
            result, why = "not_proven", ["not every run says so, and a later run does not undo an earlier one"] if "qualified" in outcomes else [] if mine or unfinished else ["no valid record"]
        found[sentinel["family"]] = {"outcome": result, "why": why, "records": len(mine), "against": against, "unfinished": len(unfinished), "set_aside": len(about) - len(mine) - len(unfinished)}
    return found


# Command line ---------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="qualification_action", required=True)
    run = actions.add_parser("run", help="Compare a new build with the one in use, one model family after the other.")
    baseline = actions.add_parser("baseline", help="Compare the build in use with itself. Do this once per machine first: it shows whether the machine is steady enough.")
    show = actions.add_parser("show", help="What saved records say about a build. Starts nothing.")
    for action in (run, baseline, show):
        if action is not baseline:
            action.add_argument("--candidate", required=True, help="llama-server of the new build, with its libraries beside it.")
        action.add_argument("--in-use", help="llama-server of the build in use. Default: the managed runtime that is selected.")
        action.add_argument("--platform", required=True, choices=sorted(PLATFORMS))
    for action in (run, baseline):
        action.add_argument("--model", action="append", required=True, metavar="FAMILY=FILE", help="A sentinel family and its pinned GGUF file. Repeat for more families.")
        action.add_argument("--output", required=True, help="A folder for the records. Each family gets its own folder inside.")
    baseline.set_defaults(graded=False, candidate=None)
    run.add_argument("--graded", action="store_true", help="If answers or prompts changed, also run a graded panel on both builds. This can take hours.")
    for action in (run, baseline):
        action.add_argument("--resume", action="store_true", help="Continue a stopped run with the same files.")
    show.add_argument("--records", required=True, help="A folder that holds records, at any depth.")
    show.add_argument("--family", action="append", help="Only this sentinel family. Repeat for more. Default: all of them.")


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


def _code(codes: Sequence[int]) -> int:
    """0 only if every family qualified."""
    return next((code for code in (2, 4, 5) if code in codes), 0)


def command(args: argparse.Namespace) -> int:
    say = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731 - progress only; results go to stdout
    try:
        in_use = _in_use(args.in_use)
        binaries = {"in_use": in_use, "candidate": Path(args.candidate) if args.candidate else in_use}
        if args.candidate and Path(args.candidate) == in_use:
            raise lane.HarnessError("both paths hold the same build; use `baseline` to compare a build with itself")
        if args.qualification_action == "show":
            records = []
            for path in sorted(Path(args.records).rglob("record.json")):
                with contextlib.suppress(OSError, ValueError):
                    records.append(lane._load(path))
            for path in sorted(Path(args.records).rglob("identity.json")):
                if not (path.parent / "record.json").is_file():
                    with contextlib.suppress(OSError, ValueError):
                        records.append({"unfinished": True, "identity": lane._load(path)})
            files = {role: build_files(path, role.replace("_", " ")) for role, path in binaries.items()}
            stands = standing(records, files["candidate"], files["in_use"], args.platform)
            if set(args.family or []) - set(stands):
                raise lane.HarnessError("--family takes: %s" % ", ".join(stands))
            stands = {family: stands[family] for family in args.family or stands}
            print(json.dumps({"platform": args.platform, "note": NOTE, "families": stands}, indent=2))
            return _code([EXIT_CODES[one["outcome"]] for one in stands.values()])
        if os.name != "posix":
            raise lane.HarnessError("this experimental command supports macOS and Linux only")
        results, codes = {}, []
        for sentinel, model in _chosen(args.model):
            try:
                record = qualify(sentinel, model, binaries, args.platform, Path(args.output).resolve(), lane.default_cache(), graded=args.graded, resume=args.resume, say=say)
                results[sentinel["family"]] = {"outcome": record["outcome"], "why": record["why"], "notes": record["notes"][1:], "in_use_is_the_pinned_release": record["in_use_is_the_pinned_release"]}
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
    print(json.dumps({"platform": args.platform, "note": NOTE, "families": results}, indent=2))
    say("Nothing was installed, selected or offered. Promotion is a separate, reviewed step.")
    return _code(codes)
