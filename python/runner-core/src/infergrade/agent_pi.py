"""Pi as the agent of an agent task, through the Pi class that the pinned Harbor brings. Only on request.

Harbor's class writes every prompt and starts Pi. This module fills in Harbor's own options, starts the model server
with the settings that Pi never sends, and reads from Pi's session file how it ended. It changes no prompt, no task
file and no test. A setting that Pi or Harbor cannot take is refused, never dropped without a word.
"""
from __future__ import annotations

import contextlib
from datetime import datetime
import json
import re
import secrets
from typing import Any, Dict, List, Mapping, Optional

from . import public_harness as lane

NAME = "pi"
VERSIONS = ("1.10.0",)  # read in its public source on 22 December 2026, tag v1.10.0. Others are refused
# False until a run on Linux has shown the way to the model, the install and the end of a trial, and was reviewed.
QUALIFIED = False
URL = "http://127.0.0.1:47821/v1"  # model-relay.yaml, seen from inside the task's container
# Pi summarizes when fewer than 16,384 tokens are free and keeps the last 20,000. With less than this, it would keep
# about as much as it may have, and could summarize again on almost every turn.
SUMMARY_ROOM, KEPT = 16384, 20000
MIN_CONTEXT = SUMMARY_ROOM + 2 * KEPT
OWN_RETRIES = 3  # after each failed reply in a row. Pi's own default, left alone
ENDED = ("stop", "length")  # Pi ends a task with a reply that calls no tool
FAILED = "agent_stopped_on_an_error"
# Common names of files and quantizations. No pattern knows them all, so the guide asks for the plain name.
_FILE_NAME = re.compile(r"(?i)gguf|ggml|onnx|mlx|safetensors|(?:^|[-_.])(?:(?:i|t)?q[1-8](?:$|[-_.k])|b?f(?:p)?16(?:$|[-_.])|(?:mx)?fp[48]|nf4|w\d+a\d+|int[48]|awq|gptq|exl[23]|(?:[1-8]|1[-_.]58)[-_.]?bit)")
_FLAGS = {"temperature": "--temp", "top_k": "--top-k", "top_p": "--top-p", "min_p": "--min-p", "repeat_penalty": "--repeat-penalty", "repeat_last_n": "--repeat-last-n",
          "presence_penalty": "--presence-penalty", "frequency_penalty": "--frequency-penalty", "dry_multiplier": "--dry-multiplier",
          "xtc_probability": "--xtc-probability", "mirostat": "--mirostat"}


def check(agent: Mapping[str, Any], request: Mapping[str, Any]) -> None:
    """Refuse what Pi, Harbor's Pi class or this lane cannot do as asked."""
    lane._exact(agent, "agent", {"name": str, "version": str, "shown_model_name": str})
    if agent["version"] not in VERSIONS:
        raise lane.HarnessError("agent.version must be one that was checked: %s" % ", ".join(VERSIONS))
    # Pi writes this name into its system prompt, so two files of one model must show the same name.
    if not lane._LABEL.fullmatch(agent["shown_model_name"]) or _FILE_NAME.search(agent["shown_model_name"]):
        raise lane.HarnessError("agent.shown_model_name must be the model's plain name, without its file or quantization")
    if "turns_per_task" in request["limits"]:
        raise lane.HarnessError("leave out limits.turns_per_task with pi: Harbor's turn limit adds a sentence to Pi's prompt")
    if request["server"].get("mode") != "managed":
        raise lane.HarnessError("pi needs a managed server: it sends no sampler settings, and Runner can only set them on a server it starts")
    context = request["server"].get("context_tokens")
    if type(context) is not int or context < MIN_CONTEXT:
        raise lane.HarnessError("pi needs server.context_tokens of at least %d: it summarizes with %d free and keeps %d" % (MIN_CONTEXT, SUMMARY_ROOM, KEPT))


def not_yet(rehearsal: bool, system: str) -> Optional[str]:
    """Why Pi cannot run here and now, or None."""
    if not QUALIFIED and not rehearsal:
        return "pi has not been proven in this lane yet. A rehearsal can try it, and never gets a score"
    if system != "Linux":  # Docker runs in a virtual machine there, and a socket of this machine means nothing inside it
        return "pi needs Docker on Linux: its way to the model is a socket that a container opens"
    return None


def new_key() -> str:
    """Harbor blanks the key wherever it stands in the trial's files, so it must be no word that could stand there."""
    return "infergrade-" + secrets.token_hex(24)


def block(request: Mapping[str, Any], context: int) -> Dict[str, Any]:
    """The agent's part of Harbor's job file. Only options of Harbor's own class, and none that changes a prompt."""
    return {"name": NAME, "model_name": "openai/" + request["agent"]["shown_model_name"], "base_url": URL,
            "kwargs": {"version": request["agent"]["version"], "model_api": "openai-completions", "context_window": context,
                       "max_output_tokens": request["limits"]["output_tokens_per_reply"]}}


def launch(command: List[str], request: Mapping[str, Any], panel: Mapping[str, Any]) -> List[str]:
    """The model server's command with this run's sampler, seed, reply limit and thinking switch as its defaults.

    Pi names none of these except its own reply limit. The server's log then has to show the sampler for every reply.
    """
    settings, chosen = lane.generation_config(panel), lane.sampler(panel)
    if set(chosen) - set(_FLAGS):
        raise lane.HarnessError("no server option is known for %s" % ", ".join(sorted(set(chosen) - set(_FLAGS))))
    made = list(command)
    made[made.index("--alias") + 1] = request["agent"]["shown_model_name"]
    for name, value in sorted(chosen.items()):
        made += [_FLAGS[name], str(value)]
    made += ["--samplers", ";".join(settings["extra_body"]["samplers"]), "--seed", str(settings["seed"]), "--predict", str(settings["max_tokens"])]
    switch = settings["extra_body"].get("chat_template_kwargs")
    return made + (["--chat-template-kwargs", json.dumps(switch)] if switch else [])


def setting_problem(panel: Mapping[str, Any], seen: Mapping[str, Any]) -> Optional[str]:
    """Whether a prompt without any switch comes out as this run's protocol wants it, by the server's own rendering."""
    wanted = {True: "same_as_on", False: "same_as_off"}.get(lane.PROTOCOLS[panel["protocol"]]["thinking"])
    if wanted and seen["prompt_without_switch"] not in (wanted, "template_has_no_switch"):
        return "the server did not take this run's thinking switch as its default, and pi sends none"
    return None


def moment(written: Any) -> Optional[float]:
    """A time that Harbor or Pi wrote, in seconds since 1970. A time without its zone is no known moment."""
    with contextlib.suppress(TypeError, ValueError, AttributeError):
        found = datetime.fromisoformat(written.replace("Z", "+00:00"))
        return found.timestamp() if found.tzinfo else None
    return None


def read_session(data: bytes, until: Optional[float] = None) -> Dict[str, Any]:
    """How Pi's run went, from its own session file: numbers and known words only.

    Harbor starts Pi in a mode that reports success even if the last call to the model failed. Only this file tells an
    agent that was done from one that lost its model.

    `until` is when Harbor stopped waiting for Pi. A late Pi goes on, and what the closed gate refuses it then is no
    failed reply of the task's time. So replies after that moment are only counted, in `late_replies`. That is null if
    a time is missing, and then every reply counts as one in time.
    """
    found: Dict[str, Any] = {"turns": 0, "failed_replies": 0, "compactions": 0, "last_stop_reason": None, "last_reply_empty": None, "late_replies": 0}
    lines, replies = data.split(b"\n"), []
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except RecursionError:
            raise lane.HarnessError("a session file of a shape Pi does not write") from None
        except ValueError:
            if number == len(lines) - 1:  # cut while it was written, when Pi was stopped, perhaps inside a letter
                break
            raise lane.HarnessError("a session file that Pi did not write whole") from None
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise lane.HarnessError("a session file of a shape Pi does not write")
        if event["type"] == "compaction":
            found["compactions"] += 1
        message = event.get("message") if event["type"] == "message" else None
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        reason, parts = message.get("stopReason"), message.get("content")
        if not isinstance(reason, str) or not isinstance(parts, list):
            raise lane.HarnessError("a session file of a shape Pi does not write")
        replies.append((moment(event.get("timestamp")), reason, parts))
    if until is None or any(when is None for when, _reason, _parts in replies):
        found["late_replies"] = None
    for when, reason, parts in replies:
        if found["late_replies"] is not None and when > until:
            found["late_replies"] += 1
            continue
        failed = reason in ("error", "aborted")
        found["failed_replies" if failed else "turns"] += 1
        found["last_stop_reason"] = reason if reason in ("stop", "length", "toolUse", "error", "aborted") else "not_recorded"
        found["last_reply_empty"] = not any(isinstance(part, dict) and (part.get("type") == "toolCall" or part.get("type") == "text" and str(part.get("text") or "").strip()) for part in parts)
    return found


def before_the_tests(gate: Mapping[str, Any], tests_began_at: Optional[float]) -> Dict[str, Any]:
    """The gate's numbers, with the seconds from the last handover to the start of the tests instead of clock times.

    Both times are this machine's. The handover can be of anything the server sent, also an error or an empty comment
    line; `any_reply_passed_on` is about the model's own words. Null if nothing was handed over, if no tests are known,
    or if the gate's times ended with a killed Runner, which can also have kept its last request from being written down. Zero or less means that something was handed over during the tests.
    """
    known, last = "last_reply_at" in gate, gate.get("last_reply_at")
    return {**{name: value for name, value in gate.items() if name != "last_reply_at"}, "anything_passed_on": last is not None if known else None,
            "any_reply_passed_on": gate["replies_begun"] > 0 or (False if known else None), "last_reply_seconds_before_the_tests": None if last is None or tests_began_at is None else round(tests_began_at - last, 3)}


def replies_during_the_tests(gate: Mapping[str, Any]) -> Optional[bool]:
    """Whether the gate handed a part of a reply over while the agent's work was tested. None if nothing shows it."""
    if gate.get("anything_passed_on") is False:
        return False
    ahead = gate.get("last_reply_seconds_before_the_tests")
    return None if ahead is None else ahead <= 0


def versions_seen(gate: Mapping[str, Any]) -> List[str]:
    """What the requests said of the program that sent them. It comes from the task's container, so it is no proof."""
    named = (str(client.get("program")).partition("/") for client in gate["client"])
    return sorted({version for name, _slash, version in named if name == NAME})


def accounting_problem(row: Mapping[str, Any], gate: Mapping[str, Any], version: str) -> Optional[str]:
    """A grade needs a gate that worked, the version asked for, every reply of the agent through the gate, and none
    handed over during the tests."""
    if gate["gate_fault"]:
        return "the_model_gate_failed"
    if set(versions_seen(gate)) - {version}:
        return "another_version_of_the_agent_asked"
    if gate["answered"] < (row.get("turns") or 0) + (row.get("context_summaries") or 0):  # the model writes each summary too
        return "the_gate_does_not_account_for_every_reply"
    if replies_during_the_tests(gate) is not False:
        return "the_model_may_have_answered_during_the_tests"
    return None
