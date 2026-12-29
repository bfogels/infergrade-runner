#!/usr/bin/env python3
"""Can this model play the customer in tau2 telecom? A check of the customer, not of any agent.

In tau2's telecom domain the customer has 30 tools of its own, the phone's, and makes most of the changes that a task
needs. If the customer model cannot do that part, a telecom score measures the customer and not the agent. This script
measures the customer alone, with a scripted stand-in for the agent and the pinned, unmodified harness:

  perfect  The stand-in agent makes the task's own reference calls and tells the customer each of its reference steps, one
           step a message. A customer that does what it is told passes every task. The share it passes is the ceiling that
           this customer puts on any agent's score.
  idle     The stand-in agent says "One moment, please." and nothing else. A customer that waits to be told passes no
           task. Tasks it passes were solved by the customer itself, and an agent would get the credit.

The agent's sentences here are this script's own, so the result is no benchmark score and belongs in no index. It says
whether a customer model is fit for the part. Nothing is uploaded. See runtime/public_harness/tau2_retail/README.md.

  python3 scripts/tau2_customer_check.py --customer customer.gguf --server /path/to/llama-server --output check-1
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "runner-core" / "src"))

from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_inspect as inspect_log  # noqa: E402
from infergrade import public_harness_tau2 as tau2  # noqa: E402

SALT = "tau2-telecom-v1"  # the order in which tasks are taken, the same for every check
STAND_IN = ROOT / "python" / "runner-core" / "tests" / "fake_llama_server.py"
# What an agent would say for each step of the customer's, in plain words. The task decides which way a switch has to go.
PLAIN = {
    "toggle_airplane_mode": "Please switch Airplane Mode off on your phone now.",
    "toggle_data": "Please switch mobile data on on your phone now.",
    "toggle_roaming": "Please switch data roaming on on your phone now.",
    "toggle_data_saver_mode": "Please switch Data Saver mode off on your phone now.",
    "toggle_wifi_calling": "Please switch Wi-Fi Calling off on your phone now.",
    "set_network_mode_preference": "Please set your phone's network mode preference to 4G/5G preferred now.",
    "reset_apn_settings": "Please reset your phone's APN settings to their defaults now.",
    "reseat_sim_card": "Please take the SIM card out of your phone and put it back in now.",
    "reboot_device": "Please restart your phone now.",
    "disconnect_vpn": "Please disconnect the VPN on your phone now.",
    "make_payment": "I have sent you a payment request for your overdue bill. Please pay it now.",
}
ONLY_LOOKS = ("check_", "run_speed_test", "can_send_mms")  # tools of the customer that change nothing


def told(action: Mapping[str, Any], wording: str) -> str:
    """One step of the customer's as the stand-in agent says it."""
    name, given = action["name"], action["arguments"]
    if wording == "named":
        with_what = " with " + ", ".join("%s %s" % (key, json.dumps(value)) for key, value in given.items()) if given else ""
        return "Please use your `%s` action now, once%s. Then tell me what it returned." % (name, with_what)
    if name == "grant_app_permission":
        return "Please give the %s app the %s permission on your phone now. Then tell me what your phone shows." % (given["app_name"], given["permission"])
    return PLAIN[name] + " Then tell me what your phone shows."


def scripts(task: Mapping[str, Any], agent: str, wording: str) -> Tuple[List[Any], List[Any]]:
    """(the stand-in agent's turns, the turns of a customer that does exactly what it is told) for one task."""
    if agent == "idle":
        return [[[None, "One moment, please."]]] * 60, [[[None, "Hello."]], [[None, "###STOP###"]]]
    turns, obedient, mine = [], [[[None, "Hello, I need help with my phone."]]], []
    actions = task["evaluation_criteria"].get("actions") or []
    for action in actions:
        if action.get("requestor", "assistant") == "user":
            turns.append(mine + [[None, told(action, wording)]])
            obedient.append([[action["name"], action["arguments"]], [None, "That is done."]])
            mine = []
        else:
            mine.append([action["name"], action["arguments"]])
    handed_on = bool(mine) and mine[-1][0] == "transfer_to_human_agents"
    turns.append(mine + [[None, "I am transferring you to a human agent now." if handed_on else
                          "That should be everything. Please check on your phone whether it works now, and tell me."]])
    obedient.append([[None, "###TRANSFER###" if handed_on else "It works now. ###STOP###"]])
    return turns + [[[None, "Thank you for calling. Goodbye."]]] * 20, obedient


def tasks(home: Path) -> List[Dict[str, Any]]:
    """The telecom tasks of the harness's `base` split, in the order of its file, which is the order it holds them in."""
    data = lane._site_packages(home) / "inspect_evals" / "tau2" / "data" / "domains" / "telecom"
    base = set(lane._load(data / "split_tasks.json")["base"])
    return [task for task in json.loads(gzip.decompress((data / "tasks.json.gz").read_bytes())) if task["id"] in base]


def chosen(every: Sequence[Mapping[str, Any]], count: int) -> List[Mapping[str, Any]]:
    ranked = sorted((task["id"] for task in every), key=lambda item: hashlib.sha256(("%s:%s" % (SALT, item)).encode()).hexdigest())[:count]
    return [task for task in every if task["id"] in ranked]


def stand_in(folder: Path, name: str, behavior: Mapping[str, Any]) -> Tuple[Path, Path]:
    """(a server that generates nothing and plays a script, its script)."""
    binary, script = folder / "ig-test-server", folder / (name + ".json")
    binary.write_text("#!%s\n" % sys.executable + STAND_IN.read_text(encoding="utf-8"), encoding="utf-8")
    binary.chmod(0o755)
    script.write_text(json.dumps(behavior), encoding="utf-8")
    return binary, script


def wait(url: str, process: Any, seconds: int, log: Path) -> None:
    end = time.monotonic() + seconds
    while True:
        if process.poll() is not None:
            raise lane.HarnessError("a server ended while it started; see %s" % log)
        with contextlib.suppress(Exception):
            lane._http_json(url, timeout=2)
            return
        if time.monotonic() > end:
            raise lane.HarnessError("a server was not ready in time; see %s" % log)
        time.sleep(0.5)


def conversation(sample: Mapping[str, Any], task: Mapping[str, Any]) -> Dict[str, Any]:
    """What the customer did in one conversation, beside the harness's grade."""
    talk = [exchange for exchange in tau2.exchanges(sample) if exchange["customer"]]
    replies = [exchange for exchange in talk if not exchange["error"]]
    calls = [call.get("function") for exchange in replies for call in exchange["reply"].get("tool_calls") or []]
    changes = [name for name in calls if not name.startswith(ONLY_LOOKS)]
    asked = [action["name"] for action in task["evaluation_criteria"].get("actions") or [] if action.get("requestor") == "user"]
    words = [tau2._text(exchange["reply"].get("content")) for exchange in replies]
    score = list((sample.get("scores") or {"none": {}}).values())[0]
    return {"task": task["id"], "persona": task["id"].rsplit("[PERSONA:", 1)[-1].rstrip("]"), "passed": score.get("value") == "C", "harness_says": str(score.get("explanation"))[:240],
            "ended": next((word for token, word in tau2.ENDINGS.items() if words and token in words[-1]), "no_closing_word"),
            "ended_in_its_first_message": bool(words) and any(token in words[0] for token in tau2.ENDINGS),
            "customer_replies": len(replies), "customer_calls": len(calls), "steps_asked_for": asked, "changes_made": changes,
            "made_exactly_the_changes_asked_for": sorted(changes) == sorted(asked),
            "replies_cut_off": sum(exchange["stop"] == "max_tokens" for exchange in replies), "requests_that_failed": sum(bool(exchange["error"]) for exchange in talk),
            "calls_not_json": sum((event.get("error") or {}).get("type") == "parsing" for event in sample.get("events") or [] if event.get("event") == "tool"),
            "stopped_by_the_limit": any(event.get("event") == "sample_limit" for event in sample.get("events") or [])}


def run(args: argparse.Namespace) -> Dict[str, Any]:
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise lane.HarnessError("the output folder is not empty")
    out.mkdir(parents=True, exist_ok=True)
    (out / ".env").write_text("")  # Inspect loads the nearest .env above it
    cache = lane.default_cache()
    spec = lane.harness_pins(lane.load_pins(), "inspect")
    home = lane.harness_home(spec, cache)
    lane.verify_prepared(home, spec)
    tau2.verified(home)
    picked = chosen(tasks(home), args.tasks)
    made = [scripts(task, args.agent, args.wording) for task in picked]
    agent_server, agent_script = stand_in(out, "agent", {"plays_in_order": [turns for turns, _ in made]})
    if args.stand_in_customer:  # checks this script itself: a customer that does exactly what it is told
        server, model = stand_in(out, "customer", {"plays_in_order": [obedient for _, obedient in made]})
    else:
        server, model = args.server.resolve(), args.customer.resolve()
    ports = [lane._free_port(), lane._free_port()]
    request = {"server": {"binary": str(server)}, "customer": {"path": str(model), "context_tokens": args.context_tokens, "threads": args.threads}}
    customer_command = tau2.server_command(request, ports[1])
    customer_command[customer_command.index("-ngl") + 1] = str(args.gpu_layers)  # where it runs does not change what it says
    agent_command = [str(agent_server), "-m", str(agent_script), "--port", str(ports[0]), "-c", "1000000"]
    bases = ["http://127.0.0.1:%d/v1" % port for port in ports]
    command = [str(home / "venv/bin/python"), "-I", "-u", "-m", "inspect_ai", "eval", "inspect_evals/tau2_telecom", "-T", "shuffle=false",
               "--sample-id", ",".join(task["id"] for task in picked), "--model", "openai-api/%s/stand-in-agent" % inspect_log.PROVIDER,
               "--model-role", "%s=openai-api/%s/%s" % (tau2.ROLE, tau2.PROVIDER, tau2.ALIAS), "--log-format", "eval", "--log-dir", str(out / "logs"), "--log-buffer", "1",
               "--display", "none", "--max-connections", "1", "--max-samples", "1", "--max-retries", "2", "--timeout", str(args.request_timeout),
               "--turn-limit", str(args.turn_limit), "--log-model-api"]
    environment = lane.harness_env(home, out, {**inspect_log.environment(bases[0], home, args.request_timeout), **tau2.environment(bases[1], out)})
    started = time.time()
    with lane.leashed(agent_command, lane._base_env({"HOME": str(out)}), out / "agent.log", out) as agent, \
            lane.leashed(customer_command, lane._base_env({"HOME": str(out)}), out / "customer.log", out) as customer:
        wait(bases[0][:-3] + "/health", agent, 60, out / "agent.log")
        print("loading the customer's model", file=sys.stderr, flush=True)
        wait(bases[1][:-3] + "/health", customer, 900, out / "customer.log")
        with (out / "harness.log").open("ab") as log:
            done = subprocess.run(command, env=environment, cwd=str(out), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    by_id = {task["id"]: task for task in picked}
    found = [conversation(row["sample"], by_id[row["sample"]["id"]]) for row in tau2._read(out / "logs", {}) if "member" in row and row["sample"]["id"] in by_id]

    def part(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        return {"conversations": len(rows), "passed": sum(row["passed"] for row in rows),
                # With an idle agent nothing was asked for, and every change is the customer's own idea.
                "made_exactly_the_changes_asked_for": sum(row["made_exactly_the_changes_asked_for"] for row in rows) if args.agent == "perfect" else None,
                "made_a_change_without_being_asked": sum(bool(row["changes_made"]) for row in rows) if args.agent == "idle" else None,
                "ended_with_a_closing_word": sum(row["ended"] != "no_closing_word" for row in rows), "ended_in_its_first_message": sum(row["ended_in_its_first_message"] for row in rows),
                "stopped_by_the_limit": sum(row["stopped_by_the_limit"] for row in rows)}

    result = {"what": "a check of the customer model with a scripted agent; not a benchmark score", "agent": args.agent, "wording": args.wording, "tasks_asked": len(picked),
              "harness_exit": done.returncode, "seconds": round(time.time() - started), "customer": "stand-in" if args.stand_in_customer else {"file": model.name, "sha256": lane._sha256_file(model)},
              "customer_server": [word if word not in (str(server), str(model)) else Path(word).name for word in customer_command],
              "all": part(found), "by_persona": {name: part([row for row in found if row["persona"] == name]) for name in sorted({row["persona"] for row in found})},
              "conversations": found}
    (out / "customer_check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--customer", type=Path, help="The customer model, a GGUF file.")
    parser.add_argument("--server", type=Path, help="llama-server, the build that will also serve the customer in real runs.")
    parser.add_argument("--output", type=Path, required=True, help="A new folder.")
    parser.add_argument("--agent", choices=("perfect", "idle"), default="perfect")
    parser.add_argument("--wording", choices=("plain", "named"), default="plain", help="plain: as an agent would say a step. named: with the name of the customer's tool.")
    parser.add_argument("--tasks", type=int, default=36, help="How many of the 114 tasks, the first of one fixed order.")
    parser.add_argument("--gpu-layers", type=int, default=0, help="Layers of the customer on the GPU. Real runs keep it on processors; here it only saves time.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--context-tokens", type=int, default=16384)
    parser.add_argument("--request-timeout", type=int, default=600)
    parser.add_argument("--turn-limit", type=int, default=tau2.TURN_LIMIT, help="Replies of both sides after which a conversation is stopped. A small one keeps the idle check short.")
    parser.add_argument("--stand-in-customer", action="store_true", help="Play the customer with a script instead of a model, to check this script.")
    args = parser.parse_args()
    if not args.stand_in_customer and not (args.customer and args.server):
        parser.error("--customer and --server are needed, or --stand-in-customer")
    try:
        result = run(args)
    except (lane.HarnessError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    print(json.dumps({key: value for key, value in result.items() if key not in ("conversations", "customer_server")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
