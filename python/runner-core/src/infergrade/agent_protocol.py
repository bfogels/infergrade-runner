"""The conditions of one agent run in one place, so that two runs can be compared field by field.

Every field says what was asked for or what was seen, never both in one word. None means unknown or not observed. It
never means zero, "off" or "as asked". Nothing here is a grade, and nothing here makes a run eligible for a ranking.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from . import agent_pi, public_harness as lane, split_model

VERSION = "infergrade.agent_protocol.experimental_v1"
ANOTHER_SAMPLER = ("server_used_another_sampler", "server_did_not_sample_greedily")  # what the server's log can show instead
# What each agent does by itself. Read in the pinned source, not seen in a run. `not_pinned` is what Harbor installs for
# the agent in the task's container without a fixed version. Terminus 2 counts its room beside one full reply, Pi does not.
_AGENTS = {"terminus-2": {"runs": "in_harbors_process", "installed": "part_of_the_pinned_harbor", "not_pinned": ["tmux"], "sampler_sent_by_the_agent": True,
                          "own_retries_in_a_row_at_most": None, "summarizes_below_free_tokens": 8000, "room_beside_one_reply": True, "earlier_reasoning": "dropped", "goes_on_after_its_deadline": False},
           agent_pi.NAME: {"runs": "in_the_tasks_container", "installed": "by_harbor_from_npm_for_every_task", "not_pinned": ["curl", "node", "npm_packages_that_pi_needs"], "sampler_sent_by_the_agent": False,
                           "own_retries_in_a_row_at_most": agent_pi.OWN_RETRIES, "summarizes_below_free_tokens": agent_pi.SUMMARY_ROOM, "room_beside_one_reply": False, "earlier_reasoning": None, "goes_on_after_its_deadline": True}}


def _different(values: Any) -> Optional[List[Any]]:
    """Each different value once, or None if nothing was seen."""
    kept: List[Any] = []
    for value in values:
        if value not in kept:
            kept.append(value)
    return kept or None


def _total(rows: List[Mapping[str, Any]], name: str) -> Optional[int]:
    """The sum over every try that Harbor started an agent for, or None as soon as one of them does not say."""
    counts = [row.get(name) for row in rows if row.get("agent_started") is not False]
    return None if None in counts or not counts else sum(counts)


def _during_the_tests(tries: List[Mapping[str, Any]]) -> Optional[bool]:
    """False only if the gate shows it for every try in which the agent ran."""
    tested = [row for row in tries if row.get("agent_started") is not False and not row.get("interrupted")]  # an interrupted try had no tests
    seen = [agent_pi.replies_during_the_tests(row["gate"]) if row.get("gate") else None for row in tested]
    return True if True in seen else None if None in seen or not seen else False


def record(request: Mapping[str, Any], agent: Mapping[str, str], tasks: List[Mapping[str, Any]], pins: Mapping[str, Any], identity: Mapping[str, Any], server: Optional[Mapping[str, Any]],
           rows: List[Mapping[str, Any]], set_aside: List[Mapping[str, Any]], max_tries: int, summary: Mapping[str, Any], other_benchmark: Optional[bool],
           machine: Optional[Mapping[str, Any]] = None, docker: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """`summary` is the report's own, and `other_benchmark` what the looks before every start found.
    A start that finds one is refused, so False says that all of them looked, and None that one could not."""
    seen, limits, managed = server or {}, request["limits"], request["server"]["mode"] == "managed"
    machine, docker = machine or {}, docker or {}
    tries, own = [*rows, *set_aside], _AGENTS[agent["name"]]
    pending = summary.get("pending_tries", 0)  # one that nobody could read yet: with it no total is one
    gates = [row["gate"] for row in tries if row.get("gate")]
    settings = lane.sampler({"protocol": request["protocol"], **({"sampler": request["sampler"]} if "sampler" in request else {})})
    set_by = "each_request" if own["sampler_sent_by_the_agent"] else "server_default"
    thinking = lane.PROTOCOLS[request["protocol"]]["thinking"]
    # A graded try is only kept if every reply in the server's log shows this sampler. An attached server has no log.
    proven = any(row["status"] == "graded" and row.get("server_output_tokens") for row in rows)
    unproven = [row["unproven"] for row in set_aside if row.get("unproven")]
    shown = False if set(unproven) & set(ANOTHER_SAMPLER) or any(row.get("another_sampler") for row in tries) else True if managed and proven and not unproven else None
    versions = {version for gate in gates for version in agent_pi.versions_seen(gate)}
    multiplier, room = limits["time_multiplier"], own["summarizes_below_free_tokens"]
    # The most seconds an agent gets for one task, where the task allows more: the request's, else the benchmark's default here.
    cap = limits.get("agent_seconds_per_task", pins.get("agent_seconds_per_task"))
    deadlines = {task["name"]: min(task["agent_seconds"], cap or float("inf")) * multiplier for task in tasks}
    cut = any(deadlines[task["name"]] != task["agent_seconds"] for task in tasks)
    # A task whose tests get a container of their own: Harbor starts that one without the guard and without this run's label.
    apart = any(task.get("verifier_mode") == "separate" for task in tasks)
    return {
        "record_version": VERSION, "rehearsal": bool(identity.get("rehearsal")), "for_rankings": False,
        "benchmark": {"name": pins["benchmark"], "repository": pins["source"]["repository"], "commit": pins["source"]["commit"], "tasks_sha256": identity["tasks_sha256"], "time_multiplier": multiplier,
                      # The guard gives a task another network and takes raw packets away. No task file, test or prompt is changed.
                      "changed_by_runner": ["network", "container_capabilities"] + (["agent_deadline"] if cut else []), "trials_per_task": request["trials"],
                      **({"agent_seconds_per_task_at_most": cap, "tasks_left_out": [task["name"] for task in pins.get("left_out", ())]} if cap is not None or pins.get("left_out") else {}),
                      "tasks": [{"name": task["name"], "digest": task["digest"], "image": task["image"], "image_digest": task["image_digest"], "cpus": task["cpus"], "memory_mb": task["memory_mb"],
                                 "agent_deadline_seconds": deadlines[task["name"]], "tests_deadline_seconds": task["verifier_seconds"],
                                 **({"tests_images": list(task["more_images"]), "the_tasks_own_agent_seconds": task["agent_seconds"]} if apart else {})} for task in tasks]},
        "harness": {"name": "harbor", "installed": identity["harness"], "retries": 0},
        "agent": {"name": agent["name"], "version_asked": agent["version"],
                  # Harbor repeats the version of an installed agent that it was asked for. That is not a look at the program.
                  # Pi names its version in each request. It says so itself, from inside the task's container.
                  "version_seen": (agent["version"] if any(row.get("agent_started") and "harbor_wrote" in row for row in rows) else None) if own["installed"].startswith("part_of") else versions.pop() if len(versions) == 1 else None,
                  **{name: own[name] for name in ("runs", "installed", "not_pinned")}, "prompt_changed_by_runner": False,
                  "client_seen": _different(client for gate in gates for client in gate["client"]),
                  "system_prompts_seen": _different(digest for gate in gates for digest in gate["system_sha256"]), "tool_lists_seen": _different(digest for gate in gates for digest in gate["tools_sha256"])},
        "model": {"label": request["model"]["label"], **split_model.digest_field(request["model"]), "sha256_the_server_names": seen.get("served_model_sha256"),
                  # An attached server answers to any name. Its label is only what the request says.
                  "listed_by_the_server": seen.get("lists_the_named_model"), "name_the_agent_sees": request.get("agent", {}).get("shown_model_name", request["model"]["label"] if managed else None)},
        "engine": {"mode": request["server"]["mode"], "build": seen.get("build"), "binary_sha256": request["server"].get("binary_sha256"), "libraries_sha256": identity.get("beside_binary_sha256"), "chat_template_sha256": seen.get("chat_template_sha256"),
                   "context_tokens_asked": request["server"].get("context_tokens"), "context_tokens_seen": seen.get("context_tokens_for_the_agent"), "slots": seen.get("slots"),
                   "gpu_layers_offloaded": seen.get("gpu_layers_offloaded"), "prompt_cache": True if managed else None},
        # They decide speed, and with it how many tasks run out of time.
        "machine": {**{name: machine.get(name) for name in ("system", "architecture", "cpus", "chip", "gpus", "visible_gpus")}, "docker_architecture": docker.get("architecture"), "docker_emulated": docker.get("emulated")},
        "sampler": {"asked": settings, "seed": request.get("seed", lane.SEED), "set_by": set_by, "seen_in_the_servers_log": shown,
                    "sent_by_the_agent": _different(sent for gate in gates for sent in gate["sampler_sent"])},
        "reasoning": {"asked": lane.THINKING_REQUESTED[thinking], "set_by": "server_default" if thinking is None else set_by, "template_has_a_switch": seen.get("thinking_switch"),
                      "prompt_without_switch": seen.get("prompt_without_switch"), "effort_sent_by_the_agent": _different(effort for gate in gates for effort in gate["reasoning_effort_sent"]),
                      "obeyed_by_the_model": None,
                      # Whether an agent sends the model's earlier thinking back with the history. It changes the prompt's length.
                      "earlier_reasoning_by_the_agents_source": own["earlier_reasoning"],
                      "earlier_replies_sent": max((gate["earlier_replies"] for gate in gates), default=None), "earlier_replies_sent_with_reasoning": max((gate["earlier_replies_with_reasoning"] for gate in gates), default=None)},
        "context": {"summarizes_below_free_tokens": room + limits["output_tokens_per_reply"] if own["room_beside_one_reply"] else room,  # of the server's whole context
                     "summaries": None if pending else _total(tries, "context_summaries"), "reply_limit_asked": limits["output_tokens_per_reply"],
                    "reply_limits_sent": _different(limit for gate in gates for limit in gate["reply_limit_sent"])},
        "turns": {"limit": limits.get("turns_per_task"), "taken": None if pending else _total(tries, "turns")},
        "retries": {"by_harbor": 0, "by_the_agent_in_a_row_at_most": own["own_retries_in_a_row_at_most"], "failed_replies": None if pending else _total(tries, "failed_replies"),
                    "ended_tries_per_trial_at_most": max_tries, "after_an_ending_without_a_grade": "again_once_if_the_model_never_answered", "after_an_interruption": "again_from_scratch",
                    "tries_started": len(tries) + pending + summary["interrupted_tries"] - sum(bool(row.get("interrupted")) for row in set_aside),
                    "interrupted_tries": summary["interrupted_tries"], "cut_short_after_replies": summary["cut_short_after_replies"]},
        "network": {"internet": "open", "private_addresses": "refused", "guard_sha256": identity["guard_sha256"],
                    # The guard owns the network of the agent's container only.
                    **({"tests_container": "its_own_without_the_guard", "private_addresses_for_the_tests": "not_refused"} if apart else {}),
                    "model_route": "gate_and_relay" if own["goes_on_after_its_deadline"] else "from_harbors_process", "relay_sha256": identity.get("relay_sha256"),
                    # An agent in the container can go on after its deadline. Then only the gate's own times show that it
                    # was handed nothing of the model while its work was tested. For an agent in Harbor's process nobody looks.
                    "replies_during_the_tests": _during_the_tests(tries) if own["goes_on_after_its_deadline"] else None},
        "load": {"tasks_at_once": 1, "slots": seen.get("slots"), "another_benchmark_at_the_start": other_benchmark,
                 "other_model_servers_looked_for": None if other_benchmark is None else managed}}
