"""The conditions of one agent run in one place, so that two runs can be compared field by field.

Every field says what was asked for or what was seen, never both in one word. None means unknown or not observed. It
never means zero, "off" or "as asked". Nothing here is a grade, and nothing here makes a run eligible for a ranking.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from . import agent_pi, public_harness as lane

VERSION = "infergrade.agent_protocol.experimental_v1"
# What each agent does by itself. Read in the pinned source, not seen in a run.
_AGENTS = {"terminus-2": {"runs": "in_harbors_process", "installed": "part_of_the_pinned_harbor", "dependencies_pinned": True, "sampler_sent_by_the_agent": True,
                          "own_retries_in_a_row_at_most": None, "summarizes_below_free_tokens": 8000, "earlier_reasoning": "dropped", "goes_on_after_its_deadline": False},
           agent_pi.NAME: {"runs": "in_the_tasks_container", "installed": "by_harbor_from_npm_for_every_task", "dependencies_pinned": False, "sampler_sent_by_the_agent": False,
                           "own_retries_in_a_row_at_most": agent_pi.OWN_RETRIES, "summarizes_below_free_tokens": agent_pi.SUMMARY_ROOM, "earlier_reasoning": None, "goes_on_after_its_deadline": True}}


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
    seen = [agent_pi.replies_during_the_tests(row["gate"]) if row.get("gate") else None for row in tries if row.get("agent_started") is not False]
    return True if True in seen else None if None in seen or not seen else False


def record(request: Mapping[str, Any], agent: Mapping[str, str], tasks: List[Mapping[str, Any]], pins: Mapping[str, Any], identity: Mapping[str, Any], server: Optional[Mapping[str, Any]],
           rows: List[Mapping[str, Any]], set_aside: List[Mapping[str, Any]], max_tries: int) -> Dict[str, Any]:
    seen, limits, managed = server or {}, request["limits"], request["server"]["mode"] == "managed"
    tries, own = [*rows, *set_aside], _AGENTS[agent["name"]]
    gates = [row["gate"] for row in tries if row.get("gate")]
    settings = lane.sampler({"protocol": request["protocol"], **({"sampler": request["sampler"]} if "sampler" in request else {})})
    set_by = "each_request" if own["sampler_sent_by_the_agent"] else "server_default"
    # A graded try is only kept if every reply in the server's log shows this sampler. An attached server has no log.
    proven = any(row["status"] == "graded" and row.get("server_output_tokens") for row in rows)
    multiplier = limits["time_multiplier"]
    return {
        "record_version": VERSION, "rehearsal": bool(identity.get("rehearsal")), "for_rankings": False,
        "benchmark": {"name": pins["benchmark"], "repository": pins["source"]["repository"], "commit": pins["source"]["commit"], "tasks_sha256": identity["tasks_sha256"], "changed_by_runner": [],
                      "tasks": [{"name": task["name"], "digest": task["digest"], "image": task["image"], "image_digest": task["image_digest"], "cpus": task["cpus"], "memory_mb": task["memory_mb"],
                                 "agent_deadline_seconds": task["agent_seconds"] * multiplier, "tests_deadline_seconds": task["verifier_seconds"]} for task in tasks]},
        "harness": {"name": "harbor", "installed": identity["harness"], "retries": 0},
        "agent": {"name": agent["name"], "version_asked": agent["version"],
                  # Harbor repeats the version of an installed agent that it was asked for. That is not a look at the program.
                  "version_seen": agent["version"] if own["installed"].startswith("part_of") and any(row.get("agent_started") for row in rows) else None,
                  **{name: own[name] for name in ("runs", "installed", "dependencies_pinned")}, "prompt_changed_by_runner": False,
                  "client_seen": _different(client for gate in gates for client in gate["client"]),
                  "system_prompts_seen": _different(digest for gate in gates for digest in gate["system_sha256"]), "tool_lists_seen": _different(digest for gate in gates for digest in gate["tools_sha256"])},
        "model": {"label": request["model"]["label"], "sha256": request["model"].get("sha256"), "name_the_agent_sees": request.get("agent", {}).get("shown_model_name", request["model"]["label"] if managed else None)},
        "engine": {"mode": request["server"]["mode"], "build": seen.get("build"), "binary_sha256": request["server"].get("binary_sha256"), "chat_template_sha256": seen.get("chat_template_sha256"),
                   "context_tokens_asked": request["server"].get("context_tokens"), "context_tokens_seen": seen.get("context_tokens_per_slot"), "slots": seen.get("slots"),
                   "gpu_layers_offloaded": seen.get("gpu_layers_offloaded"), "prompt_cache": True if managed else None},
        "sampler": {"asked": settings, "seed": request.get("seed", lane.SEED), "set_by": set_by, "seen_in_the_servers_log": True if managed and proven else None,
                    "sent_by_the_agent": _different(sent for gate in gates for sent in gate["sampler_sent"])},
        "reasoning": {"asked": lane.THINKING_REQUESTED[lane.PROTOCOLS[request["protocol"]]["thinking"]], "set_by": set_by, "template_has_a_switch": seen.get("thinking_switch"),
                      "prompt_without_switch": seen.get("prompt_without_switch"), "effort_sent_by_the_agent": _different(effort for gate in gates for effort in gate["reasoning_effort_sent"]),
                      "obeyed_by_the_model": None,
                      # Whether an agent sends the model's earlier thinking back with the history. It changes the prompt's length.
                      "earlier_reasoning_by_the_agents_source": own["earlier_reasoning"],
                      "earlier_replies_sent": max((gate["earlier_replies"] for gate in gates), default=None), "earlier_replies_sent_with_reasoning": max((gate["earlier_replies_with_reasoning"] for gate in gates), default=None)},
        "context": {"summarizes_below_free_tokens": own["summarizes_below_free_tokens"], "summaries": _total(tries, "context_summaries"), "reply_limit_asked": limits["output_tokens_per_reply"],
                    "reply_limits_sent": _different(limit for gate in gates for limit in gate["reply_limit_sent"])},
        "turns": {"limit": limits.get("turns_per_task"), "taken": _total(tries, "turns")},
        "retries": {"by_harbor": 0, "by_the_agent_in_a_row_at_most": own["own_retries_in_a_row_at_most"], "failed_replies": _total(tries, "failed_replies"),
                    "tries_per_trial_at_most": max_tries, "second_try": "only_if_the_model_never_answered"},
        "network": {"internet": "open", "private_addresses": "refused", "guard_sha256": identity["guard_sha256"],
                    "model_route": "gate_and_relay" if own["goes_on_after_its_deadline"] else "from_harbors_process", "relay_sha256": identity.get("relay_sha256"),
                    # An agent in the container can go on after its deadline. Then only the gate's own times show that it
                    # got nothing from the model while its work was tested. For an agent in Harbor's process nobody looks.
                    "replies_during_the_tests": _during_the_tests(tries) if own["goes_on_after_its_deadline"] else None},
        "load": {"tasks_at_once": 1, "slots": seen.get("slots"), "another_benchmark_at_the_start": False}}
