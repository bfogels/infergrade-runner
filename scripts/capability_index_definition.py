"""The capability index as data: its categories, the benchmarks that count in each, and what every tier asks.

One file for each version of the index, in runtime/capability_index/. A version is replaced by a new file, never
edited, so a report always names a definition that still exists. `load()` reads and checks one; `tables()` gives
it in the shape the index run works with. Nothing here runs a benchmark.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "runtime/capability_index"
CURRENT = "capability-index-v1.0-candidate.4"
SCHEMA = "infergrade.capability_index_definition.experimental_v1"
ROLES = ("counted", "diagnostic")  # a diagnostic is asked and shown, and never part of the number
_NAMES = {"reply_limit_tokens": "reply", "context_tokens": "context"}  # written out in the file, short in the code


class DefinitionError(ValueError):
    pass


def load(index: str = CURRENT) -> Dict[str, Any]:
    path = FOLDER / (index + ".json")
    if not path.is_file():
        raise DefinitionError("there is no definition of %s in %s" % (index, FOLDER))
    text = path.read_bytes()
    definition = json.loads(text)
    problem = problem_in(definition, index)
    if problem:
        raise DefinitionError("%s: %s" % (path.name, problem))
    definition["sha256"] = hashlib.sha256(text).hexdigest()
    return definition


def problem_in(definition: Mapping[str, Any], index: str) -> str:
    """Why this is not a usable definition, or an empty string. Every name used has to be defined in the same file."""
    if definition.get("schema_version") != SCHEMA or definition.get("index") != index:
        return "it is not the definition of %s in the format %s" % (index, SCHEMA)
    categories = [one["id"] for one in definition["categories"]]
    components = definition["components"]
    for name, one in components.items():
        if one["category"] not in categories:
            return "%s is in the category %s, which the index does not have" % (name, one["category"])
        if one["role"] not in ROLES or (one["role"] == "diagnostic") != bool(one.get("why_diagnostic")):
            return "%s has to be counted, or a diagnostic with the reason why" % name
        if not one.get("measures"):
            return "%s does not say what it measures" % name
    asked = {name for tier in definition["tiers"].values() for name in tier["panels"]} | set(definition["on_request"])
    for name in sorted(asked | set(definition["run_order"])):
        if name not in components:
            return "%s is asked and is not a component" % name
    for name in components:
        if name not in asked or name not in definition["run_order"]:
            return "%s is in no tier and not on request, or has no place in the run order" % name
    for name in definition["on_request"]:
        if any(name in tier["panels"] for tier in definition["tiers"].values()):
            return "%s is both in a tier and on request" % name
    needs = [name for name, one in components.items() if one.get("needs_customer")]
    customer = definition.get("customer") or {}
    if needs and not all(customer.get(key) for key in ("model", "context_tokens", "threads", "memory_gb", "why")):
        return "%s needs a customer model, and the definition has to name it with its context, threads, memory and the reason for it" % needs[0]
    for name, one in components.items():
        if "floor_from_panel" in one and one.get("floor_by_panel"):
            return "%s takes its floor from the panel and names floors by panel as well" % name
    for one in definition["categories"]:
        counted = [name for name, spec in components.items() if spec["category"] == one["id"] and spec["role"] == "counted"]
        if bool(counted) == bool(one.get("no_counted_component")):
            return "the category %s needs a counted component, or the reason why it has none" % one["id"]
    return ""


def tables(definition: Mapping[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, str]], Dict[str, str],
                                                    Tuple[str, ...], Dict[str, str], Dict[str, List[str]]]:
    """Components, the panels of each tier, the fixed panel of what runs only on request, the run order, the categories'
    names, and for a category without a counted component the reason."""
    components: Dict[str, Dict[str, Any]] = {}
    for name, one in definition["components"].items():
        spec = {_NAMES.get(key, key): value for key, value in one.items() if key != "role"}
        if one["role"] == "diagnostic":
            spec["diagnostic"] = True
        if "floor_strata" in spec:
            spec["floor_strata"] = tuple(spec["floor_strata"])
        components[name] = spec
    return (components, {name: dict(tier["panels"]) for name, tier in definition["tiers"].items()},
            {name: one["panel"] for name, one in definition["on_request"].items() if "panel" in one}, tuple(definition["run_order"]),
            {one["id"]: one["name"] for one in definition["categories"]},
            {one["id"]: [one["no_counted_component"]] for one in definition["categories"] if one.get("no_counted_component")})


def described(definition: Mapping[str, Any]) -> str:
    """The index as a tree: categories, their components, and the panel each tier asks."""
    lines = ["%s (%s)" % (definition["index"], definition["state"]), "  " + definition["what_it_answers"], "  " + definition["aggregation"], ""]
    for category in definition["categories"]:
        lines.append("%s: %s" % (category["name"], category["question"]))
        for name, one in definition["components"].items():
            if one["category"] != category["id"]:
                continue
            where = ", ".join("%s %s" % (tier, spec["panels"][name]) for tier, spec in definition["tiers"].items() if name in spec["panels"]) \
                or "on request, %s" % definition["on_request"][name]["flag"]
            lines.append("  %-18s %s%s" % (one["name"], one["role"], ": " + one["why_diagnostic"] if one["role"] == "diagnostic" else ""))
            lines.append("  %-18s %s" % ("", one["measures"]))
            lines.append("  %-18s %s" % ("", where))
        if category.get("no_counted_component"):
            lines.append("  no counted component: %s" % category["no_counted_component"])
        lines.append("")
    customer = definition.get("customer")
    if customer:
        needs = ", ".join(one["name"] for one in definition["components"].values() if one.get("needs_customer"))
        lines += ["The customer of %s: %s, on the processor with %d threads, a context of %s tokens, about %d GB of memory." % (
            needs, customer["model"], customer["threads"], format(customer["context_tokens"], ","), customer["memory_gb"]), "  " + customer["why"], ""]
    lines += ["A benchmark is taken in when:"] + ["  - " + rule for rule in definition["admission"]] + ["", "It is retired: " + definition["retirement"]]
    return "\n".join(lines)
