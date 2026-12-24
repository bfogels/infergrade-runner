"""The capability index as data: its categories, the benchmarks that count in each, and what every tier asks.

One file for each version of the index, in runtime/capability_index/. A version is replaced by a new file, never
edited, so a report always names a definition that still exists. `load()` reads and checks one; `tables()` gives
it in the shape the index run works with. Nothing here runs a benchmark.

What a file can say beyond the list of benchmarks, so that replacing a benchmark is a new file and not new code:
a tier may leave a counted benchmark out; a benchmark may be graded by running the model's programs (`model_code`,
which is always a sandbox); it may take its floor from its panel; it may say in words what scores its floor
(`without_the_skill`) and how published numbers of it were made (`published_differs`); it may report a second
number beside the one that counts (`also_reported`); what runs only on request has one panel or a choice of
several; and `citation_count` holds how many current model cards cite each one, with the date of the count.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Mapping, Tuple

from .paths import runner_root

ROOT = runner_root()  # the checkout, or what an installed Runner carries in its place
FOLDER = ROOT / "runtime/capability_index"
CURRENT = "capability-index-v1.0-candidate.5"
SCHEMA = "infergrade.capability_index_definition.experimental_v1"
ROLES = ("counted", "diagnostic")  # a diagnostic is asked and shown, and never part of the number
_NAMES = {"reply_limit_tokens": "reply", "context_tokens": "context"}  # written out in the file, short in the code
IN_A_SANDBOX = "runs_in_a_sandbox"  # the lane's word. The index never asks for the model's programs to run on the open machine
GUESSING = "guessing"  # what scores a floor, where a benchmark says nothing else
# Words that the definitions up to candidate.4 left to the code. A later definition says them itself, for each benchmark.
_BEFORE = {"without_the_skill": {"mrcr": "repeating any one of the eight answers", "bfcl_single": "never calling a tool", "tau2_retail": "doing nothing at all"},
           "published_differs": {"ifbench": "IFBench's authors run at temperature 0",
                                 "mmlu_pro": "Inspect's MMLU-Pro uses no worked examples and another answer reader than the benchmark's authors"}}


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
    for name, one in definition["on_request"].items():
        if "panel" in one and "panels" in one:
            return "%s runs on request with one panel or with a choice of several, not both" % name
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
        if ("floor_from_panel" in one or "floor_share_from_panel" in one) and one.get("floor_by_panel"):
            return "%s takes its floor from the panel and names floors by panel as well" % name
        if "floor_from_panel" in one and "floor_share_from_panel" in one:
            return "%s takes its floor from the panel in two ways" % name
        if one.get("model_code", IN_A_SANDBOX) != IN_A_SANDBOX:  # grading runs programs that the model wrote
            return "%s may run the model's programs in a sandbox and nowhere else: model_code can only be %s" % (name, IN_A_SANDBOX)
    for tier, spec in definition["tiers"].items():
        if not any(components[name]["role"] == "counted" for name in spec["panels"]):
            return "the tier %s asks no counted component, so it has no index" % tier
    flags = [one.get("flag") for one in definition["on_request"].values()]
    for name, one in definition["on_request"].items():
        shape = r"--[a-z]+(-[a-z]+)*" if "panel" in one else r"--[a-z]+(-[a-z]+)* [A-Z]+" if "panels" in one else None  # a switch, or an option that takes the choice
        if shape and not re.fullmatch(shape, str(one.get("flag"))) or flags.count(one.get("flag")) != 1:
            return "%s runs on request, and needs a flag of its own such as --tool-use-diagnostic" % name
    count = definition.get("citation_count")
    if count is not None:
        for name in count["cited_by"]:
            if name not in components:
                return "citation_count names %s, which is not a component" % name
        for name, one in components.items():
            said = [cited_line(count, name)] if name in count["cited_by"] else []
            if one.get("cited_in_2026_cards") != said:
                return "%s does not say what citation_count says about it: %s" % (name, said[0] if said else "nothing")
    for one in definition["categories"]:
        counted = [name for name, spec in components.items() if spec["category"] == one["id"] and spec["role"] == "counted"]
        if bool(counted) == bool(one.get("no_counted_component")):
            return "the category %s needs a counted component, or the reason why it has none" % one["id"]
    return ""


def cited_line(count: Mapping[str, Any], name: str) -> str:
    """One benchmark's line of the count of model cards, as a component carries it."""
    return "%s: %d of %d %s" % (count["counted_on"], count["cited_by"][name], count["releases"], count["of"])


def tables(definition: Mapping[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, str]], Dict[str, str],
                                                    Tuple[str, ...], Dict[str, str], Dict[str, List[str]]]:
    """Components, the panels of each tier, the fixed panel of what runs only on request, the run order, the categories'
    names, and for a category without a counted component the reason."""
    components: Dict[str, Dict[str, Any]] = {}
    earlier = {key: words for key, words in _BEFORE.items() if not any(key in one for one in definition["components"].values())}
    for name, one in definition["components"].items():
        spec = {_NAMES.get(key, key): value for key, value in one.items() if key != "role"}
        spec.update({key: words[name] for key, words in earlier.items() if name in words})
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
                or "on request, %s%s" % (definition["on_request"][name]["flag"], " (%s)" % ", ".join(definition["on_request"][name]["panels"]) if "panels" in definition["on_request"][name] else "")
            lines.append("  %-18s %s%s" % (one["name"], one["role"], ": " + one["why_diagnostic"] if one["role"] == "diagnostic" else ""))
            lines.append("  %-18s %s" % ("", one["measures"]))
            lines.append("  %-18s %s" % ("", where))
            if "citation_count" in definition and one.get("cited_in_2026_cards"):
                lines.append("  %-18s cited in model cards, %s" % ("", one["cited_in_2026_cards"][0]))
        if category.get("no_counted_component"):
            lines.append("  no counted component: %s" % category["no_counted_component"])
        lines.append("")
    for tier, spec in definition["tiers"].items():
        lines.append("Tier %s: %s" % (tier, spec["for"]))
        left = left_out_by(definition, tier)
        if left:
            lines.append("  counted and not asked in this tier: %s" % ", ".join(definition["components"][name]["name"] for name in left))
    lines.append("")
    customer = definition.get("customer")
    if customer:
        needs = ", ".join(one["name"] for one in definition["components"].values() if one.get("needs_customer"))
        lines += ["The customer of %s: %s, on the processor with %d threads, a context of %s tokens, about %d GB of memory." % (
            needs, customer["model"], customer["threads"], format(customer["context_tokens"], ","), customer["memory_gb"]), "  " + customer["why"], ""]
    lines += ["A benchmark is taken in when:"] + ["  - " + rule for rule in definition["admission"]] + ["", "It is retired: " + definition["retirement"]]
    return "\n".join(lines)


def left_out_by(definition: Mapping[str, Any], tier: str) -> List[str]:
    """The counted components that another tier asks and this one does not. With any, the tier's index is an estimate."""
    panels = (definition["tiers"].get(tier) or {}).get("panels", {})
    return [name for name, one in definition["components"].items() if one["role"] == "counted" and name not in panels
            and any(name in other["panels"] for other in definition["tiers"].values())]
