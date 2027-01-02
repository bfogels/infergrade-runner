"""Experimental: what two definitions of the capability index differ in, and what a saved run is worth under another one.

  infergrade capability-index migrate --from candidate.16 --to v0.2
  infergrade capability-index migrate RUN --to v0.2 --tier-name complete

The first compares two definition files benchmark by benchmark: the same measurement, changed and in what, added, removed, moved
between tiers, or counted where it was only shown. The second says of each benchmark of a run whether a run made now under the other
definition would be the same measurement, and names the smallest set of benchmarks to run so that nothing is missing, with a time
from that run's own times. It reads files and prints. It asks no model and changes no run.

What makes two runs one measurement is not decided here. It is `capability_index_batches.setup_of`, by which `pool` works: the model
file, sampler, reply limits, context, harness, scoring version, server build and customer. No name of a tier or an index is in it,
so a measurement survives a rename of either. `settings` below is the part of it that a definition decides, before any run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import capability_index_batches as batches, capability_index_definition as definition, public_harness as lane, public_harness_scoring as scoring
from .atomic_json import write_json_atomic

VERSION = "infergrade.capability_index_migration.experimental_1"
SAME, CHANGED, ADDED, REMOVED = "same", "changed", "added", "removed"
# What a component's entry says, by what a difference in it does. A key that is in none of these is reported as a change: a definition
# can learn something new, and this command must not call that nothing.
ASKED = {"reply_limit_tokens", "reply_limit_escalates_to", "context_tokens", "harness", "metric", "model_code", "needs_customer", "turns", "benchmark",
         "one_at_a_time", "clustered", "continuous", "conversations", "agent"}  # read by `settings`
COUNTING = {"role": "role", "category": "category", "counted_from_questions": "counts from this many questions on"}
RECORDED = "asked_with"  # compared on its own: older files do not have it
FLOOR = {"floor", "floor_by_panel", "floor_from_panel", "floor_share_from_panel", "floor_strata"}  # stands beside a score, and is no part of the index
WORDS = {"name", "measures", "note", "published_differs", "without_the_skill", "why_diagnostic", "path_to_counted", "cited_in_2026_cards", "shown_below_that_because", "unit",
         "tokens_guess", "tokens_guess_is_a_guess", "test_seconds_guess", "replies_per_item", "time_budget_hours", "free_disk_gb", "no_limit_curve", "also_reported"}
NOT_RECORDED = "not recorded"


def full_name(word: str) -> str:
    """candidate.15 and v0.1 are short for the names of their files."""
    return "capability-index-v1.0-" + word if word.startswith("candidate.") else "capability-index-" + word if word.startswith("v") else word


# Two definitions ------------------------------------------------------------------------------------

def settings(found: Mapping[str, Any], name: str, panel: str, tier: Optional[str]) -> Dict[str, Any]:
    """What a definition decides of how one benchmark is asked and graded in a tier. Two that are equal are one measurement, as far as
    the files say. How many are asked at once, time budgets and guesses are not in it: they change how long a run takes."""
    one = found["components"][name]
    limits = definition.ladder(found, name, tier or "")
    rule = (((found.get("reply_limits") or {}).get("by_tier") or {}).get(tier) or {}).get("sampling_on_card")
    customer = found.get("customer") or {}
    return {"questions": panel, "reply limits": limits, "reasoning effort": (found.get("reasoning") or {}).get("asked_at") or "the template's default",
            "asked once with the last limit where the cards hold it": bool(tier and len(limits) > 1 and not one.get("one_at_a_time") and definition.one_limit(found, tier)),
            "context": one.get("context_tokens"), "harness": one["harness"], "metric": one.get("metric"), "programs of the model": one.get("model_code"),
            "samples on the card with any sampler": rule == definition.WHERE_IT_WORKS,
            "customer": {key: customer.get(key) for key in ("model", "context_tokens", "threads")} if one.get("needs_customer") else None,
            "turns": one.get("turns"), "mode": found["protocol"],
            "kind": sorted(key for key in ("clustered", "continuous", "conversations", "agent") if one.get(key))}


def measurement_id(held: Mapping[str, Any]) -> str:
    """A name for one measurement by what it asks, whatever its tier and index are called."""
    return batches.digest(held)[:16]


def questions(panel: str) -> Optional[int]:
    try:
        return len(lane.load_panel(panel)["item_ids"])
    except (lane.HarnessError, KeyError, OSError):  # an agent's tasks, or a panel that this copy does not have
        return None


def weights(found: Mapping[str, Any], tier: str) -> Dict[str, float]:
    """The share of each benchmark in the tier's index: categories weigh the same, and so do the benchmarks inside one."""
    groups: Dict[str, List[str]] = {}
    for name, panel in found["tiers"][tier]["panels"].items():
        one = found["components"][name]
        if one["role"] == "counted" and not (one.get("counted_from_questions") and (questions(panel) or 0) < one["counted_from_questions"]):
            groups.setdefault(one["category"], []).append(name)
    return {name: 1 / len(groups) / len(names) for names in groups.values() for name in names}


def pairs(old: Mapping[str, Any], new: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    """For each tier of the new definition the tier of the old one that it goes on from: the one that asks the same, or the one of its name
    where both have the same names. None for a tier that has no such one."""
    found: Dict[str, Optional[str]] = {tier: None for tier in new["tiers"]}
    for tier in old["tiers"]:
        here = definition.same_tier(old, tier, new)
        if here:
            found[here] = tier
    return found


def described_anew(old: Mapping[str, Any], new: Mapping[str, Any], name: str) -> bool:
    """Whether a benchmark's note says something else, apart from the names of the tiers. A setting that a file holds in words alone shows only here."""
    tiers = re.compile(r"\b(%s)\b" % "|".join(dict.fromkeys([*old["tiers"], *new["tiers"], *named(old, old["tiers"]), *named(new, new["tiers"])])), re.IGNORECASE)
    first, second = (tiers.sub("one", one["components"][name].get("note", "")) for one in (old, new))
    return first != second


def where(found: Mapping[str, Any], name: str) -> List[str]:
    return [tier for tier, one in found["tiers"].items() if name in one["panels"]] or (["on request"] if name in found["on_request"] else [])


def named(found: Mapping[str, Any], tiers: Sequence[str]) -> List[str]:
    return [definition.tier_name(found, tier) for tier in tiers]


def differences(one: Mapping[str, Any], other: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [{"what": key, "from": one.get(key), "to": other.get(key)} for key in dict.fromkeys([*one, *other]) if one.get(key) != other.get(key)]


def diff(old: Mapping[str, Any], new: Mapping[str, Any]) -> Dict[str, Any]:
    """What the new definition does with every benchmark of either, and with each tier's index."""
    tiers = pairs(old, new)
    rows: List[Dict[str, Any]] = []
    for name in dict.fromkeys([*new["components"], *old["components"]]):
        mine, theirs = new["components"].get(name), old["components"].get(name)
        row: Dict[str, Any] = {"component": name, "name": (mine or theirs)["name"], "where": {"from": named(old, where(old, name)), "to": named(new, where(new, name))}, "tiers": []}
        rows.append(row)
        if mine is None or theirs is None:
            row["status"] = REMOVED if mine is None else ADDED
            continue
        changed: List[Dict[str, Any]] = []
        for tier, before in tiers.items():
            now, then = new["tiers"][tier]["panels"].get(name), (old["tiers"].get(before) or {}).get("panels", {}).get(name)
            if not now and not then:
                continue
            part: Dict[str, Any] = {"tier": tier, "name": definition.tier_name(new, tier), "from_tier": before, "status": SAME if now and then else ADDED if now else REMOVED, "changed": []}
            if now:
                part["measurement"] = measurement_id(settings(new, name, now, tier))
            if now and then:
                part["changed"] = differences(settings(old, name, then, before), settings(new, name, now, tier))
                part["status"] = CHANGED if part["changed"] else SAME
            row["tiers"].append(part)
        if not row["tiers"]:  # only on request in both: its limits, context and harness, without a tier
            changed += differences(settings(old, name, "", None), settings(new, name, "", None))
        changed += [{"what": words, "from": theirs.get(key), "to": mine.get(key)} for key, words in COUNTING.items() if theirs.get(key) != mine.get(key)]
        # What the files record of the harness. Where only one does, nothing follows from it: the run's own record decides.
        held = [one.get(RECORDED) for one in (theirs, mine)]
        if all(held):
            changed += differences(*held)
        row["harness_recorded"] = [bool(one) for one in held]
        differing = [key for key in dict.fromkeys([*theirs, *mine]) if theirs.get(key) != mine.get(key)]
        changed += [{"what": key, "from": theirs.get(key), "to": mine.get(key)} for key in differing if key not in ASKED | set(COUNTING) | {RECORDED} | FLOOR | WORDS]
        row["changed"], row["described_anew"], row["floor_changed"] = changed, described_anew(old, new, name), any(key in FLOOR for key in differing)
        row["status"] = CHANGED if changed or any(part["status"] == CHANGED for part in row["tiers"]) else SAME
    by_name = {row["component"]: row for row in rows}
    numbers = []
    for tier, before in tiers.items():
        if not before:
            numbers.append({"tier": tier, "from_tier": None, "same_number": False, "why": ["%s asks no tier like it" % old["index"]], "only_in_words": []})
            continue
        one, other, why = weights(old, before), weights(new, tier), []
        if one != other:
            why = ["%s: weight %.0f%% before, %.0f%% now" % (by_name[name]["name"], 100 * one.get(name, 0), 100 * other.get(name, 0))
                   for name in dict.fromkeys([*other, *one]) if one.get(name) != other.get(name)]
        for name in other:
            row = by_name[name]
            part = next((part for part in row["tiers"] if part["tier"] == tier), None)
            told = [change["what"] for change in [*(part or {}).get("changed", ()), *row.get("changed", ())] if change["what"] not in COUNTING.values()]
            if name in one and told:
                why.append("%s: other %s" % (row["name"], ", ".join(dict.fromkeys(told))))
        # A benchmark whose harness setting neither file holds as data, and whose words changed: nothing here can say that it is the same.
        unsure = [by_name[name]["name"] for name in other if by_name[name].get("described_anew") and not all(by_name[name]["harness_recorded"])]
        numbers.append({"tier": tier, "from_tier": before, "same_number": False if why else None if unsure else True, "why": why, "only_in_words": unsure})
    for one in numbers:  # the id is what is stored and sent, the name what a person reads. Either can change without the other
        one["no_longer_shown"] = [row["name"] for row in rows for part in row["tiers"] if part["tier"] == one["tier"] and one["from_tier"] and part["status"] == REMOVED
                                  and old["components"][row["component"]]["role"] != "counted"]
        one.update(name=definition.tier_name(new, one["tier"]), from_name=one["from_tier"] and definition.tier_name(old, one["from_tier"]))
    said = {key: text for key, text in new.get("changes", {}).items() if key not in old.get("changes", {})}
    return {"version": VERSION, "from": {"index": old["index"], "sha256": old["sha256"]}, "to": {"index": new["index"], "sha256": new["sha256"]},
            "tiers": tiers, "tiers_without_a_counterpart": [tier for tier in old["tiers"] if tier not in tiers.values()], "benchmarks": rows, "indexes": numbers, "says_of_itself": said}


# One run under another definition -------------------------------------------------------------------

def limits_now(found: Mapping[str, Any], name: str, tier: str) -> List[List[int]]:
    """The reply limits that a run of this tier can ask a benchmark with: its list, or the last one alone where it asks once."""
    held = settings(found, name, "", tier)
    return [held["reply limits"]] + ([held["reply limits"][-1:]] if held["asked once with the last limit where the cards hold it"] else [])


def not_the_same(index: Any, name: str, row: Mapping[str, Any], identity: Mapping[str, Any], setup: Mapping[str, Any], tier: str) -> List[Dict[str, Any]]:
    """In what this row is another measurement than one that this Runner would make now in this tier. Empty where `pool` would take the two
    together. `index` is the index run's module, working by the new definition."""
    found, spec = index.DEFINITION, index.DEFINITION["components"][name]
    panel = found["tiers"][tier]["panels"][name]
    told: List[Dict[str, Any]] = []

    def check(what: str, was: Any, now: Any, fits: Optional[bool] = None) -> None:
        if (was != now) if fits is None else not fits:
            told.append({"what": what, "was": NOT_RECORDED if was is None else was, "now": now})

    asked, now = batches.limits_path(identity), limits_now(found, name, tier)
    check("reply limits", asked, now[0], asked in now)
    if definition.asks_once(found, tier) and asked in now:  # otherwise the limits already say that it is another measurement
        # As `pool` reads it: a run of an earlier index that shared one queue, or had another context for a question.
        check("asked", batches.way_asked(identity.get("one_queue"), setup), "by itself")
        check("context", (identity.get("server") or {}).get("context_tokens"), index.place_context(name, now[0][-1], lane.load_panel(panel)))
    if found.get("reasoning"):
        wanted = index.level_of(setup) or index.asked_to_think(next((one for one in index.MODELS.values() if one["sha256"] == setup["model"].get("sha256")), {"label": "", "sampler": {}}), None)["thinking"]["level"]
        check("reasoning", index.level_of(setup), wanted)
    check("mode", identity.get("protocol") or setup.get("protocol"), found["protocol"])
    if spec.get("context_tokens") and not definition.asks_once(found, tier):
        check("context", (identity.get("server") or {}).get("context_tokens"), spec["context_tokens"])
    held = {**(spec.get(RECORDED) or {})}  # what the definition says, and otherwise what this Runner would do
    lock = lane._load(definition.ROOT / "runtime/public_harness/harnesses.json")["harnesses"][spec["harness"]]["lock_sha256"]
    check("harness", (identity.get("harness") or {}).get("lock_sha256"), held.get("harness_lock_sha256", lock))
    check("scoring version", (identity.get("runner") or {}).get("scoring_version"), held.get("scoring_version", scoring.version(lane.load_panel(panel)["benchmark"])))
    if "reasoning_history" in held:
        check("the model's own earlier reasoning", batches.history_sent(row.get("reasoning_history") or {}), held["reasoning_history"])
    runtime = batches.runtime_of(identity, setup)
    if runtime != batches.CUSTOM_SERVER:  # a server of one's own has to be named again, and is then the same file
        check("server build", batches.build_of(runtime), batches.build_of(index.RUNTIMES["cuda"]))
    counts = (row.get("sampling") or {}).get("counts_as")
    check("sampling", counts, batches.AS_THE_PROCESSOR, counts == batches.AS_THE_PROCESSOR or settings(found, name, panel, tier)["samples on the card with any sampler"] and counts is not None)
    if spec.get("needs_customer"):
        customer = index.MODELS[index.CUSTOMER["model"]]
        check("customer", setup.get("customer"), {"label": customer["label"], "sha256": customer["sha256"], "context_tokens": index.CUSTOMER["context_tokens"], "threads": index.CUSTOMER["threads"]})
    return told


def worth(index: Any, folder: Path, tier: Optional[str]) -> Dict[str, Any]:
    """What the run in this folder is worth under the definition that `index` works by, and what is left to ask. Reads only."""
    summary = index.read_run(folder)
    setup, found = summary["setup"], index.DEFINITION
    tier = tier or (setup["tier"] if setup["tier"] in index.TIERS else definition.first_tier(found))
    first = definition.first_tier(found)
    rows = {row["component"]: row for row in summary["components"]}
    plan, carried, whole, parts = batches.plan(index.TIERS, found.get("batches")), [], [], {}
    for name in sorted(index.TIERS[tier], key=index.RUN_ORDER.index):
        panel, row = index.TIERS[tier][name], rows.get(name)
        asks = index.size_of(name, panel)
        one: Dict[str, Any] = {"component": name, "name": index.COMPONENTS[name]["name"], "questions": asks, "score": row and row["score"], "held": 0, "differs_in": [], "to_ask": asks, "seconds": None}
        carried.append(one)
        if row is None or row["score"] is None:
            one["state"] = "not asked in this run" if row is None or row["state"] == "not_run" else "without a score: %s" % (row.get("problem") or index.in_words(row) or row["state"])
            whole.append(one)
            continue
        report = json.loads((folder / "runs" / name / "report.json").read_text(encoding="utf-8"))
        one["held"] = len(index.asked_by_both(name, row["panel"], panel))
        one["differs_in"] = not_the_same(index, name, row, report.get("identity") or {}, setup, tier)
        # The seconds of a question on this machine, every asking of it included. A larger last limit can only add to them.
        each = row["wall_seconds"] / row["answered"] if row.get("wall_seconds") and row.get("answered") else None
        one["at_least"] = bool(row.get("reply_limits_count_as") and row["reply_limits_count_as"] < limits_now(found, name, tier)[0][-1])
        if one["differs_in"]:
            one["state"] = "another measurement"
            whole.append(one)
        elif one["held"] == asks:
            one.update(state="carries over", to_ask=0)
        else:
            missing = sorted(set(batches.covers(plan[name], panel) or ()) - set(batches.covers(plan[name], row["panel"]) or ())) if name in plan else []
            one["state"] = "carries over, %d of %d questions" % (one["held"], asks)
            if missing and limits_now(found, name, first) == limits_now(found, name, tier):  # a batch is asked with the first tier's limits
                one["to_ask"] = sum(len(plan[name]["batches"][number - 1]) for number in missing)
                for number in missing:
                    parts.setdefault(number, []).append(name)
            else:
                whole.append(one)
        one["seconds"] = None if each is None else round(each * one["to_ask"])
    ask = [one for one in carried if one["to_ask"]]
    left = definition.left_out_by(found, tier)
    value = summary["index"]
    label = next((key for key, model in index.MODELS.items() if model["sha256"] == setup["model"].get("sha256")), "MODEL")
    began = ["infergrade capability-index run"] + (["--index", index.INDEX] if index.INDEX != definition.CURRENT else []) + ["--model", label]
    commands = [" ".join([*began, *definition.tier_arguments(found, tier), *(["--components", ",".join(one["component"] for one in whole)] if len(whole) < len(carried) else []), "--output", "TOP-UP"])] if whole else []
    commands += [" ".join([*began, *definition.tier_arguments(found, first), "--batch", str(number), "--components", ",".join(names), "--output", "TOP-UP-%d" % number]) for number, names in sorted(parts.items())]
    # A result can be the same measurement under two definitions. `pool` still makes no one index of runs that were asked under two, so it is offered only within one.
    one_definition = batches.asked_by(setup) == {"index": index.INDEX, "sha256": found["sha256"]}
    if commands and len(whole) < len(carried) and one_definition:
        commands.append(" ".join(["infergrade capability-index pool", *(["TOP-UP"] if whole else []), *("TOP-UP-%d" % number for number in sorted(parts)), str(folder)]))
    asked = summary["asked_under"]["index"]
    tier_asked = json.loads((folder / "index-run.json").read_text(encoding="utf-8"))["setup"]["tier"]
    by = definition.load(asked) if asked and (definition.FOLDER / (asked + ".json")).is_file() else found
    return {"folder": str(folder), "model": setup["model"]["label"], "asked_under": asked, "tier_asked": tier_asked, "tier_asked_name": definition.tier_name(by, tier_asked),
            "tier": tier, "tier_name": index.tier_shown(tier), "index": {key: value.get(key) for key in ("value", "interval", "estimated", "not_measured", "questions", "verified")},
            "benchmarks": carried, "beside": [{"component": name, "name": row["name"], "score": row["score"], "now": named(found, where(found, name))} for name, row in rows.items() if name not in index.TIERS[tier] and row["score"] is not None],
            "top_up": {"components": [one["component"] for one in ask], "questions": sum(one["to_ask"] for one in ask), "seconds": sum(one["seconds"] or 0 for one in ask),
                       "at_least": any(one.get("at_least") for one in ask), "without_a_time": [one["name"] for one in ask if one["seconds"] is None], "commands": commands, "one_definition": one_definition},
            "then": {"estimated": bool(left), "not_measured": [index.COMPONENTS[name]["name"] for name in left]}}


# In words ---------------------------------------------------------------------------------------------

def short(index: str) -> str:
    return index.replace("capability-index-v1.0-", "").replace("capability-index-", "")


def _value(value: Any) -> str:
    if isinstance(value, list):
        return " then ".join(format(one, ",") if type(one) is int else str(one) for one in value) or "none"
    if isinstance(value, dict):
        return ", ".join("%s %s" % (key.replace("_", " "), str(one)[:20]) for key, one in value.items())
    if isinstance(value, str):
        count = questions(value) if value.endswith("-v1") else None
        return value[:12] + "..." if len(value) == 64 else value + (" (%d)" % count if count else "")
    return "none" if value is None else "yes" if value is True else "no" if value is False else format(value, ",") if type(value) is int else str(value)


def _changes(found: Sequence[Mapping[str, Any]]) -> str:
    return "; ".join("%s: %s, now %s" % (one["what"], _value(one["from"]), _value(one["to"])) for one in found)


def diff_text(found: Mapping[str, Any]) -> str:
    old, new = short(found["from"]["index"]), short(found["to"]["index"])
    lines = ["%s to %s" % (old, new), "", "Tiers:"]
    for one in found["indexes"]:
        lines.append("  %-10s %s" % (one["name"], "new: no tier of %s asks the same" % old if not one["from_tier"] else "is %s's %s%s. %s" % (
            old, one["from_name"], "" if one["name"] == one["tier"] else ", renamed for the reader and still stored as %s" % one["tier"] if one["tier"] == one["from_tier"] else ", stored as %s" % one["tier"], "Its index is the same number" if one["same_number"] else "Its index is another number: %s" % "; ".join(one["why"]) if one["why"] else
            "Nothing that the files hold as data changes its index, but %s is described in other words" % " and ".join(one["only_in_words"]))) + (
            ". It no longer asks %s, which it only showed" % " and ".join(one["no_longer_shown"]) if one["no_longer_shown"] else ""))
    lines += ["  %-10s of %s has no counterpart" % (tier, old) for tier in found["tiers_without_a_counterpart"]] + ["", "Benchmarks:"]
    for row in found["benchmarks"]:
        before, now = (", ".join(row["where"][side]) or "not there" for side in ("from", "to"))
        lines.append("  %-20s %-8s %s" % (row["name"], row["status"], before if before == now else "%s: %s. %s: %s" % (old, before, new, now)))
        lines += ["  %-20s   %s: %s" % ("", part["name"], _changes(part["changed"])) for part in row["tiers"] if part["changed"]]
        if row.get("changed"):
            lines.append("  %-20s   %s" % ("", _changes(row["changed"])))
        if row["status"] == SAME and row.get("described_anew") and not all(row["harness_recorded"]):
            lines.append("  %-20s   described in other words, and %s: read what the version says below" % (
                "", "neither file records how the harness is set" if not any(row["harness_recorded"]) else "%s does not record how the harness is set" % (old if not row["harness_recorded"][0] else new)))
    if found["says_of_itself"]:
        lines += ["", "What the newer files say of themselves (first sentence):"]
        lines += ["  %s: %s" % (key, text.split(". ")[0].rstrip(".") + ".") for key, text in found["says_of_itself"].items()]
    return "\n".join(lines) + "\n"


def _time(seconds: float) -> str:
    return "%d minutes" % max(1, round(seconds / 60)) if seconds < 5400 else "%.1f hours" % (seconds / 3600)


def worth_text(found: Mapping[str, Any], index_name: str) -> str:
    value, top, name = found["index"], found["top_up"], short(index_name)
    lines = ["%s, asked under %s (tier %s), read as %s %s" % (found["model"], short(found["asked_under"] or "an unknown index"), found["tier_asked_name"], name, found["tier_name"]), "",
             "Index now: " + ("none" if value["value"] is None else "%.1f%s (%.1f to %.1f), %d questions" % (value["value"], "*" if value["estimated"] else "", *value["interval"], value["questions"]))]
    if value["estimated"]:
        lines.append("  * Estimated. Not measured: %s" % ", ".join(value["not_measured"]))
    lines += ["", "%-18s %7s %9s  %s" % ("benchmark", "score", "to ask", "what it is worth")]
    for one in found["benchmarks"]:
        lines.append("%-18s %7s %9d  %s" % (one["name"], "-" if one["score"] is None else "%.1f%%" % (100 * one["score"]), one["to_ask"], one["state"] + (
            ": " + "; ".join("%s: %s, now %s" % (part["what"], _value(part["was"]), _value(part["now"])) for part in one["differs_in"]) if one["differs_in"] else "")))
    lines += ["%-18s %7s %9s  kept, %s in %s" % (one["name"], "%.1f%%" % (100 * one["score"]), "-", ", ".join(one["now"]) or "not a benchmark", name) for one in found["beside"]]
    lines.append("")
    if not top["components"]:
        lines.append("Nothing has to be run again.")
    else:
        known = len(top["components"]) > len(top["without_a_time"])
        lines += ["To complete it: %d questions%s%s" % (top["questions"], ", %s%s by this run's own times" % ("at least " if top["at_least"] else "about ", _time(top["seconds"])) if known else "",
                                                        ". No time from this run for %s" % ", ".join(top["without_a_time"]) if top["without_a_time"] else ""), *("  " + line for line in top["commands"])]
        if any("--model MODEL" in line for line in top["commands"]):
            lines.append("  MODEL is the same file and sampler as this run's.")
    if top["components"] and not top["one_definition"]:
        lines.append("`pool` does not put these runs together into one index, because this one was asked under %s. For an index of %s ask every benchmark under it. `compare` sets the runs side by side." % (
            short(found["asked_under"] or "an index that it does not record"), name))
        return "\n".join(lines) + "\n"
    lines.append("Its index is then %s." % ("an estimate still, because %s does not ask %s" % (found["tier_name"], ", ".join(found["then"]["not_measured"])) if found["then"]["estimated"] else "complete"))
    return "\n".join(lines) + "\n"


# The command --------------------------------------------------------------------------------------------

def add_arguments(commands: Any) -> None:
    sub = commands.add_parser("migrate", help="What two versions of the index differ in, and what a finished run is worth under another one. Reads only.")
    sub.add_argument("run", nargs="?", metavar="RUN", help="A run folder. Without one, only the two versions are compared.")
    sub.add_argument("--from", dest="old", metavar="INDEX", help="Such as candidate.16. Default: the index that RUN was asked under, or the last candidate.")
    sub.add_argument("--to", dest="new", metavar="INDEX", default=definition.CURRENT, help="Default %s." % definition.CURRENT)
    one_of = sub.add_mutually_exclusive_group()
    one_of.add_argument("--tier", help="The tier of the newer index that RUN is held against, by its stored id. Default: the one that asks what RUN asked.")
    one_of.add_argument("--tier-name", help="The same by the name that reports show, where the newer index gives its tiers names.")
    sub.add_argument("--json", help="Also write all of it to this file.")


def command(args: argparse.Namespace, index: Any) -> int:
    if (args.tier or args.tier_name) and not args.run:
        raise index.IndexError_("--tier goes with a run folder")
    folder = Path(args.run).resolve() if args.run else None
    new = definition.load(full_name(args.new))
    old = definition.load(full_name(args.old) if args.old else (folder and definition.of_folders([folder])) or definition.LAST_CANDIDATE)
    tier = definition.tier_by_name(new, args.tier_name) if args.tier_name else None
    if args.tier:  # by the newer index's ids, as on the other commands
        tier, note = definition.tier_by_id(new, args.tier)
        if note:
            print(note, file=sys.stderr)
    found = diff(old, new)
    print(diff_text(found), end="")
    if folder:
        asked = definition.of_folders([folder])
        under = definition.load(asked) if asked and (definition.FOLDER / (asked + ".json")).is_file() else {}
        if definition.without_a_maker(under) != definition.without_a_maker(new):  # the same questions, asked with settings that are not the maker's
            raise index.IndexError_("a run under %s is worth nothing under %s: only the one of the two asks model files with settings that are not their makers'" % (asked or "an index that it does not record", new["index"]))
        with index.working_by(new):  # the one that the differences above were read from
            found["run"] = worth(index, folder, tier)
        print("\n" + worth_text(found["run"], new["index"]), end="")
    if args.json:
        write_json_atomic(args.json, found)
    return 0
