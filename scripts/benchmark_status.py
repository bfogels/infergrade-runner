#!/usr/bin/env python3
"""Write the public status of every benchmark of the capability index, as one dated file. Experimental.

  python3 scripts/benchmark_status.py write --as-of 2026-12-28     # writes runtime/capability_index/benchmark_status/2026-12-28/status.json
  python3 scripts/benchmark_status.py check --as-of 2026-12-28     # exit 1 if that file is not what this script writes today
  python3 scripts/benchmark_status.py pull-request --as-of 2026-12-28b     # what changed since the snapshot before, as a pull request says it

The snapshot says, for each benchmark of the current index, whether model cards still cite it, whether it has room at the
top, whether it tells small models apart, and whether it meets the index's own rule for retiring a benchmark. For
candidates it goes through the rules for taking one in, point by point. It decides nothing: a benchmark is only taken in
or retired by a person who writes the next definition.

It reads three things and nothing else, and asks no network and no model:
  - the definition of the index (infergrade.capability_index_definition)
  - the count of model cards that the definition names (runtime/capability_index/citations/)
  - evidence.json beside the snapshot: scores and times of our own runs, a few scores that makers print on their cards,
    and what our notes say about candidates, each with its source. No person has reviewed the first one yet: its `checked` says how it was made.

A snapshot made by a refresh has a folder with a refresh.json in place of the evidence: it names the snapshot before, the count to use and
the evidence to take over. Its count follows a reader's records (runtime/capability_index/card_records), the scores that makers print on those
cards are added, and the file says what changed. docs/benchmark_status_refresh.md is the guide.

Each figure carries its source. `problems` refuses a sentence with a number that none of its sources holds.
What is not known is written as "not_measured" or "not_checked", never left out and never guessed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
import re
from statistics import NormalDist
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_mentions as mentions  # noqa: E402
from infergrade import capability_index_definition as index_definition  # noqa: E402
from infergrade.json_schema_subset import validate_json_schema  # noqa: E402

FOLDER = ROOT / "runtime/capability_index/benchmark_status"
PANELS = ROOT / "runtime/public_harness/panels"
JSON_SCHEMA = ROOT / "schemas/json/benchmark_status.schema.json"
RECORDS = ROOT / "runtime/capability_index/card_records"
REFRESH = "infergrade.benchmark_status_refresh.experimental_v1"
# A card's score of a whole benchmark is not the score of the part that the index runs. Only a row that names the part counts, and BFCL's parts have none.
PART = {"tau2_retail": "retail", "bfcl": None, "bfcl_single": None}
SCHEMA, EVIDENCE = "infergrade.benchmark_status.experimental_v1", "infergrade.benchmark_status_evidence.experimental_v1"

# How this script reads the parts of the definition's rules that name no number, or that a program cannot apply.
TOP = 0.90  # the retirement rule's own number: "the strongest models above 90%"
FEW = 0.05  # its "a few points" names no number. Read here as 5
CITED = 3  # its "cited in current model release cards" names none either. scripts/benchmark_citations.py reads it as this many releases
SMALL, LARGE = 8, 20  # billion parameters: small is up to 8, large over 20, the size classes of the citation count
READ_AS = [
    "Cited: at least %d releases in the count name the benchmark as an evaluation, over all sizes or within one size class." % CITED,
    "Room at the top: no score above 90%, in our own runs or among the makers' own scores that we looked up.",
    "Small and large models within a few points: compared where one small model (up to 8B) and one large model (over 20B) answered the same questions "
    "with the same reply limits. A few points is read as 5. If the 95% interval of the difference does not settle it, the snapshot says so.",
    "Known to be in training data: a card that names a benchmark under its training data is a reason to look, not proof.",
]
ADMISSION = ("cited", "room", "offline", "graded_by_code", "affordable", "nothing_of_our_own")  # the six admission rules, in the definition's order
_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)*")  # the 2 of tau2 is part of a name
_ANY_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")  # what a source holds: its v1.0.6 is the version 1.0.6 of a sentence


class StatusError(ValueError):
    pass


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent(share: float) -> str:
    return "%s%%" % ("%.1f" % (share * 100)).rstrip("0").rstrip(".")


def panel_size(name: str) -> int:
    """How many questions a panel asks. A panel that is the first part of another one says how many."""
    panel = read(PANELS / (name + ".json"))
    return int(panel["count"]) if "count" in panel else len(panel["item_ids"])


def unit(one: Mapping[str, Any]) -> str:
    return one.get("unit") or ("task" if one.get("agent") else "problem" if one.get("clustered") else "conversation" if one.get("conversations") else "question")


def plural(count: int, word: str) -> str:
    return "%d %s%s" % (count, word, "" if count == 1 else "s")


def scored(one: Mapping[str, Any]) -> str:
    """What a score is a share of. SciCode's is a share of the steps of its problems."""
    return "step" if one.get("clustered") else unit(one)


def difference(small: Mapping[str, Any], large: Mapping[str, Any], picked_from: int = 2) -> Tuple[float, float, float]:
    """How much higher the second score is, with a 95% interval put together from the two scores' own intervals (Newcombe's method).
    The two runs answered the same questions, which this leaves out, so the interval is wide rather than narrow. Two that were picked
    as the lowest and the highest of several differ more by chance alone, so the interval is widened for every pair they could have been."""
    (low, high), (low2, high2) = small["interval"], large["interval"]
    gap, pairs = large["score"] - small["score"], picked_from * (picked_from - 1) / 2
    wider = NormalDist().inv_cdf(1 - 0.025 / pairs) / NormalDist().inv_cdf(0.975)
    return (gap, gap - wider * sqrt((large["score"] - low2) ** 2 + (high - small["score"]) ** 2),
            gap + wider * sqrt((high2 - large["score"]) ** 2 + (small["score"] - low) ** 2))


def run_source(run: Mapping[str, Any]) -> Dict[str, Any]:
    return {"kind": "run", "folder": run["folder"], "component": run["component"], "report_sha256": run["report_sha256"]}


def shown_run(run: Mapping[str, Any]) -> Dict[str, Any]:
    return {**{key: run[key] for key in ("model", "parameters_billion", "score", "interval", "questions", "written")}, "source": run_source(run)}


def alike(runs: Iterable[Mapping[str, Any]]) -> List[List[Mapping[str, Any]]]:
    """Runs that asked the same questions with the same reply limits, most questions first."""
    groups: Dict[Tuple[str, Tuple[int, ...]], List[Mapping[str, Any]]] = {}
    for run in runs:
        groups.setdefault((run["panel"], tuple(run["reply_limits"])), []).append(run)
    return [groups[key] for key in sorted(groups, key=lambda key: (-groups[key][0]["questions"], key))]


def cited_fact(count: Mapping[str, Any], cited: Mapping[str, int], name: str, source: Mapping[str, Any]) -> Dict[str, Any]:
    by_size = {key: cited[key] for key in ("all", "small", "medium", "large")}
    state = "yes" if max(by_size.values()) >= CITED else "no" if not by_size["all"] else "rarely"
    return {"state": state, "says": "%d of %d new model releases %s %s." % (by_size["all"], count["releases"], "cites" if by_size["all"] == 1 else "cite", name) if by_size["all"] else "None of %d new model releases cites it." % count["releases"],
            "releases": by_size, "of": count["releases"], "as_of": count["counted_on"], "counted_as": name, "sources": [dict(source)]}


def room_fact(runs: List[Mapping[str, Any]], makers: List[Mapping[str, Any]], word: str) -> Dict[str, Any]:
    ours = max(runs, key=lambda run: (run["score"], run["questions"]), default=None)
    maker = max(makers, key=lambda one: one["score"], default=None)
    parts, sources = [], []
    if ours:
        parts.append("Our best run: %s, %s on %s." % (percent(ours["score"]), ours["model"], plural(ours["questions"], word)))
        sources.append(run_source(ours))
    if maker:
        parts.append(maker["says"] if "says" in maker else "A maker reports %s for %s." % (percent(maker["score"] / 100), maker["model"]))
        sources.append(maker["source"])
    # Our own runs alone cannot say that the strongest models leave room: none of them is a strongest model.
    state = "no" if (ours and ours["score"] > TOP) or (maker and maker["score"] / 100 > TOP) else "yes" if maker else "not_measured"
    if state == "not_measured":
        parts.append("No maker's score has been looked up.")
    return {"state": state, "says": " ".join(parts), "our_best": shown_run(ours) if ours else None,
            "maker": {"model": maker["model"], "score": maker["score"], "source": maker["source"]} if maker else None, "sources": sources}


def bottom_fact(runs: List[Mapping[str, Any]], floor: float, words: str, word: str) -> Dict[str, Any]:
    """Whether small models score apart from each other: the lowest and the highest of the like-for-like runs of small models."""
    groups = [group for group in alike(run for run in runs if run["parameters_billion"] <= SMALL) if len(group) >= 2]
    if not groups:
        return {"state": "not_measured", "says": "No two small models have answered the same questions under the same limits yet.", "floor": floor, "runs": [], "sources": []}
    group = sorted(max(groups, key=lambda group: (len(group), group[0]["questions"])), key=lambda run: (run["score"], run["model"]))
    low, high = group[0], group[-1]
    _, least, _ = difference(low, high, len(group))
    settled = least > 0
    says = "%d small models scored %s to %s on the same %s." % (len(group), percent(low["score"]), percent(high["score"]), plural(low["questions"], word))
    if not settled:
        says += " On so few, that does not clearly tell even the lowest and the highest apart."
    if floor and low["interval"][0] <= floor:
        says += " The lowest is not clearly above the %s that %s scores." % (percent(floor), words)
    return {"state": "yes" if settled else "not_settled", "says": says, "floor": floor, "runs": [shown_run(run) for run in group],
            "sources": [run_source(run) for run in group] + [{"kind": "floor", "value": floor}]}


def apart_test(runs: List[Mapping[str, Any]], word: str) -> Dict[str, Any]:
    """The retirement rule's "small and large models within a few points"."""
    for group in alike(runs):
        small = [run for run in group if run["parameters_billion"] <= SMALL]
        large = [run for run in group if run["parameters_billion"] > LARGE]
        if small and large:
            first, last = min(small, key=lambda run: run["parameters_billion"]), max(large, key=lambda run: run["parameters_billion"])
            gap, low, high = difference(first, last)
            state = "not_met" if gap >= FEW and low > 0 else "met" if low >= -FEW and high <= FEW else "not_settled"
            says = "%s scored %s and %s %s on the same %s." % (first["model"], percent(first["score"]), last["model"], percent(last["score"]), plural(first["questions"], word))
            if state == "not_settled":
                says += " The larger model did not score higher." if gap <= 0 else " The gap is not clear."
                says += " One pair on so few does not settle it."
            return {"state": state, "says": says, "runs": [shown_run(first), shown_run(last)], "sources": [run_source(first), run_source(last)]}
    return {"state": "not_measured", "says": "No small and large model have answered the same questions under the same limits yet.", "runs": [], "sources": []}


def retirement(role: str, evidence: Mapping[str, Any], apart: Mapping[str, Any], training: int, source: Mapping[str, Any]) -> Dict[str, Any]:
    room, cited = evidence["room"], evidence["cited"]
    tests = [
        {"id": "above_90", "state": {"no": "met", "yes": "not_met"}.get(room["state"], "not_measured"), "says": room["says"], "sources": room["sources"]},
        {"id": "within_a_few_points", **{key: apart[key] for key in ("state", "says", "sources")}},
        {"id": "no_longer_cited", "state": {"no": "met", "yes": "not_met"}.get(cited["state"], "not_settled"), "says": cited["says"], "sources": cited["sources"]},
        {"id": "in_training_data", "state": "not_settled" if training else "not_met",
         "says": "%d of the releases %s it under training data. That is a reason to look, not proof." % (training, "names" if training == 1 else "name") if training else "No release in the count names it under training data.",
         "sources": [dict(source)]},
    ]
    states = [test["state"] for test in tests]
    # The rule is about components that count. For the others only the four findings are given.
    state = "not_counted" if role != "counted" else "meets_the_rule" if "met" in states else "open_question" if set(states) & {"not_settled", "not_measured"} else "does_not_meet_the_rule"
    return {"state": state, "tests": tests}


def times(name: str, definition: Mapping[str, Any], runs: List[Mapping[str, Any]], evidence: Mapping[str, Any]) -> List[Dict[str, Any]]:
    found, word = [], unit(definition["components"][name])
    minutes = definition["reply_limits"]["minutes"]
    if name in minutes["quick"]:
        panel = definition["tiers"]["quick"]["panels"][name]
        found.append({"says": "%d minutes for %s (%s)." % (minutes["quick"][name], plural(panel_size(panel), word), minutes["for"]), "minutes": minutes["quick"][name], "panel": panel,
                      "sources": [{"kind": "definition", "at": "reply_limits.minutes.quick.%s" % name, "quote": str(minutes["quick"][name])}, {"kind": "panel", "panel": panel},
                                  {"kind": "definition", "at": "reply_limits.minutes.for", "quote": minutes["for"]}]})
    timed = [run for run in runs if run["minutes"]]
    on_tier = [run for run in timed for tier, spec in definition["tiers"].items() if tier != "quick" and spec["panels"].get(name) == run["panel"] and run["reply_limits"] == index_definition.ladder(definition, name, tier)]
    # Where no run asked what a tier asks today, the last one of any kind says roughly what to expect.
    rough = sorted(timed, key=lambda run: (run["reply_limits"], run["parameters_billion"]))[-1:] if not found and not on_tier else []
    for run in sorted(on_tier, key=lambda run: (run["questions"], run["parameters_billion"])) + rough:
        found.append({"says": "%d minutes for %s (%s on %s)." % (run["minutes"], plural(panel_size(run["panel"]), word), run["model"], ("one %s" % run["machine"]) if " x " not in run["machine"] else run["machine"]),
                      "minutes": run["minutes"], "panel": run["panel"], "sources": [run_source(run), {"kind": "panel", "panel": run["panel"]}]})
    found += [{"says": one["says"], "minutes": None, "panel": None, "sources": one["sources"]} for one in evidence["times"] if one["component"] == name]
    return found


def with_card_scores(evidence: Mapping[str, Any], records: Iterable[Mapping[str, Any]], citations: Mapping[str, Any]) -> Dict[str, Any]:
    """The evidence with the makers' own scores from the reader's records. A figure that a card only repeats from a third party has no score there."""
    components: Dict[str, List[str]] = {}
    for one in citations["definition"]["components"]:
        if one["benchmark"]:
            components.setdefault(one["benchmark"], []).append(one["component"])
    found = []
    for record in records:
        for one in record["mentions"]:
            if one["kind"] != "reported_evaluation" or one["score"] is None or one["repeats_third_party_figures"] or not 0 <= one["score"] <= 100:
                continue
            for component in components.get(one["benchmark"], []):
                if component not in PART or (PART[component] and PART[component] in one["quote"].lower()):
                    found.append({"component": component, "model": record["card"]["repository"].split("/")[1], "score": one["score"],
                                  "source": {"kind": "model_card", "card": record["card"]["repository"], "revision": record["card"]["revision"], "row": one["quote"], "score": one["score"]}})
    return {**evidence, "maker_scores": list(evidence["maker_scores"]) + found}


def build(as_of: str, definition: Mapping[str, Any], citations: Mapping[str, Any], evidence: Mapping[str, Any], refresh: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    count = citations["definition"]["citation_count"] if refresh else definition["citation_count"]
    named = {one["component"]: one["benchmark"] for one in citations["definition"]["components"]}
    counted = {one["id"]: one for one in citations["benchmarks"]}
    categories = {one["id"]: one["name"] for one in definition["categories"]}
    benchmarks = []
    for name in definition["run_order"]:
        one = definition["components"][name]
        runs = [run for run in evidence["runs"] if run["component"] == name]
        if refresh:  # a count newer than the definition's own: its snapshot holds every line, and a benchmark nobody names has none
            source = {"kind": "citations", "id": named[name], "name": count["counted_as"][name]}
            cited = cited_fact(count, count["cited_by"][name], count["counted_as"][name], source)
        elif name in count["cited_by"]:
            source = {"kind": "definition", "at": "citation_count.cited_by.%s" % name, "quote": str(count["cited_by"][name]["all"])}
            cited = cited_fact(count, count["cited_by"][name], count["counted_as"][name], source)
        else:  # a component that the count was not made for: the snapshot of the count has its line
            row = counted["terminal_bench_4_1"]
            source = {"kind": "citations", "id": row["id"], "name": row["name"]}
            cited = cited_fact(count, row["evaluation"], row["name"], source)
        in_training = count["named_as_training_data"].get(name, 0) if name in count["cited_by"] else row["training_data"]["all"]
        training = {"kind": "training_data", "component": name, "releases": in_training} if name in count["cited_by"] and not refresh else source
        facts = {"cited": cited, "room": room_fact(runs, [score for score in evidence["maker_scores"] if score["component"] == name], scored(one)),
                 "small_models": bottom_fact(runs, one["floor"], one.get("without_the_skill", index_definition.GUESSING), scored(one))}
        tiers = [{"tier": tier, "questions": panel_size(spec["panels"][name]), "panel": spec["panels"][name],
                  "counted": one["role"] == "counted" and panel_size(spec["panels"][name]) >= one.get("counted_from_questions", 0)}
                 for tier, spec in definition["tiers"].items() if name in spec["panels"]]
        request = definition["on_request"].get(name, {})
        extension = definition["extension"]["components"].get(name)
        benchmarks.append({
            "id": name, "name": one["name"], "category": categories[one["category"]], "role": one["role"], "measures": one["measures"], "unit": unit(one),
            "tiers": tiers,
            "on_request": sorted(panel_size(panel) for panel in ([request["panel"]] if "panel" in request else request.get("panels", {}).values())) or (
                [int(sample.split("_")[1]) for sample in extension["samples"]] if extension else []),
            "reply_limit_tokens": one["reply_limit_tokens"], "last_reply_limit_tokens": one.get("reply_limit_escalates_to"),
            "why_not_counted": why_not_counted(name, one, definition), "what_it_needs_to_count": one.get("path_to_counted", []),
            "time": times(name, definition, runs, evidence), "evidence": facts,
            "retirement": retirement(one["role"], facts, apart_test(runs, scored(one)), in_training, training),
            "caveats": [{"says": note["says"], "sources": note["sources"]} for note in evidence["caveats"] if note["component"] == name],
        })
    held = {one["id"]: one for one in citations["definition"]["not_held"]}
    left_out = {one["id"]: one for one in evidence["left_out"]}
    candidates = []
    for one in evidence["candidates"]:
        row = counted.get(one["id"]) or {"id": one["id"], "name": one["name"], "evaluation": {"all": 0, "small": 0, "medium": 0, "large": 0}}
        cited = cited_fact(count, row["evaluation"], row["name"], {"kind": "citations", "id": row["id"], "name": row["name"]})
        checklist = [{"rule": "cited", "state": {"yes": "yes", "no": "no"}.get(cited["state"], "no"), "says": cited["says"], "sources": cited["sources"]}]
        for rule in ADMISSION[1:]:
            found = one["found"].get(rule)
            checklist.append({"rule": rule, **found} if found else {"rule": rule, "state": "not_checked", "says": "Not checked yet.", "sources": []})
        candidates.append({"id": one["id"], "name": one["name"], "about": one["about"], "cited": cited, "checklist": checklist, "time": one["time"], "stands_between": one["stands_between"]})
    assessed = {one["id"] for one in candidates}
    in_index = {"terminal_bench_4_1", "terminal_bench_4_0", "terminal_bench_4"}  # versions of a component the count was not made for
    others = [{"id": key, "name": row["name"], "releases": {size: row["evaluation"][size] for size in ("all", "small", "medium", "large")}}
              for key, row in held.items() if row["meets_the_citation_test"] and key not in assessed | set(left_out) | in_index]
    return {
        "schema_version": SCHEMA, "as_of": as_of[:10], "state": "prototype",
        "index": {"name": definition["index"], "state": definition["state"], "sha256": digest(index_definition.FOLDER / (definition["index"] + ".json")), "what_it_answers": definition["what_it_answers"]},
        "rules": {"admission": [{"id": key, "says": rule} for key, rule in zip(ADMISSION, definition["admission"])], "retirement": definition["retirement"], "read_as": READ_AS},
        "citation_count": {"counted_on": count["counted_on"], "since": count["window"]["since"], "until": count["window"]["until"], "releases": count["releases"],
                           "cite_a_benchmark": count["releases_that_cite_a_benchmark"]["all"], "makers": citations["counts"]["makers_with_a_release"], "size_classes": count["size_classes"],
                           "cannot_see": citations["blind_spots"][:3]},
        "benchmarks": benchmarks,
        "candidates_are": "The definition holds no list of candidates. It names two benchmarks to look at. The others here are among the most cited benchmarks that the index does not hold, where our notes say something about the rules.",
        "candidates": candidates,
        "cited_and_not_assessed": sorted(others, key=lambda one: (-one["releases"]["all"], one["name"].lower())),
        "left_out": [{"name": counted[key]["name"], "why": one["why"], "sources": one["sources"]} for key, one in left_out.items()],
        "sources": {"where": evidence["where"], "not_public": evidence["not_public"], "maker_scores": evidence["maker_scores_rule"], "runs": evidence["runs_rule"], "checked": evidence["checked"]},
    }


# What changed since the snapshot before

def _citing(citations: Mapping[str, Any]) -> Dict[str, Dict[str, set]]:
    """For each benchmark the releases that cite it, each with its repositories. A release is called after its most downloaded model, so its name
    can change from one count to the next while it is the same release: the repositories say which it is."""
    repositories = {release["release"]: {one["id"] for model in release["models"] for one in model["repositories"]} for release in citations["releases"]}
    return {one["id"]: {name: repositories[name] for name in one["evaluation_releases"]} for one in citations["benchmarks"]}


def changes(before: Mapping[str, Any], after: Mapping[str, Any], old: Mapping[str, Any], new: Mapping[str, Any]) -> Dict[str, Any]:
    """What a person has to look at: citations that came or went, flags and evidence that changed, candidates that are new or gone."""
    was, now = _citing(old), _citing(new)
    names = {one["id"]: one["name"] for one in old["benchmarks"] + new["benchmarks"]}
    held = {one["benchmark"]: one["component"] for one in new["definition"]["components"]}
    shown = {one["id"]: one["evidence"]["cited"]["releases"]["all"] for one in before["benchmarks"]}
    cited = []
    for key in names:
        first, second = was.get(key, {}), now.get(key, {})
        came = sorted(name for name, its in second.items() if not any(its & other for other in first.values()))
        went = sorted(name for name, its in first.items() if not any(its & other for other in second.values()))
        if key in held and shown.get(held[key]) == len(second) and not came:
            continue  # the snapshot before already showed this number: a person had corrected the count by hand
        if came or went:
            cited.append({"id": key, "name": names[key], "in_the_index": key in held, "before": len(first), "now": len(second), "came": came, "went": went})
    cited.sort(key=lambda one: (not one["in_the_index"], -one["now"], one["name"].lower()))
    first, second = ({one["id"]: one for one in status["benchmarks"]} for status in (before, after))
    flags = [{"id": key, "name": second[key]["name"], "before": first[key]["retirement"]["state"], "now": second[key]["retirement"]["state"]}
             for key in second if key in first and first[key]["retirement"]["state"] != second[key]["retirement"]["state"]]
    facts = [{"id": key, "name": second[key]["name"], "about": fact, "before": first[key]["evidence"][fact]["state"], "now": second[key]["evidence"][fact]["state"]}
             for key in second if key in first for fact in ("cited", "room", "small_models") if first[key]["evidence"][fact]["state"] != second[key]["evidence"][fact]["state"]]
    waiting, listed = ({one["id"]: one for part in ("candidates", "cited_and_not_assessed") for one in status[part]} for status in (before, after))
    return {"releases_before": old["counts"]["releases"], "releases_now": new["counts"]["releases"], "cited": cited, "flags": flags, "evidence": facts,
            "new_candidates": [{"id": key, "name": listed[key]["name"]} for key in listed if key not in waiting],
            "no_longer_candidates": [{"id": key, "name": waiting[key]["name"]} for key in waiting if key not in listed]}


def reading_of(records: List[Mapping[str, Any]], agreement: Mapping[str, Any], old: Mapping[str, Any]) -> Dict[str, Any]:
    known = {(model["card"]["repository"], model["card"]["revision"]) for release in old["releases"] for model in release["models"] if model["card"]}
    repositories = {repository for repository, _ in known}
    mentions = [one for record in records for one in record["mentions"]]
    cards = [(record["card"]["repository"], record["card"]["revision"]) for record in records]
    return {"cards": len(records), "new_cards": sum(1 for card in cards if card[0] not in repositories), "edited_cards": sum(1 for card in cards if card[0] in repositories and card not in known),
            "mentions": len(mentions), "kinds": {kind: sum(1 for one in mentions if one["kind"] == kind) for kind in KINDS_IN_WORDS},
            "repeat_third_party_figures": sum(1 for one in mentions if one["repeats_third_party_figures"]),
            "text_addressed_to_a_reader": sum(1 for record in records for note in record["notes"] if note["about"] == "text_addressed_to_a_reader_or_an_ai"),
            "read_again": agreement["read_again"], "same_kind": agreement["same_kind"], "read_again_on": agreement["on"], "read_again_by": agreement["by"]}


EVIDENCE_IN_WORDS = {"cited": "still cited", "room": "room at the top", "small_models": "separates small models"}
KINDS_IN_WORDS = {"reported_evaluation": "a reported evaluation", "training_data": "training data", "comparison": "a comparison", "other": "something else"}


def pull_request(status: Mapping[str, Any]) -> str:
    """The text of the pull request: what a person is asked to accept, and where to look first."""
    refresh = status["refresh"]
    read_, found = refresh["reading"], refresh["changes"]
    said = lambda state: state.replace("_", " ")  # noqa: E731
    lines = ["# Benchmark status, snapshot %s" % refresh["snapshot"], "",
             "%sBefore it: snapshot %s. Nothing in the index changes by merging this." % ("" if refresh["reviewed_by_a_person"] else "**No person has reviewed this yet.** ", refresh["previous"]), "",
             "## Look here first", ""]
    lines += ["- " + doubt for doubt in refresh["doubts"]] or ["- The reader noted no doubt."]
    lines += ["", "## What changed", "", "- Model releases counted: %d, before %d." % (found["releases_now"], found["releases_before"])]
    lines += ["- **%s**: the retirement flag went from “%s” to “%s”." % (one["name"], said(one["before"]), said(one["now"])) for one in found["flags"]] or ["- No retirement flag changed."]
    lines += ["- %s: “%s” went from “%s” to “%s”." % (one["name"], EVIDENCE_IN_WORDS[one["about"]], said(one["before"]), said(one["now"])) for one in found["evidence"]]
    lines += ["- New on the list of candidates: %s." % ", ".join(one["name"] for one in found["new_candidates"])] if found["new_candidates"] else ["- No new candidate."]
    if found["no_longer_candidates"]:
        lines += ["- No longer cited often enough to be on it: %s." % ", ".join(one["name"] for one in found["no_longer_candidates"])]
    lines += ["", "| Benchmark | In the index | Before | Now | Newly cited by | No longer counted |", "|---|---|---:|---:|---|---|"]
    lines += ["| %s | %s | %d | %d | %s | %s |" % (one["name"], "yes" if one["in_the_index"] else "no", one["before"], one["now"], ", ".join(one["came"]) or "–", ", ".join(one["went"]) or "–")
              for one in found["cited"]]
    settled = refresh.get("settled")
    if settled:
        lines += ["", "## Where the two readings differed", "",
                  "- %d disagreements were settled on %s by %s. %s" % (settled["disagreements"], settled["on"], settled["by"], "A person has reviewed that." if settled["reviewed_by_a_person"] else "**No person has reviewed that.**"),
                  "- The first reading stands %d times, the second %d times. The second reader itself called %d of its verdicts wrong." % (
                      settled["first_stands"], settled["second_stands"], settled["second_reader_called_itself_wrong"]),
                  "- %d times the resolution goes against what the second reader thought right after the comparison." % settled["against_the_second_readers_view"]]
        lines += ["- %s: %d citations by the first reading alone, %d now.%s%s" % (
            one["name"], one["first_reading"], one["now"], " Counted again: %s." % ", ".join(one["came"]) if one["came"] else "", " No longer counted: %s." % ", ".join(one["went"]) if one["went"] else "")
            for one in settled["changed"]] or ["- No count changed."]
        lines += ["- Each one is in `runtime/capability_index/benchmark_status/%s/resolutions.json`, with a reason." % refresh["snapshot"]]
    lines += ["", "## What was read", "", "- %d cards (%d new, %d edited, %d that no reader had read before), %d mentions: %s." % (
        read_["cards"], read_["new_cards"], read_["edited_cards"], read_["cards"] - read_["new_cards"] - read_["edited_cards"], read_["mentions"],
        ", ".join("%d %s" % (read_["kinds"][kind], words) for kind, words in KINDS_IN_WORDS.items())),
        "- %d mentions repeat a third party’s figures. They are marked, and no figure was copied." % read_["repeat_third_party_figures"],
        "- Text in a card that speaks to a reader or an AI: %s." % (read_["text_addressed_to_a_reader"] or "none found"),
        "- Second reading of %s: %d of %d verdicts were the same (%s, by %s)." % (
            "all mentions" if read_["read_again"] == read_["mentions"] else "a random part", read_["same_kind"], read_["read_again"], read_["read_again_on"], read_["read_again_by"]), "",
        "## Before you merge", "", "- The check on this pull request fetches every card at its revision and looks for every quote in it. It has to be green.",
        "- Open two or three of the records in `runtime/capability_index/card_records/` and follow their links.", "- Merging accepts the counts. A change to the index is a new definition, written by a person.", ""]
    return "\n".join(lines)


def why_not_counted(name: str, one: Mapping[str, Any], definition: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if one["role"] == "diagnostic":
        words = one["why_diagnostic"]
        # BFCL's reason goes on with scores from the benchmark's own public list. Evidence here is our runs and makers' cards only, so its first sentence stands alone.
        if name == "bfcl_single":
            words = words.split(". ")[0]
        return {"says": words, "sources": [{"kind": "definition", "at": "components.%s.why_diagnostic" % name, "quote": words}]}
    if one["role"] == index_definition.EXTENSION:
        words = definition["extension"]["what"]
        return {"says": words, "sources": [{"kind": "definition", "at": "extension.what", "quote": words}]}
    return None


# Where every figure comes from

def at(definition: Any, path: str) -> Any:
    for step in path.split("."):
        definition = definition[int(step)] if isinstance(definition, list) else definition[step]
    return definition


def numbers(text: str, inside_names: bool = False) -> set:
    return {found.replace(",", "") for found in (_ANY_NUMBER if inside_names else _NUMBER).findall(text)}


def held_by(source: Mapping[str, Any], definition: Mapping[str, Any], citations: Mapping[str, Any], evidence: Mapping[str, Any]) -> str:
    """The words and figures a source holds, or StatusError where the source is not what the snapshot says."""
    kind = source["kind"]
    if kind == "definition":
        try:
            held = at(definition, source["at"])
        except (KeyError, IndexError, ValueError):
            raise StatusError("the definition has no %s" % source["at"])
        text = str(held["all"]) if isinstance(held, dict) else str(held)
        if source["quote"] not in text:
            raise StatusError("%s of the definition does not say: %s" % (source["at"], source["quote"]))
        return "%s %s" % (source["quote"], definition["citation_count"]["releases"] if source["at"].startswith("citation_count") else "")
    if kind == "training_data":
        if definition["citation_count"]["named_as_training_data"].get(source["component"], 0) != source["releases"]:
            raise StatusError("the definition counts other releases that name %s as training data" % source["component"])
        return str(source["releases"])
    if kind == "citations":
        row = next((one for one in citations["benchmarks"] if one["id"] == source["id"]), None)
        releases = citations["counts"]["releases"]
        if not row:  # a benchmark that no card names has no line in the count
            if source["id"] not in {one["benchmark"] for one in citations["definition"]["components"]}:
                raise StatusError("the count has no %s" % source["id"])
            return "0 %d" % releases
        return "%s %d %d %d" % (row["name"], row["evaluation"]["all"], row["training_data"]["all"], releases)
    if kind == "run":
        rows = [run for run in evidence["runs"] if run["folder"] == source["folder"] and run["component"] == source.get("component", run["component"])]
        if not rows:
            raise StatusError("evidence.json has no run %s" % source["folder"])
        return " ".join([source.get("quote", "")] + ["%s %s %d %s %s" % (percent(run["score"]), run["model"], run["questions"], run["minutes"], run["machine"]) for run in rows])
    if kind == "model_card":
        return "%s %s %s %s" % ("%s %s" % (source["card"], source["row"]), source.get("quote", ""), source.get("score", ""), str(source.get("score", "")).rstrip("0").rstrip("."))
    if kind == "panel":
        return str(panel_size(source["panel"]))
    if kind == "floor":
        return percent(source["value"])
    if kind == "note":
        if source["where"] not in evidence["where"] or not source["quote"]:
            raise StatusError("a note without a source: %r" % (source,))
        return source["quote"]
    raise StatusError("a source of an unknown kind: %r" % (source,))


def _names(status: Mapping[str, Any], evidence: Mapping[str, Any]) -> List[str]:
    """Names with a number in them, longest first. A number in a name is no measurement, and is taken out before the figures are looked at."""
    names = {one["name"] for part in ("benchmarks", "candidates") for one in status[part]} | {one["model"] for one in evidence["runs"] + evidence["maker_scores"]}
    names |= {one["evidence"]["cited"]["counted_as"] for one in status["benchmarks"]} | {one["cited"]["counted_as"] for one in status["candidates"]}
    return sorted((name for name in names if numbers(name)), key=len, reverse=True)


def problems(status: Mapping[str, Any], definition: Mapping[str, Any], citations: Mapping[str, Any], evidence: Mapping[str, Any]) -> List[str]:
    """What is wrong with a snapshot: its shape, a source that does not exist, or a number that no source beside it holds."""
    found = list(validate_json_schema(status, read(JSON_SCHEMA), JSON_SCHEMA))
    names = _names(status, evidence)

    def walk(value: Any, where: str) -> None:
        if isinstance(value, dict):
            sources = value.get("sources")
            if "says" in value and sources is not None:
                try:
                    held = numbers(" ".join(held_by(source, definition, citations, evidence) for source in sources), inside_names=True)
                except StatusError as problem:
                    found.append("%s: %s" % (where, problem))
                    held = set()
                small_words = {str(len(value["runs"]))} if value.get("runs") else set()
                words = value["says"]
                for name in names:
                    words = words.replace(name, "")
                loose = numbers(words) - held - small_words
                if loose:
                    found.append("%s: no source holds %s in: %s" % (where, ", ".join(sorted(loose)), value["says"]))
                if value.get("state") in ("yes", "no", "met") and not sources:
                    found.append("%s: a finding without a source" % where)
            for key, inner in value.items():
                walk(inner, "%s.%s" % (where, key))
        elif isinstance(value, list):
            for place, inner in enumerate(value):
                walk(inner, "%s.%s" % (where, inner.get("id", place) if isinstance(inner, dict) else place))
    walk({key: status[key] for key in ("benchmarks", "candidates", "left_out")}, "snapshot")
    if "artificialanalysis.ai" in json.dumps(status):
        found.append("the snapshot names artificialanalysis.ai")
    return found


def count_of(window: Mapping[str, str]) -> Dict[str, Any]:
    return read(index_definition.FOLDER / "citations" / ("%s_%s" % (window["since"], window["until"])) / "citations.json")


def refresh_of(as_of: str) -> Optional[Dict[str, Any]]:
    path = FOLDER / as_of / "refresh.json"
    if not path.is_file():
        return None
    refresh = read(path)
    if refresh.get("schema_version") != REFRESH or refresh.get("snapshot") != as_of:
        raise StatusError("%s is no refresh of the snapshot %s in the format %s" % (path, as_of, REFRESH))
    return refresh


def records_of(refresh: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The records that this snapshot was made from, by name. A later pass adds others to the folder, and this snapshot stays what it was."""
    return [read(RECORDS / name) for name in refresh["records"]]


def load(as_of: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    definition, refresh = index_definition.load(), refresh_of(as_of)
    citations = count_of(refresh["count"] if refresh else definition["citation_count"]["window"])
    evidence = read(FOLDER / (refresh["evidence"] if refresh else as_of) / "evidence.json")
    if evidence["schema_version"] != EVIDENCE:
        raise StatusError("evidence.json is %s, not %s" % (evidence["schema_version"], EVIDENCE))
    return definition, citations, with_card_scores(evidence, mentions.as_settled(records_of(refresh), resolutions_of(refresh)), citations) if refresh else evidence


def resolutions_of(refresh: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Which verdict stands where two readings of this snapshot's records differed, or nothing where nobody settled that."""
    folder = FOLDER / refresh["snapshot"]
    if not (folder / "resolutions.json").is_file():
        return None
    resolutions = read(folder / "resolutions.json")
    wrong = mentions.unsettled(read(folder / "second_reading_comparison.json"), resolutions, records_of(refresh))
    if wrong:
        raise StatusError("resolutions.json: " + "; ".join(wrong[:3]))
    return resolutions


def settled_part(citations: Mapping[str, Any], records: List[Mapping[str, Any]], resolutions: Mapping[str, Any]) -> Dict[str, Any]:
    """Who settled the disagreements, and what that changed in the count: the count as it is, against the one that the first reading alone would give."""
    first = {(record["card"]["repository"], record["card"]["revision"]): {one["benchmark"] for one in record["mentions"] if one["kind"] == "reported_evaluation"} for record in records}
    before: Dict[str, set] = {}
    now: Dict[str, set] = {}
    for release in citations["releases"]:
        for model in release["models"]:
            cited = set(model["evaluations"])
            key = (model["card"]["repository"], model["card"]["revision"]) if model["card"] else None
            for found, benchmarks in ((now, cited), (before, first.get(key, cited))):
                for benchmark in benchmarks:
                    found.setdefault(benchmark, set()).add(release["release"])
    names = {**{one["id"]: one["name"] for one in citations["benchmarks"]}, **{one["id"]: one["name"] for one in read(index_definition.FOLDER / "benchmark_names.json")["benchmarks"]}}
    changed = [{"id": key, "name": names[key], "first_reading": len(before.get(key, ())), "now": len(now.get(key, ())), "came": sorted(now.get(key, set()) - before.get(key, set())),
                "went": sorted(before.get(key, set()) - now.get(key, set()))} for key in set(before) | set(now) if before.get(key, set()) != now.get(key, set())]
    everything = resolutions["kind"] + resolutions["third_party_mark"]
    return {"disagreements": len(everything), "first_stands": sum(1 for one in everything if one["stands"] == "first"), "second_stands": sum(1 for one in everything if one["stands"] == "second"),
            "second_reader_called_itself_wrong": sum(1 for one in everything if one["second_reader_called_itself_wrong"]), "against_the_second_readers_view": sum(1 for one in everything if one["against_the_second_readers_view"]),
            "by": resolutions["resolved_by"], "on": resolutions["resolved_on"], "reviewed_by_a_person": resolutions["reviewed_by_a_person"],
            "changed": sorted(changed, key=lambda one: one["name"].lower())}


def against_the_records(citations: Mapping[str, Any], records: Iterable[Mapping[str, Any]]) -> List[str]:
    """Cards of the count that do not say what their record says. The count is made with the cards at hand, and this holds it against the records without them."""
    models = {(model["card"]["repository"], model["card"]["revision"]): model for release in citations["releases"] for model in release["models"] if model["card"]}
    found = []
    for record in records:
        name, model = record["card"]["repository"], models.get((record["card"]["repository"], record["card"]["revision"]))
        said = {kind: sorted({one["benchmark"] for one in record["mentions"] if one["kind"] == kind}) for kind in ("reported_evaluation", "training_data")}
        if not model:
            found.append("the count does not hold the card of %s at the revision of its record" % name)
        elif not model.get("read_by") or sorted(model["evaluations"]) != said["reported_evaluation"] or sorted(model["training_data"]) != said["training_data"]:
            found.append("the count of %s does not follow its record" % name)
    return found


def made(as_of: str) -> str:
    definition, citations, evidence = load(as_of)
    refresh = refresh_of(as_of)
    status = build(as_of, definition, citations, evidence, refresh)
    if refresh:
        before, earlier = read(FOLDER / refresh["previous"] / "status.json"), refresh_of(refresh["previous"])
        old = count_of(earlier["count"] if earlier else definition["citation_count"]["window"])
        status["refresh"] = {
            "snapshot": as_of, "previous": refresh["previous"], "previous_as_of": before["as_of"], "reviewed_by_a_person": refresh["reviewed_by_a_person"], "doubts": refresh["doubts"],
            "reading": reading_of(records_of(refresh), read(FOLDER / as_of / "agreement.json"), old), "changes": changes(before, status, old, citations)}
        resolutions = resolutions_of(refresh)
        if resolutions:
            status["refresh"]["settled"] = settled_part(citations, records_of(refresh), resolutions)
    wrong = problems(status, definition, citations, evidence) + (against_the_records(citations, mentions.as_settled(records_of(refresh), resolutions_of(refresh))) if refresh else [])
    if wrong:
        raise StatusError("\n".join(wrong))
    return json.dumps(status, indent=1, ensure_ascii=False) + "\n"


def main(arguments: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=("write", "check", "pull-request"))
    parser.add_argument("--as-of", required=True, help="the date of the snapshot, as 2026-12-28: the folder that holds its evidence.json")
    options = parser.parse_args(arguments)
    if not re.fullmatch(r"\d{4}-\d\d-\d\d[b-z]?", options.as_of):
        parser.error("--as-of takes a date such as 2026-12-28, with a letter for a second snapshot of one day: 2026-12-28b")
    path = FOLDER / options.as_of / "status.json"
    try:
        text = made(options.as_of)
    except (StatusError, OSError, index_definition.DefinitionError) as problem:
        print(problem, file=sys.stderr)
        return 1
    if options.what == "pull-request":
        status = json.loads(text)
        if "refresh" not in status:
            print("%s was not made by a refresh, so it has no snapshot before it" % options.as_of, file=sys.stderr)
            return 1
        print(pull_request(status), end="")
        return 0
    if options.what == "check":
        same = path.is_file() and path.read_text(encoding="utf-8") == text
        print("%s %s" % (path.relative_to(ROOT), "is what this script writes" if same else "differs from what this script writes"))
        return 0 if same else 1
    path.write_text(text, encoding="utf-8")
    print("wrote %s, sha256 %s" % (path.relative_to(ROOT), digest(path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
