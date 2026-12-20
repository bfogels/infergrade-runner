"""Experimental: compare two finished public-benchmark runs, question by question.

Reads the two reports and their regrades. Asks no model and grades nothing. It refuses two
runs that differ in anything but the model file, and withholds a verdict when the runs
themselves cannot carry one.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import paired_difference as paired
from . import public_harness as lane

COMPARE_VERSION = "infergrade.public_harness_compare.experimental_v1"
MAX_CUT_OFF = 0.10  # share of replies that ran into the length limit
MAX_STRAY_THINKING = 0.02  # share of replies that hold thinking although it was switched off
_MAY_DIFFER = {"model", "port"}


def load(folder: Path) -> Dict[str, Any]:
    """A complete run, exactly as it was regraded. Everything that can be recomputed from its items is."""
    try:
        report, again = lane._load(folder / "report.json"), lane._load(folder / "rescore.json")
    except (OSError, ValueError):
        raise lane.HarnessError("each folder needs a finished run and its regrade; run `rescore` first") from None
    if report.get("report_version") != lane.REPORT_VERSION or report["state"] != "complete":
        raise lane.HarnessError("only complete runs can be compared")
    if again.get("report_sha256") != lane._digest(report):
        raise lane.HarnessError("the report is not the one that was regraded; run `rescore` again")
    panel = lane.load_panel(report["identity"]["panel_id"])
    metrics, items = lane.METRICS[panel["benchmark"]], report["items"]
    if report["identity_sha256"] != lane._digest(report["identity"]) or report["identity"]["panel_sha256"] != lane._digest(panel):
        raise lane.HarnessError("a run's settings or panel are not the recorded ones")
    if [item["item_id"] for item in items] != panel["item_ids"] or not all(
            item["status"] == "graded" and item["model_reply"] and all(_valid(item["scores"].get(name), name) for name in metrics) for item in items):
        raise lane.HarnessError("a run does not hold one valid grade for every question, in the panel's order")
    if not _same(lane.summarize(items, metrics), report["summary"]):
        raise lane.HarnessError("a run's summary does not match its items")
    totals = {name: sum(item["scores"][name] for item in items) / (len(items) if name in lane._CONTINUOUS else 1) for name in metrics}
    if again.get("identity_sha256") != report["identity_sha256"] or again.get("items") != len(items) or not again.get("harness_regrade_identical") \
            or again.get("authors_scorer_identical") is False or any(
                again["metrics"][name]["harness_regrade_mismatches"] or not _same(float(again["metrics"][name]["run"]), float(totals[name])) for name in metrics):
        raise lane.HarnessError("a run's regrade is missing or disagrees with it")
    return report


def _valid(score: Any, metric: str) -> bool:
    if metric == lane.scicode.STEPS:  # a count. Its steps are checked through the summary.
        return type(score) is int and score >= 0
    return type(score) in (int, float) and (0 <= score <= 1 if metric in lane._CONTINUOUS else score in (0, 1))


def _same(a: Any, b: Any) -> bool:
    """Equal, except that two machines may round the last digits of a fraction differently."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) and type(b) in (int, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def unfair(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> Optional[str]:
    """What else differs, so that a difference in scores would not be about the model file."""
    one, two = reference["identity"], candidate["identity"]
    other = sorted(key for key in set(one) | set(two) if key not in _MAY_DIFFER and one.get(key) != two.get(key))
    if other:
        return "the runs also differ in: " + ", ".join(other)
    if reference["evidence_tier"] != candidate["evidence_tier"]:
        return "one server was managed and the other was not"
    seen = [report.get("reported_server") or {} for report in (reference, candidate)]
    told = [key for key in ("build", "chat_template_sha256", "context_tokens_per_slot", "slots", "gpu_layers_offloaded", "gpu_layers_total") if seen[0].get(key) != seen[1].get(key)]
    return "the servers reported different values for: " + ", ".join(told) if told else None


def weak_spots(report: Mapping[str, Any]) -> List[str]:
    """Why this run cannot carry a verdict, whatever its scores are."""
    summary, found = report["summary"], []
    if report["evidence_tier"] != "managed_local_run":
        found.append("the server was not started by Runner, so its model file and settings are unproven")
    if summary["empty_answers"] > MAX_CUT_OFF * summary["scheduled"]:
        found.append("%d of %d replies were empty" % (summary["empty_answers"], summary["scheduled"]))
    if summary["hit_token_cap"] > MAX_CUT_OFF * summary["scheduled"]:
        found.append("%d of %d replies were cut off" % (summary["hit_token_cap"], summary["scheduled"]))
    if report["thinking"]["requested"] == "off" and summary["items_with_reasoning"] > MAX_STRAY_THINKING * summary["scheduled"]:
        found.append("thinking was off, yet %d of %d replies hold some" % (summary["items_with_reasoning"], summary["scheduled"]))
    if report["thinking"]["requested"] == "on" and not summary["items_with_reasoning"]:
        found.append("thinking was on, yet no reply holds any")
    return found


def _paired(reference: Mapping[str, Any], candidate: Mapping[str, Any], metric: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    return tuple({str(item["item_id"]): item["scores"][metric] for item in report["items"]} for report in (reference, candidate))  # type: ignore[return-value]


def compare(reference: Mapping[str, Any], candidate: Mapping[str, Any], margin: float, alpha: float = 0.05) -> Dict[str, Any]:
    """Candidate minus reference for every metric of the panel."""
    problem = unfair(reference, candidate)
    if problem:
        raise lane.HarnessError("these runs cannot be compared: " + problem)
    started = [{attempt["started_unix"] for attempt in report["attempts"]} for report in (reference, candidate)]
    if started[0] & started[1]:  # only one run can start at a time, so a shared start means shared replies
        raise lane.HarnessError("these are copies of one run, or share replies from one attempt")
    models = [report["identity"]["model"] for report in (reference, candidate)]
    weak = {name: weak_spots(report) for name, report in (("reference", reference), ("candidate", candidate))}
    results = {}
    for metric in lane.METRICS[lane.load_panel(reference["identity"]["panel_id"])["benchmark"]]:
        before, after = _paired(reference, candidate, metric)
        if metric == lane.scicode.STEPS:  # steps of one problem build on each other, so whole problems are resampled
            answer = paired.compare_groups(lane.scicode.step_changes(reference["items"], candidate["items"]), margin, alpha)
        elif metric in lane._CONTINUOUS:
            answer = paired.compare_groups({item: [after[item] - before[item]] for item in before}, margin, alpha)
        else:
            gains, losses, changed = paired.flips({item: value == 1 for item, value in before.items()}, {item: value == 1 for item, value in after.items()})
            answer = {**paired.compare(gains, losses, len(before), margin, alpha), "changed_items": changed}
        if any(weak.values()):
            answer.update(verdict="withheld", change_detected=None)  # also not the "damage" a control has to show
        answer["mean" if metric in lane._CONTINUOUS else "passed"] = {name: math.fsum(values.values()) / (len(values) if metric in lane._CONTINUOUS else 1)
                                                                     for name, values in (("reference", before), ("candidate", after))}
        results[metric] = answer
    replies = [[item["reply_sha256"] for item in report["items"]] for report in (reference, candidate)]
    return {"compare_version": COMPARE_VERSION, "experimental": True, "publishable": False, "panel_id": reference["identity"]["panel_id"],
            "protocol": reference["identity"]["protocol"], "reference": models[0], "candidate": models[1], "same_model_file": models[0].get("sha256") is not None
            and models[0].get("sha256") == models[1].get("sha256"), "identity_sha256": [reference["identity_sha256"], candidate["identity_sha256"]],
            "margin": margin, "alpha": alpha, "weak_spots": weak, "replies_that_differ": sum(a != b for a, b in zip(*replies)), "items": len(replies[0]), "metrics": results,
            **({"scicode": lane.scicode.comparison({"reference": reference["items"], "candidate": candidate["items"]})} if lane.scicode.STEPS in results else {})}


def run(reference: Path, candidate: Path, margin: float, alpha: float) -> Dict[str, Any]:
    if not 0 < margin < 1 or not 0 < alpha < 1:
        raise lane.HarnessError("--margin and --alpha are fractions between 0 and 1")
    if reference.resolve() == candidate.resolve():
        raise lane.HarnessError("a run cannot be compared with itself; use a repeat")
    return compare(load(reference), load(candidate), margin, alpha)
