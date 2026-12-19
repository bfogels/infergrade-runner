"""Experimental: compare two finished public-benchmark runs, question by question.

Reads the two reports and their regrades. Asks no model and grades nothing. It refuses two
runs that differ in anything but the model file, and withholds a verdict when the runs
themselves cannot carry one.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import paired_difference as paired
from . import public_harness as lane

COMPARE_VERSION = "infergrade.public_harness_compare.experimental_v1"
MAX_CUT_OFF = 0.10  # share of replies that ran into the length limit
MAX_STRAY_THINKING = 0.02  # share of replies that hold thinking although it was switched off
_MAY_DIFFER = {"model", "port"}


def load(folder: Path) -> Dict[str, Any]:
    """A complete run whose offline regrade agrees with it."""
    try:
        report, again = lane._load(folder / "report.json"), lane._load(folder / "rescore.json")
    except (OSError, ValueError):
        raise lane.HarnessError("each folder needs a finished run and its regrade; run `rescore` first") from None
    if report.get("report_version") != lane.REPORT_VERSION or report["state"] != "complete":
        raise lane.HarnessError("only complete runs can be compared")
    size = len(lane.load_panel(report["identity"]["panel_id"])["item_ids"])
    if len(report["items"]) != size or any(item["status"] != "graded" for item in report["items"]):
        raise lane.HarnessError("a run does not hold a grade for every question")
    if again.get("identity_sha256") != report["identity_sha256"] or again.get("items") != size or not again.get("harness_regrade_identical") \
            or again.get("authors_scorer_identical") is False:
        raise lane.HarnessError("a run's regrade is missing or disagrees with it")
    return report


def unfair(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> Optional[str]:
    """What else differs, so that a difference in scores would not be about the model file."""
    one, two = reference["identity"], candidate["identity"]
    other = sorted(key for key in set(one) | set(two) if key not in _MAY_DIFFER and one.get(key) != two.get(key))
    if other:
        return "the runs also differ in: " + ", ".join(other)
    if reference["evidence_tier"] != candidate["evidence_tier"]:
        return "one server was managed and the other was not"
    seen = [report.get("reported_server") or {} for report in (reference, candidate)]
    told = [key for key in ("build", "chat_template_sha256", "gpu_layers_offloaded", "gpu_layers_total") if seen[0].get(key) != seen[1].get(key)]
    return "the servers reported different values for: " + ", ".join(told) if told else None


def weak_spots(report: Mapping[str, Any]) -> List[str]:
    """Why this run cannot carry a verdict, whatever its scores are."""
    summary, found = report["summary"], []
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
    models = [report["identity"]["model"] for report in (reference, candidate)]
    weak = {name: weak_spots(report) for name, report in (("reference", reference), ("candidate", candidate))}
    results = {}
    for metric in lane.METRICS[lane.load_panel(reference["identity"]["panel_id"])["benchmark"]]:
        before, after = _paired(reference, candidate, metric)
        if metric in lane._CONTINUOUS:
            answer = paired.compare_groups({item: [after[item] - before[item]] for item in before}, margin, alpha)
        else:
            gains, losses, changed = paired.flips({item: value == 1 for item, value in before.items()}, {item: value == 1 for item, value in after.items()})
            answer = {**paired.compare(gains, losses, len(before), margin, alpha), "changed_items": changed}
        if any(weak.values()):
            answer.update(verdict="withheld")
        results[metric] = answer
    replies = [[item["reply_sha256"] for item in report["items"]] for report in (reference, candidate)]
    return {"compare_version": COMPARE_VERSION, "experimental": True, "publishable": False, "panel_id": reference["identity"]["panel_id"],
            "protocol": reference["identity"]["protocol"], "reference": models[0], "candidate": models[1], "same_model_file": models[0].get("sha256") is not None
            and models[0].get("sha256") == models[1].get("sha256"), "identity_sha256": [reference["identity_sha256"], candidate["identity_sha256"]],
            "margin": margin, "alpha": alpha, "weak_spots": weak, "replies_that_differ": sum(a != b for a, b in zip(*replies)), "items": len(replies[0]), "metrics": results}


def run(reference: Path, candidate: Path, margin: float, alpha: float) -> Dict[str, Any]:
    if not 0 < margin < 1 or not 0 < alpha < 1:
        raise lane.HarnessError("--margin and --alpha are fractions between 0 and 1")
    if reference.resolve() == candidate.resolve():
        raise lane.HarnessError("a run cannot be compared with itself; use a repeat")
    return compare(load(reference), load(candidate), margin, alpha)
