"""Experimental: does a setup still answer document questions as well at its chosen load?

Compares two finished and regraded runs of one setup on the same questions: asked one at
a time, and asked several at once or with prompt caching. This is the only place where
runs at different loads are compared. Asks no model and grades nothing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from . import paired_difference as paired
from . import public_harness as lane
from . import public_harness_compare as pair
from . import public_harness_documents as documents

LOAD_CHECK_VERSION = "infergrade.public_harness_load_check.experimental_v1"
_SAME_SERVER = ("build", "chat_template_sha256", "context_tokens_per_slot", "gpu_layers_offloaded", "gpu_layers_total")


def unfair(alone: Mapping[str, Any], loaded: Mapping[str, Any]) -> Optional[str]:
    """What else differs, so that a change in answers would not be about the load."""
    one, two = alone["identity"], loaded["identity"]
    first, second = documents.load_of(one), documents.load_of(two)
    if not first or not second:
        return "only document panels record a load"
    if first["concurrency"] != 1:
        return "the run given as --alone asked %d questions at once" % first["concurrency"]
    if first == second:
        return "both runs had the same load; `compare` shows how much a repeat changes"
    one, two = _without_load(one), _without_load(two)
    other = sorted(key for key in set(one) | set(two) if one.get(key) != two.get(key))
    if other:
        return "the runs also differ in: " + ", ".join(other)
    if alone["evidence_tier"] != loaded["evidence_tier"]:
        return "one server was managed and the other was not"
    seen = [report.get("reported_server") or {} for report in (alone, loaded)]
    told = [key for key in _SAME_SERVER if seen[0].get(key) != seen[1].get(key)]
    if told:
        return "the servers reported different values for: " + ", ".join(told)
    started = [{attempt["started_unix"] for attempt in report["attempts"]} for report in (alone, loaded)]
    return "these are copies of one run, or share replies from one attempt" if started[0] & started[1] else None


def _without_load(identity: Mapping[str, Any]) -> Dict[str, Any]:
    """The recorded settings without the port and the load, which also sets `cache_prompt` in every request."""
    generation = identity["generation"]
    body = {key: value for key, value in generation["extra_body"].items() if key != "cache_prompt"}
    return {**{key: value for key, value in identity.items() if key not in ("port", *documents.load_of(identity))}, "generation": {**generation, "extra_body": body}}


def check(alone: Mapping[str, Any], loaded: Mapping[str, Any], margin: float, alpha: float = 0.05) -> Dict[str, Any]:
    """Loaded minus alone."""
    problem = unfair(alone, loaded)
    if problem:
        raise lane.HarnessError("these runs do not show the effect of a load: " + problem)
    (metric,) = lane.METRICS[documents.BENCHMARK]
    right = [{item["item_id"]: item["scores"][metric] == 1 for item in report["items"]} for report in (alone, loaded)]
    gained, lost, changed = paired.flips(*right)
    answer = paired.compare(gained, lost, len(right[0]), margin, alpha)
    weak: Dict[str, List[str]] = {name: pair.weak_spots(report) for name, report in (("alone", alone), ("loaded", loaded))}
    size, same_letter = len(right[0]), alone["load"]["same_letter_passes"]
    beats_guessing = alone["summary"]["scores"][metric]["wilson_95"][0] > same_letter / size
    if any(weak.values()):
        answer.update(verdict="withheld", change_detected=None)
    elif answer["verdict"] == "no_damage_beyond_margin" and not beats_guessing:
        answer["verdict"] = "withheld"
        weak["alone"].append("it is not shown to do better than always naming the same letter (%d of %d), so a loss might not show" % (same_letter, size))
    replies = [[item["reply_sha256"] for item in report["items"]] for report in (alone, loaded)]
    return {"load_check_version": LOAD_CHECK_VERSION, "experimental": True, "publishable": False, "panel_id": alone["identity"]["panel_id"], "protocol": alone["identity"]["protocol"],
            "model": alone["identity"]["model"], "server": alone["identity"]["server"], "load": {"alone": alone["load"], "loaded": loaded["load"]},
            "identity_sha256": [alone["identity_sha256"], loaded["identity_sha256"]], "weak_spots": weak,
            "passed": {"alone": sum(right[0].values()), "loaded": sum(right[1].values())}, **answer, "changed_items": changed,
            "replies_that_differ": sum(a != b for a, b in zip(*replies))}


def run(alone: Path, loaded: Path, margin: float, alpha: float) -> Dict[str, Any]:
    if not 0 < margin < 1 or not 0 < alpha < 1:
        raise lane.HarnessError("--margin and --alpha are fractions between 0 and 1")
    reports = [pair.load(folder) for folder in (alone, loaded)]
    for report in reports:
        if not isinstance(report.get("load"), dict):
            raise lane.HarnessError("only document panels record a load")
    return check(reports[0], reports[1], margin, alpha)
