"""Experimental: does a setup still answer document questions as well at its chosen load?

Compares two finished and regraded runs of one setup on the same questions: asked one at
a time, and asked several at once or with prompt caching. This is the only place where
runs at different loads are compared. Asks no model and grades nothing.

Settings are chosen on a panel's first questions, so only the others can confirm a choice.
The two parts are never added up: a gain on the first would hide a loss on the others.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from . import paired_difference as paired
from . import public_harness as lane
from . import public_harness_compare as pair
from . import public_harness_documents as documents

LOAD_CHECK_VERSION = "infergrade.public_harness_load_check.experimental_v2"
_LOAD = ("concurrency", "prompt_cache", "generation.extra_body.cache_prompt")
(METRIC,) = lane.METRICS[documents.BENCHMARK]
_RESULTS = {"no_damage_beyond_margin": "no_loss_beyond_margin", "damage_beyond_margin": "loss_beyond_margin"}


def unfair(alone: pair.Report, loaded: pair.Report) -> Optional[str]:
    """What else differs, so that a change in answers would not be about the load."""
    first, second = (documents.load_of(report["identity"]) for report in (alone, loaded))
    if not first or not second or not all(isinstance(report.get("load"), dict) for report in (alone, loaded)):
        return "only document panels record a load"
    if first != {"concurrency": 1, "prompt_cache": False}:
        return "the run given as --alone needs concurrency 1 and prompt_cache false, or it could hide what they do; it had %d and %s" % (
            first["concurrency"], str(first["prompt_cache"]).lower())
    if first == second:
        return "both runs had the same load; `compare --repeat` shows how much a repeat changes"
    devices = [report["load"]["model_mb_by_device"] for report in (alone, loaded)]
    if devices[0] != devices[1]:
        return "the model was spread differently over the hardware"
    # Slots follow the load, so they differ on purpose.
    plain = [{**report, "reported_server": {**(report.get("reported_server") or {}), "slots": None}} for report in (alone, loaded)]
    return pair.unfair(*plain, _LOAD)


def _part(report: pair.Report, start: int, end: Optional[int]) -> Dict[str, Any]:
    """The run as if it had held only these questions, so that each part is judged by its own cut-off and empty replies."""
    items = report["items"][start:end]
    return {**report, "items": items, "summary": lane.summarize(items, lane.METRICS[documents.BENCHMARK])}


def _counts(alone: pair.Report, loaded: pair.Report) -> Dict[str, Any]:
    both = alone["items"], loaded["items"]
    return {"items": len(both[0]), **pair._answers(*both, METRIC), "passed": {name: int(sum(item["scores"][METRIC] for item in items)) for name, items in zip(("alone", "loaded"), both)},
            "replies_that_differ": sum(a["reply_sha256"] != b["reply_sha256"] for a, b in zip(*both))}


def _doubtful(items: Any) -> List[Dict[str, Any]]:
    """The items, with a reply that EvalScope could not read marked like one that was cut off: its grade says nothing about the answer."""
    return [{**item, "hit_token_cap": item["hit_token_cap"] or not item["answer_read"]} for item in items]


def _confirm(alone: pair.Report, loaded: pair.Report, same_letter: int, margin: float, alpha: float) -> Dict[str, Any]:
    """The verdict, from the questions that played no part in choosing the settings."""
    size, limit = len(alone["items"]), alone["identity"]["limits"]["output_tokens_per_item"]
    sides = {"alone": alone, "loaded": loaded}
    weak: Dict[str, List[str]] = {name: pair.weak_spots(report) for name, report in sides.items()}
    unread = {name: sum(not item["answer_read"] for item in report["items"]) for name, report in sides.items()}
    for name, count in unread.items():
        if count > pair.MAX_CUT_OFF * size:
            weak[name].append("in %d of %d replies EvalScope could not read an answer" % (count, size))

    def judged() -> Dict[str, Any]:
        return pair._three_ways(_doubtful(alone["items"]), _doubtful(loaded["items"]), limit, METRIC, margin, alpha, any(weak.values()))

    answer = judged()
    score = alone["summary"]["scores"][METRIC]
    if answer["verdict"] == "no_damage_beyond_margin" and not (score["wilson_95"][0] > same_letter / size and score["rate"] - same_letter / size >= margin):
        weak["alone"].append("it passed %d of %d. Always naming the same letter passes %d, and it must beat that clearly and by the margin, or a loss might not show"
                             % (score["passed"], size, same_letter))
        answer = judged()
    depends = answer.pop("budget_specific")
    answer.pop("budget_label")  # speaks of cut-off replies only
    ways = answer.pop("cut_off_check")
    result = "holds_only_as_graded" if answer["verdict"] in _RESULTS and depends else _RESULTS.get(answer["verdict"], answer["verdict"])
    lows = [ways[name]["interval"][0] for name in ("as_graded", "cut_off_counted_as_lost", "cut_off_counted_as_won")]
    return {"result": result, **_counts(alone, loaded), **answer, "weak_spots": weak,
            "cut_off_or_unread_check": {"in_either_run": ways["cut_off_in_either"], "cut_off": {name: sum(item["hit_token_cap"] for item in report["items"]) for name, report in sides.items()},
                                        "not_read": unread, "as_graded": ways["as_graded"], "all_counted_as_lost": ways["cut_off_counted_as_lost"], "all_counted_as_won": ways["cut_off_counted_as_won"]},
            # The interval's lower end, at its worst over the three ways of counting cut-off and unread replies.
            "loss_still_possible": max(0.0, -min(lows)), "smallest_margin_without_any_change": -paired.score_interval(0, 0, size, alpha)[0]}


def check(alone: pair.Report, loaded: pair.Report, margin: float, alpha: float = 0.05) -> Dict[str, Any]:
    """Loaded minus alone."""
    problem = unfair(alone, loaded)
    if problem:
        raise lane.HarnessError("these runs do not show the effect of a load: " + problem)
    pair._no_shared_attempt([alone, loaded])
    panel = lane.load_panel(alone["identity"]["panel_id"])
    chosen = panel["selection_items"]
    if len(panel["item_ids"]) > chosen:
        confirmation = _confirm(_part(alone, chosen, None), _part(loaded, chosen, None), panel["same_letter_passes_after_selection"], margin, alpha)
        says = ("with %d questions, a loss of up to %.1f points is still possible; without a single changed answer it would be %.1f"
                % (confirmation["items"], 100 * confirmation["loss_still_possible"], 100 * confirmation["smallest_margin_without_any_change"]))
    else:
        confirmation, says = None, "every question of this panel serves to choose settings, so it can confirm nothing"
    return {"load_check_version": LOAD_CHECK_VERSION, "experimental": True, "publishable": False, "analysis": {**pair._analysis(), "load_check_sha256": lane._sha256_file(Path(__file__))},
            "panel_id": panel["panel_id"], "protocol": alone["identity"]["protocol"], "model": alone["identity"]["model"], "server": alone["identity"]["server"],
            "load": {"alone": alone["load"], "loaded": loaded["load"]}, "identity_sha256": {"alone": alone["identity_sha256"], "loaded": loaded["identity_sha256"]},
            "margin": margin, "alpha": alpha, "result": confirmation["result"] if confirmation else "withheld", "says": says, "confirmation": confirmation,
            "selection": {**_counts(_part(alone, 0, chosen), _part(loaded, 0, chosen)), "note": "settings may have been chosen on these questions, so they take no part in the result"},
            "notes": ["The result holds only if no setting was chosen after seeing answers to the confirmation questions. Nothing here can check that.",
                      "Nothing proves that both runs used the same machine.",
                      *(["Prompt caching was hardly tested: each document is asked about once, and the server reused %s of %d prompt tokens. Follow-up questions on a cached document are not covered."
                         % (loaded["load"]["reused_input_tokens"] if loaded["load"]["reused_input_tokens"] is not None else "an unknown number", loaded["summary"]["input_tokens"])]
                        if loaded["load"]["prompt_cache"] else [])]}


def run(alone: Path, loaded: Path, margin: float, alpha: float) -> Dict[str, Any]:
    if not 0 < margin < 1 or not 0 < alpha < 1:
        raise lane.HarnessError("--margin and --alpha are fractions between 0 and 1")
    (one,), (two,) = pair._reports(alone, loaded)
    return check(one, two, margin, alpha)
