"""What finished public-benchmark replies show beside their score: length, time, and answers that were finished.

Pure functions over the items of a report. Asks no model, reads no reply and grades nothing:
"correct" is always the harness's own grade. See "Compare two runs" in docs/public_harness_lane.md.
"""
from __future__ import annotations

from collections import Counter
import math
import statistics
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence

OBSERVED_VERSION = "infergrade.public_harness_observed.experimental_v1"
SECONDS = (10, 30, 60, 120, 240)
TOKENS = tuple(2 ** power for power in range(8, 17))  # 256 to 65,536, as far as a run's own limit goes
TIMING = "indicative: taken during a quality run, on a machine that other programs may have used"
CURVES = ("observed in this run: the share of all scheduled items that were correct and finished in fewer than this many tokens. "
          "Not a score of cut-off replies")
Items = Sequence[Mapping[str, Any]]


def finished(item: Mapping[str, Any]) -> bool:
    """The reply ended by itself and says something. A correct grade alone does not prove that."""
    return item["status"] == "graded" and not item["hit_token_cap"] and not item["empty_answer"]


def measured(item: Mapping[str, Any], name: str) -> Optional[float]:
    """A count or time of zero or less was not measured. Missing stays missing."""
    value = item.get(name)
    return value if type(value) in (int, float) and 0 < value < math.inf else None


def spread(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """A missing value ranks as the largest. So it can only make a run look slower, and leaves no total."""
    known = sorted(value for value in values if value is not None)
    ranked = known + [math.inf] * (len(values) - len(known))
    found = {"median": statistics.median(ranked), "p95": ranked[-(-95 * len(ranked) // 100) - 1], "longest": ranked[-1], "total": sum(ranked)}
    return {**{name: value if value < math.inf else None for name, value in found.items()}, "missing": len(values) - len(known)}


def within(item: Mapping[str, Any], metric: str, tokens: int) -> bool:
    """Correct, and finished in fewer tokens. A reply that ended by itself at exactly this length is left out, so the curve can only be too low."""
    length = measured(item, "output_tokens")
    return finished(item) and item["scores"][metric] == 1 and length is not None and length < tokens


def curve(items: Items, metric: str, limit: int) -> List[Dict[str, Any]]:
    """Nothing is said beyond the run's own limit."""
    return [_reached("tokens", tokens, sum(within(item, metric, tokens) for item in items), len(items))
            for tokens in (*(tokens for tokens in TOKENS if tokens < limit), limit)]


def _reached(unit: str, within: int, reached: int, scheduled: int) -> Dict[str, Any]:
    return {unit: within, "items": reached, "share": reached / scheduled}


def token_limit(limit: int, many_replies: bool) -> Dict[str, Optional[int]]:
    """A limit on a single reply does not bound a conversation or a whole problem."""
    if many_replies:
        return {"output_tokens_per_item_limit": None, "output_tokens_per_reply_limit": limit}
    return {"output_tokens_per_item_limit": limit}


def observed(items: Items, metrics: Sequence[str], continuous: Collection[str], limit: int, *, multi_timing: Optional[str] = None) -> Dict[str, Any]:
    """One run, or all runs of one setup. Shares are always of every scheduled item."""
    many_replies = multi_timing is not None
    seconds, tokens = (spread([measured(item, name) for item in items]) for name in ("seconds", "output_tokens"))
    result: Dict[str, Any] = {
        "observed_version": OBSERVED_VERSION, **token_limit(limit, many_replies), "scheduled": len(items),
        # An item without a saved reply has none of these marks, and is in none of the counts.
        "finished": sum(map(finished, items)), "cut_off": sum(bool(item.get("hit_token_cap")) for item in items),
        "empty": sum(bool(item.get("empty_answer")) for item in items),
        "only_thinking": sum(bool(item.get("empty_answer")) and item.get("reasoning_characters", 0) > 0 for item in items),
        # Cut off, or with thinking in the visible text: the reply may not hold a final answer.
        "uncertain": sum(bool(item.get("inline_think_tag") or (item.get("hit_token_cap") and not item.get("empty_answer"))) for item in items),
        "seconds": seconds, "output_tokens": tokens, "timing": TIMING + ". Uses " + multi_timing if multi_timing else TIMING, "curves": None if many_replies else CURVES, "metrics": {}}
    for metric in metrics:
        if metric in continuous:
            result["metrics"][metric] = None  # neither right nor wrong, so there is no correct answer to count
            continue
        right = [item for item in items if item["scores"] and item["scores"][metric] == 1]
        good = [item for item in right if finished(item)]
        times = [measured(item, "seconds") for item in good]
        result["metrics"][metric] = {
            "correct": len(right), "correct_and_finished": len(good), "correct_but_cut_off": sum(item["hit_token_cap"] for item in right),
            # All time and tokens spent, also on wrong answers. Null without a success or with a missing value.
            **{name + "_per_correct_finished_answer": total / len(good) if good and total is not None else None
               for name, total in (("seconds", seconds["total"]), ("output_tokens", tokens["total"]))},
            "correct_and_finished_within_seconds": [_reached("seconds", limit_s, sum(time is not None and time <= limit_s for time in times), len(items))
                                                    for limit_s in SECONDS],
            "correct_and_finished_within_tokens": None if many_replies else curve(items, metric, limit)}
    return result


def same(a: Any, b: Any) -> bool:
    """Equal, except that two machines may round the last digits of a fraction differently."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and type(b) in (int, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def generation_problem(attempts: Sequence[Mapping[str, Any]], items: Items, *, many_replies: bool, most_replies_per_item: Optional[int] = None) -> Optional[str]:
    """Require server coverage even on resume. An interrupted attempt can lose one reply before saving it.

    Where an item is many replies, an item that was under way when an attempt was stopped is asked again from its first message,
    so the attempt can have left as many generations as an item has replies: the benchmark's own most (`most_replies_per_item`,
    for a caller that knows it), and never fewer than the longest item of this run. A request that the harness asked again left
    a generation too, and each item says how many (`failed_attempts`, `generations_passed_over`). For single replies nothing
    of this applies, and the allowance stays one reply for each interrupted attempt.
    """
    if not attempts:
        return "the report has no attempts"
    generated = 0
    for attempt in attempts:
        logged = attempt.get("server_logged") if isinstance(attempt, dict) else None
        count = logged.get("generations") if isinstance(logged, dict) else None
        if type(count) is not int or count < 0:
            return "an attempt has no valid server generation count"
        generated += count
    required, spare = len(items), len(attempts) - 1
    if many_replies:
        lengths = [item.get("reply_tokens") for item in items]
        if any(not isinstance(tokens, list) or not tokens for tokens in lengths):
            return "a multi-reply item lacks its per-reply record"
        required = sum(len(tokens) for tokens in lengths)
        asked_again = sum(count for item in items for count in (item.get("failed_attempts"), item.get("generations_passed_over")) if type(count) is int and count > 0)
        spare = (len(attempts) - 1) * max(most_replies_per_item or 0, *map(len, lengths)) + asked_again
    if generated < required:
        return "the server logged only %d generations for %d replies" % (generated, required)
    if generated > required + spare:
        return "the server generated %d replies for %d questions, so some were asked again" % (generated, len(items))
    return None


def observed_problem(report: Mapping[str, Any], metrics: Sequence[str], continuous: Collection[str], *, multi_timing: Optional[str] = None) -> Optional[str]:
    """Why the `observed` section of a complete report cannot stand: it is worked out again from the report's items."""
    shown = report["observed"]
    if not isinstance(shown, dict) or shown.get("observed_version") != OBSERVED_VERSION:
        return "another Runner version worked out its lengths and times"
    limit = report["identity"]["limits"]["output_tokens_per_item"]
    return None if same(observed(report["items"], metrics, continuous, limit, multi_timing=multi_timing), shown) else "its lengths and times do not match its items"


def both(before: Sequence[bool], after: Sequence[bool], names: Sequence[str]) -> Dict[str, int]:
    """Counts of (yes, yes), (no, no), (no, yes) and (yes, no), under the given names."""
    counted = Counter(zip(before, after))
    return {name: counted[pair] for name, pair in zip(names, ((True, True), (False, False), (False, True), (True, False)))}


def side_by_side(before: Items, after: Items, *, multi_timing: Optional[str] = None) -> Dict[str, Any]:
    """Length, time and finished replies on the same questions. Ratios are candidate over comparator."""
    result: Dict[str, Any] = {"timing": TIMING + ". Uses " + multi_timing if multi_timing else TIMING, "finished": both(list(map(finished, before)), list(map(finished, after)),
                                                                 ("both", "neither", "only_candidate", "only_comparator"))}
    for name in ("seconds", "output_tokens"):
        pairs = [(measured(a, name), measured(b, name)) for a, b in zip(before, after)]
        missing = sum(None in pair for pair in pairs)
        # A slow reply is the likeliest to lose its time, so no ratio is made from the rest.
        result[name] = {"missing_in_either": missing, "median_ratio": None, "total_ratio": None, "median_difference": None, "candidate_lower_on": None} if missing else {
            "missing_in_either": 0, "median_ratio": statistics.median(b / a for a, b in pairs), "total_ratio": sum(b for _, b in pairs) / sum(a for a, _ in pairs),
            "median_difference": statistics.median(b - a for a, b in pairs), "candidate_lower_on": sum(b < a for a, b in pairs)}
    return result
