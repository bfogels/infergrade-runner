"""Experimental: does a change hurt, per capability, from paired results on identical items?

Pure functions over counts and per-item values. Reads no files. Not used by any
released score, recommendation or Hub surface. See docs/paired_difference.md.

Difference is always candidate minus reference, as a fraction. "No damage" needs the
whole interval above a margin chosen before the run, and "damage" needs all of it below.
The rest is unresolved, even when a loss is certain but its size is not.
"No damage" is not "equivalent": it leaves a gain of any size open. That needs both ends
of the interval inside the margin, and more items.
"""

from __future__ import annotations

from functools import lru_cache
import math
import random
from statistics import NormalDist
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

Interval = Tuple[float, float]
# With fewer changed groups, resampling often never sees one kind of change and its
# interval collapses on that side. See docs/paired_difference.md for the error rates.
MIN_CHANGED_GROUPS = 10


class TooFewChanges(ValueError):
    """Grouped results changed too rarely for an interval. The answer is "unresolved"."""


def _check(gains: int, losses: int, items: int, alpha: float) -> None:
    if any(type(value) is not int for value in (gains, losses, items)) or min(gains, losses) < 0 \
            or items < 1 or gains + losses > items:
        raise ValueError("gains, losses and items must be whole numbers with gains + losses <= items")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")


def _score(gains: int, losses: int, items: int, difference: float) -> float:
    """Tango's (1998) score statistic for a paired difference in proportions."""
    a = 2 * items
    b = -gains - losses + (2 * items - gains + losses) * difference
    c = -losses * difference * (1 - difference)
    nuisance = (math.sqrt(max(0.0, b * b - 4 * a * c)) - b) / (2 * a)
    variance = items * (2 * nuisance + difference * (1 - difference))
    distance = gains - losses - items * difference
    if variance <= 1e-12:
        return 0.0 if abs(distance) < 1e-9 else math.copysign(math.inf, distance)
    return distance / math.sqrt(variance)


def score_interval(gains: int, losses: int, items: int, alpha: float = 0.05) -> Interval:
    """Two-sided interval for pass/fail items. Keeps its width when few or no items flip."""
    _check(gains, losses, items, alpha)
    z, centre = NormalDist().inv_cdf(1 - alpha / 2), (gains - losses) / items

    def edge(outside: float, sign: int) -> float:
        inside = centre
        for _ in range(60):
            middle = (inside + outside) / 2
            if sign * _score(gains, losses, items, middle) <= z:
                inside = middle
            else:
                outside = middle
        return inside

    return edge(-1.0, 1), edge(1.0, -1)


def clustered_interval(differences: Mapping[str, Sequence[float]], alpha: float = 0.05, *, resamples: Optional[int] = None,
                       seed: int = 20261219) -> Interval:
    """Interval for the mean per-item difference when items come in groups.

    Use for whole BFCL conversations, whole SciCode problems and continuous MRCR scores.
    Groups are resampled whole, with a bootstrap-t so unequal groups keep their spread.
    Raises TooFewChanges rather than return an interval it cannot support.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    resamples = max(4000, math.ceil(40 / alpha)) if resamples is None else resamples
    if resamples * alpha / 2 < 20:
        raise ValueError("this confidence level needs at least %d resamples" % math.ceil(40 / alpha))
    groups = [list(values) for _, values in sorted(differences.items())]
    if not groups or any(not group or not all(math.isfinite(value) for value in group) for group in groups):
        raise ValueError("every group needs at least one item, and every value must be a number")
    if sum(any(value != 0 for value in group) for group in groups) < MIN_CHANGED_GROUPS:
        raise TooFewChanges("fewer than %d groups changed" % MIN_CHANGED_GROUPS)
    sums, sizes = [math.fsum(group) for group in groups], [len(group) for group in groups]

    def ratio(index: Sequence[int]) -> Tuple[float, float]:
        total, count = math.fsum(sums[i] for i in index), sum(sizes[i] for i in index)
        mean, k = total / count, len(index)
        return mean, math.sqrt(k / (k - 1) * math.fsum((sums[i] - mean * sizes[i]) ** 2 for i in index)) / count

    mean, error = ratio(range(len(groups)))
    if error <= 1e-9 * max(1.0, abs(mean)):
        raise TooFewChanges("every group changed by the same amount, so the spread cannot be estimated")
    rng, pivots = random.Random(seed), []
    for _ in range(resamples):
        sample_mean, sample_error = ratio([rng.randrange(len(groups)) for _ in groups])
        pivots.append((sample_mean - mean) / sample_error if sample_error else math.copysign(math.inf, sample_mean - mean))
    pivots.sort()
    low, high = pivots[int(resamples * alpha / 2)], pivots[min(resamples - 1, int(resamples * (1 - alpha / 2)))]
    if math.isinf(low) or math.isinf(high):
        raise TooFewChanges("too few different groups to resample")
    return mean - high * error, mean - low * error


def transfer_interval(here: Mapping[str, int], there: Mapping[str, int], alpha: float = 0.05) -> Interval:
    """Interval for (difference on one machine) minus (the same difference on another).

    Each argument gives every item's change on that machine: 1 gained, -1 lost, 0 same.
    Adds up two intervals, each with half the error budget. That holds however the two
    machines are related, including rare opposite changes that no panel may show.
    """
    if set(here) != set(there) or not here:
        raise ValueError("both machines must cover the same, non-empty set of items")
    bounds = []
    for values in (here, there):
        changes = list(values.values())
        if any(type(value) is not int or value not in (-1, 0, 1) for value in changes):
            raise ValueError("each item's change must be 1, 0 or -1")
        bounds.append(score_interval(changes.count(1), changes.count(-1), len(changes), alpha / 2))
    return bounds[0][0] - bounds[1][1], bounds[0][1] - bounds[1][0]


def items_to_clear(flip_rate: float, margin: float, difference: float = 0.0, alpha: float = 0.05, power: float = 0.8) -> Optional[int]:
    """Items for "no damage" to be the answer about this often, if the true difference is `difference`.

    Too few for "equivalent": see items_for_equivalence. A planning estimate, and optimistic when
    few items flip, because one flip then moves the interval a lot: docs/paired_difference.md has
    the real chances. None if that difference is itself at or beyond the margin: no panel would clear it.
    """
    if not 0 <= flip_rate <= 1 or not 0 < margin < 1 or not -1 <= difference <= 1:
        raise ValueError("flip_rate, margin and difference must be fractions")
    gap = margin + min(0.0, difference)
    if gap <= 0:
        return None
    reach = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return max(math.ceil(flip_rate * (reach / gap) ** 2), fewest_items(margin, alpha))


def items_for_equivalence(flip_rate: float, margin: float, difference: float = 0.0, alpha: float = 0.05, power: float = 0.8) -> Optional[int]:
    """Items for both ends of the interval to lie inside the margin about this often, if the true difference is `difference`.

    Never fewer than items_to_clear, and a third more if nothing really changed (at 80% power). A gain and
    a loss of one size need the same number. The same kind of estimate, and more optimistic at few flips.
    """
    near = items_to_clear(flip_rate, margin, -abs(difference), alpha, power)
    # Missing the nearer side half as often is always enough, because the other side is missed no more often.
    enough = items_to_clear(flip_rate, margin, -abs(difference), alpha, (1 + power) / 2)
    if near is None or enough is None:
        return None
    normal, reach = NormalDist(), NormalDist().inv_cdf(1 - alpha / 2)

    def chance(items: int) -> float:
        error = math.sqrt(flip_rate / items)
        return sum(normal.cdf((margin + side * abs(difference)) / error - reach) for side in (-1, 1)) - 1

    low, high = near - 1, enough
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if chance(middle) >= power else (middle, high)
    return high


def _binomial(count: int, p: float) -> List[Tuple[int, float]]:
    """(k, chance) for all but about one in 10^12 of the outcomes."""
    if p <= 0 or p >= 1:
        return [(count if p >= 1 else 0, 1.0)]
    middle, reach = count * p, 8 * math.sqrt(count * p * (1 - p)) + 12
    whole, yes, no = math.lgamma(count + 1), math.log(p), math.log1p(-p)
    return [(k, math.exp(whole - math.lgamma(k + 1) - math.lgamma(count - k + 1) + k * yes + (count - k) * no))
            for k in range(max(0, math.floor(middle - reach)), min(count, math.ceil(middle + reach)) + 1)]


def _first_gain(flipped: int, items: int, at: float, beyond: float) -> int:
    """The fewest gains among the flipped items that put the score above `beyond`, or flipped + 1."""
    enough, too_few = flipped + 1, -1
    while enough - too_few > 1:
        middle = (enough + too_few) // 2
        enough, too_few = (middle, too_few) if _score(middle, flipped - middle, items, at) > beyond else (enough, middle)
    return enough


@lru_cache(maxsize=256)
def chance_if_unchanged(items: int, flip_rate: float, margin: float, alpha: float = 0.05) -> Optional[Tuple[float, float]]:
    """Exact chance of ("no damage", "equivalent") if items flip at this rate, both ways alike. What a planned size really delivers.

    None above 2,000 expected flips, where it takes long and the plans' approximation is close.
    """
    if items * flip_rate > 2000:
        return None
    z, clear, equivalent = NormalDist().inv_cdf(1 - alpha / 2), 0.0, 0.0
    for flipped, weight in _binomial(items, flip_rate):
        least = _first_gain(flipped, items, -margin, z)
        for gains, share in _binomial(flipped, 0.5):
            clear += weight * share * (gains >= least)
            equivalent += weight * share * (least <= gains <= flipped - least)
    return clear, equivalent


@lru_cache(maxsize=64)
def worst_errors(items: int, margin: float, alpha: float = 0.05) -> Optional[Dict[str, float]]:
    """How often compare() gives each wrong answer with exactly this many items, by enumeration. alpha / 2 is nominal.

    The true loss equals the margin, or is zero for `loss_detected`. Gains are the mirror image. The worst over
    flip rates from the margin (0.1 points for zero) in steps of 0.1 points to 10% and of 2 points to 50%, so
    a rate in between could be a little worse. None above 1,000 items: not computed.
    Every item has the same chances here, as if drawn at random from one population. A fixed set of unequal items can
    do worse: see "A fixed set of questions" in docs/paired_difference.md.
    """
    if items > 1000:
        return None
    z = NormalDist().inv_cdf(1 - alpha / 2)
    clear, damage, lost = ([_first_gain(flipped, items, at, beyond) for flipped in range(items + 1)] for at, beyond in ((-margin, z), (-margin, -z), (0.0, -z)))
    worst = dict.fromkeys(("no_damage_beyond_margin", "damage_beyond_margin", "equivalent_within_margin", "loss_detected"), 0.0)
    for truth in (margin, 0.0):
        first = truth or 0.001
        for rate in [first, *(step / 1000 for step in range(1, 101) if step / 1000 > first), *(step / 100 for step in range(12, 51, 2) if step / 100 > first)]:
            found = dict.fromkeys(worst, 0.0)
            for flipped, weight in _binomial(items, rate):
                for gains, share in _binomial(flipped, (rate - truth) / (2 * rate)):
                    chance = weight * share
                    if not truth:
                        found["loss_detected"] += chance * (gains < lost[flipped])
                    elif gains >= clear[flipped]:
                        found["no_damage_beyond_margin"] += chance
                        found["equivalent_within_margin"] += chance * (gains <= flipped - clear[flipped])
                    elif gains < damage[flipped]:
                        found["damage_beyond_margin"] += chance
            worst = {name: max(worst[name], found[name]) for name in worst}
    return worst


@lru_cache(maxsize=256)
def fewest_items(margin: float, alpha: float = 0.05) -> int:
    """The smallest panel that clears the margin, on both sides, when not one item flips."""
    low, high = 0, 1
    while score_interval(0, 0, high, alpha)[0] <= -margin:
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if score_interval(0, 0, middle, alpha)[0] > -margin else (middle, high)
    return high


def verdict(interval: Interval, margin: float) -> str:
    """Both answers need the whole interval on their side of the margin."""
    if not 0 < margin < 1:
        raise ValueError("margin must be a fraction above 0")
    low, high = interval
    return "no_damage_beyond_margin" if low > -margin else "damage_beyond_margin" if high < -margin else "unresolved"


def _answer(interval: Optional[Interval], difference: float, margin: float, alpha: float) -> Dict[str, Any]:
    low, high = interval or (None, None)
    return {"difference": difference, "interval": None if interval is None else [low, high], "confidence": 1 - alpha, "margin": margin,
            "verdict": "unresolved" if interval is None else verdict(interval, margin),
            # Beyond chance, in whichever direction, whatever the margin says.
            "change_detected": None if interval is None else "gain" if low > 0 else "loss" if high < 0 else None}


def plausible_flip_rate(flipped: int, items: int) -> float:
    """What the plans assume. No flips seen still allows a flip rate of about 3 / items."""
    return min(1.0, max(flipped, 3) / items)


def compare(gains: int, losses: int, items: int, margin: float, alpha: float = 0.05) -> Dict[str, Any]:
    """The whole answer for one capability with independent pass/fail items.

    `items` counts different questions. Counts cannot show whether some of them are repeats, other seeds
    or other models on one question, and those give false answers: use compare_groups, one group a question.
    The stated confidence is for items drawn at random from the population that the answer is about.
    """
    answer = _answer(score_interval(gains, losses, items, alpha), (gains - losses) / items, margin, alpha)
    rate, plausible = (gains + losses) / items, plausible_flip_rate(gains + losses, items)
    low, high = answer["interval"]

    def plans(wanted: bool, size: Callable[..., Optional[int]]) -> Dict[str, Optional[int]]:
        needed = {name: size(plausible, margin, difference, alpha) if wanted else None
                  for name, difference in (("if_nothing_really_changed", 0.0), ("if_this_difference_is_real", answer["difference"]))}
        return {name: count if count is not None and count > items else None for name, count in needed.items()}  # a smaller number explains nothing

    return {"items": items, "gains": gains, "losses": losses, "flip_rate": rate, **answer,
            "items_to_clear": plans(answer["verdict"] == "unresolved", items_to_clear),
            # Still open on either side: neither inside the margin nor beyond it.
            "items_for_equivalence": plans(not transfers((low, high), margin) and low <= margin and high >= -margin, items_for_equivalence)}


def _include_unseen_groups(interval: Interval, mean: float, sizes: Sequence[int], alpha: float) -> Interval:
    """Also cover one unobserved group type at either extreme of the score range.

    A type with frequency p is missed in n independent draws with probability
    (1-p)**n. Stress the observed mean at the per-tail threshold, weighting a
    missed group like the largest observed one. This can only widen the interval.
    """
    p = -math.expm1(math.log(alpha / 2) / len(sizes))
    unseen = p * max(sizes)
    share = unseen / (unseen + (1 - p) * sum(sizes) / len(sizes))
    return min(interval[0], mean - share * (1 + mean)), max(interval[1], mean + share * (1 - mean))


def compare_groups(differences: Mapping[str, Sequence[float]], margin: float, alpha: float = 0.05, **options: Any) -> Dict[str, Any]:
    """The whole answer for grouped or continuous results. Unresolved if too little changed to tell.

    Resampled intervals run narrow, so this one is built with half the error budget.
    """
    if not 0 < margin < 1:
        raise ValueError("margin must be a fraction above 0")
    values, reason = [value for group in differences.values() for value in group], None
    if any(abs(value) > 1 for value in values):
        raise ValueError("every difference must be a fraction from -1 to 1")  # the allowance for unseen groups rests on it
    try:
        interval: Optional[Interval] = clustered_interval(differences, alpha / 2, **options)
    except TooFewChanges as error:
        interval, reason = None, str(error)
    mean = math.fsum(values) / len(values)
    if interval is not None:
        interval = _include_unseen_groups(interval, mean, [len(group) for group in differences.values()], alpha / 2)
    answer = _answer(interval, mean, margin, alpha / 2)
    # Repeated binary draws can give a fractional change per question. Extra draws
    # cannot reveal rare failures on questions missing from the panel.
    fractional = any(value not in (-1, 0, 1) for value in values) or any(
        math.fsum(group) / len(group) not in (-1, 0, 1) for group in differences.values())
    if answer["verdict"] == "no_damage_beyond_margin" and fractional and len(differences) < fewest_items(margin, alpha):
        # The interval and any detected change still stand.
        answer["verdict"], reason = "unresolved", "fewer than %d groups cannot rule out a rare collapse" % fewest_items(margin, alpha)
    return {"groups": len(differences), "items": len(values), **answer, "withheld_because": reason}


def transfers(interval: Interval, tolerance: float) -> bool:
    """A difference measured on one machine may be used for another only if this holds."""
    return -tolerance < interval[0] and interval[1] < tolerance


def family_alpha(comparisons: int, alpha: float = 0.05) -> float:
    """Split the error budget when several capabilities or files share one claim (Bonferroni)."""
    if type(comparisons) is not int or comparisons < 1:
        raise ValueError("comparisons must be a whole number above 0")
    return alpha / comparisons


def flips(reference: Mapping[str, bool], candidate: Mapping[str, bool]) -> Tuple[int, int, List[str]]:
    """(gains, losses, changed item ids). Refuses two different item sets, and an item without a grade."""
    if set(reference) != set(candidate) or not reference:
        raise ValueError("both runs must cover the same, non-empty set of items")
    if any(type(grade) is not bool for side in (reference, candidate) for grade in side.values()):
        raise ValueError("every item needs a grade of true or false on both sides")
    changed = sorted(item for item in reference if reference[item] != candidate[item])
    gains = sum(candidate[item] for item in changed)
    return gains, len(changed) - gains, changed
