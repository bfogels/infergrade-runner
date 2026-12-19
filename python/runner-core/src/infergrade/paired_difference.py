"""Experimental: does a change hurt, per capability, from paired results on identical items?

Pure functions over counts and per-item values. Reads no files. Not used by any
released score, recommendation or Hub surface. See docs/paired_difference.md.

Difference is always candidate minus reference, as a fraction. A verdict needs the
whole interval on one side of a margin chosen before the run. Everything else is
"unresolved", with an estimate of the items that would settle it.
"""

from __future__ import annotations

import math
import random
from statistics import NormalDist
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

Interval = Tuple[float, float]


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


def clustered_interval(differences: Mapping[str, Sequence[float]], alpha: float = 0.05, *, resamples: int = 4000,
                       seed: int = 20261219) -> Interval:
    """Interval for the mean per-item difference when items come in groups.

    Use for whole BFCL conversations, whole SciCode problems and continuous MRCR scores.
    Groups are resampled whole, with a bootstrap-t so unequal groups keep their spread.
    """
    groups = [list(values) for _, values in sorted(differences.items())]
    if len(groups) < 10 or any(not group for group in groups):
        raise ValueError("a clustered interval needs at least 10 non-empty groups")
    sums, sizes = [math.fsum(group) for group in groups], [len(group) for group in groups]

    def ratio(index: Sequence[int]) -> Tuple[float, float]:
        total, count = math.fsum(sums[i] for i in index), sum(sizes[i] for i in index)
        mean, k = total / count, len(index)
        return mean, math.sqrt(k / (k - 1) * math.fsum((sums[i] - mean * sizes[i]) ** 2 for i in index)) / count

    mean, error = ratio(range(len(groups)))
    if error == 0:
        raise ValueError("every group changed by the same amount, so the spread cannot be estimated")
    rng, pivots = random.Random(seed), []
    for _ in range(resamples):
        sample_mean, sample_error = ratio([rng.randrange(len(groups)) for _ in groups])
        pivots.append((sample_mean - mean) / sample_error if sample_error else math.copysign(math.inf, sample_mean - mean))
    pivots.sort()
    low, high = pivots[int(resamples * alpha / 2)], pivots[min(resamples - 1, int(resamples * (1 - alpha / 2)))]
    return mean - high * error, mean - low * error


def transfer_interval(here: Tuple[int, int], there: Tuple[int, int], items: int, alpha: float = 0.05) -> Interval:
    """Interval for (difference on one machine) minus (the same difference on another).

    Each argument is (gains, losses) on the same items. Combines two score intervals
    (MOVER) as if they were independent. Shared items normally make the two agree more,
    which only makes this wider than necessary.
    """
    first, second = score_interval(*here, items, alpha), score_interval(*there, items, alpha)
    a, b = (here[0] - here[1]) / items, (there[0] - there[1]) / items
    return (a - b - math.hypot(a - first[0], second[1] - b), a - b + math.hypot(first[1] - a, b - second[0]))


def items_needed(flip_rate: float, margin: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Items for an interval to clear the margin this often when nothing really changed."""
    if not 0 < flip_rate <= 1 or not 0 < margin < 1:
        raise ValueError("flip_rate and margin must be fractions above 0")
    reach = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return math.ceil(flip_rate * (reach / margin) ** 2)


def verdict(interval: Interval, margin: float) -> str:
    """One question: is there damage beyond the margin fixed before the run?"""
    if not 0 < margin < 1:
        raise ValueError("margin must be a fraction above 0")
    low, high = interval
    if low > -margin:
        return "no_damage_beyond_margin"
    return "damage_detected" if high < 0 else "unresolved"


def compare(gains: int, losses: int, items: int, margin: float, alpha: float = 0.05) -> Dict[str, Any]:
    """The whole answer for one capability. `detects_change` ignores the margin."""
    interval = score_interval(gains, losses, items, alpha)
    outcome, flips = verdict(interval, margin), (gains + losses) / items
    needed: Optional[int] = None
    if outcome == "unresolved":
        # With no flips seen, plan for the most that 95% confidence still allows.
        needed = max(items + 1, items_needed(min(1.0, max(flips, 3 / items)), margin, alpha))
    return {"items": items, "gains": gains, "losses": losses, "flip_rate": flips, "difference": (gains - losses) / items,
            "interval": list(interval), "confidence": 1 - alpha, "margin": margin, "verdict": outcome,
            "detects_change": interval[0] > 0 or interval[1] < 0, "items_needed_estimate": needed}


def transfers(interval: Interval, tolerance: float) -> bool:
    """A difference measured on one machine may be used for another only if this holds."""
    return -tolerance < interval[0] and interval[1] < tolerance


def family_alpha(comparisons: int, alpha: float = 0.05) -> float:
    """Split the error budget when several capabilities or files share one claim (Bonferroni)."""
    if type(comparisons) is not int or comparisons < 1:
        raise ValueError("comparisons must be a whole number above 0")
    return alpha / comparisons


def flips(reference: Mapping[str, bool], candidate: Mapping[str, bool]) -> Tuple[int, int, List[str]]:
    """(gains, losses, changed item ids). Refuses two different item sets."""
    if set(reference) != set(candidate) or not reference:
        raise ValueError("both runs must cover the same, non-empty set of items")
    changed = sorted(item for item in reference if reference[item] != candidate[item])
    gains = sum(candidate[item] for item in changed)
    return gains, len(changed) - gains, changed
