"""An exact p-value for "beyond the margin", with a proven upper bound. Experimental, and nothing uses it yet.

The interval of paired_difference rests on an approximation. With few questions its answers can be wrong more often than
stated. This p-value does not rest on it: for questions drawn at random and independently from one population, a true
difference of `at` or less gives a p-value of x or below at most x of the time, for every number of questions and every share
of answers that change. The arithmetic is ordinary floating point.

**Independence alone is not enough.** In a fixed set, some questions may change often and others never. Then the errors can be
larger, with this check too: 10 of 134 questions that always change, each a gain with chance 0.701, have an expected
difference of 3 points and are called more than that in 2.87% of cases. Questions that share text are not covered either.
See "A fixed set of questions" in docs/paired_difference.md.

The share of answers that change is not known, so the p-value is the worst case over its 99.99% interval, plus the 0.01% that
this leaves out (`PADDING`). A search over a grid could miss the worst share. Here every stretch between two shares is
bounded as a whole, and split until the bound is close. See `_bound`.
"""

from __future__ import annotations

from functools import lru_cache
import heapq
import math
from typing import Any, Dict, List, Optional, Tuple

from .paired_difference import _check, _score, score_interval, verdict

# Berger and Boos (1994): look only at shares inside a 99.99% interval for the share itself, and add the 0.01% that it misses.
# Frozen: another value gives another test, and with it other numbers of questions for the same chance.
PADDING = 1e-4
# More than _terms leaves out: at most 2 exp(-30), by Bernstein's inequality. `_bound` alone does not contain it.
_LEFT_OUT = 1e-9
_Tail = Tuple[int, ...]


@lru_cache(maxsize=8)
def _factorials(items: int) -> List[float]:
    return [math.lgamma(k + 1) for k in range(items + 1)]


def _chance(k: int, count: int, p: float, logs: List[float]) -> float:
    if p <= 0 or p >= 1:
        return float(k == (count if p >= 1 else 0))
    return math.exp(logs[count] - logs[k] - logs[count - k] + k * math.log(p) + (count - k) * math.log1p(-p))


def _terms(count: int, low: float, high: float) -> range:
    """Every k that matters for a chance from `low` to `high`."""
    reach = [8 * math.sqrt(count * p * (1 - p)) + 20 for p in (low, high)]
    return range(max(0, math.floor(count * low - reach[0])), min(count, math.ceil(count * high + reach[1])) + 1)


def _at_least(least: int, count: int, p: float, logs: List[float]) -> float:
    """P(k >= least) for `count` tries."""
    if least <= 0:
        return 1.0
    if least > count or p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    # Summed away from the edge on the side without the middle, where the terms only fall.
    upper = least > count * p
    k = least if upper else least - 1
    term, total, odds = _chance(k, count, p, logs), 0.0, p / (1 - p)
    while term > 1e-18 and 0 <= k <= count:
        total += term
        term *= (count - k) / (k + 1) * odds if upper else k / ((count - k + 1) * odds)
        k += 1 if upper else -1
    return min(1.0, total) if upper else max(0.0, 1.0 - total)


def _least_gains(gains: int, losses: int, items: int, at: float) -> _Tail:
    """For each number of changed answers, the fewest gains that speak as strongly against `at` as what was seen."""
    seen, least = _score(gains, losses, items, at) - 1e-9, []  # ties count as seen
    for changed in range(items + 1):
        enough, too_few = changed + 1, -1
        while enough - too_few > 1:
            middle = (enough + too_few) // 2
            enough, too_few = (middle, too_few) if _score(middle, changed - middle, items, at) >= seen else (enough, middle)
        least.append(enough)
    return tuple(least)


def _gain_share(changed: float, at: float) -> float:
    """The share of gains among changed answers if the difference is exactly `at`."""
    return min(1.0, max(0.0, 0.5 + at / (2 * changed))) if changed > 0 else 0.5


def _bound(least: _Tail, at: float, low: float, high: float) -> float:
    """No share of changed answers from `low` to `high` gives a larger chance than this. With low == high it is that chance.

    The chance is a sum over the number of changed answers: how likely that number is, times how likely enough gains are
    among them. The second factor only rises with the share of gains, which lies between its values at `low` and `high`.
    The first is largest where the share equals k / items, or at the end nearer to it.
    """
    items, share = len(least) - 1, max(_gain_share(low, at), _gain_share(high, at))
    logs, total = _factorials(items), 0.0
    for k in _terms(items, low, high):
        total += _chance(k, items, min(high, max(low, k / items)), logs) * _at_least(least[k], k, share, logs)
    return total


def _close(worst: float) -> float:
    """How far above the worst case found the bound may lie, as a share of it. No decision needs a precise p-value above 0.1."""
    return 0.002 if worst < 0.1 else 0.05


def _share_interval(changed: int, items: int) -> Tuple[float, float]:
    """Clopper-Pearson for the share of changed answers. The outer end of each search is taken."""
    logs = _factorials(items)

    def end(inside: float, outside: float, upper: bool) -> float:
        for _ in range(50):
            middle = (inside + outside) / 2
            tail = 1 - _at_least(changed + 1, items, middle, logs) if upper else _at_least(changed, items, middle, logs)
            inside, outside = (middle, outside) if tail > PADDING / 2 else (inside, middle)
        return outside

    seen = changed / items
    return (0.0 if not changed else end(seen, 0.0, False)), (1.0 if changed == items else end(seen, 1.0, True))


def p_above(gains: int, losses: int, items: int, at: float) -> float:
    """p-value for "the true difference, gains minus losses, is above `at`".

    Never below the worst case over the interval for the share of changed answers plus PADDING. Above it by at most 0.2%, or 5%
    from 0.1 on. A share outside that interval can give a larger chance. That is what PADDING pays for.
    """
    _check(gains, losses, items, 0.5)
    if not -1 < at < 1:
        raise ValueError("at must be a fraction")
    least = _least_gains(gains, losses, items, at)
    # Fewer changed answers than |at| cannot give a difference of `at`. For at > 0 they can only give a smaller one. The
    # most favourable case is then that all of them are gains. More gains without losses never lower the score, so the
    # chance rises with their share, and the worst case is still |at| itself.
    low, high = (max(abs(at), end) for end in _share_interval(gains + losses, items))
    worst, open_stretches = max(_bound(least, at, end, end) for end in (low, high)), [(-1.0, low, high)]
    while open_stretches:
        bound, start, stop = heapq.heappop(open_stretches)
        if -bound <= worst * (1 + _close(worst)):
            break
        middle = (start + stop) / 2
        worst = max(worst, _bound(least, at, middle, middle))
        for part in ((start, middle), (middle, stop)):
            heapq.heappush(open_stretches, (-_bound(least, at, *part), *part))
    return min(1.0, worst * (1 + _close(worst)) + _LEFT_OUT + PADDING)


def p_below(gains: int, losses: int, items: int, at: float) -> float:
    """The same for "the true difference is below `at`", by exchanging gains and losses."""
    return p_above(losses, gains, items, -at)


def checked_verdict(gains: int, losses: int, items: int, margin: float, alpha: float = 0.05) -> Dict[str, Any]:
    """The verdict of paired_difference, given only if the p-value for it is also at most alpha / 2. This can only withhold.

    At most alpha / 2 of wrong answers holds for questions drawn at random from one population, not for a fixed set.

    `without_check` is today's verdict. If the two differ, the result is close to the margin. It is no sign of equivalence.
    """
    interval = score_interval(gains, losses, items, alpha)
    low, high = interval
    today = verdict(interval, margin)
    asked = {"no_damage_beyond_margin": low > -margin and (p_above, -margin), "damage_beyond_margin": high < -margin and (p_below, -margin),
             "no_gain_beyond_margin": high < margin and (p_below, margin), "gain_beyond_margin": low > margin and (p_above, margin)}
    p_values: Dict[str, Optional[float]] = {name: test[0](gains, losses, items, test[1]) if test else None for name, test in asked.items()}
    holds = {name: p is not None and p <= alpha / 2 for name, p in p_values.items()}
    return {"verdict": today if holds.get(today) else "unresolved", "without_check": today, "p_values": p_values,
            "gain_beyond_margin": holds["gain_beyond_margin"],
            "equivalent_within_margin": holds["no_damage_beyond_margin"] and holds["no_gain_beyond_margin"]}
