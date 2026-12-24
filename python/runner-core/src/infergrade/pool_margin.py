"""An exact p-value for "beyond the margin" when the questions were drawn at random from a larger pool. Experimental, and no verdict uses it.

It is about these two runs: the difference that they would have shown if both had answered every question of the pool. Then each
question of the pool is a gain, a loss or neither, and only the draw is random. So nothing has to be independent: questions
may share a text, and some may change often and others never. It holds for every pool, also if the panel takes most or all of it.
It does not cover an effect of these runs that others would not have, and the draw must have nothing to do with the answers.

**Why it holds.** `pool` questions hold G gains and L losses, G + L = C. The claim to refute is G - L <= at * pool. How many changed
questions the panel gets depends on C only, and how many of these are gains rises with G. What counts as evidence as strong as what was seen is, for
each number of changed answers, a least number of gains. So for each C the chance of it is largest for the largest G that the claim allows, and that chance is
computed exactly. C is not known. The p-value is the worst case over all C in its 99.99% interval, plus the 0.01% that the interval may miss (Berger and
Boos 1994). Every C is a whole number, so none can be skipped between two grid points. `_bound` only saves work: it bounds many C at once.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Tuple

from .exact_margin import PADDING, _close, _factorials, _least_gains, _LEFT_OUT
from .paired_difference import _check

MOST_POOL = 1_000_000


def _draw(k: int, draws: int, good: int, bad: int, logs: List[float]) -> float:
    """The chance of exactly k good ones."""
    if k < max(0, draws - bad) or k > min(draws, good):
        return 0.0
    return math.exp(logs[good] - logs[k] - logs[good - k] + logs[bad] - logs[draws - k] - logs[bad - draws + k] - logs[good + bad] + logs[draws] + logs[good + bad - draws])


def _at_least(least: int, draws: int, good: int, bad: int, logs: List[float]) -> float:
    """The chance of `least` or more good ones."""
    low, high = max(0, draws - bad), min(draws, good)
    if least <= low:
        return 1.0
    if least > high:
        return 0.0
    # Summed away from the edge on the side without the middle, where the terms only fall.
    upper = least > draws * good / (good + bad)
    k = least if upper else least - 1
    term, total = _draw(k, draws, good, bad, logs), 0.0
    while term > 1e-18 and low <= k <= high:
        total += term
        term *= (good - k) * (draws - k) / ((k + 1) * (bad - draws + k + 1)) if upper else k * (bad - draws + k) / ((good - k + 1) * (draws - k + 1))
        k += 1 if upper else -1
    return min(1.0, total) if upper else max(0.0, 1.0 - total)


def _bound(least: Tuple[int, ...], pool: int, limit: int, low: int, high: int, logs: List[float]) -> float:
    """No C from `low` to `high` gives a larger chance than this. With low == high it is that chance.

    For a given number k of changed answers in the panel, its chance is largest at C = k * (pool + 1) / items or at the end nearer to it. The chance of enough
    gains among them rises with the gains in the pool and falls with the losses, and both rise with C. So the most gains and the fewest losses are taken.
    """
    items, total = len(least) - 1, 0.0
    gains, losses = min(high, (high + limit) // 2), low - min(low, (low + limit) // 2)
    for k in range(max(0, items - pool + low), min(items, high) + 1):
        near = min(high, max(low, k * (pool + 1) // items))
        chance = _draw(k, items, near, pool - near, logs)
        total += chance if chance < 1e-15 else chance * _at_least(least[k], k, gains, losses, logs)  # too small to matter, so counted in full
    return total


def _changed_in_pool(changed: int, items: int, pool: int, logs: List[float]) -> Tuple[int, int]:
    """The least and the largest C that the number of changed answers in the panel does not rule out, each end at half of PADDING."""
    def possible(c: int, upper: bool) -> bool:
        tail = 1 - _at_least(changed + 1, items, c, pool - c, logs) if upper else _at_least(changed, items, c, pool - c, logs)
        return tail > PADDING / 2 * (1 - 1e-6)

    ends = []
    for upper, outside in ((False, changed - 1), (True, pool - items + changed + 1)):
        inside = min(pool - items + changed, max(changed, round(changed / items * pool)))  # always possible: the tails there are near one half
        while abs(outside - inside) > 1:
            middle = (inside + outside) // 2
            inside, outside = (middle, outside) if possible(middle, upper) else (inside, middle)
        ends.append(inside)
    return ends[0], ends[1]


def p_above(gains: int, losses: int, items: int, pool: int, at: float) -> float:
    """p-value for "over the whole pool the difference, gains minus losses, is above `at`". Too large by at most 0.2%, or 5% from 0.1 on."""
    _check(gains, losses, items, 0.5)
    if not -1 < at < 1 or type(pool) is not int or not items <= pool <= MOST_POOL:
        raise ValueError("at must be a fraction, and the pool a whole number from the number of questions to %d" % MOST_POOL)
    logs, least = _factorials(pool), _least_gains(gains, losses, items, at)
    limit = math.floor(at * pool + 1e-9)  # the largest G - L that is not above `at`
    low, high = _changed_in_pool(gains + losses, items, pool, logs)
    low = max(low, -limit)  # fewer changes cannot give a loss as large as the claim
    if low > high:
        return PADDING + _LEFT_OUT
    worst, stretches = max(_bound(least, pool, limit, end, end, logs) for end in (low, high)), [(-math.inf, low, high)]
    while stretches:
        bound, start, stop = heapq.heappop(stretches)
        if -bound <= worst * (1 + _close(worst)):
            break
        middle = (start + stop) // 2
        worst = max(worst, _bound(least, pool, limit, middle, middle, logs))
        for part in ((start, middle - 1), (middle + 1, stop)):
            if part[0] <= part[1]:
                heapq.heappush(stretches, (-_bound(least, pool, limit, *part, logs), *part))
    return min(1.0, worst * (1 + _close(worst)) + _LEFT_OUT + PADDING)


def p_values(gains: int, losses: int, items: int, pool: int, margin: float) -> Dict[str, float]:
    """One p-value for each statement about the margin. A change beyond the margin is never easier to claim than the absence of the opposite.

    That order is enforced here. No result was found that needs it."""
    if not 0 < margin < 0.5:
        raise ValueError("margin must be a fraction above 0 and below 0.5")
    no_damage, no_gain = p_above(gains, losses, items, pool, -margin), p_above(losses, gains, items, pool, -margin)
    gain, damage = p_above(gains, losses, items, pool, margin), p_above(losses, gains, items, pool, margin)
    return {"no_damage_beyond_margin": no_damage, "damage_beyond_margin": max(damage, no_gain), "no_gain_beyond_margin": no_gain, "gain_beyond_margin": max(gain, no_damage)}
