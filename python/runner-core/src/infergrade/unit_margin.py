"""A p-value for "beyond the margin" that needs only independent units. Experimental, and no verdict uses it.

exact_margin is for questions drawn at random from one pool. This one also holds for

- a fixed set of questions with any mixture of chances to change. The claim is then about the expected difference on these questions,
- groups whose questions depend on each other in any way, such as several questions on one document or several draws of one question,
- grades between 0 and 1, and random draws too.

What it needs: the units (single questions or whole groups) are independent of each other, and `stake` and `largest` are fixed before
the results are seen. An effect that a whole run shares is not covered.

**Why it holds.** Unit j has `size` questions and the sum Y_j of their changes, each from -1 to 1. If the true mean change is `at` or
less, the mean over the units of E[Y_j - at * size_j] is 0 or less. For a stake b, the factors 1 + b * (Y_j - at * size_j) are positive.
Because the units are independent, the expected product is the product of the expectations. That is at most the power of their mean
(arithmetic and geometric mean), so at most 1. By Markov's inequality the product reaches 1 / p in at most a share p of all cases.
So 1 / product is a p-value, whatever the chances of the single questions are.

**What it costs.** About 1.65 to 1.9 times the questions that a random draw needs, see docs/planned_comparison.md.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import exact_margin as exact

# (sum of the changes, number of questions) of one independent unit
Unit = Tuple[float, int]
# With a stake of 1 a single answer against the claim would settle it. Frozen, like the rule for the stake: both belong to the test.
MOST = 0.9
_ROUNDING = 1e-9  # far above the error of adding up to a million logarithms
STATEMENTS = ("no_damage_beyond_margin", "damage_beyond_margin", "no_gain_beyond_margin", "gain_beyond_margin")


def stake_for(at: float, hoped: float, spread: float) -> float:
    """The stake that grows fastest against "the mean is `at` or less" if the mean is `hoped` and the mean square `spread`.

    For right and wrong answers to single questions, `spread` is the share of answers that change. A wrong guess costs questions
    and never makes an answer less safe. Guessing half as large as it is costs far more than guessing twice as large.
    """
    if not (-1 < at < hoped < 1 and 0 < spread <= 1):
        raise ValueError("the hoped mean must be above `at`, and spread must be a fraction above 0")
    # The zero of the growth rate's slope: at(1 - spread)x^2 - (spread - at * hoped)x + (hoped - at) = 0, for the factor (1 + xY) / (1 + x at).
    square, line, rest = at * (1 - spread), spread - at * hoped, hoped - at
    inside = line * line - 4 * square * rest
    if inside < 0 or line <= 0:
        return MOST  # nearly every change would speak for the claim
    return min(MOST, 2 * rest / (line + math.sqrt(inside)))


def p_above(units: Iterable[Unit], at: float, stake: float, largest: int = 1) -> float:
    """p-value for "the true mean change of a question is above `at`". `largest` is the size that no unit may exceed."""
    if not -1 < at < 1 or not 0 < stake < 1 or type(largest) is not int or largest < 1:
        raise ValueError("at must lie between -1 and 1, stake between 0 and 1, and largest must be a whole number from 1")
    bet, logs = stake / (largest * (1 + stake * at)), []
    for total, size in units:
        if type(size) is not int or not 1 <= size <= largest or not abs(total) <= size:  # also refuses a sum that is not a number
            raise ValueError("a unit needs 1 to %d questions and a change of at most 1 for each" % largest)
        logs.append(math.log1p(bet * (total - at * size)))
    if not logs:
        raise ValueError("there are no units")
    return min(1.0, math.exp(min(0.0, -math.fsum(logs))) * (1 + _ROUNDING))


def stakes(margin: float, spread: float) -> Tuple[float, float]:
    """(for "no damage" and "no gain", for "damage" and "gain"). The first aims at no change, the second at a change of twice the margin."""
    if not 0 < margin < 0.5:
        raise ValueError("margin must be a fraction above 0 and below 0.5")
    return stake_for(-margin, 0.0, spread), stake_for(margin, 2 * margin, max(spread, min(1.0, 2 * margin)))


def p_values(units: Sequence[Unit], margin: float, spread: float, largest: int = 1) -> Dict[str, float]:
    """One p-value for each statement about the margin. A change beyond the margin is never easier to claim than the absence of the opposite."""
    ruled_out, found = stakes(margin, spread)
    turned: List[Unit] = [(-total, size) for total, size in units]
    no_damage, no_gain = (p_above(side, -margin, ruled_out, largest) for side in (units, turned))
    gain, damage = (p_above(side, margin, found, largest) for side in (units, turned))
    return dict(zip(STATEMENTS, (no_damage, max(damage, no_gain), no_gain, max(gain, no_damage))))


def chance_to_clear(questions: int, margin: float, changed: float, spread: float, level: float) -> float:
    """The exact chance that `questions` single questions show "no damage", if a share `changed` changes and half of those are gains."""
    stake, logs, total = stakes(margin, spread)[0], exact._factorials(questions), 0.0
    up, down = math.log1p(stake), math.log1p(-stake)
    need = -math.log(level) + math.log1p(_ROUNDING) + questions * math.log1p(-stake * margin)
    for k in exact._terms(questions, changed, changed):
        least = math.ceil((need - k * down) / (up - down) - 1e-9)
        total += exact._chance(k, questions, changed, logs) * exact._at_least(least, k, 0.5, logs)
    return total


def questions_needed(margin: float, changed: float, spread: Optional[float] = None, level: float = 0.025, power: float = 0.8, most: int = 20_000) -> Optional[int]:
    """The first size found with that chance, by doubling and halving. The chance does not rise evenly, so compute the size you plan. Null above `most`."""
    guess = changed if spread is None else spread
    low, high = 0, 16
    while chance_to_clear(high, margin, changed, guess, level) < power:
        low, high = high, high * 2
        if high > most:
            return None
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if chance_to_clear(middle, margin, changed, guess, level) >= power else (middle, high)
    return high
