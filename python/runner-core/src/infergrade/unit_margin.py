"""A p-value for "beyond the margin" that needs only independent units. Experimental, and no verdict uses it.

exact_margin is for questions drawn at random from one pool. This one also holds for

- a fixed set of questions with any mixture of chances to change. The claim is then about the expected difference on these questions,
- groups whose questions depend on each other in any way, such as several questions on one document or several draws of one question,
- grades between 0 and 1, and random draws too.

What it needs: the units (single questions or whole groups) are independent of each other, and the stakes and `largest` are fixed before
the results are seen. An effect that a whole run shares is not covered.

**Why it holds.** Unit j has `size` questions and the sum Y_j of their changes, each from -1 to 1. If the true mean change is `at` or
less, the mean over the units of E[Y_j - at * size_j] is 0 or less. For a stake b, the factors 1 + b * (Y_j - at * size_j) are positive.
Because the units are independent, the expected product is the product of the expectations. That is at most the power of their mean
(arithmetic and geometric mean), so at most 1. The same is true for a weighted average of such products with other stakes, if the
weights are fixed too. By Markov's inequality it reaches 1 / p in at most a share p of all cases. So 1 / average is a p-value, whatever
the chances of the single questions are.

**Drawn from a pool without replacement.** The same bound holds, for a pool of any size and without independence between the questions. Let the
pool's units have the factors v_1 .. v_N, with a mean of at most 1. For n units drawn at random the expected product is the average over all sets of n
units, and that is at most the mean to the power n (Maclaurin's inequality). With several pools it holds in each, and the means combine as above. The groups in
a pool have to be of one size, because `largest` is fixed before the draw.

**The stakes.** The best stake depends on how many answers change, which nobody knows before the run. Half of the weight is on the stake
for the plan's guess. The other half is spread over four fixed stakes, so a wrong guess costs questions but not the whole panel.

**What it costs.** About 1.9 to 2.2 times the questions that a random draw needs, see docs/planned_comparison.md.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import exact_margin as exact

# (sum of the changes, number of questions) of one independent unit
Unit = Tuple[float, int]
# (weight, stake). The weights add up to at most 1.
Bets = Sequence[Tuple[float, float]]
# With a stake of 1 a single answer against the claim would settle it. Frozen, like the ladder and the rule for the guess: they are part of the test.
MOST = 0.9
LADDER = (0.08, 0.2, 0.45, 0.85)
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


def bets(margin: float, spread: float) -> Tuple[Bets, Bets]:
    """(for "no damage" and "no gain", for "damage" and "gain"). The first aims at no change, the second at a change of twice the margin."""
    if not 0 < margin < 0.5:
        raise ValueError("margin must be a fraction above 0 and below 0.5")
    ladder = [(0.5 / len(LADDER), stake) for stake in LADDER]
    ruled_out, found = stake_for(-margin, 0.0, spread), stake_for(margin, 2 * margin, max(spread, min(1.0, 2 * margin)))
    return [(0.5, ruled_out), *ladder], [(0.5, found), *ladder]


def _p(logs: Sequence[Tuple[float, float]]) -> float:
    """1 / (sum of weight * exp(log)), at most 1."""
    top = max(log for _weight, log in logs)
    total = top + math.log(math.fsum(weight * math.exp(log - top) for weight, log in logs))
    return min(1.0, math.exp(min(0.0, -total)) * (1 + _ROUNDING))


def p_above(units: Iterable[Unit], at: float, placed: Bets, largest: int = 1) -> float:
    """p-value for "the true mean change of a question is above `at`". `largest` is the size that no unit may exceed."""
    if not -1 < at < 1 or type(largest) is not int or largest < 1:
        raise ValueError("at must lie between -1 and 1, and largest must be a whole number from 1")
    if not placed or not all(weight > 0 and 0 < stake < 1 for weight, stake in placed) or math.fsum(weight for weight, _stake in placed) > 1:
        raise ValueError("bets need weights above 0 that add up to at most 1, and stakes between 0 and 1")
    over = []
    for total, size in units:
        if type(size) is not int or not 1 <= size <= largest or not abs(total) <= size:  # also refuses a sum that is not a number
            raise ValueError("a unit needs 1 to %d questions and a change of at most 1 for each" % largest)
        over.append((total - at * size) / largest)
    if not over:
        raise ValueError("there are no units")
    return _p([(weight, math.fsum(math.log1p(stake / (1 + stake * at) * value) for value in over)) for weight, stake in placed])


def p_values(units: Sequence[Unit], margin: float, spread: float, largest: int = 1) -> Dict[str, float]:
    """One p-value for each statement about the margin. A change beyond the margin is never easier to claim than the absence of the opposite."""
    ruled_out, found = bets(margin, spread)
    turned: List[Unit] = [(-total, size) for total, size in units]
    no_damage, no_gain = (p_above(side, -margin, ruled_out, largest) for side in (units, turned))
    gain, damage = (p_above(side, margin, found, largest) for side in (units, turned))
    return dict(zip(STATEMENTS, (no_damage, max(damage, no_gain), no_gain, max(gain, no_damage))))


def chance_to_clear(questions: int, margin: float, changed: float, spread: float, level: float) -> float:
    """The chance of "no damage" in one example: single right-or-wrong questions, each of which changes independently with the same chance `changed`,
    and is then as likely a gain as a loss. For other questions it is neither a forecast nor a limit. With 700 questions, a margin of 3 points and 10%
    changed it is 33%. If 35 of them always gain and 35 always lose, "no damage" never comes. It says nothing about groups or fractions."""
    placed, factorials, total = bets(margin, spread)[0], exact._factorials(questions), 0.0
    ups = [(weight, math.log1p(stake), math.log1p(-stake), -questions * math.log1p(-stake * margin)) for weight, stake in placed]
    for k in exact._terms(questions, changed, changed):
        enough, too_few = k + 1, -1  # more gains always say more
        while enough - too_few > 1:
            gains = (enough + too_few) // 2
            clear = _p([(weight, start + gains * up + (k - gains) * down) for weight, up, down, start in ups]) <= level
            enough, too_few = (gains, too_few) if clear else (enough, gains)
        total += exact._chance(k, questions, changed, factorials) * exact._at_least(enough, k, 0.5, factorials)
    return total


def questions_needed(margin: float, changed: float, spread: Optional[float] = None, level: float = 0.025, power: float = 0.8, most: int = 20_000) -> Optional[int]:
    """A size up to `most` with that chance in the same example, found by doubling and halving. It need not be the smallest, and null does not prove
    that there is none: the chance does not rise evenly. So compute the size you plan."""
    if type(most) is not int or most < 1:
        raise ValueError("most must be a whole number from 1")
    guess = changed if spread is None else spread
    low, high = 0, min(16, most)
    while chance_to_clear(high, margin, changed, guess, level) < power:
        if high == most:
            return None
        low, high = high, min(2 * high, most)
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if chance_to_clear(middle, margin, changed, guess, level) >= power else (middle, high)
    return high
