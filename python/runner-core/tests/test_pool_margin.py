import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from fractions import Fraction
import math
import random
import unittest

from infergrade import exact_margin, pool_margin


def exact_chance(least, items, pool, gains, losses):
    """Whole-number arithmetic: the chance that a panel of `items` holds at least `least[changed]` gains."""
    found = sum(math.comb(gains, won) * math.comb(losses, changed - won) * math.comb(pool - gains - losses, items - changed)
                for changed in range(items + 1) for won in range(least[changed], changed + 1))
    return Fraction(found, math.comb(pool, items))


class PoolMarginTests(unittest.TestCase):
    def test_no_pool_breaks_it(self):
        """Every pool for which the statement is false, every level that a p-value can take, exact chances. The panel takes half, most or all of the pool."""
        for items, pool, at in ((5, 8, Fraction(-1, 5)), (6, 12, Fraction(1, 5)), (7, 7, Fraction(-1, 10)), (7, 9, Fraction(1, 10))):
            p = {(won, lost): pool_margin.p_above(won, lost, items, pool, float(at)) for won in range(items + 1) for lost in range(items + 1 - won)}
            for gains in range(pool + 1):
                for losses in range(pool + 1 - gains):
                    if gains - losses > at * pool:
                        continue
                    chance = {(won, lost): Fraction(math.comb(gains, won) * math.comb(losses, lost) * math.comb(pool - gains - losses, items - won - lost), math.comb(pool, items)) for won, lost in p}
                    for level in set(p.values()):
                        self.assertLessEqual(float(sum(chance[seen] for seen in p if p[seen] <= level)), level * (1 + 1e-12), (items, pool, at, gains, losses))

    def test_against_every_pool_one_by_one(self):
        draw = random.Random(12)
        for _ in range(60):
            items = draw.randint(1, 20)
            pool, won = draw.randint(items, 90), draw.randint(0, items // 2)
            lost, at = draw.randint(0, items // 2), draw.choice((-.1, -.05, .05, .1))
            logs, least = exact_margin._factorials(pool), exact_margin._least_gains(won, lost, items, at)
            low, high = pool_margin._changed_in_pool(won + lost, items, pool, logs)
            for c in range(won + lost, pool - items + won + lost + 1):  # the ends of the interval, against exact tails
                tails = [Fraction(sum(math.comb(c, k) * math.comb(pool - c, items - k) for k in ks), math.comb(pool, items)) for ks in (range(won + lost, items + 1), range(won + lost + 1))]
                if low <= c <= high:
                    self.assertGreater(min(tails), 4.9e-5)
                else:
                    self.assertLess(min(tails), 5.1e-5)
            limit, worst = math.floor(Fraction(at).limit_denominator(100) * pool), 0.0
            for c in range(max(low, -limit), high + 1):
                gains = min(c, (c + limit) // 2)
                worst = max(worst, float(exact_chance(least, items, pool, gains, c - gains)))
            p = pool_margin.p_above(won, lost, items, pool, at)
            self.assertGreaterEqual(p, min(1.0, worst + 1e-4))
            self.assertLessEqual(p, worst * (1.002 if worst < .1 else 1.05) + 1.001e-4, (won, lost, items, pool, at))

    def test_a_bound_over_a_stretch_covers_every_pool_in_it(self):
        draw = random.Random(5)
        for _ in range(300):
            items = draw.randint(1, 40)
            pool, at = draw.randint(items, draw.choice((400, items + 9))), draw.choice((-.1, .05))  # with a small pool, stretches also reach numbers of changes that not every pool in them has
            logs, least = exact_margin._factorials(pool), exact_margin._least_gains(draw.randint(0, items // 2), draw.randint(0, items // 2), items, at)
            limit = math.floor(at * pool + 1e-9)
            low = draw.randint(max(0, -limit), pool)
            high = draw.randint(low, min(pool, low + 30))
            self.assertGreaterEqual(pool_margin._bound(least, pool, limit, low, high, logs) * (1 + 1e-9), max(pool_margin._bound(least, pool, limit, c, c, logs) for c in range(low, high + 1)))

    def test_the_whole_pool_leaves_nothing_open(self):
        found = pool_margin.p_values(20, 24, 350, 350, .05)
        self.assertLess(max(found["no_damage_beyond_margin"], found["no_gain_beyond_margin"]), 1.1e-4)
        self.assertEqual((found["damage_beyond_margin"], found["gain_beyond_margin"]), (1.0, 1.0))
        self.assertGreater(exact_margin.p_above(20, 24, 350, -.05), .005)  # the check for independent draws does not know that this is all
        exactly = pool_margin.p_values(0, 10, 100, 100, .1)  # a loss of exactly the margin is neither damage beyond it nor its absence
        self.assertEqual((exactly["no_damage_beyond_margin"], exactly["damage_beyond_margin"]), (1.0, 1.0))

    def test_a_large_pool_is_close_to_independent_draws(self):
        for won, lost in ((6, 5), (15, 20), (0, 0)):
            here, there = pool_margin.p_above(won, lost, 350, 12_004, -.05), exact_margin.p_above(won, lost, 350, -.05)
            self.assertLessEqual(here, there)
            self.assertGreater(here, .9 * there)
        # From separate code that tries every pool with scipy: evidence/paired-method-20261222/pool_check.py of the campaign.
        for won, lost, items, pool, worst in ((15, 20, 350, 12_004, .020642), (20, 15, 350, 12_004, .000255), (3, 1, 30, 300, .060661)):
            found = pool_margin.p_above(won, lost, items, pool, -.05)
            self.assertGreaterEqual(found, worst - 5e-7)
            self.assertLessEqual(found, 1.0021 * worst + 5e-7)

    def test_statements_mirror_each_other_and_stay_in_order(self):
        for won, lost, items, pool in ((3, 9, 40, 90), (0, 30, 30, 300), (12, 2, 64, 70), (0, 0, 28, 12_032)):
            here, there = pool_margin.p_values(won, lost, items, pool, .05), pool_margin.p_values(lost, won, items, pool, .05)
            self.assertEqual((here["no_damage_beyond_margin"], here["damage_beyond_margin"]), (there["no_gain_beyond_margin"], there["gain_beyond_margin"]))
            self.assertGreaterEqual(here["damage_beyond_margin"], here["no_gain_beyond_margin"])
            self.assertGreaterEqual(here["gain_beyond_margin"], here["no_damage_beyond_margin"])

    def test_what_it_refuses(self):
        for values in ((1, 1, 10, 9, .1), (1, 1, 10, 10.0, .1), (1, 1, 10, True, .1), (1, 1, 10, 2_000_000, .1), (6, 5, 10, 20, .1), (-1, 0, 10, 20, .1), (1, 1, 10, 20, 1.0), (1, 1, 10, 20, math.nan)):
            with self.subTest(values), self.assertRaises(ValueError):
                pool_margin.p_above(*values)
        for margin in (0, .5, math.nan):
            self.assertRaises(ValueError, pool_margin.p_values, 1, 1, 10, 20, margin)


if __name__ == "__main__":
    unittest.main()
