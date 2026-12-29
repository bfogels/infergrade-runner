import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from fractions import Fraction
import math
import random
import unittest

from infergrade import exact_margin as exact
from infergrade import paired_difference as paired
from infergrade import unit_margin as unit


def sums(units):
    """The exact chances of every combination of unit results. `units` holds one {result: chance} for each unit."""
    found = {(): Fraction(1)}
    for choices in units:
        found = {(*seen, result): chance * share for seen, chance in found.items() for result, share in choices.items() if share}
    return found


def counts(panel):
    """The same for many single questions, as {(gains, losses): chance}. `panel` holds (chance of a gain, chance of a loss)."""
    found = {(0, 0): 1.0}
    for gain, loss in panel:
        after = {}
        for (won, lost), chance in found.items():
            for key, share in (((won + 1, lost), gain), ((won, lost + 1), loss), ((won, lost), 1 - gain - loss)):
                after[key] = after.get(key, 0.0) + chance * share
        found = after
    return found


def broken_levels(seen, p):
    """The levels at which p-values this small or smaller are more likely than the level says. `seen` holds the exact chance of each result."""
    total, broken = Fraction(0), []
    ordered = sorted(seen, key=p.get)
    for place, result in enumerate(ordered):
        total += seen[result]
        if (place + 1 == len(ordered) or p[ordered[place + 1]] > p[result]) and total > Fraction(p[result]):
            broken.append((p[result], float(total)))
    return broken


def singles(won, lost, items):
    return [(1, 1)] * won + [(-1, 1)] * lost + [(0, 1)] * (items - won - lost)


class UnitMarginTests(unittest.TestCase):
    def test_no_fixed_set_of_unequal_questions_gives_small_p_values_more_often_than_they_say(self):
        """Every outcome in fractions, at every level that can occur, for questions with chances of their own whose mean lies on the margin."""
        draw, tried = random.Random(3), 0
        while tried < 60:
            at, placed = draw.choice((Fraction(-1, 10), Fraction(1, 10))), draw.choice(([(1, .2)], [(1, .9)], *unit.bets(.1, .3)))
            kinds = draw.sample([(0, 0), (1, 0), (0, 1), (1, 1), (3, 1), (1, 9), (0, 5), (5, 0), (9, 11)], draw.randint(1, 4))
            shares = [Fraction(draw.randint(1, 20), 20) for _ in kinds]
            panel = [[Fraction(part, sum(kind) or 1) * share for part in kind] for kind, share in (draw.choice(list(zip(kinds, shares))) for _ in range(5))]
            gains, losses = (sum(chances[side] for chances in panel) for side in (0, 1))
            if gains <= 0 or 5 * at + losses < 0:
                continue
            panel = [(gain * (5 * at + losses) / gains, loss) for gain, loss in panel]  # now the mean lies on the margin
            if any(gain + loss > 1 for gain, loss in panel):
                continue
            tried += 1
            seen = sums([{1: gain, -1: loss, 0: 1 - gain - loss} for gain, loss in panel])
            self.assertEqual(sum(chance * sum(result) for result, chance in seen.items()), 5 * at)
            p = {result: unit.p_above([(change, 1) for change in result], float(at), placed) for result in seen}
            self.assertEqual(broken_levels(seen, p), [], (at, placed, panel))

    def test_groups_may_depend_on_each_other_inside_in_any_way(self):
        """Every outcome of four groups of one to three questions, with any chances for their sums."""
        draw, at, tried = random.Random(5), Fraction(1, 10), 0
        for _ in range(60):
            sizes, groups = [draw.randint(1, 3) for _ in range(4)], []
            for size in sizes:
                weights = [Fraction(draw.choice((0, 0, 1, 5))) for _ in range(2 * size + 1)]
                weights[size] += 1
                groups.append({total: weight / sum(weights) for total, weight in zip(range(-size, size + 1), weights)})
            if sum(total * chance for group in groups for total, chance in group.items()) > at * sum(sizes):
                continue
            tried += 1
            seen, placed = sums(groups), draw.choice(([(1, .8)], unit.bets(.1, .4)[1]))
            p = {result: unit.p_above(list(zip(result, sizes)), float(at), placed, 3) for result in seen}
            self.assertEqual(broken_levels(seen, p), [], groups)
        self.assertGreater(tried, 20)

    def test_questions_that_change_together_must_not_be_counted_as_single_ones(self):
        """40 documents with five questions each. All five gain or lose together, and the true loss is exactly the margin."""
        grouped = single = 0.0
        for (won, lost), chance in counts([(.1, .2)] * 40).items():
            groups = [(5, 5)] * won + [(-5, 5)] * lost + [(0, 5)] * (40 - won - lost)
            grouped += chance * (unit.p_values(groups, .1, .3, 5)["no_damage_beyond_margin"] <= .025)
            single += chance * (unit.p_values(singles(5 * won, 5 * lost, 200), .1, .3)["no_damage_beyond_margin"] <= .025)
        self.assertLess(grouped, .025)
        self.assertGreater(single, 3 * .025)  # far more often wrong than the 2.5% it promises

    def test_the_fixed_set_that_breaks_the_check_for_random_draws(self):
        """10 of 134 questions always change, the expected gain is exactly the margin. Written out in exact_margin."""
        panel = [((1 + .402) / 2, (1 - .402) / 2)] * 10 + [(0.0, 0.0)] * 124
        self.assertAlmostEqual(sum(gain - loss for gain, loss in panel) / 134, .03)
        wrong = {"exact": 0.0, "unit": 0.0}
        for (won, lost), chance in counts(panel).items():
            if not chance:
                continue
            wrong["exact"] += chance * (exact.p_above(won, lost, 134, .03) <= .025)
            wrong["unit"] += chance * (unit.p_values(singles(won, lost, 134), .03, .1)["gain_beyond_margin"] <= .025)
        self.assertGreater(wrong["exact"], .028)
        self.assertLess(wrong["unit"], .025)

    def test_the_formula_by_hand(self):
        # stake 0.5 against "at most 0.1": each gain multiplies by 1.5 / 1.05, each loss by 0.5 / 1.05 and each other answer by 1 / 1.05
        half, fifth = 1.5 ** 6 * .5 / 1.05 ** 10, 1.2 ** 6 * .8 / 1.02 ** 10
        self.assertAlmostEqual(unit.p_above(singles(6, 1, 10), .1, [(1, .5)]), 1 / half, places=8)
        self.assertAlmostEqual(unit.p_above(singles(6, 1, 10), .1, [(.75, .5), (.25, .2)]), 1 / (.75 * half + .25 * fifth), places=8)
        self.assertEqual(unit.p_above(singles(1, 6, 10), .1, [(1, .5)]), 1.0)
        # Two draws of a question that agree, in one group: as one question with a stake of the same size.
        self.assertAlmostEqual(unit.p_above([(2, 2)] * 6 + [(-2, 2)] + [(0, 2)] * 3, .1, [(1, .5)], 2), 1 / half, places=8)
        self.assertEqual(unit.p_above(singles(0, 3000, 3000), .1, unit.bets(.1, .3)[1]), 1.0)
        self.assertLess(unit.p_above(singles(3000, 0, 3000), .1, unit.bets(.1, .3)[1]), 1e-300)

    def test_statements_mirror_each_other_and_stay_in_order(self):
        draw = random.Random(9)
        drawn = [[(draw.uniform(-size, size), size) for size in (draw.randint(1, 4) for _ in range(draw.randint(1, 80)))] for _ in range(200)]
        for units, margin, spread, largest in ((singles(0, 30, 30), .03, .05, 1), (singles(30, 0, 30), .03, .05, 1), *((units, .05, .2, 4) for units in drawn)):  # the first two need the rule about their order
            here, there = (unit.p_values([(sign * total, size) for total, size in units], margin, spread, largest) for sign in (1, -1))
            for one, other in (("no_damage_beyond_margin", "no_gain_beyond_margin"), ("damage_beyond_margin", "gain_beyond_margin")):
                self.assertEqual((here[one], here[other]), (there[other], there[one]))
            self.assertGreaterEqual(here["gain_beyond_margin"], here["no_damage_beyond_margin"])
            self.assertGreaterEqual(here["damage_beyond_margin"], here["no_gain_beyond_margin"])
            self.assertFalse(here["damage_beyond_margin"] <= .025 and here["no_damage_beyond_margin"] <= .025)

    def test_it_never_says_more_than_the_interval_of_today(self):
        for items, margin, spread in ((30, .1, .3), (134, .03, .05), (134, .05, .1)):
            for won in range(0, 41, 2):
                for lost in range(0, min(41, items + 1 - won)):
                    p = unit.p_values(singles(won, lost, items), margin, spread)
                    if min(p.values()) > .025:
                        continue
                    low, high = paired.score_interval(won, lost, items)
                    said = dict(zip(unit.STATEMENTS, (low > -margin, high < -margin, high < margin, low > margin)))
                    self.assertTrue(all(said[name] for name in p if p[name] <= .025), (items, margin, won, lost))

    def test_the_stake_is_the_best_one_for_the_plan(self):
        for at, hoped, spread in ((-.05, 0.0, .12), (-.03, 0.0, .04), (.05, .1, .12), (.1, .2, .3)):
            def growth(stake):
                up, down = (spread + hoped) / 2, (spread - hoped) / 2
                return up * math.log1p(stake) + down * math.log1p(-stake) - math.log1p(stake * at)
            best = unit.stake_for(at, hoped, spread)
            self.assertLess(best, unit.MOST)
            self.assertGreaterEqual(growth(best), max(growth(stake / 1000) for stake in range(1, 1000)) - 1e-9)
        self.assertEqual(unit.stake_for(.05, .1, .1), unit.MOST)
        ladder = [(.125, .08), (.125, .2), (.125, .45), (.125, .85)]
        self.assertEqual(unit.bets(.05, .12), ([(.5, unit.stake_for(-.05, 0.0, .12)), *ladder], [(.5, unit.stake_for(.05, .1, .12)), *ladder]))
        self.assertEqual(unit.bets(.05, .02)[1][0], (.5, unit.MOST))  # fewer changes than a change of twice the margin needs

    def test_planned_sizes(self):
        """These come from separate code with scipy. A size is where the chance first passed 80% in the search."""
        for margin, changed, spread, size in ((.05, .1, None, 613), (.05, .1, .2, 627), (.05, .1, .05, 781), (.03, .05, None, 871), (.1, .2, .8, 362)):
            self.assertEqual(unit.questions_needed(margin, changed, spread), size)
        n = 40
        said = sum(chance for (won, lost), chance in counts([(.05, .05)] * n).items() if unit.p_values(singles(won, lost, n), .1, .15)["no_damage_beyond_margin"] <= .2)
        self.assertAlmostEqual(said, unit.chance_to_clear(n, .1, .1, .15, .2), places=8)
        self.assertIsNone(unit.questions_needed(.03, .3, most=4000))
        # The largest allowed size is tried too, also if doubling would step over it (WD-240).
        for margin, changed, most in ((.03, .1, 2000), (.1, .1, 200), (.2, .05, 60)):
            size = unit.questions_needed(margin, changed, most=most)
            self.assertGreater(size, most / 2 if most > 60 else 0)
            self.assertLessEqual(size, most)
            self.assertGreaterEqual(unit.chance_to_clear(size, margin, changed, changed, .025), .8)
        self.assertIsNone(unit.questions_needed(.2, .05, most=15))
        self.assertEqual(unit.questions_needed(.2, .001, level=.2, most=10), unit.questions_needed(.2, .001, level=.2, most=16))
        for most in (0, True, 10.0):
            self.assertRaises(ValueError, unit.questions_needed, .1, .1, most=most)

    def test_the_chance_is_an_example_and_no_limit(self):
        """WD-248: the same share of changed answers and no real loss, but always the same questions change."""
        self.assertAlmostEqual(unit.chance_to_clear(700, .03, .1, .1, .025), .32787, places=5)
        always = singles(35, 35, 700)
        self.assertGreater(unit.p_values(always, .03, .1)["no_damage_beyond_margin"], .025)

    def test_what_it_refuses(self):
        fine = [(1, .5)]
        for units, at, placed, largest in (([], .1, fine, 1), ([(1.5, 1)], .1, fine, 1), ([(math.nan, 1)], .1, fine, 1), ([(1, 2)], .1, fine, 1), ([(1, 0)], .1, fine, 1), ([(1, True)], .1, fine, 1),
                                           ([(1, 1)], 1.0, fine, 1), ([(1, 1)], .1, [(1, 1.0)], 1), ([(1, 1)], .1, [(1, 0.0)], 1), ([(1, 1)], .1, [(1, math.nan)], 1), ([(1, 1)], .1, [], 1),
                                           ([(1, 1)], .1, [(.6, .5), (.6, .4)], 1), ([(1, 1)], .1, [(-.5, .5), (1, .4)], 1), ([(1, 1)], .1, [(math.nan, .5)], 1), ([(1, 1)], .1, fine, 0), ([(1, 1)], .1, fine, 1.0)):
            with self.subTest(units=units, at=at, placed=placed, largest=largest), self.assertRaises(ValueError):
                unit.p_above(units, at, placed, largest)
        for at, hoped, spread in ((0.0, 0.0, .1), (-.1, 0.0, 0.0), (-.1, 0.0, 1.1), (-.1, 0.0, math.nan)):
            with self.assertRaises(ValueError):
                unit.stake_for(at, hoped, spread)


if __name__ == "__main__":
    unittest.main()
