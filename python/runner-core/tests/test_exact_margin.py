import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from fractions import Fraction
from math import comb
import random
import unittest

from infergrade import exact_margin as exact
from infergrade import paired_difference as paired


def chance(items, share, difference, said):
    """The exact chance of a set of outcomes, in fractions, straight from the definition."""
    up, down, same = (share + difference) / 2, (share - difference) / 2, 1 - share
    return sum(comb(items, won) * comb(items - won, lost) * up ** won * down ** lost * same ** (items - won - lost) for won, lost in said)


def outcomes(items):
    return [(won, lost) for won in range(items + 1) for lost in range(items + 1 - won)]


class ExactMarginTests(unittest.TestCase):
    def test_no_true_state_gives_small_p_values_more_often_than_they_say(self):
        """Every outcome of nine questions, for true states on and off any grid, on the margin and beyond it."""
        draw = random.Random(7)
        for at in (Fraction(-1, 10), Fraction(1, 10), Fraction(0)):
            p = {seen: exact.p_above(*seen, 9, float(at)) for seen in outcomes(9)}
            for _ in range(25):
                share = Fraction(draw.randint(1, 9973), 9973)
                difference = min(at, share) if draw.random() < .6 else Fraction(draw.uniform(float(-share), float(min(at, share))))
                difference = max(-share, difference)
                if difference > at or abs(difference) > share:
                    continue
                for level in sorted(set(p.values())):
                    self.assertLessEqual(chance(9, share, difference, [seen for seen in p if p[seen] <= level]), Fraction(level) + Fraction(1, 10 ** 9), (at, share, difference, level))

    def test_a_stretch_is_bounded_between_its_ends_too(self):
        """A search over a grid could miss a peak. The bound of a stretch may not."""
        draw = random.Random(11)
        for gains, losses, items, at in ((2, 14, 134, .03), (1, 9, 60, -.05), (16, 16, 350, -.03), (0, 0, 40, .1), (5, 1, 30, 0.0)):
            least = exact._least_gains(gains, losses, items, at)
            for _ in range(30):
                low = draw.uniform(abs(at) + 1e-6, .6)
                high = min(1.0, low + 10 ** draw.uniform(-5, -.5))
                bound = exact._bound(least, at, low, high)
                for _ in range(4):
                    self.assertLessEqual(exact._bound(least, at, *[draw.uniform(low, high)] * 2), bound + 1e-9)

    def test_the_bound_is_close_where_it_decides(self):
        least = exact._least_gains(14, 2, 134, .03)
        low, high = exact._share_interval(16, 134)
        direct = max(exact._bound(least, .03, share, share) for share in [low + (high - low) * step / 400 for step in range(401)])
        self.assertTrue(direct < exact.p_above(14, 2, 134, .03) - exact.PADDING < direct * 1.004)

    def test_the_rule_is_wrong_at_most_as_often_as_it_says(self):
        """Today's rule is not: that is why the check exists."""
        for at_loss, said in ((True, "damage_beyond_margin"), (False, "no_damage_beyond_margin")):
            with self.subTest(said):
                now, checked = [], []
                for seen in outcomes(30):
                    if abs(seen[0] - seen[1]) < 2 and at_loss:
                        continue
                    answer = exact.checked_verdict(*seen, 30, .03)
                    now += [seen] * (answer["without_check"] == said)
                    checked += [seen] * (answer["verdict"] == said)
                self.assertTrue(set(checked) < set(now))
                worst = [max(float(chance(30, Fraction(step, 1000), Fraction(-3, 100), said_so)) for step in (*range(30, 200, 2), *range(200, 1000, 20))) for said_so in (now, checked)]
                self.assertGreater(worst[0], .025)
                self.assertLess(worst[1], .025)

    def test_it_promises_nothing_for_a_fixed_set_of_unequal_questions(self):
        """Independent questions, 124 that never change and 10 that always do. The expected difference is exactly the margin."""
        gain = Fraction(701, 1000)
        self.assertEqual(10 * (2 * gain - 1) / 134, Fraction(3, 100))
        for gains, losses, said in ((10, 0, "gain_beyond_margin"), (0, 10, "damage_beyond_margin")):
            self.assertLess(exact.checked_verdict(gains, losses, 134, .03)["p_values"][said], .025)
        self.assertGreater(gain ** 10, Fraction(1, 40))
        self.assertIn("Independence alone is not enough", exact.__doc__)

    def test_gains_and_losses_are_treated_alike(self):
        for gains, losses, items, at in ((3, 9, 60, .05), (0, 7, 40, .03), (12, 12, 200, .04)):
            self.assertEqual(exact.p_above(gains, losses, items, -at), exact.p_below(losses, gains, items, at))
            self.assertAlmostEqual(paired._score(gains, losses, items, -at), -paired._score(losses, gains, items, at), places=9)

    def test_more_gains_never_speak_less_for_a_gain(self):
        values = [exact.p_above(gains, 12 - gains, 80, .02) for gains in range(13)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_the_check_only_withholds(self):
        cases = {(14 - n, n, 134): None for n in (2, 12)}
        cases.update({(2, 14, 134): ("damage_beyond_margin", "unresolved"), (0, 20, 134): ("damage_beyond_margin", "damage_beyond_margin"), (0, 0, 30): ("unresolved", "unresolved"),
                      (20, 20, 1000): ("no_damage_beyond_margin", "no_damage_beyond_margin")})
        for seen, expected in cases.items():
            with self.subTest(seen):
                answer = exact.checked_verdict(*seen, .03)
                self.assertEqual(answer["without_check"], paired.verdict(paired.score_interval(*seen), .03))
                self.assertIn(answer["verdict"], (answer["without_check"], "unresolved"))
                if expected:
                    self.assertEqual((answer["without_check"], answer["verdict"]), expected)
        self.assertTrue(exact.checked_verdict(20, 20, 1000, .03)["equivalent_within_margin"])
        self.assertFalse(exact.checked_verdict(60, 20, 1000, .03)["equivalent_within_margin"])

    def test_a_gain_beyond_the_margin_needs_the_check_as_well(self):
        for gains, losses, today, checked in ((14, 2, True, False), (20, 0, True, True), (5, 5, False, False)):
            with self.subTest(gains=gains):
                self.assertEqual(paired.score_interval(gains, losses, 134)[0] > .03, today)
                self.assertIs(exact.checked_verdict(gains, losses, 134, .03)["gain_beyond_margin"], checked)

    def test_nothing_changed_and_everything_changed(self):
        self.assertLess(exact.p_above(0, 0, 200, -.03), .025)
        self.assertGreater(exact.p_above(0, 0, 30, -.03), .025)
        self.assertEqual(exact.p_above(0, 30, 30, -.03), 1.0)
        self.assertLess(exact.p_above(30, 0, 30, .5), .001)
        for wrong in ((-1, 0, 5, 0.0), (3, 3, 5, 0.0), (1, True, 5, 0.0), (1, 1, 5, 1.0), (1, 1, 5, float("nan"))):
            with self.assertRaises(ValueError):
                exact.p_above(*wrong)


if __name__ == "__main__":
    unittest.main()
