"""Calibration is computed exactly for pass/fail items, and simulated for grouped ones."""
import math
import random
import unittest

from infergrade import paired_difference as paired

_LOG_FACTORIAL = [0.0]
for _n in range(1, 1001):
    _LOG_FACTORIAL.append(_LOG_FACTORIAL[-1] + math.log(_n))


def chance(items, gains, losses, p_gain, p_loss):
    total = _LOG_FACTORIAL[items] - sum(_LOG_FACTORIAL[k] for k in (gains, losses, items - gains - losses))
    for count, p in ((gains, p_gain), (losses, p_loss), (items - gains - losses, 1 - p_gain - p_loss)):
        if p <= 0 and count:
            return 0.0
        total += count * math.log(p) if count else 0
    return math.exp(total)


def false_all_clear(items, margin, flip_rate):
    """Exact chance of "no damage" when the true loss equals the margin."""
    p_loss, p_gain, total = (flip_rate + margin) / 2, (flip_rate - margin) / 2, 0.0

    def likely(p):
        spread = 7 * math.sqrt(items * p * (1 - p))
        return range(max(0, int(items * p - spread - 3)), min(items, int(items * p + spread + 12)) + 1)

    for losses in likely(p_loss):
        for gains in likely(p_gain) if p_gain > 1e-12 else (0,):
            if gains + losses <= items and paired._score(gains, losses, items, -margin) > 1.959964:
                total += chance(items, gains, losses, p_gain, p_loss)
    return total


class PairedDifferenceTests(unittest.TestCase):
    def test_a_true_loss_at_the_margin_is_rarely_called_safe(self):
        worst = max(false_all_clear(items, margin, flips) for items in (100, 300, 460, 1000) for margin in (0.03, 0.05)
                    for flips in (margin, margin + 0.01, 0.1, 0.2, 0.3))
        self.assertLess(worst, 0.026)  # the target is 2.5%
        # The case where paired_analysis labels 5.24% of such runs equivalent.
        self.assertLess(false_all_clear(300, 0.03, 0.03), 0.02)

    def test_the_interval_is_symmetric_and_keeps_its_width_at_the_edges(self):
        for gains, losses, items in ((0, 0, 50), (0, 0, 1000), (3, 0, 300), (0, 300, 300), (7, 7, 100)):
            low, high = paired.score_interval(gains, losses, items)
            mirrored = paired.score_interval(losses, gains, items)
            self.assertTrue(-1 <= low <= (gains - losses) / items <= high <= 1)
            self.assertAlmostEqual(low, -mirrored[1], places=9)
        low, high = paired.score_interval(0, 0, 100)
        self.assertGreater(high - low, 0.05)  # no flips is not certainty

    def test_interval_and_score_agree(self):
        for gains, losses, items in ((4, 9, 120), (0, 5, 300), (40, 31, 460)):
            low, high = paired.score_interval(gains, losses, items)
            self.assertAlmostEqual(paired._score(gains, losses, items, low), 1.959964, places=4)
            self.assertAlmostEqual(paired._score(gains, losses, items, high), -1.959964, places=4)

    def test_verdicts_need_the_whole_interval(self):
        self.assertEqual(paired.compare(20, 22, 1000, 0.03)["verdict"], "no_damage_beyond_margin")
        self.assertEqual(paired.compare(5, 60, 460, 0.03)["verdict"], "damage_detected")
        small = paired.compare(0, 0, 28, 0.03)
        self.assertEqual((small["verdict"], small["detects_change"]), ("unresolved", False))
        self.assertGreater(small["items_needed_estimate"], 28)
        tiny_but_real = paired.compare(2, 14, 1000, 0.03)
        self.assertEqual((tiny_but_real["verdict"], tiny_but_real["detects_change"]), ("no_damage_beyond_margin", True))
        with self.assertRaises(ValueError):
            paired.verdict((0.0, 0.1), 0)

    def test_items_needed_matches_the_planning_rule(self):
        self.assertEqual(paired.items_needed(0.10, 0.03), 873)  # 7.85 x 0.10 / 0.03^2
        self.assertEqual(paired.family_alpha(5), 0.01)

    def test_transfer_needs_both_machines_to_agree_closely(self):
        self.assertTrue(paired.transfers(paired.transfer_interval((20, 25), (22, 24), 3000), 0.03))
        self.assertFalse(paired.transfers(paired.transfer_interval((2, 3), (2, 3), 100), 0.03))  # equal, but too few items
        self.assertFalse(paired.transfers(paired.transfer_interval((10, 60), (30, 30), 1000), 0.03))

    def test_transfer_interval_covers_when_machines_share_items(self):
        rng, items, missed = random.Random(7), 400, 0
        for _ in range(400):
            here, there = [0, 0], [0, 0]
            for _item in range(items):
                fragile = rng.random() < 0.12  # the same items tend to flip on both machines
                for counts in (here, there):
                    if fragile and rng.random() < 0.6:
                        counts[rng.random() < 0.5] += 1
            low, high = paired.transfer_interval(tuple(here), tuple(there), items)
            missed += not low <= 0 <= high
        self.assertLessEqual(missed / 400, 0.06)

    def test_grouped_interval_covers_when_items_in_a_group_move_together(self):
        rng, missed, runs = random.Random(11), 0, 200
        for run in range(runs):
            groups = {}
            for group in range(40):
                shift = rng.gauss(0, 0.3)
                groups[str(group)] = [shift + rng.gauss(-0.02, 0.2) for _ in range(rng.choice((2, 4, 8)))]
            low, high = paired.clustered_interval(groups, resamples=400, seed=run)
            missed += not low <= -0.02 <= high
        self.assertLessEqual(missed / runs, 0.09)
        with self.assertRaises(ValueError):
            paired.clustered_interval({"a": [1.0]})

    def test_flips_refuses_different_items(self):
        self.assertEqual(paired.flips({"a": True, "b": False, "c": True}, {"a": False, "b": True, "c": True}), (1, 1, ["a", "b"]))
        with self.assertRaises(ValueError):
            paired.flips({"a": True}, {"b": True})


if __name__ == "__main__":
    unittest.main()
