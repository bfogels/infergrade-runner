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
                    for flips in (margin, margin + 0.01, 0.1, 0.2, 0.24, 0.3))
        self.assertLess(worst, 0.0261)  # the target is 2.5%; 100 items, 3 points and 24% flips is the worst known cell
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
        self.assertEqual(paired.compare(5, 60, 460, 0.03)["verdict"], "damage_beyond_margin")
        for gains, losses in ((20, 45), (0, 20)):  # certainly a loss, but perhaps not a 3 point one
            modest = paired.compare(gains, losses, 1000, 0.03)
            self.assertEqual((modest["verdict"], modest["change_detected"]), ("unresolved", "loss"))
        tiny_but_real = paired.compare(2, 14, 1000, 0.03)
        self.assertEqual((tiny_but_real["verdict"], tiny_but_real["change_detected"]), ("no_damage_beyond_margin", "loss"))
        self.assertEqual(paired.compare(40, 5, 1000, 0.03)["change_detected"], "gain")
        with self.assertRaises(ValueError):
            paired.verdict((0.0, 0.1), 0)

    def test_item_plans_say_what_they_assume(self):
        self.assertEqual(paired.items_to_clear(0.10, 0.03), 873)  # 7.85 x 0.10 / 0.03^2
        self.assertEqual((paired.fewest_items(0.03), paired.items_to_clear(0.01, 0.03)), (125, 125))
        self.assertIsNone(paired.items_to_clear(0.1, 0.03, difference=-0.03))
        small = paired.compare(0, 0, 28, 0.03)
        self.assertEqual((small["verdict"], small["items_to_clear"]["if_nothing_really_changed"]), ("unresolved", 935))
        # 1,000 items and a 2 point loss: "1,001 would settle it" was nonsense.
        lossy = paired.compare(45, 65, 1000, 0.03)["items_to_clear"]
        self.assertIsNone(lossy["if_nothing_really_changed"])
        self.assertGreater(lossy["if_this_difference_is_real"], 8000)
        self.assertEqual(paired.family_alpha(5), 0.01)

    def test_transfer_needs_both_machines_to_agree_closely(self):
        def changes(items, gains, losses, offset=0):
            return {str((n + offset) % items): 1 if n < gains else -1 if n < gains + losses else 0 for n in range(items)}

        def carries(here, there):
            return paired.transfers(paired.transfer_interval(here, there), 0.03)

        self.assertTrue(carries(changes(3000, 20, 25), changes(3000, 22, 24)))
        self.assertFalse(carries(changes(100, 2, 3), changes(100, 2, 3)))  # equal, but too few items
        self.assertFalse(carries(changes(1000, 10, 60), changes(1000, 30, 30)))
        for wrong in ({"a": 1}, {"b": 2}, {}):
            with self.assertRaises(ValueError):
                paired.transfer_interval({"b": 1}, wrong)

    def test_rare_opposite_changes_cannot_pass_unseen(self):
        """Each item gains here and is lost there with chance t/2, so the true contrast is exactly t."""
        tolerance = 0.03
        for items in (100, 180, 250, 300, 400, 600, 1000):
            wrong = 0.0
            for changed in range(0, 40):
                here = {n: int(n < changed) for n in range(items)}
                there = {n: -value for n, value in here.items()}
                if paired.transfers(paired.transfer_interval(here, there), tolerance):
                    wrong += math.comb(items, changed) * (tolerance / 2) ** changed * (1 - tolerance / 2) ** (items - changed)
            with self.subTest(items=items):
                self.assertLess(wrong, 0.025)

    def test_grouped_results_that_hardly_changed_are_unresolved(self):
        def groups(gains, losses, count, size=1):
            return {str(n): [1 if n < gains else -1 if n < gains + losses else 0] * size for n in range(count)}

        for gains, losses, count, size in ((1, 0, 20, 1), (2, 1, 80, 1), (0, 2, 80, 1), (4, 1, 80, 1), (1, 0, 20, 4), (0, 0, 50, 2), (12, 0, 12, 1)):
            answer = paired.compare_groups(groups(gains, losses, count, size), 0.03)
            with self.subTest((gains, losses, count)):
                self.assertEqual((answer["verdict"], answer["interval"]), ("unresolved", None))
                self.assertTrue(answer["withheld_because"])
        changed = paired.compare_groups(groups(12, 40, 200, 2), 0.03)
        self.assertEqual((changed["verdict"], changed["change_detected"]), ("damage_beyond_margin", "loss"))
        for options in ({"alpha": 1.5}, {"alpha": 1e-3, "resamples": 4000}):
            with self.assertRaises(ValueError):
                paired.clustered_interval(groups(12, 12, 60), **options)
        shared = paired.compare_groups(groups(12, 12, 60), 0.03, alpha=paired.family_alpha(10))
        self.assertAlmostEqual(shared["confidence"], 0.9975)
        for bad, margin in (({}, 0.03), ({"a": []}, 0.03), ({"a": [float("nan")]}, 0.03), (groups(1, 0, 20), 0)):
            with self.assertRaises(ValueError):
                paired.compare_groups(bad, margin)

    def test_unseen_group_changes_sign_or_margin(self):
        # Two equally common small changes plus a rare third outcome.
        # Even the exactly balanced sample alone occurs more often than alpha.
        for n, common, rare, probability, truth in ((12, 0.01, -0.99, 0.01, 0.0), (130, -0.029, -0.529, 0.002, -0.03)):
            self.assertAlmostEqual((1 - probability) * common + probability * rare, truth)
            self.assertGreater(math.comb(n, n // 2) * ((1 - probability) / 2) ** n, 0.05)
            for sign in (1, -1):
                groups = {str(i): [sign * (common + (-1)**i * 0.0001)] for i in range(n)}
                answer = paired.compare_groups(groups, 0.03)
                with self.subTest(n=n, sign=sign):
                    low, high = answer["interval"]
                    self.assertLessEqual(low, sign * truth)
                    self.assertGreaterEqual(high, sign * truth)
                    if n == 12:
                        self.assertIsNone(answer["change_detected"])
                    elif sign == 1:
                        self.assertEqual(answer["verdict"], "unresolved")

    def test_sensitivity_keeps_the_bootstrap_and_weights_whole_groups(self):
        include = paired._include_unseen_groups
        narrow = (-0.001, 0.001)
        equal = include(narrow, 0.0, [1] * 130, 0.025)
        self.assertAlmostEqual((1 - equal[1]) ** 130, 0.0125)
        self.assertEqual(include(narrow, 0.0, [4] * 130, 0.025), equal)
        self.assertGreater(include(narrow, 0.0, [1] * 129 + [4], 0.025)[1], equal[1])
        self.assertGreater(include(narrow, 0.0, [1] * 130, 0.0025)[1], equal[1])
        self.assertEqual(include((-0.4, 0.6), 0.0, [1] * 130, 0.025), (-0.4, 0.6))

    def test_a_small_panel_cannot_rule_out_a_rare_collapse(self):
        rng = random.Random(3)
        for count, verdict in ((80, "unresolved"), (130, "unresolved"), (160, "no_damage_beyond_margin")):
            scores = {str(n): [rng.gauss(0, 0.02)] for n in range(count)}
            with self.subTest(count):
                self.assertEqual(paired.compare_groups(scores, 0.03)["verdict"], verdict)
        better = paired.compare_groups({str(n): [0.2 + rng.gauss(0, 0.02)] for n in range(80)}, 0.03)
        self.assertEqual((better["verdict"], better["change_detected"]), ("unresolved", "gain"))

    def test_multiple_binary_draws_obey_the_same_floor_as_question_means(self):
        for count, verdict in ((80, "unresolved"), (130, "unresolved"), (160, "no_damage_beyond_margin")):
            draws = {str(i): [1 if i < 5 else -1 if i < 10 else 0, 0, 0, 0] for i in range(count)}
            means = {key: [sum(values) / len(values)] for key, values in draws.items()}
            with self.subTest(count=count):
                raw = paired.compare_groups(draws, 0.03)
                reduced = paired.compare_groups(means, 0.03)
                self.assertIsNotNone(raw["interval"])
                self.assertEqual(raw["interval"], reduced["interval"])
                self.assertEqual(raw["verdict"], verdict)
                self.assertEqual(raw["withheld_because"], reduced["withheld_because"])

    def test_grouped_losses_at_the_margin_are_rarely_called_safe(self):
        rng, runs = random.Random(5), 200
        for count, p_gain, p_loss in ((80, 0.015, 0.045), (80, 0.08, 0.11), ):
            cleared = 0
            for run in range(runs):
                data = {}
                for group in range(count):
                    draw = rng.random()
                    data[str(group)] = [1 if draw < p_gain else -1 if draw < p_gain + p_loss else 0] * rng.choice((2, 4, 8))
                cleared += paired.compare_groups(data, 0.03, resamples=1600, seed=run)["verdict"] == "no_damage_beyond_margin"
            with self.subTest(count=count, p_loss=p_loss):
                self.assertLessEqual(cleared / runs, 0.055)

    def test_grouped_interval_covers_when_items_in_a_group_move_together(self):
        rng, missed, runs = random.Random(11), 0, 200
        for run in range(runs):
            groups = {}
            for group in range(40):
                shift = rng.gauss(0, 0.3)
                groups[str(group)] = [shift + rng.gauss(-0.02, 0.2) for _ in range(rng.choice((2, 4, 8)))]
            low, high = paired.clustered_interval(groups, resamples=800, seed=run)
            missed += not low <= -0.02 <= high
        self.assertLessEqual(missed / runs, 0.09)

    def test_flips_refuses_different_items(self):
        self.assertEqual(paired.flips({"a": True, "b": False, "c": True}, {"a": False, "b": True, "c": True}), (1, 1, ["a", "b"]))
        with self.assertRaises(ValueError):
            paired.flips({"a": True}, {"b": True})


if __name__ == "__main__":
    unittest.main()
