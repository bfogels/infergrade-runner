"""Length, time and finished answers: small cases whose right answer can be checked by hand."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import unittest

from infergrade import public_harness_evidence as evidence


def item(correct=1.0, seconds=5.0, tokens=100, limit=4096, **change):
    return {"item_id": 1, "status": "graded", "scores": {"correct": correct}, "seconds": seconds, "output_tokens": tokens, "hit_token_cap": tokens is not None and tokens >= limit,
            "empty_answer": False, "reasoning_characters": 0, "inline_think_tag": False, "reply_sha256": "r", **change}


def seen(items, limit=4096):
    found = evidence.observed(items, ("correct",), (), limit)
    return found, found["metrics"]["correct"]


def counts(steps):
    return [step["items"] for step in steps]


class ObservedTests(unittest.TestCase):
    def test_no_success_has_no_time_per_success(self):
        """WD-029: two wrong answers of 2 and 8 seconds once gave 10 seconds per correct answer and a median of 8."""
        found, correct = seen([item(0.0, 2.0), item(0.0, 8.0)])
        self.assertEqual((correct["seconds_per_correct_finished_answer"], correct["output_tokens_per_correct_finished_answer"]), (None, None))
        self.assertEqual((found["seconds"]["median"], found["seconds"]["p95"], found["seconds"]["total"]), (5.0, 8.0, 10.0))

    def test_time_per_success_charges_for_the_wrong_answers_too(self):
        _, correct = seen([item(1.0, 2.0, 100), item(1.0, 3.0, 200), item(0.0, 7.0, 300)])
        self.assertEqual((correct["seconds_per_correct_finished_answer"], correct["output_tokens_per_correct_finished_answer"]), (6.0, 300.0))

    def test_the_95th_percentile_is_the_nearest_rank(self):
        for size, rank in ((1, 1), (2, 2), (19, 19), (20, 19), (21, 20), (28, 27), (40, 38), (100, 95), (101, 96), (1000, 950)):
            self.assertEqual(evidence.spread(list(range(1, size + 1)))["p95"], rank, size)

    def test_a_missing_time_is_late_and_never_zero(self):
        for nothing in (None, 0, 0.0, -1.0, True, "5", float("nan"), float("inf")):
            with self.subTest(nothing):
                found, correct = seen([item(seconds=4.0), item(seconds=nothing), item(seconds=6.0)])
                self.assertEqual(found["seconds"], {"median": 6.0, "p95": None, "longest": None, "total": None, "missing": 1})
                self.assertEqual(counts(correct["correct_and_finished_within_seconds"]), [2, 2, 2, 2, 2])
                self.assertEqual(correct["correct_and_finished_within_seconds"][0]["share"], 2 / 3)
                self.assertIsNone(correct["seconds_per_correct_finished_answer"])
                self.assertEqual(correct["output_tokens_per_correct_finished_answer"], 100.0)
        self.assertIsNone(seen([item(seconds=1.0), item(seconds=None)])[0]["seconds"]["median"], "half of the times are unknown")

    def test_only_answers_that_ended_by_themselves_and_say_something_are_finished(self):
        found, correct = seen([item(), item(tokens=4096), item(empty_answer=True), item(empty_answer=True, reasoning_characters=9), item(0.0), item(inline_think_tag=True)])
        self.assertEqual((found["scheduled"], found["finished"], found["cut_off"], found["empty"], found["only_thinking"], found["uncertain"]), (6, 3, 1, 2, 1, 2))
        self.assertEqual((correct["correct"], correct["correct_and_finished"], correct["correct_but_cut_off"]), (5, 2, 1))
        self.assertEqual(counts(correct["correct_and_finished_within_seconds"]), [2] * 5)
        self.assertEqual(correct["correct_and_finished_within_tokens"][-1], {"tokens": 4096, "items": 2, "share": 2 / 6})

    def test_on_time_is_a_share_of_every_scheduled_question(self):
        _, correct = seen([item(seconds=s) for s in (10.0, 10.1, 60.0, 239.0, 500.0)] + [item(0.0, 1.0)] * 5)
        self.assertEqual([(step["seconds"], step["items"], step["share"]) for step in correct["correct_and_finished_within_seconds"]],
                         [(10, 1, 0.1), (30, 2, 0.2), (60, 3, 0.3), (120, 3, 0.3), (240, 4, 0.4)])

    def test_the_curve_stops_at_the_runs_own_limit(self):
        for limit, steps in ((100, [100]), (256, [256]), (1000, [256, 512, 1000]), (2048, [256, 512, 1024, 2048]), (65536, list(evidence.TOKENS))):
            self.assertEqual([step["tokens"] for step in evidence.curve([item(limit=limit)], "correct", limit)], steps)

    def test_a_reply_as_long_as_a_smaller_limit_would_have_been_cut_off_by_it(self):
        _, correct = seen([item(tokens=n) for n in (255, 256, 1023, 1024, 4095)])
        self.assertEqual(counts(correct["correct_and_finished_within_tokens"]), [1, 2, 3, 4, 5])

    def test_fractions_are_neither_right_nor_wrong(self):
        found = evidence.observed([item(0.4), item(0.9)], ("correct",), ("correct",), 4096)
        self.assertEqual((found["metrics"], found["seconds"]["total"]), ({"correct": None}, 10.0))

    def test_it_always_says_what_it_is(self):
        found, _ = seen([item()])
        self.assertIn("indicative", found["timing"])
        self.assertIn("Not a score of cut-off replies", found["curves"])
        self.assertIn("indicative", evidence.side_by_side([item()], [item()])["timing"])


class GenerationTests(unittest.TestCase):
    """Every reply needs a generation of the server's, and generations that no reply owns need a reason."""

    def problem(self, generations, items, **how):
        return evidence.generation_problem([{"server_logged": {"generations": count}} for count in generations], items, **how)

    def test_single_replies_allow_one_lost_reply_for_each_interrupted_attempt_and_no_more(self):
        items = [{"item_id": n} for n in range(10)]
        self.assertIsNone(self.problem([10], items, many_replies=False))
        self.assertIn("so some were asked again", self.problem([11], items, many_replies=False))
        self.assertIsNone(self.problem([4, 7], items, many_replies=False))
        self.assertIn("so some were asked again", self.problem([4, 8], items, many_replies=False))
        self.assertIn("only 9 generations", self.problem([9], items, many_replies=False))
        # What an item says about requests that were asked again is for items of many replies. It loosens nothing here.
        told = [{"item_id": n, "failed_attempts": 5, "generations_passed_over": 5} for n in range(10)]
        self.assertIn("so some were asked again", self.problem([11], told, many_replies=False))
        self.assertIn("so some were asked again", self.problem([4, 8], told, many_replies=False, most_replies_per_item=50))

    def test_an_item_of_many_replies_that_was_stopped_can_leave_as_many_generations_as_an_item_has_replies(self):
        # Twelve tasks of 50 replies. The run was stopped in its third task, which had 47 replies by then and was asked again from its first message.
        items = [{"item_id": n, "reply_tokens": [5] * 50} for n in range(12)]
        self.assertIsNone(self.problem([147, 500], items, many_replies=True), "600 replies and the 47 that the stopped task left")
        self.assertIsNone(self.problem([150, 500], items, many_replies=True))
        self.assertIn("so some were asked again", self.problem([151, 500], items, many_replies=True), "more than one whole task for one interrupted attempt")
        self.assertIn("so some were asked again", self.problem([601], items, many_replies=True), "a run that was never stopped left nothing")
        # The longest item of the run is the least that a stopped one can have left. A caller that knows the benchmark's own most says so.
        short = [{"item_id": n, "reply_tokens": [5] * 3} for n in range(12)]
        self.assertIn("so some were asked again", self.problem([40, 36], short, many_replies=True))
        self.assertIsNone(self.problem([40, 36], short, many_replies=True, most_replies_per_item=50))
        self.assertIn("so some were asked again", self.problem([87, 36], short, many_replies=True, most_replies_per_item=50))

    def test_a_request_that_was_asked_again_left_a_generation_that_its_item_names(self):
        # One task ended at a reply that the server could not read: the benchmark asked 40 times, and the lane passed those generations over.
        items = [{"item_id": 0, "reply_tokens": [7, 7], "generations_passed_over": 40}, {"item_id": 1, "reply_tokens": [5]}]
        self.assertIsNone(self.problem([43], items, many_replies=True))
        self.assertIn("so some were asked again", self.problem([44], items, many_replies=True))
        self.assertIn("so some were asked again", self.problem([43], [{**items[0], "generations_passed_over": 0}, items[1]], many_replies=True))
        # tau2 and BFCL name the requests that the server answered with an error and that the harness then asked again.
        talks = [{"item_id": 0, "reply_tokens": [7, 7], "failed_attempts": 2}, {"item_id": 1, "reply_tokens": [5], "failed_attempts": None}]
        self.assertIsNone(self.problem([5], talks, many_replies=True))
        self.assertIn("so some were asked again", self.problem([6], talks, many_replies=True))


class SideBySideTests(unittest.TestCase):
    def test_ratios_are_taken_on_the_same_questions(self):
        before = [item(seconds=s, tokens=t) for s, t in ((10.0, 100), (20.0, 200), (40.0, 400))]
        after = [item(seconds=s, tokens=t) for s, t in ((5.0, 100), (30.0, 100), (20.0, 4096))]
        found = evidence.side_by_side(before, after)
        self.assertEqual(found["seconds"], {"missing_in_either": 0, "median_ratio": 0.5, "total_ratio": 55 / 70, "median_difference": -5.0, "candidate_lower_on": 2})
        self.assertEqual(found["output_tokens"], {"missing_in_either": 0, "median_ratio": 1.0, "total_ratio": 4296 / 700, "median_difference": 0, "candidate_lower_on": 1})
        self.assertEqual(found["finished"], {"both": 2, "neither": 0, "only_candidate": 0, "only_comparator": 1})

    def test_one_missing_time_leaves_no_ratio(self):
        """The reply without a time may be the slow one, so a ratio from the others could flatter."""
        found = evidence.side_by_side([item(seconds=10.0), item(seconds=10.0)], [item(seconds=1.0), item(seconds=None)])
        self.assertEqual(found["seconds"], {"missing_in_either": 1, "median_ratio": None, "total_ratio": None, "median_difference": None, "candidate_lower_on": None})
        self.assertEqual(found["output_tokens"]["total_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
