"""Endpoint comparison needs two independently observed sets of requests."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import unittest

from infergrade import endpoint_compare as pair
from infergrade import endpoint_performance as perf
from infergrade import public_harness as lane
from test_endpoint_compare import report, rows


def observed(start, seconds):
    requests = rows(count=3, start=start)
    result = report(requests, experimental=True, publishable=False)
    level = result["levels"][0]
    level["summary"] = perf.summarize(requests, result["request"]["first_answer_target_ms"], False, seconds)
    pair.check(result)
    return result


class ObservationIdentityTests(unittest.TestCase):
    def test_recomputing_client_duration_does_not_create_another_run(self):
        # A reader that missed the client's .25 fractional timestamp used
        # the three seconds in the requests instead of the full 15 seconds.
        first, second = observed(1, 0.0), observed(1, 15.0)
        self.assertEqual(first["levels"][0]["requests"], second["levels"][0]["requests"])
        self.assertEqual([r["levels"][0]["summary"]["on_time_per_second"] for r in (first, second)], [1.0, 0.2])
        for left, right in ((first, second), (second, first)):
            with self.subTest(seconds=left["levels"][0]["summary"]["seconds_to_drain"]), self.assertRaises(lane.HarnessError):
                pair.compare(left, right)

    def test_a_level_annotation_does_not_create_another_run(self):
        first, second = observed(1, 15.0), observed(1, 15.0)
        second["levels"][0]["peak_pressure_level"] = None
        pair.check(second)
        with self.assertRaises(lane.HarnessError):
            pair.compare(first, second)

    def test_fresh_clocks_allow_identical_timings_and_distinct_client_durations(self):
        for seconds in (3.0, 15.0):
            with self.subTest(seconds=seconds):
                result = pair.compare(observed(1, 3.0), observed(31_000_000_001, seconds))
                self.assertEqual(result["label"], "controlled")
                self.assertIsNone(result["winner"])
                self.assertIs(result["publishable"], False)
