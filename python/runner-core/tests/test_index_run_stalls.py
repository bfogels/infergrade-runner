"""What let an index run stand still for hours: more questions at once than can be answered within one request's time, and nothing that said so.

A harness gives up a request after REQUEST_SECONDS and asks it again from the first token. If each of many questions at once is written too slowly
to end within that time, the same questions are asked over and over. No model runs here, and the speeds are invented.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from infergrade import capability_index as index
from infergrade import capability_index_at_once as at_once
from infergrade import public_harness as lane
from own_harness_cache import use_own_harness_cache
import test_public_harness as harness_tests

REPLY = 32768  # the reply limit of index v0.2
CEILING = 16
BY_MEMORY = {"asked": CEILING, "used": CEILING, "because": "memory_estimate"}


def setUpModule():
    use_own_harness_cache()


def together(count):
    """Tokens a second of a large model on a small machine, all places added up. More at once always write more, and each of them ever slower: 24 alone, 11 at 4, 5 at 16."""
    return 24 * count ** 0.46


class HowManyAtOnceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.request = harness_tests.make_request(self.work)
        self.request["limits"].update(output_tokens_per_item=REPLY, request_timeout_seconds=index.REQUEST_SECONDS)

    def chosen(self, burst):
        """What the index makes of the memory rule's 16, with this in place of a burst of requests."""
        with mock.patch.object(at_once, "busy", return_value=None), mock.patch.object(lane, "leashed", lambda *_: contextlib.nullcontext()), \
                mock.patch.object(lane, "_wait_ready"), mock.patch.object(lane, "_free_port", return_value=1), mock.patch.object(at_once, "burst", burst):
            return index.fastest_under("metal", CEILING, BY_MEMORY, self.request, {}, self.work / "cache", lambda _line: None, [], gate=None)

    def test_a_failed_measurement_does_not_leave_the_most_that_memory_holds(self):
        def fails(*_):
            raise lane.HarnessError("the server did not answer every request of the measurement as asked")
        used, why = self.chosen(fails)
        self.assertIn("did not answer every request", why["measurement"]["not_measured"])
        self.assertLess(used, CEILING, "nobody knows how fast this machine is, and it is asked the most that its memory holds")

    def test_the_number_that_a_measurement_chooses_lets_a_whole_reply_end_within_one_requests_time(self):
        used, why = self.chosen(lambda _base, _sampler, count, *_: together(count))
        self.assertEqual(why["because"], at_once.MEASURED)
        seconds = REPLY * used / together(used)
        self.assertLessEqual(seconds, index.REQUEST_SECONDS, "%d at once: by the measurement's own readings a reply of %d tokens takes longer than a request may" % (used, REPLY))


def steady(table):
    """A burst with these tokens a second in total, and for a number beside them the next smaller one's rate for each place."""
    def burst(_base, _sampler, count, *_):
        nearest = max(one for one in table if one <= count)
        return table[nearest] * count / nearest
    return burst


SMALL_AND_FAST = {1: 90, 4: 280, 8: 514, 16: 683}
SLOW = {1: 24, 2: 40, 3: 50, 4: 66}


class TheTimeOfOneReplyTests(HowManyAtOnceTests):
    """Which numbers at once leave one whole reply the time that a request may take."""
    locals().update({name: None for name in dir(HowManyAtOnceTests) if name.startswith("test_")})

    def under(self, ceiling, burst, kind="metal", gate=None):
        self.said = []
        with mock.patch.object(at_once, "busy", return_value=None), mock.patch.object(lane, "leashed", lambda *_: contextlib.nullcontext()), \
                mock.patch.object(lane, "_wait_ready"), mock.patch.object(lane, "_free_port", return_value=1), mock.patch.object(at_once, "burst", burst):
            return index.fastest_under(kind, ceiling, {"asked": CEILING, "used": ceiling, "because": "memory_estimate"}, self.request, {}, self.work / "cache", self.said.append, [], gate=gate)

    def failing(self, table, fails):
        """The bursts of `table`, but the ones with these numbers, counted from 1, break off."""
        asked, plain = [], steady(table)

        def burst(_base, _sampler, count, *_):
            asked.append(count)
            if fails(len(asked)):
                raise lane.HarnessError("the server did not answer every request of the measurement as asked")
            return plain(None, None, count)
        return burst, asked

    def test_todays_share_is_changed_on_purpose_only(self):
        self.assertEqual(at_once.ROOM, 0.48)

    def test_the_share_is_the_border(self):
        most = at_once.ROOM * index.REQUEST_SECONDS
        exact = REPLY * 4 / most  # all four together, so that a whole reply takes exactly that long
        self.assertEqual([at_once.has_time(self.request, 4, exact * factor) for factor in (1.0001, 0.9999)], [True, False])
        self.assertEqual(at_once.reply_seconds(self.request, 4, 66), REPLY * 4 / 66)

    def test_a_small_fast_model_is_still_asked_sixteen(self):
        used, why = self.under(16, steady(SMALL_AND_FAST))
        self.assertEqual((used, why["because"], at_once.notice(why)), (16, at_once.MEASURED, None))
        self.assertNotIn(at_once.LIMITED, " ".join(self.said))
        self.assertEqual(why["measurement"]["words"], "16 at once was the fastest, also with one place idle")

    def test_a_slow_model_gets_the_most_that_has_the_time_and_not_the_fastest_and_not_one(self):
        used, why = self.under(4, steady(SLOW))
        self.assertEqual(at_once.choice({count: [speed] for count, speed in SLOW.items()}, [1, 2, 4])[0], 4)
        self.assertEqual(used, 2)
        self.assertEqual(why["measurement"]["words"], "2 at once, limited by the time one reply may take: with 4 at once more is written in total, but a full-length reply of 32,768 tokens "
                         "would take about 1,986 s by an estimate, and a request may take 3,600 s")
        self.assertIn(why["measurement"]["words"], " ".join(self.said))
        self.assertEqual(at_once.notice(why), why["measurement"]["words"])

    def test_speeds_that_keep_rising_do_not_choose_the_ceiling(self):
        used, _ = self.under(16, lambda _base, _sampler, count, *_: together(count))
        self.assertLess(used, 16)
        self.assertLessEqual(at_once.reply_seconds(self.request, used, together(used)), at_once.ROOM * index.REQUEST_SECONDS)

    def test_the_tests_for_an_idle_place_and_for_the_spread_still_decide_among_those_that_have_the_time(self):
        table = {1: 100, 2: 200, 3: 180, 4: 210}  # four is faster when full and loses it with one place idle
        self.assertEqual(self.under(4, lambda _base, _sampler, count, *_: table[count])[0], 2)

    def test_where_even_one_has_not_the_time_it_is_one_and_the_run_goes_on(self):
        for speed, words in ((5, "Even one at a time a full-length reply would take longer than the request limit; long replies will be cut off or asked again. That is an estimate: about 6,554 s"),
                             (12, "Even one at a time a full-length reply may take longer than the request limit; long replies may be cut off or asked again. That is an estimate: about 2,731 s")):
            with self.subTest(speed):
                self.setUp()
                used, why = self.under(16, steady({1: speed, 16: speed * 4}))
                self.assertEqual((used, why["because"]), (1, at_once.MEASURED))
                self.assertTrue(why["measurement"]["words"].startswith(words), why["measurement"]["words"])
                self.assertIn(words, " ".join(self.said))

    def test_kept_readings_are_judged_by_the_limits_of_the_run_that_uses_them(self):
        self.assertEqual(self.under(4, steady(SLOW))[0], 2)
        self.request["limits"]["output_tokens_per_item"] = 4096
        used, why = self.under(4, self.failing(SLOW, lambda _number: True)[0])  # nothing is measured again, or it would fail
        self.assertEqual((used, why["measurement"]["kept"], at_once.notice(why)), (4, True, None))
        self.request["limits"].update(output_tokens_per_item=REPLY, request_timeout_seconds=900)
        used, why = self.under(4, self.failing(SLOW, lambda _number: True)[0])
        self.assertEqual((used, why["measurement"]["kept"]), (1, True))

    def test_a_measurement_that_fails_once_is_made_once_more(self):
        burst, asked = self.failing(SMALL_AND_FAST, lambda number: number == 1)
        used, why = self.under(16, burst)
        self.assertEqual((used, why["because"]), (16, at_once.MEASURED))
        self.assertTrue(why["measurement"]["words"].endswith(". The speed measurement failed once and was repeated"))
        self.assertIn("is made once more", " ".join(self.said))
        self.assertNotIn(at_once.AGAIN, why["measurement"])
        self.assertEqual(len(asked), 1 + 4 * len(at_once.needed(at_once.counts_to_try(16))))

    def test_one_that_fails_twice_leaves_it_to_the_rounds_that_completed(self):
        burst_a_round = len(at_once.needed(at_once.counts_to_try(4)))  # 1, 2, 3, 4
        # The first breaks off in its second round: one is whole. The second breaks off before it has any.
        burst, asked = self.failing(SLOW, lambda number: number in (2 * burst_a_round + 2, 2 * burst_a_round + 3))
        used, why = self.under(4, burst)
        self.assertEqual((used, why["because"], len(asked)), (2, at_once.MEASURED, 2 * burst_a_round + 3))
        self.assertTrue(why["measurement"]["words"].startswith("The speed measurement failed twice; using 2 from the rounds that completed. 2 at once, limited by the time one reply may take"), why)
        self.assertIn("did not answer every request", why["measurement"]["not_measured"])
        self.assertEqual([len(one["readings"]) for one in why["measurement"]["tried"]], [1] * burst_a_round)

    def test_the_later_of_two_readings_counts(self):
        tables = [SMALL_AND_FAST, {1: 90, 2: 60, 4: 60, 8: 60, 16: 60}]
        asked, a_round = [], len(at_once.needed(at_once.counts_to_try(16)))

        def burst(_base, _sampler, count, *_):
            asked.append(count)
            if len(asked) in (2 * a_round + 1, 4 * a_round + 2):  # each has one whole round
                raise OSError("the server went away")
            return steady(tables[len(asked) > 2 * a_round + 1])(None, None, count)
        self.assertEqual(self.under(16, burst)[0], 1)

    def test_one_that_fails_twice_without_a_whole_round_leaves_one_and_says_that_the_time_is_not_known(self):
        used, why = self.under(16, self.failing(SMALL_AND_FAST, lambda _number: True)[0])
        self.assertEqual((used, why["because"], why["asked"]), (1, at_once.NO_READING, 16))
        self.assertEqual(why["measurement"]["words"], "The speed measurement failed twice with no complete round; using 1. How long one reply takes here is not known")
        self.assertIn(why["measurement"]["words"], " ".join(self.said))

    def test_nothing_is_repeated_after_a_stop_a_refusal_for_memory_a_busy_machine_or_when_the_time_is_over(self):
        def tried(burst=None, **patched):
            calls, plain = [], at_once.measured

            def counted(*given, **named):
                calls.append(1)
                return plain(*given, **named)
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(at_once, "measured", counted))
                found = self.under(16, burst or steady(SMALL_AND_FAST), gate=patched.get("gate"))
            return found[0], len(calls)

        def no_room(*_):
            raise lane.NoRoom("16 questions at once need more")
        self.assertEqual(tried(gate=no_room), (1, 1))
        for problem in ("memory pressure is elevated or unknown (level 2)", "another local model server or benchmark is running"):
            with mock.patch.object(at_once, "GRACE_SECONDS", 0):
                self.said = []
                with mock.patch.object(at_once, "busy", return_value=problem):
                    calls = []
                    plain = at_once.measured
                    with mock.patch.object(at_once, "measured", lambda *given, **named: calls.append(1) or plain(*given, **named)):
                        used, _ = index.fastest_under("metal", 16, BY_MEMORY, self.request, {}, self.work / "cache", self.said.append, [], gate=None)
                self.assertEqual((used, len(calls)), (1, 1))

        def slow(*_):
            time.sleep(0.05)
            raise OSError("the server went away")
        with mock.patch.dict(at_once.SETTINGS, {"seconds": 0.02}):
            self.assertEqual(tried(slow), (1, 1))

        def stopped(*_):
            lane._Stop.heard += 1
            raise OSError("the server went away")
        with mock.patch.object(lane._Stop, "heard", 0), self.assertRaisesRegex(lane.HarnessError, "^interrupted"):
            tried(stopped)

    def test_a_backend_that_is_not_measured_keeps_what_memory_holds_and_says_that_time_was_not_checked(self):
        used, why = self.under(16, self.failing(SMALL_AND_FAST, lambda _number: True)[0], kind="cuda")
        self.assertEqual((used, why["used"], why["because"], why["measurement"]), (16, 16, "memory_estimate", {"not_measured": at_once.NOT_ON_THIS_BACKEND}))
        self.assertEqual((at_once.notice(why), self.said), (at_once.NOT_ON_THIS_BACKEND, ["   " + at_once.NOT_ON_THIS_BACKEND]))

    def test_plan_judges_a_named_number_only_where_it_has_a_speed(self):
        self.assertIsNone(at_once.time_warning(self.request, 4, {}, self.work / "cache"))
        self.under(4, steady(SLOW))
        told = {count: at_once.time_warning(self.request, count, {}, self.work / "cache") for count in (1, 2, 3, 4, 9)}
        self.assertEqual([count for count, words in told.items() if words], [3, 4, 9])
        self.assertIn("3 at once may be too many for the time one reply may take. By an estimate", told[3])
        self.assertIn("takes about 1,986 s, and a request may take 3,600 s. Long replies may be cut off or asked again", told[4])
        self.assertIn("takes at least 1,986 s", told[9])

    def test_plans_two_warnings_and_its_silence(self):
        def lines(slots, fits, late=None, kind="metal", request=True, said="Memory: 4 at once fit now."):
            with mock.patch.object(index, "plan_memory_lines", return_value=([said], fits)), mock.patch.object(index, "kept_request", return_value=self.request if request else None), \
                    mock.patch.object(at_once, "time_warning", return_value=late):
                return index.named_number_lines(slots, {}, {}, {}, {}, kind, Path(), {})
        self.assertEqual((lines(4, 4), lines(4, None), lines(4, 2, kind="cuda"), lines(4, None, "WARNING: late", request=False)), ([], [], [], []))
        self.assertEqual(lines(8, 4, "WARNING: late"), ["WARNING: 8 at once does not fit in memory now, by the estimate that Runner goes by: 4 would. The run starts all the same, and stops if memory becomes critical.", "WARNING: late."])
        self.assertIn("not even one at a time fits", lines(1, 1, said=index.NOT_EVEN_ONE + ": x")[0])


class AskedAgainTests(harness_tests.RunTests):
    """A real run of the lane with the stand-in server and harness."""
    # Only the set-up is wanted, not the other tests again.
    locals().update({name: None for name in dir(harness_tests.RunTests) if name.startswith("test_")})

    # The line that llama-server writes when a client hangs up. It writes no "eval time" for such a reply, so counting those does not find it.
    HANGS_UP = '    def log_start(self, body, slot=0, task=0):\n        print("0.24.586.320 W srv          stop: cancel task, id_task = 990", flush=True)\n'

    def said(self, folder, hung_up):
        """What the report says about its attempt and its items, without clocks, machine readings and digests."""
        work = self.work / folder
        work.mkdir()
        request = harness_tests.make_request(work)
        if hung_up:
            binary = Path(request["server"]["binary"])
            text = binary.read_text()
            self.assertEqual(text.count("    def log_start(self, body, slot=0, task=0):\n"), 1)
            binary.write_text(text.replace("    def log_start(self, body, slot=0, task=0):\n", self.HANGS_UP))
            request["server"]["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        self.out = work / "out"
        report = self.run_lane(request)
        self.assertEqual("cancel task" in (self.out / "private/server.log").read_text(), hung_up)
        attempt, = report["attempts"]
        return (report["state"], {key: value for key, value in attempt.items() if key not in ("started_unix", "wall_seconds", "machine_before", "machine_after", "machine_peak", "server")},
                [{key: value for key, value in item.items() if key != "seconds"} for item in report["items"]])

    def test_a_report_says_that_requests_were_given_up_while_the_server_wrote(self):
        clean, again = self.said("clean", False), self.said("again", True)
        self.assertEqual((clean[0], again[0]), ("complete", "complete"))
        self.assertNotEqual(clean, again, "the server's log has requests that were cancelled, and the report reads like that of a run without any")


if __name__ == "__main__":
    unittest.main()
