"""What let an index run stand still for hours: more questions at once than can be answered within one request's time, and nothing that said so.

A harness gives up a request after REQUEST_SECONDS and asks it again from the first token. If each of many questions at once is written too slowly
to end within that time, the same questions are asked over and over. No model runs here, and the speeds are invented.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from infergrade import capability_index as index
from infergrade import capability_index_at_once as at_once
from infergrade import capability_index_job as index_job
from infergrade import public_harness as lane
from own_harness_cache import use_own_harness_cache
import test_capability_index as made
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

    def test_nothing_is_repeated_after_a_stop_a_refusal_for_memory_or_when_the_time_is_over(self):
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

    def test_a_busy_machine_is_tried_once_more_and_then_asked_one_at_a_time(self):
        for problem in ("memory pressure is elevated or unknown (level 2)", "another local model server or benchmark is running"):
            for looks, wanted, words in (([problem, None], 16, "16 at once was the fastest, also with one place idle. The speed measurement failed once and was repeated"),
                                         ([problem, problem], 1, "The speed measurement failed twice, because the machine was busy; using 1. How long one reply takes here is not known")):
                with self.subTest((problem, wanted)):
                    self.setUp()
                    said, seen = [], iter(looks)  # a third look would be an error
                    with mock.patch.object(lane, "leashed", lambda *_: contextlib.nullcontext()), mock.patch.object(lane, "_wait_ready"), mock.patch.object(lane, "_free_port", return_value=1), \
                            mock.patch.object(at_once, "burst", steady(SMALL_AND_FAST)), mock.patch.object(at_once, "busy", side_effect=lambda: next(seen)):
                        used, why = index.fastest_under("metal", 16, BY_MEMORY, self.request, {}, self.work / "cache", said.append, [], gate=None)
                    self.assertEqual((used, why["measurement"]["words"], list(seen)), (wanted, words, []))
                    self.assertIn(words, " ".join(said))
                    self.assertNotIn(at_once.AGAIN, why["measurement"])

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
    LINE = '        print("%s", flush=True)\n'
    CANCELLED = LINE % "0.54.586.320 W srv          stop: cancel task, id_task = 990"
    # Before it the request's start, by the server's clock as long ago as the stand-in's requests may take.
    HANGS_UP = LINE % "0.24.586.320 I slot launch_slot_: id  0 | task 990 | processing task, is_child = 0" + CANCELLED

    def said(self, folder, hung_up):
        """What the report says about its attempt and its items, without clocks, machine readings and digests."""
        work = self.work / folder
        work.mkdir()
        request = harness_tests.make_request(work)
        if hung_up:
            binary = Path(request["server"]["binary"])
            text = binary.read_text()
            self.assertEqual(text.count("    def log_start(self, body, slot=0, task=0):\n"), 1)
            binary.write_text(text.replace("    def log_start(self, body, slot=0, task=0):\n", "    def log_start(self, body, slot=0, task=0):\n" + hung_up))
            request["server"]["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        self.out = work / "out"
        report = self.run_lane(request)
        self.assertEqual("cancel task" in (self.out / "private/server.log").read_text(), bool(hung_up))
        attempt, = report["attempts"]
        return (report["state"], {key: value for key, value in attempt.items() if key not in ("started_unix", "wall_seconds", "machine_before", "machine_after", "machine_peak", "server")},
                [{key: value for key, value in item.items() if key != "seconds"} for item in report["items"]])

    def test_a_report_says_that_requests_were_given_up_while_the_server_wrote(self):
        clean, again = self.said("clean", None), self.said("again", self.HANGS_UP)
        self.assertEqual((clean[0], again[0]), ("complete", "complete"))
        self.assertNotEqual(clean, again, "the server's log has requests that were cancelled, and the report reads like that of a run without any")
        # Nothing else of the report is another one: no score, no count of questions, attempts or replies.
        self.assertEqual(again[1]["server_logged"].pop(lane.ASKED_AGAIN), 4)
        self.assertEqual(json.dumps(clean, sort_keys=True), json.dumps(again, sort_keys=True))

    def test_a_cancelled_request_alone_is_no_retry(self):
        self.assertEqual(self.said("clean", None), self.said("cancelled", self.CANCELLED))


class ServerLogTests(unittest.TestCase):
    """Lines in the form that llama-server b13368 and b13714 write, of made-up requests."""
    LIMIT = 3600
    LOADS = "0.01.298.254 I srv    load_model: loading model '/m.gguf'\n"
    EXIT = "%s I srv    operator(): operator(): cleaning up before exit...\n"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.log = Path(temporary.name) / "server.log"

    @staticmethod
    def starts(minute, task, slot=0):
        return "%d.00.000.000 I slot launch_slot_: id %2d | task %d | processing task, is_child = 0\n" % (minute, slot, task)

    @staticmethod
    def cancels(minute, task, second=0):
        return "%d.%02d.317.346 W srv          stop: cancel task, id_task = %d\n" % (minute, second, task)

    @staticmethod
    def writes(minute, task, slot=0):
        return "%d.30.182.137 I slot print_timing: id %2d | task %d | n_gen =    257, tg =  42.51 t/s, tg_3s =  42.52 t/s\n" % (minute, slot, task)

    def count(self, *lines, start=0):
        self.log.write_text("".join(lines))
        return lane.asked_again(self.log, self.LIMIT, start)

    def test_requests_given_up_at_the_limit_are_counted(self):
        self.assertEqual(self.count(self.LOADS, self.starts(2, 7), self.starts(62, 9, 1), self.cancels(62, 7), self.writes(62, 9, 1)), 1)  # the new one can start first
        self.assertEqual(self.count(self.LOADS, self.starts(2, 7), self.starts(2, 8, 1), self.cancels(62, 7), self.cancels(62, 8), self.starts(62, 9), self.starts(62, 10, 1),
                                    self.cancels(122, 9), self.starts(122, 11), self.writes(122, 11)), 3)

    def test_a_run_that_is_stopped_or_killed_has_none(self):
        """The no-retry control. As in saved logs of runs that were stopped: every open request is cancelled within a moment, and the server ends."""
        open_ones = [self.LOADS, self.starts(20, 7), self.starts(35, 8, 1), self.starts(59, 9, 2), self.writes(59, 9, 2)]
        stop = [self.cancels(61, 7), self.cancels(61, 8), self.cancels(61, 9)]
        self.assertEqual(self.count(*open_ones, *stop, self.EXIT % "61.00.320.499"), 0)
        # Killed and continued in the same log: the server's clock and its tasks begin again.
        self.assertEqual(self.count(*open_ones, *stop, self.EXIT % "61.00.320.499", self.LOADS, self.starts(1, 7), self.writes(2, 7), self.cancels(3, 9), self.writes(4, 7)), 0)
        self.assertEqual(self.count(*open_ones, self.LOADS, self.cancels(119, 8), self.starts(119, 12), self.writes(119, 12)), 0)
        # Also where a request happens to be as old as the limit at the stop: nothing is asked after it.
        self.assertEqual(self.count(self.LOADS, self.starts(1, 7), self.cancels(61, 7), self.EXIT % "61.00.320.499", self.LOADS, self.starts(1, 1), self.writes(1, 1)), 0)

    def test_a_stop_with_a_request_near_its_limit_and_lines_after_the_cancels_has_none(self):
        """At a stop the server can write of a cancelled task once more before it ends. The first request is 3,560 s old, and the second 1,220 s."""
        two = [self.LOADS, "1.00.000.000" + self.starts(1, 7)[12:], self.starts(40, 8, 1)]
        self.assertTrue(two[1].startswith("1.00.000.000 I slot launch_slot_"))
        cancels, leaves = [self.cancels(60, 7, 20), self.cancels(60, 8, 20)], self.EXIT % "60.20.320.499"
        writes = "60.20.318.137 I slot print_timing: id  1 | task 8 | n_gen =    257, tg =  42.51 t/s, tg_3s =  42.52 t/s\n"
        releases = "60.20.318.137 I slot      release: id  1 | task 8 | stop processing: n_tokens = 26, truncated = 0\n"
        again = self.LOADS + self.starts(1, 7) + self.writes(1, 7)  # the run goes on in the same log
        for lines in ([*cancels, writes], [*cancels, releases], [cancels[0], writes, cancels[1]]):
            with self.subTest(lines):
                self.assertEqual((self.count(*two, *lines, leaves), self.count(*two, *lines, leaves, again)), (0, 0))
        # Beside it the real thing: a new request takes the place of the first.
        self.assertEqual(self.count(*two, cancels[0], writes, self.starts(61, 9), self.writes(61, 9)), 1)
        # A question that was launched in the last second before the stop is cancelled with the others, and stands for no retry.
        fresh = "60.19.900.000" + self.starts(60, 9, 2)[13:]
        self.assertEqual([self.count(*two, fresh, *order, leaves) for order in ([*cancels, self.cancels(60, 9, 20)], [self.cancels(60, 9, 20), *cancels])], [0, 0])
        self.assertEqual(self.count(*two, fresh, cancels[0], writes, self.cancels(70, 9)), 1)  # that one went on

    def test_one_launch_stands_for_one_request(self):
        self.assertEqual(self.count(self.LOADS, self.starts(2, 7), self.starts(2, 8, 1), self.cancels(62, 7), self.cancels(62, 8), self.starts(62, 9), self.writes(62, 9)), 1)

    def test_a_cancel_line_alone_proves_nothing(self):
        self.assertEqual(self.count(self.LOADS, self.cancels(62, 7), self.starts(62, 8), self.writes(62, 8)), 0)  # it never got a place
        self.assertEqual(self.count(self.LOADS, self.starts(2, 7), self.cancels(30, 7), self.starts(30, 8), self.writes(30, 8)), 0)  # long before the limit
        self.assertEqual(self.count(), 0)

    def test_each_attempt_has_its_own_part(self):
        first = self.LOADS + self.starts(2, 7) + self.cancels(62, 7) + self.starts(62, 8) + self.writes(62, 8)
        self.assertEqual(self.count(first, self.LOADS, self.starts(1, 7), start=len(first)), 0)


class ReplySpeedTests(unittest.TestCase):
    def test_a_run_keeps_its_replies_real_speed_beside_the_measured_one(self):
        def reply(milliseconds, tokens):
            return "3.52.145.429 I slot print_timing: id  0 | task 0 |        eval time = %10.2f ms / %5d tokens (   12.58 ms per token,    79.48 tokens per second)\n" % (milliseconds, tokens)
        prompt = "3.52.145.414 I slot print_timing: id  0 | task 0 | prompt eval time =  999999.69 ms /  9639 tokens (    1.45 ms per token,   687.33 tokens per second)\n"
        with tempfile.TemporaryDirectory() as folder:
            output, said = Path(folder), []
            log = output / "runs/gpqa_diamond/private/server.log"
            log.parent.mkdir(parents=True)
            log.write_text(prompt + reply(900000, 18000) + reply(100000, 2000) + reply(1000000, 19000) + reply(90000, 1999))
            (log.parent.parent / "run.json").write_text(json.dumps({"identity": {"concurrency": 2}}))
            row = {"at_once_chosen": {"used": 2, "measurement": {"tried": [{"at_once": 1, "tokens_per_second": 24.0}, {"at_once": 2, "tokens_per_second": 60.0}]}}}
            index.note_reply_speeds(output, "gpqa_diamond", row, said.append)
            wanted = {"log": "runs/gpqa_diamond/private/server.log", "replies": 4, "longest_reply_seconds": 1000.0, "most_tokens_in_a_reply": 19000, "slowest_long_reply_tokens_per_second": 19.0, "at_once": 2}
            self.assertEqual(lane._load(output / index.REPLY_SPEEDS), {"gpqa_diamond": [{**wanted, "measured_tokens_per_second_for_one_reply": 30.0}]})
            self.assertEqual(said, ["   replies: the longest took 1,000 s, the most tokens in one 19,000, the slowest of those from 2,000 tokens on 19.0 tokens a second. 2 at once, where the measurement gave 30.0 for one reply"])
            index.note_reply_speeds(output, "gpqa_diamond", {}, said.append)  # nothing measured: the figure is not there
            self.assertEqual(lane._load(output / index.REPLY_SPEEDS), {"gpqa_diamond": [wanted]})
            log.write_text("")
            index.note_reply_speeds(output, "mmlu_pro", {}, said.append)
            self.assertEqual((len(said), list(lane._load(output / index.REPLY_SPEEDS))), (2, ["gpqa_diamond"]))


class WhatLeavesTheMachineTests(unittest.TestCase):
    """Runner's own filter for a report that is sent, on every sentence that these faults added."""

    def sent(self, report, users=("fast", "time", "one", "speed")):
        return index_job.without_local_folders(report, [Path("/Users/somebody/runs")], users)

    def rows(self, log=None, count=0, attempts=1):
        """The rows of a whole tier, each verified by itself. GPQA Diamond's attempts say what the lane makes of this server log, or this count."""
        tier, panels = next(iter(index.TIERS.items()))
        found = []
        with tempfile.TemporaryDirectory() as folder:
            if log is not None:
                (Path(folder) / "server.log").write_text(log)
                count = lane.asked_again(Path(folder) / "server.log", index.REQUEST_SECONDS)
            for component, panel in panels.items():
                report = made.report_of(component, panel)
                if component == "gpqa_diamond":
                    last, = report["attempts"]
                    last["server_logged"] = {"generations": 50, **({lane.ASKED_AGAIN: count} if count else {})}
                    report["attempts"] = [{"outcome": "interrupted", "wall_seconds": 0.0, "server_logged": {"generations": 20}}] * (attempts - 1) + [last]
                for number, attempt in enumerate(report["attempts"]):
                    attempt["started_unix"] = 1766000000 + number
                made.left_by_the_lane(Path(folder) / component, report)
                found.append(index.component_result(component, panel, Path(folder) / component, {"outcome": "finished", "regrade": "matches", "problem": None}, tier=tier))
        return found

    def test_a_confirmed_retry_is_a_note_a_remark_and_a_reason_against_verified_and_changes_no_number(self):
        clean = self.rows()
        self.assertTrue(all(row["verified"] and row["score"] is not None for row in clean))
        before = index.index_of(clean)
        self.assertEqual((before["verified"], before["not_verified"]), (True, []))
        said = {1: "1 request reached the request time limit and was asked again", 3: "3 requests reached the request time limit and were asked again"}
        why = {"reason": "request_timeout_retry", "words": "a question was asked again after its request reached the time limit"}
        for count, words in said.items():
            rows = self.rows(count=count)
            now, row = index.index_of(rows), next(one for one in rows if one["component"] == "gpqa_diamond")
            self.assertEqual((row["verified"], row["not_verified"], row["counted"]), (False, [why], True))
            self.assertEqual((now["verified"], now["not_verified"]), (False, [{"component": "gpqa_diamond", "name": "GPQA Diamond", **why}]))
            sent = {"index": now, "components": rows}
            self.assertEqual(self.sent(json.loads(json.dumps(sent))), json.loads(json.dumps(sent)))
            # Without the note, the remark and the reason everything is as it was: scores, intervals, counts, attempts.
            self.assertEqual(row["harness_notes"].pop(index.ASKED_AGAIN), count)
            row["remarks"].remove(words)
            row.update(verified=True, not_verified=[])
            self.assertEqual(json.dumps(rows, sort_keys=True), json.dumps(clean, sort_keys=True))
            changed = {name for name in now if json.dumps(now[name], sort_keys=True) != json.dumps(before[name], sort_keys=True)}
            self.assertLessEqual({"verified", "not_verified"}, changed)
            self.assertLessEqual(changed, {"verified", "not_verified", "read_before", "first_things"})

    def test_cancelled_requests_without_a_retry_and_a_continued_run_stay_verified(self):
        lines = ServerLogTests
        stopped = lines.LOADS + lines.starts(20, 7) + lines.starts(59, 8, 1) + lines.writes(59, 8, 1) + lines.cancels(60, 7) + lines.cancels(60, 8) + lines.EXIT % "60.01.320.499"
        continued = stopped + lines.LOADS + lines.starts(1, 7) + lines.writes(1, 7) + lines.starts(5, 9) + lines.writes(5, 9)
        self.assertEqual(json.dumps(self.rows(log=stopped)), json.dumps(self.rows()))
        rows = self.rows(log=continued, attempts=2)
        self.assertEqual((index.index_of(rows)["verified"], [row["verified"] for row in rows]), (True, [True] * len(rows)))
        self.assertTrue(all(index.ASKED_AGAIN not in row["harness_notes"] for row in rows))
        late = lines.LOADS + lines.starts(2, 7) + lines.cancels(62, 7) + lines.starts(62, 8) + lines.writes(62, 8)
        self.assertFalse(index.index_of(self.rows(log=late))["verified"])  # and the real thing, by the same way

    def test_every_new_sentence_passes_the_filter_as_it_is_and_holds_only_fixed_words_and_numbers(self):
        request = {"limits": {"output_tokens_per_item": REPLY, "request_timeout_seconds": index.REQUEST_SECONDS}}
        said = [at_once.choice_in_time({count: [speed] for count, speed in table.items()}, sorted({1, max(table)}), request)[3] for table in (
            {1: 24, 3: 50, 4: 66}, {1: 5, 3: 6, 4: 7}, {1: 12, 3: 13, 4: 14})]
        failed = [{"not_measured": "/Users/somebody/x broke off", at_once.AGAIN: True}, {"not_measured": "machine studio.local is busy"}]
        fallbacks = []
        for given in (failed, failed[1:], [{**failed[0], "tried": at_once.shown({1: [24.0], 2: [40.0]}), "seconds": 1.0}, failed[1]]):
            with mock.patch.object(at_once, "measured", side_effect=[dict(one) for one in given]):
                fallbacks.append(at_once.best_known(request, 2, {}, Path(), lambda _line: None))
        for words in [*said, *(found["words"] for found in fallbacks)]:
            self.assertNotRegex(words, r"[/\\@]|somebody|studio")
            report = {"components": [{"at_once_chosen": {"used": 1, "because": at_once.NO_READING, "measurement": {"words": words, "not_measured": at_once.NOT_ON_THIS_BACKEND}}}]}
            self.assertEqual(self.sent(report), report, words)
        for found in fallbacks:  # what an error said stays here
            report = self.sent({"components": [{"at_once_chosen": at_once.settled_by({"asked": 2}, found)}]})
            self.assertEqual(report["components"][0]["at_once_chosen"]["measurement"]["not_measured"], index_job.MEASUREMENT_FAILED)
            self.assertNotIn("somebody", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
