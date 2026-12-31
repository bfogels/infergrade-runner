"""What let an index run stand still for hours: more questions at once than can be answered within one request's time, and nothing that said so.

A harness gives up a request after REQUEST_SECONDS and asks it again from the first token. If each of many questions at once is written too slowly
to end within that time, the same questions are asked over and over. No model runs here, and the speeds are invented.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import signal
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


class BusyMachineTests(HowManyAtOnceTests):
    """The one more look at a busy machine: one deadline for both looks and any measurement, and no server beside other work."""
    locals().update({name: None for name in dir(HowManyAtOnceTests) if name.startswith("test_")})
    PROBLEM = "memory pressure is elevated or unknown (level 2)"

    def measure(self, busy_at, seconds=300.0, look_takes=0.0, looked=lambda _count: None, slept=lambda: None, gate=None, lock_takes=0.0):
        """What the index makes of a machine that is busy where `busy_at(seconds since the beginning, looks so far)` is true. The clock is made up. Notes each start
        of a server with its moment, and the deadline that its loading has."""
        clock, self.looks, self.starts, self.said, self.deadlines = [0.0], 0, [], [], []

        def sleep(length):
            clock[0] += length
            slept()

        def look(_sample, _competing):
            self.looks += 1
            clock[0] += look_takes
            looked(self.looks)
            return self.PROBLEM if busy_at(clock[0], self.looks) else None

        @contextlib.contextmanager
        def serving(*_, **__):
            self.starts.append(clock[0])
            yield None

        @contextlib.contextmanager
        def lock(*given, **named):
            clock[0] += lock_takes
            with plain_lock(*given, **named):
                yield
        plain_lock = at_once.file_lock
        # Only this module's clock: `time` itself stays as it is for the threads and locks of Python.
        made_up = mock.Mock(monotonic=lambda: clock[0], sleep=sleep, strftime=time.strftime, gmtime=time.gmtime)
        with mock.patch.object(at_once, "time", made_up), mock.patch.object(lane, "readiness_problem", look), mock.patch.object(at_once, "file_lock", lock), \
                mock.patch.object(lane, "machine_sample", return_value={}), mock.patch.object(lane, "competing_benchmark", return_value=False), mock.patch.object(lane, "serving", serving), \
                mock.patch.object(lane, "_wait_ready", lambda _url, _process, _stop, deadline, _tick: self.deadlines.append(deadline)), mock.patch.object(lane, "_free_port", return_value=1), \
                mock.patch.object(at_once, "burst", steady(SMALL_AND_FAST)), mock.patch.dict(at_once.SETTINGS, {"seconds": seconds}):
            try:
                return index.fastest_under("metal", 16, BY_MEMORY, self.request, {}, self.work / "cache", self.said.append, [], gate=gate)
            finally:
                self.ended = clock[0]

    def tries(self):
        return 1 + sum("is made once more" in line for line in self.said)

    def test_a_machine_that_stays_busy_is_waited_for_twice_and_nothing_is_started(self):
        used, why = self.measure(lambda _seconds, _looks: True)
        words = "The speed measurement failed twice, because the machine was busy; using 1. How long one reply takes here is not known"
        self.assertEqual((used, why["because"], why["measurement"]["words"], self.starts, self.ended, self.tries()), (1, at_once.NO_READING, words, [], 2 * at_once.GRACE_SECONDS, 2))
        self.assertIn(words, " ".join(self.said))
        self.assertNotIn(at_once.AGAIN, why["measurement"])

    def test_both_waits_have_one_deadline(self):
        self.measure(lambda _seconds, _looks: True, seconds=200)
        self.assertEqual((self.ended, self.starts, self.tries()), (200, [], 2))  # 120, and the 80 that are left
        self.measure(lambda _seconds, _looks: True, seconds=50)
        self.assertEqual((self.ended, self.starts, self.tries()), (50, [], 1))  # the first wait has used all of it

    def test_a_machine_that_becomes_ready_is_measured_with_what_is_left(self):
        used, why = self.measure(lambda seconds, _looks: seconds < 150)
        self.assertEqual((used, self.starts, self.deadlines, self.tries()), (16, [150], [300], 2))
        self.assertEqual(why["measurement"]["words"], "16 at once was the fastest, also with one place idle. The speed measurement failed once and was repeated")

    def test_no_server_is_started_after_the_deadline(self):
        # A review's case: one second for the whole, and looks that take 0.8 s each. Busy at the first look and ready at the second, or ready at both.
        for busy_at in (lambda _seconds, looks: looks == 1, lambda _seconds, _looks: False):
            self.setUp()
            used, _ = self.measure(busy_at, seconds=1.0, look_takes=0.8)
            self.assertEqual((used, self.starts), (1, []))
        self.setUp()
        used, _ = self.measure(lambda *_: False, lock_takes=400)  # or something between the look and the start takes all of it
        self.assertEqual((used, self.starts, self.tries()), (1, [], 1))

    def test_it_is_looked_at_again_right_before_a_server_is_started(self):
        used, _ = self.measure(lambda _seconds, looks: looks == 2)  # ready at first, busy when the server is due, and ready for the second try
        self.assertEqual((used, len(self.starts), self.looks, self.tries()), (16, 1, 4, 2))
        self.setUp()
        used, why = self.measure(lambda _seconds, looks: looks % 2 == 0)  # busy each time that one is due
        self.assertEqual((used, self.starts, self.looks), (1, [], 4))
        self.assertIn("because the machine was busy", why["measurement"]["words"])

    def test_a_stop_in_any_wait_or_look_starts_nothing_and_is_not_tried_again(self):
        def stop():
            os.kill(os.getpid(), signal.SIGTERM)
        # In the first wait, and in the second, which begins after 120 s.
        for wanted, tries in ((5, 1), (65, 2)):
            waits = []
            with self.subTest(wanted), lane._Stop():
                with self.assertRaisesRegex(lane.HarnessError, "^interrupted"):
                    self.measure(lambda _seconds, _looks: True, slept=lambda: (waits.append(1), len(waits) == wanted and stop()))  # noqa: B023 - called here and now
                self.assertEqual((self.starts, len(waits), self.tries()), ([], wanted, tries))
        # During a look at a machine that is ready: the first one, and the one right before the server's start. Inside another stop, as a later reply limit has it, and outside one.
        for number in (1, 2):
            for outer in (lane._Stop, contextlib.nullcontext):
                with self.subTest((number, outer)), outer():
                    with self.assertRaisesRegex(lane.HarnessError, "^interrupted"):
                        self.measure(lambda *_: False, looked=lambda count: count == number and stop())  # noqa: B023
                    self.assertEqual((self.starts, self.tries()), ([], 1))

    def test_a_refused_admission_and_a_lock_that_is_held_are_not_tried_again(self):
        def no_room(*_):
            raise lane.NoRoom("16 questions at once need more")
        self.assertEqual((self.measure(lambda *_: False, gate=no_room)[0], self.starts, self.tries()), (1, [], 1))
        with lane.file_lock(self.work / "cache/benchmark.lock"):
            used, why = self.measure(lambda *_: False)
        self.assertEqual((used, why["measurement"]["not_measured"], self.starts, self.tries()), (1, "Another public benchmark run is active.", [], 1))


class LastLookTests(HowManyAtOnceTests):
    """A review's cases: the real memory gate takes seconds, and what happens in them has to count. Real are `Gate.ask`, `mac_slots`, `mac_memory`, `busy` and
    `lane.serving`. Made up are the clock, the machine's readings and the start of the process, which is only counted."""
    locals().update({name: None for name in dir(HowManyAtOnceTests) if name.startswith("test_")})
    TAKES = {"cache_mib_per_token": 0.03, "other_mib": 3000.0, "working_set_mib": 90000.0, "processor_mib": 300.0, "settled_mib": 60000.0}

    def measure(self, happens=lambda _now: None, busy_from=None, busy_until=math.inf, lock_takes=0.0, free=60000.0, unattended=False, parts_take=None):
        clock, self.launches, self.said, self.memory_looks = [0.0], [], [], []

        def sleep(length):
            clock[0] += length
            happens(clock[0])

        def sample():
            return {"system": "Darwin", "pressure_level": 2 if busy_from is not None and busy_from <= clock[0] < busy_until else 1}

        def memory():
            self.memory_looks.append(clock[0])
            happens(clock[0])
            return {"free": free, "others": 1000.0}

        @contextlib.contextmanager
        def leashed(*_):
            self.launches.append(clock[0])
            yield mock.Mock()

        @contextlib.contextmanager
        def lock(*_, **__):
            clock[0] += lock_takes
            yield
        made_up = mock.Mock(monotonic=lambda: clock[0], sleep=sleep, time=time.time, strftime=time.strftime, gmtime=time.gmtime)
        gate = index.Gate("metal", None, [dict(self.TAKES)], unattended, False, self.said.append, lambda _context: 0)
        with contextlib.ExitStack() as stack:
            for target, name, value in ((at_once, "time", made_up), (lane, "time", made_up), (index.escalate, "time", made_up), (index.escalate, "mac_look", memory), (lane, "machine_sample", sample),
                                        (lane, "competing_benchmark", lambda *_: False), (at_once, "file_lock", lock), (lane, "leashed", leashed), (lane, "_wait_ready", lambda *_: None),
                                        (lane, "_free_port", lambda: 1), (at_once, "burst", steady(SMALL_AND_FAST))):
                stack.enter_context(mock.patch.object(target, name, value))
            if parts_take:
                self.request["model"][lane.split_model.FIELD] = {"parts": []}
                stack.enter_context(mock.patch.object(at_once, "key_of", return_value={}))
                stack.enter_context(mock.patch.object(lane, "check_parts", lambda *_: sleep(parts_take)))
                stack.enter_context(mock.patch.object(lane, "server_command", return_value=[]))
            stack.enter_context(lane.every_start_needs_an_answer())
            return index.fastest_under("metal", 16, BY_MEMORY, self.request, {}, self.work / "cache", self.said.append, [], gate=lambda places, context: gate.ask(places, context, trial=True))

    def tries(self):
        return 1 + sum("is made once more" in line for line in self.said)

    @staticmethod
    def stops_at(moment):
        sent = []
        return lambda now: now >= moment and not sent and (sent.append(1), os.kill(os.getpid(), signal.SIGTERM))

    def test_control_a_ready_machine_starts_one_server(self):
        self.assertEqual(self.measure()[0], 16)
        self.assertEqual((self.launches, self.memory_looks, self.tries()), ([4.0], [2.0, 3.0, 4.0], 1))  # macOS settles for 2 s, then three looks

    def test_control_a_refused_admission_starts_none(self):
        self.assertEqual(self.measure(free=1000.0, unattended=True)[0], 1)
        self.assertEqual((self.launches, self.tries()), ([], 1))
        self.assertTrue(self.memory_looks)

    def test_a_stop_during_the_look_at_the_memory_starts_none(self):
        for moment in (2, 3, 4):
            for outer in (lane._Stop, contextlib.nullcontext):
                with self.subTest((moment, outer)), outer():
                    self.setUp()
                    with self.assertRaisesRegex(lane.HarnessError, "^interrupted"):
                        self.measure(self.stops_at(moment))
                    self.assertEqual((self.launches, self.tries(), self.memory_looks[0]), ([], 1, 2.0))

    def test_a_look_at_the_memory_that_ends_after_the_deadline_starts_none(self):
        for entered in (296, 297, 298):
            with self.subTest(entered):
                self.setUp()
                self.assertEqual(self.measure(lock_takes=entered)[0], 1)
                self.assertEqual((self.launches, self.tries(), self.memory_looks[0]), ([], 1, entered + 2.0))
        self.setUp()
        self.measure(lock_takes=295)
        self.assertEqual(self.launches, [299.0])

    def test_a_machine_that_becomes_busy_during_the_look_at_the_memory_starts_none(self):
        used, why = self.measure(busy_from=2)
        self.assertEqual((used, self.launches, self.tries()), (1, [], 2))
        self.assertIn("because the machine was busy", why["measurement"]["words"])
        # Ready again a little later: the one repeat has all of its own looks, and starts one server.
        self.setUp()
        self.assertEqual(self.measure(busy_from=2, busy_until=20)[0], 16)
        self.assertEqual((len(self.launches), self.launches[0] >= 20 + 4, self.tries()), (1, True, 2))
        # Busy again during the repeat's own look at the memory.
        self.setUp()
        with mock.patch.object(at_once, "busy", side_effect=[None, None, self.BUSY, None, None, self.BUSY]) as looks:
            self.assertEqual((self.measure()[0], self.launches, looks.call_count, self.tries()), (1, [], 6, 2))
    BUSY = "another local model server or benchmark is running"

    def test_the_same_after_the_parts_of_a_split_file_and_a_memory_reading_made_again(self):
        # Where nobody watches the memory answer is good for 5 s. The parts take 10, so it is read again: 4 s for the first, 10, and 4 more.
        self.assertEqual(self.measure(parts_take=10, unattended=True)[0], 16)
        self.assertEqual((self.launches, self.memory_looks), ([18.0], [2.0, 3.0, 4.0, 16.0, 17.0, 18.0]))
        for moment in (14, 16, 18):
            with self.subTest(moment):
                self.setUp()
                with self.assertRaisesRegex(lane.HarnessError, "^interrupted"):
                    self.measure(self.stops_at(moment), parts_take=10, unattended=True)
                self.assertEqual((self.launches, self.tries()), ([], 1))
        self.setUp()
        self.measure(parts_take=10, unattended=True, lock_takes=283)
        self.assertEqual((self.launches, self.tries()), ([], 1))
        self.setUp()
        self.measure(parts_take=10, unattended=True, busy_from=16)
        self.assertEqual(self.launches, [])

    def test_a_server_for_each_number_has_the_last_look_too(self):
        settings = {**at_once.SETTINGS, "servers": at_once.ONE_EACH}
        with mock.patch.object(at_once, "SETTINGS", settings), self.assertRaisesRegex(lane.HarnessError, "^interrupted"):
            self.measure(self.stops_at(6))  # in the look at the memory before the second one
        self.assertEqual(self.launches, [4.0])


class AskedAgainTests(harness_tests.RunTests):
    """A real run of the lane with the stand-in server and harness."""
    # Only the set-up is wanted, not the other tests again.
    locals().update({name: None for name in dir(harness_tests.RunTests) if name.startswith("test_")})

    # The line that llama-server writes when a client hangs up. It writes no "eval time" for such a reply, so counting those does not find it.
    # Each of the stand-in's requests brings another one with it, which has a number of its own as in a real log.
    LINE = '        print("%s" %% (%d + len(self.HUNG)), flush=True)\n'
    CANCELLED = LINE % ("0.54.586.320 W srv          stop: cancel task, id_task = %d", 1000)
    # Before it the request's start, by the server's clock as long ago as the stand-in's requests may take. After it the same prompt again, token for token.
    HANGS_UP = (LINE % ("0.24.586.320 I slot launch_slot_: id  0 | task %d | processing task, is_child = 0", 1000)
                + LINE % ("0.24.590.320 I slot   operator(): id  0 | task %d | new prompt, n_ctx_slot = 4096, n_keep = 0, task.n_tokens = 648", 1000) + CANCELLED
                + '        print("0.55.086.320 I slot       select: id  0 | task -1 |  - checking sim = 1.000 (648/648) > 0.100", flush=True)\n'
                + LINE % ("0.55.086.420 I slot launch_slot_: id  0 | task %d | processing task, is_child = 0", 2000))

    def said(self, folder, hung_up):
        """What the report says about its attempt and its items, without clocks, machine readings and digests."""
        work = self.work / folder
        work.mkdir()
        request = harness_tests.make_request(work)
        if hung_up:
            binary = Path(request["server"]["binary"])
            text = binary.read_text()
            self.assertEqual(text.count("    def log_start(self, body, slot=0, task=0):\n"), 1)
            binary.write_text(text.replace("    def log_start(self, body, slot=0, task=0):\n", "    HUNG = []\n\n    def log_start(self, body, slot=0, task=0):\n        self.HUNG.append(1)\n" + hung_up))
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
        self.assertEqual([again[1]["server_logged"].pop(word) for word in (lane.NEAR_LIMIT, lane.ASKED_AGAIN)], [4, 4])
        self.assertEqual(json.dumps(clean, sort_keys=True), json.dumps(again, sort_keys=True))

    def test_a_cancelled_request_alone_is_no_retry(self):
        self.assertEqual(self.said("clean", None), self.said("cancelled", self.CANCELLED))


def at(seconds, line):
    """A line as llama-server b13368 and b13714 begin it: minutes, seconds, thousandths and millionths since the server's start."""
    thousandths = round(seconds * 1000)
    return "%d.%02d.%03d.000 %s\n" % (thousandths // 60000, thousandths // 1000 % 60, thousandths % 1000, line)


LOADS = at(1, "I srv    load_model: loading model '/m.gguf'")


def asks(seconds, task, place, tokens, idle=()):
    """A request gets a place. `idle`: (place, tokens from its start that the new prompt shares) for each place that was free then."""
    return "".join([*(at(seconds, "I slot       select: id %2d | task -1 |  - checking sim = %.3f (%d/%d) > 0.100" % (one, same / tokens, same, tokens)) for one, same in idle),
                    at(seconds, "I slot launch_slot_: id %2d | task %d | processing task, is_child = 0" % (place, task)),
                    at(seconds + 0.001, "I slot   operator(): id %2d | task %d | new prompt, n_ctx_slot = 40960, n_keep = 0, task.n_tokens = %d" % (place, task, tokens))])


def cancels(seconds, *tasks):
    return "".join(at(seconds, "W srv          stop: cancel task, id_task = %d" % task) for task in tasks)


def writes(seconds, task, place=0):
    return at(seconds, "I slot print_timing: id %2d | task %d | n_gen =    257, tg =  42.51 t/s, tg_3s =  42.52 t/s" % (place, task))


def ends(seconds):
    return at(seconds, "I srv    operator(): operator(): cleaning up before exit...")


class ServerLogTests(unittest.TestCase):
    """Made-up requests in the lines of a real server. The limit is an hour, the first request starts at 100 s and is given up at 3,700 s."""
    LIMIT = 3600
    FIRST = LOADS + asks(100, 7, 0, 640)  # place 0
    OTHERS = asks(2000, 8, 1, 555) + asks(2500, 9, 2, 700)  # two more, far from their limits

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.log = Path(temporary.name) / "server.log"

    def count(self, *lines, start=0):
        """(cancelled near the limit, the same prompt asked again after that)"""
        self.log.write_text("".join(lines))
        return lane.cancelled_near_the_limit(self.log, self.LIMIT, start)

    def test_a_retry_is_told_by_its_whole_prompt(self):
        self.assertEqual(self.count(self.FIRST, self.OTHERS, cancels(3700, 7), asks(3700.6, 10, 0, 640, idle=[(0, 640)])), (1, 1))
        # In another place, with a second free one beside it.
        self.assertEqual(self.count(self.FIRST, asks(150, 5, 3, 641), at(200, "I slot      release: id  3 | task 5 | stop processing: n_tokens = 26, truncated = 0"), cancels(3700, 7),
                                    asks(3700.6, 10, 3, 640, idle=[(0, 640), (3, 112)])), (1, 1))
        # Given up again, and asked a third time.
        self.assertEqual(self.count(self.FIRST, cancels(3700, 7), asks(3701, 10, 0, 640, idle=[(0, 640)]), cancels(7301, 10), asks(7302, 11, 0, 640, idle=[(0, 640)])), (2, 2))

    def test_another_question_is_no_retry_however_much_it_is_alike(self):
        """As long a prompt, all but its last token the same, a prompt that goes on from the whole of the first, one that is only its beginning, and in the same moment."""
        for tokens, same in ((701, 112), (640, 112), (640, 639), (900, 640), (300, 300)):
            for before, launched in ((asks(3699.5, 10, 2, tokens), cancels(3700, 7)), (cancels(3700, 7), asks(3700.5, 10, 2, tokens, idle=[(0, same)]))):
                with self.subTest((tokens, same, before[:9])):
                    lines = [self.FIRST, asks(2000, 8, 1, 555), before, launched]
                    self.assertEqual(self.count(*lines, writes(3800, 10, 2)), (1, 0))  # the run goes on: nobody knows
                    # The run is stopped just after it, and continued in the same log.
                    self.assertEqual(self.count(*lines, cancels(3702, 8, 10), ends(3702.1)), (0, 0))
                    self.assertEqual(self.count(*lines, cancels(3702, 8, 10), ends(3702.1), LOADS, asks(2, 1, 0, 640), asks(2, 2, 1, tokens), writes(500, 1)), (0, 0))

    def test_a_retry_among_unrelated_questions_is_counted_once(self):
        """The opposite control: the same lines, and the question that was given up comes back too."""
        for unrelated in (701, 640):
            for lines in ([asks(3699.5, 10, 2, unrelated), cancels(3700, 7)], [cancels(3700, 7), asks(3700.2, 10, 2, unrelated, idle=[(0, 112)])]):
                with self.subTest((unrelated, len(lines[0]))):
                    self.assertEqual(self.count(self.FIRST, asks(2000, 8, 1, 555), *lines, asks(3700.6, 11, 0, 640, idle=[(0, 640)]), writes(3800, 11), cancels(3900, 8, 10, 11), ends(3900.1)), (1, 1))

    def test_two_given_up_with_one_retry_and_one_unrelated_question_count_once(self):
        both = [self.FIRST, asks(100.5, 8, 1, 555), cancels(3700.5, 7, 8)]
        self.assertEqual(self.count(*both, asks(3701, 10, 0, 640, idle=[(0, 640), (1, 112)]), asks(3701, 11, 1, 702, idle=[(1, 112)]), writes(3800, 10)), (2, 1))
        self.assertEqual(self.count(*both, asks(3701, 10, 0, 640, idle=[(0, 640), (1, 112)]), asks(3701, 11, 1, 555, idle=[(1, 555)]), writes(3800, 10)), (2, 2))

    def test_what_the_server_did_not_compare_stays_unknown(self):
        early = asks(3699.4, 10, 3, 640)  # in the second before the cancellation the old place is still busy
        self.assertEqual(self.count(self.FIRST, self.OTHERS, early, cancels(3700, 7), writes(3800, 10, 3)), (1, 0))
        taken = asks(3700.1, 11, 0, 555, idle=[(0, 112)]) + at(3705, "I slot      release: id  0 | task 11 | stop processing: n_tokens = 26, truncated = 0")
        self.assertEqual(self.count(self.FIRST, cancels(3700, 7), taken, asks(3706, 12, 0, 640, idle=[(0, 112)]), writes(3800, 12)), (1, 0))

    def test_the_false_counts_that_a_review_found(self):
        near = [LOADS, asks(140, 7, 0, 640), asks(2000, 8, 1, 555), asks(3699.5, 9, 2, 640)]  # the first is 3,560 s old at 3,700 s
        alike = [LOADS, asks(60, 7, 0, 648), asks(3659.5, 9, 1, 648), cancels(3660, 7)]
        for name, lines, wanted in (
                ("the server ends before it writes the second cancel", [*near, cancels(3700, 7), ends(3700.1)], (0, 0)),
                ("the second cancel comes 1.2 s later", [*near, cancels(3700, 7), cancels(3701.2, 9), ends(3701.3)], (0, 0)),
                ("given up for good, and another question 40 minutes later", [self.FIRST, cancels(3700, 7), asks(6100, 9, 0, 700, idle=[(0, 112)]), writes(6200, 9)], (1, 0)),
                ("as long a prompt half a second before, and the run goes on", [*alike, writes(4000, 9, 1)], (1, 0)),
                ("the same, and the run is stopped 31 s later", [*alike, cancels(3691, 9), ends(3691.1)], (1, 0))):
            with self.subTest(name):
                self.assertEqual(self.count(*lines), wanted)

    def test_the_same_prompt_long_afterwards_is_not_that_retry(self):
        def resent(later):
            return self.count(self.FIRST, cancels(3700, 7), asks(3700 + later, 10, 0, 640, idle=[(0, 640)]), writes(9000, 10))
        window = lane._RETRY_WITHIN_SECONDS
        self.assertEqual([resent(later) for later in (0.4, 80, window - 1, window + 1, 2400)], [(1, 1), (1, 1), (1, 1), (1, 0), (1, 0)])

    def test_a_run_that_is_stopped_or_killed_has_none(self):
        """The no-retry control. As in saved logs of runs that were stopped: every open request is cancelled within a moment, and the server ends."""
        opened = [self.FIRST, self.OTHERS, writes(3650, 9, 2)]
        for moment in (3680, 3720):  # the first request is 3,580 s old, and over the limit
            for late in ("", writes(moment + 0.002, 8, 1), at(moment + 0.002, "I slot      release: id  1 | task 8 | stop processing: n_tokens = 26, truncated = 0")):
                for order in ([cancels(moment, 7, 8, 9), late], [cancels(moment, 7), late, cancels(moment + 0.001, 8, 9)]):
                    with self.subTest((moment, late, len(order))):
                        self.assertEqual(self.count(*opened, *order, ends(moment + 3.4)), (0, 0))
                        # Continued in the same log: the server's clock, places and tasks begin again, and the same questions are asked.
                        self.assertEqual(self.count(*opened, *order, ends(moment + 3.4), LOADS, asks(2, 0, 0, 640), asks(2, 1, 1, 555), asks(2, 2, 2, 700), writes(900, 0)), (0, 0))
        self.assertEqual(self.count(*opened, LOADS, cancels(3750, 7), asks(3751, 1, 0, 640), writes(3800, 1)), (0, 0))  # killed: no cancel lines at all

    def test_a_cancel_line_alone_proves_nothing(self):
        again = asks(3701, 10, 0, 640, idle=[(0, 640)])
        self.assertEqual(self.count(LOADS, cancels(3700, 7), again, writes(3800, 10)), (0, 0))  # it never got a place
        self.assertEqual(self.count(self.FIRST, cancels(1000, 7), again, writes(3800, 10)), (0, 0))  # long before the limit, though the prompt comes back
        self.assertEqual(self.count(self.FIRST, cancels(3700, 7), writes(3800, 8)), (1, 0))
        self.assertEqual(self.count(), (0, 0))

    def test_each_attempt_has_its_own_part(self):
        first = self.FIRST + cancels(3700, 7) + asks(3701, 8, 0, 640, idle=[(0, 640)])
        self.assertEqual((self.count(first), self.count(first, LOADS, asks(5, 7, 0, 640), start=len(first))), ((1, 1), (0, 0)))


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

    def rows(self, log=None, count=0, attempts=1, near=0):
        """The rows of a whole tier, each verified by itself. GPQA Diamond's attempts say what the lane makes of this server log, or this count."""
        tier, panels = next(iter(index.TIERS.items()))
        found = []
        with tempfile.TemporaryDirectory() as folder:
            if log is not None:
                (Path(folder) / "server.log").write_text(log)
                near, count = lane.cancelled_near_the_limit(Path(folder) / "server.log", index.REQUEST_SECONDS)
            for component, panel in panels.items():
                report = made.report_of(component, panel)
                if component == "gpqa_diamond":
                    last, = report["attempts"]
                    last["server_logged"] = {"generations": 50, **({lane.NEAR_LIMIT: near} if near else {}), **({lane.ASKED_AGAIN: count} if count else {})}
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
        said = {1: "in at least 1 case the same prompt was asked again after a cancellation near the request time limit",
                3: "in at least 3 cases the same prompt was asked again after a cancellation near the request time limit"}
        why = {"reason": "request_timeout_retry", "words": "the same prompt was asked again after a cancellation near the request time limit"}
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

    def test_only_a_retry_of_the_same_request_takes_verified_away(self):
        opened = LOADS + asks(100, 7, 0, 640) + asks(2000, 8, 1, 555)
        stop, again = cancels(3702, 8, 10) + ends(3702.1), LOADS + asks(2, 1, 0, 640) + writes(500, 1)
        for name, log, attempts in (
                ("stopped", opened + cancels(3000, 7, 8) + ends(3000.1), 1), ("continued", opened + cancels(3000, 7, 8) + ends(3000.1) + again, 2),
                ("killed and continued", opened + again, 2), ("an unrelated question, then a stop", opened + cancels(3700, 7) + asks(3700.5, 10, 2, 640, idle=[(0, 112)]) + stop, 1),
                ("the same, continued", opened + asks(3699.5, 10, 2, 640) + cancels(3700, 7) + stop + again, 2)):
            with self.subTest(name):
                rows = self.rows(log=log, attempts=attempts)
                self.assertEqual((index.index_of(rows)["verified"], [row["verified"] for row in rows]), (True, [True] * len(rows)))
                self.assertTrue(all(index.ASKED_AGAIN not in row["harness_notes"] for row in rows))
        # A question at the limit of which nothing more is known, beside another one with as long a prompt: a remark for the owner, and no word against the score.
        unknown = opened + cancels(3700, 7) + asks(3700.5, 10, 2, 640, idle=[(0, 112)]) + writes(3800, 10, 2)
        rows, clean = self.rows(log=unknown), self.rows()
        row, = [one for one in rows if one["component"] == "gpqa_diamond"]
        self.assertEqual((index.index_of(rows)["verified"], row["verified"], row["not_verified"]), (True, True, []))
        self.assertEqual(self.sent({"components": json.loads(json.dumps(rows))}), {"components": json.loads(json.dumps(rows))})
        self.assertEqual(row["harness_notes"].pop(index.NEAR_LIMIT), 1)
        row["remarks"].remove("1 request was cancelled near the request time limit")
        self.assertEqual(json.dumps(rows, sort_keys=True), json.dumps(clean, sort_keys=True))
        self.assertEqual(index.near_limit_words(3), "3 requests were cancelled near the request time limit")
        retried = opened + asks(3699.5, 10, 2, 641) + cancels(3700, 7) + asks(3700.6, 11, 0, 640, idle=[(0, 640)]) + writes(3800, 11)
        self.assertFalse(index.index_of(self.rows(log=retried))["verified"])

    def test_nothing_of_the_evidence_leaves_the_function_but_a_number(self):
        """No task, place, prompt length or line of the log, in the lane's own report either."""
        task, retry, place, tokens = 7654321, 7654399, 83, 39517
        log = LOADS + asks(100, task, place, tokens) + cancels(3700, task) + asks(3701, retry, place, tokens, idle=[(place, tokens)]) + writes(3800, retry, place)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "server.log"
            path.write_text(log)
            logged, elsewhere = (lane._server_logged({"panel": panel, "limits": {"request_timeout_seconds": index.REQUEST_SECONDS}}, path, 0) for panel in ("gpqa-diamond-50-v1", "mmlu-pro-compare-1000-v1"))
        nothing = {"generations": 0, "output_tokens": 0, "sampler_chains": [], "samplers": []}
        self.assertEqual(logged, {**nothing, lane.NEAR_LIMIT: 1, lane.ASKED_AGAIN: 1})
        self.assertEqual(elsewhere, {**nothing, lane.NEAR_LIMIT: 1})  # a panel in which two questions can have one prompt: only the cancellation is a fact
        clean, rows = self.rows(), self.rows(log=log)
        sent = json.loads(json.dumps(self.sent(json.loads(json.dumps({"index": index.index_of(rows), "components": rows})))))
        row, = [one for one in sent["components"] if one["component"] == "gpqa_diamond"]
        before, = [one for one in clean if one["component"] == "gpqa_diamond"]
        self.assertEqual({name: row[name] for name in row if row[name] != json.loads(json.dumps(before[name]))}, {
            "harness_notes": {**before["harness_notes"], "requests that were cancelled near the request time limit": 1, "times that the same prompt was asked again after that, at least": 1}, "verified": False,
            "remarks": row["remarks"], "not_verified": [{"reason": "request_timeout_retry", "words": "the same prompt was asked again after a cancellation near the request time limit"}]})
        self.assertEqual([line for line in row["remarks"] if line not in before["remarks"]], ["1 request was cancelled near the request time limit", "in at least 1 case the same prompt was asked again after a cancellation near the request time limit"])
        for secret in (task, retry, tokens, "cancel task", "launch_slot_", "checking sim", "id_task", "task.n_tokens"):
            self.assertNotIn(str(secret), json.dumps(sent))

    def test_the_panels_of_which_a_returning_prompt_says_something(self):
        """Every counted one-reply benchmark of the Standard and the Complete tier, and none that is known to hold one prompt twice."""
        wanted = {panel for panels in index.TIERS.values() for name, panel in panels.items() if name in ("gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench")}
        self.assertEqual(lane.ONE_PROMPT_EACH, wanted)
        for panel in wanted:
            items = lane.load_panel(panel)["item_ids"]
            self.assertEqual(len(items), len(set(items)), panel)

    def test_no_sentence_says_why_a_request_was_cancelled(self):
        for words in (index.near_limit_words(2), index.asked_again_words(2), index.TIMEOUT_RETRY_WORDS, index.NEAR_LIMIT, index.ASKED_AGAIN):
            self.assertNotRegex(words, "reached|timed out|because|may have")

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
