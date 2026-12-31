"""The setup measurement of how many at once: with tables of readings, and with a stand-in server from start to kept result. No real model is used."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import json
import random
from pathlib import Path
import signal
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import capability_index_at_once as at_once
from infergrade import public_harness as lane
from own_harness_cache import use_own_harness_cache
from test_public_harness import make_request


def setUpModule():
    use_own_harness_cache()


# Tokens a second by how many at once, shaped like what one Mac's server wrote: the engine has other code for more than 8 together.
EDGE = {1: 110.0, 2: 175.0, 3: 224.0, 4: 278.0, 5: 320.0, 6: 357.0, 7: 393.0, 8: 421.0, 9: 353.0, 10: 380.0, 11: 401.0, 12: 420.0, 13: 428.0, 14: 436.0, 15: 443.0, 16: 455.0}
MACHINE = {"accelerator": "any", "system": "any", "machine": "any", "os": "1", "chip": None, "gpus": [], "cpu_count": 8, "memory_bytes": 1 << 34, "python": "3"}


# What an M1 Pro's server wrote, LFM3 1.7B at Q4_K_M: the same edge after 8.
SMALL_MAC = dict(enumerate((96.1, 113.2, 162.0, 207.6, 248.3, 286.5, 325.1, 358.9, 292.0, 320.7, 342.2, 366.6, 390.0, 407.3, 426.8, 443.4), 1))


class ChoiceTests(unittest.TestCase):
    def pick(self, table, ceiling, spread=0.002):
        candidates = at_once.counts_to_try(ceiling)
        return at_once.choice({count: [table[count] * (1 + spread * step) for step in (-1, 0, 1)] for count in at_once.needed(candidates)}, candidates)

    def test_the_numbers_tried_are_the_powers_of_two_and_the_ceiling_each_with_one_fewer(self):
        self.assertEqual([at_once.counts_to_try(ceiling) for ceiling in (2, 3, 6, 8, 9, 16)], [[1, 2], [1, 2, 3], [1, 2, 4, 6], [1, 2, 4, 8], [1, 2, 4, 8, 9], [1, 2, 4, 8, 16]])
        self.assertEqual([at_once.needed(at_once.counts_to_try(ceiling)) for ceiling in (2, 9, 12, 16)], [[1, 2], [1, 2, 3, 4, 7, 8, 9], [1, 2, 3, 4, 7, 8, 11, 12], [1, 2, 3, 4, 7, 8, 15, 16]])
        self.assertEqual(at_once.needed([8, 12]), [8, 11, 12])  # the smallest is compared with nothing below it
        self.assertEqual(at_once.counts_to_try(5, at_once.EVERY), [1, 2, 3, 4, 5])

    def test_a_larger_number_has_to_be_as_fast_with_one_place_idle_too(self):
        picks = {ceiling: self.pick(SMALL_MAC, ceiling)[0] for ceiling in range(2, 17)}
        # From 13 on the ceiling writes more than 8 do also with one place idle: 366.6 at 12 against 358.9.
        self.assertEqual(picks, {**{ceiling: ceiling for ceiling in range(2, 9)}, 9: 8, 10: 8, 11: 8, 12: 8, 13: 13, 14: 14, 15: 15, 16: 16})
        used, _, against = self.pick(SMALL_MAC, 12)
        self.assertEqual([(one["at_once"], one["than"], one["because"], one["faster_when_full"] > 0, one["faster_with_one_idle"] < 0) for one in against], [(12, 8, at_once.ONE_IDLE, True, True)])
        self.assertEqual(at_once.against_words(used, against), "12 at once was 2.1% faster with every place busy, but slower than 8 with one place idle, so 8")
        self.assertEqual(at_once.against_words(8, self.pick(SMALL_MAC, 9)[2]), "9 at once was 18.6% slower than 8 with every place busy, so 8")
        self.assertEqual(at_once.against_words(16, self.pick(SMALL_MAC, 16)[2]), "16 at once was the fastest, also with one place idle")
        self.assertEqual([self.pick(EDGE, ceiling)[0] for ceiling in (4, 7, 8, 9, 12, 16)], [4, 7, 8, 8, 8, 16])

    def test_a_model_with_experts_whose_readings_move_gets_a_number_that_does_not_win_by_luck(self):
        # MiniCPM5 15B on a Mac Studio, a seed of its own for each place: from 10 to 16 all within 9%, with 1 to 6% between the repeats.
        moves = dict(enumerate((153.4, 216.8, 228.3, 262.7, 280.6, 291.4, 301.5, 308.6, 296.8, 319.1, 308.2, 334.7, 323.4, 320.2, 328.5, 320.0), 1))
        self.assertEqual([self.pick(moves, ceiling, 0.03)[0] for ceiling in (6, 8, 12, 16)], [6, 8, 8, 8])
        self.assertEqual(at_once.against_words(8, self.pick(moves, 12, 0.03)[2]), "12 at once was 8.5% faster with every place busy, but slower than 8 with one place idle, so 8")
        self.assertEqual(at_once.against_words(8, self.pick(moves, 16, 0.03)[2]), "16 at once was not faster than 8 by more than these readings differ, so 8")
        # However the repeats fall within that spread, it is 8 or the ceiling, or where they lie apart too far to tell, a smaller one.
        drawn = random.Random(1)
        for ceiling in (8, 12, 16):
            candidates, picks = at_once.counts_to_try(ceiling), []
            for _ in range(400):
                table = {count: [drawn.gauss(moves[count], 0.03 * moves[count]) for _ in range(3)] for count in at_once.needed(candidates)}
                picks.append(at_once.choice(table, candidates)[0])
            self.assertGreater(sum(pick in (8, ceiling) for pick in picks), 380)
            self.assertLessEqual(set(picks), {4, 8, ceiling})

    def test_where_the_ceiling_loses_no_number_between_it_and_the_edge_would_have_won(self):
        for table in (SMALL_MAC, EDGE):
            for ceiling in range(9, 17):
                if self.pick(table, ceiling)[0] == 8:
                    candidates = list(range(8, ceiling + 1))
                    self.assertEqual(at_once.choice({count: [table[count]] for count in candidates}, candidates)[0], 8)

    def test_a_smooth_rise_takes_the_ceiling_a_flat_table_the_smallest_and_a_small_machine_can_be_fastest_at_four(self):
        self.assertEqual([self.pick({count: 100 * count ** 0.5 for count in range(1, 17)}, ceiling)[0] for ceiling in (3, 8, 11, 16)], [3, 8, 11, 16])
        used, _, against = self.pick(dict.fromkeys(range(1, 17), 100.0), 16)
        self.assertEqual((used, at_once.against_words(used, against)), (1, "2 at once was not faster than 1 by more than these readings differ, so 1"))
        self.assertEqual(self.pick({1: 20.0, 2: 34.0, 3: 41.0, 4: 48.0, 5: 38.0, 6: 40.0}, 6)[0], 4)

    def test_what_counts_as_equal_comes_from_the_repeats(self):
        steady, unsteady = {4: [99.9, 100, 100.1], 7: [102, 102, 102], 8: [104.9, 105, 105.1]}, {4: [94, 100, 106], 7: [96, 102, 108], 8: [99, 105, 111]}
        self.assertEqual((at_once.choice(steady, [4, 8])[0], at_once.choice(unsteady, [4, 8])[0]), (8, 4))
        # One disturbed burst among steady ones makes nothing equal: neither to a lower number nor to a higher one.
        disturbed = {2: [50, 50.1, 50.2], 3: [75, 75.1, 75.2], 4: [100, 100.1, 100.2], 7: [140, 140.1, 140.2], 8: [150, 150.2, 60], 9: [130, 130.1, 130.2]}
        self.assertEqual(at_once.choice(disturbed, [2, 4, 8, 9])[0], 8)


class Machine(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work, self.said = Path(temporary.name).resolve(), []
        for name, value in (("readiness_problem", mock.Mock(return_value=None)), ("competing_benchmark", mock.Mock(return_value=False))):
            patch = mock.patch.object(lane, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def request(self, table=EDGE):
        return make_request(self.work, speeds={str(count): speed for count, speed in table.items()})

    def measure(self, request, ceiling=9, machine=MACHINE, **options):
        return at_once.measured(request, ceiling, machine, self.work / "cache", self.said.append, **options)

    def sent(self):
        path = self.work / "model.gguf.bursts"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


class ServerTests(Machine):
    """With a stand-in server that is really started and asked."""

    def setUp(self):
        super().setUp()
        try:
            lane._free_port()
        except OSError as error:
            self.skipTest("this machine allows no address of its own (loopback): %s" % error)

    def test_a_whole_measurement_on_one_server_and_then_the_kept_result(self):
        request = self.request()
        found = self.measure(request)
        self.assertEqual((found.get("used"), found.get("kept"), [one["at_once"] for one in found.get("tried", ())]), (8, False, [1, 2, 3, 4, 7, 8, 9]), found)
        sent = self.sent()
        # Three rounds after a short one, each number in the first places of the server, with the measurement's own sampler, whatever the run's is.
        self.assertEqual(len(sent), 4 * (1 + 2 + 3 + 4 + 7 + 8 + 9))
        self.assertEqual({(body["ignore_eos"], body["cache_prompt"], body["temperature"], body["top_k"], body["top_p"], body["repeat_penalty"]) for body in sent}, {(True, False, 0.8, 40, 1.0, 1.0)})
        self.assertEqual((lane.sampler(request)["temperature"], found["sampler"], found["readings_are"]), (0, at_once.SAMPLER, at_once.RANKS_ONLY))
        self.assertEqual([json.loads(path.read_text())["readings_are"] for path in (self.work / "cache" / at_once.KEPT).iterdir()], [at_once.RANKS_ONLY])
        for turn in range(4):  # each place its own text and seed, others in each round, and in a round the same ones for every number
            rounds = at_once.texts(1, turn)
            got = [body for body in sent if body["seed"] in {seed for _, seed in rounds}]
            self.assertEqual({(body["id_slot"], body["prompt"], body["seed"]) for body in got}, {(place, *text) for place, text in enumerate(rounds[:9])})
            self.assertEqual(len(got), 1 + 2 + 3 + 4 + 7 + 8 + 9)
        self.assertEqual((found["texts"], found["first_seed"]), ("another_prompt_and_seed_for_each_place_and_round", 1))
        self.assertEqual({body["n_predict"] for body in sent}, {32, 128})
        self.assertFalse((self.work / "model.gguf.requests").exists(), "nothing was asked as a benchmark asks")
        self.assertIn("A setup measurement, not a result about the model", self.said[0])
        # `plan` finds the same without starting anything, and says what a run would still measure.
        told = [at_once.kept(request, ceiling, MACHINE, self.work / "cache") for ceiling in (9, 8, 4, 12, 1)]
        self.assertEqual([one and (one["used"], one["untried"]) for one in told], [(8, []), (8, []), (4, []), (8, [12]), None])
        self.assertEqual((told[0]["measured"], len(self.sent())), (found["measured"], len(sent)))
        self.assertIsNone(at_once.kept(request, 9, {**MACHINE, "os": "2"}, self.work / "cache"))
        # Used again, also under a lower ceiling whose numbers were all tried, and measured again when a person asks.
        self.assertEqual((self.measure(request)["kept"], self.measure(request, 8)["used"], self.measure(request, 4)["used"], len(self.sent())), (True, 8, 4, len(sent)))
        # More memory is free today: only the new ceiling is tried, beside the best so far.
        self.assertEqual((self.measure(request, 12)["used"], {tuple(sorted({body["id_slot"] for body in self.sent()[len(sent):]}))}, len(self.sent()) - len(sent)), (8, {tuple(range(12))}, 4 * (8 + 11 + 12)))
        self.assertEqual([self.measure(request, ceiling)["kept"] for ceiling in (9, 12)], [True, True])
        self.assertFalse(self.measure(request, 2, afresh=True)["kept"])
        self.assertGreater(len(self.sent()), len(sent))

    def test_a_kept_result_is_for_this_machine_model_server_and_context_and_serves_every_sampler(self):
        request = self.request()
        self.assertFalse(self.measure(request, 2)["kept"])
        binary = Path(request["server"]["binary"])
        others = [(request, {**MACHINE, "os": "2"}), ({**request, "server": {**request["server"], "context_tokens": 8192}}, MACHINE)]
        for other, machine in others:
            self.assertFalse(self.measure(other, 2, machine)["kept"])
        self.assertTrue(self.measure(request, 2, {**MACHINE, "python": "4"})["kept"])
        self.assertTrue(self.measure({**request, "protocol": "reference_v1", "sampler": {"settings": {"temperature": 0.5}}}, 2)["kept"])
        self.assertFalse(self.measure(request, 2, settings={"sampler": {**at_once.SAMPLER, "top_k": 20}})["kept"])  # the measurement's own is part of the key
        on_card = {**request, "server": {**request["server"], at_once.card_sampling.FIELD: True}}
        self.assertNotEqual(at_once.key_of(on_card, MACHINE, at_once.SETTINGS), at_once.key_of(request, MACHINE, at_once.SETTINGS))
        for part, name in (("model", "sha256"), ("server", "binary_sha256")):
            self.assertNotEqual(at_once.key_of({**request, part: {**request[part], name: "0" * 64}}, MACHINE, at_once.SETTINGS), at_once.key_of(request, MACHINE, at_once.SETTINGS))
        binary.with_name("libbeside.so").write_text("another library beside the server")
        self.assertFalse(self.measure(request, 2)["kept"])
        for path in (self.work / "cache" / at_once.KEPT).iterdir():
            path.write_text("{")
        self.assertFalse(self.measure(request, 2)["kept"], "a damaged file is measured again")

    def test_a_server_for_each_number_is_a_setting(self):
        found = self.measure(self.request(), 2, settings={"servers": at_once.ONE_EACH, "rounds": 2, "tokens": 64})
        self.assertEqual((found["used"], [len(one["readings"]) for one in found["tried"]]), (2, [2, 2]))
        self.assertFalse(self.measure(self.request(), 2)["kept"], "settings are part of the key")

    def test_the_texts_follow_from_the_first_seed_alone_and_an_older_result_is_not_taken_for_one_of_them(self):
        first, second = at_once.texts(1, 1), at_once.texts(1, 2)
        self.assertEqual((first, len({text for text, _ in first}), len({seed for _, seed in first + second})), (at_once.texts(1, 1), 16, 32))
        self.assertNotEqual([text for text, _ in first], [text for text, _ in second])
        self.assertNotEqual(first, at_once.texts(2, 1))
        self.assertTrue(all(0 <= seed <= lane.MAX_SEED for _, seed in first))
        request = self.request()
        now = at_once.key_of(request, MACHINE, at_once.SETTINGS)
        before = {**{name: value for name, value in now.items() if name != "prompts_sha256"}, "version": "infergrade.at_once_measurement.v1", "prompt": "one prompt for all",
                  "settings": {name: value for name, value in at_once.SETTINGS.items() if name not in ("texts", "first_seed")}}
        kept = self.work / "cache" / at_once.KEPT
        kept.mkdir(parents=True)
        # v2 used the run's sampler and had it in the key.
        second = {**now, "version": "infergrade.at_once_measurement.v2", "sampler": lane.sampler(request), "settings": {name: value for name, value in at_once.SETTINGS.items() if name != "sampler"}}
        for key, path in ((before, at_once._place(kept, before)), (second, at_once._place(kept, second)), (second, at_once._place(kept, now))):  # in its own place, and even in the new one's
            path.write_text(json.dumps({"key": key, "readings": {"1": [1.0], "2": [9.0]}, "seconds": 1, "measured": "then"}))
        self.assertFalse(self.measure(request, 2)["kept"])
        self.assertFalse(self.measure(request, 2, settings={"first_seed": 2})["kept"])

    def test_a_busy_machine_and_a_server_that_does_not_start_leave_the_number_to_memory(self):
        request = self.request()
        with mock.patch.object(at_once, "GRACE_SECONDS", 0), mock.patch.object(lane, "competing_benchmark", return_value=True), \
                mock.patch.object(lane, "readiness_problem", lambda _sample, competing: "another local model server or benchmark is running" if competing else None):
            self.assertEqual(self.measure(request), {"not_measured": "another local model server or benchmark is running", at_once.AGAIN: at_once.BUSY})
        (self.work / "cache").mkdir()
        with lane.file_lock(self.work / "cache/benchmark.lock"):
            self.assertEqual(self.measure(request), {"not_measured": "Another public benchmark run is active."})
            self.assertEqual(self.measure(request, 2, locked=True)["used"], 2)
        self.assertEqual(self.measure(request, 1), {"not_measured": "memory allows one at a time, so there is nothing to choose"})
        Path(request["server"]["binary"]).write_text("#!/bin/sh\nexit 1\n")
        self.assertIn("the server exited while loading the model", self.measure(request)["not_measured"])
        self.assertEqual(at_once.settled_by({"asked": 16, "used": 9, "because": "memory_estimate"}, {"not_measured": "x"})["used"], 9)

    def test_a_stop_ends_the_measurement_and_is_no_result(self):
        threading.Timer(1.0, lambda: lane.os.kill(lane.os.getpid(), signal.SIGTERM)).start()
        with lane._Stop() as stop:
            with self.assertRaisesRegex(lane.HarnessError, "^interrupted"):
                self.measure(self.request())
            self.assertEqual(stop.reason, "interrupted")
        self.assertFalse((self.work / "cache" / at_once.KEPT).exists())


class BoundTests(Machine):
    @contextlib.contextmanager
    def bursts(self, speed):
        with mock.patch.object(lane, "leashed", lambda *_: contextlib.nullcontext()), mock.patch.object(lane, "_wait_ready"), mock.patch.object(lane, "_free_port", return_value=1), \
                mock.patch.object(at_once, "burst", speed):
            yield

    def test_readings_that_do_not_settle_are_not_kept_and_end_after_the_most_rounds(self):
        asked = []

        def changing(_base, _sampler, count, tokens, _left, _texts):
            asked.append((count, tokens))
            return 100.0 + 50 * (count == [2, 4][len([one for one in asked if one[0] == count]) % 2]) * len(asked)
        picks = iter([2, 4] * 10)
        with self.bursts(changing), mock.patch.object(at_once, "choice", lambda _readings, _candidates: (next(picks), 0.0, [])):
            found = self.measure(self.request(), 4)
        self.assertIn("did not settle on one number", found["not_measured"])
        self.assertEqual((len(asked), "used" in found, (self.work / "cache" / at_once.KEPT).exists()), (4 * (1 + 6), False, False))

    def test_the_whole_measurement_is_bounded_in_time(self):
        def slow(*_):
            time.sleep(0.2)
            return 100.0
        with self.bursts(slow):
            began = time.monotonic()
            found = self.measure(self.request(), 16, settings={"seconds": 1})
        self.assertLess(time.monotonic() - began, 5)
        self.assertIn("did not settle", found["not_measured"])


if __name__ == "__main__":
    unittest.main()
