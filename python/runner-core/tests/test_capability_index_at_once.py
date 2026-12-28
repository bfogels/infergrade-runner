"""The setup measurement of how many at once: with tables of readings, and with a stand-in server from start to kept result. No real model is used."""
import contextlib
import json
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


class ChoiceTests(unittest.TestCase):
    def pick(self, table, ceiling, spread=0.004):
        return at_once.choice({count: [table[count] * (1 + spread * step) for step in (-1, 0, 1)] for count in at_once.counts_to_try(ceiling)})[0]

    def test_the_numbers_tried_are_the_powers_of_two_and_the_ceiling(self):
        self.assertEqual([at_once.counts_to_try(ceiling) for ceiling in (2, 3, 6, 8, 9, 16)], [[1, 2], [1, 2, 3], [1, 2, 4, 6], [1, 2, 4, 8], [1, 2, 4, 8, 9], [1, 2, 4, 8, 16]])
        self.assertEqual(at_once.counts_to_try(5, at_once.EVERY), [1, 2, 3, 4, 5])

    def test_an_edge_at_eight_is_found_and_a_machine_with_room_for_more_goes_past_it(self):
        self.assertEqual([self.pick(EDGE, ceiling) for ceiling in (4, 7, 8, 9, 12, 16)], [4, 7, 8, 8, 8, 16])
        for ceiling in range(2, 17):  # nothing that is not tried would have been clearly faster
            self.assertGreater(EDGE[self.pick(EDGE, ceiling)] * 1.01, max(EDGE[count] for count in range(1, ceiling + 1)))

    def test_a_small_machine_can_be_fastest_at_four_and_a_flat_table_takes_the_smallest(self):
        self.assertEqual(self.pick({1: 20.0, 2: 34.0, 4: 48.0, 6: 40.0}, 6), 4)
        self.assertEqual(self.pick(dict.fromkeys(range(1, 17), 100.0), 16), 1)
        self.assertEqual(self.pick({1: 50.0, 2: 99.7, 4: 100.0, 8: 100.1}, 8), 2)

    def test_what_counts_as_equal_comes_from_the_repeats(self):
        steady, unsteady = {4: [99.9, 100, 100.1], 8: [104.9, 105, 105.1]}, {4: [94, 100, 106], 8: [99, 105, 111]}
        self.assertEqual((at_once.choice(steady)[0], at_once.choice(unsteady)[0]), (8, 4))
        # One disturbed burst among steady ones makes nothing equal: neither to a lower number nor to a higher one.
        self.assertEqual(at_once.choice({2: [50, 50.1, 50.2], 4: [100, 100.1, 100.2], 8: [150, 150.2, 60], 9: [130, 130.1, 130.2]})[0], 8)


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
    def test_a_whole_measurement_on_one_server_and_then_the_kept_result(self):
        request = self.request()
        found = self.measure(request)
        self.assertEqual((found.get("used"), found.get("kept"), [one["at_once"] for one in found.get("tried", ())]), (8, False, [1, 2, 4, 8, 9]), found)
        sent = self.sent()
        # Three rounds after a short one, each number in the first places of the server, with the run's sampler and one fixed prompt.
        self.assertEqual(len(sent), 4 * (1 + 2 + 4 + 8 + 9))
        self.assertEqual({(body["prompt"], body["ignore_eos"], body["cache_prompt"], body["temperature"], body["repeat_penalty"]) for body in sent}, {(at_once.PROMPT, True, False, 0.0, 1.0)})
        self.assertEqual({body["n_predict"] for body in sent}, {32, 128})
        self.assertFalse((self.work / "model.gguf.requests").exists(), "nothing was asked as a benchmark asks")
        self.assertIn("A setup measurement, not a result about the model", self.said[0])
        # Used again, also under a lower ceiling whose numbers were all tried, and measured again when a person asks.
        self.assertEqual((self.measure(request)["kept"], self.measure(request, 8)["used"], self.measure(request, 4)["used"], len(self.sent())), (True, 8, 4, len(sent)))
        # More memory is free today: only the new ceiling is tried, beside the best so far.
        self.assertEqual((self.measure(request, 12)["used"], {tuple(sorted({body["id_slot"] for body in self.sent()[len(sent):]}))}, len(self.sent()) - len(sent)), (8, {tuple(range(12))}, 4 * (8 + 12)))
        self.assertEqual([self.measure(request, ceiling)["kept"] for ceiling in (9, 12)], [True, True])
        self.assertFalse(self.measure(request, 2, afresh=True)["kept"])
        self.assertGreater(len(self.sent()), len(sent))

    def test_a_kept_result_is_for_this_machine_model_server_context_and_sampler_alone(self):
        request = self.request()
        self.assertFalse(self.measure(request, 2)["kept"])
        binary = Path(request["server"]["binary"])
        others = [(request, {**MACHINE, "os": "2"}), ({**request, "server": {**request["server"], "context_tokens": 8192}}, MACHINE),
                  ({**request, "protocol": "reference_v1", "sampler": {"settings": {"temperature": 0.5}}}, MACHINE)]
        for other, machine in others:
            self.assertFalse(self.measure(other, 2, machine)["kept"])
        self.assertTrue(self.measure(request, 2, {**MACHINE, "python": "4"})["kept"])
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

    def test_a_busy_machine_and_a_server_that_does_not_start_leave_the_number_to_memory(self):
        request = self.request()
        with mock.patch.object(at_once, "GRACE_SECONDS", 0), mock.patch.object(lane, "competing_benchmark", return_value=True), \
                mock.patch.object(lane, "readiness_problem", lambda _sample, competing: "another local model server or benchmark is running" if competing else None):
            self.assertEqual(self.measure(request), {"not_measured": "another local model server or benchmark is running"})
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
        with mock.patch.object(lane, "leashed", lambda *_: contextlib.nullcontext()), mock.patch.object(lane, "_wait_ready"), mock.patch.object(at_once, "burst", speed):
            yield

    def test_readings_that_do_not_settle_are_not_kept_and_end_after_the_most_rounds(self):
        asked = []

        def changing(_base, _request, count, tokens, _left):
            asked.append((count, tokens))
            return 100.0 + 50 * (count == [2, 4][len([one for one in asked if one[0] == count]) % 2]) * len(asked)
        picks = iter([2, 4] * 10)
        with self.bursts(changing), mock.patch.object(at_once, "choice", lambda _readings: (next(picks), 0.0)):
            found = self.measure(self.request(), 4)
        self.assertIn("did not settle on one number", found["not_measured"])
        self.assertEqual((len(asked), "used" in found, (self.work / "cache" / at_once.KEPT).exists()), (3 * (1 + 6), False, False))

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
