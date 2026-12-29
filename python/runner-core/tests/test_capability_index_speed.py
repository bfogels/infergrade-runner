"""The speed report, the speed section of a run's report, the time estimates and the short `plan`. Made-up servers and runs: no model runs here."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
import capability_index_definition as definition  # noqa: E402
from infergrade import capability_index_at_once as at_once  # noqa: E402
from infergrade import capability_index_estimate as estimate  # noqa: E402
from infergrade import capability_index_speed as speed  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
import test_capability_index as made  # noqa: E402
import test_capability_index_at_once as bursts  # noqa: E402
import test_capability_index_v01 as v01  # noqa: E402
from own_harness_cache import use_own_harness_cache  # noqa: E402

STABLE = definition.DRAFT_STABLE_IDS
MAC = {"accelerator": "metal", "system": "Darwin", "machine": "arm64", "os": "27.2", "chip": "Apple M1 Pro", "gpus": [], "cpu_count": 10, "memory_bytes": 16 << 30, "python": "3"}
READINGS = {1: 100.0, 2: 120.0, 3: 170.0, 4: 210.0, 7: 330.0, 8: 360.0, 9: 290.0}


def setUpModule():
    use_own_harness_cache()


class ProbeTests(bursts.Machine):
    def request(self, **behavior):
        request = super().request()
        model = Path(request["model"]["path"])
        model.write_text(json.dumps({**json.loads(model.read_text()), **behavior}))
        return {**request, "server": {**request["server"], "context_tokens": 40960}}

    def probe(self, request, places=2, alone=False, **more):
        return speed.probe(request, bursts.MACHINE, places, alone, self.work / "cache", self.said.append, **more)

    def test_prompts_are_read_at_two_lengths_and_every_place_goes_on_from_what_it_holds(self):
        request = self.request(reads=4000, holding=0.5)
        found = self.probe(request)
        self.assertEqual([(one["prompt_tokens"], one["tokens_per_second"], one["first_token_seconds"]) for one in found["reading"]], [(512, 4000.0, 0.128), (8192, 4000.0, 2.048)], found)
        self.assertEqual(found["holding"], {"context_tokens": 8192, "one_at_a_time": 55.0, "at_once": 2, "together": 87.5})
        self.assertEqual((found["build"], found["writing"], found["kept"]), ("fake", None, False))
        sent = self.sent()
        self.assertEqual({body["temperature"] for body in sent}, {0.0})  # with the run's sampler, as the measurement at once
        self.assertEqual({len(body["prompt"]) for body in sent}, {64, 512, 8192, 8193})
        # Used again, and made again for another number of places or where a person asks.
        self.assertEqual((self.probe(request)["kept"], len(self.sent())), (True, len(sent)))
        self.assertFalse(self.probe(request, 1)["kept"])
        self.assertFalse(self.probe(request, afresh=True)["kept"])

    def test_a_server_that_reads_its_prompt_again_gives_no_figure_for_writing_with_it_held(self):
        found = self.probe(self.request(reads_again=True))
        self.assertEqual((len(found["reading"]), found["holding"]), (2, None))

    def test_one_place_alone_also_says_how_fast_it_writes(self):
        found = self.probe(self.request(), 1, True)
        self.assertEqual((found["writing"], found["holding"]["together"], found["holding"]["at_once"]), ({"1": 110.0}, 110.0, 1))

    def test_a_busy_machine_a_slow_server_and_one_that_does_not_start_leave_a_reason_and_keep_nothing(self):
        request = self.request()
        with mock.patch.object(at_once, "busy", lambda: "another local model server or benchmark is running"):
            self.assertEqual(self.probe(request), {"not_measured": "another local model server or benchmark is running"})
        with mock.patch.dict(speed.SETTINGS, {"seconds": 1}):
            self.assertIn("in 1 s", self.probe(request)["not_measured"])
        Path(request["server"]["binary"]).write_text("#!/bin/sh\nexit 1\n")
        self.assertIn("the server exited while loading the model", self.probe(request)["not_measured"])
        self.assertFalse((self.work / "cache" / speed.KEPT).exists())


class CommandTests(ProbeTests):
    """`speed` from the command line, with a stand-in server."""

    def setUp(self):
        super().setUp()
        self.looks, self.fits = 0, 9
        self.made = self.request(reads=4000, holding=0.5)

        def look(memory, *_):
            self.looks += 1
            memory.append(None)
        for target, name, value in ((index, "accelerator", lambda: "metal"), (index, "machine", lambda kind: dict(MAC)), (index, "look_at_memory", look), (lane, "default_cache", lambda: self.work / "cache"),
                                    (index.escalate, "mac_slots", lambda *_: (self.fits, {"because": "memory_estimate"}))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def speed(self, *words):
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = index.main([
                "speed", "--model", self.made["model"]["path"], "--label", "stand-in", "--sampler", "temperature=0.6", "--sampler-source", made.CandidateFiveRunTests.SOURCE,
                "--server-binary", self.made["server"]["binary"], "--output", str(self.work / "speed"), *words])
        return code, said.getvalue()

    def test_the_report_says_what_was_measured_and_a_second_one_starts_nothing(self):
        code, said = self.speed()
        self.assertEqual(code, 0, said)
        text, page, report = (((self.work / "speed" / (speed.REPORT + end)).read_text()) for end in (".txt", ".html", ".json"))
        self.assertIn(text, said)
        for words in ("Speed of stand-in on Apple M1 Pro\n", "Sampler        temperature 0.6, on the processor\n", "One at a time  110 tokens a second\n", "Best at once   8: 421 tokens a second together, 53 each\n",
                      "First token    after 128 ms for a prompt of 512 tokens, 2.0 s for a prompt of 8,192 tokens, by the server's clock\n", "Reads prompts  at 4,000 and 4,000 tokens a second\n",
                      "Long context   with 8,192 tokens held: 55 tokens a second, or 210 at 8 at once\n", "9 at once was 16.2% slower than 8 with every place busy, so 8\n", "Machine        Apple M1 Pro, 16 GB, 27.2\n",
                      "Thinking       neither on nor off: plain prompts", "Engine         llama.cpp fake, 40,960 tokens of context each, KV cache f16\n", "It says nothing about what the model can do."):
            self.assertIn(words, text)
        self.assertLessEqual(len(text.splitlines()), 19)
        for words in ('name="viewport"', "InferGrade speed · experimental", '<p class="ci-tile-value">421</p>', "KV cache f16", "nothing about what the model can do"):
            self.assertIn(words, page)
        self.assertNotIn(str(self.work), text + page + report)
        found = json.loads(report)
        self.assertEqual((found["version"], len(found["setups"]), found["setups"][0]["engine"]["name"], found["setups"][0]["kv_cache"], found["setups"][0]["model"]["label"]),
                         (speed.VERSION, 1, "llama.cpp", {"k": "f16", "v": "f16"}, "stand-in"))
        sent = len(self.sent())
        self.assertEqual((self.speed()[0], self.looks, len(self.sent())), (0, 1, sent))
        self.assertEqual((self.work / "speed/speed-report.txt").read_text(), text)
        self.assertEqual(json.loads((self.work / "speed/speed-report.json").read_text())["setups"], found["setups"])
        self.assertEqual((self.speed("--measure-again")[0], self.looks, len(self.sent())), (0, 2, 2 * sent))

    def test_what_a_run_measured_is_not_measured_again_and_the_other_way_round(self):
        self.assertEqual(self.speed()[0], 0)
        model = {"label": "any", "sampler": index.load_model(self.made["model"]["path"], "temperature=0.6", made.CandidateFiveRunTests.SOURCE)["sampler"]}
        found = {"model": self.made["model"]["path"], "model_sha256": index.sha256_of(Path(self.made["model"]["path"])), "server": self.made["server"]["binary"], "server_sha256": self.made["server"]["binary_sha256"]}
        for name in ("gpqa_diamond", "mmlu_pro", "ifbench"):  # an ordinary run's own request, asked once with the last limit
            request = index.request_for(name, index.TIERS["quick"][name], model, found, "metal", 1, 7, 32768, 12.0)
            self.assertTrue(at_once.measured(request, 9, MAC, self.work / "cache", self.said.append)["kept"], name)

    def test_with_room_for_one_it_says_so_and_still_has_the_rest(self):
        self.fits = 1
        code, said = self.speed()
        self.assertEqual(code, 0, said)
        self.assertIn("One at a time  110 tokens a second\nBest at once   not measured: memory holds one at a time now\nFirst token    after 128 ms", said)

    def ranked(self, scale=1.7):
        """The measurement at once as it is on the branch where it has a cheap sampler of its own: its readings rank the numbers and are no speeds. A stand-in,
        with the two fields by which that branch records it (feat/index-measured-at-once at 1338e4ef): `sampler` and `readings_are`."""
        cheap = {**lane.NEUTRAL, **lane.OPEN, "temperature": 0.8, "top_k": 40, "samplers": list(lane.SAMPLER_ORDER)}

        def as_ranking(plain):
            def wrapped(*given, **named):
                found = plain(*given, **named)
                return {**found, "sampler": cheap, "readings_are": "to rank", "tried": [{**one, "tokens_per_second": scale * one["tokens_per_second"]} for one in found["tried"]]} if found.get("used") else found
            return wrapped
        for name in ("measured", "as_kept"):
            patch = mock.patch.object(at_once, name, as_ranking(getattr(at_once, name)))
            patch.start()
            self.addCleanup(patch.stop)

    def test_readings_that_only_rank_the_numbers_are_never_shown_as_speeds(self):
        self.ranked()
        code, said = self.speed()
        self.assertEqual(code, 0, said)
        text, page = ((self.work / "speed" / (speed.REPORT + end)).read_text() for end in (".txt", ".html"))
        found = json.loads((self.work / "speed/speed-report.json").read_text())["setups"][0]
        # 110 and 421 are what the server writes with the run's sampler. The ranking has 187 and 716.
        for words in ("One at a time  110 tokens a second\n", "Best at once   8: 421 tokens a second together, 53 each\n", "Speeds from    this report's own readings, with the sampler below\n",
                      "Tried          1, 2, 3, 4, 7, 8 and 9 at once, only to rank them, with a sampler of the measurement's own (temperature 0.8, top k 40). 9 at once was"):
            self.assertIn(words, text)
        for number in ("187", "716"):
            self.assertNotIn(number, text + page)
        self.assertEqual((found["writing"]["source"], found["writing"]["best"]["tokens_per_second"], found["ranking"]["readings_are_speeds"], found["ranking"]["sampler"]["top_k"]), ("this_report", 421.0, False, 40))
        own = [body for body in self.sent() if body["temperature"] == 0.6 and isinstance(body["prompt"], str) and body["cache_prompt"]]
        self.assertEqual(len(own), 4 * (1 + 8))  # one round thrown away and three, at one and at eight, with the run's sampler
        sent = len(self.sent())
        self.assertEqual((self.speed()[0], len(self.sent())), (0, sent))  # and kept as its own

    def test_the_speed_of_the_chosen_number_is_left_open_where_memory_does_not_hold_it_now(self):
        self.assertEqual(self.speed()[0], 0)
        self.ranked()
        self.fits = 2
        code, said = self.speed()
        self.assertEqual(code, 0, said)
        self.assertIn("One at a time  110 tokens a second\nBest at once   8, by the ranking. How fast that is with this sampler was not measured: memory holds 2 now\n", said)

    def test_the_kept_measurement_with_the_runs_own_sampler_is_named_as_the_source(self):
        said = self.speed()[1]
        self.assertIn("Speeds from    the measurement of the number at once, with the sampler below\n", said)
        found = json.loads((self.work / "speed/speed-report.json").read_text())["setups"][0]
        self.assertEqual((found["writing"]["source"], found["ranking"]["readings_are_speeds"], found["ranking"]["sampler"]["temperature"]), ("measurement_at_once", True, 0.6))

    def test_a_machine_that_stays_busy_measures_nothing_and_says_why(self):
        with mock.patch.object(index, "look_at_memory", lambda *_: {"outcome": None, "problem": "gave up after 30 minutes: another local model server or benchmark is running"}):
            self.assertEqual(self.speed(), (2, "capability index: nothing could be measured: gave up after 30 minutes: another local model server or benchmark is running\n"))
        self.assertFalse((self.work / "speed/speed-report.txt").exists())


for name in dir(ProbeTests):  # those are the class's above, not this one's
    if name.startswith("test_"):
        setattr(CommandTests, name, None)


class SetupIdentity(unittest.TestCase):
    """Two speed reports have one `setup_sha256` only where everything that makes them comparable is the same."""

    def report(self, sampler=None, library=None, card=False, server=None, model="b"):
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / "server"
            binary.write_bytes(b"inert")
            if library:
                (binary.parent / "libggml.dylib").write_bytes(library)
            request = {"model": {"sha256": model * 64}, "protocol": "reference_v1", "sampler": {"settings": sampler or {"temperature": 0.1}},
                       "server": {"binary": str(binary), "binary_sha256": "a" * 64, "gpu_layers": 99, "context_tokens": 40960, **({index.card_sampling.FIELD: True} if card else {}), **(server or {})}}
            return speed.report_of({"sha256": model * 64, "label": "m", "file": "m.gguf"}, MAC, request, "metal", {}, {})

    def test_the_sampler_the_libraries_and_where_it_samples_are_part_of_it(self):
        found = [self.report(**one)["setups"][0]["setup_sha256"] for one in ({}, {"sampler": {"temperature": 0.9}}, {"sampler": {"temperature": 0.1, "top_k": 50}}, {"library": b"one"}, {"library": b"two"}, {"card": True},
                                                                            {"server": {"context_tokens": 8192}}, {"server": {"kv_cache": {"k": "q8_0", "v": "q8_0"}}}, {"model": "c"})]
        self.assertEqual(len(set(found)), len(found))
        self.assertEqual(self.report()["setups"][0]["setup_sha256"], found[0])
        # A setting that is named with the value that it has when it is not named is no other sampler.
        self.assertEqual(self.report({"temperature": 0.1, "top_k": 0, "top_p": 1})["setups"][0]["setup_sha256"], found[0])

    def test_the_report_prints_the_sampler_and_where_it_ran(self):
        self.assertIn("\nSampler        temperature 0.1, repeat penalty 1.1, top k 50, on the processor\n", speed.text(self.report({"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1})))
        self.assertIn("\nSampler        temperature 0.1, asked for on the graphics card\n", speed.text(self.report(card=True)))
        self.assertIn("temperature 0.1, on the processor", speed.page(self.report()))


class RunSection(v01.Runs):
    def rows(self, *names, **more):
        folder = self.run_of(names[0], STABLE, "quick", **more)
        with index.working_by(STABLE):
            return folder, index.read_run(folder)

    def test_a_run_shows_its_own_speed_and_the_short_measurement_before_it_and_says_which_is_which(self):
        folder, summary = self.rows("run", notes={name: {"at_once_chosen": {"used": 4, "because": at_once.MEASURED, "memory": {}, "measurement": {
            "ceiling": 4, "words": "w", "tried": [{"at_once": count, "tokens_per_second": one} for count, one in READINGS.items() if count < 5]}}} for name in ("gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench")})
        ran = summary["speed"]
        self.assertEqual((ran["run"]["output_tokens"], ran["run"]["seconds"], ran["run"]["at_once"], ran["run"]["all_places_busy"]), (sum(map(speed.tokens_of, summary["components"])), 400.0, [4], None))
        self.assertEqual(ran["before"], {"one_at_a_time": 100.0, "several": [{"at_once": 4, "tokens_per_second": 210.0}]})
        self.assertRegex(ran["words"][0], r"^Over the run: [\d,.]+ tokens a second, 4 at once, thinking on \([\d,]+ tokens in 7 min\)$")
        self.assertEqual(ran["words"][1], "In short bursts before it: 100 one at a time, 210 at 4 at once")
        with index.working_by(STABLE):
            text, page = index.text_report(summary), index.capability_index_html.page(summary)
        self.assertIn("\nSPEED     Of this setup, and no part of the index.\n          Over the run: ", text)
        self.assertIn("<h2>Speed</h2>", page)
        self.assertIn("<li>In short bursts before it: 100 one at a time, 210 at 4 at once.</li>", page)

    def test_a_measurement_that_only_ranks_the_numbers_gives_the_run_no_short_speed(self):
        cheap = {"temperature": 0.8, "top_k": 40}
        for number, (extra, sent) in enumerate((({"readings_are": "to rank", "sampler": cheap}, None), ({"sampler": cheap}, {"temperature": 0.1}))):
            one = {"at_once_chosen": {"used": 4, "because": at_once.MEASURED, "memory": {}, "measurement": {"ceiling": 4, "words": "w", **extra, "tried": [{"at_once": 4, "tokens_per_second": 668.0}]}}}
            summary = self.rows("ranked%d" % number, notes={"gpqa_diamond": one})[1]
            found = speed.of_run({**summary, "setup": {**summary["setup"], "model": {**summary["setup"]["model"], **({"sampler_sent": sent} if sent else {})}}}, index.COMPONENTS)
            self.assertIsNone(found["before"])
            self.assertEqual(found["words"][1], "No short measurement before it: the one that chose the number at once only ranks the numbers, with a sampler of its own")

    def test_without_a_measurement_it_says_what_is_known_from_the_run_alone(self):
        self.assertEqual(self.rows("plain")[1]["speed"]["words"][1], "No short measurement before it")
        found = self.rows("busy", notes={"gpqa_diamond": {"at_once_chosen": {"used": 4, "because": "memory_estimate", "measurement": {"not_measured": "another local model server or benchmark is running"}}}})[1]
        self.assertEqual(found["speed"]["words"][1], "No short measurement before it: another local model server or benchmark is running")

    def test_one_queue_says_how_often_every_place_was_busy(self):
        summary = {"setup": {}, "one_queue": {"places": 8, "whole": {"seconds": 7200.0, "output_tokens": 1_900_000}, "full": {"seconds": 6120.0}},
                   "components": [{"component": name, "state": "complete", "output_tokens": 950_000, "wall_seconds": None, "one_queue": {"replies": 1}, "slots": 8} for name in ("gpqa_diamond", "ifbench")]}
        self.assertEqual(speed.of_run(summary, index.COMPONENTS)["words"][0], "Over the run: 264 tokens a second, 8 at once (1,900,000 tokens in 2.0 h). All places were busy 85% of the time")
        self.assertIsNone(speed.of_run({**summary, "setup": {"machines": [1, 2]}}, index.COMPONENTS))
        self.assertIsNone(speed.of_run({**summary, "components": []}, index.COMPONENTS))
        self.assertIn("Rough: the machine was shared", speed.of_run({**summary, "setup": {"shared_machine": True}}, index.COMPONENTS)["words"][0])


class EstimateTests(v01.Runs):
    PANELS = {"gpqa_diamond": "gpqa-diamond-50-v1", "ifbench": "ifbench-30-v1"}
    LIMITS = {"gpqa_diamond": [8192, 32768], "ifbench": [8192, 32768]}

    def run_on(self, name, machine, lengths=6000, label="m", mine=True, seconds=3000.0, before=None):
        def alter(report):
            for item in report["items"]:
                item["output_tokens"] = lengths
            report["summary"]["output_tokens"] = lengths * len(report["items"])
            if report.get("escalation"):
                report["escalation"].update(output_tokens=lengths * len(report["items"]), wall_seconds=seconds)
            report["attempts"] = [{"outcome": "finished", "wall_seconds": seconds}]
        folder = self.run_of(name, STABLE, "quick", components=tuple(self.PANELS), change=dict.fromkeys(self.PANELS, alter), label=label, machine=machine)
        with index.working_by(STABLE):
            summary = index.read_run(folder)
        if before:
            summary["speed"]["before"] = before
        return estimate.Run(folder, summary, estimate.where(machine, MAC), mine, summary["speed"]["run"])

    def expect(self, runs=(), readings=READINGS, count=8, holding=None):
        with index.working_by(STABLE):
            return estimate.expect(index, self.PANELS, self.LIMITS, True, count, list(runs), readings, holding or {})

    def test_which_machine_goes_by_what_it_says_of_itself(self):
        self.assertEqual([estimate.where({**MAC, **other}, MAC) for other in ({}, {"os": "28.0", "python": "4"}, {"memory_bytes": None}, {"memory_bytes": 32 << 30}, {"cpu_count": 8}, {"chip": "Apple M5 Max"}, {"system": "Linux"})],
                         [estimate.HERE] * 3 + [estimate.KIND] * 2 + [estimate.OTHER] * 2)
        card = {"system": "Linux", "chip": None, "gpus": [{"name": "RTX 4090"}], "cpu_count": 32, "memory_bytes": 64 << 30}
        self.assertEqual([estimate.where({**card, **other}, card) for other in ({}, {"cpu_count": 16}, {"gpus": [{"name": "RTX 4090"}] * 2}, {"gpus": [{"name": "RTX 5090"}]})], [estimate.HERE, estimate.KIND, estimate.OTHER, estimate.OTHER])

    def test_the_best_basis_is_taken_and_named(self):
        here, kind, other = (self.run_on(name, {**MAC, **change}) for name, change in (("here", {}), ("kind", {"memory_bytes": 32 << 30}), ("other", {"chip": "Apple M5 Max"})))
        for runs, readings, rests_on, words in (
                ([other, kind, here], READINGS, "run_on_matching_hardware", "from this model's run on matching hardware"), ([other, kind], READINGS, "run_on_the_same_kind", "from this model's run on the same kind of machine"),
                ([other], READINGS, "measurement_on_matching_hardware", "from the speed measured on matching hardware and how much this model wrote in an earlier run"), ([], READINGS, "measurement_on_matching_hardware", "No run of this model yet"),
                ([other], {}, "run_on_another_kind", "as on Apple M5 Max, where this model ran. It asked 4 at once then and this one asks 8. This is another kind of machine, so it can be far off"), ([], {}, "another_kind_and_model", "No speed was measured here, so it can be far off")):
            found = self.expect(runs, readings)
            self.assertEqual((found["rests_on"], words in found["words"]), (rests_on, True), found)
        with index.working_by(STABLE):  # agent tasks alone: their own limits say how long, and nothing here does
            self.assertIsNone(estimate.expect(index, {"terminal_bench": "terminal-bench-2.1:sample_12"}, {}, True, 1, [], READINGS, {}))

    def test_a_run_here_says_its_own_time_again(self):
        here = self.run_on("here", MAC)
        low, high = self.expect([here], {})["seconds"]
        self.assertTrue(low <= 6000.0 <= high and high - low < 1, (low, high))  # both benchmarks took 3,000 s, and all replies are of one length
        ran = here.speed["at_once"][-1]  # asked with another number then, both of them measured here
        self.assertAlmostEqual(self.expect([here], {ran: 100.0, 8: 150.0})["seconds"][1], 4000.0, delta=1)

    def test_every_question_counts_once_whatever_an_earlier_run_asked_twice(self):
        here = self.run_on("here", MAC, lengths=10000)
        self.assertEqual(speed.tokens_of(here.summary["components"][0]), 500000)
        with index.working_by(STABLE):
            self.assertEqual(estimate._written(index, here, "gpqa_diamond", 32768), (10000.0, 0.0))
            self.assertIsNone(estimate._written(index, here, "gpqa_diamond", 65536))  # its replies could not be as long as with that limit

    def test_a_run_with_thinking_the_other_way_does_not_say_how_much_this_one_writes(self):
        self.run_on("here", MAC)
        with index.working_by(STABLE):
            model = {"label": "m", "sha256": "2" * 64}
            self.assertEqual([one.mine for one in estimate.runs_beside(index, self.root, model, MAC)[0]], [True])
            with mock.patch.object(index, "PROTOCOL", "paired_v1"):
                self.assertEqual([one.mine for one in estimate.runs_beside(index, self.root, model, MAC)[0]], [False])

    def test_from_a_measurement_the_range_goes_from_every_place_busy_to_every_last_reply_alone(self):
        guess = 50 * 6000 + 30 * 11000
        low, high = self.expect()["seconds"]
        self.assertAlmostEqual(low, 0.3 * guess / 360, places=3)
        self.assertAlmostEqual(high, 2.1 * guess / 360 + 2 * 7 * 32768 / 360, places=3)
        self.assertIn("It can take longer", self.expect()["words"])
        # What the speed report measured with a long context held makes the slow end slower, and that sentence is not needed.
        held = self.expect(holding={"context_tokens": 8192, "one_at_a_time": 80.0, "at_once": 8, "together": 270.0})
        self.assertAlmostEqual(held["seconds"][1], high / 0.75, places=3)
        self.assertNotIn("It can take longer", held["words"])

    def test_a_run_of_another_model_here_says_how_much_of_the_measured_speed_a_run_keeps(self):
        other = self.run_on("other", MAC, label="another", mine=False)
        count = other.speed["at_once"][-1]
        other.summary["speed"]["before"] = {"several": [{"at_once": count, "tokens_per_second": 2 * other.speed["tokens_per_second"]}]}
        found = self.expect([other])
        self.assertAlmostEqual(found["seconds"][1], 2.1 * (50 * 6000 + 30 * 11000) / 360 / 0.5, places=3)
        self.assertNotIn("It can take longer", found["words"])

    def test_times_read_as_a_person_says_them(self):
        self.assertEqual([estimate.span(*pair) for pair in ((1500, 2400), (3000, 7560), (5400, 10800), (7200, 7210), (240, 420), (3700, 6000), (36000, 90000))],
                         ["25 to 40 min", "50 min to 2.1 h", "1.5 to 3 h", "2 h", "4 to 7 min", "1 to 1.7 h", "10 to 25 h"])


class OneAtATime(EstimateTests):
    """Work that runs one at a time takes as long whatever the number at once is, and a conversation has a second model in its time."""
    ALL = {"gpqa_diamond": "gpqa-diamond-100-v1", "mrcr": "mrcr-8needle-32k-48-v1", "tau2_retail": "tau2-retail-36-v1"}

    def of(self, names, count, runs=(), readings=None):
        with index.working_by(definition.load()):
            return estimate.expect(index, {name: self.ALL[name] for name in names}, dict.fromkeys(names, [8192]), False, count, list(runs), {1: 100.0, 4: 400.0, 8: 800.0} if readings is None else readings, {})

    def whole(self, slots=4):
        """A run of all three: GPQA at 4 at once in 1,000 s, MRCR in 2,000 s and the conversations in 9,000 s."""
        def alter(seconds):
            def change(report):
                for item in report["items"]:
                    item["output_tokens"] = 1000
                report["summary"]["output_tokens"] = 1000 * len(report["items"])
                report["attempts"] = [{"outcome": "finished", "wall_seconds": seconds}]
            return change
        folder = self.run_of("whole", definition.CURRENT, "standard", [8192], components=tuple(self.ALL), slots=slots, machine=MAC, label="m",
                             change={"gpqa_diamond": alter(1000.0), "mrcr": alter(2000.0), "tau2_retail": alter(9000.0)})
        summary = index.read_run(folder)
        return estimate.Run(folder, summary, estimate.HERE, True, summary["speed"]["run"])

    def test_the_number_at_once_changes_gpqa_and_not_what_runs_one_at_a_time(self):
        gpqa, mrcr = ([self.of([name], count)["seconds"][0] for count in (1, 8)] for name in ("gpqa_diamond", "mrcr"))
        self.assertAlmostEqual(gpqa[0] / gpqa[1], 8.0, places=6)
        self.assertEqual((round(mrcr[0], 6), mrcr[1]), (864.0, mrcr[0]))
        both = [self.of(["gpqa_diamond", "mrcr"], count)["seconds"][0] for count in (1, 8)]
        self.assertAlmostEqual(both[0] - both[1], gpqa[0] - gpqa[1], places=6)

    def test_conversations_are_left_out_in_words_until_a_run_has_measured_them(self):
        self.assertIsNone(self.of(["tau2_retail"], 8))
        found = self.of(["gpqa_diamond", "tau2_retail"], 8)
        self.assertEqual(found["seconds"], self.of(["gpqa_diamond"], 8)["seconds"])
        self.assertIn(". Without tau2 retail: the time of the second model that plays the customer is not known", found["words"])
        run = self.whole()
        for count in (1, 4, 8):  # with the customer's time in it, as that run took it
            self.assertAlmostEqual(self.of(["tau2_retail"], count, [run])["seconds"][1], 9000.0, places=3)

    def test_an_earlier_run_gives_each_kind_of_work_its_own_speed(self):
        run = self.whole()
        self.assertAlmostEqual(self.of(list(self.ALL), 4, [run])["seconds"][1], 12000.0, places=3)
        low, high = self.of(list(self.ALL), 8, [run])["seconds"]
        self.assertAlmostEqual(high, 500.0 + 2000.0 + 9000.0, places=3)

    def test_a_runs_speed_is_not_carried_to_another_number_at_once_without_a_word(self):
        run = self.whole()
        self.assertIn("scaled from 4 to 8 at once by the measurement on matching hardware", self.of(["gpqa_diamond"], 8, [run])["words"])
        self.assertNotIn("at once", self.of(["gpqa_diamond"], 4, [run])["words"])
        self.assertIn("It asked 4 at once then and this one asks 8, for which no speed is known, so it can be far off", self.of(["gpqa_diamond"], 8, [run], {})["words"])
        self.assertIn("It asked 4 at once then", self.of(["gpqa_diamond"], None, [run], {})["words"])
        # With 8 measured here and 4 not, that measurement is the better basis, with what this model wrote.
        found = self.of(["gpqa_diamond"], 8, [run], {1: 100.0, 8: 800.0})
        self.assertEqual((found["rests_on"], found["seconds"][0]), ("measurement_on_matching_hardware", 125.0))

    def test_without_a_speed_for_one_at_a_time_such_work_is_left_out_in_words(self):
        run = self.whole()
        rows = [one for one in run.summary["components"] if one["component"] == "gpqa_diamond"]
        found = self.of(["gpqa_diamond", "mrcr"], 4, [run._replace(summary={**run.summary, "components": rows})], {})
        self.assertAlmostEqual(found["seconds"][1], 1000.0, places=3)
        self.assertIn(". Without OpenAI MRCR: it runs one at a time, and how fast that is was not measured", found["words"])


for name in dir(EstimateTests):
    if name.startswith("test_"):
        setattr(OneAtATime, name, None)


class WhichFile(EstimateTests):
    """An earlier run says something about this model file only where both digests are known and are the same."""

    def planned(self, content=b"another file", digest=None):
        """The estimate's words of `plan` for a local m.gguf beside a run whose label is m. Nothing was ever measured here."""
        file = self.root / "m.gguf"
        file.write_bytes(content)
        out = io.StringIO()
        with mock.patch.object(index, "accelerator", lambda: "metal"), mock.patch.object(index, "machine", lambda kind: dict(MAC)), mock.patch.object(index.escalate, "mac_look", lambda: None), \
                mock.patch.object(lane, "default_cache", lambda: self.root / "empty"), mock.patch.object(index, "sha256_of", mock.Mock(side_effect=digest or index.sha256_of)) as self.hashed, contextlib.redirect_stdout(out):
            self.assertEqual(index.main(["plan", "--index", STABLE, "--model", str(file), "--label", "m", "--sampler", "temperature=0.6", "--sampler-source", made.CandidateFiveRunTests.SOURCE,
                                         "--components", ",".join(self.PANELS), "--output", str(self.root / "new")]), 0)
        return next(line for line in out.getvalue().splitlines() if line.startswith("Time "))

    def test_a_run_of_another_file_with_the_same_name_is_not_taken_for_this_one(self):
        self.run_on("prior", MAC)
        said = self.planned()
        self.assertNotIn("from this model's run", said)
        self.assertIn("An earlier run with this name was of another file, so it is not used", said)

    def test_the_same_file_is_and_its_digest_is_only_worked_out_where_a_run_could_match(self):
        self.planned()
        self.assertEqual(self.hashed.call_count, 0)
        self.run_on("prior", MAC)
        said = self.planned(digest=lambda path: "2" * 64)  # the made-up runs' own
        self.assertEqual((self.hashed.call_count, "from this model's run" in said, "An earlier run" in said), (1, True, False), said)

    def test_a_run_of_this_file_with_another_sampler_is_not_used(self):
        folder = self.run_on("prior", MAC).folder
        saved = json.loads((folder / "index-run.json").read_text())
        for temperature, used in ((0.6, True), (1.0, False)):
            saved["setup"]["model"]["sampler_sent"] = {**lane.NEUTRAL, **lane.OPEN, "temperature": temperature}
            (folder / "index-run.json").write_text(json.dumps(saved))
            said = self.planned(digest=lambda path: "2" * 64)
            self.assertEqual(("from this model's run" in said, "was asked with another sampler, so it is not used" in said), (used, not used), said)

    def test_without_both_digests_nothing_is_borrowed_and_it_says_so(self):
        folder = self.run_on("prior", MAC).folder
        unknown = "An earlier run with this name is not used, because nothing says that it was of the same file"

        def fails(path):
            raise OSError("cannot be read")
        said = self.planned(digest=fails)
        self.assertEqual(("from this model's run" in said, unknown in said), (False, True), said)
        saved = json.loads((folder / "index-run.json").read_text())
        del saved["setup"]["model"]["sha256"]
        with index.working_by(STABLE), mock.patch.object(index, "read_run", lambda folder: self.fail("it is not even read")):
            (folder / "index-run.json").write_text(json.dumps({**saved, "setup": {**saved["setup"], "machine": {**MAC, "chip": "Apple M5 Max"}}}))
            self.assertEqual(estimate.runs_beside(index, self.root, {"label": "m", "sha256": "2" * 64}, MAC), ([], unknown))


for name in dir(EstimateTests):
    if name.startswith("test_"):
        setattr(WhichFile, name, None)


class PlanTests(made.MadeUpRuns):
    BEFORE = json.loads((Path(__file__).parent / "fixtures/plan_before_details.json").read_text())  # what `plan` printed at 8f77651a, before it was short

    def setUp(self):
        super().setUp()
        self.kind = "metal"
        for target, name, value in ((index, "accelerator", lambda: self.kind), (index, "machine", lambda kind: dict(MAC)), (index.escalate, "mac_look", lambda: {"free": 9000.0, "others": 20000.0}),
                                    (index.escalate, "free_gpu_mib", lambda: None), (lane, "default_cache", lambda: self.root / "cache")):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def keep(self, model="spark-x2.6-4b", readings=READINGS, takes=True, **more):
        """A measurement of this model as a run leaves it."""
        folder, digest = self.root / "cache" / at_once.KEPT, index.MODELS[model]["sha256"]
        folder.mkdir(parents=True, exist_ok=True)
        sampler = lane.sampler({"protocol": index.PROTOCOL, "sampler": index.MODELS[model]["sampler"]})
        key = {"version": at_once.VERSION, "model_sha256": digest, "sampler": sampler, "machine": {name: value for name, value in MAC.items() if name != "python"}}
        at_once._place(folder, key).write_text(json.dumps({**more, "key": key, "readings": {str(count): [one] for count, one in readings.items()}, "seconds": 1, "measured": "2026-12-28T00:00:00Z"}))
        if takes:
            (folder / (index.TAKES % digest[:32])).write_text(json.dumps({"cache_mib_per_token": 0.01, "other_mib": 3000.0, "working_set_mib": 27648.0, "processor_mib": 0.0}))

    def test_the_default_is_short_and_nothing_that_it_said_before_is_lost(self):
        for case in self.BEFORE:
            self.kind = case["accelerator"]
            words = ("plan", *case["words"], "--output", "/nowhere/runs/new")
            code, short = self.said(*words)
            self.assertLessEqual(len(short.splitlines()), 12, short)
            self.assertEqual((code, short.splitlines()[-1]), (0, "Everything else that is known: the same line with --details"))
            code, details = self.said(*words, "--details")
            self.assertEqual(code, 0)
            left = details.splitlines()
            for line in case["lines"]:
                line = line.replace("No time estimate for this run. ", "")  # there is one now, further up
                self.assertIn(line, left)
                left.remove(line)
            self.assertLessEqual(set(short.splitlines()[:-1]), set(details.splitlines()))

    def test_the_answer_with_a_measurement_and_without_one(self):
        words = ("plan", "--index", STABLE, "--model", "spark-x2.6-4b", "--output", self.root / "runs/new")
        told = [line.split(None, 1) for line in self.said(*words)[1].splitlines()]
        told = {line[0]: line[1] for line in told}
        self.assertEqual(told["At"], "once   as many as this Mac's free memory holds when the run starts, at most 16. It first measures which number is fastest")
        self.assertRegex(told["Time"], r"^about \d.* on one RTX 4090.*No speed was measured here, so it can be far off\. `infergrade capability-index speed` measures")
        self.keep()
        said = self.said(*words)[1]
        self.assertIn("\nAt once   8, the fastest measured on matching hardware. Memory holds 12 now, so the run first tries 12 too. Other programs hold 19.5 GB. With them closed about 16 would fit\n", said)
        self.assertIn("\nTime      about 15 min to 2.4 h, from the speed measured on matching hardware. No run of this model yet, so how much it writes is a guess. It can take longer, as long replies are slower than this short measurement\n", said)
        self.assertIn("\nAt once   3, as given\n", self.said(*words, "--slots", "3")[1])
        with mock.patch.object(index.escalate, "mac_look", lambda: {"free": 4000.0, "others": 20000.0}):
            self.assertIn("\nAt once   1: memory holds no more now. Other programs hold 19.5 GB. With them closed about 16 would fit\n", self.said(*words)[1])

    def test_a_ranking_chooses_the_number_and_gives_no_time(self):
        self.keep(readings_are="to rank")
        said = self.said("plan", "--index", STABLE, "--model", "spark-x2.6-4b", "--output", self.root / "runs/new")[1]
        self.assertIn("\nAt once   8, the fastest measured on matching hardware", said)
        self.assertIn("No speed was measured here", said)
        # The speed report's own readings with the run's sampler are speeds.
        folder, model = self.root / "cache" / speed.KEPT, index.MODELS["spark-x2.6-4b"]
        folder.mkdir()
        key = {"version": speed.PROBE, "model_sha256": model["sha256"], "machine": MAC, "sampler": lane.sampler({"protocol": index.PROTOCOL, "sampler": model["sampler"]})}
        (folder / "one.json").write_text(json.dumps({"key": key, "found": {"reading": [1], "holding": None, "writing": {"1": 60.0, "8": 200.0}, "measured": "2026-12-28"}}))
        said = self.said("plan", "--index", STABLE, "--model", "spark-x2.6-4b", "--output", self.root / "runs/new")[1]
        self.assertIn("from the speed measured on matching hardware", said)

    def test_a_file_named_by_its_path_finds_its_own_measurement(self):
        file = self.root / "My-Model.gguf"
        words = ",".join("%s=%s" % one for one in index.MODELS["spark-x2.6-4b"]["sampler"]["settings"].items())
        file.write_bytes(b"gguf")
        with mock.patch.dict(index.MODELS, {"spark-x2.6-4b": {**index.MODELS["spark-x2.6-4b"], "sha256": index.sha256_of(file)}}):
            self.keep()
        said = self.said("plan", "--model", file, "--sampler", words, "--sampler-source", made.CandidateFiveRunTests.SOURCE)[1]
        self.assertIn("the fastest measured on matching hardware", said)
        self.assertIn("from the speed measured on matching hardware", said)

    def test_agent_tasks_are_said_to_be_outside_the_time(self):
        self.kind = "cuda"
        with mock.patch.object(index.platform, "system", return_value="Linux"), mock.patch.object(index.platform, "machine", return_value="x86_64"):
            said = self.said("plan", "--model", "spark-x2.6-4b", "--extension", "terminal-bench-2.1:sample_12")[1]
        self.assertRegex(said, r"\nTime      about .*Without Terminal-Bench 2\.1, which can take up to \d+ h more\n")


if __name__ == "__main__":
    unittest.main()
