"""What a report shows of how its run was asked, and how long a question took. With files as the lane and its server leave them: no model or server runs here."""
from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
from infergrade import capability_index_batches as batches  # noqa: E402
from infergrade import capability_index_evidence as evidence  # noqa: E402
from infergrade import capability_index_job as index_job  # noqa: E402
from infergrade import llama_cpp_builds  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_queue as queue  # noqa: E402
import test_capability_index_v01 as v01  # noqa: E402
import test_capability_index_v01_stable_ids as stable  # noqa: E402

BUILD = "b13368-7b923e60a"
SHARED = v01.FIRST
SOURCE = "https://huggingface.co/some/model/blob/%s/README.md" % ("a" * 40)


def log_of(k="f16", v="f16", caches=1, loaded=True):
    """What llama-server b13368 writes while it loads, and then of a reply. A model with two kinds of layers has two caches."""
    line = "0.00.284.356 I llama_kv_cache: size =  480.00 MiB ( 40960 cells,   6 layers,  1/1 seqs), K (%s):  240.00 MiB, V (%s):  240.00 MiB\n" % (k, v)
    return (line * caches + ("0.00.360.037 I srv  server_run_i: model loaded\n" if loaded else "") + "0.07.399.298 I slot print_timing: id  0 | task 0 |        eval time =    2695.80 ms /   256 tokens\n").encode()


CHAIN = "logits -> penalties -> ?dry -> top-k -> temp-ext -> dist"


def attempt(context=40960, start=0, build=BUILD, asked=True, **server):
    return {"asked": asked, "number": 1, "server": {"context_tokens_per_slot": context, "build": build, "thinking_switch": True, lane.PRODUCTION: True, **server}, "server_log_start": start,
            "server_logged": {"generations": 1, "sampler_chains": [CHAIN], "samplers": [{"temperature": 0.6}]}}


class TheServersOwnWord(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def left(self, log, attempts, at=""):
        folder = self.folder / at
        (folder / "private").mkdir(parents=True, exist_ok=True)
        (folder / "private/server.log").write_bytes(log)
        (folder / "run.json").write_text(json.dumps({"attempts": attempts}))

    def shown(self, *names):
        found = evidence.server_of(self.folder, dict())
        return {name: found[name] for name in names or ("context_tokens", "kv_cache", "build")}

    def test_the_context_the_types_and_the_build_are_what_the_server_reported(self):
        self.left(log_of(caches=2), [attempt()])
        self.assertEqual(self.shown(), {"context_tokens": 40960, "kv_cache": {"k": "f16", "v": "f16"}, "build": BUILD})
        self.left(log_of("q8_0", "q4_0"), [attempt(8192)])
        self.assertEqual(self.shown(), {"context_tokens": 8192, "kv_cache": {"k": "q8_0", "v": "q4_0"}, "build": BUILD})

    def test_what_the_files_do_not_show_is_null_and_never_the_usual_value(self):
        nothing = {"context_tokens": None, "kv_cache": None, "build": None}
        self.assertEqual(self.shown(), nothing)  # no folder
        self.left(b"another build writes other words\n", [attempt(None)])
        self.assertEqual(self.shown(), {**nothing, "build": BUILD})
        self.left(log_of(), [attempt(asked=False)])  # this server was asked nothing
        self.assertEqual(self.shown(), nothing)
        (self.folder / "private/server.log").unlink()
        self.left(log_of(), [attempt()])
        (self.folder / "private/server.log").unlink()  # a copy of a run can come without its log
        self.assertEqual(self.shown(), {**nothing, "context_tokens": 40960, "build": BUILD})

    def test_a_run_that_was_continued_has_to_show_the_same_each_time(self):
        first = log_of()
        for second, begun, found in ((log_of(), attempt(start=len(first)), (40960, {"k": "f16", "v": "f16"}, BUILD)), (log_of("q8_0"), attempt(start=len(first)), (40960, None, BUILD)),
                                     (log_of(), attempt(20480, len(first), "b1-other"), (None, {"k": "f16", "v": "f16"}, None)), (log_of("q8_0"), attempt(1, len(first), asked=False), (40960, {"k": "f16", "v": "f16"}, BUILD))):
            self.left(first + second, [attempt(), begun])
            self.assertEqual(tuple(self.shown().values()), found)

    def test_with_a_second_reply_limit_the_context_is_the_last_ones(self):
        self.left(b"", [])
        for limit, context in ((8192, 16384), (32768, 40960)):
            self.left(log_of(), [attempt(context)], "%s/%d" % (index.escalate.RUNGS, limit))
        self.assertEqual(self.shown()["context_tokens"], 40960)

    def test_only_the_beginning_of_a_long_log_is_read(self):
        self.left(log_of() + b"x" * 2**22 + log_of("q8_0"), [attempt()])
        with mock.patch.object(evidence, "MOST_LOAD_BYTES", 2**21):
            self.assertEqual(self.shown()["kv_cache"], {"k": "f16", "v": "f16"})

    def test_the_setup_says_a_thing_only_where_every_benchmark_shows_it(self):
        def row(name, context=40960, cache=("f16", "f16"), build=BUILD, program="1" * 64, beside="5" * 64):
            return {"component": name, "server": {"sampling": {"ran_on": "processor", "chains": [CHAIN], "settings": {}}, "reasoning": None, "server_sha256": program, "beside_binary_sha256": beside, "context_tokens": context, "kv_cache": cache and dict(zip("kv", cache)), "build": build}, "harness": None}
        own = "llama-cpp-b13368-macos-aarch64-metal"
        setup = {"runtime": own, "server_sha256": "1" * 64, "server_expected": {"runtime": own, "archive_sha256": "4" * 64, "server_sha256": "1" * 64, "beside_binary_sha256": "5" * 64}, "server_archive_sha256": "4" * 64}
        found = evidence.of_setup(setup, [row("a"), row("b", 8192), {"component": "not asked"}])
        self.assertEqual((found["context_tokens"], found["kv_cache"], found["server_build"]["pinned"], "server_expected" in found), ({"a": 40960, "b": 8192}, {"k": "f16", "v": "f16"}, True, False))
        self.assertEqual(found["server_build"], {"expected": setup["server_expected"], "ran": {"runtime": own, "archive_sha256": "4" * 64, "server_sha256": "1" * 64, "beside_binary_sha256": "5" * 64, "build": BUILD}, "pinned": True})
        self.assertEqual(evidence.of_setup(setup, [row("a"), row("b", None, None)])["context_tokens"], {"a": 40960})
        self.assertIsNone(evidence.of_setup(setup, [row("a"), row("b", None, None)])["kv_cache"])
        apart = evidence.of_setup(setup, [row("a"), row("b", cache=("q8_0", "f16"))])  # then it stands for each benchmark
        self.assertEqual((apart["kv_cache"], apart["kv_cache_by_benchmark"]), (None, {"a": {"k": "f16", "v": "f16"}, "b": {"k": "q8_0", "v": "f16"}}))
        self.assertIn(("KV cache", "a: keys f16, values f16; b: keys q8_0, values f16"), evidence.setup_rows(apart, str))
        two = evidence.of_setup(setup, [row("a"), row("b", beside="6" * 64)])["server_build"]
        self.assertEqual((two["ran"]["beside_binary_sha256"], two["ran"]["runtime"], two["pinned"]), (None, evidence.IN_NO_TABLE, False))
        # What ran is what the digests say, whatever name the run was given.
        self.assertTrue(evidence.of_setup({**setup, "runtime": "llama-cpp-b11429-macos-aarch64-metal"}, [row("a")])["server_build"]["pinned"])
        for given, name in ((own, evidence.IN_NO_TABLE), (batches.CUSTOM_SERVER, batches.CUSTOM_SERVER)):
            build = evidence.of_setup({**setup, "runtime": given}, [row("a", program="9" * 64)])["server_build"]
            self.assertEqual((build["ran"]["runtime"], build["pinned"]), (name, False))
        self.assertIsNone(evidence.of_setup({**setup, "server_expected": None}, [row("a")])["server_build"]["pinned"])
        self.assertFalse(evidence.of_setup(setup, [row("a", build="b11429-0123456")])["server_build"]["pinned"])  # the server says that it is another
        self.assertIsNone(evidence.of_setup(setup, [])["server_build"]["pinned"])


    def test_where_it_sampled_and_with_which_chain_is_what_the_log_says_of_its_replies(self):
        def sampled(*chains, settings=({"temperature": 0.6},)):
            return evidence._sampled({"attempts": [{"asked": True, "server_logged": {"sampler_chains": [chain], "samplers": list(settings)}} for chain in chains] + [{"asked": False, "server_logged": {"sampler_chains": ["x -> +y"]}}]})
        self.assertEqual(sampled(CHAIN), {"ran_on": "processor", "chains": [CHAIN], "settings": {"temperature": 0.6},
                                          "servers": [{"attempt": None, "replies": None, "ran_on": "processor", "chains": [CHAIN], "settings": [{"temperature": 0.6}]}]})
        card = "logits -> ?penalties -> +top-p -> +temp-ext -> +dist"
        self.assertEqual((sampled(card)["ran_on"], sampled("logits -> +top-p -> temp-ext -> dist")["ran_on"], sampled(card, CHAIN)["ran_on"], len(sampled(card, CHAIN)["chains"])), ("card", "both", "both", 2))
        self.assertIsNone(sampled(CHAIN, settings=({"temperature": 0.6}, {"temperature": 1.0}))["settings"])
        self.assertEqual(sampled(), {"ran_on": None, "chains": [], "settings": None, "servers": []})
        self.assertEqual([one["ran_on"] for one in sampled(card, CHAIN)["servers"]], ["card", "processor"])  # each server that was asked, as it was

    def test_each_kind_of_proof_and_what_is_none(self):
        asked = {lane.PRODUCTION: True}  # a request as the harness sends it rendered the selected prompt
        def level(confirmed, against, because):
            return {**asked, lane.EFFORT_CONFIRMED: confirmed, lane.EFFORT_PROOF: {"against": against, "because": because}}
        two, marker = level(True, "low", "another_documented_level_renders_otherwise"), level(True, None, "the_declared_marker_is_in_the_prompt")
        for name, servers, said in (
                ("high", [two], (True, "two_documented_levels", "low", "another_documented_level_renders_otherwise")), ("high", [marker], (True, "declared_marker", None, "the_declared_marker_is_in_the_prompt")),
                ("high", [level(None, None, "no_other_level_is_documented")], (None, None, None, "no_other_level_is_documented")),
                ("high", [{**asked, lane.EFFORT_CONFIRMED: True}], (None, None, None, evidence.NOT_SHOWN)),  # the word of a version whose check took a refusal for proof
                ("high", [two, {}], (None, None, None, evidence.NOT_SHOWN)), ("high", [], (None, None, None, evidence.NOT_SHOWN)),
                ("on", [{**asked, "thinking_switch": True}], (True, "on_against_off", "off", "on_and_off_render_differently")), ("off", [{**asked, "thinking_switch": True}], (True, "on_against_off", "on", "on_and_off_render_differently")),
                ("on", [{"thinking_switch": True}], (None, None, None, "the_benchmarks_requests_were_not_rendered")), ("on", [{"thinking_switch": True, lane.PRODUCTION: False}], (False, None, None, "the_benchmarks_requests_render_another_prompt")),
                ("on", [{**asked, "thinking_switch": False}], (False, None, None, "on_and_off_render_alike")), ("on", [{**asked, "thinking_switch": None}], (None, None, None, evidence.NOT_SHOWN)),
                (batches.ALWAYS, [{**asked, lane.FIXED_SHOWN: True}], (None, "fixed_mode", None, evidence.AS_EXPECTED)), (batches.NO_THINKING, [{lane.FIXED_SHOWN: False}], (False, None, None, "another_prompt_than_the_fixed_mode_has")),
                (batches.NO_THINKING, [asked], (None, None, None, "no_fixed_mode_is_declared")), (batches.NO_THINKING, [{**asked, lane.FIXED_SHOWN: None}], (None, None, None, evidence.NOT_SHOWN)), (batches.TEMPLATES_OWN, [{**asked, "thinking_switch": True}], (True, "on_against_off", "off", "on_and_off_render_differently")),
                (batches.TEMPLATES_OWN, [{**asked, "thinking_switch": False}], (None, None, None, "its_levels_are_not_declared"))):
            with self.subTest((name, servers)):
                found = evidence._confirmed(servers, name)
                self.assertEqual(name == batches.TEMPLATES_OWN, found.pop("template", None) is not None)
                self.assertEqual(tuple(found.values()), (*said, None))

    def test_a_kind_stands_only_where_every_start_and_every_row_has_it_in_whatever_order(self):
        asked = {lane.PRODUCTION: True}
        proof = lambda against, because: {**asked, lane.EFFORT_CONFIRMED: True, lane.EFFORT_PROOF: {"against": against, "because": because}}  # noqa: E731
        kinds = {"two_documented_levels": ("high", proof("low", "another_documented_level_renders_otherwise"), {**asked}),
                 "declared_marker": ("high", proof(None, "the_declared_marker_is_in_the_prompt"), {**asked}),
                 "on_against_off": ("on", {**asked, "thinking_switch": True}, {**asked, "thinking_switch": None}),
                 "fixed_mode": (batches.ALWAYS, {**asked, lane.FIXED_SHOWN: True}, {**asked})}
        counts = {"questions": 2, "as_rendered": 2, "told_apart": 2}
        for kind, (level, good, missing) in kinds.items():
            whole = (None if kind == "fixed_mode" else True, kind)
            def said(starts, prompts=counts, answered=2):
                found = evidence._confirmed(starts, level, prompts, answered)  # noqa: B023 - called here and now
                return found["confirmed"], found["kind"]
            self.assertEqual((said([good]), said([good, good])), (whole, whole), kind)
            for bad, confirmed in ((missing, None), ({**good, lane.PRODUCTION: None}, None), ({**good, lane.PRODUCTION: False}, False), ({key: value for key, value in good.items() if key != lane.PRODUCTION}, None)):
                rows = [evidence._confirmed([one], level, counts, 2) for one in (good, bad)]
                for order in (1, -1):
                    with self.subTest((kind, bad, order)):
                        self.assertEqual(said([good, bad][::order]), (confirmed, None))
                        run = evidence._whole(rows[::order], True)
                        self.assertEqual((run["confirmed"], run["kind"]), (confirmed, None))
                self.assertEqual(evidence._confirmed([good, bad], level, counts, 2), evidence._confirmed([bad, good], level, counts, 2))
                self.assertEqual(evidence._whole(rows, True), evidence._whole(rows[::-1], True))
            for prompts, answered, confirmed in ((None, 2, None), ({**counts, "questions": 1, "as_rendered": 1}, 2, None), ({**counts, "as_rendered": 1}, 2, False)):
                self.assertEqual(said([good], prompts, answered), (confirmed, None), (kind, prompts))
        # Several things that speak against it: always the same one is named, a contradiction before a gap.
        starts = [{}, {**asked, "thinking_switch": False}, {"thinking_switch": True}, {**asked, "thinking_switch": True}]
        self.assertEqual({json.dumps(evidence._confirmed([starts[place] for place in order], "on", counts, 2)) for order in __import__("itertools").permutations(range(4))}, {
            json.dumps({"confirmed": False, "kind": None, "against": None, "because": "on_and_off_render_alike", "prompts": counts})})

    def test_the_questions_themselves_have_to_have_been_asked_that_way(self):
        on = [{lane.PRODUCTION: True, "thinking_switch": True}]
        for prompts, confirmed, because in (({"questions": 50, "as_rendered": 50, "told_apart": 50}, True, "on_and_off_render_differently"), (None, None, "not_every_saved_answer_was_checked"), ({"questions": 49, "as_rendered": 49, "told_apart": 49}, None, "not_every_saved_answer_was_checked"),
                                            ({"questions": 99, "as_rendered": 99, "told_apart": 99}, None, "not_every_saved_answer_was_checked"),
                                            ({"questions": 50, "as_rendered": 49, "told_apart": 50}, False, "a_question_reached_the_model_as_another_prompt"), ({"questions": 50, "as_rendered": 50, "told_apart": 0}, None, "no_question_tells_on_from_off")):
            found = evidence._confirmed(on, "on", prompts, 50)
            self.assertEqual((found["confirmed"], found["because"], found["prompts"]), (confirmed, because, prompts))
        self.assertIs(evidence._confirmed(on, "on")["confirmed"], True)  # a conversation, whose requests are shown by their form alone

    def test_what_an_entry_declares_shows_nothing_on_another_build(self):
        def said(confirmed, kind=None, prompts=None):
            return {"confirmed": confirmed, "kind": kind, "against": None, "because": str(confirmed), "prompts": prompts}
        yes, no, gap = said(True, "on_against_off", {"questions": 3, "as_rendered": 3, "told_apart": 3}), said(False), said(None)
        self.assertEqual([evidence._whole(rows, True)["confirmed"] for rows in ([yes, yes], [yes, gap], [gap, no, yes], [])], [True, None, False, None])
        self.assertEqual(evidence._whole([yes, yes, said(True, "on_against_off")], True)["prompts"], {"questions": 6, "as_rendered": 6, "told_apart": 6})
        for kind, confirmed in (("declared_marker", True), ("fixed_mode", None)):
            self.assertEqual([evidence._whole([said(confirmed, kind)], pinned)["kind"] for pinned in (True, False, None)], [kind, None, None])
            self.assertIsNone(evidence._whole([said(confirmed, kind)], False)["confirmed"])
        self.assertEqual(evidence._whole([yes], None)["kind"], "on_against_off")

    def test_an_entry_can_declare_a_marker_or_a_fixed_mode_and_nothing_else(self):
        digest = {"template_sha256": "0" * 64, "source": SOURCE}
        marker, fixed = {"text": "Effort: high", **digest}, {"mode": "thinks", "render_sha256": "1" * 64, **digest}
        def model(**more):
            return {"label": "m", "sampler": index.MODELS["lfm3-1.7b"]["sampler"], "reasoning": {"source": SOURCE, **more}}
        single = index.asked_to_think(model(switch=True, levels=["high"], marker=marker), None)["thinking"]
        self.assertEqual((single["level"], single["expected"]), ("high", {"marker": "Effort: high", "template_sha256": "0" * 64}))
        always = index.asked_to_think(model(switch=False, levels=[], fixed=fixed), None)["thinking"]
        self.assertEqual((always["level"], always["expected"], always["server"]), (batches.ALWAYS, {"render_sha256": "1" * 64, "template_sha256": "0" * 64}, []))
        self.assertEqual(index.asked_to_think(model(switch=False, levels=[], fixed={**fixed, "mode": "does_not_think"}), None)["thinking"]["level"], batches.NO_THINKING)
        with self.assertRaisesRegex(index.IndexError_, "always thinks, so there is nothing to turn off"):
            index.asked_to_think(model(switch=False, levels=[], fixed=fixed), "off")
        for wrong in ({"switch": True, "levels": ["low", "high"], "marker": marker}, {"switch": True, "levels": [], "fixed": fixed}, {"switch": False, "levels": [], "marker": marker}, {"switch": True, "levels": ["high"], "marker": {"text": "x"}},
                      {"switch": False, "levels": [], "fixed": {**fixed, "mode": "maybe"}}, {"switch": True, "levels": ["high"], "marker": {**marker, "source": "a card"}}):
            self.assertRegex(index.reasoning_problem({"source": SOURCE, **wrong}) or "", r"reasoning\.(marker|fixed) is for a model")
        for name, one in index.MODELS.items():  # two levels or a switch. Flint has neither, and says nothing until its one prompt was read from the server
            if name.startswith("flint-"):
                self.assertNotIn("reasoning", one)
                continue
            self.assertFalse({"marker", "fixed"} & set(one["reasoning"]), name)
            self.assertTrue(len(one["reasoning"]["levels"]) > 1 or one["reasoning"]["switch"] and not one["reasoning"]["levels"], name)


    def test_nobody_waits_zero_seconds_or_less(self):
        for waited, words in (([0.0, 0.0, 8.5], "before that half did not wait, and one waited 8.5 s"), ([0.0, 2.0, 8.5], "before that half waited 2.0 s or less, and one waited 8.5 s"), ([0.0] * 3, None)):
            figures = evidence._figures("question", [10.0, 11.0, 12.0], waited, 8, evidence.DOOR, "")
            said = evidence.time_rows({"components": [{"name": "X", "time_per_task": figures}]})[0][2]
            self.assertIn(words or "8 at once", said)
            self.assertEqual("wait" in said, bool(words))

    def test_what_told_apart_counts_is_said(self):
        for kind, against, apart, words in (("two_documented_levels", "low", 0, "That number is the same at low effort, so it is the prompt itself that shows the level"), ("on_against_off", "off", 3, "All of them would have another number with thinking off"),
                                            ("on_against_off", "off", 2, "2 of them would have another number with thinking off"), ("declared_marker", None, 0, None)):
            setup = {"reasoning": {"level": "high"}, "reasoning_confirmed": {"confirmed": True, "kind": kind, "against": against, "because": "", "prompts": {"questions": 3, "as_rendered": 3, "told_apart": apart}}}
            said = evidence._confirmed_words(setup)
            self.assertIn("All 3 questions reached the model as it renders them", said)
            self.assertTrue(said.endswith("by the number of tokens. " + words if words else "as it renders them"), said)

    def test_two_builds_with_one_program_are_told_apart_by_what_lies_beside_it(self):
        """By Runner's table of builds, in the words that it has: `server_sha256` and `beside_server_sha256` of each archive."""
        table = {"current": "b13714", "builds": {"b13714": {"archives": {"metal": {"server_sha256": "1" * 64, "beside_server_sha256": "7" * 64}}}, "b13368": {"archives": {
            "metal": {"server_sha256": "1" * 64, "beside_server_sha256": "5" * 64}, "cuda": {"server_sha256": "2" * 64, "beside_server_sha256": "8" * 64}}}}}
        (self.folder / "runtime").mkdir()
        (self.folder / llama_cpp_builds.TABLE).write_text(json.dumps(table))
        with mock.patch.object(llama_cpp_builds, "runner_root", lambda: self.folder):
            found = llama_cpp_builds.every_pair()
            self.assertEqual([found[pair] for pair in (("1" * 64, "7" * 64), ("1" * 64, "5" * 64), ("2" * 64, "8" * 64))], ["llama-cpp-b13714-macos-aarch64-metal", "llama-cpp-b13368-macos-aarch64-metal", "llama-cpp-b13368-glibc228-x86_64-cuda"])
            row = {"server_sha256": "1" * 64, "beside_binary_sha256": "5" * 64, "build": BUILD}
            self.assertEqual(evidence._server_build({"runtime": batches.CUSTOM_SERVER}, [row])["ran"]["runtime"], "llama-cpp-b13368-macos-aarch64-metal")  # a pinned build that was given by hand
        self.assertLessEqual({index.RUNTIMES["metal"], "llama-cpp-b13368-macos-aarch64-metal"}, set(llama_cpp_builds.every_pair().values()))  # Runner's own table


class HowLongATaskTakes(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def test_half_and_nine_in_ten(self):
        self.assertEqual(evidence.spread([float(one) for one in range(1, 31)]), {"median_seconds": 15.5, "p90_seconds": 27.0, "longest_seconds": 30.0})
        self.assertEqual(evidence.spread([5.0]), dict.fromkeys(("median_seconds", "p90_seconds", "longest_seconds"), 5.0))
        # A time that is missing ranks as the longest, and no figure is made from it.
        self.assertEqual(evidence.spread([1.0, 2.0, None]), {"median_seconds": 2.0, "p90_seconds": None, "longest_seconds": None})
        self.assertEqual(evidence.spread([]), dict.fromkeys(("median_seconds", "p90_seconds", "longest_seconds")))

    def times(self, items, unit="question", at_once=1, agent=False, panel="gpqa-diamond-50-v1", **more):
        return evidence.task_times(self.folder, {"items": items, "identity": {"panel_id": panel, **more.pop("identity", {})}, **more}, unit, agent, at_once)

    def test_by_itself_a_question_is_timed_by_the_benchmarks_tool(self):
        found = self.times([{"output_tokens": 9, "seconds": one} for one in (2.0, 4.0, 3.0)] + [{"status": "missing"}], at_once=4)["figures"]
        self.assertEqual((found["median_seconds"], found["timed"], found["without_a_time"], found["at_once"], found["waited"], found["clock"]), (3.0, 3, 0, 4, None, evidence.HARNESS))
        self.assertIsNone(self.times([{"output_tokens": 9}]))  # no time at all
        self.assertEqual(self.times([{"output_tokens": 9, "seconds": 2.0}, {"output_tokens": 9, "seconds": None}])["figures"]["without_a_time"], 1)

    def test_in_a_queue_the_wait_at_the_door_is_apart(self):
        (self.folder / "private").mkdir()
        rows = [{"server": 0}] + [{"at_server": 0, "began": 100.0 + waited, "ended": 100.0 + waited + took, "waited": waited, "prompt_n": 7, "n": 5, "ms": 1.0} for waited, took in ((0.0, 10.0), (0.0, 12.0), (8.5, 11.0))]
        (self.folder / "private" / queue.RECORD).write_text("".join(json.dumps(row) + "\n" for row in rows))
        items = [{"input_tokens": 7, "output_tokens": 5, "seconds": one} for one in (10.0, 12.0, 19.5)]  # the tool's clock holds the wait too
        found = self.times(items, at_once=2, identity={queue.FIELD: True})["figures"]
        self.assertEqual((found["median_seconds"], found["longest_seconds"], found["waited"], found["clock"]), (11.0, 12.0, {"median_seconds": 0.0, "p90_seconds": 8.5, "longest_seconds": 8.5}, evidence.DOOR))
        self.assertEqual(self.times([*items, items[0]], identity={queue.FIELD: True})["figures"]["without_a_time"], 1)  # an answer that the door has no record of

    def door(self, *records):
        (self.folder / "private").mkdir(exist_ok=True)
        (self.folder / "private" / queue.RECORD).write_text("".join(json.dumps({"at_server": 0, "began": 0, "ended": took, "waited": waited, "prompt_n": read, "n": wrote, "ms": 1.0}) + "\n" for read, wrote, took, waited in records))

    def test_a_reply_that_the_harness_never_saved_is_in_no_figure(self):
        items = [{"input_tokens": 7, "output_tokens": 4}, {"input_tokens": 9, "output_tokens": 6}]
        for extra in ((7, 5, 110.0, 90.0), (8, 4, 110.0, 90.0)):  # another length of the reply, or of the question: nobody's
            for place in range(3):
                records = [(7, 4, 10.0, 0.0), (9, 6, 12.0, 1.0)]
                records.insert(place, extra)
                self.door(*records)
                found = self.times(items, identity={queue.FIELD: True})["figures"]
                self.assertEqual((found["timed"], found["median_seconds"], found["longest_seconds"], found["waited"]["longest_seconds"], found["left_out"], found["withheld"]), (2, 11.0, 12.0, 1.0, 1, None))
        self.door((7, 4, 10.0, 0.0), (7, 4, 110.0, 0.0), (9, 6, 12.0, 0.0))  # the same question answered twice at one length: which was saved?
        found = self.times(items, identity={queue.FIELD: True})
        self.assertEqual((found["figures"]["timed"], found["figures"]["without_a_time"], found["figures"]["median_seconds"], found["figures"]["withheld"]), (0, 2, None, evidence.WITHHELD))
        # The reviewer's case: records without the length of the question, two answers of one length and three records.
        for records, median, longest in (([(None, 4, 10, 0), (None, 4, 12, 0)], 11.0, 12.0), ([(None, 4, 10, 0), (None, 4, 12, 0), (None, 4, 110, 0)], None, None)):
            self.door(*records)
            found = self.times([{"output_tokens": 4}] * 2, identity={queue.FIELD: True})["figures"]
            self.assertEqual((found["median_seconds"], found["longest_seconds"], bool(found["withheld"])), (median, longest, median is None))

    def test_a_run_with_a_figure_withheld_has_none_of_its_own_and_says_why(self):
        self.door((7, 4, 10.0, 0.0), (7, 4, 110.0, 0.0))
        one = self.times([{"input_tokens": 7, "output_tokens": 4}], identity={queue.FIELD: True})
        other = self.times([{"output_tokens": 9, "seconds": 3.0}])
        rows = [{"component": name, "name": name, "time_per_task": held["figures"]} for name, held in (("a", one), ("b", other))]
        whole = evidence.of_run(rows, {"a": one, "b": other})
        self.assertEqual((whole["median_seconds"], whole["timed"], whole["without_a_time"], whole["withheld"]), (None, 0, 2, evidence.A_ROW_WITHHELD))
        lines = evidence.time_lines({"components": rows, "time_per_task": whole})
        self.assertIn("1 question, not given: more replies than saved answers and nothing tells them apart", lines[3])
        self.assertIn("2 questions, not given: a benchmark of the run has no figure", lines[5])

    def test_a_conversation_a_problem_and_an_agents_task_are_timed_whole(self):
        found = self.times([{"output_tokens": 9, "seconds": 5.0, "problem_seconds": 60.0}], "problem", panel="scicode-6-v1")["figures"]
        self.assertEqual((found["median_seconds"], found["words"]), (60.0, "a whole problem: its replies, its tests and the tool's own work"))
        found = self.times([{"output_tokens": 9, "seconds": 45.0, "response_seconds": 20.0}], "conversation", panel="tau2-retail-36-v1")["figures"]
        self.assertEqual((found["median_seconds"], found["words"]), (45.0, "elapsed conversation time including the customer's replies and tool calls"))
        trials = [{"task": "a", "trial": 1, "agent_seconds": 300.0}, {"task": "b", "trial": 1, "agent_seconds": 500.0}, {"task": "c", "trial": 1, "agent_seconds": 400.0}]
        found = evidence.task_times(self.folder, {"trials": trials, "set_aside": [{"task": "b", "trial": 1}]}, "task", True, 1)["figures"]
        self.assertEqual((found["median_seconds"], found["longest_seconds"], found["without_a_time"], found["clock"]), (400.0, None, 1, evidence.AGENT))  # an earlier try of b took time too

    def test_after_a_second_reply_limit_there_is_no_time(self):
        items = [{"output_tokens": 9, "seconds": 2.0}]
        self.assertIsNone(self.times(items, escalation={"rungs": [{"asked": 1}, {"asked": 1}]}))
        self.assertIsNotNone(self.times(items, escalation={"rungs": [{"asked": 1}, {"asked": 0}]}))

    def test_the_run_is_every_question_with_one_reply(self):
        def row(name, unit, at_once, times, clock=evidence.HARNESS):
            held = {"times": times, "waited": None, "figures": evidence._figures(unit, times, None, at_once, clock, "")}
            return {"component": name, "time_per_task": held["figures"]}, held
        made = [row("a", "question", 8, [1.0, 2.0]), row("b", "question", 8, [3.0]), row("c", "conversation", 1, [500.0])]
        found = evidence.of_run([one for one, _ in made], {one["component"]: held for one, held in made})
        self.assertEqual((found["median_seconds"], found["longest_seconds"], found["timed"], found["at_once"]), (2.0, 3.0, 3, 8))
        made[1] = row("b", "question", 4, [3.0])
        self.assertIsNone(evidence.of_run([one for one, _ in made], {one["component"]: held for one, held in made})["at_once"])
        self.assertIsNone(evidence.of_run([made[2][0]], {"c": made[2][1]}))


class WhatARunRecords(v01.Runs):
    def shows(self, request):
        """What this stand-in server renders: every level that it was started with."""
        return {lane.EFFORT_CONFIRMED: True, lane.EFFORT_PROOF: {"against": "low", "because": "another_documented_level_renders_otherwise"}} if lane.EFFORT in request["server"] else {}

    def count(self, report):
        answers = sum("output_tokens" in item for item in report["items"])
        return dict.fromkeys(("questions", "as_rendered", "told_apart"), answers) if lane.prompts_are_checked(lane.load_panel(report["identity"]["panel_id"])) and answers else None

    def begin(self):
        """`run` on a stand-in machine, with the files that a real lane leaves: the server's log and record, the tools' versions and each question's time."""
        run, asked = stable.WhatIsStoredAndShown.run_with_stand_ins(self)
        plain = lane.run

        def as_the_lane(request, folder, cache, **named):
            report = plain(request, folder, cache, **named)
            for number, item in enumerate(report["items"]):
                item["seconds"] = 10.0 + number % 10
            report["identity"]["harness"]["packages"] = [{"name": "a_tool", "version": "1.2.3", "files_verified": 4}]
            report["attempts"] = [{**report["attempts"][0], **attempt(request["server"]["context_tokens"], **self.shows(request)), lane.PROMPTS: self.count(report)}]
            stable.made.left_by_the_lane(folder, {**report, "identity_sha256": lane._digest(report["identity"])}, regrade=None)
            (folder / "run.json").write_text(json.dumps({"state": "complete", "identity": {}, "attempts": report["attempts"]}))
            (folder / "private").mkdir(exist_ok=True)
            (folder / "private/server.log").write_bytes(log_of())
            return report
        patch = mock.patch.object(lane, "run", as_the_lane)
        patch.start()
        self.addCleanup(patch.stop)
        return run, asked

    def found(self, name):
        return json.loads((self.root / name / "index-report.json").read_text())

    def given(self, name):
        return {one["name"]: one["value"] for one in self.found(name)["setup"]["overrides"]}

    def test_every_run_says_it_also_where_all_is_as_usual(self):
        run, _ = self.begin()
        code, said = run("one", "--slots", "4")
        report, setup = self.found("one"), self.found("one")["setup"]
        self.assertEqual((code, setup["context_tokens"], setup["kv_cache"]), (0, dict.fromkeys(SHARED, 40960), {"k": "f16", "v": "f16"}), said)
        self.assertEqual(setup["server_build"]["ran"]["build"], BUILD)
        self.assertEqual(setup["sampling"]["ifbench"], {"ran_on": "processor", "chains": [CHAIN], "settings": {"temperature": 0.6},
                                                        "servers": [{"attempt": 1, "replies": 1, "ran_on": "processor", "chains": [CHAIN], "settings": [{"temperature": 0.6}]}]})
        self.assertEqual(setup["kv_cache_by_benchmark"], dict.fromkeys(SHARED, setup["kv_cache"]))
        self.assertEqual(setup["reasoning_confirmed"], {"confirmed": True, "kind": "on_against_off", "against": "off", "because": "on_and_off_render_differently", "prompts": {"questions": 160, "as_rendered": 160, "told_apart": 160},
                                                         "template": {"on_and_off_differ": True, "unknown_name": None, "rendered_like": [], "names": []}})
        self.assertEqual(setup["server_build"]["expected"], {"runtime": index.RUNTIMES["metal"], "archive_sha256": index.runtime_pin("metal")["sha256"],
                                                             **dict(zip(("server_sha256", "beside_binary_sha256"), llama_cpp_builds.programs_of(index.RUNTIMES["metal"])))})
        self.assertEqual(setup["harnesses"]["ifbench"], {"name": "evalscope", "lock_sha256": v01.HARNESSES["evalscope"]["lock_sha256"], "packages": [{"name": "a_tool", "version": "1.2.3"}]})
        self.assertEqual({row["component"]: row["time_per_task"]["p90_seconds"] for row in report["components"]}, dict.fromkeys(SHARED, 18.0))
        self.assertEqual((report["time_per_task"]["median_seconds"], report["time_per_task"]["timed"], report["time_per_task"]["at_once"]), (14.5, 160, 4))
        text, page = ((self.root / "one" / name).read_text() for name in ("index-report.txt", "index-report.html"))
        for shown in ("Context   40,960 tokens for each place\n", "KV cache  keys f16, values f16\n", "Graded by a_tool 1.2.3\n", "TIME PER TASK  How long one question took",
                      "  GPQA Diamond            14.5 s         18.0 s    19.0 s  50 questions, 4 at once\n"):
            self.assertIn(shown, text)
        for shown in ("<th>KV cache</th><td>keys f16, values f16</td>", "<th>Context</th><td>40,960 tokens for each place</td>", "<h2>Time per task</h2>", "<th>By hand</th>"):
            self.assertIn(shown, page)

    def test_a_listed_model_asked_as_the_index_says_has_an_empty_list(self):
        run, _ = self.begin()
        listed = index.MODELS["spark-x2.6-4b"]
        with mock.patch.object(index, "model_file", lambda model, *_: (str(self.root / "model.gguf"), listed["sha256"])), mock.patch.object(index, "_load_model", lambda *_: dict(listed)):
            for name, words in (("plain", ()), ("draw", ("--seed", "2", "--slots", "4", "--batch", "2")), ("same", ("--reply-limit", "ifbench=32768", "--hours", "12", "--thinking", "highest"))):
                run(name, *words)  # the stand-in lane's reports name another file, so this run has no score
                self.assertEqual(self.found(name)["setup"]["overrides"], [], name)
            self.assertIn("By hand   %s\n" % evidence.NOTHING, (self.root / "plain/index-report.txt").read_text())
            for level in ("low", "off"):
                run(level, "--thinking", level)
                self.assertEqual(self.given(level), {"thinking": level})

    def test_a_report_of_a_second_file_says_what_one_of_the_first_says(self):
        run, _ = self.begin()
        own = ("label", "file", "sha256", "size_bytes", "source")
        for name, sibling in (("nanbeige4.3-3b-q8_0", "nanbeige4.3-3b"), ("cascade-3-30b-a3b-q8_0", "cascade-3-30b-a3b"), ("nemochonk-nano-95b-a7b-ud-iq2_xxs", "nemochonk-nano-95b-a7b-ud-q2_k_xl")):
            said = []
            for one in (sibling, name):
                listed = index.MODELS[one]
                with mock.patch.object(index, "model_file", lambda model, *_: (str(self.root / "model.gguf"), listed["sha256"])), mock.patch.object(index, "_load_model", lambda *_: dict(listed)):  # noqa: B023
                    run("plain-" + one)
                    run("low-" + one, "--thinking", "low" if listed["reasoning"]["levels"] else "off")
                setup = self.found("plain-" + one)["setup"]
                self.assertEqual((setup["model"]["sha256"], setup["overrides"]), (listed["sha256"], []), one)  # nothing by hand, so nothing that would make it another run than the index asks for
                said.append(({key: value for key, value in setup["model"].items() if key not in own}, setup["reasoning"], setup["overrides"], self.given("low-" + one)))
            with self.subTest(name):
                self.assertEqual(*said)
                self.assertEqual(said[1][1]["level"], index.MODELS[sibling]["reasoning"]["levels"][-1] if index.MODELS[sibling]["reasoning"]["levels"] else "on")

    def test_everything_that_can_change_an_answer_is_named_with_its_value(self):
        run, _ = self.begin()
        sampler = {"settings": {"temperature": 0.6, "top_p": 0.95}, "source": stable.made.CandidateFiveRunTests.SOURCE}
        cases = {
            "plain": ((), {}), "levels": (("--thinking-levels", "low,high", "--thinking-source", SOURCE), {"thinking_levels": {"levels": ["low", "high"], "source": SOURCE}}),
            "limit": (("--reply-limit", "gpqa_diamond=8192"), {"reply_limit": {"gpqa_diamond": 8192}}),
            "parts": (("--components", "ifbench"), {"components": {"asked": ["ifbench"], "not_asked": ["gpqa_diamond", "mmlu_pro", "livecodebench"]}}),
            "extras": (("--extras", "mrcr"), {"extras": {"mrcr": "mrcr-8needle-32k-24-v1"}}), "hours": (("--hours", "2.5"), {"hours": 2.5}),
            "server": (("--server-binary", "/s"), {"server_binary": "1" * 64}), "python": (("--python", sys.executable), {"python": index.python_version(sys.executable)}),
        }
        plain = lane.load_panel
        for name, (words, value) in cases.items():
            with mock.patch.object(lane, "load_panel", plain):
                if name == "extras":  # the stand-in lane answers for the tiers' benchmarks alone
                    with mock.patch.object(index, "run_component", lambda *_, **__: {"outcome": None, "regrade": None, "problem": "not asked here"}):
                        run(name, *words)
                else:
                    self.assertEqual(run(name, *words)[0], 0, name)
            self.assertEqual(self.given(name), {"sampler": sampler, **value}, name)
            told = next(line for line in (self.root / name / "index-report.txt").read_text().splitlines() if line.startswith("By hand"))
            self.assertIn("the sampler, quoted from the model's card (temperature 0.6, top p 0.95)", told)
            self.assertNotRegex(told, r"gpqa_diamond|mmlu_pro|ifbench|mrcr\b|_")  # a benchmark by its name

    OFF_SETTINGS = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0}  # MiniCPM5's
    WITH_IT = ", and with it the maker's sampler for answering without thinking: temperature 0.7, top p 0.8, top k 20, min p 0.0, presence penalty 1.5, repeat penalty 1.0; with thinking the maker gives temperature 1.0, top p 0.95, min p 0.0"

    def a_model(self, name, **more):
        """A model file in JSON whose maker gives a switch and, with `off_settings`, a sampler of its own for off."""
        place = self.root / (name + ".json")
        place.write_text(json.dumps({"label": name, "path": str(self.root / "model.gguf"), "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0}, "source": SOURCE},
                                     "reasoning": {"switch": True, "levels": [], "source": SOURCE, **more}}))
        return "--model", str(place)

    def test_the_sampler_that_comes_with_thinking_off_is_said_and_is_no_second_thing_given_by_hand(self):
        run, _ = self.begin()
        two, one = self.a_model("two", off_settings=self.OFF_SETTINGS), self.a_model("one")
        for name, words in (("two-on", two), ("two-off", (*two, "--thinking", "off")), ("one-on", one), ("one-off", (*one, "--thinking", "off"))):
            self.assertEqual(run(name, *words)[0], 0, name)
        entry = {name: {given["name"]: given for given in self.found(name)["setup"]["overrides"]} for name in ("two-on", "two-off", "one-on", "one-off")}
        self.assertEqual(entry["two-off"]["thinking"], {"name": "thinking", "value": "off", "follows": [
            {"name": "sampler", "value": {"settings": self.OFF_SETTINGS, "source": SOURCE}, "instead_of": {"settings": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0}, "source": SOURCE}}]})
        self.assertEqual(entry["one-off"]["thinking"], {"name": "thinking", "value": "off"})
        self.assertEqual(set(entry["two-off"]) - set(entry["two-on"]), {"thinking"})  # the sampler here is by hand in both, because Runner does not list this file: what followed is no other entry
        self.assertEqual(entry["two-off"]["sampler"], entry["two-on"]["sampler"])
        said = "hinking off" + self.WITH_IT
        for name, holds in (("two-off", True), ("two-on", False), ("one-off", False)):
            text, page = ((self.root / name / file).read_text() for file in ("index-report.txt", "index-report.html"))
            for start in ("Setup ", "By hand "):
                self.assertEqual(said in next(line for line in text.splitlines() if line.startswith(start)), holds, (name, start))
            self.assertEqual(said.replace("'", "&#x27;") in page, holds, name)
        self.assertIn("thinking off, the makers' sampler", (self.root / "one-off/index-report.txt").read_text())

        def compared(*names):
            code, words = self.said("compare", *(self.root / name for name in names), "--json", self.root / "compare.json")
            self.assertEqual(code, 0, words)
            return words, json.loads((self.root / "compare.json").read_text())["notes"]
        words, notes = compared("two-on", "two-off")
        self.assertIn("were asked with other reasoning (thinking on; thinking off) on GPQA Diamond, MMLU-Pro, IFBench, LiveCodeBench v6, and with another sampler: presence penalty (0.0; 1.5), temperature (1.0; 0.7), top k (0; 20), top p (0.95; 0.8). "
                      "The difference is that of the two ways of asking and of the two samplers together, and nothing here tells them apart", words)
        self.assertNotIn("leaves nothing out", words)
        self.assertEqual({note["what"] for note in notes}, {"reasoning"})
        self.assertEqual(notes[0]["sampler"]["top_k"], [0, 20])
        words, notes = compared("one-on", "one-off")
        self.assertIn("LiveCodeBench v6. Their sampler is the same. The difference is also that of the two ways of asking, and that leaves nothing out", words)
        words, _ = compared("two-on", "two-off", "one-off")  # with three runs, each pair by itself
        self.assertEqual((words.count("and with another sampler: "), words.count("Their sampler is the same")), (1, 1), words)
        self.assertEqual(words.count("asked one model file with another sampler: "), 1, words)

    def test_report_gives_an_earlier_folder_what_a_new_report_has_and_asks_nothing(self):
        run, _ = self.begin()
        listed = index.MODELS["minicpm5-15b-a2.5b"]
        two = self.a_model("two", off_settings=self.OFF_SETTINGS)
        same = {key: json.loads(Path(two[1]).read_text())[key] for key in ("sampler", "reasoning")}
        with mock.patch.dict(index.MODELS, {"minicpm5-15b-a2.5b": {**listed, **same, "sha256": "2" * 64}}):  # the stand-in lane's file
            for name, words in (("on", ()), ("off", ("--thinking", "off"))):
                self.assertEqual(run(name, *two, *words)[0], 0)
                now, record = self.found(name), json.loads((self.root / name / "index-run.json").read_text())
                for one in record["setup"]["overrides"]:
                    one.pop("follows", None)
                (self.root / name / "index-run.json").write_text(json.dumps(record))
                (self.root / name / "index-report.json").unlink()
                saved = {path: path.read_bytes() for path in (self.root / name).rglob("*") if path.is_file() and not path.name.startswith("index-report")}
                with mock.patch.object(lane, "run", side_effect=AssertionError("nothing is asked")), mock.patch.object(index, "server_files", side_effect=AssertionError("nothing is fetched")):
                    code, said = self.said("report", "--output", self.root / name)
                self.assertEqual(code, 0, said)
                self.assertEqual({**self.found(name), "written": None}, {**now, "written": None})
                self.assertEqual({path: path.read_bytes() for path in saved}, saved)
                self.assertTrue(all(row["passed_by_question"].count("1") == row["passed"] for row in self.found(name)["components"]))
            follows = next(one for one in self.found("off")["setup"]["overrides"] if one["name"] == "thinking")["follows"]
            self.assertEqual(follows[0]["value"]["settings"], self.OFF_SETTINGS)
            record["setup"]["model"]["sampler"]["settings"]["temperature"] = 0.65  # another one than the maker's for off: nothing says that it followed
            (self.root / "off/index-run.json").write_text(json.dumps(record))
            self.said("report", "--output", self.root / "off")
            self.assertNotIn("follows", next(one for one in self.found("off")["setup"]["overrides"] if one["name"] == "thinking"))
            code, said = self.said("compare", self.root / "on/index-report.json", self.root / "off/index-report.json")
            self.assertEqual(code, 0, said)

    def test_a_listed_file_is_known_whatever_path_it_is_given_by(self):
        place, alias = self.root / "renamed.gguf", self.root / "alias.gguf"
        place.write_bytes(b"a listed file")
        alias.symlink_to(place)
        listed = {**index.MODELS["minicpm5-15b-a2.5b"], "bytes": 13, "sha256": index.sha256_of(place)}
        with mock.patch.dict(index.MODELS, {"minicpm5-15b-a2.5b": listed}):
            for path in (place, alias):
                self.assertEqual(index.load_model(str(path), "temperature=0.6", SOURCE)["reasoning"], listed["reasoning"])
            place.write_bytes(b"another file!")  # as long as that one
            self.assertEqual([name for name in ("reasoning", "sha256") if name in index.load_model(str(alias), "temperature=0.6", SOURCE)], [])
            place.write_bytes(b"of another length")
            with mock.patch.object(index, "sha256_of", side_effect=AssertionError("not read")):
                index.load_model(str(place), "temperature=0.6", SOURCE)

    def test_thinking_on_and_off_are_never_one_setup(self):
        run, _ = self.begin()
        for kind, words in (("two", self.a_model("two", off_settings=self.OFF_SETTINGS)), ("one", self.a_model("one"))):
            with self.subTest(kind):
                self.assertEqual((run(kind + "/on", *words)[0], run(kind + "/off", *words, "--thinking", "off")[0]), (0, 0))
                setups = [json.loads((self.root / kind / name / "index-run.json").read_text())["setup"] for name in ("on", "off")]
                self.assertFalse(index.batches.same_run_setup(*setups))
                code, said = self.said("pool", self.root / kind / "on", self.root / kind / "off", "--json", self.root / "pool.json")
                found = json.loads((self.root / "pool.json").read_text())
                self.assertEqual({one["run"] for one in found["separated"]}, {"off"}, said)
                self.assertTrue(all("reasoning" in "".join(one["differs_in"]) for one in found["separated"]))
                self.assertEqual(run(kind + "/next-off", *words, "--thinking", "off", "--batch", "next")[0], 0)
                self.assertEqual(run(kind + "/next-on", *words, "--batch", "next")[0], 0)
                asked = [json.loads((self.root / kind / name / "index-run.json").read_text())["setup"]["batch"] for name in ("next-off", "next-on")]
                self.assertEqual(asked[0], asked[1])  # what one of them holds is not held for the other

    def test_thinking_on_and_off_on_different_benchmarks_make_no_pool_and_no_batch_of_one_setup(self):
        """The reviewers' case, through `run --components` and `pool`: one benchmark with thinking on at temperature 1.0, the others without at 0.7."""
        run, _ = self.begin()
        model = self.a_model("m", off_settings=self.OFF_SETTINGS)
        rest = "mmlu_pro,ifbench,livecodebench"
        for name, words in (("on", ("--components", "gpqa_diamond")), ("off", ("--components", rest, "--thinking", "off")), ("on-rest", ("--components", rest)), ("on-server", ("--components", rest))):
            self.assertEqual(run(name, *model, *words)[0], 0, name)
        for order in (("on", "off"), ("off", "on")):
            code, said = self.said("pool", *(self.root / name for name in order), "--json", self.root / "pool.json")
            found = json.loads((self.root / "pool.json").read_text())
            self.assertEqual((code, found["index"]), (2, None), said)
            self.assertIn("nothing was pooled: of the 2 runs named, no two are of one setup", said)
            self.assertIn("reasoning (", said)
            self.assertIn("sampler (", said)
        code, said = self.said("pool", self.root / "on", self.root / "on-rest")  # the same two parts of one setup still are one
        self.assertEqual((code, "pooled over 2 runs of one setup" in said, "LEFT OUT" in said), (0, True, False), said)
        for order in itertools.permutations(("on", "off", "on-rest")):
            code, said = self.said("pool", *(self.root / name for name in order))
            self.assertEqual((code, said.startswith("LEFT OUT: off. This is a pool of the other 2 runs.")), (0, True), said)
        # `pool`, `compare` and `--batch next` go by one function: another build is another setup for each of them.
        record = json.loads((self.root / "on-server/index-run.json").read_text())
        record["setup"]["runtime"] = "llama-cpp-b14000-macos-aarch64-metal"
        (self.root / "on-server/index-run.json").write_text(json.dumps(record))
        one, other = (json.loads((self.root / name / "index-run.json").read_text())["setup"] for name in ("on-rest", "on-server"))
        self.assertFalse(batches.same_run_setup(one, other))
        self.assertEqual(batches.other_setup(one, other), ["another server"])
        self.assertEqual(self.said("pool", self.root / "on", self.root / "on-server")[0], 2)
        self.assertIn("server build (", self.said("pool", self.root / "on", self.root / "on-server")[1])

    def test_a_run_of_one_file_with_another_sampler_or_seed_is_compared_with_that_said(self):
        run, _ = self.begin()
        one = self.a_model("one")
        self.assertEqual((run("a", *one)[0], run("b", *one, "--seed", "2")[0]), (0, 0))
        code, said = self.said("compare", self.root / "a", self.root / "b")
        self.assertIn("asked one model file with other settings: seed (1; 2)", said)
        self.assertNotIn("sampler:", said)

    def test_a_batchs_plan_says_what_it_goes_on_from_and_how_long_a_run_like_it_took(self):
        run = stable.NoStoredIdWhereAPersonReads.with_a_queue(self)[0]
        two = self.a_model("two", off_settings=self.OFF_SETTINGS)
        place = self.root / "beside"
        for name, words in (("on-1", ("--one-queue",)), ("off", ("--one-queue", "--thinking", "off")), ("on-2", ("--batch", "2"))):
            self.assertEqual(run("beside/" + name, *two, *words)[0], 0, name)

        def plan(*words):
            code, said = self.said("plan", *two, "--output", place / "next", "--files", self.root / "files", *words)
            self.assertEqual(code, 0, said)
            return said
        said = plan("--batch", "next")
        self.assertIn("Tier      Standard, stored as quick, batch 3\n", said)
        self.assertIn("To select this batch again: --index capability-index-v0.2 --tier-name standard --batch 3\n", said)
        self.assertRegex(said, r"\nBatch 3 asks \d+ other questions than batches 1 and 2\n")
        self.assertIn("\nFinished batches of this setup in %s: on-1 (batch 1), on-2 (batch 2)\nNot a batch of this setup: off (thinking off, another sampler)\n" % place.resolve(), said)
        said = plan("--thinking", "off", "--batch", "next")  # the runs with thinking are no batches of this
        self.assertIn(", batch 2\n", said)
        self.assertIn("\nBatch 2 asks 160 other questions than batch 1\n", said)
        self.assertIn(": off (batch 1)\nNot a batch of this setup: on-1 (thinking on, another sampler), on-2 (thinking on, another sampler)\n", said)
        panels = index.batches.asked(index.TIERS, 2, None, index.DEFINITION["batches"])[0]  # the claim is of the panels: none of the ids is in both
        self.assertFalse([name for name, panel in panels.items() if set(lane.load_panel(panel)["item_ids"]) & set(lane.load_panel(index.TIERS["quick"][name])["item_ids"])])
        said = plan()
        self.assertIn("To select this tier again: --index capability-index-v0.2 --tier-name standard\n", said)
        self.assertNotIn("Batch ", said.split("component ")[0])

    def test_a_plan_takes_its_time_from_a_whole_run_of_the_same_setup(self):
        run = stable.NoStoredIdWhereAPersonReads.with_a_queue(self)[0]
        one = self.a_model("one")
        build = mock.patch.object(index, "server_files", lambda *_: {"server": "/s", "server_sha256": "1" * 64, "runtime": index.RUNTIMES["metal"]})
        build.start()
        self.addCleanup(build.stop)
        self.assertEqual(run("beside/queued", *one, "--one-queue")[0], 0)
        self.assertEqual(run("beside/off", *one, "--one-queue", "--thinking", "off")[0], 0)

        def plan(*words):
            code, said = self.said("plan", *one, "--output", self.root / "beside/next", "--files", self.root / "files", *words)
            self.assertEqual(code, 0, said)
            return said
        said = plan("--batch", "next")
        self.assertIn("\nTime: about 1 min of asking, as queued took: 1,200 tokens, 8 at once, in one queue, with the same model file, server build, machine and settings and as many questions.", said)
        self.assertNotIn("No time estimate", said)
        self.assertIn("own speed on this machine (test), from queued.", said)
        self.assertRegex(said, r"\nqueued +Standard +in one queue +160 all of it +1,200 +1 +20 *\n")
        self.assertIn("No time estimate", plan("--components", "ifbench"))  # not as many questions
        self.assertIn("No time estimate", plan("--slots", "4"))  # nor as many at once
        with mock.patch.object(index, "machine", lambda kind: {"gpus": [], "chip": "another", "system": "Darwin", "cpu_count": 4}):
            self.assertIn("No time estimate", plan())

    def test_plan_and_the_first_lines_of_run_name_every_setting_given_by_hand(self):
        run, _ = self.begin()
        ends = " This run will count as other settings, not as a reference run."
        listed = index.MODELS["minicpm5-15b-a2.5b"]
        with mock.patch.object(index, "model_file", lambda model, *_: (str(self.root / "model.gguf"), listed["sha256"])), mock.patch.object(index, "_load_model", lambda *_: dict(listed)), \
                mock.patch.object(index, "prepare", lambda panels, say, cache=None, python=None: say("preparing") or {}):
            for name, words, lines in (
                    ("plain", ("--hours", "12", "--reply-limit", "ifbench=32768", "--thinking", "highest"), []),
                    ("off", ("--thinking", "off"), ["By hand: thinking off%s; the index's own is its highest level." % self.WITH_IT + ends]),
                    ("three", ("--thinking", "off", "--reply-limit", "gpqa_diamond=8192", "--components", "ifbench,gpqa_diamond"),
                     ["By hand: reply limit of GPQA Diamond 8,192 tokens; the index's own is 32,768 tokens.", "By hand: thinking off%s; the index's own is its highest level." % self.WITH_IT,
                      "By hand: MMLU-Pro, LiveCodeBench v6 not asked; the index's own is every benchmark of the tier." + ends]),
                    ("hours", ("--hours", "2.5"), ["By hand: at most 2.5 hours for a benchmark; the index's own is 12 hours." + ends])):
                with self.subTest(name):
                    said = run(name, *words)[1].splitlines()
                    self.assertEqual([line for line in said[:said.index("preparing")] if line.startswith("By hand: ")], lines)  # before anything is fetched
                    self.assertEqual(len(self.given(name)), len(lines))  # and as many as its report then has
                    if name != "hours":  # `plan` has no such option
                        planned = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--output", self.root / "next", *words[2 if name == "plain" else 0:])
                        self.assertEqual((planned[0], [line for line in planned[1].splitlines() if line.startswith("By hand: ")]), (0, lines), planned[1])

    def test_off_with_the_prompt_of_a_level_is_never_called_confirmed(self):
        start = {"thinking_switch": True, lane.PRODUCTION: True}
        apart = {"apart": True, "asks_at": None, "because": "off_renders_another_prompt_than_every_level"}
        shown = lambda **more: evidence._confirmed([{**start, **more}], "off", levels=("low", "high"))  # noqa: E731
        self.assertEqual((shown(**{lane.OFF_PROOF: apart})["confirmed"], shown(**{lane.OFF_PROOF: apart})["kind"]), (True, "on_against_off"))
        self.assertEqual(shown(**{lane.OFF_PROOF: {"apart": False, "asks_at": "low", "because": "off_renders_the_prompt_of_a_level"}})["because"], "off_renders_the_prompt_of_a_level")
        self.assertEqual((shown()["confirmed"], shown()["because"]), (None, "off_was_not_held_against_the_levels"))  # a run from before it was looked at
        self.assertIs(evidence._confirmed([start], "off")["confirmed"], True)  # such a run of a model without levels stands as it did

    def test_a_model_of_which_nobody_declared_the_levels_is_asked_at_its_default_and_the_report_says_what_the_template_showed(self):
        run, _ = self.begin()
        plain = lambda **found: {"unknown_name": "refused", "rendered_like": [], "names": [], **found}  # noqa: E731
        every = " All 160 questions reached the model as it renders them, by the number of tokens. All of them would have another number with thinking off."
        for name, shown, line, setup_line in (
                ("switch", {"thinking_switch": True, lane.NAMES: plain(unknown_name="the_default")},
                 "Reasoning thinking on at the template's default, its levels not declared, confirmed: the server's prompt is another one with thinking off." + every + " The template renders one prompt whatever level is named\n",
                 "thinking on at the template's default, its levels not declared, the makers' sampler"),
                ("levels", {"thinking_switch": True, lane.NAMES: plain(rendered_like=["high"], names=["low", "high", "xhigh"])},
                 "Reasoning thinking on at the template's default, rendered like `high`, its levels not declared, confirmed: the server's prompt is another one with thinking off." + every
                 + " The template's default is rendered like `high`: a request that names it gets the same prompt, and a name that does not exist is refused\n",
                 "thinking on at the template's default, rendered like `high`, its levels not declared, the makers' sampler"),
                ("any-word", {"thinking_switch": False, lane.NAMES: plain(unknown_name="a_prompt_of_its_own")},
                 "Reasoning thinking on at the template's default, its levels not declared. NOT CONFIRMED: the server's prompt is the same with thinking on and off. "
                 "The template renders a prompt of its own for any name of a level, also for one that does not exist, so it does not show which levels it has\n",
                 "thinking on at the template's default, its levels not declared, the makers' sampler")):
            with self.subTest(name):
                sent, build = [], index.request_for
                self.shows = lambda request: shown  # noqa: B023
                with mock.patch.object(index, "request_for", side_effect=lambda *given, **more: sent.append(build(*given, **more)) or sent[-1]):  # noqa: B023
                    self.assertEqual(run(name)[0], 0)
                self.assertFalse([one for one in sent if {lane.EFFORT, lane.LEVELS} & set(one["server"])])  # whatever was seen, no level is chosen
                text = (self.root / name / "index-report.txt").read_text()
                self.assertIn(line, text)
                self.assertIn("· %s ·" % setup_line, text)
                self.assertEqual(self.found(name)["setup"]["reasoning_confirmed"]["template"], {"on_and_off_differ": shown["thinking_switch"], **shown[lane.NAMES]})

    def test_a_local_files_source_is_a_statement_and_its_size_is_measured(self):
        run, _ = self.begin()
        commit = "c" * 40
        link = "https://huggingface.co/org/repo-GGUF/resolve/%s/sub/m.gguf" % commit
        said_of = {"repository": "org/repo-GGUF", "revision": commit, "provider": "org", "known_from": "stated"}
        self.assertEqual(run("stated", "--model-source", link)[0], 0)
        record = json.loads((self.root / "stated/index-run.json").read_text())["setup"]["model"]
        self.assertEqual((record["source"], record["size_bytes"], type(record["size_bytes"])), (said_of, (self.root / "model.gguf").stat().st_size, int))
        self.assertEqual(self.found("stated")["setup"]["model"], record)
        self.assertIn("quant by org (as stated, not checked)", (self.root / "stated/index-report.txt").read_text())
        self.assertIn("quant by org (as stated, not checked)", (self.root / "stated/index-report.html").read_text())
        self.assertEqual(run("nothing")[0], 0)
        self.assertIsNone(self.found("nothing")["setup"]["model"]["source"])
        both = json.loads(Path(self.a_model("both")[1]).read_text())
        (self.root / "both.json").write_text(json.dumps({**both, "url": link}))  # the file on this machine is what runs, so its address is a statement too
        self.assertEqual(run("both", "--model", str(self.root / "both.json"))[0], 0)
        self.assertEqual(self.found("both")["setup"]["model"]["source"], said_of)
        for wrong, why in ((link.replace(commit, "main"), "main is a branch or a tag, which can point to another file tomorrow: name the commit"), (link.replace(commit, commit[:12]), "name the commit"),
                           (link.replace("resolve", "blob"), "<40-digit commit>"), (link.replace("huggingface.co", "example.com"), "<40-digit commit>"), (link.replace(".gguf", ".bin"), "<40-digit commit>")):
            code, said = run("refused", "--model-source", wrong)
            self.assertEqual((code, why in said, (self.root / "refused").exists()), (2, True, False), said)
        (self.root / "both.json").write_text(json.dumps({**both, "url": link.replace(commit, "main")}))
        self.assertIn("name the commit", run("refused", "--model", str(self.root / "both.json"))[1])
        self.assertIn("--model-source goes with a GGUF file given by its path", run("refused", "--model", "spark-x2.6-4b", "--model-source", link)[1])

    def test_report_measures_the_file_of_an_earlier_folder_only_where_it_is_still_that_file(self):
        run, _ = self.begin()
        self.assertEqual(run("one")[0], 0)
        place = self.root / "one/index-run.json"
        record, file = json.loads(place.read_text()), self.root / "a model.gguf"
        file.write_bytes(b"the model's bytes")
        del record["setup"]["model"]["size_bytes"]
        for log in (self.root / "one").rglob("server.log"):
            log.write_bytes(b"0.00.076.047 I srv    load_model: loading model '%s'\n" % str(file).encode() + log.read_bytes())

        def size(sha256):
            record["setup"]["model"]["sha256"] = sha256
            place.write_text(json.dumps(record))
            self.said("report", "--output", self.root / "one")
            self.assertNotIn("size_bytes", json.loads(place.read_text())["setup"]["model"])  # the run's own record stays
            return self.found("one")["setup"]["model"].get("size_bytes")
        self.assertEqual(size(index.sha256_of(file)), 17)
        self.assertIsNone(size("9" * 64))  # another file is there now
        digest = index.sha256_of(file)
        file.unlink()
        self.assertIsNone(size(digest))

    def test_the_level_stands_beside_what_was_shown_of_it(self):
        run, _ = self.begin()
        words = ("--thinking-levels", "low,high", "--thinking-source", SOURCE)
        self.assertEqual(run("one", *words)[0], 0)
        self.assertEqual(self.found("one")["setup"]["reasoning_confirmed"], {"confirmed": True, "kind": "two_documented_levels", "against": "low", "because": "another_documented_level_renders_otherwise", "prompts": {"questions": 160, "as_rendered": 160, "told_apart": 160}})
        self.assertIn("Reasoning thinking at high effort, confirmed: the server's prompt is another one at low effort. All 160 questions reached the model as it renders them, by the number of tokens. All of them would have another number at low effort\n", (self.root / "one/index-report.txt").read_text())
        self.assertEqual(json.loads((self.root / "one/index-run.json").read_text())["setup"]["reasoning"]["source"], SOURCE)
        self.shows = lambda request: {}
        self.assertEqual(run("two", *words)[0], 0)
        self.assertEqual(self.found("two")["setup"]["reasoning_confirmed"], {"confirmed": None, "kind": None, "against": None, "because": evidence.NOT_SHOWN, "prompts": {"questions": 160, "as_rendered": 160, "told_apart": 160}})
        for name in ("index-report.txt", "index-report.html"):
            self.assertIn("thinking at high effort. NOT CONFIRMED: not shown by the server", (self.root / "two" / name).read_text().replace("Thinking", "thinking"))

    COUNTED = ("questions", "as_rendered", "told_apart")

    def broken_rules(self, report):
        """What the Hub's reader holds the proof of the level to, for a model with a switch (its `capability_index_settings.reasoning`): the rules that this report breaks."""
        broken, rows = [], [row for row in report["components"] if row.get("answered")]
        whole = report["setup"]["reasoning_confirmed"]
        for one in [whole, *(row["server"]["reasoning"] for row in rows)]:
            broken += ["names"] if set(one) != {"confirmed", "kind", "against", "because", "prompts"} else []
            broken += ["confirmed"] if one["confirmed"] is not True else []  # 1 is no true
        counts = []
        for row in rows:
            held = row["server"]["reasoning"]["prompts"]
            if index.COMPONENTS[row["component"]].get("conversations"):
                broken += ["a count for a conversation"] if held is not None else []
                continue
            if held is None or set(held) != set(self.COUNTED) or any(type(value) is not int for value in held.values()):
                broken.append("counts")
                continue
            counts.append(held)
            broken += ["answered"] if not held["questions"] == held["as_rendered"] == row["answered"] else []
            broken += ["told_apart"] if not 1 <= held["told_apart"] <= row["answered"] else []
        broken += ["totals"] if whole["prompts"] != ({name: sum(one[name] for one in counts) for name in self.COUNTED} if counts else None) else []
        return broken + (["a row without an answer"] if any(row.get("server") for row in report["components"] if not row.get("answered")) else [])

    def with_a_switch(self, name, *words, left=None):
        """A run of a model with thinking on and off. `left`: how many answers each benchmark has, where it did not finish."""
        run, _ = self.begin()
        plain = lane.run

        def cut(request, folder, cache, **named):
            report = plain(request, folder, cache, **named)
            component = folder.name
            if component in (left or {}):
                report["items"] = [item if number < left[component] else {"item_id": item["item_id"], "status": "missing", "scores": None} for number, item in enumerate(report["items"])]
                report["state"], report["summary"] = "incomplete", {**report["summary"], "scores": None}
                report["attempts"] = [{**report["attempts"][0], "outcome": "wall_time_limit", lane.PROMPTS: self.count(report)}]
                stable.made.left_by_the_lane(folder, report, regrade=None)
                (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": {}, "attempts": report["attempts"]}))
            return report
        with mock.patch.object(lane, "run", cut):
            code, said = run(name, "--thinking-levels", "on", "--thinking-source", SOURCE, *words)
        self.assertTrue((self.root / name / "index-report.json").is_file(), said)
        return self.found(name)

    def test_what_is_written_holds_what_a_reader_asks_of_it(self):
        whole = self.with_a_switch("whole")
        partial = self.with_a_switch("partial", left={"mmlu_pro": 7, "livecodebench": 0})
        complete = self.with_a_switch("complete", "--tier-name", "complete")
        for name, report in (("whole", whole), ("partial", partial), ("complete", complete)):
            self.assertEqual(self.broken_rules(report), [], name)
        rows = {row["component"]: row for row in partial["components"]}
        self.assertEqual((rows["mmlu_pro"]["answered"], rows["mmlu_pro"]["server"]["reasoning"]["prompts"]["questions"], partial["setup"]["reasoning_confirmed"]["prompts"]["questions"]), (7, 7, 50 + 7 + 30))
        self.assertEqual(("server" in rows["livecodebench"], "livecodebench" in partial["setup"]["context_tokens"]), (False, False))  # no answer, so nothing to show
        talks = next(row for row in complete["components"] if row["component"] == "tau2_retail")
        self.assertEqual((talks["server"]["reasoning"]["confirmed"], talks["server"]["reasoning"]["prompts"]), (True, None))

        def changed(change):
            report = json.loads(json.dumps(whole))
            change({row["component"]: row["server"]["reasoning"] for row in report["components"]}, report["setup"]["reasoning_confirmed"])
            return self.broken_rules(report)
        same = lambda count: dict.fromkeys(self.COUNTED, count)  # noqa: E731
        for change, rule in ((lambda each, whole: each["ifbench"].update(prompts=same(1)), "answered"), (lambda each, whole: each["ifbench"].update(prompts=same(99)), "answered"),
                             (lambda each, whole: each["ifbench"].update(confirmed=1), "confirmed"), (lambda each, whole: whole.update(confirmed=1), "confirmed"), (lambda each, whole: each["ifbench"].update(confirmed=None), "confirmed"),
                             (lambda each, whole: (each["ifbench"].update(prompts=same(50)), each["mmlu_pro"].update(prompts=same(30))), "answered"),
                             (lambda each, whole: each["ifbench"]["prompts"].update(told_apart=31), "told_apart"), (lambda each, whole: whole["prompts"].update(as_rendered=159), "totals"), (lambda each, whole: each["ifbench"]["prompts"].update(questions=30.0), "counts")):
            self.assertIn(rule, changed(change))

    def test_a_folder_that_was_filled_in_two_calls_says_what_holds_for_all_of_it(self):
        run, _ = self.begin()
        self.assertEqual(run("one", "--components", "ifbench", "--python", sys.executable)[0], 0)
        self.assertIn("components", self.given("one"))
        self.assertEqual(run("one")[0], 0)  # now everything of the tier was asked, and the first benchmark's tools were still installed with that Python
        self.assertEqual(set(self.given("one")), {"sampler", "python"})

    def test_a_folder_from_before_never_says_that_nothing_was_set(self):
        run, _ = self.begin()
        self.assertEqual(run("one", "--components", "ifbench")[0], 0)
        saved = self.root / "one/index-run.json"
        record = json.loads(saved.read_text())
        for name in ("overrides", "server_expected"):
            del record["setup"][name]
        saved.write_text(json.dumps(record))
        self.assertEqual(self.said("report", "--output", self.root / "one")[0], 0)
        for more in ((), ("run",)):
            if more:
                self.assertEqual(run("one")[0], 0)
            setup = self.found("one")["setup"]
            self.assertEqual(("overrides" in setup, setup["server_build"]["pinned"], setup["server_build"]["expected"]), (False, None, None))
            text = (self.root / "one/index-report.txt").read_text()
            self.assertIn("By hand   not recorded\n", text)
            self.assertIn("not recorded whether it is the build that Runner pins", text)
        self.assertEqual((self.said("compare", self.root / "one", self.root / "one")[0], self.said("pool", self.root / "one")[0]), (0, 2))  # one run is no pool

    def test_nothing_of_it_is_changed_or_left_out_on_its_way_to_the_hub(self):
        run, _ = self.begin()
        self.assertEqual(run("one", "--thinking-levels", "low,high", "--thinking-source", SOURCE, "--thinking", "low", "--python", sys.executable, "--reply-limit", "ifbench=8192")[0], 0)
        report = self.found("one")
        sent = index_job.without_local_folders(report, [Path("/Users/low"), self.root], ["low", "f16", "a_tool", "question", "dist", evidence.HARNESS])
        for name in ("context_tokens", "kv_cache", "kv_cache_by_benchmark", "server_build", "sampling", "reasoning_confirmed", "harnesses", "overrides"):
            self.assertEqual(sent["setup"][name], report["setup"][name], name)
        self.assertEqual((sent["time_per_task"], [row["server"] for row in sent["components"]]), (report["time_per_task"], [row["server"] for row in report["components"]]))
        self.assertNotIn(str(Path(sys.executable).parent), json.dumps(report["setup"]["overrides"]))  # a version, never a path


class TheMeasurementOfTheNumberAtOnce(unittest.TestCase):
    def test_its_server_is_started_as_the_runs_and_its_result_needs_no_level(self):
        request = {"model": {"label": "m", "path": "/m", "sha256": "2" * 64}, "server": {"mode": "managed", "binary": "/s", "binary_sha256": "1" * 64, "context_tokens": 40960, "gpu_layers": 99}}
        measured = index.at_once_measured
        with mock.patch.object(lane, "_libraries_digest", lambda _: "0"):
            plain = measured.key_of(request, {}, measured.SETTINGS)
            high = {**request, "server": {**request["server"], lane.EFFORT: "high", lane.LEVELS: ["low", "high"]}}
            self.assertEqual(measured.key_of(high, {}, measured.SETTINGS), plain)
            self.assertEqual(lane.server_command(high, 1, 8)[-2:], ["--reasoning-effort", "high"])
            self.assertEqual(lane.server_command(high, 1, 8)[:-2], lane.server_command(request, 1, 8))
            quantized = {**request, "server": {**request["server"], "kv_cache": {"k": "q8_0", "v": "q8_0"}}}  # that does change how fast it writes
            self.assertNotEqual(measured.key_of(quantized, {}, measured.SETTINGS), plain)
        self.assertTrue(all(math.isfinite(value) for name, value in measured.SAMPLER.items() if name != "samplers"))


if __name__ == "__main__":
    unittest.main()
