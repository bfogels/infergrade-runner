"""Document questions at a chosen load: the data reader, the load's settings and proof, and the load check.

test_public_harness_documents_real.py runs the same things through the real EvalScope.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import cli
from infergrade import paired_difference as paired
from infergrade import public_harness as lane
from infergrade import public_harness_compare as pair
from infergrade import public_harness_documents as documents
from infergrade import public_harness_load
import test_public_harness_compare as finished

SMALL, WHOLE = "longbench-v2-docs-24-v1", "longbench-v2-docs-88-v1"
ROW = {"_id": "b", "context": "Clause 1.\n  },\nClause 2.", "question": "Who pays?", "choice_A": "w", "choice_B": "x", "choice_C": "y", "choice_D": "z"}
ASKED = "Read this.\n\n<text>\nClause 1.\n  },\nClause 2.\n</text>\n\nAnswer it.\n\nWho pays?\n\nA) w\nB) x\nC) y\nD) z"


def request(panel=SMALL, context=32768, output=2048, **load):
    return {"request_version": lane.REQUEST_VERSION, "panel": panel, "protocol": "paired_v1", "model": {"label": "m", "path": "/m.gguf", "sha256": "0" * 64},
            "server": {"mode": "managed", "binary": "/s", "binary_sha256": "0" * 64, "context_tokens": context, "gpu_layers": 99},
            "limits": {"output_tokens_per_item": output, "total_output_tokens": 60000, "wall_seconds": 3600, "request_timeout_seconds": 600}, **load}


class DocumentTests(unittest.TestCase):
    def test_the_module_holds_no_prompt_parser_or_scorer(self):
        tree = ast.parse(Path(documents.__file__).read_text(encoding="utf-8"))
        imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)} | {
            name.name for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names}
        self.assertEqual(imported, {"__future__", "json", "pathlib", "re", "typing"})

    def test_the_large_file_is_read_a_record_at_a_time(self):
        rows = [{"_id": "a", "context": "x\ny"}, ROW, {"_id": "c", "context": '  {\n"_id": "b",'}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.json"
            path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            found, total = documents.records(path, ["b", "c"])
        self.assertEqual(([json.loads(line) for line in found.splitlines()], total), (rows[1:], 3))

    def test_only_the_whole_document_with_its_own_question_counts(self):
        self.assertTrue(documents.asked_whole(ROW, ASKED))
        for label, text in (("cut at the end", ASKED.replace("Clause 2.", "Clause")), ("cut in the middle", ASKED.replace("  },\n", "")), ("another question", ASKED.replace("Who", "What")),
                            ("another order", ASKED.replace("A) w\nB) x", "A) x\nB) w")), ("something added", ASKED + "\nBe brief.")):
            with self.subTest(label):
                self.assertFalse(documents.asked_whole(ROW, text))
        metadata = {"_id": "b"}
        self.assertFalse(lane._binding_problem("longbench_v2", ROW, [{"content": ASKED}], metadata))
        for asked, recorded in ((ASKED[:-1], metadata), (ASKED, {"_id": "a"}), (ASKED, None)):
            self.assertTrue(lane._binding_problem("longbench_v2", ROW, [{"content": asked}], recorded))

    def test_the_panels_fit_32k_and_the_small_one_is_the_start_of_the_whole(self):
        whole, small = lane.load_panel(WHOLE), lane.load_panel(SMALL)
        for panel in (whole, small):
            self.assertEqual(len(panel["item_ids"]), len(panel["prompt_tokens"]))
            self.assertLess(max(panel["prompt_tokens"]), 28672)
            for size, stratum in zip(panel["prompt_tokens"], panel["strata"]):
                self.assertEqual(stratum.endswith("under 16K"), size < 16384)
        self.assertEqual((whole["selection_items"], len(small["item_ids"])), (24, 24))
        for key in ("item_ids", "strata", "prompt_tokens"):
            self.assertEqual(whole[key][:24], small[key])
        # In proportion: no group is more than one item away from its share.
        for stratum in set(whole["strata"]):
            self.assertLess(abs(small["strata"].count(stratum) - whole["strata"].count(stratum) * 24 / 88), 1)


class LoadTests(unittest.TestCase):
    def test_only_document_panels_take_a_load_and_only_a_sensible_one(self):
        for load in ({"concurrency": 1}, {"concurrency": 16, "prompt_cache": True}):
            self.assertEqual(lane.validate_request(request(**load)), request(**load))
        for load in ({"concurrency": 0}, {"concurrency": 17}, {"concurrency": True}, {"concurrency": "4"}, {"concurrency": 2.0}, {"prompt_cache": 1}):
            with self.subTest(load=load), self.assertRaises(lane.HarnessError):
                lane.validate_request(request(**load))
        other = lane.load_panel("ifbench-30-v1")
        self.assertEqual(documents.with_load(request("ifbench-30-v1"), other), (request("ifbench-30-v1"), None))
        self.assertIn("only document panels", documents.with_load(request("ifbench-30-v1", prompt_cache=False), other)[1])

    def test_panels_of_single_questions_may_be_asked_several_at_once_and_others_may_not(self):
        # Nothing is added to a request that names no load, so earlier runs keep their identity.
        for name in ("ifbench-30-v1", "mmlu-pro-28-v1", "bbeh-mini-46-v1"):
            asked = request(name, concurrency=4)
            self.assertEqual(documents.with_load(asked, lane.load_panel(name)), (asked, None))
            self.assertEqual(documents.load_of(asked), {"concurrency": 4})
        for name in ("scicode-6-v1", "bfcl-multi-turn-40-v1", "bfcl-single-turn-40-v1", "mrcr-2needle-12-v1"):
            self.assertIn("one question at a time", documents.with_load(request(name, concurrency=2), lane.load_panel(name))[1])
            self.assertIsNone(documents.with_load(request(name, concurrency=1), lane.load_panel(name))[1])

    def test_a_context_that_cannot_hold_the_longest_question_is_refused_before_anything_starts(self):
        longest = max(lane.load_panel(SMALL)["prompt_tokens"])
        self.assertIsNone(documents.with_load(request(context=longest + 2048), lane.load_panel(SMALL))[1])
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "out"
            with self.assertRaisesRegex(lane.HarnessError, "context_tokens of at least %d" % (longest + 2048)):
                lane.run(request(context=longest + 2047), out, Path(temporary) / "cache")
            self.assertFalse((out / "run.json").exists())

    def test_the_load_reaches_the_harness_the_server_every_request_and_the_identity(self):
        plain, _ = documents.with_load(request(), lane.load_panel(SMALL))
        busy, _ = documents.with_load(request(concurrency=4, prompt_cache=True), lane.load_panel(SMALL))
        self.assertEqual((documents.load_of(plain), documents.load_of(busy)), ({"concurrency": 1, "prompt_cache": False}, {"concurrency": 4, "prompt_cache": True}))
        for asked, slots, cached in ((plain, "1", False), (busy, "4", True)):
            command = lane.harness_command(Path("/h"), asked, lane.load_panel(SMALL), "u", Path("/d"), Path("/w"))
            self.assertEqual(command[command.index("--eval-batch-size") + 1], slots)
            self.assertIs(json.loads(command[command.index("--generation-config") + 1])["extra_body"]["cache_prompt"], cached)
            self.assertEqual(json.loads(command[command.index("--dataset-args") + 1]), {"longbench_v2": {"local_path": "/d"}})
        self.assertNotIn("cache_prompt", lane.generation_config(request("ifbench-30-v1"))["extra_body"])
        identities = [lane._identity(asked, lane.load_panel(SMALL), {}, 1) for asked in (plain, busy)]
        self.assertEqual([documents.load_of(identity) for identity in identities], [documents.load_of(plain), documents.load_of(busy)])
        self.assertEqual(documents.load_of(lane._identity(request("ifbench-30-v1"), lane.load_panel("ifbench-30-v1"), {}, 1)), {})

    def test_the_code_digest_covers_this_adapter_for_its_own_panels_only(self):
        def code(panel):
            asked, _ = documents.with_load(request(panel), lane.load_panel(panel))
            return lane._identity(asked, lane.load_panel(panel), {}, 1)["runner"]["lane_sha256"]

        others = ("ifbench-30-v1", "super-gpqa-26-v1", "mrcr-2needle-12-v1", "mmlu-pro-28-v1")
        before = [code(panel) for panel in (SMALL, *others)]
        self.assertEqual(set(before[1:]), {lane._digest([lane._sha256_file(Path(module.__file__)) for module in (lane, lane.inspect_log)])}, "the server packet computes it like this")
        with tempfile.TemporaryDirectory() as folder:
            changed = Path(folder) / "adapter.py"
            changed.write_text(Path(documents.__file__).read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
            with mock.patch.object(documents, "__file__", str(changed)):
                after = [code(panel) for panel in (SMALL, *others)]
        self.assertNotEqual(after[0], before[0])
        self.assertEqual(after[1:], before[1:])

    def test_an_attached_server_must_say_that_the_documents_fit(self):
        asked = dict(request(concurrency=4), server={"mode": "attach"})
        panel = lane.load_panel(SMALL)
        for slots, context, problem in ((4, 32768, None), (None, 32768, None), (None, None, "cut documents without a word"), (2, 32768, "would queue"), (4, 16384, "16384 tokens of context")):
            found = documents.attached_problem(asked, {"slots": slots, "context_tokens_per_slot": context}, panel)
            with self.subTest(slots=slots, context=context):
                self.assertTrue(found is None if problem is None else problem in found, found)
        silent, vllm = {"context_tokens_per_slot": None}, {"data": [{"id": "other", "max_model_len": 9}, {"id": "m", "max_model_len": 40960}]}
        self.assertEqual([documents.attached_context(seen, models, "m") for seen, models in (({"context_tokens_per_slot": 8192}, vllm), (silent, vllm), (silent, {"data": [{"id": "m"}]}), (silent, {}), (silent, None))],
                         [8192, 40960, None, None, None])

    def test_the_log_shows_how_many_questions_ran_at_once_and_for_how_long(self):
        def line(event, slot, at):
            return "0.%02d.500.000 I slot %12s: id %2d | task 7 | x\n" % (at, event, slot)

        def work(*events):
            return "".join(line("launch_slot_" if slot >= 0 else "release", abs(slot) - 1, at) * 3 for at, slot in events).encode()  # 2 starts slot 1, -2 ends it

        found = documents.work_at_once(work((0, 1), (1, 2), (5, -1), (7, -2)), [0], 2)
        self.assertEqual(found, {"most_at_once": 2, "share_of_time_at_full_load": round(4 / 7, 3)})
        killed = work((0, 1), (1, 2))  # ended without a release, then a new server started with its clock at zero
        found = documents.work_at_once(killed + work((0, 3), (1, -3)), [0, len(killed)], 3)
        self.assertEqual(found, {"most_at_once": 2, "share_of_time_at_full_load": 0.0})
        self.assertEqual(documents.work_at_once(work((0, 1), (0, -1)).replace(b"0.00.500.000 ", b""), [0], 1), {"most_at_once": 1, "share_of_time_at_full_load": None})
        self.assertEqual(documents.work_at_once(b"", [0], 1)["most_at_once"], 0)

    def test_a_run_that_did_not_read_whole_documents_at_its_load_gets_no_score(self):
        asked, _ = documents.with_load(request(concurrency=4), lane.load_panel(SMALL))
        panel = dict(lane.load_panel(SMALL), prompt_tokens=[1000, 1000])
        good = {"model_reply": True, "finish_reason": "stop", "input_tokens": 1100, "output_tokens": 50, "reused_input_tokens": 0, "answer_read": True}
        for label, change, at_once, problem in (
                ("fine", {}, 4, None), ("cut off at the limit", {"finish_reason": "max_tokens", "output_tokens": 2048}, 4, None), ("reuse unknown", {"reused_input_tokens": None}, 4, "did_not_say_whether"),
                ("context full", {"finish_reason": "max_tokens", "output_tokens": 900}, 4, "context_was_full"), ("half a document", {"input_tokens": 500}, 4, "whole_document"),
                ("length unknown", {"input_tokens": None}, 4, "whole_document"), ("reused", {"reused_input_tokens": 30}, 4, "reused_prompts"), ("three at once", {}, 3, "load_was_not_reached"),
                ("nothing seen", {}, 0, "load_was_not_reached"), ("five at once", {}, 5, "more_at_once_than_asked"), ("nine at once", {}, 9, "more_at_once_than_asked")):
            with self.subTest(label):
                found = documents.run_problem(asked, panel, [good, dict(good, **change)], at_once)
                self.assertTrue(found is None if problem is None else problem in found, found)
        self.assertIsNone(documents.run_problem(dict(asked, server={"mode": "attach"}), panel, [dict(good, reused_input_tokens=None)] * 2, None))
        self.assertIsNone(documents.run_problem(dict(asked, prompt_cache=True), panel, [dict(good, reused_input_tokens=900)] * 2, 4))

    def test_the_report_counts_unread_answers_and_never_guesses_reuse(self):
        self.assertEqual(documents.notes({"input_tokens_cache_read": 7}, {"extracted_prediction": "C"}), {"reused_input_tokens": 7, "answer_read": True})
        self.assertEqual(documents.notes({}, {"extracted_prediction": ""}), {"reused_input_tokens": None, "answer_read": False})
        self.assertIsNone(documents.notes({}, {})["answer_read"])
        asked, _ = documents.with_load(request(concurrency=4), lane.load_panel(SMALL))
        items = [{"model_reply": True, "reused_input_tokens": 7, "answer_read": True}, {"model_reply": True, "reused_input_tokens": 0, "answer_read": False}, {"status": "missing"}]
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "server.log"
            log.write_text("load_tensors:   CPU_Mapped model buffer size =   10.50 MiB\nload_tensors:        CUDA0 model buffer size =  2000.00 MiB\n"
                           + "".join("I slot launch_slot_: id %2d | task 1 | x\n" % slot for slot in range(4)))
            seen = documents.load_seen(asked, lane.load_panel(SMALL), items, log, [{"asked": True, "server_log_start": 0}, {"number": 2}])
            log.unlink()
            self.assertEqual(documents.load_seen(asked, lane.load_panel(SMALL), items, log, [])["most_at_once"], 0)
        self.assertEqual(seen, {"concurrency": 4, "prompt_cache": False, "most_at_once": 4, "share_of_time_at_full_load": None,
                                "model_mb_by_device": {"CPU": 10.5, "CUDA0": 2000.0}, "reused_input_tokens": 7, "answers_not_read": 1, "same_letter_passes": 11})
        items[0]["reused_input_tokens"] = None
        for partly in (items, []):
            attached = documents.load_seen(asked, lane.load_panel(SMALL), partly, None, [])
            self.assertEqual((attached["reused_input_tokens"], attached["most_at_once"]), (None, None))


class LoadCheckTests(unittest.TestCase):
    """The last 30 questions are wrong everywhere, so 34 of the 64 confirmation questions are right."""
    setUp, made, seal = finished.CompareTests.setUp, finished.CompareTests.made, finished.CompareTests.seal

    def run_at(self, name, concurrency, wrong=(), cached=False, panel=WHOLE, identity=(), **options):
        known = {"concurrency": concurrency, "prompt_cache": cached, "server": {"context_tokens": 32768}, **dict(identity)}
        size = len(lane.load_panel(panel)["item_ids"])
        load = {"concurrency": concurrency, "prompt_cache": cached, "model_mb_by_device": {"CUDA0": 1.0}, "reused_input_tokens": 88 * 20 * cached, **dict(options.pop("load", {}))}
        rows = options.pop("items", [])
        options["items"] = [{"answer_read": True, **row} for row in [*rows, *[{}] * (size - len(rows))]]
        options["server"] = {"slots": concurrency, "context_tokens_per_slot": 32768, **options.get("server", {})}
        return self.made(name, set(range(58, size)) | set(wrong), panel=panel, identity=known, load=load, **options)

    def check(self, alone, loaded, margin=0.1):
        return public_harness_load.run(alone, loaded, margin, 0.05)

    def test_observed_slots_must_confirm_the_recorded_concurrency(self):
        for asked, slots in ((4, 4), (1, 1)):
            pair.load(self.run_at("matched", asked, server={"slots": slots}))
        for asked, slots in ((4, 1), (4, None), (True, 1), (4.0, 4), (documents.MAX_CONCURRENCY + 1, documents.MAX_CONCURRENCY + 1)):
            with self.subTest(asked=asked, slots=slots), self.assertRaisesRegex(lane.HarnessError, "concurrency"):
                pair.load(self.run_at("mismatch", asked, server={"slots": slots}))

    def test_results(self):
        alone = self.run_at("alone", 1)
        for label, wrong, result, lost in (("same answers", (), "no_loss_beyond_margin", 0), ("a collapse", range(24, 54), "loss_beyond_margin", 30), ("a few lost", range(24, 27), "unresolved", 3)):
            with self.subTest(label):
                found = self.check(alone, self.run_at("loaded", 4, wrong, cached=True))
                part = found["confirmation"]
                self.assertEqual((found["result"], part["items"], part["answers"]["gained"], part["answers"]["lost"]), (result, 64, 0, lost))
                self.assertEqual((part["passed"], len(part["changed_items"])), ({"alone": 34, "loaded": 34 - lost}, lost))
                self.assertEqual((found["load"]["loaded"]["concurrency"], found["publishable"]), (4, False))

    def test_gains_on_the_questions_used_for_choosing_cannot_hide_losses_on_the_others(self):
        found = self.check(self.run_at("alone", 1, range(4)), self.run_at("loaded", 4, range(32, 36)))  # level over all 88
        self.assertEqual((found["selection"]["answers"]["gained"], found["selection"]["answers"]["lost"], found["selection"]["items"]), (4, 0, 24))
        self.assertEqual((found["confirmation"]["answers"]["gained"], found["confirmation"]["answers"]["lost"]), (0, 4))
        self.assertEqual((found["result"], found["confirmation"]["outcome"]), ("unresolved", "loss_detected"))
        self.assertNotIn("passed", found, "no total over both parts may be shown")
        self.assertNotIn("items", found)
        # And the other way round: a loss while choosing does not count against the confirmed setup.
        self.assertEqual(self.check(self.run_at("plain", 1), self.run_at("busy", 4, range(8)))["result"], "no_loss_beyond_margin")

    def test_cut_off_replies_that_could_change_the_result_limit_it(self):
        cut = {"hit_token_cap": True, "finish_reason": "max_tokens", "output_tokens": 4096}
        alone = self.run_at("alone", 1)
        for count, result in ((1, "no_loss_beyond_margin"), (5, "holds_only_as_graded"), (8, "withheld")):
            with self.subTest(count=count):
                found = self.check(alone, self.run_at("loaded", 4, items=[{}] * 24 + [cut] * count))
                part = found["confirmation"]
                self.assertEqual((found["result"], part["cut_off_or_unread_check"]["cut_off"]["loaded"]), (result, count))
                self.assertAlmostEqual(part["loss_still_possible"], -paired.score_interval(0, count, 64)[0])
        self.assertIn("8 of 64 replies were cut off", part["weak_spots"]["loaded"])  # under a tenth of all 88
        early = self.check(alone, self.run_at("early", 4, items=[cut] * 8))
        self.assertEqual((early["result"], early["confirmation"]["cut_off_or_unread_check"]["in_either_run"]), ("no_loss_beyond_margin", 0))

    def test_the_baseline_must_be_one_at_a_time_without_the_cache(self):
        proper, cached = self.run_at("proper", 1), self.run_at("cached", 1, range(24, 39), cached=True)
        loaded = self.run_at("loaded", 4, range(24, 39), cached=True)
        self.assertEqual(self.check(proper, loaded)["result"], "loss_beyond_margin")
        self.assertEqual(self.check(proper, cached)["result"], "loss_beyond_margin")
        for first, second in ((cached, loaded), (cached, proper), (loaded, proper)):  # a hidden loss, and swapped roles
            with self.assertRaisesRegex(lane.HarnessError, "needs concurrency 1 and prompt_cache false"):
                self.check(first, second)

    def test_replies_that_could_not_be_read_limit_the_result_like_cut_off_ones(self):
        unread, rest = {"answer_read": False}, [{}] * 24
        found = self.check(self.run_at("alone", 1, items=rest + [{}] * 34 + [unread] * 30), self.run_at("loaded", 4, items=rest + [{}] * 34 + [unread] * 30))
        self.assertEqual(found["result"], "withheld")
        self.assertIn("in 30 of 64 replies EvalScope could not read an answer", found["confirmation"]["weak_spots"]["alone"])
        # Five unread when alone are read and right under load: they hide five real losses.
        alone = self.run_at("hidden", 1, range(24, 29), items=rest + [unread] * 5)
        found = self.check(alone, self.run_at("hiding", 4, range(30, 35)), margin=0.12)
        self.assertEqual((found["confirmation"]["answers"]["gained"], found["confirmation"]["answers"]["lost"]), (5, 5))
        self.assertEqual((found["result"], found["confirmation"]["cut_off_or_unread_check"]["not_read"]), ("holds_only_as_graded", {"alone": 5, "loaded": 0}))

    def test_the_same_unreadable_reply_in_both_runs_is_no_change(self):
        both = [{}] * 24 + [{"answer_read": False, "reply_sha256": "same"}] * 2
        alone, loaded = (self.run_at(name, load, range(24, 26), items=both) for name, load in (("alone", 1), ("loaded", 4)))
        found = self.check(alone, loaded)
        self.assertEqual((found["result"], found["confirmation"]["cut_off_or_unread_check"]["in_either_run"]), ("no_loss_beyond_margin", 0))
        other = self.run_at("other", 4, range(24, 26), items=[{}] * 24 + [{"answer_read": False, "reply_sha256": "another"}] * 2)
        self.assertEqual(self.check(alone, other)["result"], "holds_only_as_graded")
        cut = [{}] * 24 + [{"answer_read": False, "reply_sha256": "same", "hit_token_cap": True, "finish_reason": "max_tokens", "output_tokens": 4096}] * 2
        self.assertEqual(self.check(self.run_at("one", 1, range(24, 26), items=cut), self.run_at("two", 4, range(24, 26), items=cut))["result"], "holds_only_as_graded")

    def test_only_a_verdict_that_changes_makes_a_result_depend_on_the_count(self):
        loaded = self.run_at("loaded", 4, items=[{}] * 24 + [{"answer_read": False, "reply_sha256": "x"}] * 5)
        found = self.check(self.run_at("alone", 1), loaded, margin=0.2)
        ways = found["confirmation"]["cut_off_or_unread_check"]
        self.assertEqual({ways[name]["verdict"] for name in ("as_graded", "all_counted_as_lost", "all_counted_as_won")}, {"no_damage_beyond_margin"})
        self.assertEqual((ways["all_counted_as_lost"]["change_detected"], found["result"]), ("loss", "no_loss_beyond_margin"))

    def two_files(self, wrong=(), other=(), **options):
        return pair.run(self.run_at("q8", 4, wrong, **options), self.run_at("q4", 4, other, model="b", **options), options.pop("margin", 0.1), 0.05)

    def test_the_ordinary_comparison_follows_the_same_rules_on_these_panels(self):
        good = self.two_files()
        self.assertEqual((good["metrics"]["accuracy"]["verdict"], good["notes"][-2:]), ("no_damage_beyond_margin", documents.NOTES))
        guessed = self.two_files(range(26), range(26))  # both pass 32 of 88, as naming one letter does
        self.assertEqual((guessed["metrics"]["accuracy"]["verdict"], guessed["metrics"]["accuracy"]["outcome"]), ("withheld", "withheld"))
        self.assertIn("passed 32 of 88. Always naming the same letter passes 32", guessed["weak_spots"]["comparator"][0])
        self.assertEqual(self.two_files((), range(40))["metrics"]["accuracy"]["verdict"], "damage_beyond_margin")
        unread = self.two_files(items=[{"answer_read": False}] * 20)
        self.assertEqual(unread["metrics"]["accuracy"]["verdict"], "withheld")
        self.assertIn("in 20 of 88 replies", unread["weak_spots"]["candidate"][0])
        few = self.two_files(items=[{"answer_read": False}] * 8)["metrics"]["accuracy"]
        self.assertEqual((few["budget_specific"], few["cut_off_check"]["cut_off_in_either"]), (True, 8))

    def test_a_wide_margin_needs_a_model_that_could_lose_that_much(self):
        alone, loaded = self.run_at("alone", 1), self.run_at("loaded", 4, range(24, 28))  # 34 of 64: 20 points above naming one letter
        self.assertEqual([self.check(alone, loaded, margin)["result"] for margin in (0.18, 0.25)], ["no_loss_beyond_margin", "withheld"])

    def test_the_output_says_that_caching_was_hardly_tested(self):
        alone = self.run_at("alone", 1)
        notes = " ".join(self.check(alone, self.run_at("cached", 4, cached=True))["notes"])
        self.assertIn("caching was hardly tested", notes)
        self.assertIn("reused 1760 of 8800 prompt tokens", notes)
        self.assertNotIn("caching", " ".join(self.check(alone, self.run_at("plain", 4))["notes"]))

    def test_another_share_per_card_is_noted_and_not_refused(self):
        found = self.check(self.run_at("alone", 1, load={"model_mb_by_device": {"CUDA0": 9.0, "CUDA1": 11.0}}), self.run_at("loaded", 4, load={"model_mb_by_device": {"CUDA0": 10.0, "CUDA1": 10.0}}))
        self.assertEqual(found["result"], "no_loss_beyond_margin")
        self.assertIn("shared out differently", " ".join(found["notes"]))

    def test_the_small_panel_confirms_nothing(self):
        found = self.check(self.run_at("alone", 1, panel=SMALL), self.run_at("loaded", 4, panel=SMALL))
        self.assertEqual((found["result"], found["confirmation"], found["selection"]["items"]), ("withheld", None, 24))

    def test_the_guide_and_the_output_say_what_64_questions_can_rule_out(self):
        found = self.check(self.run_at("alone", 1), self.run_at("loaded", 4), margin=0.05)
        self.assertEqual(found["result"], "unresolved", "no panel of 64 can clear 5 points")
        self.assertIn("a loss of up to 5.7 points is still possible; without a single changed answer it would be 5.7", found["says"])
        guide = (lane.runner_root() / "runtime/public_harness/longbench_v2/README.md").read_text(encoding="utf-8")
        needed = next(passed for passed in range(65) if lane.wilson_score_interval(passed, 64, 0.95)[0] > 21 / 64)
        self.assertIn("needs %d of the 64" % needed, guide)
        for gained, lost in ((0, 0), (0, 1), (0, 2), (1, 1), (2, 2), (4, 4)):
            low = -100 * paired.score_interval(gained, lost, 64)[0]
            self.assertIn("| %d | %d | %.1f points |" % (gained, lost, low), guide)

    def test_no_loss_means_nothing_if_the_model_was_guessing(self):
        alone, loaded = (self.run_at(name, load, range(24, 32)) for name, load in (("alone", 1), ("loaded", 4)))  # 26 of 64, where one letter alone gives 21
        found = self.check(alone, loaded)
        self.assertEqual(found["result"], "withheld")
        self.assertIn("passed 26 of 64. Always naming the same letter passes 21", found["confirmation"]["weak_spots"]["alone"][0])
        # A loss that does show is still reported.
        self.assertEqual(self.check(alone, self.run_at("worse", 4, range(24, 58)))["result"], "loss_beyond_margin")

    def test_anything_but_the_load_must_be_the_same(self):
        alone = self.run_at("alone", 1)
        for label, loaded, message in (
                ("no load", self.run_at("same", 1), "same load"), ("another file", self.run_at("file", 4, model="b"), "differ in: model"), ("limits", self.run_at("limits", 4, identity={"limits": {"output_tokens_per_item": 4096, "x": 2}}), "differ in: limits"),
                ("sampler", self.run_at("sampler", 4, identity={"protocol": "reference_v1"}, temperature=0.5), "differ in: generation"), ("less context", self.run_at("context", 4, server={"context_tokens_per_slot": 4096}), "context_tokens_per_slot"),
                ("another build", self.run_at("build", 4, server={"build": "b2"}), "build"), ("another panel", self.made("other"), "only document panels"), ("itself", alone, "with itself"),
                ("other devices", self.run_at("metal", 4, load={"model_mb_by_device": {"MTL0": 1.0}}), "different devices"), ("copied replies", self.run_at("copy", 4, attempts=lane._load(alone / "report.json")["attempts"]), "copies of one run")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                self.check(alone, loaded)

    def test_the_ordinary_comparison_refuses_two_loads(self):
        with self.assertRaisesRegex(lane.HarnessError, "concurrency"):
            pair.run(self.run_at("alone", 1), self.run_at("loaded", 4, model="b"), 0.1, 0.05)

    def test_command_line(self):
        alone, loaded = self.run_at("alone", 1), self.run_at("loaded", 4)
        shown, command = io.StringIO(), ["public-benchmark", "check-load", "--alone", str(alone), "--loaded", str(loaded), "--margin"]
        with contextlib.redirect_stdout(shown), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(command + ["0.1"]), 0)
            self.assertEqual((cli.main(command + ["5"]), cli.main([*command[:3], str(loaded), *command[4:], "0.1"])), (2, 2))
        self.assertEqual(json.loads(shown.getvalue())["result"], "no_loss_beyond_margin")


if __name__ == "__main__":
    unittest.main()
