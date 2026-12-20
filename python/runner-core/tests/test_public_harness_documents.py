"""Document questions at a chosen load: the data reader, the load's settings and proof, and the load check.

test_public_harness_documents_real.py runs the same things through the real EvalScope.
"""
import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import cli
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
        for key in ("item_ids", "strata", "prompt_tokens"):
            self.assertEqual(whole[key][:24], small[key])
        # In proportion: no group is more than one item away from its share.
        for stratum in set(whole["strata"]):
            self.assertLess(abs(small["strata"].count(stratum) - whole["strata"].count(stratum) * 24 / 88), 1)


class LoadTests(unittest.TestCase):
    def test_only_document_panels_take_a_load_and_only_a_sensible_one(self):
        for load in ({"concurrency": 1}, {"concurrency": 8, "prompt_cache": True}):
            self.assertEqual(lane.validate_request(request(**load)), request(**load))
        for load in ({"concurrency": 0}, {"concurrency": 9}, {"concurrency": True}, {"concurrency": "4"}, {"concurrency": 2.0}, {"prompt_cache": 1}):
            with self.subTest(load=load), self.assertRaises(lane.HarnessError):
                lane.validate_request(request(**load))
        other = lane.load_panel("ifbench-30-v1")
        self.assertEqual(documents.with_load(request("ifbench-30-v1"), other), (request("ifbench-30-v1"), None))
        for load in ({"concurrency": 1}, {"prompt_cache": False}):
            self.assertIn("only document panels", documents.with_load(request("ifbench-30-v1", **load), other)[1])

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

    def test_an_attached_server_may_not_contradict_the_load(self):
        asked = dict(request(concurrency=4), server={"mode": "attach"})
        panel = lane.load_panel(SMALL)
        for slots, context, problem in ((4, 32768, None), (None, None, None), (2, 32768, "would queue"), (4, 16384, "16384 tokens of context")):
            found = documents.attached_problem(asked, {"slots": slots, "context_tokens_per_slot": context}, panel)
            with self.subTest(slots=slots, context=context):
                self.assertTrue(found is None if problem is None else problem in found, found)

    def test_the_log_shows_how_many_questions_ran_at_once(self):
        def line(event, slot):
            return "0.00.1 I slot %12s: id %2d | task 7 | x\n" % (event, slot)

        up, down = (lambda *slots: "".join(line("launch_slot_", slot) * 3 for slot in slots)), (lambda *slots: "".join(line("release", slot) for slot in slots))
        log = (up(0, 1) + down(0) + up(0, 2) + down(0, 1, 2)).encode()
        self.assertEqual(documents.most_at_once(log, [0]), 3)
        killed = up(0, 1).encode()  # ended without a release, then a new server started
        self.assertEqual(documents.most_at_once(killed + up(2).encode() + down(2).encode(), [0, len(killed)]), 2)
        self.assertEqual((documents.most_at_once(b"", [0]), documents.most_at_once(log, [])), (0, 0))

    def test_a_run_that_did_not_read_whole_documents_at_its_load_gets_no_score(self):
        asked, _ = documents.with_load(request(concurrency=4), lane.load_panel(SMALL))
        panel = dict(lane.load_panel(SMALL), prompt_tokens=[1000, 1000])
        good = {"model_reply": True, "finish_reason": "stop", "input_tokens": 1100, "output_tokens": 50, "reused_input_tokens": 0, "answer_read": True}
        for label, change, at_once, problem in (
                ("fine", {}, 4, None), ("cut off at the limit", {"finish_reason": "max_tokens", "output_tokens": 2048}, 4, None), ("attached, nothing known", {"reused_input_tokens": None}, None, None),
                ("context full", {"finish_reason": "max_tokens", "output_tokens": 900}, 4, "context_was_full"), ("half a document", {"input_tokens": 500}, 4, "whole_document"),
                ("length unknown", {"input_tokens": None}, 4, "whole_document"), ("reused", {"reused_input_tokens": 30}, 4, "reused_prompts"), ("three at once", {}, 3, "load_was_not_reached")):
            with self.subTest(label):
                found = documents.run_problem(asked, panel, [good, dict(good, **change)], at_once)
                self.assertTrue(found is None if problem is None else problem in found, found)
        self.assertIsNone(documents.run_problem(dict(asked, prompt_cache=True), panel, [dict(good, reused_input_tokens=900)] * 2, 4))

    def test_the_report_counts_unread_answers_and_never_guesses_reuse(self):
        self.assertEqual(documents.notes({"input_tokens_cache_read": 7}, {"extracted_prediction": "C"}), {"reused_input_tokens": 7, "answer_read": True})
        self.assertEqual(documents.notes({}, {"extracted_prediction": ""}), {"reused_input_tokens": None, "answer_read": False})
        self.assertIsNone(documents.notes({}, {})["answer_read"])
        asked, _ = documents.with_load(request(concurrency=4), lane.load_panel(SMALL))
        items = [{"model_reply": True, "reused_input_tokens": 7, "answer_read": True}, {"model_reply": True, "reused_input_tokens": 0, "answer_read": False}, {"status": "missing"}]
        seen = documents.load_seen(asked, lane.load_panel(SMALL), items, 4)
        self.assertEqual(seen, {"concurrency": 4, "prompt_cache": False, "most_at_once": 4, "reused_input_tokens": 7, "answers_not_read": 1, "same_letter_passes": 11})
        items[0]["reused_input_tokens"] = None
        for partly in (items, []):
            self.assertIsNone(documents.load_seen(asked, lane.load_panel(SMALL), partly, 4)["reused_input_tokens"])


class LoadCheckTests(unittest.TestCase):
    setUp, made, seal = finished.CompareTests.setUp, finished.CompareTests.made, finished.CompareTests.seal

    def run_at(self, name, concurrency, wrong=(), cached=False, panel=WHOLE, identity=(), **options):
        body = {"seed": 1, "temperature": 0.0, "max_tokens": 4096, "extra_body": {"cache_prompt": cached, "samplers": ["temperature"]}}
        known = {"concurrency": concurrency, "prompt_cache": cached, "generation": body, "server": {"context_tokens": 32768}, **dict(identity)}
        size = len(lane.load_panel(panel)["item_ids"])
        load = {"concurrency": concurrency, "prompt_cache": cached, "same_letter_passes": lane.load_panel(panel)["same_letter_passes"]}
        options["server"] = {"slots": concurrency, **options.get("server", {})}
        return self.made(name, set(range(size - 30, size)) | set(wrong), panel=panel, identity=known, load=load, **options)

    def test_verdicts(self):
        alone = self.run_at("alone", 1)
        for label, wrong, verdict, counts in (("same answers", (), "no_damage_beyond_margin", (0, 0)), ("a collapse", range(40), "damage_beyond_margin", (0, 40)),
                                              ("a few lost", range(8), "unresolved", (0, 8))):
            with self.subTest(label):
                found = public_harness_load.run(alone, self.run_at("loaded", 4, wrong, cached=True), 0.1, 0.05)
                self.assertEqual((found["verdict"], (found["gains"], found["losses"]), found["passed"]["alone"]), (verdict, counts, 58))
                self.assertEqual((found["load"]["loaded"]["concurrency"], found["publishable"], len(found["changed_items"])), (4, False, sum(counts)))

    def test_no_damage_means_nothing_if_the_model_was_guessing(self):
        alone, loaded = (self.run_at(name, load, range(20)) for name, load in (("alone", 1), ("loaded", 4)))  # 38 of 88, where one letter alone gives 32
        found = public_harness_load.run(alone, loaded, 0.1, 0.05)
        self.assertEqual(found["verdict"], "withheld")
        self.assertIn("32 of 88", found["weak_spots"]["alone"][0])
        # A loss that does show is still reported.
        self.assertEqual(public_harness_load.run(alone, self.run_at("worse", 4, range(50)), 0.1, 0.05)["verdict"], "damage_beyond_margin")

    def test_a_weak_run_carries_no_verdict(self):
        loaded = self.run_at("loaded", 4, items=[{"hit_token_cap": True}] * 20)
        found = public_harness_load.run(self.run_at("alone", 1), loaded, 0.1, 0.05)
        self.assertEqual((found["verdict"], found["change_detected"]), ("withheld", None))

    def test_anything_but_the_load_must_be_the_same(self):
        alone = self.run_at("alone", 1)
        for label, loaded, message in (
                ("no load", self.run_at("same", 1), "same load"), ("another file", self.run_at("file", 4, model="b"), "differ in: model"), ("limits", self.run_at("limits", 4, identity={"limits": {"x": 2}}), "differ in: limits"),
                ("sampler", self.run_at("sampler", 4, identity={"generation": {"temperature": 0.5, "extra_body": {}}}), "differ in: generation"), ("less context", self.run_at("context", 4, server={"context_tokens_per_slot": 4096}), "context_tokens_per_slot"),
                ("another build", self.run_at("build", 4, server={"build": "b2"}), "build"), ("another panel", self.made("other"), "only document panels"),
                ("copied replies", self.run_at("copy", 4, attempts=lane._load(alone / "report.json")["attempts"]), "copies of one run")):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                public_harness_load.run(alone, loaded, 0.1, 0.05)
        with self.assertRaisesRegex(lane.HarnessError, "asked 2 questions at once"):
            public_harness_load.run(self.run_at("two", 2), self.run_at("four", 4), 0.1, 0.05)

    def test_the_ordinary_comparison_refuses_two_loads(self):
        with self.assertRaisesRegex(lane.HarnessError, "concurrency"):
            pair.run(self.run_at("alone", 1), self.run_at("loaded", 4, model="b"), 0.1, 0.05)

    def test_command_line(self):
        alone, loaded = self.run_at("alone", 1), self.run_at("loaded", 4)
        shown, command = io.StringIO(), ["public-benchmark", "check-load", "--alone", str(alone), "--loaded", str(loaded), "--margin"]
        with contextlib.redirect_stdout(shown), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(command + ["0.1"]), 0)
            self.assertEqual((cli.main(command + ["5"]), cli.main([*command[:3], str(loaded), *command[4:], "0.1"])), (2, 2))
        self.assertEqual(json.loads(shown.getvalue())["verdict"], "no_damage_beyond_margin")


if __name__ == "__main__":
    unittest.main()
