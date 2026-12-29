"""MRCR one bin at a time: the pinned panels, what cannot be measured at a length, and the component workflow.

RealTests run the real, pinned EvalScope against a stand-in model server. No model runs, so no score here says anything
about a model. They are opt-in and need 192 MB of data:
  infergrade public-benchmark prepare --harness evalscope --panel mrcr-8needle-32k-24-v1
  INFERGRADE_TEST_PUBLIC_HARNESS=1 INFERGRADE_MRCR_CARD=<README.md of the pinned dataset> python3 -m unittest test_mrcr
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile
import threading
import unittest
from unittest import mock

from infergrade import mrcr_component as component
from infergrade import public_benchmark_plans as plans
from infergrade import public_harness as lane
from infergrade import public_harness_mrcr as mrcr
import test_public_harness_compare as fixtures
from test_public_harness import make_request
from test_public_harness_real import completed_requests

SPEC = importlib.util.spec_from_file_location("mrcr_upstream", str(lane.runner_root() / "scripts/mrcr_upstream.py"))
upstream = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(upstream)
WHOLE, SHORT = "mrcr-8needle-32k-v1", "mrcr-8needle-32k-24-v1"
SAMPLER = {"settings": {"temperature": 1.0, "top_p": 0.95}, "source": "https://huggingface.co/org/model/blob/" + "a" * 40 + "/README.md"}


DONE = {"version", "scope", "state", "plan_sha256", "answered", "mean_score", "cut_off", "regrade", "seconds_charged", "context_tokens", "input_tokens", "reply_limit", "seed", "model_sha256"}
OPEN = {"attempts", "stopped_by", "wall_seconds", "needs_context_tokens"}


def asked(panel, output=None, **more):
    return argparse.Namespace(**{"panel": panel, "output": output, "advance": False, "setups": None, "packet_a": None, "request_file": None, **more})


class PanelTests(unittest.TestCase):
    def test_every_bin_up_to_128k_is_pinned_once_per_needle_count(self):
        bins = {name: lane.load_panel(name) for name in component.panels()}
        whole = {name: panel for name, panel in bins.items() if "first_of" not in panel and "part_of" not in panel}
        self.assertEqual({(panel["needles"], *panel["tokens"]) for panel in whole.values()},
                         {(needles, low, high) for needles in (2, 4, 8) for _, low, high, _ in upstream.BINS})
        # The parts of one bin: the short screen, which is batch 1 of the capability index, its standard tier's first 48, and its batches 2 to 4.
        self.assertEqual((len(whole), sorted(set(bins) - set(whole))), (15, [SHORT, "mrcr-8needle-32k-48-v1", *("mrcr-8needle-32k-batch-%d-v1" % number for number in (2, 3, 4))]))
        seen = [item for panel in whole.values() for item in panel["item_ids"]]
        self.assertEqual(len(seen), len(set(seen)))
        for name, panel in whole.items():
            with self.subTest(name):
                low, high = panel["tokens"]
                self.assertEqual(len(panel["prompt_tokens"]), len(panel["item_ids"]))
                self.assertTrue(all(low - 900 < tokens < high for tokens in panel["prompt_tokens"]), "answers have at most 867 tokens")
                self.assertTrue(94 <= len(panel["item_ids"]) <= panel["bin_items"] <= 106)
                self.assertEqual(panel["item_ids"], sorted(panel["item_ids"], key=lambda item: hashlib.sha256(("mrcr-v1:" + item).encode()).hexdigest()))
                self.assertEqual((panel["dataset"]["sha256"], panel["dataset"]["size_bytes"]), upstream.FILES[panel["dataset"]["file"]])
                self.assertEqual((lane._resources() / "panels" / (name + ".json")).read_text(encoding="utf-8"), upstream.text_of(panel))

    def test_the_short_panel_is_the_start_of_its_bin(self):
        short, whole = lane.load_panel(SHORT), lane.load_panel(WHOLE)
        for key in ("item_ids", "prompt_tokens"):
            self.assertEqual(short[key], whole[key][:24])
        self.assertNotEqual(short["rows_sha256"], whole["rows_sha256"])

    def test_the_first_mrcr_panel_and_the_prepared_harness_keep_their_identity(self):
        """Saved runs, Hub and the prepared folder of every EvalScope panel depend on these."""
        self.assertEqual(lane._digest(lane.load_panel("mrcr-2needle-12-v1")), "fe1664889768c8b42c7ad93ebf4a7152a2549a7913bccc9011bdfb8cb3ba1bc5")
        self.assertEqual(lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), Path("/c")).name, "evalscope-1.16.0-0ae48af86427")


    def test_the_code_digest_covers_the_length_checks_only_where_they_act(self):
        """The server packet works out the digest for the first panel itself."""
        def digest(name):
            return lane._identity({"request_version": lane.REQUEST_VERSION, "protocol": "paired_v1", "model": {"label": "m"}, "limits": {"output_tokens_per_item": 9, "request_timeout_seconds": 9},
                                   "server": {"mode": "attach", "url": "u"}}, lane.load_panel(name), {}, None)["runner"]["lane_sha256"]

        shared = [lane.__file__, lane.inspect_log.__file__]
        self.assertEqual(digest("mrcr-2needle-12-v1"), lane._digest([lane._sha256_file(Path(name)) for name in shared]))
        self.assertEqual(digest(SHORT), lane._digest([lane._sha256_file(Path(name)) for name in [*shared, mrcr.__file__]]))


class LengthTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def test_a_setup_that_cannot_hold_the_longest_conversation_and_a_reply_is_refused(self):
        panel = lane.load_panel(WHOLE)
        need = max(panel["prompt_tokens"]) + 2048
        self.assertIsNone(mrcr.room_problem(panel, 2048, need))
        self.assertIn("must be at least %d and is %d" % (need, need - 1), mrcr.room_problem(panel, 2048, need - 1))
        self.assertIn("by this model's own tokenizer", mrcr.room_problem(panel, 2048, need, longest=need))
        self.assertIsNone(mrcr.room_problem(panel, 2048, None), "an attached server may not say how much it has")
        for other in ("mrcr-2needle-12-v1", "ifbench-30-v1"):
            self.assertIsNone(mrcr.room_problem(lane.load_panel(other), 2048, 512))

    def test_the_refusal_comes_before_anything_is_loaded_and_leaves_no_run(self):
        request = dict(make_request(self.work), panel=WHOLE)
        with mock.patch.object(lane, "_verified") as verified, self.assertRaisesRegex(lane.HarnessError, WHOLE + " does not fit"):
            lane.run(request, self.work / "out", self.work / "cache")
        verified.assert_not_called()
        self.assertEqual([path.name for path in (self.work / "out").iterdir()], [".lock"])

    def test_the_two_refusals_can_be_read_back_from_a_saved_attempt(self):
        panel = lane.load_panel(WHOLE)
        self.assertEqual(mrcr.misfit("refused: " + mrcr.room_problem(panel, 2048, 8192)), ("context_too_small", 33765))
        self.assertEqual(mrcr.misfit("refused: " + mrcr.template_problem(panel)), ("chat_template_refuses_the_conversation", None))
        for other in ("finished", "interrupted", "refused: port 9 is taken; try again later", "context_was_full_before_a_reply_ended"):
            self.assertIsNone(mrcr.misfit(other))

    def test_replies_to_a_shortened_conversation_or_in_a_full_context_get_no_score(self):
        panel = dict(lane.load_panel(WHOLE), prompt_tokens=[20000, 30000])
        good = {"model_reply": True, "finish_reason": "stop", "output_tokens": 300, "input_tokens": 33000}

        def problem(**change):
            return mrcr.run_problem(2048, panel, [good, {**good, **change}])

        self.assertIsNone(problem())
        self.assertIsNone(problem(finish_reason="max_tokens", output_tokens=2048), "a reply at its own limit is upstream's to grade")
        for tokens in (300, None):
            self.assertEqual(problem(finish_reason="max_tokens", output_tokens=tokens), "context_was_full_before_a_reply_ended")
        self.assertIsNone(problem(output_tokens=None))
        self.assertEqual(problem(finish_reason="max_tokens", output_tokens=None, input_tokens=None), "server_did_not_show_that_it_read_a_whole_conversation")
        for tokens in (None, 22499):
            self.assertEqual(problem(input_tokens=tokens), "server_did_not_show_that_it_read_a_whole_conversation")
        self.assertIsNone(problem(input_tokens=None, model_reply=False), "no reply is already no score")


class ComponentTests(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.CompareTests()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        spec = lane.harness_pins(lane.load_pins(), "evalscope")
        self.harness = {"name": spec["name"], "lock_sha256": spec["lock_sha256"], "packages": spec["packages"]}

    def made(self, name, scores, panel=SHORT, identity=(), state="complete", outcome="finished", generations=None, regrade=(), **more):
        attempts = [{"started_unix": 1766500000, "wall_seconds": 600.2, "outcome": outcome, "server_logged": {"generations": len(scores) if generations is None else generations}}]
        server = {"context_tokens": 40960, "gpu_layers": 9, **dict(identity).get("server", {})}
        launch = lane.server_command({"model": {"label": "a", "path": "<model>"}, "server": {"binary": "<llama-server>", **server}}, 5000, 1) if server.get("mode") != "attach" else None
        limits = {"output_tokens_per_item": 4096, "wall_seconds": 3600}
        folder = self.case.made(name, panel=panel, scores=scores, temperature=1.0, attempts=attempts, state=state, server={"context_tokens_per_slot": 40960}, seal=False, model_label="a",
                                identity={"protocol": "reference_v1", "harness": self.harness, "port": 5000, "limits": limits, **dict(identity), "server": server}, **more)
        report = lane._load(folder / "report.json")
        report["attempts"][0]["server"], report["requested_server"] = report["reported_server"], launch and {"arguments": launch}
        (folder / "report.json").write_text(json.dumps(report))
        self.case.seal(folder, ("mrcr_score",), regrade)
        (folder / "private").mkdir(exist_ok=True)
        (folder / "private/server.log").touch()
        (folder / "run.json").write_text(json.dumps({"identity": report["identity"], "identity_sha256": report["identity_sha256"], "state": state, "attempts": report["attempts"]}))
        return folder

    def read(self, folder, panel=SHORT):
        found = plans.component(asked(panel, folder), None)["result"]
        self.assertEqual(set(found), DONE if found["state"] == "complete" else DONE | OPEN)
        self.assertEqual(found["plan_sha256"], lane._digest(component.plan(panel)))
        if found["state"] != "complete":
            self.assertEqual((found["mean_score"], found["cut_off"], found["input_tokens"]), (None, None, None))
        return found

    def test_plans_name_the_bin_and_leave_the_open_decision_open(self):
        bundle = plans.component(asked(WHOLE), None)
        self.assertEqual((bundle["result"], bundle["plan"]["needles"], bundle["plan"]["tokens"], bundle["plan"]["screen"]), (None, 8, [16385, 32768], False))
        self.assertTrue(plans.component(asked(SHORT), None)["plan"]["screen"])
        listed = next(part for part in plans.component(asked(None), None)["components"] if part["id"] == "mrcr")
        self.assertEqual((listed["available"], listed["target"], len(listed["options"])), (None, None, 20))  # the 15 bins and five parts of one of them
        for changed in (asked("mrcr-2needle-12-v1"), asked("mrcr-3needle-32k-v1"), asked("../panels/" + WHOLE + "x"), asked(WHOLE, advance=True), asked(WHOLE, setups=Path("s"))):
            with self.assertRaises(lane.HarnessError):
                plans.component(changed, None)

    def test_plans_that_hub_pins_are_unchanged(self):
        self.assertEqual([lane._digest(plans.component_plan(panel)) for panel in ("mmlu-pro-compare-1000-v1", "bbeh-mini-46-v1", plans.IFBENCH)],
                         ["7fb557529cd20eb38225d0224703fa6f4a36f3d68bb75976d731ad3861b2a091", "1d7aa52b28de25bbaf9ef007292a609eb45997f991a9fa9338bd0566d10e0e29",
                          "0e2654193ff371343d4b624a6eab21dd89a31c4a233f0c67c069073a3d6a48f0"])

    def test_a_result_is_a_mean_with_the_lengths_it_was_measured_at(self):
        found = self.read(self.made("one", [1.0, 0.25] * 12, items=[{"hit_token_cap": True, "finish_reason": "max_tokens", "output_tokens": 4096, "input_tokens": 35000}]))
        self.assertEqual({key: found[key] for key in DONE - {"plan_sha256", "model_sha256", "version", "scope"}},
                         {"state": "complete", "answered": 24, "mean_score": 0.625, "cut_off": 1, "regrade": "harness_only", "context_tokens": 40960,
                          "input_tokens": [100, 35000], "reply_limit": 4096, "seed": 1, "seconds_charged": 601})
        self.assertNotIn("correct", found, "a similarity is not a count of right answers")

    def test_a_run_without_a_score_says_what_it_is(self):
        half = [0.5] * 24
        fresh = self.made("fresh", half)
        (fresh / "rescore.json").unlink()
        self.assertEqual([self.read(fresh)[key] for key in ("state", "regrade", "stopped_by", "attempts", "seconds_charged", "wall_seconds")], ["incomplete", "pending", None, 1, 601, 3600])
        refusal = "refused: " + mrcr.room_problem(lane.load_panel(SHORT), 4096, 40960, longest=37000)
        for outcome, wanted in {"interrupted": ("incomplete", "interrupted", None), "running": ("incomplete", "killed", None), "finished": ("incomplete", "killed", None),
                                "context_was_full_before_a_reply_ended": ("incomplete", "context_was_full_before_a_reply_ended", None),
                                "refused: /Users/someone/model.gguf is not there": ("incomplete", "refused_before_the_first_question", None),
                                refusal: ("does_not_fit", "context_too_small", 41096),
                                "refused: " + mrcr.template_problem(lane.load_panel(SHORT)): ("does_not_fit", "chat_template_refuses_the_conversation", None)}.items():
            with self.subTest(outcome):
                found = self.read(self.made("open", half, state="incomplete", outcome=outcome))
                self.assertEqual((found["state"], found["stopped_by"], found["needs_context_tokens"], found["regrade"]), (*wanted, "none"))

    def test_evidence_that_contradicts_itself_has_no_score(self):
        half = [0.5] * 24
        self.assertEqual(self.read(self.made("control", half))["state"], "complete")
        for name, folder, wanted in (("context other than asked for", self.made("small", half, identity={"server": {"context_tokens": 8192}}), "unresolved"),
                                     ("two gradings differ", self.made("differs", half, regrade={"harness_regrade_identical": False}), "disagreed"),
                                     ("asked twice", self.made("twice", half, generations=25), "unresolved"),
                                     ("replies without a server", self.made("few", half, generations=23), "unresolved")):
            with self.subTest(name):
                self.assertEqual([self.read(folder)[key] for key in ("state", "regrade")], ["refused", wanted])
        leaks = self.made("leaks", half, items=[{"inline_think_tag": True}])
        self.assertEqual([self.read(leaks)[key] for key in ("state", "regrade", "stopped_by")], ["refused", "unresolved", "thinking_left_in_replies"])
        moved = self.made("moved", half)
        (moved / "private/server.log").unlink()
        self.assertEqual([self.read(moved)[key] for key in ("state", "regrade")], ["refused", "unresolved"], "no sign that Runner started the server")
        edited = self.made("edited", half)
        report = lane._load(edited / "report.json")
        (edited / "report.json").write_text(json.dumps({**report, "model_label": "other"}))
        self.assertEqual([self.read(edited)[key] for key in ("state", "regrade")], ["refused", "unresolved"])

    def test_another_run_is_not_read_as_this_panel(self):
        half = [0.5] * 24
        cases = {"thinking off": self.made("off", half, identity={"protocol": "paired_v1"}),
                 "another harness": self.made("other", half, identity={"harness": {**self.harness, "lock_sha256": "0" * 64}}),
                 "attached server": self.made("attached", half, evidence_tier="community_observation", identity={"server": {"mode": "attach"}}),
                 "a named cache type, which no field would show": self.made("cache", half, identity={"server": {lane.kv_cache.FIELD: {"k": "q4_0", "v": "q4_0"}}}),
                 "another bin": self.made("bin", [0.5] * 98, panel=WHOLE)}
        for name, folder in cases.items():
            with self.subTest(name), self.assertRaises(lane.HarnessError):
                plans.component(asked(SHORT, folder), None)

    def test_a_request_is_checked_before_anything_runs(self):
        path, request = self.case.work / "request.json", dict(make_request(self.case.work), panel=SHORT, protocol="reference_v1", sampler=SAMPLER)
        reply = request["limits"]["output_tokens_per_item"]

        def check(**change):
            path.write_text(json.dumps({**request, **change}))
            return plans.component(asked(SHORT, request_file=path), None)["result"]

        def server(tokens):
            return dict(request["server"], context_tokens=tokens)

        self.assertIsNone(check(server=server(30825 + reply)))
        found = check(server=server(30824 + reply))
        self.assertEqual((set(found), found["state"], found["stopped_by"], found["needs_context_tokens"], found["context_tokens"], found["attempts"]),
                         (DONE | OPEN, "does_not_fit", "context_too_small", 30825 + reply, 30824 + reply, 0))
        for change in ({"panel": WHOLE}, {"protocol": "paired_v1", "sampler": None}, {"unknown": 1}):
            with self.subTest(change), self.assertRaises(lane.HarnessError):
                check(server=server(65536), **change)
        for panel, output in ((SHORT, self.case.work), ("mmlu-pro-28-v1", None), ("mmlu-pro-compare-1000-v1", None), (None, None)):
            with self.subTest(panel), self.assertRaises(lane.HarnessError):
                plans.component(asked(panel, output, request_file=path), None)


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work, self.cache, self.panel = Path(temporary.name), lane.default_cache(), lane.load_panel(SHORT)
        self.home = lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache)
        if not (self.home / "scorers/openai_mrcr" / self.panel["dataset"]["file"]).is_file():
            self.skipTest("needs `prepare --panel %s`" % SHORT)
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, **behavior):
        """The stand-in counts every message, about 10% more tokens than o200k_base, as real tokenizers do."""
        request = dict(make_request(self.work, **{"renders": "whole", "reads": "all", "characters_per_token": 4, **behavior}), panel=SHORT, protocol="reference_v1", sampler=SAMPLER)
        request["server"] = dict(request["server"], context_tokens=40960)
        return request

    def result(self, folder):
        return plans.component(asked(SHORT, folder), None)["result"]

    def sent(self, request):
        path = Path(request["model"]["path"] + ".requests")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_upstream_asks_and_grades_and_the_result_reaches_the_component(self):
        rows, replies, kinds = lane.read_rows(self.home, self.panel), [], ("right", "other needle", "no code", "blank space", "half", "empty")
        for number, row in enumerate(rows):
            chat, code = json.loads(row["prompt"]), row["random_string_to_prepend"]
            text = row["answer"][len(code):]
            question = next(chat[place - 1]["content"] for place, message in enumerate(chat) if message["role"] == "assistant" and message["content"] == text)
            other = next(chat[place + 1]["content"] for place, message in enumerate(chat[:-1]) if message["content"] == question and chat[place + 1]["content"] != text)
            replies.append(["Prepend %s " % code, dict(zip(kinds, (code + text, code + other, text, "\n" + code + text, code + text[:len(text) // 2], "")))[kinds[number % 6]]])
        request = self.request(replies=replies)
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["graded"]), ("complete", 24), report["attempts"])
        by_kind = {kind: [item["scores"]["mrcr_score"] for item in report["items"][number::6]] for number, kind in enumerate(kinds)}
        self.assertEqual([by_kind[kind] for kind in ("no code", "empty")], [[0.0] * 4, [0.0] * 4])
        # EvalScope drops the blank space that one published answer in five ends with, so an exact copy can miss 1 by a hair.
        self.assertTrue(all(0.99 < score <= 1 for kind in ("right", "blank space") for score in by_kind[kind]), by_kind)
        self.assertTrue(all(0 < score < 0.6 for score in by_kind["other needle"]) and all(0.6 < score < 0.72 for score in by_kind["half"]), by_kind)
        # The conversation goes out exactly as published, message by message, and nothing is added.
        self.assertEqual(sorted(json.dumps([[message["role"], lane._split(message["content"])[0]] for message in body["messages"]]) for body in self.sent(request)),
                         sorted(json.dumps([[message["role"], message["content"]] for message in json.loads(row["prompt"])]) for row in rows))
        regraded = lane.rescore(self.work / "out", self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["authors_scorer_identical"]), (True, None))
        result = plans.component(asked(SHORT, self.work / "out"), None)["result"]
        read = [item["input_tokens"] for item in report["items"]]
        self.assertEqual((result["state"], result["mean_score"], result["context_tokens"], result["answered"], result["input_tokens"]),
                         ("complete", report["summary"]["scores"]["mrcr_score"]["mean"], 40960, 24, [min(read), max(read)]))
        card = os.environ.get("INFERGRADE_MRCR_CARD")
        if card:  # OpenAI's own function agrees on everything except blank space
            second = upstream.second_grading(upstream.upstream_grade(Path(card)), self.work / "out")
            self.assertEqual(second["differ_otherwise"], [])
            self.assertLessEqual(set(self.panel["item_ids"][3::6]), set(second["differ_only_by_blank_space"]))
            self.assertLess(abs(second["mean_of_the_run"] - second["mean_by_openai"] - 4 / 24), 0.001, "four replies start with a line break, which OpenAI gives 0")

    def test_a_model_whose_tokenizer_needs_more_room_is_refused_before_the_first_question(self):
        request = self.request(characters_per_token=3)  # fits by the count with o200k_base
        with self.assertRaisesRegex(lane.HarnessError, "counted by this model's own tokenizer"):
            lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((self.sent(request), (self.work / "out/report.json").exists()), ([], False))
        found = self.result(self.work / "out")
        self.assertEqual((found["state"], found["stopped_by"], found["answered"], found["attempts"]), ("does_not_fit", "context_too_small", 0, 1))
        self.assertGreater(found["needs_context_tokens"], 40960)

    def test_thinking_left_in_the_replies_gives_no_score(self):
        """EvalScope takes out a closed block. If the first tag is missing, as with templates that write it into the prompt, a right reply gets 0."""
        text = {row["random_string_to_prepend"]: row["answer"] for row in lane.read_rows(self.home, self.panel)}
        found = {}
        for name, thinking in (("closed", "<think>hidden</think>"), ("first tag missing", "hidden</think>")):
            replies = [["Prepend %s " % code, thinking + answer] for code, answer in text.items()]
            lane.run(self.request(replies=replies), self.work / name, self.cache, poll_seconds=0.1)
            lane.rescore(self.work / name, self.cache)
            result = self.result(self.work / name)
            found[name] = (round(lane._load(self.work / name / "report.json")["summary"]["scores"]["mrcr_score"]["mean"], 2), *(result.get(key) for key in ("state", "regrade", "stopped_by", "answered")))
        self.assertEqual(found, {"closed": (1.0, "complete", "harness_only", None, 24), "first tag missing": (0.0, "refused", "unresolved", "thinking_left_in_replies", 24)})

    def test_a_chat_template_that_insists_on_turns_is_refused_before_the_first_question(self):
        """Upstream's conversations open with two user messages. The templates of Gemma 2 and Mistral Small 3.2 refuse that."""
        request = self.request(answers="mrcr", insists_on_turns=True)
        with self.assertRaisesRegex(lane.HarnessError, "chat template refuses its conversations"):
            lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        found = self.result(self.work / "out")
        self.assertEqual((self.sent(request), found["state"], found["stopped_by"], found["needs_context_tokens"]), ([], "does_not_fit", "chat_template_refuses_the_conversation", None))

    def test_shortened_conversations_and_a_full_context_end_the_run_without_a_score(self):
        for name, behavior, reason in (("shortened", {"reads_up_to": 8000}, "server_did_not_show_that_it_read_a_whole_conversation"),
                                       ("full", {"finish": "length", "tokens": 100}, "context_was_full_before_a_reply_ended")):
            with self.subTest(name):
                report = lane.run(self.request(answers="mrcr", **behavior), self.work / name, self.cache, poll_seconds=0.1)
                self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, reason))
                with self.assertRaises(lane.HarnessError):
                    lane.rescore(self.work / name, self.cache)
                found = self.result(self.work / name)
                self.assertEqual((found["state"], found["stopped_by"], found["mean_score"]), ("incomplete", reason, None))

    def test_an_interrupted_run_has_no_result_until_it_is_finished(self):
        request, out, stopped, during = self.request(answers="mrcr", delay=0.3), self.work / "out", threading.Event(), []

        def interrupt():
            while not stopped.wait(0.05):
                if completed_requests(Path(request["model"]["path"] + ".requests")) >= 6:
                    during.append(self.result(out))
                    return os.kill(os.getpid(), signal.SIGINT)

        watcher = threading.Thread(target=interrupt, daemon=True)
        watcher.start()
        try:
            first = lane.run(request, out, self.cache, poll_seconds=0.1)
        finally:
            stopped.set()
            watcher.join()
        self.assertEqual((first["state"], first["summary"]["scores"], first["attempts"][0]["outcome"]), ("incomplete", None, "interrupted"))
        self.assertEqual((during[0]["state"], during[0]["mean_score"]), ("running", None))
        found = self.result(out)
        self.assertEqual((found["state"], found["stopped_by"], found["mean_score"]), ("incomplete", "interrupted", None))
        self.assertTrue(5 <= during[0]["answered"] <= found["answered"] < 24, (during, found))
        second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((second["state"], second["summary"]["graded"]), ("complete", 24), second["attempts"])
        self.assertLessEqual(len(self.sent(request)), 25)
        self.assertEqual([self.result(out)[key] for key in ("state", "regrade", "answered", "attempts")], ["incomplete", "pending", 24, 2])
        lane.rescore(out, self.cache)
        self.assertEqual([self.result(out)[key] for key in ("state", "regrade", "answered")], ["complete", "harness_only", 24])


if __name__ == "__main__":
    unittest.main()
