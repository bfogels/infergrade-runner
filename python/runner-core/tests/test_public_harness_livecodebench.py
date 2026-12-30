"""LiveCodeBench in the public benchmark lane, without the harness: panels, the field that allows it, and the reading of logs.

test_public_harness_livecodebench_real.py runs the real EvalScope on programs that the test wrote.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import argparse
import collections
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import cli, experimental_jobs
from infergrade import public_harness as lane
from infergrade import public_harness_documents as documents
from infergrade import public_harness_livecodebench as lcb

PANELS = {"livecodebench-v6-30-v1": 30, "livecodebench-v6-90-v1": 90, "livecodebench-v6-168-v1": 168}
SYSTEM = {"role": "system", "content": "Write a program."}


def request(panel="livecodebench-v6-30-v1", **extra):
    return {"request_version": lane.REQUEST_VERSION, "panel": panel, "protocol": "paired_v1", "model": {"label": "m"},
            "server": {"mode": "attach", "url": "http://127.0.0.1:8000/v1", "model_name": "m"},
            "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 600000, "wall_seconds": 3600, "request_timeout_seconds": 600}, **extra}


class PanelTests(unittest.TestCase):
    def test_the_three_panels_follow_their_written_rule_and_each_is_the_start_of_the_next(self):
        whole = lane.load_panel("livecodebench-v6-168-v1")
        left_out = [name for names in whole["left_out"].values() for name in names]
        self.assertEqual((len(whole["item_ids"]), len(left_out), whole["dataset"]["rows"]), (168, 7, 175))
        self.assertFalse(set(left_out) & set(whole["item_ids"]))
        ranked = sorted(whole["item_ids"], key=lambda name: hashlib.sha256(("livecodebench-v6-v1:" + name).encode()).hexdigest())
        self.assertEqual(whole["item_ids"], ranked)
        for name, count in PANELS.items():
            panel = lane.load_panel(name)
            self.assertEqual((panel["benchmark"], panel["harness"], panel["subset"]), ("live_code_bench", "evalscope", "v6"))
            for field in ("item_ids", "strata", "contest_dates", "tests", "prompt_tokens", "sent_sha256"):
                self.assertEqual(panel[field], whole[field][:count], (name, field))
            self.assertEqual(len(set(panel["sent_sha256"])), count)
            self.assertRegex(panel["rows_sha256"], r"\A[0-9a-f]{64}\Z")
        self.assertEqual(len({lane.load_panel(name)["rows_sha256"] for name in PANELS}), 3)

    def test_the_whole_panel_has_the_benchmarks_own_mix_and_says_when_each_contest_was(self):
        whole = lane.load_panel("livecodebench-v6-168-v1")
        self.assertEqual(collections.Counter(whole["strata"]), {"atcoder/easy": 26, "atcoder/medium": 25, "atcoder/hard": 55,
                                                                "leetcode/easy": 17, "leetcode/medium": 25, "leetcode/hard": 20})
        self.assertEqual((min(whole["contest_dates"])[:10], max(whole["contest_dates"])[:10]), ("2025-01-04", "2025-04-06"))
        # One model card names February to May 2025. 131 of the 175 problems are from then, 126 of the 168 kept.
        self.assertEqual(sum(date >= "2025-02-01" for date in whole["contest_dates"]), 126)
        self.assertEqual((sum(whole["tests"]), min(whole["tests"]), max(whole["prompt_tokens"])), (6741, 2, 1457))
        small = lane.load_panel("livecodebench-v6-30-v1")
        self.assertEqual({part: sum(part in stratum for stratum in small["strata"]) for part in ("atcoder", "leetcode", "easy", "medium", "hard")},
                         {"atcoder": 16, "leetcode": 14, "easy": 7, "medium": 9, "hard": 14})

    def test_the_panel_pins_its_own_file_so_the_prepared_harness_keeps_its_name(self):
        """Saved runs of every EvalScope panel depend on that name. So the file is no entry in the harness's pins."""
        pins = lane.load_pins()
        self.assertNotIn("live_code_bench", pins["scorers"])
        self.assertEqual(lane.harness_home(lane.harness_pins(pins, "evalscope"), Path("/c")).name, "evalscope-1.16.0-0ae48af86427")
        for name in PANELS:
            own = lane.load_panel(name)["dataset"]
            self.assertEqual(lane.data_pin(lane.load_panel(name)), own)
            self.assertEqual((own["file"], own["size_bytes"], own["rows"]), ("v6/test-00000-of-00001.parquet", 123690418, 175))
            self.assertRegex(own["sha256"], r"\A[0-9a-f]{64}\Z")
            self.assertRegex(own["base_url"], r"\Ahttps://huggingface\.co/datasets/[^/]+/[^/]+/resolve/[0-9a-f]{40}/\Z")
            self.assertIn(own["published_as"].split("@")[1], own["base_url"])
            self.assertRegex(own["same_rows_as"]["published_as"], r"\Alivecodebench/code_generation_lite@[0-9a-f]{40}\Z")

    def test_prepare_fetches_the_file_from_the_place_the_panel_names(self):
        panel = lane.load_panel("livecodebench-v6-30-v1")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(lane, "_install", return_value=Path(folder)), \
                mock.patch.object(lane, "_download", return_value=b"data") as fetch, mock.patch.object(lane, "_sha256_file", return_value="other"):
            lane.prepare(Path(folder), name="evalscope", panels=("livecodebench-v6-30-v1",))
            fetch.assert_called_once_with(panel["dataset"]["base_url"] + "v6/test-00000-of-00001.parquet", panel["dataset"]["sha256"], 123690418)
            self.assertEqual((Path(folder) / "scorers/live_code_bench/v6/test-00000-of-00001.parquet").read_bytes(), b"data")
            with self.assertRaisesRegex(lane.HarnessError, "no separate dataset is called ifbench-30-v1"):
                lane.prepare(Path(folder), name="evalscope", panels=("ifbench-30-v1",))
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(lane.HarnessError, "prepare --panel livecodebench-v6-30-v1"):
            lane.read_rows(Path(folder), panel)

    def test_rows_are_checked_in_the_harness_environment_and_only_their_ids_come_back(self):
        panel = {"benchmark": "live_code_bench", "dataset": {"file": "v6/x.parquet", "rows": 175}, "item_ids": ["a", "b"], "rows_sha256": "f" * 64}
        with tempfile.TemporaryDirectory() as folder:
            home, target = Path(folder), Path(folder) / "out/v6/test-00000-of-00001.parquet"
            for said, problem in (("175 %s\n" % ("f" * 64), None), ("175 %s\n" % ("e" * 64), "differ from the pinned rows"), ("174 %s\n" % ("f" * 64), "differ from the pinned rows"),
                                  ("", "could not be read")):
                done = mock.Mock(returncode=0, stdout=said)
                with self.subTest(said), mock.patch.object(lane.subprocess, "run", return_value=done) as ran:
                    if problem:
                        with self.assertRaisesRegex(lane.HarnessError, problem):
                            lane._parquet_panel(home, panel)
                        continue
                    self.assertEqual(lane._parquet_panel(home, panel), [{"question_id": "a"}, {"question_id": "b"}])
                    self.assertEqual(ran.call_args.args[0][1:4] + ran.call_args.args[0][5:], ["-I", "-c", lcb.ROWS, "question_id", '["a", "b"]'])
                    (home / "out").mkdir()
                    lane._write_dataset(home, home / "out", panel, [])
                    self.assertEqual(ran.call_args.args[0][-1], str(target))
                    self.assertIn("config_name: v6", (home / "out/README.md").read_text())
            with mock.patch.object(lane.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="175 %s\n" % ("f" * 64))), \
                    self.assertRaisesRegex(lane.HarnessError, "could not be read"):
                lane._parquet_panel(home, panel)


class AllowedTests(unittest.TestCase):
    """The harness's own grader runs the model's code. Nothing does that but in a sandbox, and only if the request says so."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def test_a_panel_is_refused_in_plain_words_unless_the_request_names_the_field(self):
        for name in PANELS:
            with self.subTest(name), self.assertRaises(lane.HarnessError) as refused:
                lane.run(request(name), self.work / name, self.work / "cache")
            said = str(refused.exception)
            for words in ("is graded by running code that the model wrote", '"model_code": "runs_in_a_sandbox"', "without network", "It runs nowhere else", "runtime/public_harness/livecodebench.md"):
                self.assertIn(words, said)
            self.assertNotIn("runs_on_this_machine", said)  # what is refused is not offered
            self.assertFalse((self.work / name / "run.json").exists())
            self.assertFalse((self.work / name / "private").exists())

    def test_the_field_takes_one_value_and_only_these_panels_take_it(self):
        lane.validate_request(request(model_code="runs_in_a_sandbox"))
        for value in ("yes", "runs_in_a_container", "", True, 1, None, ["runs_on_this_machine"]):
            with self.subTest(value=value), self.assertRaisesRegex(lane.HarnessError, "model_code (can only be runs_in_a_sandbox|must be str)"):
                lane.validate_request(request(model_code=value))
        with self.assertRaisesRegex(lane.HarnessError, "only LiveCodeBench panels take model_code"):
            lane.run(request("ifbench-30-v1", model_code="runs_in_a_sandbox"), self.work / "other", self.work / "cache")
        self.assertIsNone(lcb.request_problem(request("ifbench-30-v1"), lane.load_panel("ifbench-30-v1")))
        self.assertIsNone(lcb.request_problem(request(model_code="runs_in_a_sandbox"), lane.load_panel("livecodebench-v6-30-v1")))

    def nothing_starts(self):
        """Fails the test if the lane gets as far as preparing, starting or grading anything."""
        for owner, name in ((lane, "_verified"), (lane, "leashed"), (lane, "_offline"), (lane, "harness_command"), (lane.subprocess, "run"), (lane.subprocess, "Popen"),
                            (lane.sandbox, "grade"), (lane.sandbox, "regrade"), (lane.scicode, "bench")):
            patcher = mock.patch.object(owner, name, side_effect=AssertionError("%s was reached" % name))
            patcher.start()
            self.addCleanup(patcher.stop)

    def files(self, folder):
        return {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file() and path.name != ".lock"}

    def refused(self, action):
        with self.assertRaises(lane.HarnessError) as stopped:
            action()
        self.assertEqual(str(stopped.exception), lcb.REFUSED)

    def test_a_request_for_the_open_machine_is_refused_before_anything_starts(self):
        self.nothing_starts()
        asked = request(model_code="runs_on_this_machine")
        for number, asks in enumerate((asked, dict(asked, concurrency=2), dict(asked, escalation={"ceiling_tokens": 8192, "factor": 2}), dict(asked, panel="ifbench-30-v1"))):
            out = self.work / str(number)
            for resume in (False, True):
                with self.subTest(number=number, resume=resume):
                    self.refused(lambda: lane.run(asks, out, self.work / "cache", resume=resume))
                    self.assertFalse(out.exists())
        # Past the request's own check, each of the two ways to run a panel refuses it too.
        from infergrade import public_harness_escalate as escalate
        self.refused(lambda: lane._run_locked(asked, self.work / "in", self.work / "cache", False, print, 1.0))
        self.refused(lambda: escalate.run_locked(dict(asked, escalation={"ceiling_tokens": 8192, "factor": 2}), self.work / "in", self.work / "cache", False, print, 1.0))
        path = self.work / "request.json"
        path.write_text(json.dumps(asked))
        for more in ([], ["--resume"]):
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                self.assertEqual(cli.main(["public-benchmark", "run", "--request-file", str(path), "--output", str(self.work / "cli"), *more]), 2)
            self.assertEqual(said.getvalue(), "error: %s\n" % lcb.REFUSED)

    def test_a_saved_run_from_the_open_machine_is_neither_continued_nor_regraded_and_stays_as_it_is(self):
        self.nothing_starts()
        panel = lane.load_panel("livecodebench-v6-30-v1")
        identity = {"panel_id": panel["panel_id"], "panel_sha256": lane._digest(panel), "model_code": "runs_on_this_machine"}
        for name, more in (("one_limit", {}), ("escalated", {"escalation": {"escalates": True}}), ("rung", {"rung": {"asks": panel["item_ids"][:2]}})):
            folder, ladder = self.work / name, {"escalation": {"ceiling_tokens": 8192, "factor": 2}} if name == "escalated" else {}
            (folder / "private").mkdir(parents=True)
            (folder / "private/kept.txt").write_text("a reply")
            lane.write_json_atomic(str(folder / "run.json"), {"identity": {**identity, **more}, "state": "incomplete", "attempts": []})
            lane.write_json_atomic(str(folder / "report.json"), {"report_version": lane.REPORT_VERSION, "state": "complete", "model_label": "m", "identity": {**identity, **more},
                                                                 "identity_sha256": "x", "native_logs": {}})
            before = self.files(folder)
            with self.subTest(name):
                for resume in (True, False):  # also when the request now names the sandbox
                    self.refused(lambda: lane.run(request(model_code="runs_in_a_sandbox", **ladder), folder, self.work / "cache", resume=resume))
                    self.assertEqual(self.files(folder), before)
                for allowed in ({}, {"model_code_on_this_machine": False}, {"model_code_on_this_machine": True}):
                    self.refused(lambda: lane.rescore(folder, self.work / "cache", **allowed))
                    after = self.files(folder)
                    after.pop(lane.REGRADE_FAILED, None)  # the note that every refused regrade leaves
                    self.assertEqual(after, before)
                said = io.StringIO()
                with contextlib.redirect_stderr(said):
                    self.assertEqual(cli.main(["public-benchmark", "rescore", "--output", str(folder)]), 2)
                self.assertEqual(said.getvalue(), "error: %s\n" % lcb.REFUSED)

    def test_no_option_and_no_job_can_allow_the_open_machine(self):
        parser = argparse.ArgumentParser()
        lane.add_arguments(parser)
        with contextlib.redirect_stderr(io.StringIO()) as said, self.assertRaises(SystemExit):
            parser.parse_args(["rescore", "--output", "x", "--model-code-on-this-machine"])
        self.assertIn("unrecognized arguments", said.getvalue())
        with mock.patch.object(lane, "rescore", return_value={"harness_regrade_identical": True, "authors_scorer_identical": None}) as called, mock.patch("builtins.print"):
            lane.command(parser.parse_args(["rescore", "--output", "x"]))
        self.assertEqual(called.call_args.kwargs, {})
        job = {"job_version": experimental_jobs.JOB_VERSION, "type": "public-benchmark", "setup": "s", "panel": "livecodebench-v6-30-v1", "protocol": "paired_v1",
               "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 600000, "wall_seconds": 3600, "request_timeout_seconds": 600}}
        experimental_jobs.validate_job(job)
        for where in ("runs_on_this_machine", "runs_in_a_sandbox"):  # a job has no such field at all, so it cannot run these panels
            with self.subTest(where), self.assertRaises(experimental_jobs.JobError):
                experimental_jobs.validate_job(dict(job, model_code=where))
        with mock.patch.dict("os.environ", {"INFERGRADE_LIVECODEBENCH_SANDBOX": "none"}), self.assertRaisesRegex(lane.HarnessError, "can only be docker"):
            lane.sandbox.kind()

    def test_the_lane_has_no_way_to_grade_these_panels_outside_a_sandbox(self):
        """The checks above come first. Were one missing, the steps after them would still take the sandbox or stop."""
        panel = lane.load_panel("livecodebench-v6-30-v1")
        self.nothing_starts()
        self.refused(lambda: lane._regrade_evalscope(self.work, self.work, self.work, panel, "m", {}))
        with mock.patch.object(lane.sandbox, "items", return_value=["from the sandbox"]) as read:
            self.assertEqual(lane._logged(self.work, "m", panel, [], 10), ["from the sandbox"])
        read.assert_called_once()

    def test_the_field_is_part_of_what_a_run_is_and_other_panels_do_not_have_it(self):
        panel, other = lane.load_panel("livecodebench-v6-30-v1"), lane.load_panel("ifbench-30-v1")
        asked = lane.validate_request(request(model_code="runs_in_a_sandbox"))
        identity = lane._identity(asked, panel, {"name": "evalscope"}, None)
        self.assertEqual(identity["model_code"], "runs_in_a_sandbox")
        self.assertEqual(lane._asked(identity)["model_code"], "runs_in_a_sandbox")
        plain = lane._identity(lane.validate_request(request("ifbench-30-v1")), other, {"name": "evalscope"}, None)
        self.assertNotIn("model_code", plain)
        self.assertNotIn("model_code", lane._asked(plain))
        # The adapter's code is part of the run's identity, so a changed adapter is another run.
        with mock.patch.object(lcb, "__file__", lane.mrcr.__file__):
            self.assertNotEqual(lane._identity(asked, panel, {"name": "evalscope"}, None)["runner"], identity["runner"])

    def test_a_regrade_runs_the_programs_again_so_it_needs_the_field_too(self):
        panel = lane.load_panel("livecodebench-v6-30-v1")
        identity = {"panel_id": panel["panel_id"], "panel_sha256": lane._digest(panel)}
        lane.write_json_atomic(str(self.work / "report.json"), {"report_version": lane.REPORT_VERSION, "state": "complete", "model_label": "m", "identity": identity, "native_logs": {}})
        with self.assertRaisesRegex(lane.HarnessError, "is graded by running code that the model wrote"):
            lane.rescore(self.work, self.work / "cache")

    def test_the_command_names_the_harness_own_subset_and_sets_nothing_else(self):
        asked = lane.validate_request(request(model_code="runs_in_a_sandbox"))
        command = lane.harness_command(Path("/h"), asked, lane.load_panel("livecodebench-v6-30-v1"), "http://127.0.0.1:1/v1", Path("/d"), Path("/w"))
        self.assertEqual(json.loads(command[command.index("--dataset-args") + 1]), {"live_code_bench": {"local_path": "/d", "subset_list": ["v6"]}})
        self.assertEqual(command[command.index("--datasets") + 1], "live_code_bench")
        self.assertEqual({word for word in command if word.startswith("--")}, {"--model", "--model-id", "--eval-type", "--api-url", "--api-key", "--datasets", "--dataset-args",
                                                                              "--eval-batch-size", "--generation-config", "--work-dir", "--no-timestamp"})
        self.assertEqual(command[command.index("--eval-batch-size") + 1], "1")

    def test_several_questions_may_be_asked_at_once_and_it_needs_room_for_the_longest_question(self):
        # The programs are tested after the last reply, so several questions may be asked at once.
        sandboxed = lane.validate_request(request(model_code="runs_in_a_sandbox", concurrency=16))
        self.assertIsNone(documents.with_load(sandboxed, lane.load_panel("livecodebench-v6-30-v1"))[1])
        panel = lane.load_panel("livecodebench-v6-30-v1")
        self.assertIsNone(lcb.room_problem(panel, 2048, 1273 + 2048))
        self.assertIn("must be at least 3321 and is 3320", lcb.room_problem(panel, 2048, 1273 + 2047))
        self.assertIsNone(lcb.room_problem(panel, 2048, None))  # an attached server's context is not in the request
        self.assertIsNone(lcb.room_problem(lane.load_panel("ifbench-30-v1"), 2048, 512))

    def test_the_harness_gets_a_folder_of_its_own_to_run_in(self):
        self.assertEqual(lane._harness_folder(self.work, lane.load_panel("ifbench-30-v1")), self.work)
        folder = lane._harness_folder(self.work, lane.load_panel("livecodebench-v6-30-v1"))
        self.assertEqual((folder, folder.is_dir(), folder.stat().st_mode & 0o077, list(folder.iterdir())), (self.work / "model_code", True, 0, []))


class LogTests(unittest.TestCase):
    """The harness saves no item id with a reply, so the whole request is what ties a reply to its item."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.questions = [[SYSTEM, {"role": "user", "content": "### Question:\nq%d" % number}] for number in range(3)]
        self.panel = {"panel_id": "p", "benchmark": "live_code_bench", "harness": "evalscope", "item_ids": ["a", "b", "c"],
                      "strata": ["atcoder/easy", "leetcode/hard", "atcoder/hard"], "contest_dates": ["2025-01-04T00:00:00", "2025-02-08T18:30:00", "2025-02-09T00:00:00"],
                      "sent_sha256": [lcb.sent_digest(asked) for asked in self.questions]}
        self.rows = [{"question_id": name} for name in self.panel["item_ids"]]
        for kind in ("predictions", "reviews"):
            (self.work / kind / "m").mkdir(parents=True)

    def entry(self, index, reply="```python\nprint(1)\n```", passed=1.0, code="print(1)", ended=None, asked=None, noted=None, stop="stop", tokens=3):
        messages = (asked or self.questions[index]) + [{"role": "assistant", "content": reply}]
        notes = [[json.dumps({"error_code": ended, "error_message": "x"} if ended else {"execution time": 0.1})]]
        return {"index": index, "messages": messages, "metadata": {},
                "model_output": {"usage": {"input_tokens": 9, "output_tokens": tokens}, "time": 0.5, "choices": [{"message": {"content": reply}, "stop_reason": stop}]},
                "sample_score": {"sample_metadata": None, "score": {"status": "success", "value": {"acc": passed}, "extracted_prediction": code,
                                                                    "metadata": {"final_metadata": notes, "timeout": 6} if noted is None else noted}}}

    def ingest(self, entries, reviews=None):
        for kind, saved in (("predictions", entries), ("reviews", entries if reviews is None else reviews)):
            (self.work / kind / "m/live_code_bench_v6.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in saved))
        return lane.ingest(self.work, "m", self.panel, self.rows, 10)

    def test_grades_come_back_in_panel_order_with_each_problems_place_in_the_mix(self):
        items = self.ingest([self.entry(2, passed=0.0, ended=-3), self.entry(0), self.entry(1, reply="```python\nclass Solution", passed=0.0, code="", ended=-4, stop="max_tokens", tokens=10)])
        self.assertEqual([(item["item_id"], item["status"], item["scores"], item["stratum"], item["platform"], item["difficulty"], item["contest_month"]) for item in items],
                         [("a", "graded", {"acc": 1.0}, "atcoder/easy", "atcoder", "easy", "2025-01"), ("b", "graded", {"acc": 0.0}, "leetcode/hard", "leetcode", "hard", "2025-02"),
                          ("c", "graded", {"acc": 0.0}, "atcoder/hard", "atcoder", "hard", "2025-02")])
        self.assertEqual([(item["code_found"], item["program_ended"], item["grader_failed"], item["hit_token_cap"]) for item in items],
                         [(True, None, False, False), (False, "runtime_error", False, True), (True, "out_of_time", False, False)])
        summary = lane.summarize(items, lane.METRICS["live_code_bench"])
        self.assertEqual(summary["scores"]["acc"]["passed"], 1)
        self.assertEqual((summary["hit_token_cap"], summary["no_code_found"], summary["programs_out_of_time"], summary["programs_without_result"]), (1, 1, 1, 0))
        self.assertEqual(summary["by_platform"], {"atcoder": {"scheduled": 2, "graded": 2, "passed": 1}, "leetcode": {"scheduled": 1, "graded": 1, "passed": 0}})
        self.assertEqual(summary["by_difficulty"]["hard"], {"scheduled": 2, "graded": 2, "passed": 0})
        self.assertEqual(summary["by_contest_month"], {"2025-01": {"scheduled": 1, "graded": 1, "passed": 1}, "2025-02": {"scheduled": 2, "graded": 2, "passed": 0}})
        self.assertEqual(lane.progress(self.work, "m", self.panel), (3, 16))
        self.assertIsNone(lcb.run_problem(items))
        self.assertNotIn("print", json.dumps(items))  # no reply text

    def test_an_unfinished_run_still_says_where_each_item_belongs(self):
        items = self.ingest([self.entry(0)], reviews=[])
        self.assertEqual([(item["status"], item["platform"]) for item in items], [("ungraded", "atcoder"), ("missing", "leetcode"), ("missing", "atcoder")])
        self.assertNotIn("code_found", items[0])
        summary = lane.summarize(items, lane.METRICS["live_code_bench"])
        self.assertEqual((summary["scores"], summary["by_platform"]["atcoder"]), (None, {"scheduled": 2, "graded": 0, "passed": 0}))

    def test_a_reply_to_another_question_or_under_another_instruction_is_refused(self):
        other_system = [{"role": "system", "content": "Write a wrong program."}, self.questions[0][1]]
        for label, asked in (("another item's question", self.questions[1]), ("another system message", other_system), ("no system message", self.questions[0][1:]),
                             ("a message more", self.questions[0] + [{"role": "user", "content": "And be quick."}]),
                             ("an earlier reply inside", [self.questions[0][0], {"role": "assistant", "content": "x"}, self.questions[0][1]])):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, "does not belong to pinned item a"):
                self.ingest([self.entry(0, asked=asked)], reviews=[])
        with self.assertRaisesRegex(lane.HarnessError, "saved grade 0 does not belong"):
            self.ingest([self.entry(0)], reviews=[self.entry(0, asked=self.questions[1])])
        with self.assertRaisesRegex(lane.HarnessError, "different reply"):
            self.ingest([self.entry(0)], reviews=[self.entry(0, reply="other")])
        with self.assertRaisesRegex(lane.HarnessError, "never scheduled"):
            self.ingest([dict(self.entry(0), index=5)], reviews=[])
        self.assertIsNone(lcb.sent_digest("text"))
        self.assertTrue(lcb.binding_problem(self.panel, 0, None))

    def test_a_grader_that_could_not_test_a_program_leaves_the_run_without_a_score(self):
        """The harness records such a failure as a wrong answer. It is not one."""
        items = self.ingest([self.entry(0), self.entry(1), self.entry(2, passed=False, noted={"error": "could not start a process"})])
        self.assertEqual([item["grader_failed"] for item in items], [False, False, True])
        self.assertEqual(lcb.run_problem(items), "the_grader_could_not_test_a_program")
        self.assertIsNone(lcb.run_problem([{"item_id": "x", "status": "graded"}]))  # other benchmarks' items

    def test_programs_that_gave_no_result_are_counted_and_if_none_gave_one_the_run_has_no_score(self):
        """The harness records a program that it could not start exactly like one that crashed: failed, without a note."""
        silent = {"final_metadata": [["{}"]], "eval_results": {"0": [[-2]]}}
        items = self.ingest([self.entry(0), self.entry(1, passed=0.0, noted=silent), self.entry(2, passed=0.0, ended=-2)])
        self.assertEqual([item["program_ended"] for item in items], [None, "no_result", "wrong_answer"])
        self.assertEqual(lane.summarize(items, lane.METRICS["live_code_bench"])["programs_without_result"], 1)
        self.assertIsNone(lcb.run_problem(items))
        items = self.ingest([self.entry(0, passed=0.0, noted=silent), self.entry(1, passed=0.0, noted=silent), self.entry(2, passed=0.0, code="", ended=-4)])
        self.assertEqual(lcb.run_problem(items), "the_grader_could_not_test_a_program")
        self.assertIsNone(lcb.run_problem(items[:1] + items[2:]))  # one program proves nothing

    def test_a_report_says_what_its_grades_are_not_protected_against(self):
        """A review's finding. The guide alone is not where a reader of a score looks."""
        said = lcb.integrity({"model_code": "runs_in_a_sandbox"})["grade_integrity"]
        self.assertEqual({name: value for name, value in said.items() if isinstance(value, bool)},
                         {"own_grade_protected": False, "other_grades_protected": True, "one_sandbox_per_problem": True, "independently_checked": False})
        self.assertEqual((said["open_points"], said["closed_points"]), ([lcb.OWN_GRADE, lcb.UNCHECKED], [lcb.OTHER_GRADES]))
        for words in ("could in principle pass its problem without solving it", "inside the process that holds the expected outputs"):
            self.assertIn(words, lcb.OWN_GRADE)
        self.assertIn("not been checked by an independent regrade", lcb.UNCHECKED)
        self.assertNotIn("Do not use", lcb.UNCHECKED)  # a mark beside the score, which stays public
        # Other panels' reports keep their exact fields.
        self.assertEqual((lcb.integrity({}), lcb.integrity({"model_code": "elsewhere"})), ({}, {}))
        # The lane puts it into the report and into a regrade's result, and prints it after a run.
        source = Path(lane.__file__).read_text(encoding="utf-8")
        self.assertEqual(source.count("**lcb.integrity(identity)"), 2)
        self.assertIn('lcb.FIELD, "grade_integrity"', source)

    def test_the_panel_of_one_problem_keeps_that_problems_entries(self):
        panel = lane.load_panel("livecodebench-v6-30-v1")
        one = lcb.part(panel, 7)
        for name in ("item_ids", "strata", "contest_dates", "tests", "prompt_tokens", "sent_sha256"):
            self.assertEqual(one[name], [panel[name][7]], name)
        self.assertEqual({name for name in panel if one[name] != panel[name]}, {"item_ids", "strata", "contest_dates", "tests", "prompt_tokens", "sent_sha256"})
        self.assertEqual((lcb.labels(one, 0), lcb.binding_problem(one, 0, None) is not None), (lcb.labels(panel, 7), True))

    def test_only_the_harness_own_words_about_an_ending_are_read(self):
        for noted, expected in (({"final_metadata": [[json.dumps({"error_code": -2})]]}, "wrong_answer"), ({"final_metadata": [["not json"]]}, None),
                                ({"final_metadata": [[json.dumps({"error_code": 7})]]}, None), ({"final_metadata": "x"}, None), ({"final_metadata": [[{"error_code": -4}]]}, "runtime_error")):
            with self.subTest(noted):
                self.assertEqual(lcb.notes({"metadata": noted, "extracted_prediction": " "}), {"code_found": False, "program_ended": expected, "grader_failed": False})
        self.assertEqual(lcb.notes({}), {"code_found": None, "program_ended": None, "grader_failed": True})
