"""The lane with the real, pinned EvalScope and a stand-in model server.

Opt-in because it needs the prepared harnesses (1.2 GB):
  infergrade public-benchmark prepare
  infergrade public-benchmark prepare --panel gpqa-diamond-198-v1    # for the GPQA Diamond tests, which are skipped without it
  INFERGRADE_TEST_PUBLIC_HARNESS=1 python3 -m unittest test_public_harness_real
No model runs, so no score here says anything about a model.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import public_harness as lane
from infergrade import public_harness_compare
from infergrade import public_harness_gpqa
from test_public_harness import make_request

SETTINGS = ("messages", "temperature", "seed", "max_tokens", "chat_template_kwargs")


def completed_requests(path):
    # The fake server appends one JSON line per request. A concurrent read
    # can end inside the last record. Final parity checks still parse every row.
    try:
        return path.read_bytes().count(b"\n")
    except FileNotFoundError:
        return 0


class RequestLogTests(unittest.TestCase):
    def test_partial_append_does_not_trigger_interrupt(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.requests"
            self.assertEqual(completed_requests(path), 0)
            path.write_bytes(b"{}\n" * 7 + b'{"message":')
            self.assertEqual(completed_requests(path), 7)
            with path.open("ab") as log:
                log.write(b'"done"}\n')
            self.assertEqual(completed_requests(path), 8)


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealHarnessTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.cache = lane.default_cache()
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def requests(self, request):
        path = Path(request["model"]["path"] + ".requests")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def run_until_interrupt(self, request, out, after=8):
        path = Path(request["model"]["path"] + ".requests")
        stopped = threading.Event()

        def interrupt():
            while not stopped.wait(0.05):
                if completed_requests(path) >= after:
                    os.kill(os.getpid(), signal.SIGINT)
                    return

        watcher = threading.Thread(target=interrupt, daemon=True)
        watcher.start()
        try:
            return lane.run(request, out, self.cache, poll_seconds=0.1)
        finally:
            stopped.set()
            watcher.join()

    def test_inspect_interrupt_resume_and_regrade(self):
        request = dict(make_request(self.work, delay=0.2, answers="letters"), panel="mmlu-pro-28-v1")
        out = self.work / "out"
        # Inspect loads the nearest .env above its folder. This one would change every prompt.
        (self.work / ".env").write_text("INSPECT_EVAL_SYSTEM_MESSAGE=Be brief.\nINSPECT_EVAL_STOP_SEQS=Question\n")

        first = self.run_until_interrupt(request, out)
        self.assertEqual((first["state"], first["attempts"][0]["outcome"]), ("incomplete", "interrupted"))
        kept = first["summary"]["graded"]
        self.assertTrue(0 < kept < 28, kept)
        second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((second["state"], second["summary"]["graded"]), ("complete", 28), second["attempts"])
        self.assertEqual(second["attempts"][1]["items_already_answered"], kept)
        for before, after in zip(first["items"], second["items"]):
            if before["status"] == "graded":
                self.assertEqual(before, after)
        self.assertLessEqual(len(self.requests(request)), 29)
        regraded = lane.rescore(out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["authors_scorer_identical"]), (True, None))
        # Right, wrong, unreadable and empty replies must all be present for that to mean anything.
        self.assertTrue(0 < regraded["metrics"]["correct"]["run"] < 28, regraded)
        self.assertTrue(any(item["empty_answer"] and item["scores"] == {"correct": 0.0} for item in second["items"]))
        for body in self.requests(request):
            self.assertEqual([message["role"] for message in body["messages"]], ["user"])
            self.assertNotIn("stop", body)

    def test_the_request_timeout_limits_a_silence_and_not_a_reply(self):
        """WD-317: the first reply takes 6.4 seconds in pieces, with a limit of 5. No silence is longer than 3.2, so nobody gives up."""
        for panel, items in (("mmlu-pro-28-v1", 28), ("ifbench-30-v1", 30)):
            with self.subTest(panel), tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                request = dict(make_request(work, first_reply_in_pieces=3.2, **({"answers": "letters"} if panel.startswith("mmlu") else {})), panel=panel)
                request["limits"]["request_timeout_seconds"] = 5
                report = lane.run(request, work / "out", self.cache, poll_seconds=0.1)
                asked = Path(request["model"]["path"] + ".requests").read_text().splitlines()
                self.assertEqual((report["state"], report["summary"]["graded"], len(asked)), ("complete", items, items))
                self.assertTrue(Path(request["model"]["path"] + ".in_pieces").is_file())

    def test_inspect_waits_for_the_next_bytes_as_long_as_was_asked_for(self):
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "inspect"), self.cache)
        code = "from inspect_ai.model import get_model; limit = get_model('openai-api/local/m').api.client.timeout; print(limit.read, limit.connect)"
        for seconds in (60, 7200):  # with 7200 it still gave up after 1800
            done = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", code], cwd=str(self.work), capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                  env=lane.harness_env(home, self.work, lane.inspect_log.environment("http://127.0.0.1:9/v1", home, seconds)))
            self.assertEqual(done.stdout.split(), ["%d.0" % seconds, "60.0"], done.stderr[-1500:])
        request = dict(make_request(self.work, delay=9, answers="letters"), panel="mmlu-pro-28-v1")
        request["limits"]["request_timeout_seconds"] = 5
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["graded"]), ("incomplete", "harness_failed", 0))

    def test_ifbench_is_not_regraded_with_another_answer_key(self):
        request = make_request(self.work)
        out = self.work / "out"
        self.assertEqual(lane.run(request, out, self.cache, poll_seconds=0.1)["state"], "complete")
        self.assertTrue(lane.rescore(out, self.cache)["harness_regrade_identical"])
        (file,) = (out / "private/harness/predictions").glob("*/*.jsonl")
        first, *others = file.read_text().splitlines()
        row = json.loads(first)
        self.assertTrue(row["metadata"]["instruction_id_list"])
        row["metadata"].update(instruction_id_list=["count:word_count_range"], kwargs=[{"min_words": 0, "max_words": 10000}])
        file.write_text("\n".join([json.dumps(row), *others]) + "\n")
        with self.assertRaisesRegex(lane.HarnessError, "saved log changed since the run"):
            lane.rescore(out, self.cache)
        report = lane._load(out / "report.json")
        report["native_logs"][str(file.relative_to(out / "private"))] = hashlib.sha256(file.read_bytes()).hexdigest()
        lane.write_json_atomic(str(out / "report.json"), report)  # with a digest that fits, only the key itself can tell
        with self.assertRaisesRegex(lane.HarnessError, "saved reply 0 does not belong to pinned item"):
            lane.rescore(out, self.cache)

    def test_inspect_requests_equal_a_direct_upstream_call(self):
        request = dict(make_request(self.work), panel="mmlu-pro-28-v1")
        self.assertEqual(lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)["state"], "complete")
        ours = self.requests(request)
        Path(request["model"]["path"] + ".requests").unlink()
        panel, generation = lane.load_panel("mmlu-pro-28-v1"), lane.generation_config(request)
        home, port = lane.harness_home(lane.harness_pins(lane.load_pins(), "inspect"), self.cache), lane._free_port()
        with lane.leashed(lane.server_command(request, port), lane._base_env({}), self.work / "direct.log", self.work):
            time.sleep(1)
            done = subprocess.run(
                [str(home / "venv/bin/inspect"), "eval", "inspect_evals/mmlu_pro", "--model", "openai-api/local/stand-in",
                 "--sample-id", ",".join(map(str, panel["item_ids"])), "--temperature", "0", "--seed", "1", "--max-tokens", "256",
                 "--extra-body", json.dumps(generation["extra_body"]), "--display", "none", "--log-dir", str(self.work / "direct")],
                env=dict(os.environ, LOCAL_API_KEY="none", LOCAL_BASE_URL="http://127.0.0.1:%d/v1" % port, HF_HOME=str(home / "hf"),
                         HF_HUB_OFFLINE="1"), cwd=str(self.work), capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])

        def ordered(bodies):
            return sorted(json.dumps(body, sort_keys=True) for body in bodies)

        direct = self.requests(request)
        self.assertEqual((len(ours), ordered(ours)), (28, ordered(direct)))
        self.assertEqual({hashlib.sha256(body["messages"][0]["content"].encode()).hexdigest() for body in direct}, set(panel["sent_sha256"]))

    def gpqa_home(self):
        """The prepared Inspect harness, once the authors' archive of GPQA Diamond is beside it."""
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "inspect"), self.cache)
        try:
            public_harness_gpqa.verified(home, lane.load_panel("gpqa-diamond-198-v1"))
        except lane.HarnessError as error:
            self.skipTest("needs `infergrade public-benchmark prepare --panel gpqa-diamond-198-v1` (%s)" % error)
        return home

    def test_gpqa_diamond_is_asked_once_from_the_authors_archive_and_regraded(self):
        self.gpqa_home()
        panel = lane.load_panel("gpqa-diamond-50-v1")
        request, out = dict(make_request(self.work, delay=0.2, answers="letters"), panel="gpqa-diamond-50-v1"), self.work / "out"
        (self.work / ".env").write_text("INSPECT_EVAL_SYSTEM_MESSAGE=Be brief.\nINSPECT_EVAL_EPOCHS=3\n")  # must not reach the harness
        first = self.run_until_interrupt(request, out)
        self.assertEqual((first["state"], first["attempts"][0]["outcome"]), ("incomplete", "interrupted"))
        kept = first["summary"]["graded"]
        self.assertTrue(0 < kept < 50, kept)
        report = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["graded"], report["summary"]["scheduled"]), ("complete", 50, 50), report["attempts"])
        self.assertEqual(([item["item_id"] for item in report["items"]], [item["stratum"] for item in report["items"]]), (panel["item_ids"], panel["strata"]))
        self.assertEqual({key: report["identity"]["harness"][key] for key in ("epochs", "questions_sha256")},
                         {"epochs": 1, "questions_sha256": panel["dataset"]["member_sha256"]})
        self.assertNotIn("diagnostic", report)
        # Each question once, and nothing but the question: no system message, and no second, third or fourth asking.
        sent = self.requests(request)
        self.assertLessEqual(len(sent), 51, "at most the reply being written when it stopped is asked for again")
        self.assertEqual({tuple(message["role"] for message in body["messages"]) for body in sent}, {("user",)})
        self.assertEqual({hashlib.sha256(body["messages"][0]["content"].encode()).hexdigest() for body in sent}, set(panel["sent_sha256"]))
        # The harness read the file that Runner took out of the archive, and accepted it by the digest it carries itself.
        self.assertEqual(lane._sha256_file(out / "private/inspect_evals/gpqa/gpqa_diamond.csv"), panel["dataset"]["member_sha256"])
        self.assertEqual(lane._load(lane.inspect_log.latest_log(out / "private/harness"))["eval"]["config"]["epochs"], 1)
        regraded = lane.rescore(out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["authors_scorer_identical"]), (True, None))
        # Right, wrong, unreadable and empty replies must all be present for that to mean anything.
        self.assertTrue(0 < regraded["metrics"]["correct"]["run"] < 50, regraded)
        self.assertTrue(any(item["empty_answer"] and item["scores"] == {"correct": 0.0} for item in report["items"]))
        self.assertEqual(public_harness_compare.load(out), report)

    def test_the_gpqa_panels_are_what_the_pinned_harness_loads_and_sends(self):
        """All 198 questions go through plain Inspect once more. The answer order comes from the harness's fixed seed, so it must come out the same."""
        home = self.gpqa_home()
        script = Path(__file__).resolve().parents[3] / "scripts/capability_index_panels.py"
        spec = importlib.util.spec_from_file_location("capability_index_panels", script)
        panels = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(panels)
        made = panels.gpqa_diamond()
        self.assertEqual(sorted(made), ["gpqa-diamond-100-v1", "gpqa-diamond-198-v1", "gpqa-diamond-50-v1"])
        for name, panel in made.items():
            self.assertEqual(panel, lane._load(lane._resources() / "panels" / (name + ".json")), name)
        # What the unchanged harness would do by itself: the same bytes, from a plain copy on another site, and four askings.
        task = (lane._site_packages(home) / "inspect_evals/gpqa/gpqa.py").read_text(encoding="utf-8")
        for expected in (made["gpqa-diamond-198-v1"]["dataset"]["member_sha256"], "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv",
                         'INSPECT_EVALS_CACHE_PATH / "gpqa" / "gpqa_diamond.csv"', "DEFAULT_EPOCHS = 4", "DEFAULT_SHUFFLE_SEED = 42"):
            self.assertIn(expected, task)

    def test_a_chosen_seed_reaches_the_server_through_both_harnesses(self):
        sampler = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        for panel, size in (("mmlu-pro-28-v1", 28), ("ifbench-30-v1", 30)):
            with self.subTest(panel):
                request = dict(make_request(self.work, answers="letters", thinks=True), panel=panel, protocol="reference_v1", sampler=sampler, seed=7)
                report = lane.run(request, self.work / panel, self.cache, poll_seconds=0.1)
                self.assertEqual((report["state"], report["identity"]["generation"]["seed"]), ("complete", 7), report["attempts"])
                self.assertEqual([body["seed"] for body in self.requests(request)], [7] * size)
                Path(request["model"]["path"] + ".requests").unlink()
                self.assertTrue(lane.rescore(self.work / panel, self.cache)["harness_regrade_identical"])
                self.assertEqual(public_harness_compare.load(self.work / panel), report)

    def test_bbeh_sends_the_upstream_question_and_nothing_else(self):
        request = dict(make_request(self.work, answers="bbeh"), panel="bbeh-mini-46-v1")
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["scheduled"]), ("complete", 46))
        sent = self.requests(request)
        self.assertEqual({tuple(message["role"] for message in body["messages"]) for body in sent}, {("user",)})
        allowed = {"model", "stream", *SETTINGS, *lane.NEUTRAL, "repetition_penalty", "samplers"}
        self.assertLessEqual(set().union(*sent), allowed)
        regraded = lane.rescore(self.work / "out", self.cache)
        self.assertTrue(regraded["harness_regrade_identical"] and regraded["metrics"]["correct"]["run"] > 0, regraded)

    def test_the_complete_sets_can_be_interrupted_resumed_and_regraded(self):
        """BBEH mini holds one question twice, with two answer keys. Here the second reply is right for the second item only."""
        for name, size, behavior in (("bbeh-mini-460-v1", 460, {"answers": "bbeh", "again": "The answer is: ah\u0268ka"}), ("ifbench-300-v1", 300, {})):
            with self.subTest(name):
                work, panel = self.work / name, lane.load_panel(name)
                work.mkdir()
                request, out = dict(make_request(work, delay=0.02, **behavior), panel=name), work / "out"
                request["limits"]["wall_seconds"] = 900  # a busy machine is no failure
                first = self.run_until_interrupt(request, out, after=size // 10)
                self.assertEqual((first["state"], first["attempts"][0]["outcome"], first["summary"]["scores"]), ("incomplete", "interrupted", None))
                report = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
                self.assertEqual((report["state"], report["summary"]["graded"]), ("complete", size), report["attempts"])
                self.assertEqual([item["item_id"] for item in report["items"]], panel["item_ids"])
                kept, asked = report["attempts"][1]["items_already_answered"], [body["messages"][0]["content"] for body in self.requests(request)]
                self.assertTrue(0 < kept < size // 5, kept)
                self.assertLessEqual(len(asked), size + 1, "at most the reply being written when it stopped is asked for again")
                asked = asked[:kept] + asked[kept - size:]  # the harness asks in the panel's own order
                if "sent_sha256" in panel:
                    self.assertEqual([hashlib.sha256(question.encode()).hexdigest() for question in asked], panel["sent_sha256"])
                else:
                    home = lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache)
                    self.assertEqual(asked, [row["prompt"] for row in lane.read_rows(home, panel)])
                if "again" in behavior:
                    twice = [item for item, sent in zip(report["items"], panel["sent_sha256"]) if panel["sent_sha256"].count(sent) == 2]
                    self.assertEqual([item["scores"] for item in twice], [{"correct": 0.0}, {"correct": 1.0}])
                regraded = lane.rescore(out, self.cache)
                self.assertTrue(regraded["harness_regrade_identical"], regraded)
                self.assertEqual(public_harness_compare.load(out), report)

    def test_interrupt_resume_regrade_and_one_outcome_per_item(self):
        request = make_request(self.work, delay=0.25)
        out = self.work / "out"

        first = self.run_until_interrupt(request, out)
        self.assertEqual((first["state"], first["attempts"][0]["outcome"]), ("incomplete", "interrupted"))
        self.assertIsNone(first["summary"]["scores"])
        kept = first["summary"]["ungraded"]  # answered; EvalScope publishes grades only at the end
        self.assertTrue(0 < kept < 30, kept)
        with self.assertRaisesRegex(lane.HarnessError, "complete run"):
            lane.rescore(out, self.cache)

        second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual(second["state"], "complete")
        self.assertEqual([item["item_id"] for item in second["items"]], lane.load_panel("ifbench-30-v1")["item_ids"])
        self.assertEqual({item["status"] for item in second["items"]}, {"graded"})
        self.assertEqual(second["attempts"][1]["items_already_answered"], kept)
        for before, after in zip(first["items"], second["items"]):
            if before["status"] != "missing":
                self.assertEqual((before["reply_sha256"], before["seconds"]), (after["reply_sha256"], after["seconds"]))
        # Only the request in flight at the interrupt may have been sent twice.
        self.assertLessEqual(len(self.requests(request)), 31)

        regraded = lane.rescore(out, self.cache)
        self.assertTrue(regraded["harness_regrade_identical"], regraded)
        self.assertEqual(public_harness_compare.load(out), second, "a real regrade must satisfy the comparison's checks")
        print("authors' scorer comparison:", json.dumps(regraded["metrics"]), file=sys.stderr)

    def test_super_gpqa_interrupt_resume_and_regrade(self):
        request = dict(make_request(self.work, delay=0.2, answers="letters"), panel="super-gpqa-26-v1")
        out = self.work / "out"

        kept = self.run_until_interrupt(request, out)["summary"]["ungraded"]
        self.assertTrue(0 < kept < 26, kept)
        report = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((report["state"], report["attempts"][1]["items_already_answered"]), ("complete", kept))
        self.assertEqual([item["item_id"] for item in report["items"]], lane.load_panel("super-gpqa-26-v1")["item_ids"])
        self.assertLessEqual(len(self.requests(request)), 27)
        regraded = lane.rescore(out, self.cache)
        self.assertTrue(regraded["harness_regrade_identical"] and regraded["metrics"]["accuracy"]["run"] > 0, regraded)
        self.assertIsNone(regraded["authors_scorer_identical"])

    def test_panels_hold_exactly_what_their_written_rules_select(self):
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache)
        code = ("import hashlib,json,os,sys\nfrom pathlib import Path\ndata=Path(sys.argv[1])\n"
                "def first(panel,ids,n): return sorted(ids,key=lambda i:hashlib.sha256((panel+':'+i).encode()).hexdigest())[:n]\n"
                "def lines(path): return [json.loads(x) for x in path.read_text(encoding='utf-8').split('\\n') if x.strip()]\n"
                "out={'ifbench-30-v1':first('ifbench-30-v1',[r['key'] for r in lines(data/'ifbench/ifbench/data/IFBench_test.jsonl')],30)}\n"
                "groups={}\nfor r in lines(data/'super_gpqa/SuperGPQA-all.jsonl'): groups.setdefault(r['discipline'],[]).append(r['uuid'])\n"
                "out['super-gpqa-26-v1']=[i for ids in groups.values() for i in first('super-gpqa-26-v1',ids,2)]\n"
                "big=data/'openai_mrcr/2needle/2needle_0.parquet'\n"
                "if big.is_file():\n import pyarrow.parquet as pq,tiktoken\n enc=tiktoken.get_encoding('o200k_base'); fits=[]\n"
                " for r in pq.read_table(big).to_pylist():\n"
                "  n=sum(len(enc.encode(m['content'])) for m in json.loads(r['prompt']))+len(enc.encode(r['answer']))\n"
                "  if 16384<=n<=32767: fits.append(r['random_string_to_prepend'])\n out['mrcr-2needle-12-v1']=first('mrcr-2needle-12-v1',fits,12)\nprint(json.dumps(out))")
        done = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", code, str(home / "scorers")], capture_output=True, text=True,
                              env=lane.harness_env(home, self.work))
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        for panel, chosen in json.loads(done.stdout).items():
            with self.subTest(panel):
                self.assertEqual(sorted(lane.load_panel(panel)["item_ids"]), sorted(chosen))

    def test_the_comparison_panel_follows_its_written_rule(self):
        panel, screened = lane.load_panel("mmlu-pro-compare-1000-v1"), set(lane.load_panel("mmlu-pro-28-v1")["item_ids"])
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "inspect"), self.cache)
        source = next((home / "hf/hub/datasets--TIGER-Lab--MMLU-Pro/snapshots" / panel["dataset"]["revision"]).glob("data/test-*.parquet"))
        code = "import sys,json,pyarrow.parquet as pq; print(json.dumps(pq.read_table(sys.argv[1],columns=['question_id']).column(0).to_pylist()))"
        every = json.loads(subprocess.run([str(home / "venv/bin/python"), "-I", "-c", code, str(source)], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(len(every), panel["dataset"]["rows"])
        ranked = sorted((item for item in every if item not in screened), key=lambda item: hashlib.sha256(("mmlu-pro-compare-v1:%d" % item).encode()).hexdigest())
        self.assertEqual(panel["item_ids"], ranked[:1000])

    def test_mrcr_conversations_are_graded_as_fractions_and_regraded(self):
        request = dict(make_request(self.work, answers="mrcr"), panel="mrcr-2needle-12-v1")
        request["server"] = dict(request["server"], context_tokens=40960)
        try:
            report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        except lane.HarnessError as error:
            self.assertFalse((self.work / "out/private").exists(), "a refusal for missing data must not use up the folder")
            if "prepare --data" in str(error):
                self.skipTest("needs `prepare --data openai_mrcr`")
            raise
        self.assertEqual((report["state"], report["summary"]["graded"]), ("complete", 12))
        self.assertTrue(0 < report["summary"]["scores"]["mrcr_score"]["mean"] < 0.5, report["summary"])
        self.assertTrue(all(len(body["messages"]) > 10 for body in self.requests(request)))
        regraded = lane.rescore(self.work / "out", self.cache)
        self.assertTrue(regraded["harness_regrade_identical"], regraded)

    def test_a_server_error_that_evalscope_stores_as_a_reply_never_scores(self):
        request = make_request(self.work, rejects="This model's maximum context length is 2048 tokens. Please reduce the length.")
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["scores"], report["summary"]["graded"]), ("incomplete", None, 0))
        self.assertGreaterEqual(report["summary"]["ungraded"], 2, "EvalScope no longer stores this error as a reply; update the docs")
        self.assertEqual(report["attempts"][0]["outcome"], "server_log_does_not_account_for_every_reply")

    def test_requests_equal_a_direct_upstream_call(self):
        """Same items sent by plain EvalScope with its own dataset loading: no extra instruction, grammar or setting."""
        request = make_request(self.work)
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual(report["state"], "complete")
        ours = self.requests(request)
        Path(request["model"]["path"] + ".requests").unlink()
        home, port = lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache), lane._free_port()
        with lane.leashed(lane.server_command(request, port), lane._base_env({}), self.work / "direct.log", self.work):
            for _ in range(100):
                try:
                    lane._http_json("http://127.0.0.1:%d/health" % port)
                    break
                except OSError:
                    time.sleep(0.05)
            env = dict(os.environ, NLTK_DATA=str(home / "nltk_data"), HF_HUB_DISABLE_TELEMETRY="1")
            done = subprocess.run(
                [str(home / "venv/bin/evalscope"), "eval", "--model", request["model"]["label"], "--eval-type", "openai_api",
                 "--api-url", "http://127.0.0.1:%d/v1" % port, "--datasets", "ifbench", "--dataset-hub", "huggingface",
                 "--generation-config", json.dumps(lane.generation_config(request)), "--work-dir", str(self.work / "direct")],
                env=env, cwd=str(self.work), capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        direct = {json.dumps(body["messages"], sort_keys=True): body for body in self.requests(request)}
        self.assertEqual((len(ours), len(direct)), (30, 300))
        for body in ours:
            self.assertEqual(body, direct[json.dumps(body["messages"], sort_keys=True)])
        allowed = {"model", "stream", *SETTINGS, *lane.NEUTRAL, "repetition_penalty", "samplers"}
        self.assertLessEqual(set(ours[0]), allowed, "an unexpected request field")
        self.assertEqual((ours[0]["temperature"], ours[0]["seed"], ours[0]["chat_template_kwargs"]),
                         (0.0, 1, {"enable_thinking": False}))


if __name__ == "__main__":
    unittest.main()
