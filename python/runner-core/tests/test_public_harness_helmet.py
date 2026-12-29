"""HELMET's fixed-passage questions: what Runner makes of HELMET's own command. Invented questions, no model.

Every case in `Cases` runs against a stand-in for `eval.py`. To run them against the real, pinned HELMET too:
  infergrade helmet-rag prepare
  INFERGRADE_TEST_HELMET=1 python3 -m unittest test_public_harness_helmet
"""
import copy
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

from infergrade import public_harness as lane
from infergrade import public_harness_helmet as helmet

STAND_IN = Path(__file__).with_name("helmet_stand_in.py")
WORDS = ["w%d" % n for n in range(200)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def row(question, gold, position=0, passages=3, words=8):
    contexts = [{"title": "t%d" % n, "text": " ".join(WORDS[(n * 7 + k) % 200] for k in range(words)) + " p%d" % n} for n in range(passages)]
    contexts[position]["text"] += " holds " + gold[0]
    return {"question": question, "answers": gold, "ctxs": contexts}


class ModelServer:
    """Answers with the word after "find" in the question. A mark such as [null] picks a fault."""

    def __init__(self, delay=0.0):
        self.bodies, self.delay, self.build, self.name, self.lock = [], delay, "b1", None, threading.Lock()
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def reply(self, code, payload):
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/props":
                    return self.reply(200, {"build_info": owner.build, "total_slots": 4, "chat_template": "x", "default_generation_settings": {"n_ctx": 8192}})
                return self.reply(200, {"data": [{"id": "stand-in"}]})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path != "/v1/chat/completions":
                    return self.reply(404, {})
                question = json.loads(body)["messages"][-1]["content"].rsplit("Question: ", 1)[1]
                with owner.lock:
                    owner.bodies.append(body)
                    nth = owner.bodies.count(body)
                time.sleep(owner.delay)
                fault = (re.findall(r"\[(\w+)\]", question) or [""])[0]
                if fault == "refused":
                    return self.reply(400, {"error": {"message": "refused"}})
                if fault == "context":  # llama-server's wording, with a token count that holds the digits 429
                    return self.reply(400, {"error": {"message": "request (8429 tokens) exceeds the available context size (8192 tokens)"}})
                if fault == "replaced":
                    owner.build = "b2"
                content = None if fault == "null" else "Answer: " + question.split("find ", 1)[1].split()[0]
                if fault == "second" and nth > 1:
                    content = "Answer: other"
                answer = {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
                          "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "length" if fault == "long" else "stop"}]}
                if fault in ("abort", "tool_calls"):
                    answer["choices"][0]["finish_reason"] = fault
                if fault == "noending":
                    del answer["choices"][0]["finish_reason"]
                if fault == "two":
                    answer["choices"].append(dict(answer["choices"][0], index=1))
                if fault in ("none", "most", "toomany"):
                    answer["usage"]["completion_tokens"] = {"none": 0, "most": 20, "toomany": 21}[fault]
                if fault == "noprompt":
                    answer["usage"]["prompt_tokens"] = 0
                if fault == "othermodel":
                    answer["model"] = "/home/someone/other"
                if fault == "nomodel":
                    del answer["model"]
                if owner.name:
                    answer["model"] = owner.name
                if fault == "badcount":
                    answer["usage"]["completion_tokens"] = -1000
                if fault == "nousage":
                    del answer["usage"]
                self.reply(200, answer)

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads, request_queue_size = True, 128

            def handle_error(self, *_args):
                pass

        self.server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d/v1" % self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Setup(unittest.TestCase):
    def setUp(self):
        for _ in range(20):  # HELMET reads its client from the path, so a random folder name must not hold such a word
            temporary = tempfile.TemporaryDirectory()
            self.addCleanup(temporary.cleanup)
            self.work = Path(temporary.name).resolve()
            if not any(part in str(self.work).lower() for part in helmet.MISROUTED):
                break
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            self.patch(lane, name, return_value=value)
        self.cache = self.prepare()

    def patch(self, owner, name, *args, **kwargs):
        patcher = mock.patch.object(owner, name, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def prepare(self):
        home = self.work / "home"
        (home / "scorers/helmet").mkdir(parents=True)
        shutil.copyfile(STAND_IN, home / "scorers/helmet/eval.py")
        (home / "venv/bin").mkdir(parents=True)
        (home / "venv/bin/python").symlink_to(sys.executable)
        spec = {"name": "helmet", "scorers": {"helmet": {"commit": "stand-in", "files": {"eval.py": {}}}}}
        self.patch(lane, "harness_pins", return_value=spec)
        self.patch(lane, "harness_home", return_value=home)
        self.patch(lane, "verify_prepared", return_value={"name": "helmet"})
        return self.work / "cache"

    def server(self, **options):
        server = ModelServer(**options)
        self.addCleanup(server.close)
        return server

    def request(self, server, rows, **changes):
        folder = Path(tempfile.mkdtemp(prefix="in", dir=self.work))
        (folder / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / "demo.jsonl").write_text("".join(json.dumps(row("demo %d find d%d" % (n, n), ["d%d" % n])) + "\n" for n in range(3)))
        tokenizer = self.work / "tokenizer"
        if not tokenizer.exists():
            tokenizer.mkdir()
            vocabulary = {"[UNK]": 0, "[CLS]": 1, **{word: n + 2 for n, word in enumerate(WORDS)}}
            (tokenizer / "tokenizer.json").write_text(json.dumps({
                "version": "1.0", "truncation": None, "padding": None, "normalizer": None, "decoder": None,
                "added_tokens": [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True} for i, t in ((0, "[UNK]"), (1, "[CLS]"))],
                "pre_tokenizer": {"type": "WhitespaceSplit"}, "model": {"type": "WordLevel", "vocab": vocabulary, "unk_token": "[UNK]"},
                "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                                   "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
                                   "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]}}}}))
            (tokenizer / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "cls_token": "[CLS]", "unk_token": "[UNK]"}))
        return {"request_version": helmet.REQUEST_VERSION, "dataset": "kilt_nq", "input_tokens": 8192, "questions": 100, "thinking": False,
                "data": {"test_file": str(folder / "test.jsonl"), "test_sha256": sha(folder / "test.jsonl"),
                         "demo_file": str(folder / "demo.jsonl"), "demo_sha256": sha(folder / "demo.jsonl"), "origin": "synthetic"},
                "tokenizer": {"path": str(tokenizer), "sha256": sha(tokenizer / "tokenizer.json")},
                "server": {"url": server.url, "label": "stand-in", "stand_in": True}, "limits": {"wall_seconds": 600, "total_output_tokens": 100000}, **changes}

    def run_it(self, request, name="out", **options):
        return helmet.run(request, self.work / name, self.cache, poll_seconds=0.05, **options)

    def interrupt_when(self, ready):
        done = threading.Event()
        self.addCleanup(done.set)

        def watch():
            while not done.wait(0.02):
                if ready():
                    return os.kill(os.getpid(), signal.SIGINT)
        threading.Thread(target=watch, daemon=True).start()


GOOD = [row("find g%d" % n, ["g%d" % n]) for n in range(4)]


class Cases:
    def test_complete_run_equals_a_direct_call_and_regrades(self):
        rows = GOOD + [row("find wrong", ["right"]), row("find g9 [long]", ["g9"]), row("find g0", ["g0"], position=2)]
        server = self.server()
        request = self.request(server, rows)
        report = self.run_it(request)
        self.assertEqual((report["state"], report["outcome"]), ("complete", "finished"))
        self.assertAlmostEqual(report["summary"]["scores"]["substring_exact_match"], 100 * 6 / 7)
        self.assertEqual((report["summary"]["items_planned"], report["summary"]["questions"], report["summary"]["replies_cut_at_token_limit"]), (7, 6, 1))
        self.assertEqual((report["evidence_class"], report["publishable"]), ("plumbing_check", False))
        # The ceiling of 100 is HELMET's. That only 6 questions existed, and that the chat template is not in its file, has to show.
        self.assertEqual(report["configuration"], {"file": "configs/rag_short.yaml", "use_chat_template": True, "changed_from_file": ["use_chat_template"],
                                                   "questions": {"at_most": 100, "in_file": 6, "planned": 6}})
        sent, server.bodies = sorted(server.bodies), []
        self.assertEqual(len(sent), 7)
        # The same command straight at the server, without Runner in between.
        spec = lane.harness_pins(lane.load_pins(), "helmet")
        home, direct = lane.harness_home(spec, self.cache), self.work / "direct"
        (self.work / "scratch").mkdir()
        direct.mkdir()
        subprocess.run(helmet.eval_command(home / "venv/bin/python", request, server.url, direct), cwd=helmet.upstream(home, spec),
                       env=lane.harness_env(home, self.work / "scratch"), check=True, capture_output=True)
        self.assertEqual(sorted(server.bodies), sent)
        through = helmet.read_output(self.work / "out/private/output-1")
        self.assertEqual(helmet.read_output(direct)["data"], through["data"])
        self.assertEqual(helmet.read_output(direct)["averaged_metrics"], through["averaged_metrics"])
        server.close()
        result = helmet.rescore(self.work / "out", self.cache, request)
        self.assertEqual((result["identical"], result["scores"]), (True, report["summary"]["scores"]))

    def test_an_item_that_helmet_leaves_out_means_no_score(self):
        for fault, status in (("refused", "failed"), ("null", "answered_without_content")):
            with self.subTest(fault):
                report = self.run_it(self.request(self.server(), GOOD + [row("find g8 [%s]" % fault, ["g8"])]), fault)
                own = helmet.read_output(self.work / fault / "private/output-1")
                # HELMET itself ends well and claims a perfect score over the items that are left.
                self.assertEqual((len(own["data"]), own["averaged_metrics"]["substring_exact_match"]), (4, 100.0))
                self.assertEqual((report["state"], report["outcome"], report["summary"]["scores"]), ("incomplete", "finished_without_every_item", None))
                self.assertEqual(report["summary"]["statuses"], {status: 1, "graded": 4})
                with self.assertRaisesRegex(lane.HarnessError, "nothing to continue"):
                    self.run_it(report_request(self, report, fault), fault, resume=True)
                with self.assertRaisesRegex(lane.HarnessError, "only a complete run"):
                    helmet.rescore(self.work / fault, self.cache, report_request(self, report, fault))

    def test_a_lost_dataset_means_no_score(self):
        report = self.run_it(self.request(self.server(), GOOD + [row("find g8 [nousage]", ["g8"])]))
        self.assertIsNone(helmet.read_output(self.work / "out/private/output-1"))
        self.assertEqual((report["outcome"], report["summary"]["scores"]), ("finished_without_every_item", None))
        self.assertEqual(report["summary"]["statuses"], {"answered_not_graded": 4, "failed": 1})

    def test_token_counts_that_are_not_counts_mean_no_score(self):
        report = self.run_it(self.request(self.server(), GOOD + [row("find g8 [badcount]", ["g8"])]))
        self.assertEqual((report["outcome"], report["summary"]["scores"]), ("graded_replies_do_not_match_the_saved_ones", None))
        self.assertEqual((report["summary"]["statuses"], report["items"][4]["reply"]), ({"graded": 5}, None))

    def test_replies_that_are_no_proper_answers_mean_no_score(self):
        for fault, outcome in (("abort", "server_did_not_end_a_reply_properly"), ("noending", "server_did_not_end_a_reply_properly"),
                               ("tool_calls", "server_did_not_end_a_reply_properly"), ("two", "server_sent_more_than_one_choice"),
                               ("none", "server_token_counts_do_not_fit_the_request"), ("toomany", "server_token_counts_do_not_fit_the_request"), ("noprompt", "server_token_counts_do_not_fit_the_request"),
                               ("othermodel", "server_named_more_than_one_model"), ("nomodel", "server_did_not_name_its_model"),
                               ("most", "finished"), ("long", "finished")):
            with self.subTest(fault):
                report = self.run_it(self.request(self.server(), GOOD[:1] + [row("find g8 [%s]" % fault, ["g8"])]), fault)
                self.assertEqual((report["outcome"], report["summary"]["scores"] is None, report["summary"]["statuses"]), (outcome, outcome != "finished", {"graded": 2}))
                # HELMET's own grades stay, and what the server wrote as its name does not get out.
                self.assertEqual([item["scores"]["substring_exact_match"] for item in report["items"]], [1.0, 1.0])
                self.assertNotIn("someone", json.dumps(report))

    def test_a_death_just_before_the_first_record_got_its_name_leaves_a_folder_that_can_begin(self):
        from infergrade import atomic_json
        left, replace, request = self.work / "left", atomic_json._replace, self.request(self.server(), GOOD[:1])

        def named(temporary, target):
            if Path(target).name == "run.json" and not left.exists():
                shutil.copytree(self.work / "out", left)
            return replace(temporary, target)

        with mock.patch.object(atomic_json, "_replace", named):
            self.run_it(request)
        self.assertRegex(" ".join(sorted(str(path.relative_to(left)) for path in left.rglob("*"))), r"^\.lock \.run\.json\.[a-z0-9_]{8}\.tmp private$")
        (left / "private/unknown.data").write_text("somebody's")
        with self.assertRaisesRegex(lane.HarnessError, "not empty and holds no earlier run"):
            self.run_it(request, "left")
        (left / "private/unknown.data").unlink()
        self.assertEqual(self.run_it(request, "left")["outcome"], "finished")

    def test_run_does_not_continue_on_another_model(self):
        rows = [row("find g%d" % n, ["g%d" % n]) for n in range(40)]
        server = self.server(delay=1.0)
        request = self.request(server, rows)
        journal = self.work / "out/private/requests.jsonl"
        self.interrupt_when(lambda: journal.exists() and journal.read_bytes().count(b"\n") >= 20)
        self.assertEqual(self.run_it(request)["outcome"], "interrupted")
        server.name, server.delay = "another", 0.0  # and /models and /props still say the same
        report = self.run_it(request, resume=True)
        self.assertEqual((report["outcome"], report["summary"]["scores"]), ("server_named_more_than_one_model", None))

    def test_no_request_is_passed_on_once_the_tokens_are_spent(self):
        rows = [row("find g%d" % n, ["g%d" % n]) for n in range(70)]
        for limit, outcome, most in ((1, "output_token_limit", 32), (96, "output_token_limit", 63), (209, "output_token_limit", 70), (210, "finished", 70)):  # 3 tokens each
            with self.subTest(limit):
                server = self.server(delay=0.3)
                request = self.request(server, rows)
                request["limits"]["total_output_tokens"] = limit
                report = self.run_it(request, str(limit))
                self.assertEqual((report["outcome"], report["summary"]["scores"] is None), (outcome, limit < 210))
                self.assertLessEqual(len(server.bodies), most)  # 32 are asked at once, so that many replies can still arrive
                if limit < 210:
                    before = len(server.bodies)
                    with self.assertRaisesRegex(lane.HarnessError, "limit of this run is used up"):
                        self.run_it(request, str(limit), resume=True)
                    self.assertEqual(len(server.bodies), before)

    def test_reply_that_arrives_while_helmet_is_ended_is_stopped_and_not_failed(self):
        for ended, problem in ((True, "stopped"), (False, "client_left")):
            journal = self.work / ("journal-%s" % ended)
            endpoint = helmet.Endpoint(constant=helmet._completion("x"), journal=journal)
            gone = mock.Mock()
            gone.wfile.write.side_effect = BrokenPipeError
            if ended:
                endpoint.stopping.set()
            endpoint._answer(gone, b"{}")
            self.assertEqual(helmet.read_journal(journal)[0]["problem"], problem)

    def test_endless_retry_is_stopped(self):
        self.patch(helmet, "REQUESTS_PER_ITEM", 6)  # what an ordinary refusal takes, so only the endless kind goes over it
        ordinary = self.run_it(self.request(self.server(), GOOD + [row("find g8 [refused]", ["g8"])]), "ordinary")
        self.assertEqual((ordinary["outcome"], ordinary["load"]["extra_requests"]), ("finished_without_every_item", ordinary["items"][4]["requests"] - 1))
        report = self.run_it(self.request(self.server(), GOOD + [row("find g8 [context]", ["g8"])]))
        self.assertEqual((report["outcome"], report["summary"]["scores"]), ("helmet_repeats_a_request_without_end", None))

    def test_gold_answers_that_any_reply_passes_are_counted(self):
        report = self.run_it(self.request(self.server(), GOOD + [row("find nothing", ["The"]), row("find none", ["A", "B"]), row("find answer", ["answer"])]))
        self.assertEqual((report["state"], report["summary"]["items_that_any_reply_passes"]), ("complete", 2))
        self.assertEqual([item["passes_with_any_reply"] for item in report["items"]], [False] * 4 + [True] * 2 + [False])

    def test_identical_rows_are_all_counted_and_marked(self):
        request = self.request(self.server(), GOOD + [row("find g8 [second]", ["g8"])] * 2)
        report = self.run_it(request)
        self.assertEqual((report["state"], report["summary"]["items_planned"]), ("complete", 6))
        self.assertAlmostEqual(report["summary"]["scores"]["substring_exact_match"], 100 * 5 / 6)
        self.assertEqual([item.get("identical_rows") for item in report["items"]], [None] * 4 + [2, 2])
        # Which of the two replies got which grade is unknown, so neither row may claim one. The totals keep both.
        self.assertEqual([(item["reply"], item["seconds"]) for item in report["items"][4:]], [(None, None)] * 2)
        self.assertTrue(all(item["reply"] and item["seconds"] is not None for item in report["items"][:4]))
        self.assertEqual(report["summary"]["output_tokens"], 6 * 3)
        self.assertTrue(helmet.rescore(self.work / "out", self.cache, request)["identical"])

    def test_interrupted_run_continues_without_asking_again(self):
        rows = [row("find g%d" % n, ["g%d" % n]) for n in range(70)]
        server = self.server(delay=1.0)
        request = self.request(server, rows)
        journal = self.work / "out/private/requests.jsonl"
        self.interrupt_when(lambda: journal.exists() and journal.read_bytes().count(b"\n") >= 20)
        first = self.run_it(request)
        self.assertEqual((first["state"], first["outcome"], first["summary"]["scores"]), ("incomplete", "interrupted", None))
        kept = sum(helmet.usable(entry) for entry in helmet.read_journal(journal))
        self.assertTrue(20 <= kept < 70, kept)
        before = len(server.bodies)
        second = self.run_it(request, resume=True)
        self.assertEqual((second["state"], second["summary"]["scores"]["substring_exact_match"]), ("complete", 100.0))
        self.assertEqual((second["attempts"][1]["replies_carried"], len(server.bodies) - before), (kept, 70 - kept))
        self.assertTrue(helmet.rescore(self.work / "out", self.cache, request)["identical"])

    def test_no_extra_tries_for_an_item_that_was_failing(self):
        server = self.server(delay=1.0)
        request = self.request(server, [row("find g%d" % n, ["g%d" % n]) for n in range(70)] + [row("find a0 [refused]", ["a0"])])
        journal = self.work / "out/private/requests.jsonl"
        self.interrupt_when(lambda: journal.exists() and b"[refused]" in journal.read_bytes())
        self.assertEqual(self.run_it(request)["outcome"], "interrupted")
        with self.assertRaisesRegex(lane.HarnessError, "extra tries"):
            self.run_it(request, resume=True)

    def test_a_ceiling_on_questions_is_not_the_number_asked(self):
        rows = GOOD + [row("find g0", ["g0"], position=1)]
        report = self.run_it(self.request(self.server(), rows, questions=2))
        self.assertEqual(report["configuration"]["questions"], {"at_most": 2, "in_file": 4, "planned": 2})
        self.assertIn("max_test_samples", report["configuration"]["changed_from_file"])

    def test_replaced_server_means_no_score(self):
        report = self.run_it(self.request(self.server(), GOOD + [row("find g8 [replaced]", ["g8"])]))
        self.assertEqual((report["outcome"], report["summary"]["scores"]), ("server_changed_during_the_run", None))

    def test_thinking_uses_helmets_own_switches(self):
        server = self.server()
        report = self.run_it(self.request(server, GOOD, thinking=True))
        self.assertEqual((report["state"], report["configuration"]["changed_from_file"]), ("complete", ["use_chat_template", "thinking"]))
        self.assertEqual({(body["max_tokens"], body["stop"]) for body in map(json.loads, server.bodies)}, {(32788, None)})

    def test_wall_time_limit(self):
        self.patch(helmet, "LIMITS", {**helmet.LIMITS, "wall_seconds": (1, 60)})
        request = self.request(self.server(delay=60), GOOD, limits={"wall_seconds": 12, "total_output_tokens": 1000})
        report = self.run_it(request)
        self.assertEqual((report["outcome"], report["summary"]["scores"]), ("wall_time_limit", None))
        self.assertTrue(12 <= report["attempts"][0]["wall_seconds"] < 35, report["attempts"])
        self.assertEqual(report["summary"]["statuses"], {"not_answered": 4})

    def test_run_continues_when_the_server_was_not_up_yet(self):
        server = self.server()
        request = self.request(server, GOOD)
        url, server.url = server.url, None
        with mock.patch.object(lane, "_wait_ready", side_effect=lane.HarnessError("the server was not ready in time")):
            with self.assertRaisesRegex(lane.HarnessError, "not ready"):
                self.run_it(request)
        self.assertEqual((request["server"]["url"], server.bodies), (url, []))
        self.assertEqual(self.run_it(request, resume=True)["state"], "complete")


def report_request(case, _report, name):
    """The request again, from the folders the case made: the report itself holds no local paths."""
    for folder in sorted(case.work.glob("in*"), key=lambda path: path.stat().st_mtime, reverse=True):
        if sha(folder / "test.jsonl") == lane._load(case.work / name / "run.json")["identity"]["data"]["test_sha256"]:
            identity = lane._load(case.work / name / "run.json")["identity"]
            data = {**identity["data"], "test_file": str(folder / "test.jsonl"), "demo_file": str(folder / "demo.jsonl")}
            return {"request_version": helmet.REQUEST_VERSION, "data": data, "tokenizer": {"path": str(case.work / "tokenizer"), "sha256": identity["tokenizer_sha256"]},
                    **{key: identity[key] for key in ("dataset", "input_tokens", "questions", "thinking", "server", "limits")}}
    raise AssertionError("no such request")


class StandInTests(Cases, Setup):
    def test_saved_files_and_report_cannot_be_edited(self):
        request = self.request(self.server(), GOOD)
        report = self.run_it(request)
        path = self.work / "out/report.json"
        changed = copy.deepcopy(report)
        changed["summary"]["scores"]["substring_exact_match"] = 99.0
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(lane.HarnessError, "does not say what its saved files say"):
            helmet.rescore(self.work / "out", self.cache, request)
        path.write_text(json.dumps(report))
        journal = self.work / "out/private/requests.jsonl"
        journal.write_bytes(journal.read_bytes().replace(b"g1", b"g2"))
        with self.assertRaisesRegex(lane.HarnessError, "changed since the run: requests.jsonl"):
            helmet.rescore(self.work / "out", self.cache, request)

    def test_every_field_of_the_report_is_checked(self):
        request, out = self.request(self.server(), GOOD), self.work / "out"
        report = self.run_it(request)
        path, record_path = out / "report.json", out / "run.json"
        record = lane._load(record_path)
        other = {"evidence_class": "community_observation", "publishable": True, "identity_sha256": "0" * 64, "plan_sha256": "1" * 64, "configuration": {}, "private_files": {}, "experimental": 1}
        for field in [*report, "added"]:
            if field in ("report_version", "state"):
                continue  # any other value is refused before this
            with self.subTest(field):
                path.write_text(json.dumps({**report, field: other.get(field, "changed")}))
                with self.assertRaisesRegex(lane.HarnessError, "saved files say: %s$" % field if field != "private_files" else "private_files"):
                    helmet.rescore(out, self.cache, request)
                if field in report:
                    path.write_text(json.dumps({key: value for key, value in report.items() if key != field}))
                    with self.assertRaisesRegex(lane.HarnessError, "saved files say: %s$" % field):
                        helmet.rescore(out, self.cache, request)
        for field, value in (("publishable", 0), ("private_files", {**report["private_files"], "../../elsewhere": "0" * 64}),
                             ("summary", {**report["summary"], "items_that_any_reply_passes": False})):  # Python takes these for equal
            with self.subTest(field, value=value):
                path.write_text(json.dumps({**report, field: value}))
                with self.assertRaisesRegex(lane.HarnessError, "saved files say: %s$" % field):
                    helmet.rescore(out, self.cache, request)
        path.write_text(json.dumps(report))
        for field, value in (("state", "incomplete"), ("plan_sha256", "0" * 64), ("identity_sha256", "0" * 64)):
            with self.subTest("run.json " + field):
                record_path.write_text(json.dumps({**record, field: value}))
                with self.assertRaisesRegex(lane.HarnessError, "run.json"):
                    helmet.rescore(out, self.cache, request)
        record_path.write_text(json.dumps(record))
        result = helmet.rescore(out, self.cache, request)
        self.assertEqual((result["identical"], result["identity_sha256"], result["evidence_class"], result["publishable"]),
                         (True, lane._digest(record["identity"]), "plumbing_check", False))

    def test_files_changed_together_with_the_report_do_not_grade_again(self):
        request, out = self.request(self.server(), GOOD), self.work / "out"
        self.run_it(request)
        private = out / "private"
        record, plan = lane._load(out / "run.json"), lane._load(private / "plan.json")

        def rebuild():
            new = lane._load(private / "plan.json")
            lane.write_json_atomic(str(out / "run.json"), {**record, "plan_sha256": lane._digest(new)})
            lane.write_json_atomic(str(out / "report.json"), helmet.build_report(request, record["identity"], new, record["attempts"], private))
        # Another reply in the journal, with every digest and total made to fit. Only grading again shows it.
        journal = private / "requests.jsonl"
        original = journal.read_bytes()
        entries = helmet.read_journal(journal)
        body = json.loads(entries[0]["response"])
        body["choices"][0]["message"]["content"] = "nothing of the kind"
        entries[0]["response"] = json.dumps(body)
        journal.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
        rebuild()
        with self.assertRaisesRegex(lane.HarnessError, "saved files say: requests.jsonl"):  # its digest and token counts are of the old one
            helmet.rescore(out, self.cache, request)
        entries[0]["reply"] = helmet._read_reply(entries[0]["response"].encode())
        journal.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
        rebuild()
        self.assertFalse(helmet.rescore(out, self.cache, request)["identical"])
        # A plan that hides that an item passes with any reply. Only planning again shows it.
        journal.write_bytes(original)
        plan[0]["passes_with_any_reply"] = True
        lane.write_json_atomic(str(private / "plan.json"), plan)
        rebuild()
        with self.assertRaisesRegex(lane.HarnessError, "plans other items"):
            helmet.rescore(out, self.cache, request)

    def test_old_output_and_foreign_files_are_never_used(self):
        request = self.request(self.server(), GOOD)
        self.run_it(request)
        with self.assertRaisesRegex(lane.HarnessError, "already holds a run"):
            self.run_it(request)
        with self.assertRaisesRegex(lane.HarnessError, "other settings"):
            self.run_it({**request, "questions": 3}, resume=True)
        (self.work / "home/scorers/helmet/json.py").write_text("raise SystemExit('planted')")
        with self.assertRaisesRegex(lane.HarnessError, "other files than the pinned ones: json.py"):
            self.run_it(request, "second")

    def test_unreadable_token_counts(self):
        def body(count):
            return json.dumps({"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": count}})
        self.assertEqual(helmet._read_reply(body(0))["output_tokens"], 0)
        for count in (-1000, True, 1.8, "3", None):
            self.assertIsNone(helmet._read_reply(body(count)), count)

    def test_the_order_of_identical_requests_changes_nothing(self):
        plan = [{"index": n, "group": "g", "key": "k", "prompt_sha256": lane._digest("p"), "gold_sha256": lane._digest(["a"])} for n in range(2)]
        output = {"data": [{"input_text": "p", "answer": ["a"], "substring_exact_match": right, "exact_match": right, "f1": right} for right in (True, False)]}
        entries = [{"key": "k", "status": 200, "seconds": seconds, "source": "server", "reply": {"has_content": True, "reply_sha256": name}}
                   for seconds, name in ((1.0, "right"), (9.0, "wrong"))]
        forward, backward = (helmet.match(plan, output, order) for order in (entries, entries[::-1]))
        self.assertEqual(forward, backward)
        self.assertEqual([item["scores"]["f1"] for item in forward], [1.0, 0.0])

    def test_relay_hangs_up_on_the_server_when_helmet_gives_up(self):
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)
        with helmet.Endpoint(forward="http://127.0.0.1:%d/v1" % listener.getsockname()[1], journal=self.work / "journal") as endpoint:
            client = socket.create_connection(("127.0.0.1", int(endpoint.base.split(":")[2][:-3])))
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}")
            passed_on, _ = listener.accept()
            passed_on.settimeout(5)
            received = b""
            while not received.endswith(b"\r\n\r\n{}"):
                received += passed_on.recv(4096)
            client.close()
            self.assertEqual(passed_on.recv(4096), b"")  # as a direct connection would, so the server can stop working
            passed_on.close()
        entry, = helmet.read_journal(self.work / "journal")
        self.assertEqual((entry["problem"], entry["status"], helmet.usable(entry)), ("client_left", None, False))

    def test_every_tokenizer_file_is_part_of_the_run(self):
        request = self.request(self.server(), GOOD)
        folder = self.work / "tokenizer"
        (folder / "model.safetensors").write_text("weights")
        self.run_it(request)
        config = folder / "tokenizer_config.json"
        original = config.read_bytes()
        (folder / "model.safetensors").write_text("other weights")
        self.assertTrue(helmet.rescore(self.work / "out", self.cache, request)["identical"])
        # tokenizer.json stays as it is in all three. Each still changes what HELMET or Runner reads.
        for name, change in (("changed", lambda: config.write_bytes(original.replace(b"[CLS]", b"[SEP]"))), ("removed", config.unlink),
                             ("added", lambda: (config.write_bytes(original), (folder / "special_tokens_map.json").write_text("{}")))):
            with self.subTest(name):
                change()
                with self.assertRaisesRegex(lane.HarnessError, "tokenizer files"):
                    helmet.rescore(self.work / "out", self.cache, request)
                lane.write_json_atomic(str(self.work / "out/run.json"), {**lane._load(self.work / "out/run.json"), "state": "incomplete"})
                with self.assertRaisesRegex(lane.HarnessError, "other settings .tokenizer_files_sha256"):
                    self.run_it(request, resume=True)

    def test_a_file_changed_during_the_run_means_no_score(self):
        request = self.request(self.server(delay=1), GOOD)
        journal = self.work / "out/private/requests.jsonl"

        def change():
            while not journal.exists():
                time.sleep(0.02)
            (self.work / "tokenizer/added_tokens.json").write_text("{}")
        threading.Thread(target=change, daemon=True).start()
        self.assertEqual(self.run_it(request)["outcome"], "files_changed_during_the_run")

    def test_replay_gives_out_each_saved_reply_once_and_counts_the_rest(self):
        saved = {hashlib.sha256(b"{}").hexdigest(): [helmet._completion("x").decode()]}
        with helmet.Endpoint(saved=saved) as endpoint:
            codes = []
            for body in (b"{}", b"{}", b"[]"):
                ask = urllib.request.Request(endpoint.base + "/chat/completions", data=body)
                try:
                    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(ask, timeout=5) as answer:
                        codes.append(answer.status)
                except urllib.error.HTTPError as error:
                    codes.append(error.code)
                    error.close()
        self.assertEqual((codes, endpoint.unknown), ([200, 404, 404], 2))

    def test_report_holds_no_text_and_no_paths(self):
        self.run_it(self.request(self.server(), GOOD))
        text = (self.work / "out/report.json").read_text()
        for secret in (str(self.work), "find g1", "Answer:"):
            self.assertNotIn(secret, text)

    def test_requests_that_cannot_work_are_refused(self):
        good = self.request(self.server(), GOOD)
        helmet.validate_request(good)
        for change, message in (({"dataset": "nq"}, "dataset must be"), ({"input_tokens": 4096}, "input_tokens must be"), ({"questions": 101}, "questions must be"),
                                ({"server": {**good["server"], "url": "http://example.com:80/v1"}}, "server.url"),
                                ({"server": {**good["server"], "url": "http://127.0.0.1:80/v1?x=1"}}, "server.url"),
                                ({"data": {**good["data"], "test_file": "/a,b"}}, "comma"), ({"data": {**good["data"], "demo_file": "/a.json"}}, "end in .jsonl"), ({"data": {**good["data"], "origin": "helmet"}}, "data.origin"),
                                ({"tokenizer": {**good["tokenizer"], "path": "/models/gpt-oss"}}, "picks its client"), ({"extra": 1}, "unknown fields")):
            with self.subTest(message), self.assertRaisesRegex(lane.HarnessError, message):
                helmet.validate_request({**good, **change})
        with self.assertRaisesRegex(lane.HarnessError, "test file is missing or is not"):
            helmet.check_files({**good, "data": {**good["data"], "test_sha256": "0" * 64}})


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_HELMET") == "1", "needs `infergrade helmet-rag prepare`")
class RealHelmetTests(Cases, Setup):
    def prepare(self):
        return lane.default_cache()

    def test_cut_passages_and_tokenizer_marks_are_counted(self):
        rows = GOOD + [row("find g8", ["g8"], position=39, passages=40, words=300)]
        report = self.run_it(self.request(self.server(), rows))
        self.assertEqual((report["state"], report["summary"]["items_with_passages_cut"], report["summary"]["items_with_tokenizer_marks"]), ("complete", 1, 1))
        self.assertLess(report["items"][4]["passages_sent_whole"], 40)


if __name__ == "__main__":
    unittest.main()
