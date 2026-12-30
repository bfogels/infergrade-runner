"""The long document workloads, with invented contracts. Then the real data and real AIPerf against a stand-in server (opt-in).

Opt-in tests need `infergrade public-benchmark prepare --harness aiperf --data cuad` and
INFERGRADE_TEST_PUBLIC_HARNESS=1. No model runs, so no time here says anything about a model.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from infergrade import endpoint_compare, endpoint_performance as perf, long_documents as long, public_harness as lane
from test_endpoint_performance import performance_request
from test_managed_vllm import Host, vllm_request

FILES = lane._resources() / "workloads"


def long_request(work, workload="contract-chat-30-8k-v1", context=None, **options):
    request = performance_request(work, **options)
    return dict(request, workload=workload, server=dict(request["server"], context_tokens=context or long.WINDOWS[workload]))


def contract(title, text):
    return {"context": text, "qas": [{"id": "%s__%s" % (title, kind), "question": "%s of %s?" % (kind, title),
                                      "answers": [{"text": "%s one" % kind}, {"text": "%s two" % kind}]} for kind in ("Parties", "Term", "Date")]}


class ShapeTests(unittest.TestCase):
    TEXTS = {title: contract(title, "Whole text of %s.\n\n  2. End." % title) for title in "ABC"}
    WORKLOAD = {"contracts": [{"title": title, "categories": ["Term", "Date", "Parties"]} for title in "ABC"]}

    def test_the_three_questions_of_a_conversation(self):
        first, follow_up, fresh = long.conversations(self.WORKLOAD, self.TEXTS, 3, "salt")[0]
        mark, text = first[0]["content"].split("\n\n", 1)
        self.assertRegex(mark, "^[0-9a-f]{16}$")
        self.assertEqual((len(first), first[0]["role"], text), (1, "user", "Whole text of A.\n\n  2. End.\n\nTerm of A?"))
        self.assertEqual(follow_up, [*first, {"role": "assistant", "content": "Term one\nTerm two"}, {"role": "user", "content": "Date of A?"}])
        self.assertEqual((len(fresh), fresh[0]["content"].split("\n\n", 1)[1]), (1, "Whole text of B.\n\n  2. End.\n\nParties of B?"))
        self.assertNotEqual(fresh[0]["content"][:16], mark)

    def test_nothing_is_read_twice_except_by_a_follow_up(self):
        chats = [chat for salt in ("one", "two") for chat in long.conversations(self.WORKLOAD, self.TEXTS, 3, salt)]
        marks = [messages[0]["content"][:16] for chat in chats for messages in chat]
        self.assertEqual(len(set(marks)), 2 * len(chats))
        self.assertTrue(all(marks[n] == marks[n + 1] != marks[n + 2] for n in range(0, len(marks), 3)))

    def test_a_conversation_is_the_same_in_a_short_run(self):
        short, whole = (long.conversations(self.WORKLOAD, self.TEXTS, count, "salt") for count in (1, 3))
        self.assertEqual(short, whole[:1])
        self.assertIn("text of A.", whole[2][2][0]["content"])  # the last one opens the first contract


class WorkloadTests(unittest.TestCase):
    def test_every_file_is_complete_and_fits_its_window(self):
        pin, seen = lane.load_pins()["scorers"][long.SOURCE], set()
        self.assertEqual({path.stem for path in FILES.glob("contract-chat-*.json")}, set(long.WINDOWS))
        self.assertTrue(pin["on_request"])
        for name, window in long.WINDOWS.items():
            with self.subTest(name=name):
                workload = lane._load(FILES / (name + ".json"))
                titles = {entry["title"] for entry in workload["contracts"]}
                self.assertEqual((workload["workload_id"], workload["source"], workload["window_tokens"], len(workload["contracts"]), len(titles)), (name, long.SOURCE, window, 30, 30))
                self.assertEqual(workload["file_sha256"], pin["files"][workload["file"]]["sha256"])
                self.assertTrue(all(len(set(entry["categories"])) == 3 for entry in workload["contracts"]))
                if name != "contract-chat-30-4k-v2":  # the corrected version of v1 shares most of its contracts
                    self.assertFalse(titles & seen)
                    seen |= titles
                # Models count up to 11% more tokens for the longest requests than o200k_base does.
                self.assertTrue(1.11 * workload["request_tokens"]["longest"] <= long.ROOM[name] == window - long.REPLY_TOKENS)

    def test_a_window_without_room_for_the_longest_request_and_the_reply_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            for name, window in long.WINDOWS.items():
                request = long_request(Path(temporary), name)
                request["reply"]["max_tokens"] = 512
                perf.validate_request(request)
                for change in ({"server": dict(request["server"], context_tokens=window - 1)}, {"reply": {"max_tokens": 513, "thinking": False}}):
                    with self.subTest(name=name, change=change), self.assertRaisesRegex(lane.HarnessError, "%s needs server.context_tokens of at least %d plus" % (name, window - 512)):
                        perf.validate_request({**request, **change})
            with self.assertRaisesRegex(lane.HarnessError, "multiple of 3"):
                perf.validate_request(dict(request, load={"concurrency": [1], "requests_per_level": 10}))
            self.assertTrue(perf.request_body(request)["cache_prompt"])
            with self.assertRaisesRegex(lane.HarnessError, "contract-chat-30-16k-v1"):
                perf.validate_request(dict(request, workload="contract-chat-30-64k-v1"))

    def test_a_long_level_asks_everything_again_with_new_marks(self):
        texts = {title: contract(title, title) for title in map(str, range(30))}
        workload = {"contracts": [{"title": title, "categories": ["Term", "Date", "Parties"]} for title in texts]}
        with tempfile.TemporaryDirectory() as temporary:
            request = long_request(Path(temporary), requests=270)
            perf.validate_request(request)
            for requests in (93, 135, 260):
                with self.assertRaisesRegex(lane.HarnessError, "or a multiple of 90"):
                    perf.validate_request(dict(request, load={"concurrency": [1], "requests_per_level": requests}))
            planned = perf.write_conversations(Path(temporary) / "out.json", request, workload, texts)
        self.assertEqual(len(planned), 270)
        self.assertEqual([messages[0]["content"][16:] for messages in planned[:90]], [messages[0]["content"][16:] for messages in planned[180:]])
        self.assertEqual(len({messages[0]["content"][:16] for messages in planned}), 180)  # two per conversation, never one from an earlier round

    def test_missing_or_damaged_contracts_name_the_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            home, workload = Path(temporary), lane._load(FILES / "contract-chat-30-4k-v1.json")
            with self.assertRaisesRegex(lane.HarnessError, "not here yet; run `infergrade public-benchmark prepare --harness aiperf --data cuad`"):
                long.read(home, workload)
            path = home / "scorers" / long.SOURCE / workload["file"]
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"data": [{"title": "A", "paragraphs": [contract("A", "text")]}, {"title": "B", "paragraphs": []}]}))
            with self.assertRaisesRegex(lane.HarnessError, "damaged"):
                long.read(home, workload)
            found = long.read(home, {**workload, "file_sha256": lane._sha256_file(path), "contracts": [{"title": "A"}]})
            self.assertEqual(found, {"A": contract("A", "text")})

    def test_data_is_fetched_only_for_its_own_harness(self):
        parser = argparse.ArgumentParser()
        lane.add_arguments(parser)
        for harness, data, wanted in (("evalscope", ["cuad"], None), ("aiperf", ["openai_mrcr"], None), ("aiperf", ["cuad"], {"aiperf": ("cuad",)}),
                                      ("all", ["cuad", "openai_mrcr"], {"aiperf": ("cuad",), "evalscope": ("openai_mrcr",), "inspect": ()}),
                                      ("all", ["cuad", "longbench_v2"], {"aiperf": ("cuad",), "evalscope": ("longbench_v2",), "inspect": ()}),
                                      ("aiperf", [], {"aiperf": ()})):
            with self.subTest(harness=harness, data=data), mock.patch.object(lane, "prepare") as prepare, mock.patch("builtins.print"):
                args = parser.parse_args(["prepare", "--harness", harness, *("--data=" + item for item in data)])
                with mock.patch.object(lane.scicode, "prepare") as scicode:
                    code = lane.command(args)
                scicode.assert_not_called()
                self.assertEqual(code, 2 if wanted is None else 0)
                self.assertEqual({call.args[2]: call.args[3] for call in prepare.call_args_list}, wanted or {})


# Counts tokens with the tokenizer file pinned for the client. Reads a JSON list of texts.
COUNT = "import json,sys,tiktoken; e=tiktoken.get_encoding('o200k_base'); print(json.dumps([len(e.encode(t, disallowed_special=())) for t in json.load(sys.stdin)]))"


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.home = lane.harness_home(lane.harness_pins(lane.load_pins(), "aiperf"), lane.default_cache())
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def count(self, texts):
        done = subprocess.run([str(self.home / "venv/bin/python"), "-I", "-c", COUNT], input=json.dumps(texts), capture_output=True, text=True, check=True,
                              env={"TIKTOKEN_CACHE_DIR": str(self.home / "tiktoken")})
        return json.loads(done.stdout)

    def test_the_contracts_and_questions_follow_their_written_rule(self):
        def rank(*parts):
            return hashlib.sha256(":".join(parts).encode()).hexdigest()

        contracts = {}
        for entry in lane._load(self.home / "scorers" / long.SOURCE / "CUAD_v1.json")["data"]:
            asked = sorted((question for question in entry["paragraphs"][0]["qas"] if question["answers"]), key=lambda question: rank("contract-chat-v1", question["id"]))[:3]
            if len(asked) == 3:
                contracts[entry["title"]] = (entry["paragraphs"][0]["context"], asked)
        texts = [text for body, asked in contracts.values() for text in ("\n\n".join([body, asked[0]["question"]]), "\n".join(part["text"] for part in asked[0]["answers"]), asked[1]["question"])]
        counts = self.count(texts)
        follow_up = {title: sum(counts[3 * n:3 * n + 3]) for n, title in enumerate(contracts)}
        for name, (low, high) in {"contract-chat-30-4k-v1": (2000, 3000), "contract-chat-30-4k-v2": (2000, 3000), "contract-chat-30-8k-v1": (5000, 6700), "contract-chat-30-16k-v1": (11000, 14000), "contract-chat-30-32k-v1": (22000, 30000)}.items():
            with self.subTest(name=name):
                workload = lane._load(FILES / (name + ".json"))
                self.assertIn("%d to %d o200k_base tokens" % (low, high), workload["selection_rule"])
                fit, texts = [], set()
                for title in sorted((title for title, tokens in follow_up.items() if low <= tokens <= high), key=lambda title: rank(name, title)):
                    if name.endswith("-v1") or contracts[title][0] not in texts:  # v2 holds no text twice
                        fit.append(title)
                        texts.add(contracts[title][0])
                fit = fit[:30]
                self.assertEqual(len({contracts[title][0] for title in fit}), 30 if name != "contract-chat-30-4k-v1" else 29)
                self.assertEqual([entry["title"] for entry in workload["contracts"]], fit)
                self.assertEqual([["%s__%s" % (entry["title"], kind) for kind in entry["categories"]] for entry in workload["contracts"]], [[question["id"] for question in contracts[title][1]] for title in fit])
                # What is really sent, less the mark, has the stated length, and holds whole contracts.
                sent = [messages for chat in long.conversations(workload, long.read(self.home, workload), 30, "salt") for messages in chat]
                self.assertTrue(all(messages[0]["content"][18:].startswith(contracts[fit[(n // 3 + (n % 3 == 2)) % 30]][0] + "\n\n") for n, messages in enumerate(sent)))
                pieces = [[messages[0]["content"][18:], *(message["content"] for message in messages[1:])] for messages in sent]
                counts, place, tokens = self.count([piece for request in pieces for piece in request]), 0, []
                for request in pieces:
                    tokens.append(sum(counts[place:place + len(request)]))
                    place += len(request)
                self.assertEqual(workload["request_tokens"], {"shortest": min(tokens), "longest": max(tokens), "all": sum(tokens)})
                self.assertEqual(perf.known_lengths(name)["lengths"], tokens)

    def test_long_conversations_with_the_real_client(self):
        for name in ("contract-chat-30-4k-v1", "contract-chat-30-32k-v1"):
            with self.subTest(name=name):
                (self.work / name).mkdir()
                report = perf.run(long_request(self.work / name, name, requests=12, levels=(1, 4)), self.work / name / "out", lane.default_cache())
                self.assertEqual((report["state"], report["stopped_by"], report["sampler_confirmed_by_server_log"]), ("complete", None, True), (self.work / name / "out/private/client.log").read_text()[-3000:])
                workload = lane._load(FILES / (name + ".json"))
                self.assertEqual((report["workload_sha256"], report["runner"]["long_documents_sha256"]), (lane._digest(workload), lane._sha256_file(Path(long.__file__))))
                for level in report["levels"]:
                    self.assertEqual((level["summary"]["answered"], level["summary"]["peak_in_flight"]), (12, level["concurrency"]))
                    self.assertEqual({kind: part["answered"] for kind, part in level["by_kind"].items()}, dict.fromkeys(perf.KINDS, 4))
                bodies = [json.loads(line) for line in (self.work / name / "model.gguf.requests").read_text().splitlines()]
                chosen = long.read(self.home, workload)
                self.assertEqual(sorted(body["messages"][0]["content"][18:].split("\n\nHighlight the parts")[0] for body in bodies),
                                 sorted(2 * [text for n in range(4) for text in (2 * [chosen[workload["contracts"][n]["title"]]["context"]] + [chosen[workload["contracts"][n + 1]["title"]]["context"]])]))
                text = (self.work / name / "out/report.json").read_text()
                self.assertFalse([private for private in (str(self.work), "Highlight the parts", workload["contracts"][0]["title"]) if private in text])

    def test_a_long_level_goes_on_without_a_pause_on_one_server(self):
        report = perf.run(long_request(self.work, "contract-chat-30-4k-v1", requests=180, levels=(4,)), self.work / "out", lane.default_cache())
        level, = report["levels"]
        self.assertEqual((report["state"], level["summary"]["answered"], [part["answered"] for part in level["by_round"]]), ("complete", 180, [90, 90]))
        self.assertEqual([row["request"] for row in level["requests"]], list(range(180)))
        first, second = level["by_round"]
        self.assertLess(first["started_ns"], second["started_ns"])
        self.assertLess(second["started_ns"] - first["ended_ns"], 10**9)
        endpoint_compare.check(report)
        second["on_time"] -= 1
        with self.assertRaisesRegex(lane.HarnessError, "do not follow from its requests"):
            endpoint_compare.check(report)

    def test_a_request_that_does_not_fit_this_models_count_stops_the_run(self):
        report = perf.run(long_request(self.work, requests=6, levels=(1, 2), rejects="request (8300 tokens) exceeds the available context size (8192 tokens), try increasing it"),
                          self.work / "out", lane.default_cache())
        self.assertEqual((report["state"], report["stopped_by"], len(report["levels"]), report["levels"][0]["summary"]["failed"]), ("incomplete", "context_too_small", 1, 6))


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class ReuseTests(Host):
    def test_a_server_that_keeps_prompts_reuses_only_the_follow_up(self):
        with mock.patch.object(lane, "readiness_problem", return_value=None), mock.patch.object(lane, "competing_benchmark", return_value=False):
            report = perf.run(vllm_request(self.work / "model", workload="contract-chat-30-8k-v1", levels=(1, 2)), self.work / "out", lane.default_cache())
        self.assertEqual((report["state"], report["stopped_by"]), ("complete", None))
        for level in report["levels"]:
            kinds = level["by_kind"]
            self.assertEqual((level["unexpected_reuse"], kinds["first"]["reused_prompt_tokens"]), (0, 0))
            self.assertLess(kinds["fresh"]["reused_prompt_tokens"], 0.01 * kinds["fresh"]["prompt_tokens"])
            self.assertGreater(kinds["follow_up"]["reused_prompt_tokens"], 0.9 * kinds["follow_up"]["prompt_tokens"])


if __name__ == "__main__":
    unittest.main()
