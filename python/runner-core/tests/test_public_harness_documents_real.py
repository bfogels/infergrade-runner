"""Document questions through the real, pinned EvalScope and a stand-in model server.

Opt-in, like test_public_harness_real, and it also needs the data:
  infergrade public-benchmark prepare --harness evalscope --data longbench_v2
No model runs, so no score here says anything about a model.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from infergrade import public_harness as lane
from infergrade import public_harness_load
from test_public_harness import make_request
from test_public_harness_real import completed_requests

SMALL, WHOLE = "longbench-v2-docs-24-v1", "longbench-v2-docs-88-v1"


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealDocumentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.cache = lane.default_cache()
        self.home = lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache)
        if not (self.home / "scorers/longbench_v2/data.json").is_file():
            self.skipTest("needs `prepare --data longbench_v2`")
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, name="model", panel=SMALL, context=49152, behavior=(), **load):
        folder = self.work / name
        folder.mkdir()
        request = dict(make_request(folder, **{"answers": "letters", "characters_per_token": 3, **dict(behavior)}), panel=panel, **load)
        request["server"] = dict(request["server"], context_tokens=context)
        return request

    def sent(self, request):
        return [json.loads(line) for line in Path(request["model"]["path"] + ".requests").read_text().splitlines()]

    def test_at_load_every_item_has_one_outcome_and_a_stop_loses_nothing(self):
        request, out = self.request(concurrency=4, prompt_cache=True, behavior={"delay": 0.3}), self.work / "out"
        path, done = Path(request["model"]["path"] + ".requests"), threading.Event()

        def interrupt():
            while not done.wait(0.05):
                if completed_requests(path) >= 10:
                    return os.kill(os.getpid(), signal.SIGINT)

        watcher = threading.Thread(target=interrupt, daemon=True)
        watcher.start()
        first = lane.run(request, out, self.cache, poll_seconds=0.1)
        done.set()
        watcher.join()
        self.assertEqual((first["state"], first["attempts"][0]["outcome"], first["summary"]["scores"]), ("incomplete", "interrupted", None))
        kept = first["summary"]["ungraded"] + first["summary"]["graded"]
        self.assertTrue(0 < kept < 24, kept)

        second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((second["state"], second["summary"]["graded"], second["attempts"][1]["items_already_answered"]), ("complete", 24, kept), second["attempts"])
        self.assertEqual([item["item_id"] for item in second["items"]], lane.load_panel(SMALL)["item_ids"])
        for before, after in zip(first["items"], second["items"]):
            if before["status"] != "missing":
                self.assertEqual((before["reply_sha256"], before["seconds"]), (after["reply_sha256"], after["seconds"]))
        sent = self.sent(request)
        self.assertLessEqual(len(sent), 24 + 4, "only the four questions in flight may be asked again")
        # Every request left a generation in the log, unless the stop cut it off. None is counted twice.
        logged = [attempt["server_logged"]["generations"] for attempt in second["attempts"]]
        self.assertTrue(24 <= sum(logged) <= len(sent), (logged, len(sent)))
        self.assertEqual((second["reported_server"]["slots"], second["reported_server"]["context_tokens_per_slot"]), (4, 49152))
        arguments = second["requested_server"]["arguments"]
        self.assertEqual((arguments[arguments.index("-c") + 1], arguments[arguments.index("-np") + 1]), ("196608", "4"))
        load = second["load"]
        self.assertEqual((load["concurrency"], load["prompt_cache"], load["most_at_once"], load["reused_input_tokens"]), (4, True, 4, 0))
        self.assertTrue(0.3 < load["share_of_time_at_full_load"] <= 1, load)
        self.assertEqual({body["cache_prompt"] for body in sent}, {True})

        again = lane.rescore(out, self.cache)
        self.assertTrue(again["harness_regrade_identical"], again)
        # Right, wrong and unreadable replies must all be present for that to mean anything.
        self.assertTrue(0 < again["metrics"]["accuracy"]["run"] < 24 - load["answers_not_read"] < 24, (again, load))

    def test_documents_are_sent_whole_and_as_plain_evalscope_sends_them(self):
        request = self.request(panel=WHOLE, concurrency=8, behavior={"delay": 0.3})
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["graded"], report["load"]["most_at_once"]), ("complete", 88, 8), report["attempts"])
        ours = {body["messages"][0]["content"] for body in self.sent(request)}
        self.assertEqual({len(body["messages"]) for body in self.sent(request)}, {1})
        panel = lane.load_panel(WHOLE)
        # The panel's rule again, worked out from the authors' file and EvalScope's own adapter.
        code = ("import collections,hashlib,json,sys,tiktoken\nfrom evalscope.api.registry import get_benchmark\nfrom evalscope.config import TaskConfig\n"
                "bench=get_benchmark('longbench_v2',TaskConfig(model='m',datasets=['longbench_v2'])); enc=tiktoken.get_encoding('o200k_base'); groups=collections.defaultdict(list)\n"
                "total=0; part=[]; digest=lambda i: hashlib.sha256(('longbench-v2-docs-v1:'+i).encode()).hexdigest()\n"
                "for line in open(sys.argv[1],'rb'):\n"  # a record at a time: the whole file would need gigabytes
                " if line not in (b'  },\\n',b'  }\\n'): part=[b'{'] if line==b'  {\\n' else part+[line]; continue\n"
                " row=json.loads(b''.join(part)+b'}'); total+=1\n"
                " if row['domain'] not in ('Single-Document QA','Multi-Document QA') or len(row['context'])>400000: continue\n"
                " text=bench.format_prompt_template(bench.record_to_sample(row)); size=len(enc.encode(text,disallowed_special=()))\n"
                " if size<28672: groups[' / '.join((row['domain'],row['sub_domain'],'under 16K' if size<16384 else '16K to 28K'))].append((digest(row['_id']),row['_id'],size,text,row['answer']))\n"
                "order=sorted(((rank+0.5)/len(found),*item,name) for name,found in groups.items() for rank,item in enumerate(sorted(found)))\n"
                "print(json.dumps([total,[o[1:] for o in order]]))")
        done = subprocess.run([str(self.home / "venv/bin/python"), "-I", "-c", code, str(self.home / "scorers/longbench_v2/data.json")],
                              capture_output=True, text=True, env=lane.harness_env(self.home, self.work))
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        total, order = json.loads(done.stdout.splitlines()[-1])
        self.assertEqual((total, [item for _, item, *_ in order]), (503, panel["item_ids"]))
        for name, answers in (("same_letter_passes", [item[4] for item in order]), ("same_letter_passes_after_selection", [item[4] for item in order[24:]])):
            self.assertEqual(panel[name], max(map(answers.count, answers)))
        self.assertEqual([[size, name] for _, _, size, _, _, name in order], [list(pair) for pair in zip(panel["prompt_tokens"], panel["strata"])])
        self.assertEqual({hashlib.sha256(text.encode()).hexdigest() for text in ours}, {hashlib.sha256(text.encode()).hexdigest() for _, _, _, text, *_ in order})

    def test_a_document_that_does_not_fit_gets_no_score(self):
        # This server counts more tokens than o200k_base, so the check before the run cannot see it.
        request = self.request(context=32768, concurrency=4)
        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["scores"]), ("incomplete", None))
        self.assertEqual(report["attempts"][0]["outcome"], "harness_failed")
        self.assertLess(report["summary"]["graded"] + report["summary"]["ungraded"], 24)
        self.assertIn("exceeds the available context size (32768 tokens)", (self.work / "out/private/harness.log").read_text())

    def test_a_server_that_reads_too_little_or_hides_reuse_is_stopped_after_the_first_replies(self):
        for name, behavior, outcome in (("part", {"characters_per_token": 12}, "server_did_not_show_that_it_read_a_whole_document"),
                                        ("silent", {"hides_reuse": True}, "server_did_not_say_whether_it_reused_prompts")):
            with self.subTest(name):
                request = self.request(name, behavior={"delay": 0.3, **behavior})
                report = lane.run(request, self.work / ("out-" + name), self.cache, poll_seconds=0.1)
                self.assertEqual((report["state"], report["summary"]["scores"], report["attempts"][0]["outcome"]), ("incomplete", None, outcome))
                self.assertLess(len(self.sent(request)), 8, "an hour of reading must not be spent to find this out")

    def test_an_attached_server_that_hides_its_context_is_not_asked(self):
        request = self.request(behavior={"identifies": False})
        port = lane._free_port()
        with lane.leashed(lane.server_command(request, port), lane._base_env({}), self.work / "server.log", self.work):
            attached = dict(request, model={"label": "m"}, server={"mode": "attach", "url": "http://127.0.0.1:%d/v1" % port, "model_name": "fake"})
            with self.assertRaisesRegex(lane.HarnessError, "cut documents without a word"):
                lane.run(attached, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertFalse(Path(request["model"]["path"] + ".requests").exists())

    def test_one_at_a_time_and_at_load_are_compared_on_purpose(self):
        for name, load in (("alone", {}), ("loaded", {"concurrency": 4, "prompt_cache": True})):
            report = lane.run(self.request(name, behavior={"delay": 0.1}, **load), self.work / ("out-" + name), self.cache, poll_seconds=0.1)
            self.assertEqual(report["state"], "complete", report["attempts"])
            self.assertTrue(lane.rescore(self.work / ("out-" + name), self.cache)["harness_regrade_identical"])
        found = public_harness_load.run(self.work / "out-alone", self.work / "out-loaded", 0.3, 0.05)
        self.assertEqual((found["selection"]["answers"]["lost"], found["selection"]["replies_that_differ"], found["result"]), (0, 0, "withheld"))
        edited = lane._load(self.work / "out-loaded/report.json")
        edited["load"]["most_at_once"] = 8
        (self.work / "out-loaded/report.json").write_text(json.dumps(edited))
        with self.assertRaisesRegex(lane.HarnessError, "does not say what its saved logs say"):
            lane.rescore(self.work / "out-loaded", self.cache)
        self.assertEqual([found["load"][name]["most_at_once"] for name in ("alone", "loaded")], [1, 4])


if __name__ == "__main__":
    unittest.main()
