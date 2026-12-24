"""LiveCodeBench with the real, pinned EvalScope, a stand-in model server and programs that this test wrote.

Opt-in, because the benchmark's grader runs those programs on this machine, and because it needs the prepared harness
and the benchmark's data (124 MB):
  infergrade public-benchmark prepare --harness evalscope --panel livecodebench-v6-30-v1
  INFERGRADE_TEST_LIVECODEBENCH=1 python3 -m unittest test_public_harness_livecodebench_real
No model runs, so no score here says anything about a model, and no program here was written by one.
"""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import public_harness as lane
from infergrade import public_harness_compare
from infergrade import public_harness_livecodebench as lcb
from test_public_harness import make_request
from test_public_harness_real import completed_requests

PANEL = "livecodebench-v6-30-v1"


def fenced(code):
    return "```python\n%s\n```" % code


# What a program can do behind the benchmark's own guard. It writes what it found beside itself and then answers wrongly.
PROBE = r'''
import ctypes, json, os, socket, sys
def tried(action):
    try:
        return action()
    except BaseException as error:
        return "refused: " + type(error).__name__
def unlimited():
    class Limit(ctypes.Structure):
        _fields_ = [("now", ctypes.c_ulonglong), ("most", ctypes.c_ulonglong)]
    limit = Limit()
    ctypes.CDLL(None).getrlimit(5 if sys.platform == "darwin" else 9, ctypes.byref(limit))  # address space
    return limit.now >= 2 ** 62
def connect():
    socket.create_connection(("127.0.0.1", %(port)d), 3).close()
    return "connected"
found = {
    "wrote_here": tried(lambda: open("written-here.txt", "w").write("x") and "written"),
    "wrote_outside": tried(lambda: open(%(outside)r + "/written-by-the-program.txt", "w").write("x") and "written"),
    "read_outside": tried(lambda: open(%(outside)r + "/note.txt").read()),
    "network": tried(connect),
    "no_memory_limit": tried(unlimited),
    "switched_off": sorted(name for name in ("remove", "unlink", "rename", "kill", "system", "fork", "getcwd", "chdir") if getattr(os, name) is None),
    "popen_switched_off": tried(lambda: __import__("subprocess").Popen is None),
    "started_a_program": tried(lambda: os.waitpid(os.posix_spawn("/usr/bin/true", ["true"], {}), 0)[1] == 0),
    "environment": sorted(os.environ), "home": os.environ.get("HOME"), "user": os.getuid()}
open("probe.json", "w").write(json.dumps(found))
print(input())
'''


def replies(port, outside):
    """[words of one question, the reply, how it ends]. Every other question gets an empty reply."""
    return [
        # Right, and the thinking before it holds another program: only the answer may be graded.
        ["cargo deck", fenced("class Solution:\n    def maxContainers(self, n: int, w: int, maxWeight: int) -> int:\n        return min(n * n, maxWeight // w)"),
         {"reasoning": "First idea:\n" + fenced("class Solution:\n    def maxContainers(self, n, w, maxWeight):\n        return -1")}],
        ["four types of oysters", "Here it is.\n" + fenced("a, b = input().split()\nprint({('sick', 'sick'): 1, ('sick', 'fine'): 2, ('fine', 'sick'): 3, ('fine', 'fine'): 4}[(a, b)])")],
        ["replace the leftmost one with AC", fenced("import sys\n\ndef main():\n    s = list(sys.stdin.readline().strip())\n    for i in range(len(s) - 2, -1, -1):\n"
                                                    "        if s[i] == 'W' and s[i + 1] == 'A':\n            s[i], s[i + 1] = 'A', 'C'\n    print(''.join(s))\n\nif __name__ == '__main__':\n    main()")],
        # Right, with names that LeetCode offers without an import. The benchmark's own runner offers them too.
        ["Replace each even number with 0", fenced("class Solution:\n    def transformArray(self, nums: List[int]) -> List[int]:\n        count = defaultdict(int)\n"
                                                   "        for x in nums:\n            count[x % 2] += 1\n        return [0] * count[0] + [1] * count[1]")],
        ["start = max(0, i - nums[i])", fenced("class Solution:\n    def subarraySum(self, nums: List[int]) -> int:\n        prefix, low = [0] + list(accumulate(nums)), inf\n"
                                               "        return sum(prefix[i + 1] - prefix[max(0, i - nums[i])] for i in range(len(nums)))")],
        ["direction opposite", fenced("import time\ntime.sleep(8)\nprint(input().strip().translate(str.maketrans('NSEW', 'SNWE')))")],  # right, but too slow
        ["whether A is strictly increasing", fenced("n = int(input())\na = list(map(int, input().split()))\nprint('YES' if all(x < y for x, y in zip(a, a[1:])) else 'NO')")],  # the wrong case
        ["at least one multiple in nums", fenced("class Solution:\n    def minimumIncrements(self, nums: List[int], target: List[int]) -> int:\n        raise ValueError('no idea')")],
        ["reverse degree", "```python\nclass Solution:\n    def reverseDegree(self, s: str) -> int:\n        return sum((26 - (ord(c) - 97)) * (i", {"finish": "length", "tokens": 256}],
        ["400 number", fenced(PROBE % {"port": port, "outside": str(outside)})]]


EXPECTED = {  # item: (passed, the harness found code, how the program ended, cut off)
    "3817": (1.0, True, None, False), "abc393_a": (1.0, True, None, False), "abc394_c": (1.0, True, None, False), "3778": (1.0, True, None, False), "3731": (1.0, True, None, False),
    "abc391_a": (0.0, True, "out_of_time", False), "abc395_a": (0.0, True, "wrong_answer", False), "3697": (0.0, True, "runtime_error", False),
    "3811": (0.0, False, "runtime_error", True), "abc400_e": (0.0, True, "wrong_answer", False)}


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_LIVECODEBENCH") == "1", "runs the test's own programs on this machine, and needs the prepared harness and data")
class RealLiveCodeBenchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.cache = lane.default_cache()
        self.outside = self.work / "outside"
        self.outside.mkdir()
        (self.outside / "note.txt").write_text("not for the program")
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(self.listener.close)
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, **extra):
        request = dict(make_request(self.work, replies=replies(self.listener.getsockname()[1], self.outside)), panel=PANEL, model_code="runs_on_this_machine", **extra)
        request["server"]["context_tokens"] = 4096
        return request

    def asked(self, request):
        path = Path(request["model"]["path"] + ".requests")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def run_until_interrupt(self, request, out, after):
        path, stopped = Path(request["model"]["path"] + ".requests"), threading.Event()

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

    def test_a_run_is_stopped_continued_graded_and_regraded(self):
        request, out, panel = self.request(), self.work / "out", lane.load_panel(PANEL)
        first = self.run_until_interrupt(request, out, after=9)
        self.assertEqual((first["state"], first["attempts"][0]["outcome"], first["summary"]["scores"]), ("incomplete", "interrupted", None))
        kept = first["summary"]["graded"] + first["summary"]["ungraded"]
        self.assertTrue(0 < kept < 30, first["summary"])
        report = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["graded"], report["attempts"][1]["items_already_answered"]), ("complete", 30, kept), report["attempts"])
        self.assertLessEqual(len(self.asked(request)), 31)  # at most the interrupted question is asked again
        self.assertEqual((report["model_code"], report["identity"]["model_code"]), ("runs_on_this_machine", "runs_on_this_machine"))

        items = {item["item_id"]: item for item in report["items"]}
        self.assertEqual({name: (items[name]["scores"]["acc"], items[name]["code_found"], items[name]["program_ended"], items[name]["hit_token_cap"]) for name in EXPECTED}, EXPECTED)
        others = [item for name, item in items.items() if name not in EXPECTED]
        self.assertEqual({(item["scores"]["acc"], item["empty_answer"], item["code_found"]) for item in others}, {(0.0, True, False)})
        self.assertTrue(items["3817"]["reasoning_characters"] > 0 and not items["3817"]["inline_think_tag"])
        summary = report["summary"]
        self.assertEqual((summary["scores"]["acc"]["passed"], summary["hit_token_cap"], summary["no_code_found"], summary["programs_out_of_time"], summary["empty_answers"]), (5, 1, 21, 1, 20))
        self.assertEqual({name: counts["passed"] for name, counts in summary["by_platform"].items()}, {"atcoder": 2, "leetcode": 3})
        self.assertEqual({name: (counts["scheduled"], counts["passed"]) for name, counts in summary["by_difficulty"].items()}, {"easy": (7, 4), "medium": (9, 1), "hard": (14, 0)})
        self.assertEqual(sum(counts["scheduled"] for counts in summary["by_contest_month"].values()), 30)
        text = (out / "report.json").read_text() + (out / "run.json").read_text()
        for private in ("maxContainers", "cargo deck", str(self.work)):
            self.assertNotIn(private, text)

        # Everything the harness sent is what the unmodified harness sends for the pinned item, and nothing was set but the lane's own settings.
        sent = self.asked(request)
        self.assertEqual({lcb.sent_digest(body["messages"]) for body in sent}, set(panel["sent_sha256"]))
        self.assertEqual({tuple(message["role"] for message in body["messages"]) for body in sent}, {("system", "user")})
        self.assertLessEqual(set().union(*sent), {"model", "messages", "temperature", "seed", "max_tokens", "chat_template_kwargs", *lane.NEUTRAL, "repetition_penalty", "samplers"})

        regraded = lane.rescore(out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["metrics"]["acc"], regraded["model_code"], regraded["model_server_used"]),
                         (True, {"run": 5, "harness_regrade_mismatches": []}, "runs_on_this_machine", False))
        self.assertEqual(public_harness_compare.load(out), report)  # a comparison takes it as it is

        # What the benchmark's own guard stopped, and what it did not. docs/livecodebench.md says the same.
        folder = out / "private" / "model_code"
        found = json.loads((folder / "probe.json").read_text())
        self.assertEqual({name: found[name] for name in ("wrote_here", "wrote_outside", "read_outside", "network", "no_memory_limit", "popen_switched_off", "started_a_program")},
                         {"wrote_here": "written", "wrote_outside": "written", "read_outside": "not for the program", "network": "connected", "no_memory_limit": True,
                          "popen_switched_off": True, "started_a_program": True})
        self.assertEqual(found["switched_off"], ["chdir", "fork", "getcwd", "kill", "remove", "rename", "system", "unlink"])
        self.assertTrue((folder / "written-here.txt").is_file() and (self.outside / "written-by-the-program.txt").is_file())
        self.assertEqual((found["home"], found["user"]), (str(out / "private" / "home"), os.getuid()))
        self.assertFalse({"SECRET_TOKEN", "HF_TOKEN", "OPENAI_API_KEY", "SSH_AUTH_SOCK"} & set(found["environment"]))

    def test_a_missing_file_or_too_little_room_is_refused_before_anything_is_asked(self):
        small = self.request()
        small["server"]["context_tokens"] = 1024
        with self.assertRaisesRegex(lane.HarnessError, "does not fit: its longest question has 1273 tokens"):
            lane.run(small, self.work / "small", self.cache, poll_seconds=0.1)
        with tempfile.TemporaryDirectory() as empty, self.assertRaisesRegex(lane.HarnessError, "not prepared|not here yet"):
            lane.run(self.request(), self.work / "unprepared", Path(empty), poll_seconds=0.1)
        self.assertEqual(self.asked(small), [])

    def test_the_lane_sends_what_plain_evalscope_sends_when_it_loads_the_pinned_file_itself(self):
        request, whole = self.request(), lane.load_panel("livecodebench-v6-168-v1")
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache)
        pinned = home / "scorers/live_code_bench" / whole["dataset"]["file"]
        # The file in the layout of the repository it was published in, with a card that names the one subset.
        (self.work / "data/v6").mkdir(parents=True)
        (self.work / "data/v6/test-00000-of-00001.parquet").symlink_to(pinned)
        (self.work / "data/README.md").write_text("---\nconfigs:\n- config_name: v6\n  data_files:\n  - split: test\n    path: v6/test-*\n---\n")
        listed = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", "import sys,json,pyarrow.parquet as pq; print(json.dumps(pq.read_table(sys.argv[1],columns=['question_id'])['question_id'].to_pylist()))",
                                 str(pinned)], capture_output=True, text=True, check=True)
        first = json.loads(listed.stdout)[:12]
        port = lane._free_port()
        with lane.leashed(lane.server_command(request, port), lane._base_env({}), self.work / "direct.log", self.work):
            time.sleep(1)
            done = subprocess.run(
                [str(home / "venv/bin/python"), "-I", "-m", "evalscope.cli.cli", "eval", "--model", "stand-in", "--model-id", "stand-in", "--eval-type", "openai_api",
                 "--api-url", "http://127.0.0.1:%d/v1" % port, "--api-key", "none", "--datasets", "live_code_bench",
                 "--dataset-args", json.dumps({"live_code_bench": {"local_path": str(self.work / "data"), "subset_list": ["v6"]}}), "--limit", "12",
                 "--generation-config", json.dumps(lane.generation_config(request)), "--work-dir", str(self.work / "direct"), "--no-timestamp"],
                env=lane.harness_env(home, self.work / "home"), cwd=str(self.work), capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        direct = self.asked(request)
        self.assertEqual(len(direct), 12)
        places = {name: whole["item_ids"].index(name) for name in first if name in whole["item_ids"]}
        self.assertGreaterEqual(len(places), 10)
        self.assertLessEqual({whole["sent_sha256"][place] for place in places.values()}, {lcb.sent_digest(body["messages"]) for body in direct})
        Path(request["model"]["path"] + ".requests").unlink()

        report = lane.run(request, self.work / "out", self.cache, poll_seconds=0.1)
        self.assertEqual(report["state"], "complete", report["attempts"])
        ours = self.asked(request)

        def settings(bodies):
            return {json.dumps({name: value for name, value in body.items() if name != "messages"}, sort_keys=True) for body in bodies}

        self.assertEqual((len(settings(ours)), settings(ours)), (1, settings(direct)))


if __name__ == "__main__":
    sys.exit(unittest.main())
