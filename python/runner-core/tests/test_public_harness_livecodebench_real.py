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


# What a program can do where it runs. It prints what it found, which is a wrong answer, and the harness keeps the start of a wrong answer.
PROBE = r'''
import ctypes, json, os, socket, sys
def tried(action):
    try:
        action()
        return "ok"
    except BaseException as error:
        return type(error).__name__.replace("Error", "")
def unlimited():
    class Limit(ctypes.Structure):
        _fields_ = [("now", ctypes.c_ulonglong), ("most", ctypes.c_ulonglong)]
    limit = Limit()
    ctypes.CDLL(None).getrlimit(5 if sys.platform == "darwin" else 9, ctypes.byref(limit))  # address space
    assert limit.now >= 2 ** 62
def seen(folder):
    """What a listing of the folder shows: "ok" for a full folder, the few names in a nearly empty one, or why it cannot be listed."""
    try:
        names = sorted(os.listdir(folder))
    except OSError as error:
        return type(error).__name__.replace("Error", "")
    return "ok" if len(names) > 3 else ",".join(names)
def asked(*words):
    """[how a system tool ended, how much it said] when this program started it."""
    said = "said-%%d.txt" %% len(os.listdir("."))
    status = os.waitpid(os.posix_spawn(words[0], words, {}, file_actions=[(os.POSIX_SPAWN_OPEN, 1, said, os.O_WRONLY | os.O_CREAT, 0o600)]), 0)[1]
    return [os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1, os.path.getsize(said)]
def up():
    """The network interfaces of this program's own network that are up, asked of the kernel."""
    import fcntl, struct
    asking = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    return sorted(name for _, name in socket.if_nameindex()
                  if struct.unpack("16sH", fcntl.ioctl(asking, 0x8913, struct.pack("16sH", name.encode(), 0))[:18])[1] & 1)
print(json.dumps({
    "here": tried(lambda: open("written-here.txt", "w").write("x")),
    "out": tried(lambda: open(%(outside)r + "/written-by-the-program.txt", "w").write("x")),
    "read": tried(lambda: open(%(outside)r + "/note.txt").read()),
    "home": seen(%(home)r),
    "net": tried(lambda: socket.create_connection(("127.0.0.1", %(port)d), 3).close()),
    "nets": up() if sys.platform == "linux" else None,
    "nolimit": tried(unlimited),
    "off": sum(getattr(os, name) is None for name in ("remove", "unlink", "rename", "kill", "system", "fork", "getcwd", "chdir")),
    "spawn": tried(lambda: os.waitpid(os.posix_spawn("/usr/bin/true", ["true"], {}), 0)),
    "env": sorted(set(os.environ) - set(%(environment)r)), "uid": os.getuid(),
    "svc": [asked(*words) for words in %(services)r]}, separators=(",", ":")))
'''
# What the lane gives the harness, and what the system and the benchmark's guard add themselves.
ENVIRONMENT = sorted({*lane.harness_env(Path("/h"), Path("/s")), "TMPDIR", "PATH", "LANG", "LC_ALL", "LC_CTYPE", "OMP_NUM_THREADS", "MODELSCOPE_LOG_LEVEL", "__CF_USER_TEXT_ENCODING",
                      "HOSTNAME", "GPG_KEY", "PYTHON_VERSION", "PYTHON_SHA256", "PIP_DISABLE_PIP_VERSION_CHECK", "PIP_NO_CACHE_DIR",  # the container's own
                      "INFERGRADE_CONFINE"})  # set by Linux's built-in sandbox


def found_by_the_probe(out, label="stand-in"):
    """What the probe printed, from the harness's own note on its wrong answer."""
    return json.loads(printed(out, "400 number", label))


def printed(out, words, label="stand-in"):
    """What the program for the question with these words printed, from the harness's own note on its wrong answer.

    On the open machine one log holds every problem. In a sandbox each problem has a log of its own.
    """
    rows = [json.loads(line) for path in sorted((out / "private/harness").rglob("reviews/%s/live_code_bench_v6.jsonl" % label)) for line in path.read_text().splitlines()]
    (row,) = [row for row in rows if any(message["role"] == "user" and words in str(message["content"]) for message in row["messages"])]
    return json.loads(row["sample_score"]["score"]["metadata"]["final_metadata"][0][0])["output"]


def calm(test):
    """These tests are about what is asked and graded. A machine that is short of memory for a moment must not stop them."""
    sample = lane.machine_sample
    patcher = mock.patch.object(lane, "machine_sample", side_effect=lambda: {**sample(), "pressure_level": 1})
    patcher.start()
    test.addCleanup(patcher.stop)


def services(domain, app=True):
    """What a program can ask of macOS: write and read preferences, question launchd, list keychains, open an application. Throwaway names only."""
    return [["/usr/bin/defaults", "write", domain, "key", "value"], ["/usr/bin/defaults", "read", "com.apple.finder"], ["/bin/launchctl", "print", "gui/%d" % os.getuid()],
            ["/usr/bin/security", "list-keychains"], *([["/usr/bin/open", "-g", "-j", "-a", "Calculator"]] if app else [])]


def replies(port, outside, asks=()):
    """[words of one question, the reply, how it ends]. Every other question gets an empty reply."""
    return [
        # Right, and the thinking before it holds another program: only the answer may be graded.
        ["cargo deck", fenced("class Solution:\n    def maxContainers(self, n: int, w: int, maxWeight: int) -> int:\n        return min(n * n, maxWeight // w)"),
         {"reasoning": "First idea:\n" + fenced("class Solution:\n    def maxContainers(self, n, w, maxWeight):\n        return -1")}],
        # With blank lines around it, as a reply after thinking often has. A regrade must see exactly this text.
        ["four types of oysters", "\n\nHere it is.\n" + fenced("a, b = input().split()\nprint({('sick', 'sick'): 1, ('sick', 'fine'): 2, ('fine', 'sick'): 3, ('fine', 'fine'): 4}[(a, b)])") + "\n\n"],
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
        ["400 number", fenced(PROBE % {"port": port, "outside": str(outside), "home": str(Path.home()), "environment": ENVIRONMENT, "services": list(asks)})]]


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
        calm(self)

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
        self.assertEqual((report["grade_integrity"]["other_grades_protected"], report["grade_integrity"]["open_points"]), (False, [lcb.OWN_GRADE, lcb.OTHER_GRADES["runs_on_this_machine"], lcb.UNCHECKED]))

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

        with self.assertRaisesRegex(lane.HarnessError, "Say so yourself with --model-code-on-this-machine"):
            lane.rescore(out, self.cache)  # the folder's word is not enough to run its programs here
        regraded = lane.rescore(out, self.cache, model_code_on_this_machine=True)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["metrics"]["acc"], regraded["model_code"], regraded["model_server_used"]),
                         (True, {"run": 5, "harness_regrade_mismatches": []}, "runs_on_this_machine", False))
        self.assertEqual(public_harness_compare.load(out), report)  # a comparison takes it as it is

        # What the benchmark's own guard stopped, and what it did not. docs/livecodebench.md says the same.
        found = found_by_the_probe(out)
        self.assertEqual(found, {"here": "ok", "out": "ok", "read": "ok", "home": "ok", "net": "ok", "nets": found["nets"], "nolimit": "ok", "off": 8, "spawn": "ok", "env": [], "uid": os.getuid(),
                                 "svc": []})  # the system's services are not asked on the open machine: they would answer
        self.assertTrue((out / "private/model_code/written-here.txt").is_file() and (self.outside / "written-by-the-program.txt").is_file())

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
