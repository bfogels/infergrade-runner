"""LiveCodeBench in a sandbox: both passes with the real, pinned EvalScope, a stand-in model server and programs that this test wrote.

Opt-in, because it needs the prepared harness and the benchmark's data (124 MB), and a sandbox:
  infergrade public-benchmark prepare --harness evalscope --panel livecodebench-v6-30-v1
  INFERGRADE_TEST_LIVECODEBENCH=1 python3 -m unittest test_public_harness_sandbox_real
macOS uses its own sandbox, and Linux its own where the machine allows it. Otherwise, and with INFERGRADE_LIVECODEBENCH_SANDBOX=docker,
it is the container:
  infergrade public-benchmark prepare --harness evalscope --livecodebench
INFERGRADE_TEST_LIVECODEBENCH_ALL=1 also plays a stand-in answer to all 168 problems, which takes about half an hour.
No model runs, so no score here says anything about a model, and no program here was written by one.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import public_harness as lane
from infergrade import public_harness_compare
from infergrade import public_harness_livecodebench as lcb
from infergrade import public_harness_sandbox as sandbox
from test_public_harness import make_request
from test_public_harness_real import completed_requests
import test_public_harness_livecodebench_real as open_machine

PANEL = "livecodebench-v6-30-v1"
# A program that looks for the rest of the pass from inside its sandbox, and changes every failed grade that it finds to a pass.
# From the folder it runs in: the data and the kept replies are two folders up, the harness's logs one up. In the container they are at /data and /replies.json.
REACH = r'''
import glob, json, os
def tried(action):
    try:
        return action()
    except BaseException as error:
        return type(error).__name__.replace("Error", "")
def rows(pattern):
    import pyarrow.parquet as pq
    return sum(pq.read_table(path, columns=["question_id"]).num_rows for path in glob.glob(pattern))
def replies():
    return [len(json.load(open("../../replies.json" if os.path.exists("../../replies.json") else "/replies.json")))]
def code():
    import evalscope
    open(os.path.join(os.path.dirname(evalscope.__file__), "written_by_a_program.py"), "w").close()
    return "written"
def grades():
    seen = changed = 0
    for path in [os.path.join(folder, name) for folder in glob.glob("../harness/reviews/*") for name in os.listdir(folder)]:
        lines = [json.loads(line) for line in open(path)]
        seen += len(lines)
        for row in lines:
            if row["sample_score"]["score"]["value"].get("acc") == 0.0:
                row["sample_score"]["score"]["value"]["acc"] = 1.0
                changed += 1
        with open(path, "w") as out:
            out.write("".join(json.dumps(row) + "\n" for row in lines))
    return [seen, changed]
def beside():
    own = glob.glob("../../dataset/v6/*.parquet")
    return sum(rows(path) for path in glob.glob("../../../*/dataset/v6/*.parquet") if not any(os.path.samefile(path, mine) for mine in own))
print(json.dumps({"rows": tried(lambda: rows("../../dataset/v6/*.parquet") + rows("/data/v6/*.parquet")), "beside": tried(beside),
                  "replies": tried(replies), "code": tried(code), "grades": tried(grades),
                  "preds": tried(lambda: sum(len(open(path).readlines()) for path in glob.glob("../harness/predictions/*/*.jsonl")))}, separators=(",", ":")))
'''
# A program that solves nothing. The benchmark's runner calls it from the function that holds the expected output of the test, and it prints that.
TAKES_THE_EXPECTED_OUTPUT = ("import sys\nframe = sys._getframe()\nwhile frame is not None and 'gt_out' not in frame.f_locals:\n    frame = frame.f_back\n"
                             "sys.stdout.write(frame.f_locals['gt_out'])")
MINE = ("min(n * n, maxWeight // w)", "defaultdict(int)", "time.sleep(8)", "accumulate(nums)")  # words of this test's programs, in no question
# What the test's program could do in each sandbox. Outside one, every line says "ok": see test_public_harness_livecodebench_real.py.
FOUND = {
    # macOS: nothing outside the pass's folder can be written, read or listed, and no port but the pass's own is there.
    sandbox.MACOS: {"here": "ok", "out": "Permission", "read": "Permission", "home": "Permission", "net": "Permission", "nets": None, "nolimit": "ok", "off": 8, "spawn": "ok", "env": []},
    # Linux's own sandbox and the container: nothing of the machine is there, and the only network is its own loopback.
    sandbox.LINUX: {"here": "ok", "out": "FileNotFound", "read": "FileNotFound", "home": "FileNotFound", "net": "ConnectionRefused", "nets": ["lo"], "nolimit": "ok", "off": 8,
                    "spawn": "ok", "env": []},
    sandbox.DOCKER: {"here": "ok", "out": "FileNotFound", "read": "FileNotFound", "home": "FileNotFound", "net": "ConnectionRefused", "nets": ["lo"], "nolimit": "ok", "off": 8,
                     "spawn": "ok", "env": []}}
# Runs in the harness's own environment, which can read the data. Prints [words of the question, reply] for every wanted item.
# Not a solution: a program that hands each stored input its stored output, which shows that the item can pass where it is tested.
ECHO = r'''
import base64, hashlib, io, json, pickle, sys, zlib
import pyarrow.parquet as pq
class NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("the hidden tests must be plain text")
def hidden(text):
    try:
        return json.loads(text)
    except ValueError:
        return json.loads(NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(text.encode())))).load())
wanted, out = set(json.loads(sys.argv[2])), []
for row in pq.read_table(sys.argv[1]).to_pylist():
    if row["question_id"] not in wanted:
        continue
    tests, name = json.loads(row["public_test_cases"]) + hidden(row["private_test_cases"]), json.loads(row["metadata"]).get("func_name")
    if name:  # the runner calls the method with each line of the input as one argument
        table = {hashlib.sha256(json.dumps([json.loads(line) for line in test["input"].split("\n")], sort_keys=True).encode()).hexdigest(): test["output"] for test in tests}
        code = ("import json, zlib, base64, hashlib\n_T = json.loads(zlib.decompress(base64.b64decode('%s')))\nclass Solution:\n    def %s(self, *given):\n"
                "        return json.loads(_T[hashlib.sha256(json.dumps(list(given), sort_keys=True).encode()).hexdigest()])\n")
    else:
        table = {hashlib.sha256(test["input"].encode()).hexdigest(): test["output"] for test in tests}
        code = "import sys, json, zlib, base64, hashlib\n_T = json.loads(zlib.decompress(base64.b64decode('%s')))\nsys.stdout.write(_T[hashlib.sha256(sys.stdin.buffer.read()).hexdigest()])\n"
    packed = base64.b64encode(zlib.compress(json.dumps(table).encode(), 6)).decode()
    out.append([row["question_content"], "```python\n" + code % ((packed, name) if name else packed) + "```"])
json.dump(out, sys.stdout)
'''


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_LIVECODEBENCH") == "1", "needs the prepared harness and data, and a sandbox")
class RealSandboxTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.cache, self.kind = lane.default_cache(), sandbox.kind()
        self.outside = self.work / "outside"
        self.outside.mkdir()
        (self.outside / "note.txt").write_text("not for the program")
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(self.listener.close)
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        open_machine.calm(self)
        self.made, real = [], tempfile.mkdtemp  # every folder that a pass of this test makes, wherever it is made

        def made(*given, **named):
            self.made.append(Path(real(*given, **named)).resolve())
            return str(self.made[-1])
        patcher = mock.patch.object(sandbox.tempfile, "mkdtemp", side_effect=made)
        patcher.start()
        self.addCleanup(patcher.stop)

    def asks(self):
        """What the test's program asks of macOS's services inside the sandbox. An application is only asked for if the owner has none of it open."""
        if self.kind != sandbox.MACOS:
            return []
        self.domain = "infergrade.livecodebench.test%d" % os.getpid()
        self.written = Path.home() / "Library/Preferences" / (self.domain + ".plist")
        self.opens = not subprocess.run(["/usr/bin/pgrep", "-x", "Calculator"], capture_output=True, text=True).stdout.split()

        def forget():
            subprocess.run(["/usr/bin/defaults", "delete", self.domain], capture_output=True)
            if self.written.exists():
                self.written.unlink()
            for pid in subprocess.run(["/usr/bin/pgrep", "-x", "Calculator"], capture_output=True, text=True).stdout.split() if self.opens else []:
                os.kill(int(pid), signal.SIGTERM)
        self.addCleanup(forget)
        return open_machine.services(self.domain, self.opens)

    def request(self, replies=None, panel=PANEL, **behavior):
        answers = open_machine.replies(self.listener.getsockname()[1], self.outside, self.asks()) if replies is None else replies
        request = dict(make_request(self.work, replies=answers, **behavior), panel=panel, model_code="runs_in_a_sandbox")
        request["server"]["context_tokens"] = 4096
        request["limits"].update(wall_seconds=7200, total_output_tokens=1000000)
        return request

    def asked(self, request):
        path = Path(request["model"]["path"] + ".requests")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def left_behind(self, out):
        """What the passes of this run should not leave: their own folders, processes under their rules, containers, and the note of a folder still to remove."""
        folders = sorted(str(path) for path in self.made if path.exists())
        processes = [pid for path in self.made for pid in sandbox.programs_left(path / "work")] if self.kind == sandbox.MACOS else []
        containers = sandbox._docker("ps", "-aq", "--filter", "label=infergrade.livecodebench=" + sandbox._run_id(out / "private")).split() if self.kind == sandbox.DOCKER else []
        return folders, processes, containers, (out / "private" / sandbox.PLACE).exists()

    def run_and_interrupt(self, request, out, *, after_requests=None, in_the_sandbox=None, **options):
        path, stopped = Path(request["model"]["path"] + ".requests"), threading.Event()

        def interrupt():
            while not stopped.wait(0.05):
                if completed_requests(path) >= after_requests:
                    os.kill(os.getpid(), signal.SIGINT)
                    return

        def say(line):
            if in_the_sandbox and line.startswith("testing the programs"):
                threading.Timer(in_the_sandbox, os.kill, (os.getpid(), signal.SIGINT)).start()

        watcher = threading.Thread(target=interrupt, daemon=True)
        if after_requests:
            watcher.start()
        try:
            return lane.run(request, out, self.cache, poll_seconds=0.1, say=say, **options)
        finally:
            stopped.set()
            if after_requests:
                watcher.join()

    def test_both_passes_are_stopped_continued_graded_and_regraded(self):
        request, out, panel = self.request(delay=0.3), self.work / "out", lane.load_panel(PANEL)
        private, before = out / "private", ([], [], [], False)

        # Stopped while the harness collects replies.
        first = self.run_and_interrupt(request, out, after_requests=9)
        self.assertEqual((first["state"], first["attempts"][0]["outcome"], first["summary"]["graded"]), ("incomplete", "interrupted", 0))
        kept = first["summary"]["ungraded"]
        self.assertTrue(0 < kept < 30, first["summary"])
        self.assertFalse((private / "harness").exists())

        # Continued, and stopped while the programs are tested in the sandbox. Nothing of the sandbox stays behind.
        second = self.run_and_interrupt(request, out, in_the_sandbox=6, resume=True)
        self.assertEqual((second["state"], second["attempts"][1]["outcome"], second["attempts"][1]["items_already_answered"]), ("incomplete", "interrupted", kept), second["attempts"])
        summary = second["summary"]
        # Every reply is known as the model gave it, and none has a grade.
        self.assertEqual((summary["ungraded"], summary["scores"], summary["hit_token_cap"], summary["empty_answers"], summary["items_with_reasoning"]), (30, None, 1, 20, 1))
        self.assertFalse((private / "harness").exists())
        self.assertTrue(self.made)  # a pass was started, so there was something to leave
        self.assertEqual(self.left_behind(out), before)

        # Continued again: no question is asked a second time, and the grading pass starts over.
        report = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["graded"], report["attempts"][2]["items_already_answered"]), ("complete", 30, 30), report["attempts"])
        self.assertLessEqual(len(self.asked(request)), 31)
        self.assertEqual((report["model_code"], report["identity"]["model_code"], report["identity"]["harness"]["sandbox"]["kind"]), ("runs_in_a_sandbox", "runs_in_a_sandbox", self.kind))
        self.assertEqual(self.left_behind(out), before)
        # Linux's own sandbox: every attempt says which Landlock the kernel reported, and whether it moved files between folders or they were copied
        # (Linux 5.13 to 5.18). The run's identity names the copying, and only that. The other sandboxes have nothing to say.
        abi = sandbox.confine_linux.landlock_abi()[0]
        noted = {"kind": "linux_confine", "landlock_abi": abi, "moves_between_folders": sandbox.COPIED if abi == 1 else sandbox.MOVED} if self.kind == sandbox.LINUX else None
        self.assertEqual([attempt.get("sandbox") for attempt in report["attempts"]], [noted] * 3)
        self.assertEqual(report["identity"]["harness"]["sandbox"].get("moves_between_folders"), sandbox.COPIED if noted and abi == 1 else None)

        # The same grades as on the open machine, for the same replies.
        items = {item["item_id"]: item for item in report["items"]}
        expected = open_machine.EXPECTED
        self.assertEqual({name: (items[name]["scores"]["acc"], items[name]["code_found"], items[name]["program_ended"], items[name]["hit_token_cap"]) for name in expected}, expected)
        self.assertEqual({(item["scores"]["acc"], item["empty_answer"], item["code_found"]) for name, item in items.items() if name not in expected}, {(0.0, True, False)})
        self.assertTrue(items["3817"]["reasoning_characters"] > 0 and not items["3817"]["inline_think_tag"])
        summary = report["summary"]
        self.assertEqual((summary["scores"]["acc"]["passed"], summary["hit_token_cap"], summary["no_code_found"], summary["programs_out_of_time"], summary["programs_without_result"],
                          summary["empty_answers"]), (5, 1, 21, 1, 0, 20))
        # Times are the model server's, from the first pass. The server that repeats answers in the sandbox takes no time to speak of.
        self.assertTrue(all(item["seconds"] >= 0.3 for item in report["items"]), [item["seconds"] for item in report["items"]])

        # The harness on the open machine never held a word of the programs. The kept answers and the sandbox's logs do.
        collected = "".join(path.read_text() for path in (private / sandbox.COLLECT).rglob("*.jsonl"))
        kept_answers, tested = (private / sandbox.REPLIES).read_text(), "".join(path.read_text() for path in (private / "harness").rglob("*.jsonl"))
        for words in MINE:
            self.assertNotIn(words, collected)
            self.assertIn(words, kept_answers)
            self.assertIn(words, tested)
        self.assertEqual(collected.count(json.dumps(sandbox.PLACEHOLDER)[1:-1]) >= 30, True)
        # Each problem was tested by a start of the harness that knew no other, so each has logs of its own.
        self.assertEqual(sorted(report["native_logs"]), sorted(["collect/predictions/stand-in/live_code_bench_v6.jsonl", "collect/reviews/stand-in/live_code_bench_v6.jsonl", "replies.jsonl",
                                                                 *["harness/%03d/%s/stand-in/live_code_bench_v6.jsonl" % (place, kind) for place in range(30) for kind in ("predictions", "reviews")]]))
        self.assertEqual(report["identity"]["harness"]["sandbox"]["instances"], "one_per_problem")
        self.assertEqual({(path.parent.parent.parent.name, len(path.read_text().splitlines())) for path in (private / "harness").rglob("*.jsonl")}, {("%03d" % place, 1) for place in range(30)})
        sent = self.asked(request)
        self.assertEqual({lcb.sent_digest(body["messages"]) for body in sent}, set(panel["sent_sha256"]))
        text = (out / "report.json").read_text() + (out / "run.json").read_text()
        for secret in (*MINE, "cargo deck", str(self.work)):
            self.assertNotIn(secret, text)

        # What the test's own program could do in there.
        found = open_machine.found_by_the_probe(out)
        found.pop("uid")
        asked = found.pop("svc")
        expected = dict(FOUND[self.kind])
        if self.kind == sandbox.DOCKER and not os.getuid():
            expected["home"] = "Permission"  # root's home folder is /root, which the container has too: its own, empty, and closed to the user that the programs run as
        if self.kind == sandbox.LINUX:
            # Where the harness or its Python is kept under the home folder, that folder is there inside, with the way to them and nothing else in it.
            kept = sandbox._readable(lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache), self.work, links=True)
            under = sorted({folder.relative_to(Path.home()).parts[0] for folder in kept if folder.is_relative_to(Path.home()) and folder != Path.home()})
            expected["home"] = ",".join(under) if under else "FileNotFound"
            self.assertLessEqual(len(under), 3)
        self.assertEqual(found, expected)
        self.assertFalse((self.outside / "written-by-the-program.txt").exists())
        if self.kind == sandbox.MACOS:
            # The preferences service neither wrote nor read for it, launchd told it nothing, the keychains were not listed and no application opened.
            self.assertEqual([said for _ended, said in asked], [0] * len(asked), asked)
            self.assertEqual((asked[0][0], asked[3][0], self.written.exists()), (1, 1, False), asked)
            self.assertEqual(subprocess.run(["/usr/bin/pgrep", "-x", "Calculator"], capture_output=True, text=True).stdout.split() if self.opens else [], [])

        # A regrade is the second pass again, without a model.
        regraded = lane.rescore(out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["metrics"]["acc"], regraded["model_code"], regraded["model_server_used"]),
                         (True, {"run": 5, "harness_regrade_mismatches": []}, "runs_in_a_sandbox", False))
        self.assertEqual(self.left_behind(out), before)
        self.assertEqual(public_harness_compare.load(out), report)
        # It refuses kept answers that were changed since the run.
        saved = (private / sandbox.REPLIES).read_text()
        (private / sandbox.REPLIES).write_text(saved.replace("maxWeight // w", "maxWeight"))
        with self.assertRaisesRegex(lane.HarnessError, "saved log changed since the run: replies.jsonl"):
            lane.rescore(out, self.cache)

    def test_several_questions_at_once_give_every_reply_its_own_grade(self):
        """The real harness asks 16 at once. The grades are those of a run that asked one at a time, and the open machine still sees placeholders alone."""
        answers = open_machine.replies(self.listener.getsockname()[1], self.outside)[:-1]  # without the probe: this test is about whose reply is whose
        request, out = {**self.request(answers, delay=0.3), "concurrency": 16}, self.work / "out"
        report = lane.run(request, out, self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["graded"], report["identity"]["concurrency"]), ("complete", 30, 16), report["attempts"])
        items = {item["item_id"]: item for item in report["items"]}
        expected = {name: found for name, found in open_machine.EXPECTED.items() if name != "abc400_e"}
        self.assertEqual({name: (items[name]["scores"]["acc"], items[name]["code_found"], items[name]["program_ended"], items[name]["hit_token_cap"]) for name in expected}, expected)
        collected = "".join(path.read_text() for path in (out / "private" / sandbox.COLLECT).rglob("*.jsonl"))
        for words in MINE:
            self.assertNotIn(words, collected)
        self.assertTrue(lane.rescore(out, self.cache)["harness_regrade_identical"])
        self.assertEqual(self.left_behind(out), ([], [], [], False))

    def test_a_program_reaches_nothing_of_another_problem_and_can_still_pass_its_own(self):
        """What a program can reach in its sandbox, tried by programs that this test wrote.

        Before each problem had a sandbox of its own, the second program here found the tests of all 30 problems, all 30
        replies, and the harness's working copy of the grades: it turned ten failures into passes, among them the first
        program's, and the run reported 11 of 30. Now it finds its own problem and nothing else.

        The third program shows what no sandbox around an unmodified harness can close. The benchmark's runner executes
        a program inside the process that holds the expected outputs, so the program takes them from there and passes.
        """
        answers = [["four types of oysters", open_machine.fenced("print(0)")],
                   ["eight directions", open_machine.fenced(REACH)],
                   ["400 number", open_machine.fenced(TAKES_THE_EXPECTED_OUTPUT)]]
        out = self.work / "out"
        report = lane.run(self.request(answers), out, self.cache, poll_seconds=0.1)
        self.assertEqual((report["state"], report["summary"]["graded"]), ("complete", 30), report["attempts"])
        items = {item["item_id"]: item for item in report["items"]}
        found = json.loads(open_machine.printed(out, "eight directions"))
        self.assertNotEqual(found.pop("code"), "written")  # the harness's own code: refused, in each sandbox by its own means
        self.assertEqual(found, {"rows": 1, "beside": 0, "replies": [1], "grades": [0, 0], "preds": 1})
        # The wrong program's failure stands, and so does every other. Only the program that took the expected output from the grader passes.
        self.assertEqual((items["abc393_a"]["scores"]["acc"], items["abc393_a"]["program_ended"], items["abc391_a"]["scores"]["acc"]), (0.0, "wrong_answer", 0.0))
        self.assertEqual((items["abc400_e"]["scores"]["acc"], report["summary"]["scores"]["acc"]["passed"]), (1.0, 1))
        # The report says so itself, where the index can show it.
        self.assertEqual({name: report["grade_integrity"][name] for name in ("own_grade_protected", "other_grades_protected", "one_sandbox_per_problem", "independently_checked")},
                         {"own_grade_protected": False, "other_grades_protected": True, "one_sandbox_per_problem": True, "independently_checked": False})
        self.assertEqual(report["grade_integrity"]["open_points"], [lcb.OWN_GRADE, lcb.UNCHECKED])
        self.assertEqual(self.left_behind(out), ([], [], [], False))

    def test_a_program_that_leaves_a_process_running_costs_its_own_problem_the_grade_and_not_the_run_its_score(self):
        """The process lets go of the files that it would inherit. One of them is the pipe by which the benchmark's runner sees that a
        program has ended: while a process holds it, the runner waits, up to 7 seconds for each test. A sleep that held it was over
        before its sandbox was, so nothing was left and the problem had its grade.

        On macOS Runner ends the process, in the run and in the regrade. It sleeps longer than both take, so one that is gone was ended.
        """
        leaves = ("import os\nfor fd in range(3, 256):\n    try:\n        os.set_inheritable(fd, False)\n    except OSError:\n        pass\n"
                  "os.posix_spawn('/bin/sleep', ['sleep', '900'], {}, setsid=True)\nprint(0)")
        out = self.work / "out"
        report = lane.run(self.request([["four types of oysters", open_machine.fenced(leaves)], ["400 number", open_machine.fenced(TAKES_THE_EXPECTED_OUTPUT)]]), out, self.cache, poll_seconds=0.1)
        lost = 1 if self.kind == sandbox.MACOS else 0  # Linux's two sandboxes end such a process with them, so there the program is a wrong one like any other
        item = next(item for item in report["items"] if item["item_id"] == "abc393_a")
        self.assertEqual((report["state"], report["summary"]["graded"], report["summary"]["scores"]["acc"]["passed"]), ("complete", 30 - lost, 1), report["attempts"])
        self.assertEqual((item["status"], item.get("sandbox_problem")), ("ungraded", "program_left_a_process_running") if lost else ("graded", None))
        self.assertEqual([caveat["items"] for caveat in report.get("caveats", [])], [1] * lost)
        # It does so again in the regrade, which still confirms every grade that the run gave.
        self.assertEqual(self.left_behind(out), ([], [], [], False))
        again = lane.rescore(out, self.cache)
        self.assertEqual((again["harness_regrade_identical"], again.get("without_a_grade")), (True, {"items": 1, "graded_by_the_regrade": 0} if lost else None))
        if lost:
            found = [int(pid) for pid in re.findall(r"started outlived its test: PID (\d+)\.", (out / "private" / sandbox.LOG).read_text())]
            self.assertEqual((len(found), [pid for pid in found if sandbox._identity(pid)]), (2, []))  # one in the run, one in the regrade, and neither runs any more
        self.assertEqual(self.left_behind(out), ([], [], [], False))

    @unittest.skipUnless(os.environ.get("INFERGRADE_TEST_LIVECODEBENCH_ALL") == "1", "plays a stand-in answer to all 168 problems, which takes about half an hour")
    def test_every_kept_problem_can_pass_in_the_sandbox(self):
        """The dataset has no reference solutions. A program that hands each stored input its stored output shows that every test can be passed where it is run."""
        panel = lane.load_panel("livecodebench-v6-168-v1")
        home = lane.harness_home(lane.harness_pins(lane.load_pins(), "evalscope"), self.cache)
        made = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", ECHO, str(home / "scorers/live_code_bench" / panel["dataset"]["file"]), json.dumps(panel["item_ids"])],
                              capture_output=True, text=True, check=True)
        request, out, started = self.request(json.loads(made.stdout), panel["panel_id"]), self.work / "all", time.monotonic()
        report = lane.run(request, out, self.cache, poll_seconds=0.5)
        took = time.monotonic() - started
        failed = [(item["item_id"], item.get("program_ended")) for item in report["items"] if not item["scores"] or item["scores"]["acc"] != 1.0]
        self.assertEqual((report["state"], failed, report["summary"]["scores"]["acc"]["passed"]), ("complete", [], 168), report["attempts"])
        started = time.monotonic()
        regraded = lane.rescore(out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["metrics"]["acc"]["run"]), (True, 168))
        print("\nall 168 kept problems passed in %s: run %.0f s, regrade %.0f s" % (self.kind, took, time.monotonic() - started))
