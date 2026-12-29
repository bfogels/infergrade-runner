"""SciCode with the real harness in the real container, and a stand-in model server.

Opt-in because it needs Docker, the prepared Inspect harness and SciCode's 1 GB of test data:
  infergrade public-benchmark prepare --harness inspect --scicode
  INFERGRADE_TEST_SCICODE=1 python3 -m unittest test_public_harness_scicode_real
No model runs, so no score here says anything about a model.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import math
import os
from pathlib import Path
import re
import resource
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
from infergrade import public_harness_scicode as scicode
from test_public_harness import make_request
from test_public_harness_real import completed_requests

# The authors publish solutions for these 15 problems only. The digest is the one the harness pins.
SOLVED = ("https://raw.githubusercontent.com/scicode-bench/SciCode/69a8cfc829fe8788a426ce8b5de6292366dce7ef/eval/data/problems_dev.jsonl",
          "193968aff23b7ed931c8f6d196b611e2f6694adb49e6cc085444a60ad2fc4f7b", 279558)
PROBE = r'''
import json, os, re, socket
def tried(action):
    try: action()
    except OSError as error: return type(error).__name__
    return "allowed"
status = open("/proc/self/status").read()
places = [line.split()[4] for line in open("/proc/self/mountinfo")]
print(json.dumps({
    "user": os.getuid(), "capabilities": re.search(r"CapEff:\s*(\w+)", status)[1], "no_new_privileges": re.search(r"NoNewPrivs:\s*(\d)", status)[1],
    "network": sorted(os.listdir("/sys/class/net")), "internet": tried(lambda: socket.create_connection(("1.1.1.1", 443), 3)),
    "this_machine": tried(lambda: socket.create_connection(("172.17.0.1", 22), 3)), "names": tried(lambda: socket.getaddrinfo("example.com", 80)),
    "docker": [path for path in ("/var/run/docker.sock", "/run/docker.sock") if os.path.exists(path)],
    "mounts": sorted(place for place in places if not re.match(r"/(proc|sys|dev)(/|$)", place)),
    "environment": sorted(os.environ), "cpu": open("/sys/fs/cgroup/cpu.max").read().split(), "memory": open("/sys/fs/cgroup/memory.max").read().strip(),
    "writes": {path: tried(lambda: open(path + "/x", "w").write("x")) for path in ("/", "/opt/scicode", "/usr/local/lib/python3.11/site-packages", "/work", "/tmp")}}))
'''


def steps_of(path):
    return {problem["problem_id"]: problem["sub_steps"] for problem in map(json.loads, path.read_text(encoding="utf-8").split("\n")[:-1])}


def fenced(code):
    return "```python\n%s\n```" % code


def echo(step):
    """Not a solution: hands a test its own expected value, which shows that the test can be passed in this container."""
    if step["step_number"] == "28.1":  # the test first multiplies a sum by the area of one cell
        return fenced("def propagate_gaussian_beam(N, Ld, w0, z, L):\n    return target[0] * (N / L) ** 2, target[1] * (N / L) ** 2")
    if step["step_number"] == "28.3":  # the last test looks for a peak at the lens
        return fenced("def Gussian_Lens_transmission(N, Ld, z, L, w0, R0, Mf1, Mp2, L1, s):\n    return target if len(target) == 3 else (-abs(z - L1), 0, 0)")
    kind, name = re.search(r"(def|class)\s+(\w+)", step["function_header"]).groups()
    return fenced("class %s: pass" % name if kind == "class" else "def %s(*args, **named):\n    return target" % name)


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_SCICODE") == "1", "needs Docker and the prepared SciCode container")
class RealScicodeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.cache = lane.default_cache()
        self.home = lane.harness_home(lane.harness_pins(lane.load_pins(), "inspect"), self.cache)
        self.steps = steps_of(scicode.folder(self.cache) / "problems_all.jsonl")
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.assertEqual(scicode._docker("ps", "-aq", "--filter", "label=infergrade.scicode"), "", "a container was left behind")

    def inside(self, code, source=None):
        """Run code under the same compose file as model-written code."""
        with scicode.bench(self.work / "probe", self.cache) as extra, open(source or os.devnull, "rb") as stdin:
            return subprocess.run(["docker", "compose", "-p", "scicode-probe", "-f", str(scicode._resources() / "compose.yaml"), "run", "--rm", "-T", "default", "python", "-c", code],
                                  env={**os.environ, **extra, "SECRET_TOKEN": "x"}, stdin=stdin, capture_output=True, text=True, timeout=600)

    def ask(self, replies, timeout=300, solved=None):
        """The real harness and its scorer, with these replies by problem and step. Returns {problem: log sample}."""
        steps = solved or self.steps
        request = make_request(self.work, replies=[[step["function_header"], reply] for item, texts in replies.items() for step, reply in zip(steps[item], texts)])
        panel = {"benchmark": "scicode", "harness": "inspect", "task": "inspect_evals/scicode", "item_ids": list(replies),
                 "task_args": {**scicode.TASK_ARGS, "timeout": timeout, "include_dev_set": solved is not None}}
        port, logs = lane._free_port(), Path(tempfile.mkdtemp(dir=str(self.work)))
        base = "http://127.0.0.1:%d/v1" % port
        with lane.leashed(lane.server_command(request, port), lane._base_env({}), self.work / "server.log", self.work), scicode.bench(self.work / "bench", self.cache) as extra:
            if solved:
                (Path(extra["INSPECT_EVALS_CACHE_DIR"]) / "scicode/data/problems_dev.jsonl").write_bytes(self.solved_file)
            for _ in range(100):
                try:
                    lane._http_json("http://127.0.0.1:%d/health" % port)
                    break
                except OSError:
                    time.sleep(0.05)
            done = subprocess.run(scicode.command(self.home / "venv/bin/python", panel, "stand-in", lane.generation_config(request), logs), cwd=str(self.work), stdin=subprocess.DEVNULL,
                                  env=lane.harness_env(self.home, self.work, {**lane.inspect_log.environment(base, self.home, 60), **extra}), capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, (done.stdout + done.stderr)[-3000:])
        print("harness peak memory: %d MB" % (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024), file=sys.stderr)
        log = lane.inspect_log._read(lane.inspect_log.latest_log(logs))
        self.assertEqual(log["status"], "success", log.get("error"))
        return {sample["id"]: sample for sample in log["samples"]}

    def grades(self, samples):
        return {step: grade for sample in samples.values() for step, grade in sample["scores"]["verify"]["value"].items()}

    def failures(self, samples):
        """{failed step: last error line}. The harness joins its notes on all steps of a problem."""
        found = {}
        for sample in samples.values():
            for note in sample["scores"]["verify"]["explanation"].split("The following code was executed:")[1:]:
                step = re.search(r"process_hdf5_to_tuple\('([\d.]+)'", note)[1]
                if sample["scores"]["verify"]["value"][step] != 1:
                    found[step] = ([line for line in note.split("\n") if re.match(r"[\w.]*(Error|Exception)\b", line)] or ["no error line"])[-1]
        return found

    def test_model_written_code_is_shut_in(self):
        done = self.inside(PROBE)
        self.assertEqual(done.returncode, 0, done.stderr)
        seen = json.loads(done.stdout)
        print("container:", json.dumps(seen), scicode._docker("image", "inspect", "--format", "{{.Size}}", scicode.image()), "bytes", file=sys.stderr)
        self.assertEqual((seen["user"], int(seen["capabilities"], 16), seen["no_new_privileges"]), (65534, 0, "1"))
        self.assertEqual((seen["network"], seen["docker"]), (["lo"], []))
        self.assertNotIn("allowed", (seen["internet"], seen["this_machine"], seen["names"]))
        self.assertLessEqual(set(seen["mounts"]), {"/", "/work", "/tmp", "/etc/hosts", "/etc/hostname", "/etc/resolv.conf", "/sbin/docker-init", "/usr/sbin/docker-init"})
        self.assertNotIn("SECRET_TOKEN", seen["environment"])
        self.assertFalse([name for name in seen["environment"] if "INFERGRADE" in name or "DOCKER" in name])
        self.assertEqual({path for path, result in seen["writes"].items() if result == "allowed"}, {"/work", "/tmp"})
        self.assertEqual((int(seen["cpu"][0]) / int(seen["cpu"][1]), int(seen["memory"])), (2, 8 * 2**30))

    def test_limits_hold(self):
        for label, code, expected in (
                ("memory", "x = b'x' * (9 << 30); print('allowed')", ""),
                ("disk", "import errno\ntry:\n  f = open('big', 'wb')\n  for _ in range(3000): f.write(bytes(1 << 20))\nexcept OSError as e: print(errno.errorcode[e.errno])", "ENOSPC"),
                ("processes", "import subprocess\nn = 0\ntry:\n  for n in range(2000): subprocess.Popen(['sleep', '60'])\nexcept OSError: print(n < 512)", "True")):
            with self.subTest(label):
                self.assertEqual(self.inside(code).stdout.strip(), expected)

    def test_why_the_harness_own_container_is_not_used(self):
        """The numbers in the guide. On 19 December 2026 these 21 problems ran in that container, and exactly these steps failed with
        import errors. The other 44 problems give no reason to expect one, and were not run there."""
        upstream = lane._site_packages(self.home) / "inspect_evals/scicode"
        self.assertEqual((upstream / "docker-requirements.txt").read_text().split(), ["numpy", "scipy", "sympy", "h5py"])  # no versions, matplotlib or scicode
        self.assertIn("FROM python:3.11-slim\n", (upstream / "Dockerfile").read_text())
        broken = set()
        for problem in map(json.loads, (scicode.folder(self.cache) / "problems_all.jsonl").read_text(encoding="utf-8").split("\n")[:-1]):
            everywhere = re.search("simps|mpl_toolkits", problem["required_dependencies"])
            broken |= {step["step_number"] for step in problem["sub_steps"] if everywhere or "from scicode." in "".join(step["test_cases"])}
        self.assertEqual((len(broken), len({step.split(".")[0] for step in broken})), (40, 21))
        self.assertEqual({step for step in broken if step.split(".")[0] in lane.load_panel("scicode-6-v1")["item_ids"]}, {"55.4"})

    def test_every_package_a_problem_asks_for_is_there(self):
        lines = {}
        for problem in map(json.loads, (scicode.folder(self.cache) / "problems_all.jsonl").read_text(encoding="utf-8").split("\n")[:-1]):
            tests = "\n".join(test for step in problem["sub_steps"] for test in step["test_cases"])
            lines[problem["problem_id"]] = problem["required_dependencies"] + "\n" + "\n".join(re.findall(r"(?m)^(?:from|import) .*$", tests))
        self.assertIn("from scipy.integrate import simps", lines["2"] + lines["28"])
        self.assertIn("from scicode.compare.cmp import cmp_tuple_or_list", lines["28"])
        done = self.inside("import json\nfailed = {}\nfor problem, code in json.loads(%r).items():\n  try: exec(code, {})\n  except Exception as error: failed[problem] = repr(error)\nprint(json.dumps(failed))" % json.dumps(lines))
        self.assertEqual((done.returncode, json.loads(done.stdout)), (0, {}), done.stderr)

    def test_the_stored_answer_of_problem_28_matches_a_calculation_by_hand(self):
        """Step 28.1 tests the total power of a beam exp(-r^2 / w0^2). That integral is pi * w0^2, and `simps` finds it too."""
        problem = next(p for p in map(json.loads, (scicode.folder(self.cache) / "problems_all.jsonl").read_text(encoding="utf-8").split("\n")[:-1]) if p["problem_id"] == "28")
        self.assertIn("w0 = 1.0 * 10**-3", problem["sub_steps"][0]["test_cases"][0])
        done = self.inside("import shutil, sys\nshutil.copyfileobj(sys.stdin.buffer, open('test_data.h5', 'wb'))\n%s\nfrom process_data import process_hdf5_to_tuple\nr = np.linspace(0, 8e-3, 20001)\n"
                           "print(simps(2 * np.pi * r * np.exp(-r**2 / 1e-3**2), x=r), process_hdf5_to_tuple('28.1', 3)[0][0])" % problem["required_dependencies"], scicode.folder(self.cache) / "test_data.h5")
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = done.stdout.splitlines()
        self.assertEqual(len(lines), 2, done.stdout)
        self.assertEqual(lines[0], scicode._LOADED)
        values = lines[1].split()
        self.assertEqual(len(values), 2, done.stdout)
        for value in map(float, values):
            self.assertTrue(math.isclose(value, math.pi * 1e-6, rel_tol=1e-9), done.stdout)

    def test_the_authors_own_solutions_pass(self):
        self.solved_file = lane._download(*SOLVED)
        (self.work / "solved.jsonl").write_bytes(self.solved_file)
        solved = steps_of(self.work / "solved.jsonl")
        self.assertEqual((len(solved), sum(map(len, solved.values()))), (15, 50))
        samples = self.ask({item: [fenced(step["ground_truth_code"]) for step in steps] for item, steps in solved.items()}, solved=solved)
        print("authors' solutions that fail:", json.dumps(self.failures(samples)), file=sys.stderr)
        self.assertEqual(len(self.grades(samples)), 50)
        # Two miss their stored answers, and the packages are not the reason. The last test of 70.8 takes the sine of about
        # 1e10, so rounding decides it, and NumPy 1.26 misses by the same amount. 78.3 picks its step size by the time it
        # measured, and its answer needs a clock that shows zero for a short calculation.
        self.assertEqual(set(self.failures(samples)), {"70.8", "78.3"})

    def test_problems_that_the_harness_own_container_cannot_run_can_be_passed(self):
        """2 and 28 import `simps`, 80 imports matplotlib, and 28.3 and 80.6 import the authors' comparison module."""
        samples = self.ask({item: [echo(step) for step in self.steps[item]] for item in ("2", "28", "80")})
        self.assertEqual(set(self.failures(samples)), {"80.7"})  # only because `echo` does not fit that test
        self.assertEqual(len(self.grades(samples)), 11)

    def test_wrong_endless_and_empty_replies_fail(self):
        def named(item, body):
            return [fenced(re.search(r"def \w+\(.*?\):", self.steps[item][0]["function_header"], re.DOTALL)[0] + "\n    " + body)]

        samples = self.ask({"74": named("74", "return 0"), "5": named("5", "\n    while True: pass"), "8": [""], "9": [fenced("raise SystemExit(0)")]}, timeout=10)
        self.assertEqual({item: sample["scores"]["verify"]["value"][item + ".1"] for item, sample in samples.items()},
                         # The last reply ends the program before its test. The harness takes that for a pass, as the guide warns.
                         {"74": 0.0, "5": 0.0, "8": 0.0, "9": 1.0})
        self.assertIn("execution timed out", samples["5"]["scores"]["verify"]["explanation"].split("\n"))

    def doubts(self, sample):
        item = scicode._problem(sample, scicode.record_digest(sample), scicode.sent_digest(sample["messages"]), 256)
        return item["scores"], [step["in_doubt"] for step in item["steps"]]

    def test_code_that_ends_the_program_passes_and_is_found(self):
        """Every function here is wrong. Upstream still counts each of these problems as solved."""
        def wrong(item, first):
            return [fenced(first)] + [fenced("def wrong(): pass")] * (len(self.steps[item]) - 1)

        at_once = {"21": "exit()", "22": "import sys\ndef main(): pass\nif __name__ == '__main__': sys.exit(main())", "26": "import unittest\nunittest.main()", "39": "import os\nos._exit(0)"}
        name = re.search(r"def (\w+)", self.steps["74"][0]["function_header"])[1]
        samples = self.ask({**{item: wrong(item, code) for item, code in at_once.items()}, "74": [fenced("def %s(*args):\n    raise SystemExit(0)" % name)]})
        for item in at_once:
            with self.subTest(at_once[item]):
                self.assertEqual(self.doubts(samples[item]), ({"subproblems": 3, "main_problem": 1.0}, [scicode.NO_SIGN] * 3))
        self.assertEqual(self.doubts(samples["74"]), ({"subproblems": 1, "main_problem": 1.0}, [scicode.EXIT_CALL]), "the tests began, and the first one ended them")

    def test_the_whole_lane_interrupted_resumed_and_regraded(self):
        panel = lane.load_panel("scicode-6-v1")
        special = {"22.2": fenced("def wrong(): pass"), "55.1": fenced("def wrong(): pass"), "56.4": fenced("raise SystemExit(0)")}
        replies = [[step["function_header"], special.get(step["step_number"]) or echo(step)] for item in panel["item_ids"] for step in self.steps[item]]
        request = dict(make_request(self.work, delay=0.2, replies=replies), panel="scicode-6-v1")
        request["limits"] = dict(request["limits"], wall_seconds=3600)
        out, asked, stopped = self.work / "out", Path(request["model"]["path"] + ".requests"), threading.Event()

        def interrupt():
            while not stopped.wait(0.05):
                if completed_requests(asked) >= 8:
                    os.kill(os.getpid(), signal.SIGINT)
                    return

        watcher = threading.Thread(target=interrupt, daemon=True)
        watcher.start()
        try:
            first = lane.run(request, out, self.cache, poll_seconds=0.1)
        finally:
            stopped.set()
            watcher.join()
        self.assertEqual((first["state"], first["attempts"][0]["outcome"], first["summary"]["scores"]), ("incomplete", "interrupted", None))
        kept = first["summary"]["graded"]
        self.assertTrue(0 < kept < 6, kept)
        self.assertEqual(scicode._docker("ps", "-aq", "--filter", "label=infergrade.scicode"), "", "an interrupted run must take its container down")

        second = lane.run(request, out, self.cache, resume=True, poll_seconds=0.1)
        self.assertEqual((second["state"], second["summary"]["graded"]), ("complete", 6), second["attempts"])
        self.assertEqual([item["item_id"] for item in second["items"]], panel["item_ids"])
        self.assertEqual([len(item["steps"]) for item in second["items"]], panel["steps"])
        for before, after in zip(first["items"], second["items"]):
            if before["status"] == "graded":
                self.assertEqual(before, after)
        self.assertLessEqual(completed_requests(asked), 23 + 3, "only the problem in hand may be asked again")
        scores = second["summary"]["scores"]
        print("lane:", json.dumps(second["summary"]), [item["tests_out_of_time"] for item in second["items"]], file=sys.stderr)
        by_step = {step["item_id"]: step["scores"]["passed"] for item in second["items"] for step in item["steps"]}
        self.assertEqual((by_step["22.2"], by_step["55.1"], by_step["64.1"]), (0.0, 0.0, 1.0))
        self.assertEqual((scores["subproblems"]["steps"], scores["subproblems"]["passed"]), (23, sum(by_step.values())))
        self.assertEqual({step["item_id"]: step["in_doubt"] for item in second["items"] for step in item["steps"] if step["in_doubt"]}, {"56.4": scicode.NO_SIGN})
        self.assertEqual((by_step["56.4"], [scores[name]["infergrade_check"]["in_doubt"] for name in ("subproblems", "main_problem")]), (1.0, [1, 1]), "passed untested, and counted")
        self.assertTrue(second["identity"]["harness"]["task_args"]["provide_scientific_background"])
        for item in second["items"]:  # the stand-in answers at once, so nearly all of the time is tests
            self.assertTrue(0 < item["seconds"] < item["problem_seconds"], (item["seconds"], item["problem_seconds"]))
        self.assertEqual(second["identity"]["harness"]["container"]["definition_sha256"], scicode.definition_sha256())

        regraded = lane.rescore(out, self.cache)
        self.assertEqual((regraded["harness_regrade_identical"], regraded["test_container_used"], regraded["model_server_used"]), (True, True, False), regraded)
        self.assertEqual(public_harness_compare.load(out), second)
        sent = [json.loads(line) for line in asked.read_text().splitlines()]
        self.assertEqual({tuple(message["role"] for message in body["messages"][:3]) for body in sent}, {("system", "user", "user")})
        self.assertFalse([body for body in sent if "stop" in body])
        self.assertTrue(all("SCIENTIFIC BACKGROUND:" in body["messages"][2]["content"] for body in sent))


if __name__ == "__main__":
    unittest.main()
