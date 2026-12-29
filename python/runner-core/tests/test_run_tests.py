"""The parallel test runner must never report success for tests that did not pass."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[3] / "scripts/run_tests.py"

GOOD = """
import signal, unittest
class A(unittest.TestCase):
    pass
def check(self):
    self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)
for i in range(7):
    setattr(A, f"test_{i}", check)
class B(unittest.TestCase):
    @unittest.skip("why")
    def test_skipped(self): pass
"""
SKIPS_ITS_CLASS = """
class C(unittest.TestCase):
    @classmethod
    def setUpClass(cls): raise unittest.SkipTest("not here")
    def test_x(self): pass
    def test_y(self): pass
    def test_z(self): pass
"""
STOPS_EARLY = """
class C(unittest.TestCase):
    def run(self, result=None): pass
    def test_never_run(self): pass
"""

# Print the ids of the tests that run_tests.py would run, over all its parts, or that unittest discovers.
LIST_RUNNER = """
import json, sys
sys.path.insert(0, sys.argv[1])
import run_tests
folder = run_tests.test_folder()
sys.path[0:1] = [str(folder), str(run_tests.ROOT)]
ids = [test.id() for job in run_tests.plan(run_tests.find_modules(folder)) for test in run_tests.load_part(*job)[1]]
print("\\n" + json.dumps(ids))
"""
LIST_UNITTEST = """
import json, sys, unittest
sys.path.insert(0, sys.argv[1])
import run_tests
suite = unittest.defaultTestLoader.discover(str(run_tests.test_folder()))
print("\\n" + json.dumps([test.id() for test in run_tests.flatten(suite)]))
"""

# The first import finds the failing test second, a later one finds it first. So two parts can both take the other test.
TURNS_ROUND = """
import pathlib, unittest
class T(unittest.TestCase):
    def test_fine(self): pass
    def test_planted(self): self.fail("planted")
def load_tests(loader, tests, pattern):
    seen = pathlib.Path(__file__).with_suffix(".seen")
    names = ["test_fine", "test_planted"][::-1 if seen.exists() else 1]
    seen.touch()
    return unittest.TestSuite(map(T, names))
"""


class ParallelRunner(unittest.TestCase):
    def checkout(self, files):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tests = Path(folder.name, "services/api/tests")
        tests.mkdir(parents=True)
        Path(folder.name, "scripts").mkdir()
        for name, text in files.items():
            (tests / name).parent.mkdir(parents=True, exist_ok=True)
            (tests / name).write_text(text, encoding="utf-8")
        return shutil.copy(RUNNER, Path(folder.name, "scripts"))

    def run_checkout(self, files, *args):
        return subprocess.run([sys.executable, self.checkout(files), *args], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", timeout=120)

    def last_line(self, done):
        return done.stdout.rstrip().splitlines()[-1]

    def test_divided_file_runs_each_test_once_and_reports_as_unittest_does(self):
        done = self.run_checkout({"test_a.py": GOOD + "#" * 90_000, "test_b.py": GOOD})
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertRegex(done.stdout, re.compile(r"^Ran 16 tests in [\d.]+s\s+OK \(skipped=2\)$", re.M))
        self.assertRegex(done.stdout, re.compile(r"^ok +[\d.]+ s  test_a \(8 tests\)$", re.M))

    def test_failure_import_error_exit_and_empty_file_all_fail_the_run(self):
        for text in (GOOD + "    def test_bad(self): self.fail('seen here')\n", "import not_there\n",
                     "import os; os._exit(0)\n", "x = 1\n"):
            with self.subTest(text[-30:]):
                done = self.run_checkout({"test_a.py": GOOD, "test_bad.py": text})
                self.assertEqual(done.returncode, 1, done.stdout)
                self.assertRegex(self.last_line(done), r"^FAILED \(modules=1, .*\): test_bad")
                self.assertNotRegex(done.stdout.split("Ran ")[-1], r"\nOK")

    def test_the_last_line_counts_failures_and_names_every_failed_module(self):
        bad = "import unittest\nclass T(unittest.TestCase):\n    def test_x(self): self.fail('planted')\n"
        done = self.run_checkout({"test_a.py": bad, "test_b.py": GOOD, "test_c.py": "import not_there\n"})
        self.assertIn("AssertionError: planted", done.stdout)
        self.assertEqual(self.last_line(done), "FAILED (modules=2, failures=1, errors=1, skipped=1): test_a, test_c")

    def test_fewer_tests_than_were_found_fails_the_run(self):
        done = self.run_checkout({"test_a.py": GOOD, "test_bad.py": GOOD + STOPS_EARLY})
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn("test_bad (ran 8 of the 9 tests found)", self.last_line(done))

    def test_parts_that_find_their_tests_in_another_order_fail_the_run(self):
        script = self.checkout({"test_a.py": GOOD, "test_turns.py": TURNS_ROUND + "#" * 25_000})
        done = subprocess.run([sys.executable, script, "--jobs", "1"], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", timeout=120)
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertNotIn("planted", done.stdout)  # no part ran the test that fails, so only the order gives it away
        self.assertIn("test_turns (its 2 parts found different tests, or another order)", self.last_line(done))

    def test_a_class_that_skips_itself_is_one_skip_even_in_a_divided_file(self):
        done = self.run_checkout({"test_a.py": GOOD + SKIPS_ITS_CLASS + "#" * 60_000})
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertRegex(done.stdout, r"Ran 8 tests in [\d.]+s\s+OK \(skipped=2\)")

    def test_runs_only_the_named_files_and_refuses_an_unknown_one(self):
        files = {"test_a.py": GOOD, "test_bad.py": "import not_there\n"}
        self.assertEqual(self.run_checkout(files, "test_a.py").returncode, 0)
        self.assertEqual(self.run_checkout(files, "test_gone").returncode, 2)

    def assert_same_tests(self, script):
        """Compare the runner with unittest, each in its own process, and return the ids."""
        listed = []
        for code in (LIST_RUNNER, LIST_UNITTEST):
            done = subprocess.run([sys.executable, "-c", code, str(Path(script).parent)], cwd=Path(script).parents[1],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  encoding="utf-8", timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr)
            listed.append(sorted(json.loads(done.stdout.splitlines()[-1])))
        self.assertEqual(*listed)
        return listed[0]

    def test_finds_the_tests_that_unittest_discovers(self):
        one = "import unittest\nclass T(unittest.TestCase):\n    def test_x(self): pass\n"
        files = {"test_a.py": GOOD + "#" * 60_000, "testing_helpers.py": one, "tests.py": one, "helpers.py": one,
                 "test-dashed.py": one, "sub/__init__.py": "", "sub/test_inner.py": one, "sub/other.py": one,
                 "sub/deep/__init__.py": one, "sub/deep/testdeep.py": one, "plain/test_no_package.py": one}
        ids = self.assert_same_tests(self.checkout(files))
        self.assertEqual({name.rsplit(".", 2)[0] for name in ids},
                         {"test_a", "testing_helpers", "tests", "sub.test_inner", "sub.deep", "sub.deep.testdeep"})
        self.assertEqual(len(ids), 13)
        done = self.run_checkout(files)
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertRegex(done.stdout, r"\nRan 13 tests in ")
        for name in ("sub.test_inner", "test_inner.py"):
            self.assertRegex(self.run_checkout(files, name).stdout, r"\nRan 1 tests in ")

    def test_finds_the_tests_of_this_repository_that_unittest_discovers(self):
        self.assertTrue(self.assert_same_tests(RUNNER))

    def hanging(self):
        """A test that starts a process of its own and hangs, and the file where it writes both process ids."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        pids = Path(folder.name, "pids")
        return pids, (
            "import os, pathlib, subprocess, time\nchild = subprocess.Popen(['sleep', '60'])\n"
            "path = pathlib.Path(%r)\npath.with_suffix('.new').write_text('%%d %%d' %% (os.getpid(), child.pid))\n"
            "path.with_suffix('.new').rename(path)\ntime.sleep(60)\n" % str(pids))

    def assert_gone(self, pids):
        deadline = time.monotonic() + 10
        for pid in map(int, pids.read_text().split()):
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                self.assertLess(time.monotonic(), deadline, "process %d is still running" % pid)
                time.sleep(0.05)

    def test_a_module_that_hangs_is_stopped_with_what_it_started(self):
        pids, text = self.hanging()
        done = self.run_checkout({"test_a.py": text}, "--limit", "3")
        self.assertEqual(done.returncode, 1)
        self.assertIn("test_a (stopped after 3 s)", self.last_line(done))
        self.assert_gone(pids)

    def test_ctrl_c_and_kill_stop_the_tests_that_are_running(self):
        for sent in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sent):
                pids, text = self.hanging()
                run = subprocess.Popen([sys.executable, self.checkout({"test_a.py": text, "test_b.py": GOOD}), "--jobs", "1"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.addCleanup(run.kill)
                deadline = time.monotonic() + 30
                while not pids.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                run.send_signal(sent)
                self.assertEqual(run.wait(timeout=30), 130)
                self.assert_gone(pids)

    def test_ctrl_c_still_reaches_a_test_when_started_in_the_background(self):
        # "&" in a script makes a child ignore Ctrl-C, and its children inherit that. GOOD checks for it.
        done = subprocess.run(["bash", "-c", '"$0" "$1" & wait $!', sys.executable, self.checkout({"test_a.py": GOOD})],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout)


if __name__ == "__main__":
    unittest.main()
