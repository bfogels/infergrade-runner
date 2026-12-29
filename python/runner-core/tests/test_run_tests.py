"""The parallel test runner must never report success for tests that did not pass."""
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


class ParallelRunner(unittest.TestCase):
    def checkout(self, files):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tests = Path(folder.name, "services/api/tests")
        tests.mkdir(parents=True)
        Path(folder.name, "scripts").mkdir()
        for name, text in files.items():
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

    def test_a_class_that_skips_itself_is_one_skip_even_in_a_divided_file(self):
        done = self.run_checkout({"test_a.py": GOOD + SKIPS_ITS_CLASS + "#" * 60_000})
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertRegex(done.stdout, r"Ran 8 tests in [\d.]+s\s+OK \(skipped=2\)")

    def test_runs_only_the_named_files_and_refuses_an_unknown_one(self):
        files = {"test_a.py": GOOD, "test_bad.py": "import not_there\n"}
        self.assertEqual(self.run_checkout(files, "test_a.py").returncode, 0)
        self.assertEqual(self.run_checkout(files, "test_gone").returncode, 2)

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
