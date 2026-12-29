"""Run the parallel test runner on small checkouts of its own."""
import re
import shutil
import subprocess
import sys
import tempfile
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


class ParallelRunner(unittest.TestCase):
    def run_checkout(self, files, *args):
        with tempfile.TemporaryDirectory() as folder:
            tests = Path(folder, "services/api/tests")
            tests.mkdir(parents=True)
            Path(folder, "scripts").mkdir()
            script = shutil.copy(RUNNER, Path(folder, "scripts"))
            for name, text in files.items():
                (tests / name).write_text(text)
            return subprocess.run([sys.executable, script, *args], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, encoding="utf-8")

    def test_divided_file_runs_each_test_once_and_reports_as_unittest_does(self):
        done = self.run_checkout({"test_a.py": GOOD + "#" * 90_000, "test_b.py": GOOD})
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertRegex(done.stdout, re.compile(r"^Ran 16 tests in [\d.]+s\s+OK \(skipped=2\)$", re.M))

    def test_failure_import_error_exit_and_empty_file_all_fail_the_run(self):
        for text in (GOOD + "    def test_bad(self): self.fail('seen here')\n", "import not_there\n",
                     "import os; os._exit(0)\n", "x = 1\n"):
            with self.subTest(text[-30:]):
                done = self.run_checkout({"test_a.py": GOOD, "test_bad.py": text})
                self.assertEqual(done.returncode, 1, done.stdout)
                self.assertIn("test_bad", done.stdout)
                self.assertNotRegex(done.stdout.split("Ran ")[-1], r"\nOK")

    def test_runs_only_the_named_files_and_refuses_an_unknown_one(self):
        files = {"test_a.py": GOOD, "test_bad.py": "import not_there\n"}
        self.assertEqual(self.run_checkout(files, "test_a.py").returncode, 0)
        self.assertEqual(self.run_checkout(files, "test_gone").returncode, 2)


if __name__ == "__main__":
    unittest.main()
