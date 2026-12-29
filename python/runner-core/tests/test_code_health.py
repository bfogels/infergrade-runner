"""Check the code health rules on small snapshots and on a real repository."""
import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.check_code_health import (
    FILE_GROWTH, MAX_COMPLEXITY, MAX_FILE_LINES, functions, is_product_source, main, problems,
)


def branchy(name, complexity, indent=""):
    body = "".join(f"{indent}    if x == {i}:\n{indent}        x += 1\n" for i in range(complexity - 1))
    return f"{indent}def {name}(x):\n{body}{indent}    return x\n"


class Rules(unittest.TestCase):
    def test_counts_decisions_and_leaves_nested_functions_to_themselves(self):
        found = functions(
            "class A:\n"
            "    def outer(self, xs):\n"
            "        def inner(x):\n"
            "            return 1 if x else [y for y in x]\n"
            "        for x in xs:\n"
            "            try:\n"
            "                inner(x)\n"
            "            except ValueError:\n"
            "                pass\n")
        self.assertEqual({name: item.complexity for name, item in found.items()},
                         {"A.outer": 3, "A.outer.inner": 2})

    def test_new_function_is_stopped_only_above_the_limit(self):
        self.assertEqual(problems({}, {"a.py": branchy("f", MAX_COMPLEXITY)}), [])
        [message] = problems({}, {"a.py": branchy("f", MAX_COMPLEXITY + 1)})
        self.assertIn("a.py:1: f has complexity 26, new", message)

    def test_existing_function_may_stay_or_improve_but_not_get_worse(self):
        before = {"a.py": branchy("f", 40)}
        self.assertEqual(problems(before, {"a.py": branchy("f", 40)}), [])
        self.assertEqual(problems(before, {"a.py": branchy("f", 39)}), [])
        [message] = problems(before, {"a.py": branchy("f", 41)})
        self.assertIn("was 40", message)

    def test_moving_a_large_function_is_not_a_new_function(self):
        before = {"a.py": "def app():\n" + branchy("f", 40, "    ")}
        self.assertEqual(problems(before, {"a.py": "", "b.py": branchy("f", 40)}), [])
        self.assertEqual(len(problems(before, {"a.py": "", "b.py": branchy("f", 41)})), 1)
        # A copy leaves the original in place, so it is new code.
        self.assertEqual(len(problems(before, {**before, "b.py": branchy("f", 40)})), 1)

    def test_large_file_may_grow_a_little_and_a_new_one_must_stay_under_the_limit(self):
        def lines(count):
            return "x\n" * count
        self.assertEqual(problems({}, {"a.js": lines(MAX_FILE_LINES)}), [])
        self.assertEqual(len(problems({}, {"a.js": lines(MAX_FILE_LINES + 1)})), 1)
        before = {"a.js": lines(9000)}
        self.assertEqual(problems(before, {"a.js": lines(9000 + FILE_GROWTH)}), [])
        self.assertEqual(len(problems(before, {"a.js": lines(9001 + FILE_GROWTH)})), 1)

    def test_leaves_out_tests_vendored_code_and_documents(self):
        for path in ("apps/web/app.js", "scripts/run.py", "crates/engine/src/lib.rs"):
            self.assertTrue(is_product_source(path), path)
        for path in ("services/api/tests/helper.py", "scripts/test_x.py", "apps/web/shell.test.mjs",
                     "third_party/a/b.py", "docs/capture.mjs", "README.md"):
            self.assertFalse(is_product_source(path), path)


class Repository(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)
        self.git("init", "-q", "--initial-branch=develop")
        self.git("config", "user.name", "CI")
        self.git("config", "user.email", "ci@example.invalid")
        Path("a.py").write_text(branchy("f", 30))
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.git("switch", "-qc", "feature")

    def git(self, *args):
        subprocess.run(("git",) + args, check=True)

    def run_check(self, base="develop"):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            return main(["--base", base]), out.getvalue()

    def test_sees_uncommitted_and_untracked_work(self):
        self.assertEqual(self.run_check()[0], 0)
        Path("a.py").write_text(branchy("f", 31))
        Path("b.py").write_text(branchy("g", 26))
        code, out = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("a.py:1: f", out)
        self.assertIn("b.py:1: g", out)

    def test_ignores_what_the_base_did_after_the_branch_left(self):
        self.git("switch", "-q", "develop")
        Path("a.py").write_text("")
        self.git("commit", "-qam", "base moves on")
        self.git("switch", "-q", "feature")
        self.assertEqual(self.run_check()[0], 0)

    def test_an_unknown_base_is_an_error_and_not_a_pass(self):
        self.assertEqual(self.run_check("origin/missing")[0], 2)


if __name__ == "__main__":
    unittest.main()
