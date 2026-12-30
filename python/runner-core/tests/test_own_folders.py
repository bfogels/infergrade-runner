"""No test touches the folders of whoever runs it: that own_folders.py is in place, that every module begins with it, and that it holds."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from infergrade import cache_control, pairing, paths, public_harness as lane, runtimes

TESTS = Path(__file__).resolve().parent


class OwnFolders(unittest.TestCase):
    LINE = "import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it"

    def without_it(self, folder):
        missing = []
        for path in sorted(folder.glob("test_*.py")):
            imports = [node for node in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(node, (ast.Import, ast.ImportFrom)) and getattr(node, "module", None) != "__future__"]
            first = imports[0] if imports else None
            if not (isinstance(first, ast.Import) and first.names[0].name == "own_folders"):
                missing.append(path.name)
        return missing

    def test_every_test_module_begins_with_it(self):
        missing = self.without_it(TESTS)
        self.assertFalse(missing, "\n\n%d test module(s) do not begin with own_folders: %s\nAdd this line to each, before every other import but `from __future__`:\n\n%s\n" % (len(missing), ", ".join(missing), self.LINE))

    def test_every_module_without_it_is_named_at_once(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, text in (("test_a.py", "import os\n"), ("test_b.py", "from __future__ import annotations\n" + self.LINE + "\nimport os\n"), ("test_c.py", "import os\n" + self.LINE + "\n"), ("test_d.py", "")):
                (Path(folder) / name).write_text(text, encoding="utf-8")
            self.assertEqual(self.without_it(Path(folder)), ["test_a.py", "test_c.py", "test_d.py"])
        self.assertIn(self.LINE, Path(__file__).read_text(encoding="utf-8").splitlines())

    @unittest.skipIf(any(name.startswith("INFERGRADE_TEST_") and value for name, value in os.environ.items()), "tests with real tools use the prepared harness cache")
    def test_every_folder_that_the_code_keeps_for_a_user_is_the_test_process_own(self):
        place = Path(os.environ[own_folders.MARK]).resolve()
        for folder in (Path.home(), lane.default_cache(), Path(pairing.runner_config_dir()), paths.runner_output_root(), runtimes.runtime_cache_root(), cache_control.default_root()):
            self.assertTrue(folder.resolve().is_relative_to(place), folder)

    def child(self, home, *words, **named):
        """A test process of its own, for a person whose home is `home`, with no folder named unless `named` says so."""
        environment = {name: value for name, value in os.environ.items() if name not in (own_folders.MARK, *own_folders.NAMED) and not name.startswith("INFERGRADE_TEST_")}
        environment.update(HOME=str(home), PYTHONPATH=os.pathsep.join([str(TESTS.parent / "src"), str(TESTS)]), PYTHONDONTWRITEBYTECODE="1", **named)
        return subprocess.run([sys.executable, *words], env=environment, cwd=str(TESTS.parents[2]), capture_output=True, text=True, timeout=600)

    def test_the_tests_of_the_number_at_once_leave_nothing_in_a_users_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder) / "home"
            # They are there, as with a person who uses Runner: a write that makes no folders of its own would otherwise not show.
            for name in (".cache/infergrade/harness/at-once", ".cache/infergrade/runs", ".config/infergrade", "elsewhere"):
                (home / name).mkdir(parents=True)
            tests = ("test_capability_index_batches.BatchRunTests.test_what_other_programs_hold_is_said_with_figures_and_their_names_stay_on_the_terminal",  # it once wrote a made-up model's figures there
                     "test_capability_index_at_once.ChoiceTests", "test_capability_index_at_once.ServerTests.test_a_whole_measurement_on_one_server_and_then_the_kept_result")
            for named in ({}, {"INFERGRADE_HARNESS_CACHE_DIR": str(home / "elsewhere"), "INFERGRADE_CONFIG_DIR": str(home / "elsewhere")}):  # not in a folder that a person named for their own use either
                done = self.child(home, "-m", "unittest", *tests, **named)
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                self.assertEqual([str(path.relative_to(home)) for path in home.rglob("*") if path.is_file()], [])

    def test_the_folder_is_gone_when_the_tests_are(self):
        with tempfile.TemporaryDirectory() as home:
            done = self.child(home, "-c", "import os, own_folders, pathlib; assert pathlib.Path.home().is_dir(); print(os.environ[own_folders.MARK])")
            self.assertEqual((done.returncode, os.path.isabs(done.stdout.strip()), os.path.exists(done.stdout.strip())), (0, True, False), done.stderr)

    def test_tests_with_real_tools_keep_the_prepared_cache_and_not_the_settings(self):
        shown = "import os, own_folders, pathlib; print(pathlib.Path.home(), os.environ['INFERGRADE_HARNESS_CACHE_DIR'], os.environ['INFERGRADE_CONFIG_DIR'].startswith(os.environ[own_folders.MARK]), sep='|')"
        with tempfile.TemporaryDirectory() as home:
            done = self.child(home, "-c", shown, INFERGRADE_TEST_PUBLIC_HARNESS="1")
            self.assertEqual(done.stdout.strip().split("|"), [home, home + "/.cache/infergrade/harness", "True"], done.stderr)
            done = self.child(home, "-c", shown, INFERGRADE_TEST_PUBLIC_HARNESS="1", INFERGRADE_HARNESS_CACHE_DIR="/named")
            self.assertEqual(done.stdout.strip().split("|")[1], "/named", done.stderr)


if __name__ == "__main__":
    unittest.main()
