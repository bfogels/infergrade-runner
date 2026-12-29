"""Every test module imports this first: no test may depend on, read or write what the person who runs the tests keeps in their own folders.

Importing it points everything that Runner keeps for a user at one temporary folder for the whole test process: the home folder, under which
the harness cache, the settings, the run folder, the model files and the runtimes lie by default, and the variables that name one of them. A child
process gets the same. A test that wants a folder of its own names it, as before (own_harness_cache.py). test_own_folders.py holds every module to this.

Tests with real tools or a real server are switched on by a variable of their own (INFERGRADE_TEST_...) and need what `prepare` installed. With one of those
set the harness cache is the one that is named, or the user's, and the home folder stays, because Docker and other tools look there.
"""
import atexit
import os
from pathlib import Path
import shutil
import tempfile

MARK = "INFERGRADE_TESTS_HOLD_FOLDERS"  # in the environment, so that a child process does not make another
NAMED = ("INFERGRADE_HARNESS_CACHE_DIR", "INFERGRADE_CONFIG_DIR", "INFERGRADE_RUNNER_OUTPUT_ROOT", "INFERGRADE_RUNTIME_CACHE_DIR",
         "INFERGRADE_HOST_ARTIFACT_CACHE_DIR", "INFERGRADE_HOST_RUNS_DIR", "INFERGRADE_LISTENER_RUNS_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "HF_HOME", "HF_TOKEN_PATH")


def _set_up() -> None:
    if os.environ.get(MARK):
        return
    place, maker = tempfile.mkdtemp(prefix="infergrade-tests-"), os.getpid()
    atexit.register(lambda: os.getpid() == maker and shutil.rmtree(place, ignore_errors=True))  # not in a child that was forked
    real_tools = any(name.startswith("INFERGRADE_TEST_") and value for name, value in os.environ.items())
    if real_tools:
        os.environ.setdefault("INFERGRADE_HARNESS_CACHE_DIR", str(Path.home() / ".cache" / "infergrade" / "harness"))
        for name in ("INFERGRADE_CONFIG_DIR", "INFERGRADE_RUNNER_OUTPUT_ROOT"):
            os.environ[name] = os.path.join(place, name.lower())
    else:
        home = os.path.join(place, "home")
        os.mkdir(home)
        os.environ["HOME"] = home
        for name in NAMED:
            os.environ.pop(name, None)  # each then lies under that home, where the code puts it by itself
    os.environ[MARK] = place


_set_up()
