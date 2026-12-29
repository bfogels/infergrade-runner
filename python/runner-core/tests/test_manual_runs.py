"""A benchmark that a person starts directly never runs beside a measurement or a Hub job on the same machine."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import one_benchmark
from infergrade.cli import main
from infergrade.models import RunRequest
from infergrade.process_locks import file_lock

STARTS = {
    "run": (["run", "--request-file", "r.json", "--real-run"], "infergrade.cli.run_infergrade"),
    "run-config": (["run-config", "--api-url", "http://localhost:8000", "--run-config-id", "c", "--real-run"], "infergrade.cli.run_infergrade"),
    "benchmark-local": (["benchmark-local", "--model-file", "m.gguf", "--llama-cpp-cli-path", "c", "--llama-cpp-server-path", "s"],
                        "infergrade.private_benchmark.run_private_benchmark"),
    "bench": (["bench", "m.gguf"], "infergrade.speed_bench.cli_main"),
    "observe-runtime": (["observe-runtime", "--endpoint", "http://127.0.0.1:1", "--model-id", "m"], "infergrade.cli.run_observed_quick_suite"),
}


class ManualRuns(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name) / "harness"
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.dict(os.environ, {"HOME": folder.name, "INFERGRADE_CONFIG_DIR": folder.name + "/config",
                                                              "INFERGRADE_HARNESS_CACHE_DIR": str(self.cache)}))
        self.simulate = False
        for name in ("request_from_file", "request_from_run_config_document"):
            self.stack.enter_context(mock.patch("infergrade.cli." + name, side_effect=self.request))
        self.stack.enter_context(mock.patch("infergrade.cli.fetch_run_config", return_value={}))
        self.stack.enter_context(mock.patch("infergrade.cli.OpenAICompatibleAdapter"))

    def request(self, *_args, **_fields):
        return RunRequest(model="m", backend="llama.cpp", tier="canary", execution_mode="local_native", simulate=self.simulate)

    def lock(self, **how):
        self.cache.mkdir(parents=True, exist_ok=True)
        return file_lock(self.cache / "benchmark.lock", blocking=False, **how)

    def start(self, command, during=lambda: None):
        """The exit code, what was printed, and whether the benchmark itself began."""
        arguments, benchmark = STARTS[command]
        began = []

        def run(*_args, **_fields):
            began.append(command)
            during()
            return 0 if command == "bench" else {"status": "completed", "report_path": "report"}
        out, err = io.StringIO(), io.StringIO()
        with mock.patch(benchmark, side_effect=run), redirect_stdout(out), redirect_stderr(err):
            code = main(arguments)
        return code, out.getvalue(), err.getvalue(), bool(began)

    def test_none_starts_beside_a_measurement_or_a_hub_job(self):
        for command in STARTS:
            with self.subTest(command=command), self.lock():
                code, out, err, began = self.start(command)
                self.assertFalse(began)
                self.assertEqual((code, out), (75, ""))
                self.assertIn(one_benchmark.BUSY, err)
                self.assertIn("when it has finished", err)

    def test_no_job_and_no_measurement_starts_beside_one(self):
        def nothing_else():
            self.assertEqual(one_benchmark.obstacle(), one_benchmark.BUSY)  # what the listener asks before it claims
            with self.assertRaises(RuntimeError), self.lock():  # what every experimental lane does before it starts
                self.fail("a measurement started")
        for command in STARTS:
            with self.subTest(command=command):
                self.assertEqual(self.start(command, nothing_else)[::3], (0, True))
                self.assertIsNone(one_benchmark.obstacle(), "the lock is free again")

    def test_two_of_them_may_still_run_side_by_side(self):
        """For example one per card. That was possible before, and what they then measure is up to the person."""
        for command in STARTS:
            with self.subTest(command=command):
                self.assertEqual(self.start("bench", lambda: self.assertEqual(self.start(command)[::3], (0, True)))[::3], (0, True))

    def test_a_failed_or_interrupted_run_gives_the_lock_back(self):
        def fail(error):
            raise error
        for error in (KeyboardInterrupt(), RuntimeError("failed")):
            with self.subTest(error=error), self.assertRaises(type(error)):
                self.start("run", lambda: fail(error))
            self.assertIsNone(one_benchmark.obstacle())

    def test_a_simulated_run_uses_no_hardware_and_needs_no_lock(self):
        self.simulate = True
        with self.lock():
            for command in ("run", "run-config"):
                self.assertEqual(self.start(command)[::3], (0, True))

    def test_a_lock_that_cannot_be_opened_counts_as_taken(self):
        self.cache.write_text("not a folder")
        code, _out, err, began = self.start("run")
        self.assertEqual((code, began), (75, False))
        self.assertIn("cannot check", err)
        self.assertNotIn("when it has finished", err)

    def test_a_refused_private_benchmark_leaves_no_failed_receipt(self):
        with self.lock():
            self.start("benchmark-local")
        self.assertFalse((Path(os.environ["INFERGRADE_CONFIG_DIR"]) / "private-runs").exists())


if __name__ == "__main__":
    unittest.main()
