"""One setup for the experimental worker, written from the files themselves. No model, no server, no network."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock

from infergrade import cli, experimental_jobs as jobs, experimental_setup as setup


class ExperimentalSetupTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.model, self.server, self.file = self.work / "some model.gguf", self.work / "llama-server", self.work / "setups.json"
        self.model.write_bytes(b"GGUF" + b"weights" * 1000)
        self.server.write_bytes(b"#!/bin/sh\n")
        self.server.chmod(0o755)

    def write(self, name="small-q4", **changed):
        chosen = dict(model=self.model, server=self.server, context_tokens=8192, gpu_layers=99, label=None, replace=False)
        return setup.write(self.file, name, **{**chosen, **changed})

    def refused(self, why, **changed):
        before = self.file.read_bytes() if self.file.exists() else None
        with self.assertRaisesRegex((RuntimeError, OSError), why):
            self.write(**changed)
        self.assertEqual(self.file.read_bytes() if self.file.exists() else None, before)

    def test_the_worker_reads_what_was_written(self):
        self.write()
        self.write("larger-q8", context_tokens=32768, gpu_layers=0, label="Larger_Q8")
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731
        server = {"mode": "managed", "binary": str(self.server), "binary_sha256": digest(self.server)}
        model = {"path": str(self.model), "sha256": digest(self.model)}
        self.assertEqual(jobs.load_setups(self.file), {
            "small-q4": {"model": {**model, "label": "small-q4"}, "server": {**server, "context_tokens": 8192, "gpu_layers": 99}},
            "larger-q8": {"model": {**model, "label": "Larger_Q8"}, "server": {**server, "context_tokens": 32768, "gpu_layers": 0}}})
        if os.name == "posix":  # it holds local paths
            self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), 0o600)

    def test_both_kinds_of_job_accept_the_setup_until_a_file_changes(self):
        self.write()
        kinds = set()
        for job in json.loads((Path(__file__).parent / "experimental_jobs_v1.examples.json").read_text(encoding="utf-8"))["valid"]:
            kinds.add(job["type"])
            request = jobs.build_request({**job, "setup": "small-q4"}, jobs.load_setups(self.file))
            (setup.lane if job["type"] == "public-benchmark" else jobs.perf).validate_request(request)
        self.assertEqual(kinds, set(jobs.TYPES))
        setup.lane.check_files(request)
        for path in (self.model, self.server):
            content = path.read_bytes()
            path.write_bytes(content + b"changed")
            with self.assertRaisesRegex(RuntimeError, "is not the requested file"):
                setup.lane.check_files(request)
            path.write_bytes(content)
        setup.lane.check_files(request)

    def test_a_relative_path_still_works_from_another_folder(self):
        with contextlib.chdir(self.work) if hasattr(contextlib, "chdir") else mock.patch.object(os, "getcwd", return_value=str(self.work)):
            self.write(model=Path(os.path.relpath(self.model, self.work)))
        found = jobs.load_setups(self.file)["small-q4"]["model"]["path"]
        self.assertTrue(os.path.isabs(found) and Path(found).samefile(self.model))

    def test_a_setup_changes_only_when_asked(self):
        self.write()
        self.refused("already has a setup named small-q4", context_tokens=4096)
        self.write(context_tokens=4096, replace=True)
        self.assertEqual(jobs.load_setups(self.file)["small-q4"]["server"]["context_tokens"], 4096)

    def test_nothing_is_written_for_files_or_values_that_the_worker_would_refuse(self):
        self.write("other")
        pretend, part = self.work / "pretend.gguf", self.work / "big-00001-of-00002.gguf"
        pretend.write_bytes(b"no model")
        part.write_bytes(b"GGUF")
        self.refused("is not a GGUF file", model=pretend)
        self.refused("split GGUF files are not supported", model=part)
        self.refused("is not a GGUF file", model=self.work)
        self.refused("is not a GGUF file", model=self.work / "missing.gguf")
        self.refused("is not a program", server=self.work / "missing")
        self.refused("is not a program", server=self.work)
        for changed in ({"context_tokens": 511}, {"context_tokens": 1_048_577}, {"gpu_layers": -1}, {"gpu_layers": 1000}):
            self.refused("out of range", **changed)
        self.refused("model.label may use", label="a label with spaces")
        for name in ("", "Small", "../x", "a b", "-x", "a" * 65):
            with self.subTest(name=name), self.assertRaisesRegex(jobs.JobError, "setup name"):
                self.write(name)

    @unittest.skipIf(os.name != "posix" or os.geteuid() == 0, "needs file permissions")
    def test_a_server_that_may_not_run_is_refused(self):
        self.server.chmod(0o644)
        self.refused("is not a program")

    def test_wrong_values_are_refused_before_a_large_model_is_read(self):
        self.write()
        with mock.patch.object(setup.lane, "_sha256_file", side_effect=AssertionError("read too early")):
            self.refused("already has a setup", context_tokens=4096)
            self.refused("out of range", name="x", context_tokens=1)

    def test_a_file_that_cannot_be_read_is_never_replaced(self):
        for content in ("not json", '{"setups": {}}', '{"setups": {"a": {}}}', '{"setups": {}, "more": 1}', "[]"):
            with self.subTest(content):
                self.file.write_text(content)
                self.refused("setup file", replace=True)

    def test_a_model_that_changes_while_it_is_read_is_refused(self):
        real = setup.lane._sha256_file

        def still_downloading(path):
            digest = real(path)
            with self.model.open("ab") as handle:
                handle.write(b"more")
            return digest
        with mock.patch.object(setup.lane, "_sha256_file", still_downloading):
            self.refused("changed while it was read")

    def test_the_command(self):
        def run(*more):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(["experimental-setup", "small-q4", "--setups", str(self.file), "--model-file", str(self.model),
                                 "--llama-server-path", str(self.server), "--context-tokens", "8192", *more])
            return code, out.getvalue(), err.getvalue()
        code, out, _err = run()
        self.assertEqual((code, json.loads(out)["setup"], json.loads(out)["setups_file"]), (0, "small-q4", str(self.file)))
        self.assertEqual(jobs.load_setups(self.file)["small-q4"]["server"]["gpu_layers"], 99)
        code, out, err = run()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("--replace", err)
        self.assertEqual(run("--replace")[0], 0)


if __name__ == "__main__":
    unittest.main()
