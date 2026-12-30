"""One setup for the experimental worker, written from the files themselves. No model, no server, no network."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import tempfile
import unittest
from unittest import mock

from infergrade import cli, experimental_jobs as jobs, experimental_setup as setup


class Files(unittest.TestCase):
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

    def attach(self, name="somebody-elses"):
        setups = jobs.load_setups(self.file) if self.file.exists() else {}
        self.file.write_text(json.dumps({"setups": {**setups, name: {"model": {"label": "m"}, "server": {"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}}}}))


    def fill(self, count):
        """A file with this many more setups that can be used, as an older Runner or a person could have left it."""
        setups = jobs.load_setups(self.file) if self.file.exists() else {}
        one = setup.write(self.work / "one.json", "one", model=self.model, server=self.server, context_tokens=8192, gpu_layers=99, label=None, replace=True)
        self.file.write_text(json.dumps({"setups": {**setups, **{"filled-%02d" % number: one for number in range(count)}}}))


class ExperimentalSetupTests(Files):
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
            if job["type"] == "capability-index":  # it has no request of the lane: its run makes its own, see test_capability_index_job
                continue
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

    @unittest.skipIf(os.name == "nt", "needs symbolic links")
    def test_a_path_through_a_link_names_the_file_that_the_system_opens(self):
        # link/../x is next to the folder that the link points to, not next to the link.
        away = self.work / "away/child"
        away.mkdir(parents=True)
        (self.work / "link").symlink_to(away)
        chosen = {}
        for name in ("model.gguf", "server", "setups.json"):
            chosen[name] = self.work / "link" / ".." / name
        (self.work / "model.gguf").write_bytes(b"GGUF, the wrong one")
        (self.work / "away/model.gguf").write_bytes(b"GGUF, the right one")
        for folder, content in ((self.work, b"wrong"), (self.work / "away", b"right")):
            (folder / "server").write_bytes(content)
            (folder / "server").chmod(0o755)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(["experimental-setup", "linked", "--setups", str(chosen["setups.json"]), "--model-file", str(chosen["model.gguf"]),
                             "--llama-server-path", str(chosen["server"]), "--context-tokens", "8192"])
        self.assertEqual(code, 0)
        written = self.work / "away/setups.json"
        found, shown = jobs.load_setups(written)["linked"], json.loads(out.getvalue())
        self.assertFalse((self.work / "setups.json").exists())
        self.assertTrue(Path(shown["setups_file"]).samefile(written))
        self.assertEqual((shown["model"], shown["server"]), (found["model"], found["server"]))
        for path, digest, right in ((found["model"]["path"], found["model"]["sha256"], self.work / "away/model.gguf"),
                                    (found["server"]["binary"], found["server"]["binary_sha256"], self.work / "away/server")):
            self.assertTrue(Path(path).samefile(right))
            self.assertEqual(digest, hashlib.sha256(right.read_bytes()).hexdigest())

    @unittest.skipIf(os.name == "nt", "needs symbolic links")
    def test_a_link_keeps_its_own_name(self):
        # Download caches store a file under its digest. Only the link's name says that it is one part of several.
        (self.work / "blob").write_bytes(b"GGUF part")
        part, whole = self.work / "big-00001-of-00002.gguf", self.work / "whole.gguf"
        part.symlink_to(self.work / "blob")
        whole.symlink_to(self.model)
        self.refused("split GGUF files are not supported", model=part)
        self.write(model=whole)
        self.assertEqual(jobs.load_setups(self.file)["small-q4"]["model"]["path"], str(whole))

    @unittest.skipIf(os.name == "nt", "needs symbolic links")
    def test_a_linked_setup_file_is_changed_where_it_really_is(self):
        real = self.work / "kept/setups.json"
        real.parent.mkdir()
        self.file.symlink_to(real)
        self.write()
        self.write("second")
        self.assertTrue(self.file.is_symlink())
        self.assertEqual(sorted(jobs.load_setups(real)), ["second", "small-q4"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs named pipes")
    def test_a_pipe_is_refused_at_once(self):
        pipe = self.work / "pipe"
        os.mkfifo(pipe, 0o700)

        def waited(*_unused):
            raise AssertionError("waited for a pipe")
        before = signal.signal(signal.SIGALRM, waited)
        self.addCleanup(signal.signal, signal.SIGALRM, before)
        self.addCleanup(signal.alarm, 0)
        for why, changed in (("is not a GGUF file", {"model": pipe}), ("is not a program", {"server": pipe})):
            signal.alarm(2)
            self.refused(why, **changed)
        self.file = pipe
        signal.alarm(2)
        with self.assertRaisesRegex(jobs.JobError, "setup file"):
            self.write()
        signal.alarm(0)

    def test_a_setup_changes_only_when_asked(self):
        self.write()
        self.refused("already has a setup named small-q4", context_tokens=4096)
        self.write(context_tokens=4096, replace=True)
        self.assertEqual(jobs.load_setups(self.file)["small-q4"]["server"]["context_tokens"], 4096)

    def test_a_file_takes_no_more_setups_than_the_hub_does(self):
        self.fill(63)
        self.write("last")
        with mock.patch.object(setup.lane, "_sha256_file", side_effect=AssertionError("read too early")):
            self.refused("already has 64 setups", name="too-many")
        self.write("last", context_tokens=4096, replace=True)
        self.assertEqual((len(jobs.load_setups(self.file)), jobs.load_setups(self.file)["last"]["server"]["context_tokens"]), (64, 4096))
        self.fill(66)  # written before there was a limit: it can be changed, but not grow
        self.refused("already has 67 setups", name="too-many")
        self.write("filled-00", context_tokens=4096, replace=True)
        self.assertEqual(len(jobs.load_setups(self.file)), 67)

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

    def look(self, prepared=("aiperf", "evalscope", "inspect")):
        """`--check` where only these benchmarks are prepared."""
        def verify(home, spec):
            if spec["name"] not in prepared:
                raise setup.lane.HarnessError("the harness is not prepared")
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(setup.lane, "verify_prepared", verify), mock.patch.object(setup.lane, "_download", side_effect=AssertionError("network")), \
                mock.patch.dict(os.environ, {"INFERGRADE_HARNESS_CACHE_DIR": str(self.work / "cache")}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["experimental-setup", "--check", "--setups", str(self.file)])
        return code, json.loads(out.getvalue() or "null"), err.getvalue()

    def test_the_check_says_what_is_usable_now(self):
        every = {"aiperf": None, "evalscope": None, "inspect": None}
        offered = {"endpoint-performance": None, "public-benchmark": None}
        self.assertEqual(self.look(), (3, {"setups": {}, "benchmarks": every, "jobs": offered}, ""))
        self.write()
        self.write("second")
        self.assertEqual(self.look()[:2], (0, {"setups": {"second": None, "small-q4": None}, "benchmarks": every, "jobs": offered}))
        # The questions that every copy of Runner carries do not need Inspect, so only the other two decide.
        missing = "the harness is not prepared"
        self.assertEqual(self.look(prepared=("aiperf", "evalscope"))[:2],
                         (0, {"setups": {"second": None, "small-q4": None}, "benchmarks": {**every, "inspect": missing}, "jobs": offered}))
        code, found, _ = self.look(prepared=("evalscope",))
        self.assertEqual((code, found["jobs"]), (3, {"endpoint-performance": missing, "public-benchmark": None}))
        code, found, _ = self.look(prepared=("aiperf",))
        self.assertEqual((code, found["jobs"]), (3, {"endpoint-performance": missing, "public-benchmark": missing}))
        self.model.unlink()
        self.server.chmod(0o644)
        self.assertEqual(self.look()[1]["setups"]["second"], "the model file is not a GGUF file that can be read")
        self.assertNotIn(str(self.work), json.dumps(self.look()))  # a window may show it
        self.file.write_text("{")
        code, found, err = self.look()
        self.assertEqual((code, found), (2, None))
        self.assertIn("setup file", err)

    def test_the_check_calls_no_setup_ready_if_there_are_too_many_to_offer(self):
        self.fill(64)
        self.attach()  # never offered, so it does not count
        self.assertEqual({why for name, why in self.look()[1]["setups"].items() if name != "somebody-elses"}, {None})
        setups = jobs.load_setups(self.file)
        self.file.write_text(json.dumps({"setups": {**setups, "one-more": setups["filled-00"]}}))
        code, found, _ = self.look()
        self.assertEqual((code, len(found["setups"])), (3, 66))
        self.assertEqual({why for name, why in found["setups"].items() if name != "somebody-elses"}, {jobs.TOO_MANY})
        self.assertIn("does not start this server", found["setups"]["somebody-elses"])

    def test_the_check_leaves_out_a_benchmark_that_this_copy_does_not_carry(self):
        self.write()
        resources = self.work / "resources"
        resources.mkdir()
        real, pins = setup.lane._resources(), setup.lane.load_pins()
        for name in ("evalscope", "aiperf"):
            lock = pins["harnesses"][name]["lock_file"]
            (resources / lock).write_bytes((real / lock).read_bytes())
        with mock.patch.object(setup.lane, "_resources", return_value=resources), mock.patch.object(setup.lane, "load_pins", return_value=pins):
            self.assertEqual(self.look()[:2], (0, {"setups": {"small-q4": None}, "benchmarks": {"aiperf": None, "evalscope": None},
                                                   "jobs": {"endpoint-performance": None, "public-benchmark": None}}))
            for name in ("evalscope", "aiperf"):
                (resources / pins["harnesses"][name]["lock_file"]).unlink()
            missing = "this copy of Runner does not carry evalscope"
            self.assertEqual(self.look()[:2], (3, {"setups": {"small-q4": None}, "benchmarks": {},
                                                   "jobs": {"endpoint-performance": "this copy of Runner does not carry aiperf", "public-benchmark": missing}}))

    def test_a_server_that_somebody_else_runs_is_never_called_ready(self):
        self.attach()
        code, found, _ = self.look()
        self.assertEqual((code, found["setups"]), (3, {"somebody-elses": "Runner does not start this server, so it was not checked"}))

    def test_a_name_or_the_check_but_not_both(self):
        for words in ([], ["small-q4", "--check"], ["small-q4"], ["--check", "--replace"], ["--check", "--model-file", str(self.model)],
                      ["--check", "--gpu-layers", "-1"], ["--check", "--gpu-layers", "99"], ["--check", "--label", "a"]):
            with self.subTest(words=words), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(cli.main(["experimental-setup", "--setups", str(self.file), *words]), 2)
                self.assertIn("error: ", err.getvalue())
        self.assertFalse(self.file.exists())

    def test_an_appimage_does_not_build_a_lasting_environment_from_its_own_python(self):
        # Its Python lies at another path after every start, so the environment would stop working.
        spec, asked = {"python_min": [3, 11], "python_max": [3, 13]}, []

        def which(name):
            asked.append(name)
            return name if name == sys.executable else None
        with mock.patch.object(setup.lane.shutil, "which", which), mock.patch.object(setup.lane.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="3 12\n")):
            with mock.patch.dict(os.environ):
                os.environ.pop("APPIMAGE", None)
                self.assertEqual(setup.lane._python_for(spec, None), sys.executable)
                os.environ["APPIMAGE"] = "/home/me/Runner.AppImage"
                asked.clear()
                with self.assertRaisesRegex(RuntimeError, "needs Python 3.11 to 3.13"):
                    setup.lane._python_for(spec, None)
                self.assertEqual(asked, ["python3.13", "python3.12", "python3.11"])
                self.assertEqual(setup.lane._python_for(spec, sys.executable), sys.executable)  # when named by the user

    def test_the_desktop_app_knows_the_sentences_that_runner_really_prints(self):
        package = Path(setup.__file__).parent
        printed = "".join((package / name).read_text(encoding="utf-8") for name in
                          ("experimental_setup.py", "experimental_jobs.py", "public_harness.py", "endpoint_performance.py"))
        app = (package.parents[3] / "apps/desktop-runner/src-tauri/src/experiments.rs").read_text(encoding="utf-8")
        table = app[app.index("const SENTENCES"):app.index("];", app.index("const SENTENCES"))]
        starts = re.findall(r'\(\s*"([^"]+)",\s*"[^"]+",?\s*\)', table)
        self.assertGreater(len(starts), 30)
        self.assertEqual([start for start in starts if '"' + start not in printed and "not started: " + start not in printed], [])

    def test_the_command(self):
        def run(*more):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(["experimental-setup", "small-q4", "--setups", str(self.file), "--model-file", str(self.model),
                                 "--llama-server-path", str(self.server), "--context-tokens", "8192", *more])
            return code, out.getvalue(), err.getvalue()
        code, out, _err = run()
        self.assertEqual((code, json.loads(out)["setup"]), (0, "small-q4"))
        self.assertTrue(Path(json.loads(out)["setups_file"]).samefile(self.file))
        self.assertEqual(jobs.load_setups(self.file)["small-q4"]["server"]["gpu_layers"], 99)
        code, out, err = run()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("--replace", err)
        self.assertEqual(run("--replace")[0], 0)


class OnlyReadyTests(Files):
    """`experimental-worker --only-ready`: what is offered to the Hub, before every claim."""

    def setUp(self):
        super().setUp()
        self.prepared, self.checks, self.offers, self.settled = {"aiperf", "evalscope"}, [], [], []
        self.answer = None
        self.state, self.cache = self.work / "state", self.work / "cache"

        def verify(home, spec):
            self.checks.append(spec["name"])
            if spec["name"] not in self.prepared:
                raise setup.lane.HarnessError("the harness is not prepared; run prepare")
        for target, name, value in ((setup.lane, "verify_prepared", verify), (setup.lane, "machine_sample", lambda: {"system": "Linux"}),
                                    (setup.lane, "competing_benchmark", lambda servers=True: False)):
            patched = mock.patch.object(target, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    def claim(self, claim_id, offer):
        self.offers.append(offer)
        return self.answer

    left = None  # as jobs.Queue has it: nothing of a job is left running

    def settle(self, _job_id, _claim_id, action, reason, started=True):
        self.settled.append((action, reason, started))
        return True

    def once(self, usable=None):
        setups = jobs.load_setups(self.file)
        return jobs.work_once(self, setups, self.state, self.cache, lambda line: None, usable or setup.Usable(setups, self.cache))

    def prepare(self, *names):
        """What a finished preparation leaves, as far as the worker looks for changes."""
        self.prepared = set(names)
        for name in ("aiperf", "evalscope"):
            home = setup.lane.harness_home(setup.lane.harness_pins(setup.lane.load_pins(), name), self.cache)
            if name in names:
                home.mkdir(parents=True, exist_ok=True)
                (home / "ready.json").write_text("{}")
            elif home.exists():
                (home / "ready.json").unlink()

    def test_only_usable_work_is_offered(self):
        both, answers = ["endpoint-performance", "public-benchmark"], ["public-benchmark"]
        self.write()
        self.attach()
        self.assertEqual(self.once(), {"claimed": False})
        self.assertEqual(self.offers.pop(), {"types": both, "setups": ["small-q4"], "ready": ["small-q4"]})
        self.prepare("evalscope")
        self.assertEqual(self.once(), {"claimed": False})
        self.assertEqual(self.offers.pop(), {"types": answers, "setups": ["small-q4"], "ready": ["small-q4"]})
        self.prepare()
        self.assertEqual(self.once(), {"claimed": False, "status": "busy", "reason": "the harness is not prepared; run prepare"})
        self.assertEqual(self.offers.pop(), {"types": [], "setups": ["small-q4"], "ready": ["small-q4"]})
        self.prepare("aiperf", "evalscope")
        self.model.unlink()
        with mock.patch.object(jobs, "_saved_cuda_mask", side_effect=AssertionError("no setup is offered, so no card matters")):
            self.assertEqual(self.once(), {"claimed": False, "status": "busy", "reason": "the model file is not a GGUF file that can be read"})
        self.assertEqual(self.offers.pop(), {"types": both, "setups": [], "ready": []})

    def test_an_unknown_earlier_claim_gets_no_work_that_cannot_run(self):
        # The Hub answers a claim that it never saw with a fresh job.
        self.write()
        self.attach()
        self.prepare("evalscope")
        self.state.mkdir()
        (self.state / "claim.json").write_text(json.dumps({"claim_id": "a" * 32}))
        self.assertEqual(self.once(), {"claimed": False})  # nothing is ready for a claim from before
        self.assertEqual(self.once(), {"claimed": False})  # the next claim is a new one
        offer = {"types": ["public-benchmark"], "setups": ["small-q4"]}
        self.assertEqual(self.offers, [{**offer, "ready": []}, {**offer, "ready": ["small-q4"]}])

    def test_a_claimed_job_that_is_not_possible_now_goes_back_and_does_not_fail(self):
        self.write()
        examples = json.loads((Path(__file__).parent / "experimental_jobs_v1.examples.json").read_text(encoding="utf-8"))["valid"]
        speed = next(job for job in examples if job["type"] == "endpoint-performance")
        self.prepare("evalscope")
        why = "not started: this machine is not ready for this job"
        for job in ({**speed, "setup": "small-q4"}, {**examples[0], "setup": "gone"}):
            self.answer = {"job_id": "xjob-1234567", "job": job}
            with mock.patch.object(jobs, "run_job", side_effect=AssertionError("started")):
                self.assertEqual({key: value for key, value in self.once().items() if key in ("status", "reason")}, {"status": "released", "reason": why})
            self.assertEqual(self.settled.pop(), ("release", why, False))
            self.assertFalse((self.state / "claim.json").exists() or (self.state / "xjob-1234567/failed.json").exists())
            (self.state / "xjob-1234567/job.json").unlink()

    def test_a_job_that_went_back_is_not_tied_to_the_graphics_cards_of_that_moment(self):
        self.write()
        examples = json.loads((Path(__file__).parent / "experimental_jobs_v1.examples.json").read_text(encoding="utf-8"))["valid"]
        self.answer = {"job_id": "xjob-1234567", "job": {**examples[0], "setup": "small-q4"}}
        self.complete = lambda _job_id, _claim_id, _report: True
        seen = []

        def run(*_unused):
            seen.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
            return {"state": "complete"}
        with mock.patch.object(jobs, "run_job", run), mock.patch.object(jobs, "_kept_alive", lambda *_unused: contextlib.nullcontext()):
            self.prepare()
            with mock.patch.object(jobs, "_saved_cuda_mask", return_value="GPU-a"):
                self.assertEqual(self.once()["status"], "released")
            self.prepare("evalscope")
            with mock.patch.object(jobs, "_saved_cuda_mask", return_value="GPU-b"):
                self.assertEqual(self.once()["status"], "completed")
        self.assertEqual(seen, ["GPU-b"])

    def test_a_finished_result_is_sent_even_if_nothing_could_run_now(self):
        self.write()
        self.prepare()
        examples = json.loads((Path(__file__).parent / "experimental_jobs_v1.examples.json").read_text(encoding="utf-8"))["valid"]
        self.answer = {"job_id": "xjob-1234567", "job": {**examples[0], "setup": "small-q4"}}
        (self.state / "xjob-1234567").mkdir(parents=True)
        (self.state / "xjob-1234567/result.json").write_text('{"state": "complete"}')
        sent = []
        self.complete = lambda job_id, claim_id, report: sent.append(report) or True
        with mock.patch.object(jobs, "_kept_alive", lambda *_unused: contextlib.nullcontext()):
            self.assertEqual(self.once()["status"], "completed")
        self.assertEqual(sent, [{"state": "complete"}])

    def test_with_too_many_setups_none_is_offered_and_none_is_left_out_in_silence(self):
        both = ["endpoint-performance", "public-benchmark"]
        self.fill(64)
        names = sorted(jobs.load_setups(self.file))
        self.attach()  # with --only-ready it is not offered, so 64 are left
        self.assertEqual(self.once(), {"claimed": False})
        self.assertEqual(self.offers.pop(), {"types": both, "setups": names, "ready": names})
        for only_ready in (True, False):
            with self.subTest(only_ready=only_ready):
                if only_ready:
                    setups = jobs.load_setups(self.file)
                    self.file.write_text(json.dumps({"setups": {**setups, "one-more": setups["filled-00"]}}))
                setups = jobs.load_setups(self.file)
                usable = setup.Usable(setups, self.cache) if only_ready else None
                again = lambda: jobs.work_once(self, setups, self.state, self.cache, lambda line: None, usable)  # noqa: E731
                self.answer = None
                with mock.patch.object(jobs, "_saved_cuda_mask", side_effect=AssertionError("no setup is offered, so no card matters")):
                    self.assertEqual(again(), {"claimed": False, "status": "busy", "reason": jobs.TOO_MANY})
                self.assertEqual(self.offers.pop(), {"types": both, "setups": [], "ready": []})
                self.assertFalse((self.state / "claim.json").exists())
                # An earlier claim is finished as before, with a setup from the long file.
                examples = json.loads((Path(__file__).parent / "experimental_jobs_v1.examples.json").read_text(encoding="utf-8"))["valid"]
                self.answer, sent, started = {"job_id": "xjob-%07d" % only_ready, "job": {**examples[0], "setup": "filled-63"}}, [], []
                self.complete = lambda _job_id, _claim_id, report: sent.append(report) or True  # noqa: B023
                (self.state / "claim.json").write_text(json.dumps({"claim_id": "c" * 32}))
                with mock.patch.object(jobs, "_kept_alive", lambda *_unused: contextlib.nullcontext()), \
                        mock.patch.object(jobs, "run_job", lambda job, *_unused: started.append(job["setup"]) or {"state": "complete"}):  # noqa: B023
                    self.assertEqual(again()["status"], "completed")
                self.assertEqual((started, sent, self.offers.pop()), (["filled-63"], [{"state": "complete"}], {"types": both, "setups": [], "ready": []}))

    def test_an_idle_worker_does_not_read_every_file_again(self):
        self.write()
        self.prepare("aiperf", "evalscope")
        usable = setup.Usable(jobs.load_setups(self.file), self.cache)
        for _ in range(3):
            self.once(usable)
        self.assertEqual(sorted(self.checks), ["aiperf", "evalscope"])
        self.prepare("evalscope")  # changed under the running worker
        self.once(usable)
        self.assertEqual(self.offers[-1]["types"], ["public-benchmark"])
        self.prepare("aiperf", "evalscope")
        self.prepared.remove("aiperf")  # its record is there, but its files are damaged
        for _ in range(2):
            self.once(usable)
            self.assertEqual(self.offers[-1]["types"], ["public-benchmark"])

    def test_the_command_starts_only_if_something_can_run(self):
        self.write()

        def start(*more):
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"INFERGRADE_HARNESS_CACHE_DIR": str(self.cache)}), mock.patch.object(jobs, "Queue", return_value=self), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                code = cli.main(["experimental-worker", *(more or ("--only-ready",)), "--once", "--setups", str(self.file), "--state", str(self.state), "--api-url", "https://hub.invalid"])
            return code, err.getvalue()
        self.prepare()
        code, err = start()
        self.assertEqual((code, self.offers), (2, []))
        self.assertIn("the harness is not prepared", err)
        self.state.mkdir(exist_ok=True)  # an earlier claim may have a result to send
        (self.state / "claim.json").write_text(json.dumps({"claim_id": "b" * 32}))
        self.assertEqual(start()[0], 3)
        self.assertEqual(self.offers.pop()["types"], [])
        self.prepare("aiperf", "evalscope")
        self.assertEqual((start()[0], self.offers.pop()["ready"]), (0, ["small-q4"]))
        self.fill(65)
        for mode in ("--only-ready", "--poll-seconds=1"):  # the second is the worker without --only-ready
            code, err = start(mode)
            self.assertEqual((code, self.offers), (2, []))
            self.assertIn(jobs.TOO_MANY, err)
            (self.state / "claim.json").write_text(json.dumps({"claim_id": "b" * 32}))
            self.assertEqual((start(mode)[0], self.offers.pop()["setups"]), (3, []))


if __name__ == "__main__":
    unittest.main()
