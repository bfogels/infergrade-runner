"""The experimental public benchmark lane, with a stand-in server and a stand-in harness.

test_public_harness_real.py repeats the important paths with the real EvalScope.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import argparse
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error

from infergrade import cli
from infergrade import public_harness as lane
from infergrade import public_harness_escalate
from infergrade import public_harness_queue
from infergrade import public_harness_evidence
import own_python

REAL_WRITE = lane.write_json_atomic
FAKE_SERVER = Path(__file__).with_name("fake_llama_server.py")
DIGEST = "0" * 64
# Answers the same command line as EvalScope and writes the same log layout.
FAKE_HARNESS = r'''#!%s
import json, os, sys, time, urllib.request, urllib.error
from pathlib import Path
arg = lambda n: sys.argv[sys.argv.index(n) + 1]
assert sys.argv[1:5] == ["-I", "-m", "evalscope.cli.cli", "eval"]
assert os.environ["HF_HUB_OFFLINE"] == "1" and "SECRET_TOKEN" not in os.environ
work, name = Path(arg("--work-dir")), arg("--datasets")
if Path(sys.argv[0]).with_name("slow").exists(): time.sleep(1)
if Path(sys.argv[0]).with_name("stuck").exists(): time.sleep(60)
settings = work / "configs/task_config.yaml"  # EvalScope refuses to go on without the settings that it saves just before the first question
if "--use-cache" in sys.argv and not settings.exists(): sys.exit("Cannot reuse cache: previous=unknown")
settings.parent.mkdir(parents=True, exist_ok=True); settings.write_text("saved")
rows = [json.loads(l) for l in (Path(json.loads(arg("--dataset-args"))[name]["local_path"]) / "default_train.jsonl").read_text().splitlines()]
files = [work / kind / arg("--model-id") / (name + "_default.jsonl") for kind in ("predictions", "reviews")]
for f in files: f.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(l)["index"] for l in files[0].read_text().split("\n") if l} if files[0].exists() else set()
if done: assert "--use-cache" in sys.argv
for i, row in enumerate(rows):
    if i in done: continue
    settings = json.loads(arg("--generation-config")); extra = settings.pop("extra_body")
    body = dict(model="m", messages=[{"role": "user", "content": row["prompt"]}], **settings, **extra)
    try:
        r = json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(
            arg("--api-url") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})))
    except urllib.error.HTTPError as e:  # what EvalScope does with some 400 replies
        r = {"choices": [{"finish_reason": "model_length", "message": {"content": e.read().decode()}}]}
    c = r["choices"][0]; m = c["message"]; content = m["content"]
    if m.get("reasoning_content"): content = [{"type": "reasoning", "reasoning": "hidden"}, {"type": "text", "text": content}]
    u = r.get("usage"); out = {"id": r.get("id"), "model": r.get("model"), "usage": u and {"input_tokens": 5, "output_tokens": u["completion_tokens"]}, "time": 0.1, "error": None,
           "choices": [{"message": {"content": content}, "stop_reason": {"length": "max_tokens"}.get(c["finish_reason"], c["finish_reason"])}]}
    with files[0].open("a") as f: f.write(json.dumps({"index": i, "model_output": out, "metadata": row,
        "messages": [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": content}]}, ensure_ascii=False) + "\n")
if Path(sys.argv[0]).with_name("fail").exists(): sys.exit(1)
saved = {p["index"]: p for p in map(json.loads, files[0].read_text().strip("\n").split("\n"))}
marker = Path(sys.argv[0]).with_name("ungraded")  # the places of replies that the grader could not grade
ungraded = json.loads(marker.read_text()) if marker.exists() else []
files[1].write_text("".join(json.dumps({"index": i, "messages": saved[i]["messages"], "sample_score": {"sample_metadata": row, "score": {
    "status": "failed" if i in ungraded else "success", "value": {"prompt_level_loose": float(i %% 3 == 0), "prompt_level_strict": float(i %% 5 == 0)}}}}) + "\n"
    for i, row in enumerate(rows)))
if Path(sys.argv[0]).with_name("twice").exists():  # one reply is in the log twice
    with files[0].open("a") as f: f.write(json.dumps(saved[0], ensure_ascii=False) + "\n")
'''


def make_request(work, **behavior):
    model = work / "model.gguf"
    model.write_text(json.dumps(behavior))
    binary = work / "ig-test-server"  # A real benchmark must not mistake this fixture for a model server.
    binary.write_text("#!%s\n" % own_python.LINE + FAKE_SERVER.read_text())
    binary.chmod(0o755)

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return {"request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1",
            "model": {"label": "stand-in", "path": str(model), "sha256": sha(model)},
            "server": {"mode": "managed", "binary": str(binary), "binary_sha256": sha(binary),
                       "context_tokens": 4096, "gpu_layers": 10},
            "limits": {"output_tokens_per_item": 256, "total_output_tokens": 100000,
                       "wall_seconds": 120, "request_timeout_seconds": 30}}


class DesktopPythonTests(unittest.TestCase):
    def test_both_installers_build_from_a_private_copy_of_the_desktop_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            runtime = root / "Runner.app/Contents/Resources/python-runtime"
            (runtime / "bin").mkdir(parents=True)
            python = runtime / "bin/python3.12"
            python.write_text("interpreter")
            (runtime / "infergrade-python-runtime-receipt.json").write_text("{}")
            (runtime / "lib").mkdir()
            lock = root / "lock"
            lock.write_text("")
            for installer in ("uv", None):
                slot = root / (installer or "stdlib")
                slot.mkdir()
                with mock.patch.object(lane.shutil, "which", return_value=installer), mock.patch.object(lane, "_sign_ad_hoc"), \
                        mock.patch.object(lane, "run_patiently", return_value=subprocess.CompletedProcess([], 0)) as run:
                    lane._build_environment(slot, {}, str(python), lock, {})
                command = run.call_args_list[0].args[0]
                selected = Path(command[command.index("--python") + 1] if installer else command[0])
                self.assertIn(slot, selected.parents)
                self.assertEqual(selected.read_bytes(), python.read_bytes())
                (selected.parent.parent / "lib/cache").touch()
                self.assertFalse((runtime / "lib/cache").exists())

    def test_external_python_stays_in_place(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(lane.shutil, "which", return_value=None), \
                mock.patch.object(lane, "run_patiently", return_value=subprocess.CompletedProcess([], 0)) as run:
            home = Path(directory)
            lock = home / "lock"
            lock.touch()
            python = str(home / "external/bin/python")
            lane._build_environment(home, {}, python, lock, {})
            self.assertEqual(run.call_args_list[0].args[0][0], python)
            self.assertFalse((home / "python-runtime").exists())

    @unittest.skipUnless(os.name == "posix", "stand-in interpreters are shell scripts")
    def test_a_server_on_ubuntu_22_uses_runners_own_python_and_needs_no_other(self):
        from infergrade import capability_index as index
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def interpreter(rel, version):
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("#!/bin/sh\necho %s\n" % version)
                path.chmod(0o755)
                return str(path)

            old = interpreter("system/python3", "3 10")
            interpreter("system/python3.10", "3 10")
            own = interpreter("release/python-env/bin/python", "3 12")
            spec = {"python_min": [3, 11], "python_max": [3, 13]}
            with mock.patch.dict(os.environ, {"PATH": str(root / "system")}), mock.patch.object(lane.sys, "executable", own):
                os.environ.pop("APPIMAGE", None)
                self.assertEqual(lane._python_for(spec, None), own)
                self.assertIsNone(index.harness_python_problem({"evalscope", "inspect"}, None, root / "cache"))
                with self.assertRaisesRegex(lane.HarnessError, "needs Python 3.11 to 3.13"):
                    lane._python_for(spec, old)  # --python is taken at its word
                lane.sys.executable = old  # as the installer left it before: the distribution's Python, and nothing else
                with self.assertRaisesRegex(lane.HarnessError, "needs Python 3.11 to 3.13"):
                    lane._python_for(spec, None)
                newer = interpreter("system/python3.11", "3 11")
                self.assertEqual(lane._python_for(spec, None), newer)
                self.assertEqual(lane._python_for(spec, own), own)

    def test_probes_do_not_write_bytecode_when_python_ignores_the_environment(self):
        from infergrade import capability_index as index
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(lane.shutil, "which", side_effect=lambda name: None if name == "uv" else name), \
                mock.patch.object(lane.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "3 12")) as run:
            self.assertIsNone(index.harness_python_problem({"evalscope"}, None, Path(directory)))
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                self.assertIn("-B", call.args[0])


class PrivatePythonSignatureTests(unittest.TestCase):
    """The programs in the private copy of the signed app's Python are signed again, so that macOS lets them load packages that the app's team did not sign."""

    HARDENED = "CodeDirectory v=20500 size=1 flags=0x10000(runtime) hashes=1+2 location=embedded\nTeamIdentifier=ABCDE12345\n"
    AD_HOC = "CodeDirectory v=20400 size=1 flags=0x2(adhoc) hashes=1+2 location=embedded\nSignature=adhoc\nTeamIdentifier=not set\n"
    SIGNED_APP = os.environ.get("INFERGRADE_TEST_SIGNED_APP")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.app = self.root / "Runner.app/Contents/Resources/python-runtime"
        for rel, content in (("bin/python3.12", b"\xcf\xfa\xed\xfeprogram"), ("bin/python", b"\xcf\xfa\xed\xfeprogram"), ("bin/pip", b"#!/bin/sh"),
                             ("lib/libpython3.12.dylib", b"\xcf\xfa\xed\xfelibrary"), ("infergrade-python-runtime-receipt.json", b"{}")):
            (self.app / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.app / rel).write_bytes(content)
        (self.app / "bin/python3").symlink_to("python3.12")
        self.lock = self.root / "lock"
        self.lock.touch()
        self.calls, self.shown, self.fails = [], self.AD_HOC, None

    def answer(self, command, **options):
        """Stands in for codesign and for the two installers, in the order that they are started."""
        self.calls.append(command)
        failed = self.fails is not None and self.fails in command
        return subprocess.CompletedProcess(command, int(failed), "", "no room" if failed else self.shown if "-dv" in command else "")

    def build(self, system="darwin", python=None, uv=None):
        slot = Path(tempfile.mkdtemp(prefix="install-", dir=str(self.root)))
        with mock.patch.object(lane.sys, "platform", system), mock.patch.object(lane.shutil, "which", return_value=uv), \
                mock.patch.object(lane.subprocess, "run", side_effect=self.answer):
            try:
                lane._build_environment(slot, {}, str(python or self.app / "bin/python3.12"), self.lock, {})
            finally:
                self.signing = [command for command in self.calls if command[0] == "/usr/bin/codesign"]
        return slot / "python-runtime"

    def test_every_program_of_the_copy_is_signed_and_checked_before_the_environment_is_made(self):
        (self.app / "bin/python3.12").chmod(0o555)
        for uv in (None, "/opt/uv"):
            with self.subTest(uv=uv):
                self.calls = []
                private = self.build(uv=uv)
                programs = [str(private / "bin" / name) for name in ("python", "python3.12")]  # not the link, the script or the library
                self.assertEqual(self.signing, [["/usr/bin/codesign", *words, name] for name in programs
                                                for words in (["--force", "--sign", "-"], ["--verify", "--strict"], ["-dv", "--verbose=4"])])
                self.assertEqual(self.calls[:len(self.signing)], self.signing)
                self.assertIn("venv", self.calls[len(self.signing)])
                self.assertTrue(os.stat(programs[1]).st_mode & 0o200)
        self.assertFalse(os.stat(self.app / "bin/python3.12").st_mode & 0o200)  # the app itself is as it was

    def test_nothing_is_signed_for_another_python_or_on_linux(self):
        self.build(python=self.root / "opt/bin/python3.12")
        self.assertEqual(self.signing, [])
        self.build(system="linux")
        self.assertEqual(self.signing, [])
        self.assertEqual(len(self.calls), 4)

    def test_a_copy_that_cannot_be_signed_is_refused_in_a_sentence_and_no_environment_is_made(self):
        for case, shown, fails, words in (
                ("signing fails", self.AD_HOC, "--force", "could not be signed for the benchmark tools: no room"),
                ("the check fails", self.AD_HOC, "--verify", "could not be signed for the benchmark tools: no room"),
                ("still hardened", self.HARDENED, None, "kept a signature that keeps it from loading the benchmark tools: python"),
                ("hardened and ad hoc", self.AD_HOC.replace("0x2(adhoc)", "0x10002(adhoc,runtime)"), None, "kept a signature"),
                ("a Team ID", self.AD_HOC.replace("not set", "ABCDE12345"), None, "kept a signature"),
                ("nothing shown", "", None, "kept a signature")):
            with self.subTest(case=case):
                self.calls, self.shown, self.fails = [], shown, fails
                with self.assertRaisesRegex(lane.HarnessError, words):
                    self.build()
                self.assertEqual(self.calls, self.signing)
        with mock.patch.object(lane, "_CODESIGN", str(self.root / "no-codesign")), \
                self.assertRaisesRegex(lane.HarnessError, "no-codesign, which is part of macOS, and it could not be started"):
            lane._sign_ad_hoc(self.app)
        for name in ("python", "python3.12"):
            (self.app / "bin" / name).write_bytes(b"#!/bin/sh")
        with self.assertRaisesRegex(lane.HarnessError, "holds no program that macOS can sign"):
            self.build()

    @unittest.skipUnless(sys.platform == "darwin", "codesign is part of macOS")
    def test_a_real_hardened_program_is_ad_hoc_afterwards_and_still_runs(self):
        runtime = self.root / "real"
        (runtime / "bin").mkdir(parents=True)
        program = runtime / "bin/echo"
        shutil.copyfile("/bin/echo", program)
        program.chmod(0o700)
        subprocess.run(["/usr/bin/codesign", "--force", "--options", "runtime", "--sign", "-", str(program)], check=True, capture_output=True)
        program.chmod(0o500)
        self.assertRegex(lane._codesign("-dv", "--verbose=4", str(program)), r"flags=0x\w+\(adhoc,runtime\)")
        lane._sign_ad_hoc(runtime)
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(program)], check=True, capture_output=True)
        self.assertIn("flags=0x2(adhoc)", lane._codesign("-dv", "--verbose=4", str(program)))
        self.assertEqual(subprocess.run([str(program), "runs"], capture_output=True, text=True).stdout, "runs\n")

    @unittest.skipUnless(sys.platform == "darwin" and SIGNED_APP, "set INFERGRADE_TEST_SIGNED_APP to a Developer ID signed InferGrade Runner.app. This also downloads two small packages from PyPI")
    def test_an_environment_from_a_developer_id_signed_app_loads_a_compiled_package(self):
        app = Path(self.SIGNED_APP) / "Contents/Resources/python-runtime"
        self.assertRegex(lane._codesign("-dv", "--verbose=4", str(app / "bin/python3.12")), r"flags=0x\w+\(runtime\)[\s\S]*TeamIdentifier=(?!not set)")
        spec = lane.harness_pins(lane.load_pins(), "evalscope")
        locked = (lane._resources() / spec["lock_file"]).read_text(encoding="utf-8")
        self.lock.write_text("".join(lane._lock_entry(locked, name) for name in ("pydantic-core", "typing-extensions")), encoding="utf-8")
        env = {key: value for key, value in os.environ.items() if not key.startswith(("PIP_", "UV_", "PYTHON"))}
        load = "import ssl, sqlite3, ctypes, pydantic_core._pydantic_core as core; print(core.__version__)"

        def loads(slot):
            slot.mkdir()
            lane._build_environment(slot, {}, str(app / "bin/python3.12"), self.lock, env)
            return subprocess.run([str(slot / "venv/bin/python"), "-I", "-B", "-c", load], capture_output=True, text=True)

        with mock.patch.object(lane, "_sign_ad_hoc"):
            self.assertIn("different Team IDs", loads(self.root / "as-signed").stderr)
        done = loads(self.root / "signed-again")
        self.assertEqual(done.returncode, 0, done.stderr)
        subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", self.SIGNED_APP], check=True, capture_output=True)  # the app is untouched


class LeashTests(unittest.TestCase):
    def test_supervisor_ignores_the_environment_without_writing_into_the_signed_app(self):
        probe = "import sys; print(sys.flags.isolated, int(sys.dont_write_bytecode))"
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(lane, "_LEASH", probe):
            work = Path(directory)
            log = work / "flags.log"
            with lane.leashed([], os.environ, log, work) as process:
                self.assertEqual(process.wait(timeout=10), 0)
            self.assertEqual(log.read_text().strip(), "1 1")


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.request = {
            "request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1",
            "model": {"label": "m", "path": "/m.gguf", "sha256": DIGEST},
            "server": {"mode": "managed", "binary": "/s", "binary_sha256": DIGEST, "context_tokens": 8192, "gpu_layers": 99},
            "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 60000, "wall_seconds": 3600, "request_timeout_seconds": 600}}

    def test_accepts_managed_and_attached(self):
        lane.validate_request(self.request)
        self.request.update(model={"label": "m"}, server={"mode": "attach", "url": "http://127.0.0.1:8000/v1", "model_name": "org/m"})
        lane.validate_request(self.request)

    def test_every_unknown_missing_or_mistyped_field_is_refused(self):
        for path in ((), ("model",), ("server",), ("limits",)):
            for change in ("unknown", "missing", "mistyped"):
                request = copy.deepcopy(self.request)
                node = request
                for key in path:
                    node = node[key]
                first = sorted(k for k in node if k != "mode")[0]
                if change == "unknown":
                    node["simulate"] = True
                elif change == "missing":
                    del node[first]
                else:
                    node[first] = [1]
                with self.subTest(path=path, change=change), self.assertRaises(lane.HarnessError):
                    lane.validate_request(request)

    def test_values_outside_the_contract_are_refused(self):
        for path, value in ((("protocol",), "custom"), (("panel",), "../x"), (("model", "label"), "a/b"), (("model", "sha256"), "A" * 64),
                            (("limits", "wall_seconds"), 0), (("limits", "wall_seconds"), True), (("server", "gpu_layers"), -1), (("model", "path"), "/m-00001-of-00003.gguf"),
                            (("server", "mode"), "simulate"), (("request_version",), "v0")):
            request = copy.deepcopy(self.request)
            node = request
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(lane.HarnessError):
                lane.validate_request(request)

    def test_the_recommended_sampler_needs_a_fixed_source_and_known_settings(self):
        source = "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40)
        good = dict(self.request, protocol="reference_v1", sampler={"source": source, "settings": {"temperature": 0.6, "top_k": 20}})
        chosen = lane.sampler(lane.validate_request(good))
        self.assertEqual((chosen["temperature"], chosen["top_k"], chosen["top_p"], chosen["repeat_penalty"]), (0.6, 20, 1.0, 1.0))
        self.assertEqual(lane.generation_config(good)["extra_body"]["samplers"][-1], "temperature")
        self.assertEqual(lane.generation_config(self.request)["extra_body"]["samplers"], ["temperature"])
        self.assertTrue(lane.generation_config(good)["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        for change in ({"source": source.replace("a" * 40, "main")}, {"settings": {"top_k": 20}}, {"settings": {"temperature": 3.0}},
                       {"settings": {"temperature": 0.6, "grammar": 1}}, {"settings": {"temperature": True}},
                       {"settings": {"temperature": 0.6, "top_p": 0.9995}}):
            with self.subTest(change), self.assertRaises(lane.HarnessError):
                lane.validate_request(dict(good, sampler=dict(good["sampler"], **change)))
        with self.assertRaisesRegex(lane.HarnessError, "required for reference_v1"):
            lane.validate_request(dict(self.request, protocol="reference_v1"))
        with self.assertRaisesRegex(lane.HarnessError, "not allowed otherwise"):
            lane.validate_request(dict(self.request, sampler=good["sampler"]))

    def test_a_seed_is_only_for_answers_drawn_at_random(self):
        sampler = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        drawn = dict(self.request, protocol="reference_v1", sampler=sampler)
        self.assertEqual([lane.generation_config(lane.validate_request(request))["seed"] for request in (self.request, drawn, dict(drawn, seed=7), dict(drawn, seed=lane.MAX_SEED))],
                         [1, 1, 7, lane.MAX_SEED])
        for seed in (0, -1, lane.MAX_SEED + 1, 2**32 - 1, True, 1.0, "1", None):
            with self.subTest(seed), self.assertRaisesRegex(lane.HarnessError, "seed must be"):
                lane.validate_request(dict(drawn, seed=seed))
        for request in (dict(self.request, seed=1), dict(drawn, sampler=dict(sampler, settings={"temperature": 0.0}), seed=2)):
            with self.assertRaisesRegex(lane.HarnessError, "seed is only for reference_v1"):
                lane.validate_request(request)

    def test_the_default_protocol_is_the_reference_one_without_any_thinking_switch(self):
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6, "top_k": 20}}
        self.assertEqual({name: lane.THINKING_REQUESTED[protocol["thinking"]] for name, protocol in lane.PROTOCOLS.items()},
                         {"paired_v1": "off", "reference_v1": "on", "default_v1": "no_switch_sent"})
        default, reference = (lane.generation_config(lane.validate_request(dict(self.request, protocol=protocol, sampler=quoted, seed=7)))
                              for protocol in ("default_v1", "reference_v1"))
        self.assertNotIn("chat_template_kwargs", default["extra_body"])
        self.assertNotIn("enable_thinking", json.dumps(default))
        self.assertEqual(reference["extra_body"].pop("chat_template_kwargs"), {"enable_thinking": True})
        self.assertEqual(default, reference, "the switch is the only difference")
        self.assertEqual(lane.generation_config(self.request)["extra_body"]["chat_template_kwargs"], {"enable_thinking": False})
        asked = dict(self.request, protocol="default_v1", sampler=quoted)
        for change, message in (({"sampler": None}, "sampler"), ({"thinking": True}, "thinking must be str"), ({"thinking": "on"}, "thinking can only be off"), ({"thinking": "off", "protocol": "default_v1"}, "thinking can only be off"), ({"chat_template_kwargs": {}}, "unknown fields"),
                                ({"sampler": dict(quoted, settings={"temperature": 0.0}), "seed": 2}, "seed is only for"),
                                ({"sampler": dict(quoted, source="https://example.com/card")}, "fixed revision")):
            with self.subTest(change), self.assertRaisesRegex(lane.HarnessError, message):
                lane.validate_request(dict(asked, **change))
        with self.assertRaisesRegex(lane.HarnessError, "required for reference_v1 and default_v1"):
            lane.validate_request(dict(self.request, protocol="default_v1"))

    def test_attach_is_loopback_http_only(self):
        for url in ("http://example.com:8000/v1", "https://127.0.0.1:8000/v1", "http://127.0.0.1/v1", "http://u:p@127.0.0.1:1/v1",
                    "http://10.0.0.2:8000/v1", "http://[::1]:8000/v1", "http://127.0.0.1:8000/v1?key=x"):
            request = dict(self.request, model={"label": "m"}, server={"mode": "attach", "url": url, "model_name": "m"})
            with self.subTest(url), self.assertRaisesRegex(lane.HarnessError, "loopback"):
                lane.validate_request(request)


class PinTests(unittest.TestCase):
    def test_pins_and_lock_agree(self):
        pins = lane.load_pins()
        for name in pins["harnesses"]:
            spec = lane.harness_pins(pins, name)
            lock = lane._resources() / spec["lock_file"]
            self.assertEqual(lane._sha256_file(lock), spec["lock_sha256"])
            for package in spec["packages"]:
                self.assertIn("%s==%s " % (package["name"].replace("_", "-"), package["version"]), lock.read_text())
            urls = [item["url"] for item in spec.get("nltk_data", [])] + [s["base_url"] for s in spec["scorers"].values()]
            for url in urls:
                self.assertRegex(url, r"^https://(raw\.githubusercontent\.com/[^/]+/[^/]+|huggingface\.co/datasets/[^/]+/[^/]+/resolve)/[0-9a-f]{40}/")
            for pin in spec.get("datasets", {}).values():
                self.assertRegex(pin["revision"], r"\A[0-9a-f]{40}\Z")

    def test_changing_one_harness_does_not_move_the_other(self):
        pins = lane.load_pins()
        before = {name: lane.harness_home(lane.harness_pins(pins, name), Path("/c")) for name in pins["harnesses"]}
        pins["harnesses"]["inspect"]["lock_sha256"] = "changed"
        after = {name: lane.harness_home(lane.harness_pins(pins, name), Path("/c")) for name in pins["harnesses"]}
        self.assertEqual(before["evalscope"], after["evalscope"])
        self.assertNotEqual(before["inspect"], after["inspect"])
        with self.assertRaisesRegex(lane.HarnessError, "unknown harness"):
            lane.harness_pins(pins, "other")

    def test_every_panel_is_complete_and_balanced(self):
        panels = lane.list_panels()
        # The bins of MRCR are checked in test_mrcr.py.
        self.assertEqual({name: len(panel["item_ids"]) for name, panel in panels.items() if "needles" not in panel},
                         {"ifbench-30-v1": 30, "mmlu-pro-28-v1": 28, "bbeh-mini-46-v1": 46, "super-gpqa-26-v1": 26, "mrcr-2needle-12-v1": 12,
                          "bfcl-multi-turn-40-v1": 40, "scicode-6-v1": 6, "scicode-59-v1": 59,
                          "bfcl-single-turn-40-v1": 40, "bfcl-single-turn-120-v1": 120, "bfcl-single-turn-360-v1": 359,
                          "mmlu-pro-compare-350-v1": 350, "mmlu-pro-compare-700-v1": 700, "mmlu-pro-compare-1000-v1": 1000,
                          "longbench-v2-docs-24-v1": 24, "longbench-v2-docs-88-v1": 88, "ifbench-300-v1": 300, "bbeh-mini-460-v1": 460,
                          "ifbench-100-v1": 100, "bbeh-mini-115-v1": 115, "bbeh-mini-23-v1": 23, "mmlu-pro-compare-200-v1": 200, "scicode-20-v1": 20,
                          "livecodebench-v6-30-v1": 30, "livecodebench-v6-90-v1": 90, "livecodebench-v6-168-v1": 168,
                          "tau2-retail-12-v1": 12, "tau2-retail-36-v1": 36, "tau2-retail-114-v1": 114,
                          "gpqa-diamond-50-v1": 50, "gpqa-diamond-100-v1": 100, "gpqa-diamond-198-v1": 198,
                          # The batches of the capability index (capability_index_batches): each a stretch of its benchmark's fixed order.
                          "gpqa-diamond-batch-2-v1": 50, "gpqa-diamond-batch-3-v1": 50, "gpqa-diamond-batch-4-v1": 48,
                          **{"mmlu-pro-compare-batch-%d-v1" % number: 50 for number in range(1, 5)}, "mmlu-pro-compare-batches-1-2-v1": 100,
                          **{"ifbench-batch-%d-v1" % number: 30 for number in range(2, 11)}, "ifbench-batches-1-3-v1": 90,
                          **{"livecodebench-v6-batch-%d-v1" % number: 30 for number in range(2, 6)}, "livecodebench-v6-batch-6-v1": 18,
                          **{"tau2-retail-batch-%d-v1" % number: 12 for number in range(2, 10)}, "tau2-retail-batch-10-v1": 6,
                          "automation-bench-12-v1": 12, "automation-bench-30-v1": 30, "automation-bench-102-v1": 102})
        pins = lane.load_pins()
        for name, panel in panels.items():
            self.assertIn(panel["benchmark"], lane.METRICS)
            if panel["harness"] != "inspect" or panel["benchmark"] in lane._OWN:
                continue
            if "compare" not in name and panel["benchmark"] != "gpqa_diamond":  # GPQA Diamond's three domains are of unequal size
                self.assertEqual({panel["strata"].count(stratum) for stratum in panel["strata"]}, {{"bbeh-mini-460-v1": 20, "bbeh-mini-115-v1": 5, "bbeh-mini-23-v1": 1}.get(name, 2)})
            repeated = 1 if name == "bbeh-mini-460-v1" else 0  # upstream asks one question twice, with two answer keys
            self.assertEqual([len(set(panel[key])) for key in ("item_sha256", "sent_sha256")], [len(panel["item_ids"]), len(panel["item_ids"]) - repeated])
            if "file" in panel["dataset"]:  # a file that Runner fetches itself, pinned where it is fetched from
                self.assertEqual(pins["scorers"][panel["benchmark"]]["files"][panel["dataset"]["file"]], {key: lane.data_pin(panel)[key] for key in ("sha256", "size_bytes")})
                continue
            pinned = pins["harnesses"]["inspect"]["datasets"][panel["dataset"]["repository"]]
            self.assertEqual(pinned["revision"], panel["dataset"]["revision"])

    def test_panel_follows_its_written_rule(self):
        panel = lane.load_panel("ifbench-30-v1")
        keys = [str(number) for number in range(panel["dataset"]["rows"])]
        chosen = sorted(keys, key=lambda k: hashlib.sha256(("ifbench-30-v1:" + k).encode()).hexdigest())[:30]
        self.assertEqual(panel["item_ids"], sorted(chosen, key=int))

    def test_the_complete_sets_hold_every_item_once_and_agree_with_their_screens(self):
        for whole, screen in (("ifbench-300-v1", "ifbench-30-v1"), ("bbeh-mini-460-v1", "bbeh-mini-46-v1")):
            whole, screen = lane.load_panel(whole), lane.load_panel(screen)
            self.assertEqual(len(whole["item_ids"]), whole["dataset"]["rows"])
            self.assertEqual({key: whole[key] for key in whole if key not in ("panel_id", "selection_rule", "item_ids", "strata", "item_sha256", "sent_sha256", "rows_sha256")},
                             {key: screen[key] for key in screen if key not in ("panel_id", "selection_rule", "item_ids", "strata", "item_sha256", "sent_sha256", "rows_sha256")})
            places = [whole["item_ids"].index(item) for item in screen["item_ids"]]
            for key in ("strata", "item_sha256", "sent_sha256"):
                self.assertEqual([whole[key][place] for place in places] if key in whole else None, screen.get(key))
        self.assertEqual(lane.load_panel("ifbench-300-v1")["item_ids"], [str(number) for number in range(300)])
        # A screen's items are in the complete set, so they are no second, independent evidence. MMLU-Pro's are not.
        self.assertFalse(set(lane.load_panel("mmlu-pro-compare-1000-v1")["item_ids"]) & set(lane.load_panel("mmlu-pro-28-v1")["item_ids"]))

    def test_changed_rows_are_refused(self):
        rows = [{"key": "0", "prompt": "a"}, {"key": "1", "prompt": "b"}]
        panel = {"benchmark": "ifbench", "dataset": {"rows": 2}, "item_ids": ["1"], "rows_sha256": hashlib.sha256(lane._canonical_row(rows[1]).encode()).hexdigest()}
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        self.assertEqual(lane.panel_rows(panel, data), [rows[1]])
        for changed in (data.replace(b'"b"', b'"c"'), data + data, data.replace(b'"1"', b'"9"')):
            with self.assertRaises(lane.HarnessError):
                lane.panel_rows(panel, changed)

    def test_no_infergrade_prompt_parser_or_scorer_can_reach_a_scored_path(self):
        tree = ast.parse(Path(lane.__file__).read_text(encoding="utf-8"))
        used = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("infergrade")}
        used |= {a.name for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names if a.name.startswith("infergrade")}
        self.assertEqual({a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == "infergrade"
                          for a in node.names}, {"__version__", "public_harness_inspect", "public_harness_bfcl", "public_harness_scicode", "public_harness_evidence", "public_harness_documents",
                                                "public_harness_card_sampling", "public_harness_kv_cache", "public_harness_livecodebench", "public_harness_mrcr", "public_harness_sandbox", "managed_vllm", "public_harness_vllm",
                                                "public_harness_tau2", "public_harness_gpqa", "public_harness_automation", "public_harness_escalate", "public_harness_queue", "public_harness_scoring"})
        # These two start and read a server. Their imports are relative, so those are counted here too.
        for name, allowed in (("managed_vllm", {"artifacts", "public_harness", "version_at_least", "runner_root", "verified_https_context"}),
                              ("public_harness_vllm", {"managed_vllm", "public_harness"})):
            code = ast.parse(Path(lane.__file__).with_name(name + ".py").read_text(encoding="utf-8"))
            self.assertEqual({a.name for node in ast.walk(code) if isinstance(node, (ast.Import, ast.ImportFrom)) and (getattr(node, "level", 0) or "infergrade" in (getattr(node, "module", None) or ""))
                              for a in node.names} | {a.name for node in ast.walk(code) if isinstance(node, ast.Import) for a in node.names if a.name.startswith("infergrade")}, allowed)
        for module, allowed in ((lane.inspect_log, set()), (lane.bfcl, {"public_harness_inspect"}),
                                (lane.scicode, {"public_harness", "public_harness_inspect", "TooFewChanges", "clustered_interval", "file_lock"}),
                                (lane.public_harness_evidence, set()), (lane.documents, set()), (lane.kv_cache, set()), (lane.card_sampling, set()), (lane.mrcr, set()), (lane.lcb, set()),
                                (lane.sandbox, {"confine_linux", "public_harness", "public_harness_livecodebench", "file_lock"}),
                                (lane.tau2, {"public_harness", "public_harness_inspect"}), (lane.gpqa, {"public_harness"}), (lane.automation, {"public_harness"}),
                                # Escalating reply limits decide which items a rung asks and add the rungs up. A scoring version is a number.
                                (public_harness_escalate, {"public_harness", "public_harness_bfcl", "public_harness_card_sampling", "public_harness_evidence", "public_harness_inspect", "public_harness_livecodebench",
                                                           "public_harness_sandbox", "write_json_atomic"}),
                                # One queue decides when a harness's question goes on to the server that several benchmarks share.
                                (public_harness_queue, {"public_harness", "public_harness_card_sampling", "public_harness_escalate", "public_harness_kv_cache", "public_harness_livecodebench",
                                                        "write_json_atomic", "file_lock"}),
                                (lane.scoring, {"HarnessError"})):
            adapter = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            self.assertEqual({a.name for node in ast.walk(adapter) if isinstance(node, ast.ImportFrom) and "infergrade" in (node.module or "") for a in node.names}, allowed)
        adapter = ast.parse(Path(lane.scicode.__file__).read_text(encoding="utf-8"))
        self.assertEqual({node.module for node in ast.walk(adapter) if isinstance(node, ast.ImportFrom) and "infergrade" in (node.module or "")},
                         {"infergrade", "infergrade.paired_difference", "infergrade.process_locks"})
        self.assertEqual(used, {"infergrade", "infergrade.atomic_json", "infergrade.paths", "infergrade.process_locks", "infergrade.statistical_bounds"})
        command = lane.harness_command(Path("/h"), {"server": {}, "model": {"label": "m"}, "protocol": "paired_v1", "limits": {
            "output_tokens_per_item": 1, "request_timeout_seconds": 5}}, {"benchmark": "ifbench", "harness": "evalscope"}, "u", Path("/d"), Path("/w"))
        dataset = json.loads(command[command.index("--dataset-args") + 1])
        self.assertEqual(dataset, {"ifbench": {"local_path": "/d"}}, "no prompt template, filter or system prompt may be set")
        self.assertEqual(set(lane.generation_config({"protocol": "paired_v1", "limits": {"output_tokens_per_item": 1, "request_timeout_seconds": 5}})),
                         {"temperature", "seed", "max_tokens", "timeout", "extra_body"})

    def test_a_modified_install_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            site = home / "venv/lib/python3.12/site-packages"
            (site / "evalscope").mkdir(parents=True)
            (site / "evalscope/a.py").write_text("x")
            info = site / "evalscope-1.16.0.dist-info"
            info.mkdir()
            digest = lane.base64.urlsafe_b64encode(hashlib.sha256(b"x").digest()).rstrip(b"=").decode()
            (info / "RECORD").write_text("evalscope/a.py,sha256=%s,1\n" % digest)
            listing = hashlib.sha256(("evalscope/a.py,sha256=%s\n" % digest).encode()).hexdigest()
            pins = {"name": "evalscope", "lock_sha256": "l", "scorers": {},
                    "packages": [{"name": "evalscope", "version": "1.16.0", "files_sha256": listing}]}
            with self.assertRaisesRegex(lane.HarnessError, "not prepared"):
                lane.verify_prepared(home, pins)
            (home / "ready.json").write_text("{}")
            self.assertEqual(lane.verify_prepared(home, pins)["packages"][0]["files_verified"], 1)
            (site / "evalscope/extra.py").write_text("")
            with self.assertRaisesRegex(lane.HarnessError, "unexpected files"):
                lane.verify_prepared(home, pins)
            (site / "evalscope/extra.py").unlink()
            (site / "evalscope/a.py").write_text("y")
            with self.assertRaisesRegex(lane.HarnessError, "modified"):
                lane.verify_prepared(home, pins)
            # Editing a file and its own checksum line together is caught too.
            changed = lane.base64.urlsafe_b64encode(hashlib.sha256(b"y").digest()).rstrip(b"=").decode()
            (info / "RECORD").write_text("evalscope/a.py,sha256=%s,1\n" % changed)
            with self.assertRaisesRegex(lane.HarnessError, "file list differs"):
                lane.verify_prepared(home, pins)

    def test_source_packages_are_built_with_the_locked_setuptools(self):
        lock = (lane._resources() / "evalscope-1.16.0.lock.txt").read_text()
        entry = lane._lock_entry(lock, "setuptools")
        self.assertRegex(entry, r"\Asetuptools==[\d.]+ \\\n    --hash=sha256:")
        self.assertEqual(entry.count("=="), 1)
        with self.assertRaisesRegex(lane.HarnessError, "no nothing"):
            lane._lock_entry(lock, "nothing")


class ReadinessTests(unittest.TestCase):
    def test_the_pinned_language_data_is_writable_by_its_owner_alone(self):
        # NLTK reads no data that another account could write to. With a umask of 002 every folder and file made
        # here would be group-writable, the pinned copy refused, and the harness would download while it scores.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "nltk_data"
            inner = data / "tokenizers" / "punkt_tab" / "english"
            inner.mkdir(parents=True)
            files = [data / "tokenizers" / "punkt_tab.zip", inner / "collocations.tab"]
            for path in files:
                path.write_bytes(b"x")
            every = [data, data / "tokenizers", data / "tokenizers" / "punkt_tab", inner, *files]
            for path in every:
                os.chmod(path, 0o777 if path.is_dir() else 0o666)
            lane._owner_alone_writes(data)
            self.assertEqual([oct(path.stat().st_mode & 0o777) for path in every], ["0o755"] * 4 + ["0o644"] * 2)
            lane._owner_alone_writes(Path(tmp) / "not there")  # a harness without such data

    def test_only_a_calm_free_machine_may_start(self):
        calm = {"system": "Darwin", "pressure_level": 1}
        self.assertIsNone(lane.readiness_problem(calm, False))
        self.assertIn("another", lane.readiness_problem(calm, True))
        for level in (2, 4, None):
            self.assertIn("pressure", lane.readiness_problem(dict(calm, pressure_level=level), False))

    def test_the_stand_in_does_not_block_a_run_but_a_second_server_does(self):
        with tempfile.TemporaryDirectory() as folder:
            command = lane.server_command(make_request(Path(folder)), 8000)
            # A shebang script can appear as the interpreter or as the script itself.
            for program, args in (("python3", "python3 " + " ".join(command)), (command[0], " ".join(command))):
                with self.subTest(program=program), mock.patch.object(lane, "_output", side_effect=[
                        program, args, program + "\n/bin/llama-server", args + "\n/bin/llama-server -m real.gguf"]):
                    self.assertFalse(lane.competing_benchmark())
                    self.assertTrue(lane.competing_benchmark())

    def test_a_hostile_command_line_cannot_stall_the_check(self):
        started = time.monotonic()
        self.assertEqual(lane._running_programs("", "python " + "-W -! " * 50000), [])
        self.assertLess(time.monotonic() - started, 1)

    def test_recognizes_running_benchmarks_and_servers_not_text_about_them(self):
        for program, line, managed, attached in (
                ("/x/llama-server", "/x/llama-server -m a", True, False), ("llama-server", "llama-server -m a", True, False),
                ("/Users/b/Library/Application Support/Jan/llama-server", "/Users/b/Library/Application Support/Jan/llama-server -m a", True, False),
                ("/x/llama", "/x/llama serve", True, False), ("/x/llama-batched-bench", "/x/llama-batched-bench -m a", True, True),
                ("llama-batched-b", "llama-batched-bench -m a", True, True), ("ollama", "/usr/bin/ollama runner --model x", True, False),
                ("python3", "python -m vllm.entrypoints.openai.api_server", True, False), ("python3", "/v/bin/python /v/bin/vllm serve m", True, False),
                ("python3", "python3 -X faulthandler -m vllm serve m", True, False), ("python3", "python -W ignore /v/bin/harbor run", True, True),
                ("python3.12", "/v/bin/python3.12 /v/bin/mlx_lm.server --port 1", True, False), ("python3", "/v/bin/python3 /v/bin/harbor run", True, True),
                ("python3", "python -I -m evalscope.cli.cli eval", True, True), ("python3", "python -m http.server", False, False),
                ("vim", "vim llama-server.md", False, False), ("/bin/bash", "/bin/bash -c pgrep -f /x/llama-server -m a", False, False),
                ("grep", "grep evalscope notes.txt", False, False), ("python3", "python3 -c print('/x/llama-server -m a')", False, False)):
            with self.subTest(line), mock.patch.object(lane, "_output", side_effect=lambda *c: program if c[-1] == "comm" else line):
                self.assertEqual((lane.competing_benchmark(), lane.competing_benchmark(servers=False)), (managed, attached))

    def test_a_process_list_that_cannot_be_read_is_not_an_idle_machine(self):
        """It says so, and does not stop a run: a small container image may have no `ps`."""
        for listed, found in ((["", ""], None), (["COMM", "ARGS"], False), (["", "ARGS"], None), (["COMM", ""], None), (["", "ARGS\nollama runner -m x"], True), (["COMM\n/x/llama-server", ""], True)):  # half a list can show one, and never that there is none
            with self.subTest(listed=listed), mock.patch.object(lane, "_output", side_effect=listed):
                self.assertIs(lane.competing_benchmark(), found)
        self.assertIsNone(lane.readiness_problem({"system": "Linux", "pressure_level": 0}, None))


@unittest.skipIf(os.name == "nt", "the lane supports macOS and Linux")
class RunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.home, self.out = self.work / "home", self.work / "out"
        python = self.home / "venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_HARNESS % own_python.LINE)
        python.chmod(0o755)
        rows = [{"key": str(n), "prompt": "question %d" % n} for n in range(6)]
        data = self.home / "scorers/ifbench/data.jsonl"
        data.parent.mkdir(parents=True)
        data.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.panel = {"panel_id": "ifbench-30-v1", "benchmark": "ifbench", "harness": "evalscope", "dataset": {"file": "data.jsonl", "rows": 6},
                      "item_ids": ["1", "2", "3", "5"],
                      "rows_sha256": hashlib.sha256("".join(lane._canonical_row(rows[n]) for n in (1, 2, 3, 5)).encode()).hexdigest()}
        self.ready = {"package": "evalscope", "version": "x"}
        for name, value in (("harness_home", self.home), ("load_panel", self.panel), ("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(lane, "verify_prepared", side_effect=lambda *_: dict(self.ready))
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_lane(self, request, **options):
        return lane.run(request, self.out, self.work / "cache", poll_seconds=0.05, **options)

    def assert_nothing_left_running(self):
        listing = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
        self.assertNotIn(str(self.work), listing)

    def test_a_complete_run_reports_every_item_and_hides_private_text(self):
        with mock.patch.dict(os.environ, SECRET_TOKEN="s3cret", LLAMA_ARG_CTX_SIZE="1"):
            report = self.run_lane(make_request(self.work))
        self.assertEqual((report["state"], report["evidence_tier"], report["publishable"]), ("complete", "managed_local_run", False))
        self.assertEqual([i["item_id"] for i in report["items"]], self.panel["item_ids"])
        self.assertEqual(report["summary"]["scores"]["prompt_level_loose"]["passed"], 2)
        logged = report["attempts"][0]["server_logged"]
        self.assertEqual((logged["generations"], logged["output_tokens"], logged["samplers"][0]["repeat_penalty"]), (4, 240, 1.0))
        self.assertEqual(report["thinking"]["verdict"], "none_observed_switch_present")
        # What one panel needs must not change the reports of the others: the server packets read them strictly.
        self.assertEqual([sorted(part) for part in (report, report["identity"], report["attempts"][0], report["items"][0])], [
            ["attempts", "evidence_tier", "experimental", "identity", "identity_sha256", "items", "model_label", "native_logs", "observed", "publishable", "report_version",
             "reported_server", "requested_server", "state", "summary", "thinking"],
            ["generation", "harness", "limits", "model", "panel_id", "panel_sha256", "port", "protocol", "request_version", "runner", "sampler", "server"],
            ["asked", "items_already_answered", "machine_after", "machine_before", "machine_peak", "number", "outcome", "server", "server_logged", "started_unix", "wall_seconds"],
            ["empty_answer", "finish_reason", "hit_token_cap", "inline_think_tag", "input_tokens", "item_id", "model_reply", "output_tokens", "reasoning_characters",
             "reply_sha256", "scores", "seconds", "status"]])
        text = (self.out / "report.json").read_text() + (self.out / "run.json").read_text()
        for private in ("question", str(self.work), "s3cret"):
            self.assertNotIn(private, text)
        self.assertEqual((self.out / "private").stat().st_mode & 0o077, 0)
        self.assert_nothing_left_running()
        with self.assertRaisesRegex(lane.HarnessError, "already complete"):
            self.run_lane(make_request(self.work), resume=True)

    def test_the_server_packets_strict_reader_takes_an_ordinary_report_and_a_diagnostic_one_is_marked(self):
        """Reports made by the lane's own code, read by the packet's own rules."""
        from test_server_packet_a import packet, panel_regrade
        request = make_request(self.work, build="b13368-x", tokens=40)
        request["server"].update(context_tokens=8192, gpu_layers=0)
        request["limits"] = packet.panel_limits("cpu")
        self.ready["lock_sha256"] = lane.load_pins()["harnesses"]["evalscope"]["lock_sha256"]

        def verdict(report):
            again = panel_regrade(report)
            with mock.patch.dict(packet.MODEL, label=request["model"]["label"], sha256=request["model"]["sha256"]):
                return packet.stage_problem("panel", {"report": report, "regrade": again}, "cpu", request["server"]["binary_sha256"])

        ordinary = self.run_lane(request)
        self.assertIsNone(verdict(ordinary))
        self.assertEqual(set(ordinary), packet.PANEL_FIELDS)
        self.out = self.work / "marked"
        with mock.patch.dict(lane.DIAGNOSTIC, ifbench="its checker is in doubt"):
            marked = self.run_lane(request)
        self.assertEqual(marked["diagnostic"], {"headline_weight": 0, "why": "its checker is in doubt"})
        self.assertEqual((set(marked) - {"diagnostic"}, lane._load(self.out / "report.json")), (packet.PANEL_FIELDS, marked))
        self.assertEqual(verdict(marked), "its report does not have the expected fields")

    def test_the_prompts_of_every_saved_answer_are_counted_however_the_run_ends(self):
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        def request(**behavior):
            return dict(make_request(self.work, thinks=True, counts=[5, 6], **behavior), protocol="reference_v1", sampler=quoted)
        def answered(report):
            return sum("output_tokens" in item for item in report["items"])
        first = self.interrupted(request(delay=0.4))
        self.assertLess(answered(first), len(self.panel["item_ids"]))
        self.assertEqual(first["attempts"][0]["prompts_as_rendered"], dict.fromkeys(("questions", "as_rendered", "told_apart"), answered(first)))
        second = self.run_lane(request(delay=0.4), resume=True)  # its count holds the answers of the attempt before
        self.assertEqual((second["state"], second["attempts"][1]["prompts_as_rendered"]), ("complete", dict.fromkeys(("questions", "as_rendered", "told_apart"), len(self.panel["item_ids"]))))
        self.assertTrue(all(type(value) is int for value in second["attempts"][1]["prompts_as_rendered"].values()))
        for behavior, outcome in (({"dies_after": 2}, "server_exited"), ({}, "harness_failed")):
            shutil.rmtree(self.out)
            (self.home / "venv/bin/fail").write_text("")
            broken = self.run_lane(request(**behavior))
            self.assertEqual(broken["state"], "incomplete")
            self.assertGreater(answered(broken), 0)
            if outcome == "harness_failed":
                self.assertEqual((broken["attempts"][0]["outcome"], broken["attempts"][0]["prompts_as_rendered"]["questions"]), (outcome, answered(broken)))
            (self.home / "venv/bin/fail").unlink()

    def test_interrupt_then_resume_keeps_answers(self):
        request = make_request(self.work, delay=0.4)
        first = self.interrupted(request)
        self.assertEqual((first["state"], first["attempts"][0]["outcome"]), ("incomplete", "interrupted"))
        self.assertIsNone(first["summary"]["scores"])
        self.assertEqual(first["thinking"]["verdict"], "unknown")
        self.assert_nothing_left_running()
        with self.assertRaisesRegex(lane.HarnessError, "--resume"):
            self.run_lane(request)
        second = self.run_lane(request, resume=True)
        self.assertEqual((second["state"], len(second["attempts"])), ("complete", 2))
        self.assertEqual(second["attempts"][1]["items_already_answered"], first["summary"]["ungraded"])

    def test_sigterm_that_also_ended_the_harness_is_a_stop_and_no_failure(self):
        request = make_request(self.work)
        (self.home / "venv/bin/fail").write_text("")
        real = lane.leashed

        @contextlib.contextmanager
        def ended(command, env, log, folder):
            with real(command, env, log, folder) as child:
                if log.name == "harness.log":  # Runner is told to stop, and the harness is gone before Runner looks again
                    os.kill(os.getpid(), signal.SIGTERM)
                    child.wait(30)
                yield child

        with mock.patch.object(lane, "leashed", ended):
            first = self.run_lane(request)
        self.assertEqual((first["state"], first["attempts"][0]["outcome"]), ("incomplete", "interrupted"))
        self.assert_nothing_left_running()
        (self.home / "venv/bin/fail").unlink()
        self.assertEqual(self.run_lane(request, resume=True)["state"], "complete")

    def test_a_stop_inside_another_counts_for_both(self):
        before = signal.getsignal(signal.SIGTERM)
        for number in (signal.SIGINT, signal.SIGTERM):
            with lane._Stop() as outer:
                with lane._Stop() as inner:
                    self.assertEqual((outer.reason, inner.reason), (None, None))
                    os.kill(os.getpid(), number)
                    time.sleep(0.05)
                self.assertEqual((outer.reason, inner.reason, bool(outer.at)), ("interrupted", "interrupted", number == signal.SIGTERM))
                with lane._Stop() as later:  # begun after the stop was heard: it is stopped from the start
                    self.assertEqual((later.reason, later.at), ("interrupted", outer.at))
        with lane._Stop() as fresh:
            self.assertIsNone(fresh.reason)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    def test_a_stop_before_the_harness_saved_its_settings_does_not_spoil_the_run(self):
        stuck = next(self.work.rglob("venv/bin/python")).with_name("stuck")
        stuck.touch()
        request = make_request(self.work)
        threading.Thread(target=lambda: (time.sleep(4), os.kill(os.getpid(), signal.SIGINT)), daemon=True).start()
        first = self.run_lane(request)
        self.assertEqual((first["attempts"][0]["outcome"], first["attempts"][0]["asked"], first["summary"]["missing"]), ("interrupted", True, len(self.panel["item_ids"])))
        stuck.unlink()
        self.assertEqual(self.run_lane(request, resume=True)["state"], "complete")

    def test_saved_replies_without_the_harness_settings_are_not_asked_again(self):
        request = make_request(self.work, delay=0.4)
        self.interrupted(request)
        (self.out / "private/harness/configs/task_config.yaml").unlink()
        report = self.run_lane(request, resume=True)
        self.assertEqual((report["state"], report["attempts"][1]["outcome"]), ("incomplete", "harness_failed"))

    def test_resume_refuses_changed_settings_or_files(self):
        request = make_request(self.work)
        (self.home / "venv/bin/fail").write_text("")
        self.assertEqual(self.run_lane(request)["attempts"][0]["outcome"], "harness_failed")
        changed = copy.deepcopy(request)
        changed["limits"]["output_tokens_per_item"] = 128
        with self.assertRaisesRegex(lane.HarnessError, "different generation, limits;"):
            self.run_lane(changed, resume=True)
        self.ready["version"] = "y"
        with self.assertRaisesRegex(lane.HarnessError, "different harness"):
            self.run_lane(request, resume=True)
        self.ready["version"] = "x"
        Path(request["model"]["path"]).write_text("{} ")
        with self.assertRaisesRegex(lane.HarnessError, "model is missing or is not"):
            self.run_lane(request, resume=True)

    def test_ignored_server_settings_never_become_a_result(self):
        for behavior, message in (({"context": 2048}, "context size"), ({"offloaded": 0}, "any layer runs on the GPU"),
                                  ({"offloaded": 4}, "fewer layers"), ({"crash": True}, "exited while loading")):
            with self.subTest(message):
                with self.assertRaisesRegex(lane.HarnessError, message):
                    self.run_lane(make_request(self.work, **behavior))
                self.assertFalse((self.out / "report.json").exists())
                record = json.loads((self.out / "run.json").read_text())
                self.assertTrue(record["attempts"][0]["outcome"].startswith("refused"))
                self.assert_nothing_left_running()
                shutil.rmtree(self.out)

    def test_limits_stop_the_run_without_a_score(self):
        request = make_request(self.work, delay=0.4)
        request["limits"]["total_output_tokens"] = 61
        report = self.run_lane(request)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("incomplete", "output_token_limit"))
        shutil.rmtree(self.out)
        request = make_request(self.work, delay=6)
        request["limits"]["wall_seconds"] = 10
        with mock.patch.dict(lane.LIMITS, wall_seconds=(1, 10)):
            request["limits"]["wall_seconds"] = 1
            report = self.run_lane(request)
        self.assertEqual(report["attempts"][0]["outcome"], "wall_time_limit")

    def test_a_harness_that_ends_between_checks_cannot_pass_a_limit(self):
        request = make_request(self.work)
        request["limits"]["total_output_tokens"] = 239  # four replies of 60 tokens
        report = lane.run(request, self.out, self.work / "cache", poll_seconds=3)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"], report["summary"]["graded"], report["summary"]["scores"]),
                         ("incomplete", "output_token_limit", 4, None))

    def test_loading_the_model_counts_against_the_wall_limit(self):
        request = make_request(self.work, load_seconds=30)
        started = time.monotonic()
        with mock.patch.dict(lane.LIMITS, wall_seconds=(1, 10)):
            request["limits"]["wall_seconds"] = 1
            with self.assertRaisesRegex(lane.HarnessError, "not ready in time"):
                self.run_lane(request)
        self.assertLess(time.monotonic() - started, 10)
        self.assert_nothing_left_running()

    def test_critical_memory_pressure_stops_the_run(self):
        levels = iter([1] + [4] * 1000)
        with mock.patch.object(lane, "machine_sample", side_effect=lambda: {"pressure_level": next(levels), "swap_used_mb": None}):
            report = self.run_lane(make_request(self.work, delay=0.5))
        self.assertEqual(report["attempts"][0]["outcome"], "memory_pressure_critical")

    def test_visible_thinking_is_called_out(self):
        self.assertEqual(self.run_lane(make_request(self.work, thinks=True))["thinking"]["verdict"], "thinking_observed")
        shutil.rmtree(self.out)
        self.assertEqual(self.run_lane(make_request(self.work, switch=False))["thinking"]["verdict"], "none_observed_no_switch")

    def test_an_attached_server_is_labelled_and_left_running(self):
        managed, port = make_request(self.work), lane._free_port()
        with lane.leashed(lane.server_command(managed, port), lane._base_env({}), self.work / "own.log", self.work) as own:
            time.sleep(0.5)
            request = dict(managed, model={"label": "mine"}, server={"mode": "attach", "url": "http://127.0.0.1:%d/v1" % port, "model_name": "m"})
            report = self.run_lane(request)
            self.assertIsNone(own.poll())
            lane._http_json("http://127.0.0.1:%d/health" % port)
        self.assertEqual((report["state"], report["evidence_tier"]), ("complete", "community_observation"))
        self.assertIsNone(report["attempts"][0]["server_logged"])

    def test_a_killed_runner_takes_its_server_down(self):
        request = make_request(self.work)
        code = ("import sys,time;from pathlib import Path;from infergrade import public_harness as l\n"
                "c=l.leashed(sys.argv[1:],l._base_env({}),Path(%r),Path(%r));c.__enter__();print('up',flush=True);time.sleep(60)"
                % (str(self.work / "log"), str(self.work)))
        child = subprocess.Popen([sys.executable, "-c", code, *lane.server_command(request, lane._free_port())], stdout=subprocess.PIPE, text=True)
        self.assertEqual(child.stdout.readline().strip(), "up")
        time.sleep(0.5)
        child.kill()
        child.wait()
        child.stdout.close()
        for _ in range(40):
            with contextlib.suppress(AssertionError):
                self.assert_nothing_left_running()
                return
            time.sleep(0.1)
        self.assert_nothing_left_running()

    def test_regrading_refuses_incomplete_or_edited_evidence(self):
        self.run_lane(make_request(self.work))
        log = self.out / "private/harness/reviews/stand-in/ifbench_default.jsonl"
        log.write_text(log.read_text().replace("1.0", "0.0"))
        with self.assertRaisesRegex(lane.HarnessError, "changed since the run"):
            lane.rescore(self.out, self.work / "cache")
        report = json.loads((self.out / "report.json").read_text())
        (self.out / "report.json").write_text(json.dumps(dict(report, state="incomplete")))
        with self.assertRaisesRegex(lane.HarnessError, "complete run"):
            lane.rescore(self.out, self.work / "cache")

    def test_one_reply_without_a_grade_counts_as_not_right_and_the_run_keeps_its_score(self):
        (self.home / "venv/bin/ungraded").write_text("[1]")  # the second of the four replies
        report = self.run_lane(make_request(self.work))
        summary = report["summary"]
        self.assertEqual((report["state"], report["attempts"][-1]["outcome"], summary["graded"], summary["ungraded"]), ("complete", "finished", 3, 1))
        self.assertEqual((summary["scores"]["prompt_level_loose"]["passed"], summary["scores"]["prompt_level_loose"]["rate"]), (2, 0.5), "over all four, the one without a grade as not right")
        lost = summary["without_a_grade"]
        self.assertEqual((lost["items"], lost["share"], lost["kinds"], lost["counted_as_not_right"], lost["limit"]["items"]), (1, 0.25, {"reply_not_graded": 1}, True, 1))
        self.assertEqual(lost["scores_if_all_were_right"], {"prompt_level_loose": {"passed": 3, "rate": 0.75}, "prompt_level_strict": {"passed": 2, "rate": 0.5}})
        (caveat,) = report["caveats"]
        self.assertEqual((caveat["caveat"], caveat["items"], caveat["of"]), ("items_without_a_grade", 1, 4))
        self.assertEqual(caveat["words"], "1 of 4 items have no grade and count as not right (1 whose reply the harness gave no grade). With all of them right, "
                                          "prompt_level_loose would be 75.0% in place of 50.0%; prompt_level_strict would be 50.0% in place of 25.0%")
        self.assertNotIn("no_score", report)
        self.assertEqual((report["observed"]["scheduled"], report["observed"]["finished"], report["observed"]["metrics"]["prompt_level_loose"]["correct"]), (4, 3, 2))
        # The regrade compares what the run graded. The reply without a grade has none to compare, even where the regrade can grade it,
        # and the regrade says how many there were.
        with mock.patch.object(lane, "_regrade_evalscope", return_value=[item["scores"] or {"prompt_level_loose": 1.0, "prompt_level_strict": 1.0} for item in report["items"]]), \
                mock.patch.object(lane, "_authors_grades", return_value={name: [(item["scores"] or {name: 1.0})[name] for item in report["items"]] for name in lane.METRICS["ifbench"]}):
            again = lane.rescore(self.out, self.work / "cache")
        self.assertEqual((again["harness_regrade_identical"], again["authors_scorer_identical"], again["without_a_grade"]), (True, True, {"items": 1, "graded_by_the_regrade": 1}))
        # Where the regrade cannot grade it either, nothing is missing from the comparison, so the regrade still ends with grades.
        with mock.patch.object(lane, "_regrade_evalscope", return_value=[item["scores"] or {lane.NOT_REGRADABLE: "as before"} for item in report["items"]]), \
                mock.patch.object(lane, "_authors_grades", return_value={name: [(item["scores"] or {name: 0.0})[name] for item in report["items"]] for name in lane.METRICS["ifbench"]}):
            again = lane.rescore(self.out, self.work / "cache")
        self.assertEqual((again["harness_regrade_identical"], lane.NOT_REGRADABLE in again, again["without_a_grade"]), (True, False, {"items": 1, "graded_by_the_regrade": 0}))
        self.assertEqual(again["metrics"]["prompt_level_loose"], {"run": 2, "harness_regrade_mismatches": [], "authors_scorer": 2, "authors_scorer_mismatches": []})
        # An edit of the caveat is an edit of the report.
        (self.out / "report.json").write_text(json.dumps({**report, "caveats": []}))
        with self.assertRaises(lane.RescoreError) as refused:
            lane.rescore(self.out, self.work / "cache")
        self.assertEqual(refused.exception.kind, lane.REGRADE_CONTRADICTED)
        with self.assertRaisesRegex(lane.HarnessError, "already complete"):
            self.run_lane(make_request(self.work), resume=True)

    def test_too_many_replies_without_a_grade_leave_no_score_and_say_why(self):
        """On one rented machine the grader could not load its language data and graded no IFBench reply at all. That is no 0%."""
        for places, kinds in (([1, 2], 2), ([0, 1, 2, 3], 4)):
            with self.subTest(places=places):
                (self.home / "venv/bin/ungraded").write_text(json.dumps(places))
                report = self.run_lane(make_request(self.work))
                summary = report["summary"]
                self.assertEqual((report["state"], report["attempts"][-1]["outcome"], summary["scores"], "observed" in report and report["observed"]),
                                 ("incomplete", lane.TOO_MANY_WITHOUT_A_GRADE, None, None))
                self.assertEqual((summary["without_a_grade"]["items"], summary["without_a_grade"]["counted_as_not_right"], summary["without_a_grade"]["scores_if_all_were_right"]), (kinds, False, None))
                self.assertEqual(report["no_score"], {"reason": lane.TOO_MANY_WITHOUT_A_GRADE, "words": "%d of 4 items have no grade (%d whose reply the harness gave no grade), and a score "
                                                      "can stand beside at most 1 here. Nothing was scored: this is not a score of 0%%" % (kinds, kinds)})
                self.assertNotIn("caveats", report)
                with self.assertRaisesRegex(lane.HarnessError, "only a complete run"):
                    lane.rescore(self.out, self.work / "cache")
                # Such a run can be continued: once the grader works, the same replies are graded.
                (self.home / "venv/bin/ungraded").unlink()
                again = self.run_lane(make_request(self.work), resume=True)
                self.assertEqual((again["state"], again["summary"]["graded"], "without_a_grade" in again["summary"], "no_score" in again), ("complete", 4, False, False))
                shutil.rmtree(self.out)

    def test_a_reply_that_was_recorded_twice_leaves_no_score_whatever_else_was_graded(self):
        (self.home / "venv/bin/twice").write_text("")
        report = self.run_lane(make_request(self.work))
        self.assertEqual((report["state"], report["attempts"][-1]["outcome"], report["summary"]["scores"], report["summary"]["duplicated"]), ("incomplete", lane.RECORDED_TWICE, None, 1))
        self.assertEqual(report["no_score"], {"reason": lane.RECORDED_TWICE, "words": "1 of 4 items were recorded twice, and a question that is graded twice is a wrong count"})

    def test_a_regrade_says_whether_the_report_contradicts_its_files_or_the_regrade_could_not_run(self):
        report = self.run_lane(make_request(self.work))
        cache, note = self.work / "cache", self.out / lane.REGRADE_FAILED
        grades = {"_regrade_evalscope": [item["scores"] for item in report["items"]], "_authors_grades": {name: [item["scores"][name] for item in report["items"]] for name in lane.METRICS["ifbench"]}}

        def kind_of(**patched):
            """The kind of the regrade's failure, which is also what it leaves in the folder for commands that ask no harness."""
            with contextlib.ExitStack() as stack:
                for name, value in {**grades, **patched}.items():
                    stack.enter_context(mock.patch.object(lane, name, **({"side_effect": value} if isinstance(value, Exception) or callable(value) else {"return_value": value})))
                with self.assertRaises(lane.RescoreError) as refused:
                    lane.rescore(self.out, cache)
            left = lane.failed_regrade(self.out, lane._load(self.out / "report.json"))
            self.assertEqual((left["kind"], left["reason"]), (refused.exception.kind, str(refused.exception)))
            return refused.exception.kind, str(refused.exception)

        # It could not be done here. Nothing says that the score is wrong.
        for patched, words in (({"verify_prepared": lane.HarnessError("the harness is not prepared; run `infergrade public-benchmark prepare` first")}, "not prepared"),
                               ({"verify_prepared": {"package": "evalscope", "version": "another"}}, "not the one that produced this run"),
                               ({"_regrade_evalscope": lane.HarnessError("the harness could not regrade the saved replies: it was not done within 900 seconds, and was stopped")}, "900 seconds"),
                               ({"_authors_grades": lane.HarnessError("the authors' scorer failed: no module")}, "authors' scorer failed"),
                               ({"load_panel": {**self.panel, "item_ids": ["1", "2", "3"]}}, "panel changed")):
            kind, said = kind_of(**patched)
            self.assertEqual((kind, words in said), (lane.REGRADE_NOT_RUN, True), said)
        self.assertFalse((self.out / "rescore.json").exists())
        # A regrade that ends with grades takes the note away.
        with mock.patch.object(lane, "_regrade_evalscope", return_value=grades["_regrade_evalscope"]), mock.patch.object(lane, "_authors_grades", return_value=grades["_authors_grades"]):
            self.assertTrue(lane.rescore(self.out, cache)["harness_regrade_identical"])
        self.assertFalse(note.exists())
        self.assertIsNone(lane.failed_regrade(self.out, report))
        # The report is not what its saved files say: the score is in doubt.
        edited = copy.deepcopy(report)
        edited["items"][0]["seconds"] = 0.01
        (self.out / "report.json").write_text(json.dumps(edited))
        self.assertEqual(kind_of(), (lane.REGRADE_CONTRADICTED, "the report does not say what its saved logs say, so it was edited"))
        self.assertIsNone(lane.failed_regrade(self.out, report), "a note is about one report and no other")
        # The same difference in a report that another version of the lane made proves nothing: this version reads the logs its own way.
        with mock.patch.object(lane, "_made_by_this_code", return_value=False):
            kind, said = kind_of()
        self.assertEqual((kind, "another version made the run" in said), (lane.REGRADE_NOT_RUN, True))
        (self.out / "report.json").write_text(json.dumps(report))
        self.assertTrue(lane._made_by_this_code(report["identity"], self.panel))
        self.assertFalse(lane._made_by_this_code({**report["identity"], "runner": {"version": "x", "lane_sha256": "0" * 64}}, self.panel))
        for patched in ({"_regrade_evalscope": lane.RescoreError("regrading changed the saved replies", lane.REGRADE_CONTRADICTED)},
                        {"_record_problem": "run.json holds other settings"}, {"_saved_log_problem": "server_log_does_not_account_for_every_reply"}):
            self.assertEqual(kind_of(**patched)[0], lane.REGRADE_CONTRADICTED, patched)
        log = self.out / "private/harness/reviews/stand-in/ifbench_default.jsonl"
        as_saved = log.read_bytes()
        log.write_text(log.read_text().replace("1.0", "0.0"))
        self.assertEqual(kind_of(), (lane.REGRADE_CONTRADICTED, "saved log changed since the run: harness/reviews/stand-in/ifbench_default.jsonl"))
        log.write_bytes(as_saved)
        # An item that the harness cannot grade again does not cost the others their regrade. It is named, nothing says that the whole run
        # matched, and the kind is the one that says nothing against the score.
        first, rest = report["items"][0]["item_id"], [item["scores"] for item in report["items"][1:]]
        (self.out / "rescore.json").unlink()
        kind, said = kind_of(_regrade_evalscope=[{lane.NOT_REGRADABLE: "ValidationError: it cannot be loaded"}, *rest])
        self.assertEqual((kind, said), (lane.REGRADE_NOT_RUN, "1 of 4 items could not be graded again (%s: ValidationError: it cannot be loaded). The other 3 got the same grades as in the run" % first))
        left = lane.failed_regrade(self.out, report)["partial"]
        self.assertEqual((left["items"], left["regraded"], left[lane.NOT_REGRADABLE], left["metrics"]["prompt_level_loose"]["harness_regrade_mismatches"]),
                         (4, 3, {first: "ValidationError: it cannot be loaded"}, []))
        self.assertFalse((self.out / "rescore.json").exists())
        # If another item's grade differs, that is the finding: the regrade ends with grades, says that they differ, and names the item it left out.
        other = [{lane.NOT_REGRADABLE: "ValidationError: it cannot be loaded"}, {name: 1.0 - value for name, value in rest[0].items()}, *rest[1:]]
        with mock.patch.object(lane, "_regrade_evalscope", return_value=other), mock.patch.object(lane, "_authors_grades", return_value=grades["_authors_grades"]):
            again = lane.rescore(self.out, cache)
        self.assertEqual((again["harness_regrade_identical"], again[lane.NOT_REGRADABLE], again["metrics"]["prompt_level_loose"]["harness_regrade_mismatches"]),
                         (False, {first: "ValidationError: it cannot be loaded"}, [report["items"][1]["item_id"]]))
        # A folder without a readable report gets no note, and still says which kind it was.
        with self.assertRaises(lane.RescoreError) as refused:
            lane.rescore(self.work / "nothing", cache)
        self.assertEqual((refused.exception.kind, (self.work / "nothing" / lane.REGRADE_FAILED).exists()), (lane.REGRADE_NOT_RUN, False))

    def test_regrading_refuses_lengths_times_and_endings_the_logs_do_not_show(self):
        """Once approved: every time divided by three, the cut-off marks removed and the summary worked out again."""
        self.run_lane(make_request(self.work, finish="length", tokens=256))
        path, metrics = self.out / "report.json", lane.METRICS["ifbench"]
        honest = json.loads(path.read_text())
        self.assertEqual((honest["state"], honest["summary"]["hit_token_cap"]), ("complete", 4))

        def edited(resum=True, **facts):
            report = copy.deepcopy(honest)
            for item in report["items"]:
                item.update(facts)
            if resum:
                report["summary"] = lane.summarize(report["items"], metrics)
                report["observed"] = public_harness_evidence.observed(report["items"], metrics, (), 256)
            return report

        with mock.patch.object(lane, "_regrade_evalscope", return_value=[item["scores"] for item in honest["items"]]), \
                mock.patch.object(lane, "_authors_grades", return_value={name: [item["scores"][name] for item in honest["items"]] for name in metrics}):
            for report in (edited(seconds=0.1 / 3, hit_token_cap=False), edited(seconds=0.1 / 3), edited(seconds=None), edited(hit_token_cap=False), edited(finish_reason="stop"),
                           edited(output_tokens=100), edited(input_tokens=1), edited(reasoning_characters=9), edited(inline_think_tag=True), edited(empty_answer=True),
                           edited(reply_sha256="0" * 64), edited(resum=False, seconds=0.2), {**honest, "summary": {**honest["summary"], "hit_token_cap": 0}},
                           {**honest, "observed": {**honest["observed"], "cut_off": 0}}, {**honest, "observed": None}, {**honest, "items": honest["items"][:3]}):
                path.write_text(json.dumps(report))
                with self.assertRaisesRegex(lane.HarnessError, "does not say what its saved logs say"):
                    lane.rescore(self.out, self.work / "cache")
            self.assertFalse((self.out / "rescore.json").exists())
            older = {key: value for key, value in honest.items() if key != "observed"}
            # Made on another machine: the last digit of an interval can differ. Anything larger is an edit.
            def nudged(by):
                report = copy.deepcopy(honest)
                for score in report["summary"]["scores"].values():
                    score["wilson_95"] = [end + by for end in score["wilson_95"]]
                return report
            path.write_text(json.dumps(nudged(1e-6)))
            with self.assertRaisesRegex(lane.HarnessError, "does not say what its saved logs say"):
                lane.rescore(self.out, self.work / "cache")
            self.assertNotEqual(nudged(2e-16)["summary"], honest["summary"])
            for report in (honest, older, nudged(2e-16)):  # a report from before that section was added is still regraded
                path.write_text(json.dumps(report))
                self.assertTrue(lane.rescore(self.out, self.work / "cache")["harness_regrade_identical"])

    def attached(self, **behavior):
        """A separately started server plus the request that attaches to it."""
        managed = make_request(self.work, **behavior)
        port = getattr(self, "port", None) or lane._free_port()
        self.port = port
        context = lane.leashed(lane.server_command(managed, port), lane._base_env({}), self.work / "own.log", self.work)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        for _ in range(100):
            with contextlib.suppress(OSError):
                lane._http_json("http://127.0.0.1:%d/health" % port)
                break
            time.sleep(0.05)
        return context, dict(managed, model={"label": "mine"}, server={
            "mode": "attach", "url": "http://127.0.0.1:%d/v1" % port, "model_name": "/Users/someone/models/m.gguf"})

    def test_server_errors_stored_as_replies_never_score(self):
        _, request = self.attached(rejects="This model's maximum context length is 2048 tokens.")
        report = self.run_lane(request)
        self.assertEqual((report["state"], report["summary"]["scores"], report["summary"]["graded"]), ("incomplete", None, 0))

    def test_unknown_or_excessive_token_counts_never_score(self):
        for tokens in (0, 5000):
            with self.subTest(tokens=tokens):
                report = self.run_lane(make_request(self.work, tokens=tokens))
                self.assertEqual((report["state"], report["summary"]["scores"]), ("incomplete", None))
                shutil.rmtree(self.out)

    def interrupted(self, request, answers=1):
        """Run, and press Ctrl-C once this many answers are saved. The stand-in server must be slow."""
        saved = self.out / "private/harness/predictions" / request["model"]["label"] / "ifbench_default.jsonl"

        def press():
            for _ in range(600):
                if saved.is_file() and saved.read_bytes().count(b"\n") >= answers:
                    return os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.05)

        threading.Thread(target=press, daemon=True).start()
        report = self.run_lane(request)
        self.assertEqual(report["attempts"][-1]["outcome"], "interrupted")
        self.assertGreaterEqual(report["summary"]["ungraded"], answers)
        return report

    def test_an_old_gpu_line_does_not_prove_the_gpu_is_used_now(self):
        request = make_request(self.work, delay=0.4)
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            self.interrupted(request)
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""), self.assertRaisesRegex(lane.HarnessError, "any layer runs on the GPU"):
            self.run_lane(request, resume=True)
        # The refused attempt asked nothing, so it must not block the run for good.
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            self.assertEqual(self.run_lane(request, resume=True)["state"], "complete")

    def test_a_first_attempt_without_a_gpu_does_not_block_the_folder(self):
        request = make_request(self.work)
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""), self.assertRaises(lane.HarnessError):
            self.run_lane(request)
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            self.assertEqual(self.run_lane(request, resume=True)["state"], "complete")

    def test_the_server_is_on_record_before_the_first_question(self):
        """A kill can then never leave replies without a known author."""
        records, real = [], lane.harness_command

        def write(path, payload, **options):
            if path.endswith("run.json"):
                records.append(json.loads(json.dumps(payload["attempts"][-1])))
            return REAL_WRITE(path, payload, **options)

        def command(*args, **options):
            self.assertEqual((records[-1]["asked"], records[-1]["server"]["build"]), (True, "fake"))
            # Also what a request without a thinking switch gets, so a run that would only repeat another can be stopped here.
            self.assertEqual(records[-1]["server"]["prompt_without_switch"], "same_as_off")
            return real(*args, **options)

        with mock.patch.object(lane, "write_json_atomic", side_effect=write), mock.patch.object(lane, "harness_command", side_effect=command):
            self.run_lane(make_request(self.work))
        record = json.loads((self.out / "run.json").read_text())
        self.assertIsNone(lane.server_change(record["attempts"][0]["server"], record["attempts"], 4))
        record["attempts"][0].pop("asked")
        self.assertIn("no record", lane.server_change(record["attempts"][0]["server"], record["attempts"], 4))

    def test_an_attached_server_swapped_during_the_run_never_scores(self):
        real, calls = lane.observe_server, []
        _, request = self.attached()

        def observe(*args):
            calls.append(1)
            return dict(real(*args), build="first" if len(calls) == 1 else "second")

        with mock.patch.object(lane, "observe_server", side_effect=observe):
            report = self.run_lane(request)
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("incomplete", "server_changed_during_the_run"))
        # Putting the first server back does not unmix the replies.
        with mock.patch.object(lane, "observe_server", side_effect=lambda *args: dict(real(*args), build="first")), \
                self.assertRaisesRegex(lane.HarnessError, "its replies are mixed"):
            self.run_lane(request, resume=True)

    def test_a_swap_inside_an_interrupted_attempt_is_remembered_but_silence_is_not_a_swap(self):
        seen = {"build": "a", "chat_template_sha256": "t", "served_model_sha256": "m", "context_tokens_per_slot": 1, "slots": 1,
                "gpu_layers_offloaded": None, "gpu_layers_total": None}
        for after, mixed in ((dict(seen, build="b"), True), (None, False), (seen, False), (dict.fromkeys(seen), False),
                             (dict(seen, build=None, slots=None), False), (dict(seen, build=None, served_model_sha256="n"), True)):
            with self.subTest(after):
                change = lane.server_change(seen, [{"asked": True, "server": seen, "outcome": "interrupted", "server_after": after}], 3)
                self.assertEqual("mixed" in (change or ""), mixed)
        _, request = self.attached(delay=0.4)
        report = self.interrupted(request)
        self.assertEqual(report["attempts"][0]["server_after"], report["attempts"][0]["server"])

    def test_replies_from_two_servers_are_never_joined(self):
        for change, message in (({"build": "other"}, r"changed since the earlier attempt \(build\)"),
                                ({"size": 2}, r"served_model_sha256"), ({"identifies": False}, "does not identify itself")):
            with self.subTest(change):
                first, request = self.attached(delay=0.4)
                self.interrupted(request)
                first.__exit__(None, None, None)
                self.attached(**change)
                with self.assertRaisesRegex(lane.HarnessError, message):
                    self.run_lane(request, resume=True)
                self._cleanups.pop()[0](None, None, None)
                shutil.rmtree(self.out)

    def test_a_private_model_name_stays_out_of_the_report(self):
        _, request = self.attached()
        self.assertEqual(self.run_lane(request)["state"], "complete")
        self.assertNotIn("someone", (self.out / "report.json").read_text() + (self.out / "run.json").read_text())

    def test_time_used_before_a_kill_is_charged(self):
        request = make_request(self.work, delay=0.4)
        self.interrupted(request)
        record = json.loads((self.out / "run.json").read_text())
        record["attempts"][0].update(outcome="running", wall_seconds=100.0)  # what a killed Runner leaves behind
        (self.out / "run.json").write_text(json.dumps(record))
        report = self.run_lane(request, resume=True)
        self.assertEqual([(a["outcome"], a["wall_seconds"] >= 100) for a in report["attempts"]], [("killed", True), ("finished", False)])
        saved = lane._load(self.out / "run.json")["attempts"]
        for attempt, checkpoint in zip(report["attempts"], saved):
            self.assertNotIn("server_log_start", attempt)
            self.assertIn("server_log_start", checkpoint)
        record["attempts"][0]["wall_seconds"] = 120.0
        (self.out / "run.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(lane.HarnessError, "already used up"):
            self.run_lane(request, resume=True)

    def test_spent_time_reaches_the_disk_during_the_run(self):
        seen = []
        real = lane.write_json_atomic

        def spy(path, payload, **options):
            if path.endswith("run.json"):
                seen.append((payload["attempts"][-1]["outcome"], payload["attempts"][-1]["wall_seconds"]))
            return real(path, payload, **options)

        with mock.patch.object(lane, "write_json_atomic", side_effect=spy), mock.patch.object(lane, "_HEARTBEAT_SECONDS", 0.2):
            self.run_lane(make_request(self.work, delay=0.2))
        self.assertTrue([wall for outcome, wall in seen if outcome == "running" and wall > 0.2])

    def test_a_second_process_cannot_use_a_stale_copy_of_the_run(self):
        request = make_request(self.work, delay=0.2)
        errors = []

        def other():
            time.sleep(0.6)
            for cache in ("cache", "another-cache"):
                try:
                    lane.run(request, self.out, self.work / cache, resume=True)
                except RuntimeError as error:
                    errors.append(str(error))

        thread = threading.Thread(target=other)
        thread.start()
        report = self.run_lane(request)
        thread.join()
        self.assertEqual((report["state"], errors), ("complete", ["Another public benchmark run is active."] * 2))

    def test_unusual_characters_and_a_cut_last_line_do_not_lose_or_block_a_run(self):
        request = make_request(self.work, delay=0.4, prefix="a\u2028b\u2029c\u0085d ")
        kept = self.interrupted(request)["summary"]["ungraded"]
        log = self.out / "private/harness/predictions/stand-in/ifbench_default.jsonl"
        log.write_bytes(log.read_bytes()[:-20])
        report = self.run_lane(request, resume=True)
        self.assertEqual((report["state"], report["summary"]["graded"]), ("complete", 4))
        self.assertEqual(report["attempts"][1]["items_already_answered"], kept - 1)

    def test_replies_the_server_log_cannot_account_for_never_score(self):
        """Not in the attempt that made them, and not by resuming later."""
        request, unaccounted = make_request(self.work, silent=True), "server_log_does_not_account_for_every_reply"
        patcher = mock.patch.object(lane, "early_problem", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)
        for resume in (False, True):
            report = self.run_lane(request, resume=resume)
            self.assertEqual((report["state"], report["attempts"][-1]["outcome"], report["summary"]["graded"], report["summary"]["scores"]),
                             ("incomplete", unaccounted, 4, None))

    def test_carried_replies_do_not_trigger_the_early_check(self):
        """The harness takes seconds to start, and this attempt's log is still empty then."""
        request = make_request(self.work, delay=0.3)
        (self.home / "venv/bin/slow").write_text("")
        self.interrupted(request, answers=2)
        self.assertEqual(self.run_lane(request, resume=True)["state"], "complete")

    def test_a_run_that_could_never_score_stops_after_two_replies(self):
        for behavior, outcome in (({"silent": True}, "server_log_does_not_account_for_every_reply"),
                                  ({"own_sampler": True}, "server_used_another_sampler"),
                                  ({"chain": "logits -> top-k -> dist"}, "server_did_not_sample_greedily")):
            with self.subTest(outcome):
                report = self.run_lane(make_request(self.work, delay=0.5, **behavior))
                self.assertEqual(report["attempts"][0]["outcome"], outcome)
                self.assertLess(report["summary"]["ungraded"], 4)
                shutil.rmtree(self.out)

    def test_a_sampler_the_model_file_brought_along_never_scores(self):
        report = self.run_lane(make_request(self.work, own_sampler=True))
        self.assertEqual((report["state"], report["attempts"][0]["outcome"]), ("incomplete", "server_used_another_sampler"))
        self.assertEqual(report["attempts"][0]["server_logged"]["samplers"][0]["repeat_penalty"], 1.1)

    def test_reference_runs_use_and_confirm_the_quoted_sampler(self):
        source = "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40)
        request = dict(make_request(self.work, thinks=True), protocol="reference_v1",
                       sampler={"source": source, "settings": {"temperature": 0.6, "top_p": 0.9, "top_k": 20}})
        report = self.run_lane(request)
        used = report["attempts"][0]["server_logged"]["samplers"]
        self.assertEqual((report["state"], report["thinking"]), ("complete", {"requested": "on", "verdict": "thinking_observed"}))
        self.assertEqual([(u["temperature"], u["top_p"], u["top_k"], u["repeat_penalty"]) for u in used], [(0.6, 0.9, 20.0, 1.0)])

    def test_a_default_run_sends_no_thinking_switch_and_says_so(self):
        """The bodies the stand-in server received: the reference run's, minus the switch and nothing else."""
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6, "top_p": 0.9, "top_k": 20}}
        sent, reports = {}, {}
        for protocol in ("reference_v1", "default_v1"):
            # This stand-in thinks only when asked to, and takes a request without the switch as asking.
            request = dict(make_request(self.work, thinks="if_asked", unswitched="on"), protocol=protocol, sampler=quoted, seed=7)
            reports[protocol] = self.run_lane(request)
            log = Path(request["model"]["path"] + ".requests")
            sent[protocol] = [json.loads(body) for body in log.read_text().splitlines()]
            log.unlink()
            shutil.rmtree(self.out)
        self.assertEqual([len(bodies) for bodies in sent.values()], [4, 4])
        for body in sent["default_v1"]:
            self.assertNotIn("chat_template_kwargs", body)
            self.assertNotIn("enable_thinking", json.dumps(body))
        self.assertEqual([body.pop("chat_template_kwargs") for body in sent["reference_v1"]], [{"enable_thinking": True}] * 4)
        self.assertEqual(sent["default_v1"], sent["reference_v1"], "the switch is the only difference")
        report = reports["default_v1"]
        self.assertEqual((report["state"], report["identity"]["protocol"], report["thinking"]), ("complete", "default_v1", {"requested": "no_switch_sent", "verdict": "thinking_observed"}))
        self.assertEqual((reports["reference_v1"]["thinking"]["requested"], report["reported_server"]["thinking_switch"], report["reported_server"]["prompt_without_switch"]),
                         ("on", True, "same_as_on"))
        self.assertNotIn("chat_template_kwargs", report["identity"]["generation"]["extra_body"])
        self.assertEqual(lane.generation_config(lane._asked(report["identity"])), report["identity"]["generation"])
        self.assertEqual([(u["temperature"], u["top_p"], u["top_k"], u["repeat_penalty"]) for u in report["attempts"][0]["server_logged"]["samplers"]], [(0.6, 0.9, 20.0, 1.0)])

    def test_what_the_model_did_without_a_switch_is_read_from_its_replies(self):
        """The prompt can look like thinking while no reply holds any, and the other way round. Neither is assumed from the other."""
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        for behavior, found in (({"unswitched": "off"}, ("same_as_off", "none_observed_switch_present")), ({"unswitched": "off", "thinks": True}, ("same_as_off", "thinking_observed")),
                                ({"switch": False, "unswitched": "on"}, ("template_has_no_switch", "none_observed_no_switch"))):
            with self.subTest(behavior):
                report = self.run_lane(dict(make_request(self.work, **behavior), protocol="default_v1", sampler=quoted))
                self.assertEqual((report["state"], report["thinking"]["requested"]), ("complete", "no_switch_sent"))
                self.assertEqual((report["reported_server"]["prompt_without_switch"], report["thinking"]["verdict"]), found)
                shutil.rmtree(self.out)

    def test_the_probe_compares_the_prompt_without_a_switch_with_both_settings(self):
        for behavior, found in (({}, (True, "same_as_off")), ({"unswitched": "on"}, (True, "same_as_on")), ({"unswitched": "other"}, (True, "differs_from_both")),
                                ({"switch": False}, (False, "template_has_no_switch")), ({"needs_switch": True}, (True, None)), ({"identifies": False}, (None, None))):
            request, port = make_request(self.work, **behavior), lane._free_port()
            with self.subTest(behavior), lane.leashed(lane.server_command(request, port), lane._base_env({}), self.work / "own.log", self.work):
                for _ in range(100):
                    with contextlib.suppress(OSError):
                        lane._http_json("http://127.0.0.1:%d/health" % port)
                        break
                    time.sleep(0.05)
                seen = lane.observe_server("http://127.0.0.1:%d/v1" % port, request, None)
                self.assertEqual((seen["thinking_switch"], seen["prompt_without_switch"]), found)

    def test_a_level_of_reasoning_is_set_on_the_server_and_shown_by_it_and_no_request_names_it(self):
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        for level, behavior, found, against in (("high", {"levels": ["low", "high"]}, True, "low"), ("low", {"levels": ["low", "high"]}, True, "high"), ("low", {"levels": ["low", "high"], "ignores_the_option": True}, False, None),
                                                ("high", {}, False, None)):
            with self.subTest(level=level, behavior=behavior):
                request = dict(make_request(self.work, thinks=True, **behavior), protocol="reference_v1", sampler=quoted)
                request["server"] = {**request["server"], "reasoning_effort": level, "reasoning_levels": ["low", "high"]}
                if not found:  # the template takes no level, or the server did not pass it on
                    with self.assertRaisesRegex(lane.HarnessError, "did not show that the model's chat template takes the reasoning effort %s" % level):
                        self.run_lane(request)
                    shutil.rmtree(self.out)
                    continue
                report = self.run_lane(request)
                arguments = report["requested_server"]["arguments"]
                self.assertEqual((report["state"], arguments[arguments.index("--reasoning-effort") + 1], report["identity"]["server"]["reasoning_effort"], report["reported_server"]["reasoning_effort_confirmed"]), ("complete", level, level, True))
                self.assertEqual(report["reported_server"]["reasoning_effort_proof"], {"against": against, "because": "another_documented_level_renders_otherwise"})
                sent = [json.loads(line) for line in Path(request["model"]["path"] + ".requests").read_text().splitlines()]
                self.assertEqual({json.dumps(body["chat_template_kwargs"]) for body in sent}, {'{"enable_thinking": true}'})
                Path(request["model"]["path"] + ".requests").unlink()
                shutil.rmtree(self.out)

    def shown(self, answer, level="high", levels=("low", "high"), thinking=None, **server):
        """What the lane says of a level, by a server whose rendering `answer` gives for (thinking on, the level that the request names or None)."""
        def http(url, payload=None, timeout=10):
            if not url.endswith("/apply-template"):
                raise urllib.error.URLError("nothing else is asked here")
            given, self.rendered = payload.get("chat_template_kwargs", {}), [*getattr(self, "rendered", []), payload]
            found = answer(given.get("enable_thinking", True), given.get("reasoning_effort"))
            if isinstance(found, int):
                raise urllib.error.HTTPError(url, found, "no", {}, None)
            return {"prompt": found}
        with mock.patch.object(lane, "_http_json", http), mock.patch.object(lane.time, "sleep"):
            return lane.observe_server("http://127.0.0.1:1", {**self.AS_THE_INDEX, **({"thinking": thinking} if thinking else {}), "server": {"mode": "managed", **({"reasoning_effort": level, "reasoning_levels": list(levels)} if level else {}), **server}}, None, production=True)

    AS_THE_INDEX = {"protocol": "reference_v1", "limits": {"output_tokens_per_item": 256, "request_timeout_seconds": 60}, "seed": 7, "sampler": {"source": "x", "settings": {"temperature": 0.6}}}

    def test_a_request_as_the_harness_sends_it_has_to_render_the_selected_prompt(self):
        self.assertIs(self.shown(lambda on, level: "<on>" if on else "<off>", None)["production_render_matches"], True)
        sent = self.rendered[-1]  # every field that a benchmark's request has, but for its own question
        wanted = lane.generation_config({**self.AS_THE_INDEX, "server": {}})
        self.assertEqual({name: value for name, value in sent.items() if name != "messages"}, {**wanted["extra_body"], "temperature": 0.6, "seed": 7, "max_tokens": 256})
        turns = []  # a server that renders the same request otherwise: the probes differ, and the benchmark's requests are not the selected ones
        seen = self.shown(lambda on, level: "<on>" if on and not (turns.append(1) or len(turns) > 2) else "<off>", None)
        self.assertEqual((seen["thinking_switch"], seen["production_render_matches"]), (True, False))

    def test_one_documented_level_needs_a_declared_marker_of_this_template_in_the_prompt(self):
        template = {"template_sha256": hashlib.sha256(b"template").hexdigest()}
        prompt = lambda on, level: "<effort=high>" if on else "off"  # noqa: E731
        for expected, confirmed, because in (({"marker": "<effort=high>", **template}, True, "the_declared_marker_is_in_the_prompt"), ({"marker": "<effort=max>", **template}, False, "the_declared_marker_is_not_in_the_prompt"),
                                             ({"marker": "<effort=high>", "template_sha256": "0" * 64}, False, "the_file_has_another_chat_template_than_the_marker_is_of")):
            def http(url, payload=None, timeout=10):
                if url.endswith("/props"):
                    return {"chat_template": "template"}
                if not url.endswith("/apply-template"):
                    raise urllib.error.URLError("no")
                return {"prompt": prompt(payload["chat_template_kwargs"].get("enable_thinking", True) if "chat_template_kwargs" in payload else True, None)}
            request = {**self.AS_THE_INDEX, "server": {"mode": "managed", "context_tokens": 1, "gpu_layers": 0, "reasoning_effort": "high", "reasoning_levels": ["high"], "reasoning_expected": expected}}
            with mock.patch.object(lane, "_http_json", http):
                seen = lane.observe_server("http://127.0.0.1:1", request, None, production=True)
            self.assertEqual((seen["reasoning_effort_confirmed"], seen["reasoning_effort_proof"]["because"]), (confirmed, because))
            self.assertEqual(lane.setting_problem(request, {**seen, "context_tokens_per_slot": 1, "slots": 1}) is None, confirmed)

    def test_a_fixed_mode_is_the_whole_prompt_that_was_declared_and_leaves_nothing_to_select(self):
        whole, template = "<|user|>x<|bot|><think>", hashlib.sha256(b"template").hexdigest()
        for rendering, digest, of, shown in ((lambda on: whole, whole, template, True), (lambda on: whole + "\n", whole, template, False), (lambda on: whole if on else "off", whole, template, False), (lambda on: whole, whole, "0" * 64, False)):
            def http(url, payload=None, timeout=10):
                if url.endswith("/props"):
                    return {"chat_template": "template"}
                if not url.endswith("/apply-template"):
                    raise urllib.error.URLError("no")
                return {"prompt": rendering(payload.get("chat_template_kwargs", {}).get("enable_thinking", True))}  # noqa: B023 - called here and now
            request = {**self.AS_THE_INDEX, "server": {"mode": "managed", "reasoning_expected": {"render_sha256": hashlib.sha256(digest.encode()).hexdigest(), "template_sha256": of}}}
            with mock.patch.object(lane, "_http_json", http):
                seen = lane.observe_server("http://127.0.0.1:1", request, None, production=True)
            self.assertEqual((seen["fixed_mode"], "reasoning_effort_confirmed" in seen), (shown, False))

    def test_what_an_entry_can_declare_of_its_template_is_held_to_its_shape(self):
        good = "0" * 64
        for value, levels, right in (({"marker": "x", "template_sha256": good}, ["high"], True), ({"render_sha256": good, "template_sha256": good}, None, True), ({"marker": "x", "template_sha256": good}, ["low", "high"], False),
                                     ({"marker": "x", "template_sha256": good}, None, False), ({"render_sha256": good, "template_sha256": good}, ["high"], False), ({"marker": "", "template_sha256": good}, ["high"], False), ({"marker": "x", "template_sha256": "x"}, ["high"], False)):
            self.assertEqual(lane.expected_problem(value, levels) is None, right, value)

    def test_each_saved_question_is_held_against_the_length_that_the_server_counted(self):
        def render(messages, kwargs):  # one token a word: thinking off has one more, as in a real template
            return " ".join(["bos", *(message["content"] for message in messages), *(["<think>"] if kwargs["enable_thinking"] else ["<think>", "</think>"]), kwargs.get("reasoning_effort", "high")])
        def http(url, payload=None, timeout=10):
            return {"prompt": render(payload["messages"], payload["chat_template_kwargs"])} if url.endswith("/apply-template") else {"tokens": payload["content"].split(" ")}
        def rows(*lengths):
            return [{"messages": [{"role": "user", "content": "a b"}, {"role": "assistant", "content": "c"}], "model_output": {"usage": {"input_tokens": length}}} for length in lengths]
        def checked(found, held=None, answers=http, **request):
            with mock.patch.object(lane, "_http_json", answers):
                return lane._prompts_as_rendered("http://127.0.0.1:1/v1", {"server": {}, **request}, [(row["messages"], {**row["model_output"], "id": place}) for place, row in enumerate(found)], {} if held is None else held)
        self.assertEqual(checked(rows(5, 5)), {"questions": 2, "as_rendered": 2, "told_apart": 2})
        self.assertEqual(checked(rows(5, 6)), {"questions": 2, "as_rendered": 1, "told_apart": 2})  # one was asked without thinking
        self.assertEqual(checked(rows(6), thinking="off"), {"questions": 1, "as_rendered": 1, "told_apart": 1})
        self.assertEqual(checked(rows(5), server={"reasoning_effort": "high", "reasoning_levels": ["low", "high"]}), {"questions": 1, "as_rendered": 1, "told_apart": 0})  # two words of one length
        self.assertIsNone(checked([]))
        held, gone = {}, mock.Mock(side_effect=ConnectionError("the server went away"))
        self.assertEqual(checked(rows(5, 5), held), {"questions": 2, "as_rendered": 2, "told_apart": 2})
        self.assertEqual(checked(rows(5, 5, 5), held, gone), {"questions": 2, "as_rendered": 2, "told_apart": 2})  # what was seen before stays known, and nothing is guessed of the third
        self.assertIsNone(checked(rows(5), {}, gone))
        self.assertEqual([lane.prompts_are_checked({"benchmark": name}) for name in ("ifbench", "mmlu_pro", "live_code_bench", "tau2_retail", "scicode")], [True, True, True, False, False])

    def test_a_level_is_confirmed_only_by_another_documented_level_that_renders_otherwise(self):
        def takes(on, level):  # the control: a template that takes the level
            return "<effort=%s>" % (level or "high") if on else "off"
        self.assertIs(self.shown(takes)["reasoning_effort_confirmed"], True)
        self.assertIs(self.shown(lambda on, level: takes(on, level or "low"), "low")["reasoning_effort_confirmed"], True)
        for name, answer in {
                "the same output, and a failure that passes": lambda on, level: ("same" if on else "off") if level in (None, "high") else 503,
                "the same output, and a rate limit": lambda on, level: ("same" if on else "off") if level in (None, "high") else 429,
                "the same output, and a name that nobody documents": lambda on, level: "off" if not on else "same" if level in (None, "low", "high") else "<%s>" % level,
                "the same output, and other names refused": lambda on, level: "off" if not on else "same" if level in (None, "low", "high") else 500,
                "the server was started with another level": lambda on, level: takes(on, level or "low"),
                "the level itself cannot be rendered": lambda on, level: 500 if level == "high" else takes(on, level)}.items():
            with self.subTest(name):
                seen = self.shown(answer)
                self.assertIsNot(seen.get("reasoning_effort_confirmed"), True)
                request = {"server": {"mode": "managed", "context_tokens": 1, "gpu_layers": 0, "reasoning_effort": "high", "reasoning_levels": ["low", "high"]}}
                self.assertIn("did not show that the model's chat template takes the reasoning effort high (",  # and then no question is asked
                              lane.setting_problem(request, {**seen, "context_tokens_per_slot": 1, "slots": 1, "chat_template_sha256": "x"}))

    def test_what_is_no_text_is_a_failed_rendering_wherever_it_stands(self):
        def server(which, bad):
            """Renders all well but one: the selected level, the other one, thinking off, or a request as the harness sends it."""
            def http(url, payload=None, timeout=10):
                if url.endswith("/props"):
                    return {"chat_template": "template"}
                if not url.endswith("/apply-template"):
                    raise urllib.error.URLError("no")
                given = payload.get("chat_template_kwargs", {})
                on, level = given.get("enable_thinking", True), given.get("reasoning_effort")
                this = "production" if "max_tokens" in payload else "off" if not on else "contrast" if level == "low" else "selected" if level == "high" else "default"
                return {"prompt": bad if this == which else "<effort=%s>" % (level or "high") if on else "off"}
            return http

        def seen(which, bad, **declared):
            with mock.patch.object(lane, "_http_json", server(which, bad)), mock.patch.object(lane.time, "sleep"):
                return lane.observe_server("http://127.0.0.1:1", {**self.AS_THE_INDEX, "server": {"mode": "managed", "context_tokens": 1, "gpu_layers": 0, **declared}}, None, production=True)
        two = {"reasoning_effort": "high", "reasoning_levels": ["low", "high"]}
        whole = seen("none", None, **two)
        self.assertEqual((whole["reasoning_effort_confirmed"], whole["thinking_switch"], whole["production_render_matches"]), (True, True, True))
        for bad in ([], "", None, 7, " \n\t "):
            with self.subTest(bad):
                self.assertFalse(lane.usable_render(bad))
                for which in ("selected", "contrast", "default"):
                    found = seen(which, bad, **two)
                    self.assertIsNot(found["reasoning_effort_confirmed"], True, which)
                    self.assertIsNotNone(lane.setting_problem({"server": {"mode": "managed", "context_tokens": 1, "gpu_layers": 0, **two}}, {**found, "context_tokens_per_slot": 1, "slots": 1}), which)
                self.assertEqual((seen("off", bad)["thinking_switch"], seen("default", bad)["thinking_switch"]), (None, None))
                self.assertIsNone(seen("production", bad, **two)["production_render_matches"])
                self.assertIsNone(seen("default", bad)["production_render_matches"])  # nothing usable to hold it against
                self.assertIsNot(seen("selected", bad, reasoning_effort="high", reasoning_levels=["high"], reasoning_expected={"marker": "high", "template_sha256": hashlib.sha256(b"template").hexdigest()})["reasoning_effort_confirmed"], True)
                same = {"reasoning_expected": {"render_sha256": hashlib.sha256(b"").hexdigest(), "template_sha256": hashlib.sha256(b"template").hexdigest()}}
                self.assertIsNone(seen("off", bad, **same)["fixed_mode"])
                with mock.patch.object(lane, "_http_json", lambda url, payload=None, timeout=10: {"prompt": bad} if url.endswith("/apply-template") else {"tokens": []}):
                    self.assertIsNone(lane._prompts_as_rendered("http://127.0.0.1:1/v1", {"server": {}}, [([{"role": "user", "content": "x"}, {}], {"usage": {"input_tokens": 0}})], {}))

    def test_a_failure_that_passes_is_asked_again_and_a_single_level_has_nothing_to_be_told_from(self):
        failures = [503, 503]
        self.assertIs(self.shown(lambda on, level: failures.pop() if level == "low" and failures else "<%s>" % (level or "high") if on else "off")["reasoning_effort_confirmed"], True)
        seen = self.shown(lambda on, level: "<%s>" % (level or "high") if on else "off", levels=("high",))
        self.assertEqual((seen["reasoning_effort_confirmed"], seen["reasoning_effort_proof"], seen["thinking_switch"]), (None, {"against": None, "because": "no_other_level_is_documented"}, True))
        request = {"server": {"mode": "managed", "context_tokens": 1, "gpu_layers": 0, "reasoning_effort": "high", "reasoning_levels": ["high"]}}
        self.assertIsNone(lane.setting_problem(request, {**seen, "context_tokens_per_slot": 1, "slots": 1, "chat_template_sha256": "x"}))  # asked, and never called confirmed

    def test_a_request_with_a_level_names_all_that_the_maker_documents(self):
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        request = dict(make_request(self.work), protocol="reference_v1", sampler=quoted)
        for more in ({"reasoning_effort": "high"}, {"reasoning_levels": ["high"]}, *({"reasoning_effort": "high", "reasoning_levels": levels} for levels in ([], ["low"], ["high", "high"], ["high", 1], ["high", "Low"]))):
            with self.assertRaisesRegex(lane.HarnessError, "server.reasoning_effort goes with server.reasoning_levels"):
                lane.validate_request({**request, "server": {**request["server"], **more}})
        lane.validate_request({**request, "server": {**request["server"], "reasoning_effort": "high", "reasoning_levels": ["low", "high"]}})

    def test_thinking_off_under_the_makers_sampler_is_sent_recorded_and_used_again_for_the_regrade(self):
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        request = dict(make_request(self.work, thinks="if_asked"), protocol="reference_v1", sampler=quoted, thinking="off")
        report = self.run_lane(request)
        sent = [json.loads(line) for line in Path(request["model"]["path"] + ".requests").read_text().splitlines()]
        self.assertEqual({body["chat_template_kwargs"]["enable_thinking"] for body in sent}, {False})
        self.assertEqual((report["state"], report["thinking"], report["identity"]["thinking"]), ("complete", {"requested": "off", "verdict": "none_observed_switch_present"}, "off"))
        self.assertEqual(lane.generation_config(lane._asked(report["identity"])), report["identity"]["generation"])
        shutil.rmtree(self.out)
        with self.assertRaisesRegex(lane.HarnessError, "^this model's template has no off: its prompt is the same with thinking on and off$"):
            self.run_lane(dict(make_request(self.work, switch=False), protocol="reference_v1", sampler=quoted, thinking="off"))

    def test_no_run_is_asked_without_thinking_with_the_prompt_of_a_level(self):
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        three = ["low", "medium", "high"]
        for behavior, declared, level in (({"levels": three, "off_is": "low"}, three, "low"), ({"levels": ["low", "high", "medium"], "off_is": "medium"}, three, "medium"),  # the second ignores the switch: off is its own default
                                          ({"levels": three, "off_is": "low"}, None, "low")):  # and where nobody said which levels it has
            with self.subTest(behavior=behavior, declared=declared):
                request = dict(make_request(self.work, thinks=True, **behavior), protocol="reference_v1", sampler=quoted, thinking="off")
                request["server"].update({"reasoning_levels": declared} if declared else {})
                with self.assertRaisesRegex(lane.HarnessError, "^this model's template has no off: it asks at %s$" % level):
                    self.run_lane(request)
                self.assertFalse(Path(request["model"]["path"] + ".requests").exists())  # nothing was asked
                shutil.rmtree(self.out)
        request = dict(make_request(self.work, thinks="if_asked", levels=three), protocol="reference_v1", sampler=quoted, thinking="off")
        request["server"]["reasoning_levels"] = three
        report = self.run_lane(request)
        self.assertEqual((report["state"], report["reported_server"]["thinking_off_proof"]), ("complete", {"apart": True, "asks_at": None, "because": "off_renders_another_prompt_than_every_level"}))

    def test_off_is_shown_only_where_every_documented_level_was_rendered(self):
        def off(answer, levels=("low", "high")):
            seen = self.shown(answer, None, thinking="off", **({"reasoning_levels": list(levels)} if levels else {}))
            request = {"thinking": "off", "server": {"mode": "managed", "context_tokens": 1, "gpu_layers": 0}}
            return seen["thinking_off_proof"], lane.setting_problem(request, {**seen, "context_tokens_per_slot": 1, "slots": 1, "chat_template_sha256": "x"})
        plain = lambda on, level: "<%s>" % (level or "high") if on else "<off>"  # noqa: E731
        self.assertEqual(off(plain), ({"apart": True, "asks_at": None, "because": "off_renders_another_prompt_than_every_level"}, None))
        self.assertEqual(off(lambda on, level: 500 if level == "low" else plain(on, level)), ({"apart": None, "asks_at": None, "because": "a_documented_level_could_not_be_rendered"},
                                                                                             "the server did not show that this model's template has an off (a documented level could not be rendered)"))
        self.assertIsNone(off(lambda on, level: plain(on, level) if on else 500)[0]["apart"])
        self.assertEqual(off(lambda on, level: "<alike>")[0], {"apart": False, "asks_at": None, "because": "off_renders_the_prompt_of_a_level"})  # of which one, nobody can say
        self.assertEqual(off(lambda on, level: 400 if level else "<on>" if on else "<off>", ())[0], {"apart": True, "asks_at": None, "because": "on_and_off_render_differently"})  # a template without levels
        self.assertEqual(self.shown(lambda on, level: plain(on, level) if on else "<low>")["thinking_off_proof"]["asks_at"], "low")  # a run at a level shows it too

    def test_what_a_template_makes_of_the_usual_names_is_a_fact_and_chooses_no_level(self):
        def names(answer):
            seen = self.shown(answer, None)
            self.assertNotIn("reasoning_effort_confirmed", seen)
            return seen["level_names"], lane.level_names_words(seen["level_names"])
        known = lambda default, *others: lambda on, level: "<off>" if not on else 400 if level not in (None, default, *others) else "<%s>" % (level or default)  # noqa: E731
        self.assertEqual(names(known("high", "low", "xhigh")), ({"unknown_name": "refused", "rendered_like": ["high"], "names": ["low", "high", "xhigh"]},
                                                                "The template's default is rendered like `high`: a request that names it gets the same prompt, and a name that does not exist is refused"))
        self.assertEqual(names(known("plain", "low", "high"))[1], "The template has `low`, `high`, and its default is rendered like none of these")
        self.assertEqual(names(known("plain"))[1], "The template takes none of the usual names of a level")
        self.assertEqual(names(lambda on, level: "<on>" if on else "<off>"), ({"unknown_name": "the_default", "rendered_like": [], "names": []}, "The template renders one prompt whatever level is named"))
        self.assertEqual(names(lambda on, level: "<%s>" % (level or "medium")), ({"unknown_name": "a_prompt_of_its_own", "rendered_like": [], "names": []},  # LLM-jp's kind: also no switch
                                                                                 "The template renders a prompt of its own for any name of a level, also for one that does not exist, so it does not show which levels it has"))
        # An unknown name gets the default: `medium` may be one of those, so nothing says that the default is called so.
        self.assertEqual(names(lambda on, level: "<%s>" % (level if level in ("low", "high") else "other"))[0], {"unknown_name": "the_default", "rendered_like": [], "names": ["low", "high"]})
        self.assertIsNone(self.shown(lambda on, level: 500, None)["level_names"])
        self.assertNotIn("level_names", self.shown(known("high", "low")))  # a run at a declared level asks nothing more
        self.assertNotIn("level_names", self.shown(known("high", "low"), None, thinking="off"))

    def test_the_proof_of_the_setting_that_is_asked_is_said_before_the_first_question(self):
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        another = "Shown before the first question: the server's prompt is another one than "
        for behavior, more, server, line in (
                ({"thinks": "if_asked"}, {"thinking": "off"}, {}, "asked with thinking off. %swith thinking on" % another),
                ({"thinks": "if_asked", "levels": ["low", "high"]}, {"thinking": "off"}, {"reasoning_levels": ["low", "high"]}, "asked with thinking off. %swith thinking on and than at low, high effort" % another),
                ({"thinks": True}, {}, {}, "asked with thinking on. %swith thinking off. The template renders one prompt whatever level is named" % another),
                ({"thinks": True, "levels": ["low", "high"]}, {}, {"reasoning_effort": "high", "reasoning_levels": ["low", "high"]}, "asked with thinking at high effort. %sat low effort" % another),
                ({"thinks": True, "switch": False}, {}, {}, "asked with thinking on. NOT SHOWN before the first question: on and off render alike. The template renders one prompt whatever level is named")):
            with self.subTest(line):
                request, said = dict(make_request(self.work, **behavior), protocol="reference_v1", sampler=quoted, **more), []
                request["server"].update(server)
                self.assertEqual(self.run_lane(request, say=said.append)["state"], "complete")
                self.assertIn(line, said)
                self.assertLess(said.index("loading the model"), said.index(line))
                self.assertLess(said.index(line), next(place for place, one in enumerate(said) if "items answered" in one))
                shutil.rmtree(self.out)

    def test_a_chosen_seed_is_sent_recorded_and_used_again_for_the_regrade(self):
        source = "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40)
        request = dict(make_request(self.work, thinks=True), protocol="reference_v1", seed=7, sampler={"source": source, "settings": {"temperature": 0.6}})
        report = self.run_lane(request)
        sent = Path(request["model"]["path"] + ".requests").read_text().splitlines()
        self.assertEqual((len(sent), {json.loads(body)["seed"] for body in sent}), (4, {7}))
        self.assertEqual((report["state"], report["identity"]["generation"]["seed"]), ("complete", 7))
        self.assertEqual(lane.generation_config(lane._asked(report["identity"])), report["identity"]["generation"])

    def test_lengths_and_times_are_reported_for_complete_runs_only(self):
        (self.home / "venv/bin/fail").write_text("")
        request = make_request(self.work)
        self.assertIsNone(self.run_lane(request)["observed"])
        (self.home / "venv/bin/fail").unlink()
        found = self.run_lane(request, resume=True)["observed"]
        self.assertEqual((found["scheduled"], found["output_tokens"]["total"], found["seconds"]["median"], found["output_tokens_per_item_limit"]), (4, 240, 0.1, 256))
        self.assertEqual((found["metrics"]["prompt_level_loose"]["correct_and_finished"], found["metrics"]["prompt_level_strict"]["correct_and_finished"]), (2, 1))

    def test_sampling_runs_need_every_requested_sampler_in_the_chain(self):
        request = {"protocol": "reference_v1", "sampler": {"settings": {"temperature": 0.6, "top_k": 20, "top_p": 0.9}}}
        good = {"samplers": [lane.sampler(request)], "lengths": [5], "sampler_chains": ["logits -> ?penalties -> top-k -> top-p -> ?min-p -> temp-ext -> dist"]}
        self.assertIsNone(lane.evidence_problem(request, good, []))
        for chain in ("logits -> temp-ext -> dist", "logits -> top-k -> top-p -> temp-ext -> greedy", "logits -> ?top-k -> top-p -> temp-ext -> dist"):
            self.assertEqual(lane.evidence_problem(request, dict(good, sampler_chains=[chain]), []), "server_used_another_sampler")

    def test_each_reply_needs_its_own_generation_of_the_same_length(self):
        request = {"protocol": "paired_v1"}
        good = {"samplers": [lane.sampler(request)], "lengths": [5, 7, 7, 9], "sampler_chains": ["logits -> temp-ext -> greedy"]}
        replies = [{"model_reply": True, "output_tokens": n} for n in (7, 5, 7)]
        self.assertIsNone(lane.evidence_problem(request, good, replies))
        for lengths in ([5, 7, 9], [], [5, 7, 8]):
            self.assertIn("account", lane.evidence_problem(request, dict(good, lengths=lengths), replies))
        for samplers in ([], good["samplers"] + [{"temperature": 0.0}]):
            self.assertIn("sampler", lane.evidence_problem(request, dict(good, samplers=samplers), replies))
        for chains in ([], ["logits -> top-k -> dist"], good["sampler_chains"] + ["logits -> dist"]):
            self.assertIn("greedily", lane.evidence_problem(request, dict(good, sampler_chains=chains), replies))

    def test_reads_the_real_servers_log_lines(self):
        """Saved from llama-server b13368 running LFM3-1.7B, whose file sets a repetition penalty."""
        evidence = lane._server_evidence(Path(__file__).with_name("llama_server_b13368_one_reply.txt"))
        self.assertEqual((evidence["generations"], evidence["lengths"], evidence["samplers"][0]["repeat_penalty"]), (1, [12], 1.1))
        self.assertTrue(evidence["sampler_chains"][0].endswith("-> greedy"))

    def test_replies_made_before_a_kill_are_accounted_for_after_it(self):
        request = make_request(self.work, delay=0.4)
        self.interrupted(request)
        record = json.loads((self.out / "run.json").read_text())
        record["attempts"][0].pop("server_logged")
        record["attempts"][0]["outcome"] = "running"
        (self.out / "run.json").write_text(json.dumps(record))
        self.assertEqual(self.run_lane(request, resume=True)["state"], "complete")

    def test_command_line_exit_codes(self):
        path = self.work / "request.json"
        args = ["public-benchmark", "run", "--request-file", str(path), "--output", str(self.out)]
        with mock.patch.dict(os.environ, INFERGRADE_HARNESS_CACHE_DIR=str(self.work / "cache")), \
                contextlib.redirect_stdout(io.StringIO()) as stdout, contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(cli.main(args), 2)
            path.write_text(json.dumps(dict(make_request(self.work), simulate=True)))
            self.assertEqual(cli.main(args), 2)
            self.assertIn("unknown fields: 'simulate'", stderr.getvalue())
            path.write_text(json.dumps(make_request(self.work)))
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(cli.main(args), 0)
        self.assertEqual(json.loads(stdout.getvalue())["state"], "complete")
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(cli.main(["public-benchmark", "rescore", "--output", str(self.work / "nothing")]), 2)
            (self.out / "report.json").write_text("[]")
            self.assertEqual(cli.main(["public-benchmark", "rescore", "--output", str(self.out)]), 2)
        self.assertNotIn("Traceback", stderr.getvalue())


class CutOffTests(unittest.TestCase):
    """The server's finish reason says whether a reply ran into its limit. Its length decides only without one."""
    CAP = 1024

    def item(self, stop, tokens, error=None):
        return lane._item("q", "The answer is (A).", stop, 200, tokens, 1.5, error, {"correct": 1.0}, ("correct",), self.CAP)

    def shown(self, stop, tokens):
        item = self.item(stop, tokens)
        return item["hit_token_cap"], item["model_reply"], item["status"], public_harness_evidence.finished(item)

    def test_a_reply_that_ended_by_itself_at_exactly_the_limit_is_whole(self):
        self.assertEqual(self.shown("stop", self.CAP), (False, True, "graded", True))

    def test_a_reply_the_server_stopped_at_the_limit_is_cut_off(self):
        self.assertEqual(self.shown("max_tokens", self.CAP), (True, True, "graded", False))
        self.assertEqual(self.shown("max_tokens", self.CAP - 1), (True, True, "graded", False), "the reason decides, also below the limit")

    def test_without_a_usable_reason_reaching_the_limit_counts_as_cut_off(self):
        for stop in (None, "", "unknown", "length", "model_length", "tool_calls", "content_filter"):
            with self.subTest(stop=stop):
                self.assertEqual(self.shown(stop, self.CAP), (True, False, "ungraded", False))
                self.assertEqual(self.shown(stop, self.CAP - 1)[:3], (False, False, "ungraded"))

    def test_a_reply_that_ended_by_itself_below_the_limit_is_whole(self):
        for tokens in (1, self.CAP - 1):
            self.assertEqual(self.shown("stop", tokens), (False, True, "graded", True))

    def test_a_reply_longer_than_the_limit_is_still_no_reply_whatever_the_reason(self):
        for stop in ("stop", "max_tokens", None):
            with self.subTest(stop=stop):
                self.assertEqual(self.shown(stop, self.CAP + 1), (True, False, "ungraded", False))

    def test_a_reply_without_a_length_is_not_called_cut_off_by_its_length(self):
        self.assertEqual(self.shown("stop", None)[:3], (False, False, "ungraded"))
        self.assertEqual(self.shown("max_tokens", None)[:3], (True, False, "ungraded"))

    def test_the_summary_counts_only_replies_that_were_cut_off(self):
        items = [self.item("stop", self.CAP), self.item("stop", 5), self.item("max_tokens", self.CAP), self.item(None, self.CAP), self.item("stop", self.CAP + 1),
                 {"item_id": "never asked", "status": "missing", "scores": None}]
        summary = lane.summarize(items, ("correct",))
        self.assertEqual((summary["scheduled"], summary["graded"], summary["ungraded"], summary["missing"], summary["hit_token_cap"]), (6, 3, 2, 1, 3))
        whole = [self.item("stop", self.CAP), self.item("stop", self.CAP)]
        self.assertEqual(lane.summarize(whole, ("correct",))["hit_token_cap"], 0)
        seen = public_harness_evidence.observed(whole, ("correct",), (), self.CAP)
        self.assertEqual((seen["finished"], seen["cut_off"], seen["metrics"]["correct"]["correct_and_finished"]), (2, 0, 2))
        # The curve counts replies that finished in fewer tokens, so its last point leaves these two out.
        self.assertEqual(seen["metrics"]["correct"]["correct_and_finished_within_tokens"][-1], {"tokens": self.CAP, "items": 0, "share": 0.0})


class WithoutAGradeTests(unittest.TestCase):
    """A few scheduled items without a grade count as not right and leave the score standing. More than a few leave none."""

    def items(self, right, wrong, ungraded=0, missing=0, duplicated=0, metric="correct"):
        made = [lane._item("r%d" % n, "A", "stop", 10, 5, 1.0, None, {metric: 1.0}, (metric,), 64) for n in range(right)]
        made += [lane._item("w%d" % n, "B", "stop", 10, 5, 1.0, None, {metric: 0.0}, (metric,), 64) for n in range(wrong)]
        made += [lane._item("u%d" % n, "C", "stop", 10, 5, 1.0, None, None, (metric,), 64) for n in range(ungraded)]
        made += [{"item_id": "m%d" % n, "status": "missing", "scores": None} for n in range(missing)]
        return made + [{"item_id": "d%d" % n, "status": "duplicated", "scores": None} for n in range(duplicated)]

    def score(self, *counts, **more):
        summary = lane.summarize(self.items(*counts, **more), ("correct",))
        return summary["scores"] and summary["scores"]["correct"]["rate"], summary.get("without_a_grade")

    def test_one_item_in_twenty_may_have_no_grade(self):
        # 300 questions, half of them right: the interval is 5.6 points to each side, so one in twenty decides. 15 is the most.
        rate, lost = self.score(150, 135, 10, 5)
        self.assertEqual((rate, lost["items"], lost["share"], lost["kinds"], lost["counted_as_not_right"]), (0.5, 15, 0.05, {"no_reply_saved": 5, "reply_not_graded": 10}, True))
        self.assertEqual((lost["limit"]["items"], lost["limit"]["share"], round(lost["limit"]["half_interval"], 4)), (15, 0.05, 0.0562))
        self.assertEqual(lost["scores_if_all_were_right"], {"correct": {"passed": 165, "rate": 0.55}}, "the upper bound")
        rate, lost = self.score(150, 134, 16)
        self.assertEqual((rate, lost["items"], lost["counted_as_not_right"], lost["scores_if_all_were_right"], lost["limit"]["items"]), (None, 16, False, None, 15))
        self.assertEqual(self.score(150, 150), (0.5, None), "a run in which every item has a grade says nothing about it")
        self.assertNotIn("without_a_grade", lane.summarize(self.items(150, 150), ("correct",)))

    def test_and_never_more_than_half_the_width_of_the_scores_own_interval(self):
        # Nothing right among 300: the interval reaches 1.26 points up, so half of it is 0.63 points, which is 1.9 questions.
        rate, lost = self.score(0, 299, 1)
        self.assertEqual((rate, lost["counted_as_not_right"], lost["limit"]["items"], lost["scores_if_all_were_right"]["correct"]["passed"]), (0.0, True, 1, 1))
        rate, lost = self.score(0, 298, 2)
        self.assertEqual((rate, lost["counted_as_not_right"], lost["limit"]["items"]), (None, False, 1))
        # Everything else right: 299 of 300 with one reply that could not be graded keeps its score, and the bound says 100%.
        rate, lost = self.score(299, 0, 1)
        self.assertEqual((rate, lost["counted_as_not_right"], lost["scores_if_all_were_right"]["correct"]["rate"]), (299 / 300, True, 1.0))

    def test_a_panel_of_fewer_than_twenty_may_have_one(self):
        for size in (12, 6):
            rate, lost = self.score(size // 2, size // 2 - 1, 1)
            self.assertEqual((rate, lost["counted_as_not_right"], lost["limit"]["items"]), (0.5, True, 1), size)
            self.assertEqual(self.score(size // 2, size // 2 - 2, 2)[0], None, size)
        self.assertEqual(self.score(0, 0, 1)[0], None, "a panel of one item that has no grade has no score")

    def test_an_item_that_was_recorded_twice_leaves_no_score_however_few(self):
        rate, lost = self.score(150, 149, duplicated=1)
        self.assertEqual((rate, lost), (None, None))
        rate, lost = self.score(150, 148, 1, duplicated=1)
        self.assertEqual((rate, lost["items"], lost["counted_as_not_right"]), (None, 1, False))
        self.assertEqual(lane.no_score(lane.summarize(self.items(150, 148, 1, duplicated=1), ("correct",)), lane.RECORDED_TWICE)["reason"], lane.RECORDED_TWICE)

    def test_every_answer_without_a_grade_is_no_score_and_not_zero_percent(self):
        summary = lane.summarize(self.items(0, 0, 400), ("correct",))
        self.assertEqual((summary["scores"], summary["graded"], summary["without_a_grade"]["limit"]), (None, 0, {"items": 20, "share": 0.05, "half_interval": None}))
        self.assertEqual(lane.no_score(summary, lane.TOO_MANY_WITHOUT_A_GRADE)["words"], "400 of 400 items have no grade (400 whose reply the harness gave no grade), and a score can stand "
                                                                                       "beside at most 20 here. Nothing was scored: this is not a score of 0%")
        self.assertEqual(lane.caveats(summary), [], "a caveat stands beside a score, and here is none")

    def test_the_kinds_are_named(self):
        cap = 64
        items = [lane._item("a", "A", "stop", 10, 5, 1.0, None, {"correct": 1.0}, ("correct",), cap) for _ in range(96)]
        items += [lane._item("b", "A", "stop", 10, 5, 1.0, None, None, ("correct",), cap),                # a reply, and no grade for it
                  lane._item("c", "A", "model_length", None, None, None, None, {"correct": 1.0}, ("correct",), cap),  # a server error saved as a reply
                  lane._item("d", "A", "stop", 10, cap + 1, 1.0, None, {"correct": 1.0}, ("correct",), cap),  # a reply longer than its limit
                  {"item_id": "e", "status": "missing", "scores": None}]
        lost = lane.summarize(items, ("correct",))["without_a_grade"]
        self.assertEqual((lost["kinds"], lost["counted_as_not_right"]), ({"no_reply_saved": 1, "no_usable_reply": 2, "reply_not_graded": 1}, True))
        (caveat,) = lane.caveats(lane.summarize(items, ("correct",)))
        self.assertIn("(1 without a saved reply, 2 whose saved reply is no finished reply of the model, 1 whose reply the harness gave no grade)", caveat["words"])
        # The lengths and times of a report read such items too.
        seen = public_harness_evidence.observed(items, ("correct",), (), cap)
        self.assertEqual((seen["scheduled"], seen["finished"], seen["cut_off"], seen["metrics"]["correct"]["correct"]), (100, 96, 1, 96))

    def test_a_score_that_is_a_fraction_counts_them_as_zero_and_has_the_share_alone_as_its_limit(self):
        items = self.items(95, 0, 5, metric="mrcr_score")
        for item in items[:95]:
            item["scores"] = {"mrcr_score": 0.5}
        summary = lane.summarize(items, ("mrcr_score",))
        self.assertEqual((summary["scores"], summary["without_a_grade"]["limit"], summary["without_a_grade"]["scores_if_all_were_right"]),
                         ({"mrcr_score": {"mean": 0.475}}, {"items": 5, "share": 0.05, "half_interval": None}, {"mrcr_score": {"mean": 0.525}}))
        items.append({"item_id": "x", "status": "missing", "scores": None})
        self.assertIsNone(lane.summarize(items, ("mrcr_score",))["scores"])

    def test_scicode_still_needs_a_grade_for_every_problem(self):
        problems = self.items(64, 0, 1, metric="main_problem")
        for problem in problems[:64]:
            problem["scores"]["subproblems"] = 4
        lost = lane.without_a_grade(problems, ("subproblems", "main_problem"))
        self.assertEqual((lost["counted_as_not_right"], lost["limit"]["items"]), (False, 0))
        self.assertIn("this score needs a grade for every item", lane.no_score({"scheduled": 65, "duplicated": 0, "without_a_grade": lost}, lane.TOO_MANY_WITHOUT_A_GRADE)["words"])


class AccountingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.rows = [{"key": "a", "prompt": "qa"}, {"key": "b", "prompt": "qb"}]
        for kind in ("predictions", "reviews"):
            (self.work / kind / "m").mkdir(parents=True)

    def messages(self, row, reply):
        return [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": reply}]

    def prediction(self, index, row=None, reply="x", **extra):
        row = row or self.rows[index]
        return json.dumps({"index": index, "metadata": row, "messages": self.messages(row, reply), "model_output": dict(
            {"usage": {"output_tokens": 3}, "choices": [{"message": {"content": reply}, "stop_reason": "stop"}]}, **extra)}) + "\n"

    def review(self, index, row=None, reply="x", status="success", value=1.0):
        row = row or self.rows[index]
        return json.dumps({"index": index, "messages": self.messages(row, reply), "sample_score": {
            "sample_metadata": row, "score": {"status": status, "value": {name: value for name in lane.METRICS["ifbench"]}}}}) + "\n"

    def statuses(self, predictions, reviews):
        (self.work / "predictions/m/ifbench_default.jsonl").write_text(predictions)
        (self.work / "reviews/m/ifbench_default.jsonl").write_text(reviews)
        items = lane.ingest(self.work, "m", {"benchmark": "ifbench", "harness": "evalscope", "item_ids": ["a", "b"]}, self.rows, 10)
        self.assertTrue(lane.summarize(items, lane.METRICS["ifbench"])["scores"] is None or {i["status"] for i in items} == {"graded"})
        return [item["status"] for item in items]

    def test_killed_attempt_recovers_only_its_server_generations(self):
        request, out = make_request(self.work), self.work / "out"
        out.mkdir()
        server_log = out / "private/server.log"
        write = lane.write_json_atomic

        def interrupt(path, value):
            write(path, value)
            raise KeyboardInterrupt  # after saving the running attempt, before launching any process

        with contextlib.ExitStack() as stack:
            for name, value in (("_verified", {}), ("_free_port", 8080), ("read_rows", []), ("machine_sample", {"pressure_level": 1, "swap_used_mb": 0}),
                                ("competing_benchmark", False), ("readiness_problem", None), ("ingest", [])):
                stack.enter_context(mock.patch.object(lane, name, return_value=value))
            stack.enter_context(mock.patch.object(lane, "write_json_atomic", side_effect=interrupt))
            for n in range(3):
                with self.assertRaises(KeyboardInterrupt):
                    lane._run_locked(request, out, self.work, bool(n), print, 1)
                attempts = lane._load(out / "run.json")["attempts"]
                for previous in attempts[:-1]:
                    self.assertEqual(previous["outcome"], "killed")
                    self.assertEqual(previous["server_logged"]["generations"], 1)
                    self.assertEqual(previous["server_logged"]["output_tokens"], previous["number"])
                with server_log.open("ab") as log:
                    log.write(("print_timing: slot | eval time = 150 ms / %d tokens\n" % (n + 1)).encode())

    def test_anything_but_one_graded_reply_per_item_is_counted_and_never_scores(self):
        p, r = self.prediction, self.review
        both = r(0) + r(1)
        for label, predictions, reviews, expected in (
            ("complete", p(0) + p(1), both, ["graded", "graded"]),
            ("any order", p(1) + p(0), r(1) + r(0), ["graded", "graded"]),
            ("two replies", p(0) * 2 + p(1), both, ["duplicated", "graded"]),
            ("two grades", p(0) + p(1), both + r(0, value=0.0), ["duplicated", "graded"]),
            ("partial last line", p(0) + p(1)[:40], r(0), ["graded", "missing"]),
            ("harness error", p(0, error="timeout") + p(1), both, ["ungraded", "graded"]),
            ("no choices", p(0, choices=[]) + p(1), both, ["ungraded", "graded"]),
            ("server error as reply", p(0, usage=None, choices=[{"message": {"content": "x"}, "stop_reason": "model_length"}]) + p(1),
             both, ["ungraded", "graded"]),
            ("failed grade", p(0) + p(1), r(0) + r(1, status="failed"), ["graded", "ungraded"]),
            ("fractional grade", p(0) + p(1), r(0) + r(1, value=0.5), ["graded", "ungraded"]),
        ):
            with self.subTest(label):
                self.assertEqual(self.statuses(predictions, reviews), expected)

    def test_a_conversation_is_bound_by_every_message_and_scored_as_a_fraction(self):
        asked = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}]
        row = {"random_string_to_prepend": "x1", "prompt": json.dumps(asked)}
        panel = {"benchmark": "openai_mrcr", "harness": "evalscope", "item_ids": ["x1"]}

        def ingest(messages=asked, score=0.25, identifier="x1"):
            entry = {"index": 0, "messages": messages + [{"role": "assistant", "content": "r"}], "metadata": {"random_string_to_prepend": identifier},
                     "model_output": {"usage": {"output_tokens": 3}, "choices": [{"message": {"content": "r"}, "stop_reason": "stop"}]},
                     "sample_score": {"sample_metadata": {"random_string_to_prepend": identifier}, "score": {"status": "success", "value": {"mrcr_score": score}}}}
            for kind in ("predictions", "reviews"):
                (self.work / kind / "m/openai_mrcr_default.jsonl").write_text(json.dumps(entry) + "\n")
            return lane.ingest(self.work, "m", panel, [row], 10)

        self.assertEqual(lane.summarize(ingest(), ("mrcr_score",))["scores"], {"mrcr_score": {"mean": 0.25}})
        self.assertEqual([ingest(score=score)[0]["status"] for score in (0.0, 1.0, 1.5, -0.1, None, float("nan"))], ["graded"] * 2 + ["ungraded"] * 4)
        for change in ({"identifier": "x2"}, {"messages": asked[2:]}, {"messages": asked[:1] + [{"role": "assistant", "content": "other"}] + asked[2:]},
                       {"messages": [dict(asked[0], role="system")] + asked[1:]}):
            with self.subTest(change=change), self.assertRaisesRegex(lane.HarnessError, "does not belong"):
                ingest(**change)

    def test_a_large_dataset_is_fetched_only_when_asked_for(self):
        spec = {"packages": [], "files": [], "lock_sha256": "x", "name": "evalscope", "scorers": {"big": {
            "base_url": "https://example.invalid/", "on_request": True, "files": {"a/b.parquet": {"sha256": hashlib.sha256(b"data").hexdigest(), "size_bytes": 4}}}}}
        panel = {"benchmark": "big", "dataset": {"file": "a/b.parquet"}, "item_ids": ["1"]}
        target = self.work / "scorers/big/a/b.parquet"
        with mock.patch.object(lane, "harness_pins", return_value=spec), mock.patch.object(lane, "_install", return_value=self.work), \
                mock.patch.object(lane, "_site_packages", return_value=self.work), mock.patch.object(lane, "_download", return_value=b"data") as fetch:
            lane.prepare(self.work, name="evalscope")
            lane._verify_files(self.work, spec)
            with self.assertRaisesRegex(lane.HarnessError, "prepare --data big"):
                lane.read_rows(self.work, panel)
            self.assertFalse(fetch.called)
            for _ in range(2):
                lane.prepare(self.work, name="evalscope", data=("big",))
            self.assertEqual((fetch.call_count, target.read_bytes()), (1, b"data"))
            target.write_bytes(b"other")
            lane._verify_files(self.work, spec)  # other panels are not affected
            with mock.patch.object(lane, "load_pins", return_value=spec), self.assertRaisesRegex(lane.HarnessError, "is damaged"):
                lane.read_rows(self.work, panel)
            lane.prepare(self.work, name="evalscope", data=("big",))
            self.assertEqual((fetch.call_count, target.read_bytes()), (2, b"data"))
            with self.assertRaisesRegex(lane.HarnessError, "no separate dataset"):
                lane.prepare(self.work, name="evalscope", data=("ifbench",))

    def test_a_panel_that_pins_its_own_file_fetches_only_that_file_and_renames_no_prepared_harness(self):
        pin = {"sha256": hashlib.sha256(b"data").hexdigest(), "size_bytes": 4}
        spec = {"packages": [], "files": [], "lock_sha256": "x", "name": "evalscope", "scorers": {
            "big": {"base_url": "https://example.invalid/", "on_request": True, "files": {"a.parquet": pin}}, "small": {"files": {}}}}
        panel = {"panel_id": "own-v1", "benchmark": "big", "dataset": {"file": "b/c.parquet", **pin}, "item_ids": ["1"]}
        target, before = self.work / "scorers/big/b/c.parquet", lane._digest(spec)
        with mock.patch.object(lane, "harness_pins", return_value=spec), mock.patch.object(lane, "_install", return_value=self.work), \
                mock.patch.object(lane, "load_panel", return_value=panel), mock.patch.object(lane, "_download", return_value=b"data") as fetch:
            with self.assertRaisesRegex(lane.HarnessError, "not here yet; run `infergrade public-benchmark prepare --panel own-v1`"):
                lane.read_rows(self.work, panel)
            for _ in range(2):
                lane.prepare(self.work, name="evalscope", panels=("own-v1",))
            fetch.assert_called_once_with("https://example.invalid/b/c.parquet", pin["sha256"], 4)
            self.assertEqual((target.read_bytes(), (self.work / "scorers/big/a.parquet").exists(), lane._digest(spec)), (b"data", False, before))
            target.write_bytes(b"other")
            with self.assertRaisesRegex(lane.HarnessError, "damaged; run `infergrade public-benchmark prepare --panel own-v1`"):
                lane.read_rows(self.work, panel)
            panel["benchmark"] = "small"
            with self.assertRaisesRegex(lane.HarnessError, "no separate dataset is called own-v1"):
                lane.prepare(self.work, name="evalscope", panels=("own-v1",))
        parser = argparse.ArgumentParser()
        lane.add_arguments(parser)
        for harness, wanted in (("inspect", {}), ("evalscope", {"evalscope": ("mrcr-2needle-12-v1",)}),
                                ("all", {"aiperf": (), "evalscope": ("mrcr-2needle-12-v1",), "inspect": ()})):
            with self.subTest(harness), mock.patch.object(lane, "prepare") as prepare, mock.patch("builtins.print"):
                code = lane.command(parser.parse_args(["prepare", "--harness", harness, "--panel", "mrcr-2needle-12-v1"]))
                self.assertEqual((code, {call.args[2]: call.args[4] for call in prepare.call_args_list}), (0 if wanted else 2, wanted))

    def test_a_benchmark_logged_in_one_file_per_subject_keeps_panel_order(self):
        rows = [{"uuid": u, "field": f, "question": "q" + u, "options": ["x", "y"]} for u, f in (("a", "Law"), ("b", "Art, Music"), ("c", "Law"))]
        panel = {"benchmark": "super_gpqa", "harness": "evalscope", "item_ids": ["a", "b", "c"]}

        def save(order, last="A) x\nB) y"):
            for kind in ("predictions", "reviews"):
                for path in (self.work / kind / "m").glob("*"):
                    path.unlink()
            count = {}
            for row, score in order:
                index = count[row["field"]] = count.get(row["field"], -1) + 1
                asked = {"role": "user", "content": "Answer this.\n\n%s\n\n%s" % (row["question"], last)}
                both = {"index": index, "messages": [asked, {"role": "assistant", "content": "r"}], "metadata": {"uuid": row["uuid"]},
                        "model_output": {"usage": {"output_tokens": 3}, "choices": [{"message": {"content": "r"}, "stop_reason": "stop"}]},
                        "sample_score": {"sample_metadata": {"uuid": row["uuid"]}, "score": {"status": "success", "value": {"accuracy": score}}}}
                for kind in ("predictions", "reviews"):
                    with (self.work / kind / "m" / ("super_gpqa_%s.jsonl" % row["field"])).open("a") as out:
                        out.write(json.dumps(both) + "\n")
            return lane.ingest(self.work, "m", panel, rows, 10)

        items = save([(rows[1], 1.0), (rows[0], 0.0), (rows[2], 1.0)])
        self.assertEqual([(item["item_id"], item["scores"]["accuracy"]) for item in items], [("a", 0.0), ("b", 1.0), ("c", 1.0)])
        self.assertEqual(lane.progress(self.work, "m", panel), (3, 9))
        self.assertEqual(len(lane.native_logs(self.work, "m", panel)), 4)
        for order, last, message in (([(rows[2], 1.0), (rows[0], 1.0)], "A) x\nB) y", "does not belong"), ([(rows[0], 1.0)], "A) y\nB) x", "does not belong"),
                                     ([(dict(rows[0], field="History"), 1.0)], "A) x\nB) y", "never scheduled")):
            with self.subTest(message=message, last=last), self.assertRaisesRegex(lane.HarnessError, message):
                save(order, last)

    def test_logs_that_belong_to_other_items_or_replies_are_refused(self):
        a, b = self.rows
        p, r = self.prediction, self.review
        both = p(0) + p(1)
        edited = dict(a, prompt="different question")
        for label, predictions, reviews, message in (
            ("replies in another order", p(0, b) + p(1, a), "", "does not belong"),
            ("grades in another order", both, r(0, b) + r(1, a), "does not belong"),
            ("same id, other question", p(0, edited) + p(1), "", "does not belong"),
            ("no item id", p(0).replace('"metadata"', '"other"') + p(1), "", "does not belong"),
            ("grade without a pinned id", both, r(0).replace('"sample_metadata"', '"other"'), "does not belong"),
            ("grade of an older reply", both, r(0, reply="old") + r(1), "different reply"),
            ("unscheduled reply", p(0).replace('"index": 0', '"index": 7'), "", "never scheduled"),
            ("unscheduled grade", both, r(0).replace('"index": 0', '"index": 7'), "never scheduled"),
        ):
            with self.subTest(label), self.assertRaisesRegex(lane.HarnessError, message):
                self.statuses(predictions, reviews)

    def test_no_replies_means_no_statement_about_thinking(self):
        seen = {"thinking_switch": True, "chat_template_sha256": "x"}
        empty = {"items_with_reasoning": 0, "missing": 2, "duplicated": 0}
        self.assertEqual(lane.reasoning_verdict(seen, empty), "unknown")
        self.assertEqual(lane.reasoning_verdict(None, dict(empty, missing=0)), "unknown")
        self.assertEqual(lane.reasoning_verdict(dict(seen, thinking_switch=None), dict(empty, missing=0)), "unknown")


class InspectLogTests(unittest.TestCase):
    """Inspect's native log, read without Inspect."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.logs = Path(temporary.name)
        self.samples = [self.sample(7, "q7"), self.sample(9, "q9")]
        self.panel = {"benchmark": "mmlu_pro", "harness": "inspect", "item_ids": [9, 7], "strata": ["math", "law"],
                      "item_sha256": [lane.inspect_log.item_digest(s) for s in reversed(self.samples)],
                      "sent_sha256": [hashlib.sha256(s["messages"][0]["content"].encode()).hexdigest() for s in reversed(self.samples)]}

    def sample(self, item, question, grade="C", reply="ANSWER: A", **output):
        return {"id": item, "input": question, "choices": ["x", "y"], "target": "A",
                "messages": [{"role": "user", "content": "Question: %s Options: x y" % question}, {"role": "assistant", "content": reply}],
                "output": dict({"choices": [{"message": {"content": reply}, "stop_reason": "stop"}], "time": 1.0,
                                "usage": {"input_tokens": 5, "output_tokens": 6}}, **output),
                "scores": {"choice": {"value": grade, "reason": None}} if grade else {}}

    def ingest(self, samples, name="2026-01-01_a.json"):
        (self.logs / name).write_text(json.dumps({"samples": samples}))
        return lane.ingest(self.logs, "m", self.panel, [], 100)

    def test_items_come_back_in_panel_order_with_grades(self):
        items = self.ingest([self.samples[0], self.sample(9, "q9", grade="I")])
        self.assertEqual([(i["item_id"], i["status"], i["scores"], i["stratum"]) for i in items],
                         [(9, "graded", {"correct": 0.0}, "math"), (7, "graded", {"correct": 1.0}, "law")])

    def test_anything_incomplete_is_counted_and_never_scores(self):
        good = self.samples[1]
        for label, samples, expected in (
                ("missing", [good], ["graded", "missing"]), ("duplicated", [good, good, self.samples[0]], ["duplicated", "graded"]),
                ("no grade", [good, self.sample(7, "q7", grade=None)], ["graded", "ungraded"]),
                ("partial grade", [good, self.sample(7, "q7", grade="P")], ["graded", "ungraded"]),
                ("no answer counts as wrong", [good, self.sample(7, "q7", grade="N")], ["graded", "graded"]),
                ("server error", [good, self.sample(7, "q7", error="timeout")], ["graded", "ungraded"]),
                ("no usage", [good, self.sample(7, "q7", usage=None)], ["graded", "ungraded"]),
                ("no reply", [good, self.sample(7, "q7", choices=[])], ["graded", "missing"])):
            with self.subTest(label):
                items = self.ingest(samples)
                self.assertEqual([item["status"] for item in items], expected)
                scores = lane.summarize(items, ("correct",))["scores"]
                self.assertEqual(scores and scores["correct"]["passed"], 1 if expected == ["graded", "graded"] else None)

    def test_a_question_in_two_items_gets_both_replies_back_in_the_order_it_was_asked(self):
        samples = [self.sample(item, question, reply=reply) for item, question, reply in ((3, "same", "second"), (1, "same", "first"), (2, "other", "alone"))]
        (self.logs / "a.json").write_text(json.dumps({"eval": {"dataset": {"sample_ids": [1, 2, 3]}}, "samples": samples}))
        with lane._replay(lane.inspect_log.saved_replies(self.logs / "a.json")) as base:
            def ask(question):
                messages = [{"role": "user", "content": "Question: %s Options: x y" % question}]
                return lane._http_json(base + "/chat/completions", {"messages": messages})["choices"][0]["message"]["content"]
            self.assertEqual([ask("same"), ask("other"), ask("same"), ask("same"), ask("other")], ["first", "alone", "second", "second", "alone"])
            with self.assertRaises(urllib.error.HTTPError):
                ask("unknown")

    def test_every_reply_is_saved_at_once_on_a_panel_of_any_size(self):
        for name in ("mmlu-pro-28-v1", "bbeh-mini-460-v1", "mmlu-pro-compare-1000-v1"):
            words = lane.inspect_log._options(lane.load_panel(name), self.logs)
            self.assertEqual(words[words.index("--log-buffer") + 1], "1", name)

    def test_other_questions_answer_keys_and_replies_are_refused(self):
        changed = dict(self.samples[0], target="B")
        swapped = dict(self.samples[0], messages=self.samples[0]["messages"][:1] + [{"role": "assistant", "content": "other"}])
        extra = dict(self.samples[0], messages=[{"role": "system", "content": "be brief"}] + self.samples[0]["messages"])
        other = dict(self.samples[0], messages=[{"role": "user", "content": "What is 1+1?"}] + self.samples[0]["messages"][1:])
        # The question is still in there, but the choices are swapped and an instruction is added.
        reworded = dict(self.samples[0], messages=[{"role": "user", "content": "Be brief. Question: q7 Options: y x"}] + self.samples[0]["messages"][1:])
        for samples, message in (([self.sample(8, "q8")], "never scheduled"), ([reworded], "as the benchmark asks"), ([changed], "pinned question"),
                                 ([self.sample(7, "q8")], "pinned question"), ([swapped], "different reply"), ([extra], "as the benchmark asks"),
                                 ([other], "as the benchmark asks")):
            with self.subTest(message), self.assertRaisesRegex(lane.HarnessError, message):
                self.ingest(samples)

    def test_inspect_is_told_how_long_the_server_may_be_silent(self):
        """Its --timeout only ends its retries. The real one is read from the environment, and is 1800 seconds without it."""
        panel = {"benchmark": "mmlu_pro"}
        self.assertEqual(lane._inspect_env(Path("h"), panel, "u", Path("f"), 60)["INSPECT_HTTP_REQUEST_TIMEOUT"], "60")
        self.assertEqual(lane._inspect_env(Path("h"), panel, "u", Path("f"))["INSPECT_HTTP_REQUEST_TIMEOUT"], "7200")  # a regrade

    def test_the_answer_key_that_ifbench_is_regraded_with_is_the_pinned_one(self):
        """EvalScope puts the saved row's own values over those of the dataset."""
        row = {"key": "7", "prompt": "Say it.", "instruction_id_list": ["count:words", "format:x"], "kwargs": [{"N": 3}, {}]}
        asked = [{"role": "user", "content": "Say it."}]

        def refused(**changes):
            saved = {**row, **changes}
            return lane._binding_problem("ifbench", row, asked, {name: value for name, value in saved.items() if value is not None})
        self.assertFalse(refused())
        self.assertFalse(refused(kwargs=[{"N": 3.0, "keyword": None}, {"N": None, "keyword": None}]))  # as a table with one column for each name gives it
        for changes in ({"instruction_id_list": ["count:words"]}, {"instruction_id_list": ["format:x", "count:words"]}, {"instruction_id_list": None}, {"kwargs": [{"N": 2}, {}]},
                        {"kwargs": [{}, {}]}, {"kwargs": [{"N": 3}]}, {"kwargs": None}, {"kwargs": [{"N": 3}, {"keyword": "a"}]},
                        {"kwargs": [None, {}]}, {"kwargs": [3, {}]}, {"kwargs": {"N": 3}}, {"kwargs": "[]"}, {"instruction_id_list": "count:words"}, {"kwargs": [{"N": float("nan")}, {}]}):
            with self.subTest(changes):
                self.assertTrue(refused(**changes))
        row["kwargs"] = [{"N": 1, "words": ["a", 1]}, {}]
        self.assertFalse(refused(kwargs=[{"N": 1.0, "words": ["a", 1.0]}, {}]))
        for value in (True, "1", 1.5):  # in Python, True equals 1
            self.assertTrue(refused(kwargs=[{"N": value, "words": ["a", 1]}, {}]), value)
            self.assertTrue(refused(kwargs=[{"N": 1, "words": ["a", value]}, {}]), value)
        row["kwargs"] = [None, {}]  # a pinned row of another shape is no key either
        self.assertTrue(refused())

    def test_settings_inspect_picked_up_elsewhere_are_noticed(self):
        generation = lane.generation_config({"protocol": "paired_v1", "limits": {"output_tokens_per_item": 9, "request_timeout_seconds": 5}})
        good = {"model": "openai-api/local/m", "model_generate_config": dict(generation, max_connections=1, max_retries=2, stop_seqs=None)}
        for change, expected in (({}, None), ({"model": "openai-api/local/other"}, "harness_used_other_settings"),
                                 ({"model_generate_config": dict(good["model_generate_config"], stop_seqs=["Q"])}, "harness_used_other_settings"),
                                 ({"model_generate_config": dict(good["model_generate_config"], temperature=1.0)}, "harness_used_other_settings")):
            path = self.logs / "a.json"
            path.write_text(json.dumps({"eval": dict(good, **change)}))
            with self.subTest(change):
                self.assertEqual(lane.inspect_log.settings_problem(path, "m", generation), expected)
        # What one benchmark sets on top has to be in the log too, and nowhere else.
        history = {"reasoning_history": "none"}
        path.write_text(json.dumps({"eval": good}))
        self.assertEqual(lane.inspect_log.settings_problem(path, "m", generation, history), "harness_used_other_settings")
        path.write_text(json.dumps({"eval": dict(good, model_generate_config=dict(good["model_generate_config"], **history))}))
        self.assertEqual((lane.inspect_log.settings_problem(path, "m", generation, history), lane.inspect_log.settings_problem(path, "m", generation)),
                         (None, "harness_used_other_settings"))
        # A log that sent a thinking switch is not a run of the protocol that sends none.
        unswitched = dict(generation, extra_body={key: value for key, value in generation["extra_body"].items() if key != "chat_template_kwargs"})
        path.write_text(json.dumps({"eval": good}))
        self.assertEqual((lane.inspect_log.settings_problem(path, "m", unswitched), lane.inspect_log.settings_problem(path, "m", generation)), ("harness_used_other_settings", None))
        path.write_text(json.dumps({"eval": dict(good, model_generate_config=dict(good["model_generate_config"], extra_body=unswitched["extra_body"]))}))
        self.assertEqual((lane.inspect_log.settings_problem(path, "m", unswitched), lane.inspect_log.settings_problem(path, "m", generation)), (None, "harness_used_other_settings"))

    def test_the_fullest_log_wins_so_an_early_stop_loses_nothing(self):
        self.ingest(self.samples, "2026-01-01_a.json")
        self.assertEqual([i["status"] for i in self.ingest(self.samples[:1], "2026-01-02_b.json")], ["graded", "graded"])
        (self.logs / "2026-01-03_c.json").write_text('{"samples": [')
        self.assertEqual(lane.inspect_log.latest_log(self.logs).name, "2026-01-01_a.json")
        self.assertEqual(lane.progress(self.logs, "m", self.panel), (2, 12))

    def test_command_uses_public_options_only_and_resumes_from_a_log(self):
        panel = dict(self.panel, task="inspect_evals/mmlu_pro", task_args={"shuffle": False})
        generation = lane.generation_config({"protocol": "paired_v1", "limits": {"output_tokens_per_item": 9, "request_timeout_seconds": 5}})
        command = lane.inspect_log.command(Path("py"), panel, "m", generation, self.logs)
        self.assertEqual(command[1:8], ["-I", "-m", "inspect_ai", "eval", "inspect_evals/mmlu_pro", "-T", "shuffle=false"])
        self.assertEqual(command[command.index("--sample-id") + 1], "9,7")
        self.assertFalse({"--system-message", "--solver", "--prompt", "--cache", "--limit"} & set(command))
        self.assertEqual(json.loads(command[command.index("--extra-body") + 1])["chat_template_kwargs"], {"enable_thinking": False})
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        default = lane.generation_config({"protocol": "default_v1", "sampler": quoted, "limits": {"output_tokens_per_item": 9, "request_timeout_seconds": 5}})
        body = lane.inspect_log.command(Path("py"), panel, "m", default, self.logs)
        self.assertNotIn("enable_thinking", " ".join(body))
        self.assertNotIn("chat_template_kwargs", json.loads(body[body.index("--extra-body") + 1]))
        self.ingest(self.samples[:1])
        self.assertEqual(lane.inspect_log.command(Path("py"), panel, "m", generation, self.logs)[4], "eval-retry")


if __name__ == "__main__":
    unittest.main()
