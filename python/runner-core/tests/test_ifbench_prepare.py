"""No models, network, subprocess launches or real Packet A evidence."""
import contextlib
import io
import os
import zipfile
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ifbench_prepare as prep


class Prepare(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        base = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.packet = base / "packet-a"
        self.cache = base / "cache"
        runtime = self.packet / "assets" / prep.pilot.packet.RUNTIMES["cuda"] / "nested"
        runtime.mkdir(parents=True)
        (self.packet / "packet-a.tar.gz").touch()
        self.binary = runtime / "llama-server"
        self.binary.write_bytes(b"fixture")
        self.binary.chmod(0o700)
        self.lib = runtime / "libggml.so.1"
        self.lib.write_bytes(b"fixture")
        receipt = dict(binary=prep.pilot.sha(self.binary), libraries=prep.lane._libraries_digest(self.binary))
        self.prereq = stack.enter_context(mock.patch.object(prep.pilot, "prerequisite", return_value=receipt))
        self.start = stack.enter_context(mock.patch.object(prep.lane, "leashed"))
        self.child = self.start.return_value.__enter__.return_value
        self.child.wait.return_value = 0
        stack.enter_context(mock.patch.object(prep.shutil, "disk_usage")).return_value.free = 100 * 10**9
        stack.enter_context(mock.patch.object(sys, "platform", "linux"))

    def test_read_only_inspection(self):
        result = prep.check(self.packet, self.cache, "inspect")
        self.assertEqual(result["status"], "inspected")
        self.assertEqual(result["binary"], str(self.binary))
        self.assertFalse(self.cache.exists())
        self.prereq.assert_called_once_with(self.packet / "packet-a.tar.gz")
        self.start.assert_not_called()

    def test_runtime_changes_prevent_download(self):
        self.lib.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "runtime"):
            prep.check(self.packet, self.cache, "provision")
        self.lib.write_bytes(b"fixture")
        self.binary.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "runtime"):
            prep.check(self.packet, self.cache, "provision")
        self.start.assert_not_called()

    def test_ambiguous_or_invalid_packet(self):
        (self.binary.parent.parent / "llama-server").touch()
        with self.assertRaisesRegex(ValueError, "one original"):
            prep.check(self.packet, self.cache, "provision")
        self.prereq.side_effect = ValueError("not CUDA")
        with self.assertRaisesRegex(ValueError, "not CUDA"):
            prep.check(self.packet, self.cache, "provision")
        self.start.assert_not_called()

    def test_cache_guards(self):
        self.cache.mkdir(mode=0o700)
        (self.cache / "keep").touch()
        for path in (self.packet / "cache", self.cache, prep.lane.default_cache()):
            with self.assertRaises(ValueError):
                prep.check(self.packet, path, "provision")
        self.assertTrue((self.cache / "keep").exists())
        self.start.assert_not_called()

    def test_offline_verification(self):
        self.cache.mkdir(mode=0o700)
        (self.cache / "benchmark.lock").touch()
        model = self.cache / "assets" / prep.SPARK["file"]
        model.parent.mkdir()
        model.write_bytes(b"fake")
        with mock.patch.object(prep, "verify_tools") as verified, \
                mock.patch.dict(prep.SPARK, size_bytes=4, sha256=prep.pilot.sha(model)):
            self.assertEqual(prep.check(self.packet, self.cache)["status"], "verified")
            verified.assert_called_once()
            model.write_bytes(b"edit")
            with self.assertRaisesRegex(ValueError, "Spark"):
                prep.check(self.packet, self.cache)
        self.start.assert_not_called()

    def test_bounded_tools_then_spark_only(self):
        prep.provision(self.cache)
        self.assertEqual(self.child.wait.call_args_list, [mock.call(timeout=1200), mock.call(timeout=10800)])
        first, second = self.start.call_args_list
        self.assertIn("install_tools(cache)", first.args[0][5])
        self.assertIn("'small', 'cuda'", second.args[0][5])
        for call in (first, second):
            self.assertEqual(call.args[1]["HOME"], str(self.cache))
            self.assertIn(str(Path.home() / ".local/bin"), call.args[1]["PATH"].split(os.pathsep))
            self.assertEqual(call.args[2], self.cache / "prepare.log")

    def test_original_user_bin_available_after_home_change(self):
        with mock.patch.dict(os.environ, {"HOME": str(self.packet), "PATH": "/usr/bin:."}, clear=True):
            prep.provision(self.cache)
        env = self.start.call_args_list[0].args[1]
        self.assertEqual(env["PATH"], "/usr/bin:" + str(self.packet / ".local/bin"))
        self.assertEqual(env["HOME"], str(self.cache))
        local = self.packet / ".local/bin"
        local.mkdir(parents=True)
        for name in ("python3.12", "uv"):
            (local / name).touch(mode=0o700)
        # Exercise Runner's actual selection with a system 3.10 and uv-managed 3.12.
        spec = prep.lane.harness_pins(prep.lane.load_pins(), "evalscope")
        with mock.patch.dict(os.environ, dict(env, PATH=str(local)), clear=True), \
                mock.patch.object(subprocess, "run", side_effect=[
                    subprocess.CompletedProcess([], 0, "3 10"), subprocess.CompletedProcess([], 0, "3 12")
                ]) as probe:
            self.assertEqual(prep.lane._python_for(spec, None), str(local / "python3.12"))
            self.assertEqual(probe.call_args_list[0].args[0][0], sys.executable)
            self.assertEqual(prep.shutil.which("uv"), str(local / "uv"))

    def test_tool_failure_stops_before_spark(self):
        self.child.wait.return_value = 1
        with self.assertRaisesRegex(ValueError, "EvalScope preparation failed"):
            prep.provision(self.cache)
        self.start.assert_called_once()

    def test_punkt_pin_and_extracted_files(self):
        pin = prep.punkt_pin()
        spec = prep.lane.harness_pins(prep.lane.load_pins(), "evalscope")
        self.assertEqual(pin["size_bytes"], 13905355)
        self.assertIn("550b6625bcef1f2abff2ff770a5a0d272c9c6b2a", pin["url"])
        home = prep.lane.harness_home(spec, self.cache)
        folder = home / "nltk_data/tokenizers"
        folder.mkdir(parents=True)
        archive = folder / "fixture.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("punkt/english.pickle", b"fixture")
        data = archive.read_bytes()
        pin.update(size_bytes=len(data), sha256=prep.pilot.sha(archive))
        spec["nltk_data"] = []
        with mock.patch.object(prep, "punkt_pin", return_value=pin), \
                mock.patch.object(prep.lane, "harness_pins", return_value=spec), \
                mock.patch.object(prep.lane, "harness_home", return_value=home), \
                mock.patch.object(prep.lane, "prepare", return_value=home) as install, \
                mock.patch.object(prep.lane, "_download", return_value=data) as get, \
                mock.patch.object(prep.lane, "verify_prepared") as verified, \
                mock.patch.object(prep.pilot, "dataset") as dataset:
            prep.install_tools(self.cache)
            install.assert_called_once_with(self.cache, name="evalscope")
            get.assert_called_once_with(pin["url"], pin["sha256"], len(data))
            verified.assert_called_once_with(home, spec)
            dataset.assert_called_once_with(home)
            (folder / "punkt/english.pickle").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "extracted"):
                prep.verify_tools(self.cache)
            get.assert_called_once()

    def test_timeout_stops_before_model(self):
        self.child.wait.side_effect = subprocess.TimeoutExpired("fixture", 1200)
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(prep.main(["provision", "--packet-dir", str(self.packet), "--cache", str(self.cache)]), 2)
            self.assertIn("timed out", error.getvalue())
            self.start.return_value.__exit__.assert_called_once()
        self.start.assert_called_once()


if __name__ == "__main__":
    unittest.main()
