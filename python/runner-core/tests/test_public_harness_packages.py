"""Exercise prepare and verify with tiny temporary wheel records and no installations."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import base64
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from infergrade import public_harness as lane


class PackageCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "cache"
        self.lock = self.root / "deps.txt"
        self.lock.write_text("demo==1\n")
        digest = base64.urlsafe_b64encode(hashlib.sha256(b"x").digest()).rstrip(b"=").decode()
        self.entry = "demo/a.py,sha256=" + digest
        package = dict(name="demo", version="1", files_sha256=hashlib.sha256((self.entry + "\n").encode()).hexdigest())
        self.spec = dict(name="demo", packages=[package], lock_file=self.lock.name,
                         lock_sha256=lane._sha256_file(self.lock), scorers={}, files=[])
        self.builds = []
        for hook in (patch.object(lane, "_resources", return_value=self.root),
                     patch.object(lane, "load_pins", return_value={}),
                     patch.object(lane, "harness_pins", side_effect=lambda *_: self.spec),
                     patch.object(lane, "_python_for", return_value=sys.executable),
                     patch.object(lane.shutil, "which", return_value=None),
                     patch.object(lane.subprocess, "run", side_effect=self.install),
                     patch.object(lane, "_download", side_effect=lambda url, *_: url.encode())):
            hook.start()
            self.addCleanup(hook.stop)

    def install(self, cmd, **kwargs):
        if cmd[1:3] == ["-m", "venv"]:
            venv = Path(cmd[-1])
            self.builds.append(venv)
            (venv / "bin").mkdir(parents=True)
            (venv / "bin/python").touch(mode=0o700)
        else:
            self.assertEqual(cmd[1:4], ["-m", "pip", "install"])
            self.assertIn("--require-hashes", cmd)
            self.assertEqual(cmd[-1], str(self.lock))
            site = Path(cmd[0]).parents[1] / "lib/python3.12/site-packages"
            (site / "demo").mkdir(parents=True)
            (site / "demo/a.py").write_bytes(b"x")
            (site / "demo-1.dist-info").mkdir()
            (site / "demo-1.dist-info/RECORD").write_text(self.entry + ",1\n")
        return lane.subprocess.CompletedProcess(cmd, 0)

    def prepare(self, data):
        self.spec = dict(self.spec, files=[dict(path="data", url=data, max_bytes=100, sha256=hashlib.sha256(data.encode()).hexdigest())])
        return lane.prepare(self.cache, name="demo")

    def test_each_data_revision_is_verified_against_its_own_pins(self):
        first = self.prepare("one")
        before = self.spec
        second = self.prepare("two")
        self.assertNotEqual(first, second)
        self.assertEqual(len(self.builds), 1)
        self.assertTrue((first / "venv").samefile(second / "venv"))
        self.assertFalse(os.path.isabs(os.readlink(first / "venv")))
        self.assertEqual(lane.verify_prepared(first, before), lane.verify_prepared(second, self.spec))
        (second / "data").write_text("stale")
        with self.assertRaises(lane.HarnessError):
            lane.verify_prepared(second, self.spec)
        self.assertEqual((self.prepare("two") / "data").read_text(), "two")
        self.assertEqual(len(self.builds), 1)
        self.assertEqual((first / "data").read_text(), "one")

    def test_lock_and_build_changes_isolate_environments_and_wrong_links_fail(self):
        first = self.prepare("one")
        self.lock.write_text("changed")
        with self.assertRaisesRegex(lane.HarnessError, "lock file"):
            self.prepare("two")
        self.spec = dict(self.spec, lock_sha256=lane._sha256_file(self.lock))
        second = self.prepare("two")
        self.spec = dict(self.spec, python_max=[3, 13])
        third = self.prepare("three")
        self.assertEqual(len(self.builds), 3)
        self.assertFalse((first / "venv").samefile(second / "venv"))
        (third / "venv").unlink()
        (third / "venv").symlink_to((second / "venv").resolve())
        with self.assertRaisesRegex(lane.HarnessError, "environment"):
            lane.verify_prepared(third, self.spec)

    def test_modified_package_is_never_repaired_in_place(self):
        first = self.prepare("one")
        before = self.spec
        changed = lane._site_packages(first) / "demo/a.py"
        changed.write_text("changed")
        with self.assertRaisesRegex(lane.HarnessError, "modified"):
            lane.verify_prepared(first, before)
        second = self.prepare("two")
        self.assertEqual(len(self.builds), 2)
        self.assertEqual(changed.read_text(), "changed")
        self.assertFalse((first / "venv").samefile(second / "venv"))
        lane.verify_prepared(second, self.spec)
        self.prepare("one")
        self.assertEqual(len(self.builds), 2)

    def test_an_interrupted_build_is_never_published_or_reused(self):
        with patch.object(lane, "_verify_package", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.prepare("one")
        self.assertFalse((lane.harness_home(self.spec, self.cache) / "ready.json").exists())
        original = self.builds[0]
        second = self.prepare("two")
        self.assertEqual(len(self.builds), 2)
        self.assertNotEqual(original, (second / "venv").resolve())
        self.assertTrue(original.is_dir())

    def test_parallel_prepare_cannot_consume_a_build_in_progress(self):
        entered, release = threading.Event(), threading.Event()
        original = self.install

        def pause(cmd, **kwargs):
            if cmd[1:3] == ["-m", "venv"]:
                entered.set()
                self.assertTrue(release.wait(5))
            return original(cmd, **kwargs)

        with patch.object(lane.subprocess, "run", side_effect=pause), concurrent.futures.ThreadPoolExecutor(1) as pool:
            pending = pool.submit(lane.prepare, self.cache, name="demo")
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaisesRegex(RuntimeError, "preparation"):
                    lane.prepare(self.cache, name="demo")
            finally:
                release.set()
            original_home = pending.result(timeout=5)
        self.assertTrue((original_home / "venv").samefile(self.prepare("new") / "venv"))
        self.assertEqual(len(self.builds), 1)

    def test_a_busy_environment_and_a_running_benchmark_are_left_alone(self):
        first = self.prepare("one")
        root = (first / "venv").resolve().parents[1]
        with lane.file_lock(root / "install.lock"), self.assertRaisesRegex(RuntimeError, "preparation"):
            self.prepare("two")
        self.assertEqual(len(self.builds), 1)
        (first / "data").write_text("damaged")
        with lane.file_lock(self.cache / "benchmark.lock"), self.assertRaisesRegex(RuntimeError, "benchmark"):
            self.prepare("one")
        self.assertEqual((first / "data").read_text(), "damaged")
        self.prepare("one")
        self.assertEqual((first / "data").read_text(), "one")
        self.assertEqual(len(self.builds), 1)

    def test_damaged_environment_metadata_and_missing_python_are_refused(self):
        home = self.prepare("one")
        marker = (home / "venv").resolve().parent / "ready.json"
        saved = marker.read_bytes()
        marker.write_text("broken")
        with self.assertRaisesRegex(lane.HarnessError, "environment"):
            lane.verify_prepared(home, self.spec)
        marker.write_bytes(saved)
        (home / "venv/bin/python").unlink()
        with self.assertRaisesRegex(lane.HarnessError, "environment"):
            lane.verify_prepared(home, self.spec)
        self.prepare("two")
        self.assertEqual(len(self.builds), 2)

    def test_changed_installed_python_and_missing_build_identity_prevent_reuse(self):
        for change in ("redirect", "rewrite", "remove_identity"):
            with self.subTest(change=change):
                self.cache = self.root / change
                home = self.prepare("one")
                python = home / "venv/bin/python"
                slot = (home / "venv").resolve().parent
                if change == "redirect":
                    other = self.root / "other"
                    shutil.copy2(python, other)  # identical bytes but a different interpreter path
                    python.unlink()
                    python.symlink_to(other)
                elif change == "rewrite":
                    python.write_bytes(b"different interpreter")
                else:
                    marker = slot / "ready.json"
                    data = json.loads(marker.read_text())
                    del data["python"]
                    lane.write_json_atomic(str(marker), data)
                with self.assertRaisesRegex(lane.HarnessError, "environment"):
                    lane.verify_prepared(home, self.spec)
                second = self.prepare("two")
                self.assertFalse((home / "venv").samefile(second / "venv"))

    def test_a_legitimate_venv_link_is_bound_to_its_original_target(self):
        interpreter = self.root / "interpreter"
        interpreter.write_bytes(b"python")
        interpreter.chmod(0o700)
        original = self.install

        def linked(cmd, **kwargs):
            result = original(cmd, **kwargs)
            if cmd[1:3] == ["-m", "venv"]:
                binary = self.builds[-1] / "bin/python"
                binary.unlink()
                binary.symlink_to(interpreter)
            return result

        with patch.object(lane.subprocess, "run", side_effect=linked):
            home = self.prepare("one")
            lane.verify_prepared(home, self.spec)
            second = self.prepare("two")
            self.assertTrue((home / "venv").samefile(second / "venv"))
            interpreter.write_bytes(b"edited")
            with self.assertRaisesRegex(lane.HarnessError, "environment"):
                lane.verify_prepared(second, self.spec)

    def test_a_private_python_that_was_not_signed_again_is_replaced_when_preparing_and_is_no_damage(self):
        original = self.install

        def from_the_app(cmd, **kwargs):
            if cmd[1:3] == ["-m", "venv"]:
                (Path(cmd[-1]).parent / "python-runtime").mkdir()
            return original(cmd, **kwargs)

        with patch.object(lane.subprocess, "run", side_effect=from_the_app):
            with patch.object(lane, "_private_python", return_value={}):  # 0.4.0 recorded nothing
                old = self.prepare("one")
            slot = (old / "venv").resolve().parent
            with patch.object(lane.sys, "platform", "darwin"):
                lane.verify_prepared(old, self.spec)  # nothing in it was changed, so a finished run can still be read with it
                new = self.prepare("one")
                self.assertEqual(new, old)
                self.assertNotEqual((new / "venv").resolve().parent, slot)
                self.assertTrue(slot.is_dir())
                record = json.loads(((new / "venv").resolve().parent / "ready.json").read_text())
                self.assertEqual(record["private_python"], "signed_ad_hoc")
                lane.verify_prepared(new, self.spec)
                self.prepare("one")
                self.prepare("two")
                self.assertEqual(len(self.builds), 2)  # the one that was signed again is kept, and shared

    def test_legacy_standalone_environment_remains_valid(self):
        home = self.prepare("one")
        if (home / "venv").is_symlink():
            source = (home / "venv").resolve()
            (home / "venv").unlink()
            shutil.copytree(source, home / "venv")
            lane.write_json_atomic(str(home / "ready.json"), {"pins_sha256": lane._digest(self.spec)})
        self.assertEqual(self.prepare("one"), home)
        self.assertFalse((home / "venv").is_symlink())
        self.assertEqual(len(self.builds), 1)
