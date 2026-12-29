"""Bundle evidence and progress keep the permissions utils.write_json historically left (U15 R1).

Synthetic temporary directories only. The umask is set and restored inside each test; product code never
changes it.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import os
import shutil
import stat
import tempfile
import unittest
from unittest import mock

from infergrade import atomic_json, progress, runner
from infergrade.atomic_json import write_json_atomic


def _mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


@unittest.skipIf(os.name == "nt", "POSIX permissions")
class HistoricalPermissionTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="infergrade-perm-")
        self.saved_umask = os.umask(0o022)
        os.umask(self.saved_umask)

    def tearDown(self):
        os.umask(self.saved_umask)
        shutil.rmtree(self.dir)

    def _with_umask(self, value, fn):
        previous = os.umask(value)
        try:
            return fn()
        finally:
            os.umask(previous)

    def _evidence(self, name="summary.json"):
        path = os.path.join(self.dir, name)
        runner._write_evidence(path, {"x": 1})
        return path

    def _progress(self):
        progress.save_progress(self.dir, {"status": "running"})
        return progress.progress_path(self.dir)

    def test_new_bundle_files_follow_umask_022(self):
        self._with_umask(0o022, lambda: (self._evidence(), self._progress()))
        self.assertEqual(_mode(os.path.join(self.dir, "summary.json")), 0o644)
        self.assertEqual(_mode(progress.progress_path(self.dir)), 0o644)

    def test_new_bundle_files_follow_umask_077(self):
        self._with_umask(0o077, lambda: (self._evidence(), self._progress()))
        self.assertEqual(_mode(os.path.join(self.dir, "summary.json")), 0o600)
        self.assertEqual(_mode(progress.progress_path(self.dir)), 0o600)

    def test_existing_restrictive_targets_stay_private_under_022(self):
        for make in (self._evidence, self._progress):
            path = make()
            for bits in (0o600, 0o640, 0o400):
                os.chmod(path, bits)
                self._with_umask(0o022, make)
                self.assertEqual(_mode(path), bits, (path, oct(bits)))

    def test_existing_wider_target_keeps_its_bits_like_open(self):
        path = self._evidence()
        os.chmod(path, 0o664)
        self._with_umask(0o077, self._evidence)
        self.assertEqual(_mode(path), 0o664)

    def test_special_bits_are_not_copied(self):
        path = self._evidence()
        os.chmod(path, 0o4755)
        if not _mode(path) & stat.S_ISUID:
            self.skipTest("filesystem refused setuid on a regular file")
        self._with_umask(0o022, self._evidence)
        self.assertEqual(_mode(path), 0o755)

    def test_special_bits_are_masked_from_an_existing_target_mode(self):
        # Filesystem-independent: some systems refuse setuid/setgid/sticky for unprivileged users.
        path = os.path.join(self.dir, "summary.json")
        for raw, expected in ((stat.S_IFREG | 0o4755, 0o755), (stat.S_IFREG | 0o2640, 0o640),
                              (stat.S_IFREG | 0o1600, 0o600), (stat.S_IFREG | 0o7777, 0o777)):
            fake = os.stat_result((raw, 0, 0, 1, 0, 0, 0, 0, 0, 0))
            with mock.patch.object(atomic_json.os, "lstat", return_value=fake):
                self.assertEqual(atomic_json._bundle_mode(path, self.dir, 0), expected, oct(raw))

    def test_group_change_never_grants_additional_access(self):
        path = self._evidence()
        other_group = os.stat(path).st_gid + 1
        for before, expected in ((0o640, 0o600), (0o604, 0o600), (0o664, 0o644), (0o644, 0o644)):
            fake = os.stat_result((stat.S_IFREG | before, 0, 0, 1, 0, other_group, 0, 0, 0, 0))
            with mock.patch.object(atomic_json.os, "lstat", return_value=fake):
                self._evidence()
            self.assertEqual(_mode(path), expected, oct(before))

    def test_symlink_target_is_replaced_not_followed(self):
        outside = os.path.join(self.dir, "outside.json")
        with open(outside, "w", encoding="utf-8") as handle:
            handle.write("keep\n")
        os.chmod(outside, 0o600)
        link = os.path.join(self.dir, "summary.json")
        os.symlink(outside, link)
        self._with_umask(0o022, self._evidence)
        self.assertFalse(os.path.islink(link))
        self.assertEqual(_mode(link), 0o644)
        with open(outside, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "keep\n")
        self.assertEqual(_mode(outside), 0o600)

    def test_helper_default_stays_private(self):
        path = os.path.join(self.dir, "private.json")
        self._with_umask(0o022, lambda: write_json_atomic(path, {"x": 1}))
        self.assertEqual(_mode(path), 0o600)
        os.chmod(path, 0o644)
        self._with_umask(0o022, lambda: write_json_atomic(path, {"x": 2}))
        self.assertEqual(_mode(path), 0o600)

    def test_no_probe_or_temporary_leftovers(self):
        self._with_umask(0o022, lambda: (self._evidence(), self._evidence(), self._progress()))
        self.assertEqual(sorted(os.listdir(self.dir)), sorted(["summary.json", os.path.basename(progress.progress_path(self.dir))]))

    def test_probe_name_collision_is_exclusive_and_never_followed(self):
        taken = os.path.join(self.dir, ".infergrade-mode-probe.aaaa.tmp")
        victim = os.path.join(self.dir, "victim")
        with open(victim, "w", encoding="utf-8") as handle:
            handle.write("victim\n")
        os.chmod(victim, 0o600)
        os.symlink(victim, taken)
        names = iter(["aaaa", "bbbb"])
        with mock.patch.object(atomic_json.secrets, "token_hex", side_effect=lambda n: next(names)):
            self._with_umask(0o022, self._evidence)
        self.assertTrue(os.path.islink(taken))
        self.assertEqual(_mode(victim), 0o600)
        with open(victim, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "victim\n")
        self.assertEqual(_mode(os.path.join(self.dir, "summary.json")), 0o644)
        self.assertFalse(os.path.exists(os.path.join(self.dir, ".infergrade-mode-probe.bbbb.tmp")))

    def test_umask_is_never_changed_by_product_code(self):
        with mock.patch.object(atomic_json.os, "umask", side_effect=AssertionError("umask changed")):
            self._evidence()
            self._progress()

    def test_bytes_and_atomicity_unchanged(self):
        path = self._evidence()
        with open(path, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), atomic_json.dumps_like_write_json({"x": 1}))


if __name__ == "__main__":
    unittest.main()
