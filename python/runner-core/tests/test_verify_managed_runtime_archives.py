import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import tarfile
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "verify_managed_runtime_archives", ROOT / "scripts" / "verify_managed_runtime_archives.py")
archives = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archives)


class VerifyManagedRuntimeArchivesTests(unittest.TestCase):
    def row(self, folder, **platform):
        path = pathlib.Path(folder) / "build.tar.gz"
        with tarfile.open(path, "w:gz") as bundle:
            for name, data in (
                ("llama/llama-cli", b"\x7fELF GLIBC_2.9 GLIBC_2.34 GLIBCXX_3.4.9 GLIBCXX_3.4.30"),
                ("llama/llama-server", b"\x7fELF GLIBC_2.17"),
                ("llama/README", b"GLIBC_2.99"),
            ):
                member = tarfile.TarInfo(name)
                member.size = len(data)
                bundle.addfile(member, io.BytesIO(data))
        return path, {
            "archive": {"format": "tar.gz", "size_bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            "expected_binaries": ["llama-cli", "llama-server"],
            "platform": {"system": "linux", **platform},
            "runtime_id": "test-build",
            "channel": "upstream_release",
            "dependencies": [],
        }

    def test_minimums_must_match_what_the_binaries_need(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, row = self.row(tmp, minimum_glibc="2.34", minimum_glibcxx="3.4.30")
            self.assertEqual(archives.check(row, path), [])
            for key, value in (("minimum_glibc", "2.28"), ("minimum_glibc", None), ("minimum_glibcxx", "3.4.25")):
                changed = {**row, "platform": {**row["platform"], key: value}}
                problems = archives.check(changed, path)
                self.assertEqual(len(problems), 1)
                self.assertTrue(problems[0].startswith(key), problems)

    def test_wrong_bytes_and_missing_binaries_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, row = self.row(tmp, minimum_glibc="2.34", minimum_glibcxx="3.4.30")
            wrong = {**row, "archive": {**row["archive"], "sha256": "0" * 64}}
            self.assertIn("does not match", archives.check(wrong, path)[0])
            missing = {**row, "expected_binaries": ["llama-cli", "llama-perplexity"]}
            self.assertEqual(archives.check(missing, path), ["missing binaries: llama-perplexity"])

    def test_command_fails_on_a_bad_archive_or_companion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, row = self.row(tmp, minimum_glibc="2.34", minimum_glibcxx="3.4.30")
            cache = pathlib.Path(tmp) / "cache"
            cache.mkdir()
            (cache / row["archive"]["sha256"]).write_bytes(path.read_bytes())
            good = {"url": "https://example.test/companion.tar.gz", "size_bytes": 4,
                    "sha256": hashlib.sha256(b"cuda").hexdigest()}
            (cache / good["sha256"]).write_bytes(b"cuda")
            manifest = pathlib.Path(tmp) / "manifest.json"
            for companion, expected in ((good, 0), ({**good, "size_bytes": 5}, 1)):
                manifest.write_text(json.dumps({"runtimes": [{**row, "dependencies": [companion]}]}), encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    code = archives.main(["--cache-dir", str(cache), "--manifest", str(manifest)])
                self.assertEqual(code, expected, output.getvalue())
            self.assertIn("companion.tar.gz does not match", output.getvalue())

    def test_every_current_linux_pin_declares_its_minimums(self):
        # Offline guard: Runner can only refuse an unusable build it knows about.
        manifest = json.loads(archives.MANIFEST.read_text(encoding="utf-8"))
        for row in manifest["runtimes"]:
            if row["platform"]["system"] == "linux" and row["channel"] != "previous_release":
                self.assertTrue(row["platform"].get("minimum_glibc"), row["runtime_id"])
                self.assertTrue(row["platform"].get("minimum_glibcxx"), row["runtime_id"])


if __name__ == "__main__":
    unittest.main()
