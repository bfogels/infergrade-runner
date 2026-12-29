import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import importlib.util
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "update_llama_cpp_runtime_pins", ROOT / "scripts" / "update_llama_cpp_runtime_pins.py")
pins = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pins)

NEW, SEMANTIC = "b99999", "v9.9.9"


def next_release(manifest):
    """A release carrying every upstream asset the manifest would need."""
    assets = []
    for row in manifest["runtimes"]:
        if row["channel"] == "previous_release" or "build_origin" in row:
            continue
        for item in [row["archive"], *row["dependencies"]]:
            url = item["url"].replace(row["upstream"]["tag"], NEW)
            assets.append({"name": url.rsplit("/", 1)[1], "browser_download_url": url,
                           "digest": "sha256:" + "a" * 64, "size": 7})
    return {"tag_name": NEW, "semantic_release": {"tag": SEMANTIC}, "assets": assets}


def portable_release(manifest):
    old = manifest["binary_release"]
    names = [row["archive"]["url"].rsplit("/", 1)[1].replace(old, NEW) for row in manifest["runtimes"]
             if row["channel"] != "previous_release" and "build_origin" in row]
    return {"assets": {name: {"url": "https://example.test/" + name, "sha256": "b" * 64, "size_bytes": 9}
                       for name in names},
            "build_origin": {"upstream_commit": "c" * 40, "source_archive_sha256": "d" * 64,
                             "build_workflow": "https://example.test/run"}}


class UpdateRuntimePinsTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((ROOT / "runtime" / "llama_cpp_native_releases.json").read_text(encoding="utf-8"))
        self.release = next_release(self.manifest)
        self.portable = portable_release(self.manifest)

    def test_every_platform_moves_together_and_keeps_its_rollback(self):
        before = copy.deepcopy(self.manifest)
        updated = pins.advance(self.manifest, self.release, self.portable)
        self.assertEqual(self.manifest, before)
        self.assertEqual((updated["release"], updated["binary_release"]), (SEMANTIC, NEW))

        def lane(row):
            return (row["platform"]["system"], row["platform"]["arch"], row["accelerator"])

        current = [row for row in before["runtimes"] if row["channel"] != "previous_release"]
        fresh = [row for row in updated["runtimes"] if row["upstream"]["tag"] == NEW]
        self.assertEqual({lane(row) for row in fresh}, {lane(row) for row in current})
        rows = {row["runtime_id"]: row for row in updated["runtimes"]}
        self.assertEqual(len(rows), len(updated["runtimes"]))
        for row in fresh:
            for item in row["dependencies"]:
                self.assertEqual((item["sha256"], item["size_bytes"]), ("a" * 64, 7))
                self.assertIn(NEW, item["url"])
            self.assertEqual(row["upstream"]["tag"], NEW)
            self.assertEqual(row["upstream"]["semantic_version"], SEMANTIC)
            self.assertTrue(row["upstream"]["release_url"].endswith("/" + SEMANTIC))
            pinned = json.dumps([row["archive"]["url"], row["dependencies"], row["version_label"]])
            self.assertNotIn(before["binary_release"], pinned)
            self.assertIn(row["archive"]["sha256"], {"a" * 64, "b" * 64})
            self.assertEqual(rows[row["rollback_runtime_id"]]["channel"], "previous_release")
        # Two generations only: what was already the rollback is dropped.
        self.assertEqual({row["runtime_id"] for row in updated["runtimes"] if row["channel"] == "previous_release"},
                         {row["runtime_id"] for row in current})
        # New builds come first, so first-match selection never lands on an old one.
        self.assertEqual(updated["runtimes"][: len(fresh)], fresh)

    def test_support_level_is_not_inherited_by_an_untested_build(self):
        row = next(row for row in self.manifest["runtimes"] if row["channel"] == "upstream_release")
        row["channel"] = "infergrade_stable"
        updated = pins.advance(self.manifest, self.release, self.portable)
        new = next(item for item in updated["runtimes"] if item["rollback_runtime_id"] == row["runtime_id"]
                   and item["channel"] != "previous_release")
        self.assertEqual(new["channel"], "upstream_release")

    def test_builds_the_signed_catalog_rolls_back_to_are_kept(self):
        keep = pins.catalog_rollbacks()
        self.assertTrue(keep)
        updated = pins.advance(self.manifest, self.release, self.portable, keep=keep)
        rows = {row["runtime_id"]: row for row in updated["runtimes"]}
        before = {row["runtime_id"]: row for row in self.manifest["runtimes"]}
        for name in keep:
            self.assertEqual(rows[name]["channel"], "previous_release")
            self.assertEqual(rows[name]["archive"], before[name]["archive"])
        self.assertEqual(len(rows), len(updated["runtimes"]))
        self.manifest["runtimes"] = [row for row in self.manifest["runtimes"] if row["runtime_id"] not in keep]
        with self.assertRaisesRegex(ValueError, "signed catalog"):
            pins.advance(self.manifest, self.release, self.portable, keep=keep)

    def test_a_renamed_asset_is_reported_as_a_possible_rename(self):
        asset = next(item for item in self.release["assets"] if item["name"].endswith("bin-macos-arm64.tar.gz"))
        asset["name"] = asset["name"].replace("macos-arm64", "macos-arm64-metal")
        with self.assertRaisesRegex(ValueError, "Similar assets: .*macos-arm64-metal.*renamed"):
            pins.advance(self.manifest, self.release, self.portable)

    def test_portable_builds_record_the_new_source(self):
        updated = pins.advance(self.manifest, self.release, self.portable)
        built = [row for row in updated["runtimes"] if row["upstream"]["tag"] == NEW and "build_origin" in row]
        self.assertTrue(built)
        for row in built:
            self.assertEqual(row["build_origin"]["upstream_commit"], "c" * 40)

    def test_a_platform_upstream_dropped_stays_on_its_last_build(self):
        gone = next(row for row in self.manifest["runtimes"]
                    if row["platform"]["system"] == "macos" and row["platform"]["arch"] == "x86_64"
                    and row["channel"] != "previous_release")
        name = gone["archive"]["url"].rsplit("/", 1)[1].replace(gone["upstream"]["tag"], NEW)
        self.release["assets"] = [item for item in self.release["assets"] if item["name"] != name]
        with self.assertRaisesRegex(ValueError, "last-release-for-dropped"):
            pins.advance(self.manifest, self.release, self.portable)

        last = json.loads(json.dumps(next_release(self.manifest)).replace(NEW, "b90000"))
        last["semantic_release"]["tag"] = "v9.0.0"
        first = pins.advance(self.manifest, self.release, self.portable, last)

        def intel(manifest):
            return [row for row in manifest["runtimes"] if row["platform"] == gone["platform"]]

        self.assertEqual([row["upstream"]["tag"] for row in intel(first)], ["b90000", gone["upstream"]["tag"]])
        self.assertEqual(intel(first)[0]["compatibility_notes"].count(pins.DROPPED_NOTE), 1)
        # The next update leaves it where it is, with its rollback and one note.
        release, portable = next_release(first), portable_release(first)
        again = json.loads(json.dumps([release, portable]).replace(NEW, "b100001"))
        again[0]["assets"] = [item for item in again[0]["assets"] if "macos-x64" not in item["name"]]
        second = pins.advance(first, again[0], again[1], last)
        self.assertEqual(intel(second)[0]["runtime_id"], intel(first)[0]["runtime_id"])
        self.assertEqual(intel(second)[0]["compatibility_notes"].count(pins.DROPPED_NOTE), 1)
        ids = {row["runtime_id"] for row in second["runtimes"]}
        self.assertTrue(all(row["rollback_runtime_id"] in ids for row in second["runtimes"]))

    def test_refuses_anything_it_cannot_pin_exactly(self):
        def broken(change):
            release, portable = copy.deepcopy(self.release), copy.deepcopy(self.portable)
            change(release, portable)
            with self.assertRaises(ValueError):
                pins.advance(self.manifest, release, portable)

        broken(lambda release, _: release["assets"].pop())
        broken(lambda release, _: release["assets"][0].update(digest=None))
        broken(lambda release, _: release["assets"][0].update(size=0))
        broken(lambda release, _: release["assets"][0].update(browser_download_url="https://example.test/x"))
        broken(lambda release, _: release.update(tag_name=self.manifest["binary_release"]))
        broken(lambda release, _: release.pop("semantic_release"))
        broken(lambda _, portable: portable["assets"].clear())
        with self.assertRaisesRegex(ValueError, "portable-release"):
            pins.advance(self.manifest, self.release, None)


if __name__ == "__main__":
    unittest.main()
