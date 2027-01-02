"""The history of the index's versions (runtime/capability_index/index_history.json) agrees with the definition files beside it."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it

import hashlib
import json
import re
import unittest

from infergrade import capability_index_definition as definition

HISTORY = definition.FOLDER / "index_history.json"


class IndexHistoryTests(unittest.TestCase):
    def setUp(self):
        self.history = json.loads(HISTORY.read_text(encoding="utf-8"))
        self.versions = self.history["versions"]
        self.development = self.history["development"]["definitions"]
        self.in_turn = [one for one in self.versions if one["status"] != "beside"]  # one at a time was the current one

    def test_the_original_benchmarks_are_0_1_and_name_no_definition(self):
        first = self.versions[0]
        self.assertEqual((first["id"], first["status"], first["definition"]), ("0.1", "earlier", None))
        self.assertTrue((definition.ROOT / first["catalog"]["file"]).is_file())

    def test_the_current_version_is_the_index_that_is_asked_by_itself(self):
        current = [one for one in self.versions if one["status"] == "current"]
        self.assertEqual([one["definition"]["index"] for one in current], [definition.CURRENT])
        self.assertIs(current[0], self.in_turn[-1])
        self.assertIsNone(current[0]["current_until"])

    def test_each_version_begins_where_the_one_before_it_ended(self):
        self.assertEqual(len({one["id"] for one in self.versions}), len(self.versions))
        for one in self.versions:
            self.assertTrue(one["name"] and one["measured"] and one["note"])
        for one in self.in_turn:
            self.assertRegex(one["current_from"], re.compile(r"^\d{4}-\d\d-\d\d$"))
        for one, following in zip(self.in_turn, self.in_turn[1:]):
            self.assertEqual((one["status"], one["current_until"]), ("earlier", following["current_from"]))
            self.assertLess(one["current_from"], one["current_until"])

    def test_one_beside_another_was_never_the_current_one_and_says_which_it_stands_beside(self):
        beside = [one for one in self.versions if one["status"] == "beside"]
        self.assertEqual([(one["id"], one["beside"], one["current_from"], one["current_until"]) for one in beside], [("0.2.1", "0.2", None, None)])
        for one in beside:
            of = next(other for other in self.versions if other["id"] == one["beside"])
            based_on = definition.load(one["definition"]["index"])["based_on"]
            self.assertEqual(based_on, {name: of["definition"][name] for name in ("index", "sha256")})

    def test_every_definition_file_is_listed_once_with_its_digest(self):
        released = [one["definition"] for one in self.versions if one["definition"]]
        listed = [*released, *self.development]
        files = {path.name for path in definition.FOLDER.glob("capability-index-*.json")}
        self.assertEqual(sorted(one["file"].rsplit("/", 1)[1] for one in listed), sorted(files), "a new definition needs an entry in index_history.json")
        for one in listed:
            with self.subTest(index=one["index"]):
                content = (definition.ROOT / one["file"]).read_bytes()
                said = json.loads(content)
                self.assertEqual((one["index"], one["sha256"]), (said["index"], hashlib.sha256(content).hexdigest()))
                self.assertEqual(said["state"] == definition.RELEASED, one in released)
        self.assertEqual([one["state"] for one in self.development], [json.loads((definition.ROOT / one["file"]).read_bytes())["state"] for one in self.development])

    def test_it_says_which_development_versions_can_still_be_run_by_hand(self):
        self.assertEqual({one["index"] for one in self.development if one["run_by_hand"]}, set(definition.offered()) - set(definition.frozen()))


if __name__ == "__main__":
    unittest.main()
