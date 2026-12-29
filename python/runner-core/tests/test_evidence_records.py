import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import hashlib
import json
from pathlib import Path
import unittest

from infergrade import evidence_records as records

HERE = Path(__file__).parent
EXAMPLES_FILE = HERE / "evidence_records_v1.examples.json"
EXAMPLES = json.loads(EXAMPLES_FILE.read_text(encoding="utf-8"))
CHECKS = {"readiness": records.validate_readiness_report, "external_observation": records.validate_external_observation}
# The Hub's tests hold the same two digests for its copies. Change a file, and both repositories must change together.
EXAMPLES_SHA256 = "814a902cfdd93a046101a9f6c97f1b1636241b0222bb5fa6d8c63ddfbc430f70"
RULES_SHA256 = "50d26f371202bb8bcc7fdfb082498c2611417aceaba9ae822037f0ad1b050c77"


class SharedExamples(unittest.TestCase):
    def test_every_valid_record_passes_and_every_invalid_one_is_refused(self):
        for kind, check in CHECKS.items():
            for record in EXAMPLES[kind]["valid"]:
                check(copy.deepcopy(record))
            for example in EXAMPLES[kind]["invalid"]:
                with self.subTest(kind=kind, why=example["why"]), self.assertRaises(records.RecordRefused) as caught:
                    check(example["record"])
                # Refused by a rule, not because the record happened to break the reader.
                self.assertNotIn("malformed (", str(caught.exception), example["why"])

    def test_the_vocabulary_is_the_one_in_the_file(self):
        named = EXAMPLES["vocabulary"]
        self.assertEqual(named["evidence_classes"], list(records.EVIDENCE_CLASSES))
        self.assertEqual(named["evidence_levels"], list(records.EVIDENCE_LEVELS))
        self.assertEqual(named["metadata_levels"], list(records.METADATA_LEVELS))
        self.assertEqual(named["metadata_classes"], list(records.METADATA_CLASSES))

    def test_both_files_are_the_pinned_ones(self):
        self.assertEqual(hashlib.sha256(EXAMPLES_FILE.read_bytes()).hexdigest(), EXAMPLES_SHA256)
        self.assertEqual(hashlib.sha256(Path(records.__file__).read_bytes()).hexdigest(), RULES_SHA256)

    def test_the_rules_need_nothing_but_the_standard_library(self):
        source = Path(records.__file__).read_text(encoding="utf-8")
        self.assertNotIn("infergrade", source.split('"""', 2)[2].replace("infergrade.experimental", ""))


class Rules(unittest.TestCase):
    def test_metadata_reaches_three_levels_and_no_further(self):
        self.assertEqual(records.METADATA_LEVELS, ("discovered", "inspected", "parsed"))
        report = copy.deepcopy(EXAMPLES["readiness"]["valid"][1])
        for level in records.EVIDENCE_LEVELS[3:]:
            report["file_metadata"]["level"] = level
            with self.assertRaisesRegex(records.RecordRefused, "needs a real run"):
                records.validate_readiness_report(report)

    def test_only_a_tested_parse_may_be_called_observed(self):
        report = EXAMPLES["readiness"]["valid"][2]
        fact = report["engine_support"][0]
        self.assertEqual((fact["level"], fact["evidence_class"], fact["tested"]), ("parsed", "observed", True))
        self.assertIn("has not been tested", report["statement"])
        for level in (None, "discovered", "inspected"):
            self.assertNotIn("load", records.STATEMENTS[level])

    def test_neither_record_can_stand_in_for_a_run(self):
        for kind in CHECKS:
            for record in EXAMPLES[kind]["valid"]:
                self.assertFalse(records.usable_as_observed(record))
                self.assertFalse(records.usable_as_observed({**record, "evidence_class": "observed"}))

    def test_an_edited_observation_is_noticed(self):
        record = copy.deepcopy(EXAMPLES["external_observation"]["valid"][1])
        for part, field, value in (("sample", "standard_error", 0.01), ("source", "retrieved_at", "2026-12-19T03:00:00Z"),
                                   ("source", "publisher", "Artificial Analysis"), ("harness", "name", "Claude Code")):
            edited = copy.deepcopy(record)
            edited[part][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(records.RecordRefused, "identifier"):
                records.validate_external_observation(edited)

    def test_odd_input_is_refused_and_never_an_error(self):
        deep = {}
        inner = deep
        for _ in range(3000):
            inner["a"] = {}
            inner = inner["a"]
        report, observation = EXAMPLES["readiness"]["valid"][1], EXAMPLES["external_observation"]["valid"][0]
        odd = [None, [], "x", 5, {}, float("nan"), deep, {**report, "extra": deep},
               {**report, "model": []}, {**report, 5: 1}, {**observation, "value": 10 ** 400},
               {**observation, "sample": {**observation["sample"], "items": 10 ** 400}}, {**observation, "flags": [[]]}]
        for value in odd:
            for check in CHECKS.values():
                with self.assertRaises(records.RecordRefused):
                    check(value)


if __name__ == "__main__":
    unittest.main()
