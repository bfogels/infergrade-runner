import copy
import json
from pathlib import Path
import unittest

from infergrade import evidence_records as records

EXAMPLES = json.loads((Path(__file__).parent / "evidence_records_v1.examples.json").read_text(encoding="utf-8"))
CHECKS = {"readiness": records.validate_readiness_report, "external_observation": records.validate_external_observation}


class SharedExamples(unittest.TestCase):
    def test_every_valid_record_passes_and_every_invalid_one_is_refused(self):
        for kind, check in CHECKS.items():
            self.assertTrue(EXAMPLES[kind]["valid"] and len(EXAMPLES[kind]["invalid"]) >= 10)
            for record in EXAMPLES[kind]["valid"]:
                check(copy.deepcopy(record))
            for example in EXAMPLES[kind]["invalid"]:
                with self.subTest(kind=kind, why=example["why"]), self.assertRaises(records.RecordRefused):
                    check(example["record"])

    def test_the_vocabulary_is_the_one_in_the_file(self):
        named = EXAMPLES["vocabulary"]
        self.assertEqual(named["evidence_classes"], list(records.EVIDENCE_CLASSES))
        self.assertEqual(named["evidence_levels"], list(records.EVIDENCE_LEVELS))
        self.assertEqual(named["metadata_levels"], list(records.METADATA_LEVELS))
        self.assertEqual(named["metadata_classes"], list(records.METADATA_CLASSES))


class Rules(unittest.TestCase):
    def test_metadata_reaches_three_levels_and_no_further(self):
        self.assertEqual(records.METADATA_LEVELS, ("discovered", "inspected", "parsed"))
        report = copy.deepcopy(EXAMPLES["readiness"]["valid"][1])
        for level in records.EVIDENCE_LEVELS[3:]:
            report["file_metadata"]["level"] = level
            with self.assertRaisesRegex(records.RecordRefused, "needs a real run"):
                records.validate_readiness_report(report)

    def test_the_parsed_statement_does_not_promise_a_load(self):
        self.assertIn("has not been tested", records.STATEMENTS["parsed"])
        for level in (None, "discovered", "inspected"):
            self.assertNotIn("load", records.STATEMENTS[level])

    def test_neither_record_can_stand_in_for_a_run(self):
        for kind in CHECKS:
            for record in EXAMPLES[kind]["valid"]:
                self.assertFalse(records.usable_as_observed(record))
                self.assertFalse(records.usable_as_observed({**record, "evidence_class": "observed"}))

    def test_odd_input_is_refused_and_never_an_error(self):
        for value in (None, [], "x", 5, {}, {"schema_version": records.READINESS_VERSION}, float("nan")):
            for check in CHECKS.values():
                with self.assertRaises(records.RecordRefused):
                    check(value)


if __name__ == "__main__":
    unittest.main()
