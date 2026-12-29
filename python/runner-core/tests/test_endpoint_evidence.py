"""Both offline readers must reject contradictory timings, even with rebuilt summaries."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import unittest

from infergrade import endpoint_compare, endpoint_tuner, public_harness
from test_endpoint_tuner import measured_spec, recount, report_for, swap


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.spec = endpoint_tuner.validate_spec(measured_spec())
        setup = endpoint_tuner.Setup("m-q4", "llama_cpp", "one_card")
        self.proposal = endpoint_tuner.Proposal(1, "layout", setup, 8192, 4)

    def changed(self, mutation):
        report = report_for(self.spec, self.proposal)
        mutation(report["levels"][0]["requests"])
        return recount(report)

    def refuse(self, report):
        for reader in (endpoint_compare.check, endpoint_tuner.check_report):
            with self.subTest(reader=reader.__module__), self.assertRaises(public_harness.HarnessError):
                reader(report)

    def test_recounting_does_not_turn_invalid_replies_into_speed_evidence(self):
        for fields in ({"outcome": "failed"}, {"outcome": "no_answer"}, {"context_too_small": True},
                       {"context_too_small": "false"}, {"cut_off_early": True}, {"tokens": 0}, {"finish_reason": "length"}, {"tokens": 1000000},
                       {"first_token_ms": 5050}, {"total_ms": 99999}, {"started_ns": 0},
                       {"inline_thinking": "false"}, {"thinking_tokens": 101}, {"thinking_tokens": -1}):
            with self.subTest(fields=fields):
                self.refuse(self.changed(lambda rows: rows[0].update(fields)))

    def test_reordered_turns_are_not_separate_conversations(self):
        self.refuse(self.changed(lambda rows: swap(rows, 0, 1)))
        for key, index in (("started_ns", 1), ("ended_ns", 0)):
            def partial(rows):
                swap(rows, 0, 1)
                rows[index].pop(key)
            with self.subTest(key=key):
                self.refuse(self.changed(partial))

    def test_existing_omissions_and_valid_failures_remain_readable(self):
        for fields in ({"tokens": None}, {"outcome": "failed", "first_answer_ms": None},
                       {"outcome": "no_answer", "first_answer_ms": None}):
            report = self.changed(lambda rows: rows[0].update(fields))
            endpoint_compare.check(report)
            endpoint_tuner.check_report(report)
        # Comparison admits older incomplete clocks. A tuner needs measured overlap.
        report = self.changed(lambda rows: rows[0].pop("ended_ns"))
        endpoint_compare.check(report)
        with self.assertRaises(public_harness.HarnessError):
            endpoint_tuner.check_report(report)

    def test_context_failure_stops_document_workloads(self):
        report = self.changed(lambda rows: rows[0].update(outcome="failed", first_answer_ms=None, context_too_small=True))
        self.refuse(report)
        report.update(state="incomplete", stopped_by="context_too_small")
        endpoint_tuner.check_report(report)
        # Another level could not have followed the context stop.
        report["levels"].extend(report_for(self.spec, self.proposal)["levels"])
        with self.assertRaisesRegex(public_harness.HarnessError, "context error"):
            endpoint_tuner.check_report(report)

    def test_supplied_report_fields_cannot_contradict_completion_or_identity(self):
        for fields in ({"model_label": "different"}, {"client_errors": ["HTTP 400"]}):
            with self.subTest(fields=fields):
                self.refuse(report_for(self.spec, self.proposal, **fields))

    def test_numeric_equality_cannot_substitute_for_counts(self):
        report = report_for(self.spec, self.proposal)
        report["levels"][0]["summary"]["failed"] = False
        self.refuse(report)
