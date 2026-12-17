"""Synthetic tests for infergrade.paired_compare (temporary directories, no inference, no real data)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, "python/runner-core/src")

from infergrade import paired_analysis as pa
from infergrade import paired_compare as pc
from infergrade.capability_contract import validate_current_capability_run_artifact
from infergrade.selection_identity import SORTED_JSON_STRING_ARRAY_SHA256_V1, selection_digest

BENCH = "reasoning_exact_answer_v1"
OTHER = "coding_static_repair_v1"
ANSWER_MARKER = "ANSWER_MARKER-ANSWER-TEXT"


def capability_run(outcomes, benchmark_id=BENCH, run_id="caprun-a", model="Qwen/Qwen3.5-9B",
                   filename="qwen3.5-9b-Q8_0.gguf", sha256="a" * 64, fixture="fixture-2026-07",
                   policy="exact_answer_accuracy_v1", preset="direct_answer_v1"):
    """A schema-valid capability run. ``outcomes``: True pass, False fail, None generation failed, or a score."""
    tasks = []
    for index, outcome in enumerate(outcomes):
        scored = outcome is not None
        tasks.append({
            "task_id": "case_%03d" % index,
            "task_family": "reasoning",
            "state": "scored" if scored else "failed",
            "score": float(outcome) if scored else None,
            "scorer_type": "exact_match" if scored else None,
            "scoring_policy": policy if scored else None,
            "output_artifact": "predictions.jsonl#case_%03d" % index,
            "error_class": None if scored else "generation_failed",
        })
    task_ids = [task["task_id"] for task in tasks]
    return {
        "artifact_spec_version": "0.1.1",
        "artifact_kind": "capability_run",
        "capability_run_id": run_id,
        "created_at": "2026-08-19T12:00:00Z",
        "runner": {"name": "infergrade-runner", "version": "test"},
        "protocol": {
            "task_family": "reasoning",
            "prompt_version": benchmark_id,
            "task_version": benchmark_id,
            "fixture_revision": fixture,
            "scorer_type": "exact_match",
            "scoring_policy": policy,
            "repetitions": 1,
            "selection_digest_algorithm": SORTED_JSON_STRING_ARRAY_SHA256_V1,
            "selection_sha256": selection_digest(task_ids, SORTED_JSON_STRING_ARRAY_SHA256_V1),
            "case_count": len(tasks),
        },
        "summary": {"score": 0.5, "state": "scored"},
        "tasks": tasks,
        "subject": {
            "model": {"model": model, "quant_artifact": "/private/models/" + filename,
                      "quant_artifact_sha256": sha256, "quant_artifact_filename": filename},
            "runtime": {"backend": "llama.cpp"},
            "hardware": {"source": "test"},
            "generation_preset": {"generation_preset_id": preset, "max_tokens": 64},
        },
        "evidence": {"lane": "decision", "surface": "local_reasoning_capability", "grade": "thin_local_sample",
                     "experimental": True, "confidence_label": "thin_local_sample"},
        "claim_boundary": {"supported_claims": ["Synthetic fixture."], "unsupported_claims": ["Anything else."]},
        "artifacts": {"manifest": "capability_run.json", "raw_outputs": ["predictions.jsonl"],
                      "scoring_outputs": []},
    }


def candidate(outcomes, **kwargs):
    """The second run of a pair: another run id and a different quantization of the same model."""
    kwargs.setdefault("run_id", "caprun-b")
    kwargs.setdefault("filename", "qwen3.5-9b-Q4_K_M.gguf")
    kwargs.setdefault("sha256", "b" * 64)
    return capability_run(outcomes, **kwargs)


def write_run(root, name, records):
    """A run directory holding one capability artifact directory per record, with answer text beside it."""
    run = os.path.join(root, name)
    for index, record in enumerate(records):
        directory = os.path.join(run, "capability_%d" % index)
        os.makedirs(directory)
        with open(os.path.join(directory, "capability_run.json"), "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        with open(os.path.join(directory, "predictions.jsonl"), "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"case_id": "case_000", "completion": ANSWER_MARKER, "prompt": ANSWER_MARKER}) + "\n")
    return run


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = pc.main(list(argv))
    return code, out.getvalue(), err.getvalue()


A_OUTCOMES = [True, True, True, False, False, True, False, True]
B_OUTCOMES = [True, True, False, False, True, False, False, True]


class PairedCompareTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def pair(self, records_a, records_b, **kwargs):
        run_a = write_run(self.root, "a", records_a)
        run_b = write_run(self.root, "b", records_b)
        return pc.compare_runs(run_a, run_b, **kwargs)

    def only(self, result):
        self.assertEqual(len(result["benchmarks"]), 1)
        return result["benchmarks"][0]

    def test_fixture_is_admissible_evidence(self):
        self.assertEqual(validate_current_capability_run_artifact(capability_run(A_OUTCOMES)), [])

    def test_identical_outcomes_from_two_runs(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate(A_OUTCOMES)]))
        self.assertEqual(item["status"], "compared")
        self.assertEqual(item["counts"], {
            "items_in_panel": 8, "items_compared": 8, "items_not_compared": 0, "unscored_in_a": 0,
            "unscored_in_b": 0, "both_passed": 5, "both_failed": 3, "passed_in_a_only": 0,
            "passed_in_b_only": 0, "a_passed_of_compared": 5, "b_passed_of_compared": 5, "partial": False})

    def test_losses_and_gains(self):
        counts = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate(B_OUTCOMES)]))["counts"]
        self.assertEqual((counts["both_passed"], counts["both_failed"]), (3, 2))
        self.assertEqual((counts["passed_in_a_only"], counts["passed_in_b_only"]), (2, 1))
        self.assertEqual((counts["a_passed_of_compared"], counts["b_passed_of_compared"]), (5, 4))

    def test_counts_equal_describe_paired_called_directly(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate(B_OUTCOMES)]))

        def arm(outcomes, run_id):
            rows = [{"item_id": "case_%03d" % i, "status": "scored", "selected_option": "pass" if ok else "fail",
                     "correct": ok} for i, ok in enumerate(outcomes)]
            return pa.build_arm(rows, protocol_fingerprint="p", scorer_version="s", run_id=run_id)

        direct = pa.describe_paired(arm(A_OUTCOMES, "caprun-a"), arm(B_OUTCOMES, "caprun-b"), lineage="claimed")
        saved = item["paired_counts"]
        self.assertEqual(saved["record_type"], pa.COUNTS_TYPE)
        for key in ("correctness_changes", "absolute", "panel", "complete", "delta_points", "run_ids", "lineage"):
            self.assertEqual(saved[key], direct[key], key)
        self.assertNotIn("answer_churn", saved)
        changes = direct["correctness_changes"]
        self.assertEqual(item["counts"]["passed_in_b_only"], changes["gains"])
        self.assertEqual(item["counts"]["passed_in_a_only"], changes["losses"])
        self.assertEqual(item["counts"]["both_passed"], changes["both_correct"])
        self.assertEqual(item["counts"]["both_failed"], changes["both_wrong"])

    def test_mismatched_fixture_revision_is_refused(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate(B_OUTCOMES, fixture="fixture-2026-09")]))
        self.assertEqual((item["status"], item["reason"]), ("refused", "protocol_mismatch"))
        self.assertEqual(item["differs"], ["protocol.fixture_revision"])
        self.assertNotIn("counts", item)

    def test_mismatched_selection_is_refused(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate(B_OUTCOMES[:6])]))
        self.assertEqual(item["reason"], "protocol_mismatch")
        self.assertEqual(item["differs"], ["protocol.case_count", "protocol.selection_sha256"])

    def test_mismatched_generation_settings_are_refused(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate(B_OUTCOMES, preset="thinking_v2")]))
        self.assertEqual(item["reason"], "protocol_mismatch")
        self.assertEqual(item["differs"], ["subject.generation_preset"])

    def test_mismatched_scorer_is_refused(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate(B_OUTCOMES, policy="exact_answer_v2")]))
        self.assertEqual((item["status"], item["reason"]), ("refused", "scorer_mismatch"))

    def test_generation_failures_are_missing_evidence_not_fails(self):
        with_failures = [True, None, False, None, True, False, False, True]
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate(with_failures)]))
        counts = item["counts"]
        self.assertTrue(counts["partial"])
        self.assertEqual((counts["items_in_panel"], counts["items_compared"], counts["items_not_compared"]), (8, 6, 2))
        self.assertEqual((counts["unscored_in_a"], counts["unscored_in_b"]), (0, 2))
        self.assertEqual(counts["both_passed"] + counts["both_failed"] + counts["passed_in_a_only"]
                         + counts["passed_in_b_only"], 6)
        self.assertEqual((counts["a_passed_of_compared"], counts["b_passed_of_compared"]), (4, 3))
        self.assertIsNone(item["paired_counts"]["delta_points"])
        text = pc.render(self.pair_again())
        self.assertIn("missing evidence, not fails", text)

    def pair_again(self):
        return pc.compare_runs(os.path.join(self.root, "a"), os.path.join(self.root, "b"))

    def test_run_with_no_scored_item_is_refused(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate([None] * 8)]))
        self.assertEqual((item["reason"], item["run"]), ("no_scored_items", "b"))

    def test_fractional_item_scores_are_refused(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate([0.5] + B_OUTCOMES[1:])]))
        self.assertEqual((item["reason"], item["run"]), ("non_binary_item_scores", "b"))

    def test_benchmark_present_on_one_side_only(self):
        result = self.pair([capability_run(A_OUTCOMES), capability_run(A_OUTCOMES, benchmark_id=OTHER, run_id="x")],
                           [candidate(B_OUTCOMES)])
        by_id = {item["benchmark_id"]: item for item in result["benchmarks"]}
        self.assertEqual(by_id[BENCH]["status"], "compared")
        self.assertEqual((by_id[OTHER]["status"], by_id[OTHER]["reason"]), ("refused", "only_in_run_a"))
        filtered = pc.compare_runs(os.path.join(self.root, "a"), os.path.join(self.root, "b"),
                                   benchmarks=[OTHER, "absent_benchmark"])
        self.assertEqual([(i["benchmark_id"], i["reason"]) for i in filtered["benchmarks"]],
                         [("absent_benchmark", "not_found"), (OTHER, "only_in_run_a")])

    def test_repeats_are_never_pooled(self):
        result = self.pair([capability_run(A_OUTCOMES), capability_run(A_OUTCOMES, run_id="caprun-a2")],
                           [candidate(B_OUTCOMES)])
        self.assertEqual(self.only(result)["reason"], "ambiguous_benchmark")

    def test_a_run_is_not_paired_with_itself(self):
        run_a = write_run(self.root, "a", [capability_run(A_OUTCOMES)])
        self.assertEqual(self.only(pc.compare_runs(run_a, run_a))["reason"], "same_run")

    def test_inadmissible_and_unidentified_records(self):
        stale = candidate(B_OUTCOMES)
        stale["artifact_spec_version"] = "0.1.0"
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [stale]))
        self.assertEqual((item["reason"], item["run"], item["error_count"]), ("artifact_not_admissible", "b", 1))
        unknown_fixture = self.only(pc.compare_runs(
            os.path.join(self.root, "a"), write_run(self.root, "c", [candidate(B_OUTCOMES, fixture="unknown")])))
        self.assertEqual((unknown_fixture["reason"], unknown_fixture["run"]), ("missing_identity", "b"))
        nameless = candidate(B_OUTCOMES)
        del nameless["protocol"]["task_version"]
        result = pc.compare_runs(os.path.join(self.root, "a"), write_run(self.root, "d", [nameless]))
        self.assertEqual(result["runs"]["b"], {"capability_runs": 1, "unidentified_records": 1})
        self.assertEqual(self.only(result)["reason"], "only_in_run_a")

    def test_run_bundle_layout_checks_the_sibling_summary(self):
        def bundle(name, record, summary):
            directory = os.path.join(self.root, name, "artifacts", "capability", BENCH)
            os.makedirs(directory)
            with open(os.path.join(directory, "capability_run.json"), "w", encoding="utf-8") as handle:
                json.dump(record, handle)
            if summary is not None:
                with open(os.path.join(directory, "summary.json"), "w", encoding="utf-8") as handle:
                    json.dump(summary, handle)
            return os.path.join(self.root, name)

        summary = {"status": "completed", "benchmark_id": BENCH, "primary_metric": {"name": "accuracy", "value": 0.5},
                   "scoring_policy": "exact_answer_accuracy_v1"}
        run_a = bundle("bundle_a", capability_run(A_OUTCOMES), summary)
        run_b = bundle("bundle_b", candidate(B_OUTCOMES), summary)
        self.assertEqual(self.only(pc.compare_runs(run_a, run_b))["counts"]["passed_in_a_only"], 2)
        # The capability artifact directory inside a bundle can be named directly.
        inner = os.path.join(run_b, "artifacts", "capability", BENCH)
        self.assertEqual(self.only(pc.compare_runs(run_a, inner))["status"], "compared")
        no_summary = bundle("bundle_c", candidate(B_OUTCOMES), None)
        item = self.only(pc.compare_runs(run_a, no_summary))
        self.assertEqual((item["reason"], item["run"]), ("artifact_not_admissible", "b"))
        contradicted = bundle("bundle_d", candidate(B_OUTCOMES), dict(summary, primary_metric={"value": 0.9}))
        self.assertEqual(self.only(pc.compare_runs(run_a, contradicted))["reason"], "artifact_not_admissible")
        degraded = bundle("bundle_e", candidate([True, None] + B_OUTCOMES[2:]), dict(summary, status="degraded"))
        partial = self.only(pc.compare_runs(run_a, degraded))
        self.assertEqual((partial["status"], partial["counts"]["partial"]), ("compared", True))

    def test_quarantined_benchmark_is_refused(self):
        quarantined = "reasoning_constraint_stress_v1"
        item = self.only(self.pair([capability_run(A_OUTCOMES, benchmark_id=quarantined)],
                                   [candidate(B_OUTCOMES, benchmark_id=quarantined)]))
        self.assertEqual((item["status"], item["reason"]), ("refused", "benchmark_excluded"))

    def test_every_refusal_reason_is_registered(self):
        self.assertEqual(len(set(pc.REFUSAL_REASONS)), len(pc.REFUSAL_REASONS))
        for reason in pa.REFUSAL_REASONS:
            self.assertIn(reason, pc.REFUSAL_REASONS)
        with self.assertRaises(ValueError):
            pc._refusal(BENCH, "made_up_reason")

    def test_same_model_different_quant_labelling(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)], [candidate(B_OUTCOMES)]))
        self.assertEqual(item["relation"], "same_model_different_quant")
        self.assertEqual(item["quantization"], {"a": "q8_0", "b": "q4_k_m"})
        self.assertEqual(item["paired_counts"]["lineage"], "claimed")
        text = pc.render(self.pair_again())
        self.assertIn("same model reference, different quantization labels (A q8_0, B q4_k_m)", text)
        self.assertIn("between these two files", text)

    def test_cross_model_labelling(self):
        item = self.only(self.pair([capability_run(A_OUTCOMES)],
                                   [candidate(B_OUTCOMES, model="meta/Llama-9B", filename="llama-9b-Q4_K_M.gguf")]))
        self.assertEqual((item["status"], item["relation"]), ("compared", "cross_model"))
        self.assertEqual(item["paired_counts"]["lineage"], "unknown")
        self.assertEqual(item["counts"]["passed_in_a_only"], 2)
        text = pc.render(self.pair_again())
        self.assertIn("CROSS-MODEL", text)
        self.assertIn("not a comparison of two quantizations of one model", text)
        self.assertNotIn("quantization labels (A", text)

    def test_other_model_relations(self):
        same_file = self.only(self.pair([capability_run(A_OUTCOMES)],
                                        [capability_run(A_OUTCOMES, run_id="caprun-b")]))
        self.assertEqual(same_file["relation"], "same_model_same_file")
        left, right = capability_run(A_OUTCOMES), candidate(B_OUTCOMES, filename="weights.gguf")
        self.assertEqual(pc.model_relation(left, right)["relation"], "same_model_quant_unconfirmed")
        del right["subject"]["model"]["model"]
        self.assertEqual(pc.model_relation(left, right)["relation"], "model_unrecorded")

    def test_default_output_has_counts_only(self):
        result = self.pair([capability_run(A_OUTCOMES), capability_run(A_OUTCOMES, benchmark_id=OTHER, run_id="x")],
                           [candidate(B_OUTCOMES), candidate(B_OUTCOMES, benchmark_id=OTHER, run_id="y",
                                                             fixture="fixture-2026-09")])
        text = pc.render(result)
        encoded = json.dumps(result)
        for output in (text, encoded):
            self.assertNotIn(ANSWER_MARKER, output)
            self.assertNotIn(self.root, output)
            self.assertNotIn("/private/models", output)
            self.assertNotIn(".gguf", output)
            self.assertNotIn("Qwen", output)
            self.assertNotIn("mcnemar", output.lower())
            self.assertNotIn("experimental_statistics", output)
        for word in ("equivalent", "no loss", "better", "worse", "degrad", "regress", "significant", "tied"):
            self.assertNotIn(word, text.lower())
        self.assertIn("No statistical test was run", text)
        self.assertIn("%s: protocol_mismatch (differs: protocol.fixture_revision)" % OTHER, text)

    def test_statistical_labels_are_not_exposed(self):
        run_a = write_run(self.root, "a", [capability_run(A_OUTCOMES)])
        run_b = write_run(self.root, "b", [candidate(B_OUTCOMES)])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
            pc.main([run_a, run_b, "--experimental-statistics"])
        self.assertEqual((raised.exception.code, out.getvalue()), (2, ""))
        self.assertFalse(hasattr(pc, "EXPERIMENTAL_HEADING"))
        with self.assertRaises(TypeError):
            pc.compare_runs(run_a, run_b, experimental_statistics=True)

    def test_cli_exit_codes_and_json_shape(self):
        run_a = write_run(self.root, "a", [capability_run(A_OUTCOMES)])
        run_b = write_run(self.root, "b", [candidate(B_OUTCOMES)])
        code, out, err = run_cli(run_a, run_b, "--json")
        self.assertEqual((code, err), (0, ""))
        payload = json.loads(out)
        self.assertEqual(sorted(payload), ["benchmarks", "experimental", "format", "runs", "statement"])
        self.assertEqual(payload["format"], pc.FORMAT)
        self.assertEqual(payload["statement"], pc.STATEMENT)
        self.assertEqual(sorted(payload["benchmarks"][0]), [
            "benchmark_id", "counts", "identity", "paired_counts", "quantization", "relation", "status"])
        self.assertEqual(payload["benchmarks"][0]["identity"], {
            "fixture_revision": "fixture-2026-07", "scoring_policy": "exact_answer_accuracy_v1",
            "generation_preset_id": "direct_answer_v1"})
        code, out, _ = run_cli(run_a, run_b)
        self.assertEqual(code, 0)
        self.assertIn("passed in A only                   2", out)
        code, out, _ = run_cli(run_a, run_b, "--benchmark", OTHER)
        self.assertEqual(code, 0)
        self.assertIn("%s: not_found" % OTHER, out)
        empty = os.path.join(self.root, "empty")
        os.makedirs(empty)
        for bad in (os.path.join(self.root, "absent"), empty, os.path.join(run_b, "capability_0", "predictions.jsonl")):
            code, out, err = run_cli(run_a, bad)
            self.assertEqual((code, out), (2, ""))
            self.assertIn("Nothing was compared", err)
            self.assertNotIn(self.root, err)
        code, out, err = run_cli(run_a, run_b, "--benchmark", "../etc")
        self.assertEqual((code, out), (2, ""))


if __name__ == "__main__":
    unittest.main()
