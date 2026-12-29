"""Tests for infergrade.study_capture (synthetic data; no inference, network or real records)."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import json
import os
import runpy
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from infergrade import __version__
from infergrade import capabilities as cap
from infergrade.capabilities import execute_capability_suite
from infergrade.request import RunRequest
from infergrade.runtime_placement import record_runtime_placement
from infergrade import study_capture as sc

ARTIFACT = "a" * 64
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
# The real MMLU-Pro scorer, loaded from source: its evaluate() scores the synthetic suite and its
# _prediction_letter() is the trusted function handed to the commitment (no parser is duplicated).
SCORER = runpy.run_path(os.path.join(REPO_ROOT, "containers", "capability-mmlu-pro", "runner.py"))
LETTER = SCORER["_prediction_letter"]
PROMPT_MARKER = "zz-private-prompt-7f3a"
METAL_LOG = ("load_tensors: offloaded 37/37 layers to GPU\n"
             "load_tensors: MTL0 model buffer size = 4 GiB\n"
             "llama_context: n_ctx = 4096\n")
CASES = [
    {"case_id": "mmlu_pro/%d" % i, "task_id": "mmlu_pro/%d" % i, "category": "math" if i % 2 else "other",
     "prompt": "%s %d? Final answer letter:" % (PROMPT_MARKER, i), "answer": "ABCD"[i % 4]}
    for i in range(1, 5)
]


class _PlacementAdapter(object):
    """Answers from a fixed table; every generation reports the receipt of the invocation that served it."""

    def __init__(self, answers, receipts):
        self.answers = answers
        self.receipts = receipts  # case index -> receipt
        self.calls = 0

    def generate_text(self, request, prompt, max_tokens):
        index = self.calls
        self.calls += 1
        return {"text": self.answers[index], "status": "completed", "error": None,
                "runtime_placement": self.receipts[min(index, len(self.receipts) - 1)]}


def _receipt(output_dir, log=METAL_LOG):
    request = SimpleNamespace(runtime_selector={"accelerator": {"api": "metal"}}, output_dir=output_dir,
                              native_cuda_devices=None, backend_flags=[])
    with mock.patch("infergrade.runtime_placement.frozen", return_value=None):
        return record_runtime_placement(request, ["llama-server", "-c", "4096", "-ngl", "99"], log,
                                        "capability_server")


def run_suite(tempdir, answers, receipts):
    """One synthetic MMLU-Pro suite through the real execute_capability_suite (scorer and fixtures faked)."""

    def fake_prepare(spec, benchmark_dir, tier):
        with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
            for case in CASES:
                handle.write(json.dumps(case) + "\n")
        with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump({"benchmark_id": "mmlu_pro_reference_v1", "dataset_revision": "54611cde22c74cca43dd78732198de6abe971398",
                       "sample_policy": "category_round_robin_v1", "category_count": 2}, handle)

    def fake_evaluate(spec, benchmark_dir, expected_count):
        SCORER["evaluate"](benchmark_dir)  # the container's scorer, run in-process on the synthetic files
        with open(os.path.join(benchmark_dir, "summary.json"), "r", encoding="utf-8") as handle:
            return json.load(handle)

    request = RunRequest(model="Qwen/Qwen3-4B", backend="llama.cpp", tier="standard", use_case="general_assistant",
                         output_dir=tempdir, benchmark_check_ids=["mmlu_pro_reference_v1"], simulate=False)
    image = {"container_image": "ghcr.io/bfogels/infergrade-mmlu-pro:%s" % __version__,
             "container_image_id": "sha256:" + "5" * 64,
             "container_repo_digests": ["ghcr.io/bfogels/infergrade-mmlu-pro@sha256:" + "5" * 64]}
    with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare), \
            mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate), \
            mock.patch("infergrade.capabilities.container_image_identity", return_value=image):
        execution = execute_capability_suite(_PlacementAdapter(answers, receipts), request)
    summary = execution.benchmark_results["mmlu_pro_reference_v1"]
    base = os.path.join(tempdir, "artifacts", "capability", "mmlu_pro_reference_v1")
    with open(os.path.join(base, "predictions.jsonl"), "r", encoding="utf-8") as handle:
        predictions = [json.loads(line) for line in handle if line.strip()]
    with open(os.path.join(base, "cases.jsonl"), "r", encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    selection = cap._benchmark_selection_check(cap.selection_metadata_for_request(request), "mmlu_pro_reference_v1")
    return summary, predictions, cases, selection


def rederive(summary, predictions, cases, selection):
    """Give a mutated summary the protocol identity Runner itself derives for it."""
    summary["protocol_identity"] = cap._case_benchmark_protocol_identity(
        cap.CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"], cases, predictions, summary, selection)
    return summary


class StudyCommitmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="infergrade-study-capture-")
        dirs = [os.path.join(cls.tmp, name) for name in ("a", "b", "c")]
        cls.receipt = _receipt(dirs[0])
        cls.other_receipt = _receipt(dirs[1])  # same placement, different invocation (another session)
        answers = list("BCDA")  # expected answers are B, C, D, A for cases 1..4
        answers[3] = "C"  # 3 of 4 correct
        cls.summary, cls.predictions, cls.cases, cls.selection = run_suite(dirs[0], answers, [cls.receipt])
        cls.alt_summary, cls.alt_predictions, _, _ = run_suite(dirs[1], answers, [cls.other_receipt])
        # Same counts, different answers: case 3 right->wrong, case 4 wrong->right keeps 3 of 4.
        changed = list("BCAA")
        cls.changed_summary, cls.changed_predictions, _, _ = run_suite(dirs[2], changed, [cls.receipt])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def commit(self, summary=None, predictions=None, artifact=ARTIFACT):
        return sc.build_study_commitment(artifact, self.summary if summary is None else summary,
                                         self.predictions if predictions is None else predictions,
                                         self.cases, self.selection, LETTER)

    def verify(self, commitment, summary=None, predictions=None, artifact=ARTIFACT):
        return sc.verify_study_commitment(commitment, artifact, self.summary if summary is None else summary,
                                          self.predictions if predictions is None else predictions, self.cases,
                                          self.selection, LETTER)

    def refused(self, reason, fn):
        with self.assertRaises(sc.StudyCommitmentError) as caught:
            fn()
        self.assertEqual(caught.exception.reason, reason)

    # -- round trip through real Runner functions ------------------------------------------------------
    def test_suite_round_trip(self):
        self.assertEqual(self.summary["status"], "completed")
        self.assertIn("protocol_identity", self.summary)
        commitment = self.commit()
        self.assertEqual(commitment["counts"], {"total": 4, "correct": 3, "invalid": 0, "invocations": 1})
        self.assertEqual(self.verify(commitment, self.summary, self.predictions), commitment)
        # JSON round trip of the evidence (as written and read back) verifies too.
        reread = json.loads(json.dumps(self.predictions))
        sc.verify_study_commitment(json.loads(json.dumps(commitment)), ARTIFACT, json.loads(json.dumps(self.summary)),
                                   reread, json.loads(json.dumps(self.cases)), json.loads(json.dumps(self.selection)),
                                   LETTER)

    def test_output_is_allowlisted_and_private_text_free(self):
        commitment = self.commit()
        text = json.dumps(commitment)
        for needle in (PROMPT_MARKER, "mmlu_pro/1", self.receipt["invocation_id"], self.tmp):
            self.assertNotIn(needle, text)
        self.assertEqual(set(commitment), set(sc._COMMITMENT_KEYS))
        self.assertEqual(set(commitment["protocol"]), {"fingerprint_sha256", "input_identity_sha256",
                                                       "scoring_identity_sha256", "generation_identity_sha256",
                                                       "registry_metadata_sha256", "selection_check_sha256"})
        self.assertEqual(set(commitment["scorer"]), {"metadata_sha256"})

    # -- Identical scope and counts, another session -----------------------------------
    def test_redirect_to_an_identical_study_from_another_session_is_refused(self):
        original = self.commit()
        alternate = self.commit(self.alt_summary, self.alt_predictions)
        self.assertEqual(original["counts"], alternate["counts"])
        self.assertEqual(original["protocol"], alternate["protocol"])
        self.assertNotEqual(original["study_commitment_sha256"], alternate["study_commitment_sha256"])
        self.refused("prediction_evidence_mismatch",
                     lambda: self.verify(original, self.alt_summary, self.alt_predictions))
        # Even with every other row field equal, swapping only the invocation is caught by membership.
        swapped = [dict(row, runtime_placement=self.other_receipt) for row in self.predictions]
        self.refused("task_performance_mismatch",
                     lambda: self.verify(original, predictions=swapped))

    def test_invocation_membership_alone_is_bound(self):
        original = self.commit()
        swapped = [dict(row, runtime_placement=self.other_receipt) for row in self.predictions]
        summary = dict(self.summary, task_performance=cap._summarize_task_performance_rows(swapped))
        recomputed = self.commit(summary, swapped)
        self.assertNotEqual(original["invocations"], recomputed["invocations"])
        self.assertEqual(original["counts"], recomputed["counts"])

    def test_swapped_invocation_links_in_summary_are_refused(self):
        rows = copy.deepcopy(self.predictions)
        rows[1]["runtime_placement"] = self.other_receipt
        performance = cap._summarize_task_performance_rows(rows)
        summary = dict(self.summary, task_performance=performance)
        saved = self.commit(summary, rows)
        a, b = performance["item_observations"][:2]
        self.assertEqual(a["placement_fingerprint"], b["placement_fingerprint"])
        self.assertNotEqual(a["placement_invocation_id"], b["placement_invocation_id"])
        a["placement_invocation_id"], b["placement_invocation_id"] = (
            b["placement_invocation_id"], a["placement_invocation_id"]
        )
        self.refused("task_performance_mismatch", lambda: self.commit(summary, rows))
        self.refused("task_performance_mismatch", lambda: self.verify(saved, summary, rows))

    def test_bounded_summary_does_not_truncate_membership(self):
        rows = [
            dict(self.predictions[0], case_id=str(i),
                 runtime_placement=dict(self.receipt, invocation_id="%032x" % i))
            for i in range(129)
        ]
        performance = cap._summarize_task_performance_rows(rows)
        self.assertFalse(performance["runtime_placement_receipts_complete"])
        self.assertEqual(len(performance["runtime_placement_receipts"]), 128)
        self.assertEqual(sc._invocations(rows, performance)["count"], 129)
        performance["runtime_placement_receipts_complete"] = True
        self.refused("task_performance_mismatch", lambda: sc._invocations(rows, performance))

    # -- changed answers at equal counts --------------------------------------------------------------
    def test_changed_answers_at_equal_counts_are_refused(self):
        original = self.commit()
        changed = self.commit(self.changed_summary, self.changed_predictions)
        self.assertEqual(original["counts"]["correct"], changed["counts"]["correct"])
        self.assertNotEqual(original["evidence"], changed["evidence"])
        self.refused("prediction_evidence_mismatch",
                     lambda: self.verify(original, self.changed_summary, self.changed_predictions))

    # -- inconsistent or substituted protocol, scorer, artifact ---------------------------------------
    def test_inconsistent_protocol_identity_is_refused(self):
        summary = copy.deepcopy(self.summary)
        summary["protocol_identity"]["scoring_identity_sha256"] = "0" * 64  # fingerprint left stale
        self.refused("protocol_identity_inconsistent", lambda: self.commit(summary))
        summary = copy.deepcopy(self.summary)
        summary["protocol_identity"]["benchmark_id"] = "gpqa_diamond_reference_v1"
        self.refused("protocol_identity_inconsistent", lambda: self.commit(summary))
        summary = copy.deepcopy(self.summary)
        summary.pop("protocol_identity")
        self.refused("protocol_identity_missing", lambda: self.commit(summary))

    def test_a_self_consistent_but_underived_protocol_is_refused(self):
        summary = copy.deepcopy(self.summary)
        identity = summary["protocol_identity"]
        identity["scoring_identity_sha256"] = "1" * 64
        identity["fingerprint_sha256"] = sc._digest({k: v for k, v in identity.items() if k != "fingerprint_sha256"})
        self.refused("protocol_identity_inconsistent", lambda: self.commit(summary))

    def test_scorer_and_artifact_substitution(self):
        original = self.commit()
        summary = copy.deepcopy(self.summary)
        summary["container_runtime"]["container_image_id"] = "sha256:" + "6" * 64
        self.refused("protocol_identity_inconsistent", lambda: self.verify(original, summary))
        rederive(summary, self.predictions, self.cases, self.selection)
        self.refused("protocol_mismatch", lambda: self.verify(original, summary))
        self.refused("artifact_mismatch",
                     lambda: self.verify(original, artifact="b" * 64))
        summary = copy.deepcopy(self.summary)
        summary["container_runtime"]["container_image_id"] = None
        self.refused("scorer_identity_missing", lambda: self.commit(summary))
        self.refused("invalid_artifact_sha256", lambda: self.commit(artifact="A" * 64))

    # -- missing, conflicting or partial evidence -----------------------------------------------------
    def test_missing_or_invalid_placement(self):
        rows = copy.deepcopy(self.predictions)
        rows[1].pop("runtime_placement")
        self.refused("placement_receipt_missing", lambda: self.commit(predictions=rows))
        rows = copy.deepcopy(self.predictions)
        rows[1]["runtime_placement"]["offloaded_layers"] = 36  # receipt fingerprint no longer matches
        self.refused("placement_receipt_invalid", lambda: self.commit(predictions=rows))

    def test_one_invocation_id_with_two_receipts_conflicts(self):
        different = _receipt(os.path.join(self.tmp, "d"), METAL_LOG.replace("37/37", "36/37"))
        forged = dict(different, invocation_id=self.receipt["invocation_id"])  # id excluded from the fingerprint
        rows = copy.deepcopy(self.predictions)
        rows[2]["runtime_placement"] = forged
        self.assertIsNotNone(sc.validated_runtime_placement(forged))
        self.refused("placement_receipt_conflict", lambda: self.commit(predictions=rows))

    def test_partial_or_mismatched_evidence(self):
        self.refused("partial_evidence", lambda: self.commit(predictions=self.predictions[:3]))
        rows = copy.deepcopy(self.predictions)
        rows[3]["generation_status"], rows[3]["generation_failure_kind"] = "failed", "generation"
        self.refused("partial_evidence", lambda: self.commit(predictions=rows))
        rows = copy.deepcopy(self.predictions)
        rows[3] = copy.deepcopy(rows[2])
        self.refused("duplicate_case", lambda: self.commit(predictions=rows))
        rows = copy.deepcopy(self.predictions)
        rows[3]["case_id"] = rows[2]["case_id"]
        self.refused("task_link_mismatch", lambda: self.commit(predictions=rows))
        summary = copy.deepcopy(self.summary)
        summary["metrics"]["correct_count"] = 4
        self.refused("totals_mismatch", lambda: self.commit(summary))
        summary = copy.deepcopy(self.summary)
        summary["case_results"][0]["case_id"] = "mmlu_pro/99"
        self.refused("case_outcome_mismatch", lambda: self.commit(summary))
        summary = dict(self.summary, status="degraded")
        self.refused("study_not_completed", lambda: self.commit(summary))
        self.refused("predictions_missing", lambda: self.commit(predictions=[]))

    def test_tampered_commitment(self):
        commitment = self.commit()
        forged = copy.deepcopy(commitment)
        forged["counts"]["correct"] = 4
        self.refused("commitment_digest_mismatch",
                     lambda: self.verify(forged, self.summary, self.predictions))
        extra = dict(commitment, note="x")
        self.refused("commitment_malformed",
                     lambda: self.verify(extra, self.summary, self.predictions))

    # -- Observed results and consistency checks ------------------------------------------
    def test_real_scorer_produced_the_summary(self):
        for key in ("case_results", "primary_metric", "scoring_policy", "category_metrics"):
            self.assertIn(key, self.summary)
        rescored = sc.build_study_commitment(ARTIFACT, self.summary, self.predictions, self.cases, self.selection, LETTER)
        self.assertEqual(rescored["counts"]["correct"], sum(r["correct"] for r in self.summary["case_results"]))

    def test_mismatched_inputs_and_outcomes(self):
        sentinel = "private-sentinel"
        outcomes = {}
        for case in ("good", "artifact_newline", "private_scorer", "private_policy", "private_registry",
                     "unscored_correct", "changed_prediction", "changed_outcome", "bogus_metric",
                     "dropped_completion", "task_disagreement", "missing_total"):
            s, p = copy.deepcopy((self.summary, self.predictions))
            artifact = ARTIFACT
            if case == "artifact_newline":
                artifact += "\n"
            if case == "private_scorer":
                s["container_runtime"]["container_image_id"] = "/private-fixture/" + sentinel
            if case == "private_policy":
                s["scoring_policy"] = sentinel
            if case == "private_registry":
                identity = s["protocol_identity"]
                identity["registry_version"] = sentinel
                identity.pop("fingerprint_sha256")
                identity["fingerprint_sha256"] = sc._digest(identity)
            if case == "unscored_correct":
                p[0].update(generation_status="failed", generation_failure_kind="model_output")
            if case == "changed_prediction":
                p[0].update(completion="A")
            if case == "changed_outcome":
                s["case_results"][0]["predicted"] = "A"
            if case == "bogus_metric":
                s["primary_metric"]["value"] = 0
            if case == "dropped_completion":
                p[0].pop("completion", None)
            if case == "task_disagreement":
                p[0]["task_id"] = "unrelated-task"
            if case == "missing_total":
                s.pop("total_cases", None)
            try:
                c = sc.build_study_commitment(artifact, s, p, self.cases, self.selection, LETTER)
                sc.verify_study_commitment(c, artifact, s, p, self.cases, self.selection, LETTER)
                self.assertNotIn(sentinel, json.dumps(c))
                outcomes[case] = "verified"
            except sc.StudyCommitmentError as exc:
                outcomes[case] = exc.reason
        self.assertEqual(outcomes, {
            "good": "verified", "artifact_newline": "invalid_artifact_sha256",
            # Labels that disagree with Runner's own derived protocol are refused (see the privacy test for
            # consistent ones).
            "private_scorer": "protocol_identity_inconsistent", "private_policy": "protocol_identity_inconsistent",
            "private_registry": "protocol_identity_inconsistent",
            "unscored_correct": "partial_evidence", "changed_prediction": "case_outcome_mismatch",
            "changed_outcome": "case_outcome_mismatch", "bogus_metric": "totals_mismatch",
            "dropped_completion": "prediction_row_invalid", "task_disagreement": "task_link_mismatch",
            "missing_total": "totals_mismatch"})

    def test_metadata_is_bound_by_digest_and_never_echoed(self):
        original = self.commit()
        sentinel = "private-sentinel"
        for field in ("scoring_policy", "container_image_id"):
            summary = copy.deepcopy(self.summary)
            if field == "scoring_policy":
                summary["scoring_policy"] = sentinel
            else:
                summary["container_runtime"]["container_image_id"] = "/private-fixture/" + sentinel
            self.refused("protocol_identity_inconsistent", lambda: self.commit(summary))  # stale identity
            rederive(summary, self.predictions, self.cases, self.selection)  # a matching protocol first
            commitment = self.commit(summary)
            self.assertNotIn(sentinel, json.dumps(commitment))
            self.verify(commitment, summary)
            self.refused("protocol_mismatch", lambda: self.verify(original, summary))

    def test_task_revision_and_protocol_evidence(self):
        cases = {
            "task_revision": ("task_revision_mismatch", lambda s, p: p[0].update(task_revision="0" * 64)),
            "declared_failure": ("generation_failures_reported", lambda s, p: s.update(generation_failure_count=2)),
            "outcome_int": ("case_outcome_mismatch", lambda s, p: s["case_results"][0].update(correct=1)),
            "total_float": ("totals_mismatch", lambda s, p: s["metrics"].update(total_count=4.0)),
            "score_policy": ("protocol_identity_inconsistent", lambda s, p: s.update(scoring_policy="unrelated")),
            "image": ("protocol_identity_inconsistent",
                      lambda s, p: s["container_runtime"].update(container_image_id="sha256:" + "6" * 64)),
        }
        for name, (reason, mutate) in cases.items():
            with self.subTest(name=name):
                s, p = copy.deepcopy((self.summary, self.predictions))
                mutate(s, p)
                self.refused(reason, lambda: self.commit(s, p))
        for field, value in (("registry_version", "changed"), ("generation_identity_sha256", "0" * 64)):
            with self.subTest(name=field):
                s = copy.deepcopy(self.summary)
                identity = s["protocol_identity"]
                identity[field] = value
                identity.pop("fingerprint_sha256")
                identity["fingerprint_sha256"] = sc._digest(identity)  # self-consistent, not Runner's
                self.refused("protocol_identity_inconsistent", lambda: self.commit(s))

    def test_selection_check_is_required_and_bound(self):
        for selection in ({}, None, dict(self.selection, check_id="gpqa_diamond_reference_v1")):
            self.refused("selection_check_invalid", lambda: sc.build_study_commitment(
                ARTIFACT, self.summary, self.predictions, self.cases, selection, LETTER))
        altered = dict(self.selection, score_policy_id="unrelated_policy")
        self.refused("protocol_identity_inconsistent", lambda: sc.build_study_commitment(
            ARTIFACT, self.summary, self.predictions, self.cases, altered, LETTER))

    def test_ambiguous_completion_and_response_refused(self):
        rows = copy.deepcopy(self.predictions)
        rows[0].update(completion="", response="B")
        self.refused("prediction_row_invalid", lambda: self.commit(predictions=rows))

    def test_invalid_choice_codes_refused(self):
        cases = copy.deepcopy(self.cases)
        cases[0]["answer"] = "Z"
        self.refused("cases_invalid", lambda: sc.build_study_commitment(
            ARTIFACT, self.summary, self.predictions, cases, self.selection, LETTER))
        self.refused("scorer_function_missing", lambda: sc.build_study_commitment(
            ARTIFACT, self.summary, self.predictions, self.cases, self.selection, lambda _: "Z"))

    def test_invalid_completed_answer_counts_as_wrong(self):
        rows = copy.deepcopy(self.predictions)
        rows[0]["completion"] = "I cannot decide."
        directory = tempfile.mkdtemp(dir=self.tmp)
        for name, data in (("predictions.jsonl", rows), ("cases.jsonl", self.cases)):
            with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
                handle.write("".join(json.dumps(r) + "\n" for r in data))
        SCORER["evaluate"](directory)
        with open(os.path.join(directory, "summary.json"), "r", encoding="utf-8") as handle:
            rescored = json.load(handle)
        summary = dict(copy.deepcopy(self.summary), **{k: rescored[k] for k in
                       ("case_results", "metrics", "primary_metric", "category_metrics")})
        commitment = self.commit(summary, rows)
        self.assertEqual(commitment["counts"], {"total": 4, "correct": 2, "invalid": 1, "invocations": 1})
        # Reporting the unparsable answer as correct is refused.
        summary["case_results"][0]["correct"] = True
        self.refused("case_outcome_mismatch", lambda: self.commit(summary, rows))

    def test_cases_must_match_task_revisions_and_the_protocol_input(self):
        cases = copy.deepcopy(self.cases)
        cases[0]["answer"] = "J"
        self.refused("task_revision_mismatch", lambda: sc.build_study_commitment(
            ARTIFACT, self.summary, self.predictions, cases, self.selection, LETTER))
        rows = copy.deepcopy(self.predictions)
        rows[0]["task_revision"] = sc.stable_hash(cases[0], length=64)  # rows follow, protocol does not
        self.refused("protocol_identity_inconsistent", lambda: sc.build_study_commitment(
            ARTIFACT, self.summary, rows, cases, self.selection, LETTER))

    def test_scorer_function_is_required(self):
        self.refused("scorer_function_missing",
                     lambda: sc.build_study_commitment(ARTIFACT, self.summary, self.predictions, self.cases, self.selection, None))

    def test_no_files_are_written(self):
        before = sorted(os.listdir(self.tmp))
        self.commit()
        self.assertEqual(sorted(os.listdir(self.tmp)), before)


if __name__ == "__main__":
    unittest.main()
