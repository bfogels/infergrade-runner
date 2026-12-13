"""Check a completed MMLU-Pro study and bind its private evidence to a digest.

Use the same Runner and trusted scorer code as the original study. The
caller supplies the artifact digest, enriched summary, ordered predictions,
cases, selection check and answer parser. See docs/study_capture.md for
sources and limitations. Matching evidence establishes consistency only.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from infergrade.runtime_placement import validated_runtime_placement
from infergrade.utils import stable_hash

COMMITMENT_VERSION = "infergrade_study_commitment_v1"
# v2 is selected only by passing a runtime binding; without one the v1 commitment and digest are unchanged.
COMMITMENT_VERSION_V2 = "infergrade_study_commitment_v2"
SUPPORTED_BENCHMARK_ID = "mmlu_pro_reference_v1"
CLAIM_BOUNDARY = ("Internal consistency of the supplied evidence only. Not evidence of authenticity, of how the "
                  "study ran, or of comparison eligibility.")

REASONS = (
    "invalid_artifact_sha256",
    "unsupported_benchmark",
    "study_not_completed",
    "scorer_function_missing",
    "protocol_identity_missing",
    "protocol_identity_inconsistent",
    "selection_check_invalid",
    "task_revision_mismatch",
    "generation_failures_reported",
    "scorer_identity_missing",
    "cases_invalid",
    "predictions_missing",
    "prediction_row_invalid",
    "duplicate_case",
    "partial_evidence",
    "task_link_mismatch",
    "case_outcome_mismatch",
    "totals_mismatch",
    "placement_receipt_missing",
    "placement_receipt_invalid",
    "placement_receipt_conflict",
    "task_performance_mismatch",
    "commitment_malformed",
    "commitment_digest_mismatch",
    "artifact_mismatch",
    "protocol_mismatch",
    "scorer_mismatch",
    "prediction_evidence_mismatch",
    "invocation_membership_mismatch",
    "counts_mismatch",
    "commitment_version_mismatch",
    "runtime_binding_invalid",
    "runtime_mismatch",
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROTOCOL_DIGESTS = ("input_identity_sha256", "scoring_identity_sha256", "generation_identity_sha256")
_COMMITMENT_KEYS = frozenset(("commitment_version", "benchmark_id", "artifact_sha256", "protocol", "scorer",
                              "evidence", "invocations", "counts", "claim_boundary", "study_commitment_sha256"))
_COMMITMENT_KEYS_V2 = _COMMITMENT_KEYS | {"runtime"}
_METRIC_KEYS = ("accuracy", "correct_count", "total_count", "invalid_count", "malformed_output_count")


class StudyCommitmentError(ValueError):
    """Evidence cannot be committed or does not match a commitment."""

    def __init__(self, reason: str, detail: str = ""):
        if reason not in REASONS:
            raise ValueError("unknown study commitment reason %r" % reason)
        super().__init__("%s: %s" % (reason, detail) if detail else reason)
        self.reason = reason
        self.detail = detail


def _digest(payload: Any) -> str:
    return stable_hash(payload, length=64)


def _sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _protocol(summary: Mapping[str, Any], cases: List[Mapping[str, Any]], predictions: List[Mapping[str, Any]],
              selection_check: Any) -> Dict[str, Any]:
    if not isinstance(selection_check, Mapping) or selection_check.get("check_id") != SUPPORTED_BENCHMARK_ID:
        raise StudyCommitmentError("selection_check_invalid")
    identity = summary.get("protocol_identity")
    if not isinstance(identity, Mapping):
        raise StudyCommitmentError("protocol_identity_missing")
    from infergrade.capabilities import CAPABILITY_BENCHMARKS, _case_benchmark_protocol_identity

    derived = _case_benchmark_protocol_identity(CAPABILITY_BENCHMARKS[SUPPORTED_BENCHMARK_ID], list(cases),
                                                list(predictions), dict(summary), dict(selection_check))
    if derived is None or not _strict_equal(dict(identity), derived):
        raise StudyCommitmentError("protocol_identity_inconsistent",
                                   "differs from the identity Runner derives from this evidence")
    if not all(_sha(derived[k]) for k in _PROTOCOL_DIGESTS + ("fingerprint_sha256",)):
        raise StudyCommitmentError("protocol_identity_inconsistent", "a protocol digest is not a full sha256")
    return {"fingerprint_sha256": derived["fingerprint_sha256"],
            "input_identity_sha256": derived["input_identity_sha256"],
            "scoring_identity_sha256": derived["scoring_identity_sha256"],
            "generation_identity_sha256": derived["generation_identity_sha256"],
            "registry_metadata_sha256": _digest({"registry_version": derived["registry_version"]}),
            "selection_check_sha256": _digest(dict(selection_check))}


def _strict_equal(a: Any, b: Any) -> bool:
    """Deep equality that also requires identical types (True is not 1, 1 is not 1.0)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a) == set(b) and all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def _scorer(summary: Mapping[str, Any]) -> Dict[str, Any]:
    runtime = summary.get("container_runtime")
    policy = summary.get("scoring_policy")
    if not isinstance(runtime, Mapping) or not _text(policy):
        raise StudyCommitmentError("scorer_identity_missing")
    image_id = runtime.get("container_image_id")
    digests = runtime.get("container_repo_digests")
    if not _text(image_id) or not isinstance(digests, list) or not all(_text(d) for d in digests):
        raise StudyCommitmentError("scorer_identity_missing", "container image identity")
    return {"metadata_sha256": _digest({"scoring_policy": policy, "container_image_id": image_id,
                                        "container_repo_digests": sorted(digests)})}


def _cases(cases: Any) -> Dict[str, Mapping[str, Any]]:
    if not isinstance(cases, list) or not cases:
        raise StudyCommitmentError("cases_invalid", "no cases")
    by_task: Dict[str, Mapping[str, Any]] = {}
    case_ids = set()
    for case in cases:
        if not isinstance(case, Mapping) or not _text(case.get("case_id")) or not _text(case.get("task_id")) \
                or not isinstance(case.get("prompt"), str) or not isinstance(case.get("answer"), str):
            raise StudyCommitmentError("cases_invalid", "case lacks case id, task id, prompt or answer")
        if not re.fullmatch(r"[A-J]", case["answer"]):
            raise StudyCommitmentError("cases_invalid", "invalid answer key")
        if case["task_id"] in by_task or case["case_id"] in case_ids:
            raise StudyCommitmentError("cases_invalid", "duplicate case or task id")
        by_task[case["task_id"]] = case
        case_ids.add(case["case_id"])
    return by_task


def _rows(predictions: Any, cases_by_task: Mapping[str, Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    if not isinstance(predictions, list) or not predictions:
        raise StudyCommitmentError("predictions_missing")
    seen = set()
    for row in predictions:
        if not isinstance(row, Mapping) or row.get("benchmark_id") != SUPPORTED_BENCHMARK_ID \
                or not _text(row.get("case_id")) or not _text(row.get("task_id")):
            raise StudyCommitmentError("prediction_row_invalid", "benchmark, case or task id")
        if row.get("generation_status") != "completed":
            raise StudyCommitmentError("partial_evidence", "a row did not complete generation")
        if not isinstance(row.get("completion"), str) or "response" in row:
            raise StudyCommitmentError("prediction_row_invalid", "expected a single completion field")
        case = cases_by_task.get(row["task_id"])
        if case is None or case["case_id"] != row["case_id"]:
            raise StudyCommitmentError("task_link_mismatch", "row does not link to exactly one case")
        if row.get("task_revision") != stable_hash(dict(case), length=64):
            raise StudyCommitmentError("task_revision_mismatch", "row does not carry its case fixture hash")
        if row["task_id"] in seen:
            raise StudyCommitmentError("duplicate_case")
        seen.add(row["task_id"])
    if seen != set(cases_by_task):
        raise StudyCommitmentError("partial_evidence", "rows do not cover every case")
    return predictions


def _recomputed_results(rows: List[Mapping[str, Any]], cases_by_task: Mapping[str, Mapping[str, Any]],
                        prediction_letter: Callable[[str], Optional[str]]) -> Dict[str, Any]:
    results = []
    totals = defaultdict(int)
    correct_by = defaultdict(int)
    for row in rows:
        case = cases_by_task[row["task_id"]]
        predicted = prediction_letter(row["completion"])
        if predicted is not None and not (isinstance(predicted, str) and re.fullmatch(r"[A-J]", predicted)):
            raise StudyCommitmentError("scorer_function_missing", "scorer function returned a non-letter")
        expected = case["answer"]
        category = str(case.get("category") or "unknown")
        results.append({"case_id": case["case_id"], "task_id": row["task_id"], "category": category,
                        "expected": expected, "predicted": predicted, "correct": predicted == expected})
        totals[category] += 1
        correct_by[category] += 1 if predicted == expected else 0
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    invalid = sum(1 for r in results if r["predicted"] is None)
    accuracy = round(correct / float(total), 6)
    return {
        "case_results": results,
        "metrics": {"accuracy": accuracy, "correct_count": correct, "total_count": total,
                    "invalid_count": invalid, "malformed_output_count": invalid},
        "primary_metric": {"name": "accuracy", "value": accuracy},
        "category_metrics": {c: {"accuracy": round(correct_by[c] / float(n), 6), "correct_count": correct_by[c],
                                 "total_count": n} for c, n in sorted(totals.items())},
    }


def _check_outcomes(summary: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    if not _strict_equal(summary.get("case_results"), expected["case_results"]):
        raise StudyCommitmentError("case_outcome_mismatch", "scorer case results differ from the recomputed ones")
    metrics = summary.get("metrics")
    if not isinstance(metrics, Mapping) or not _strict_equal({k: metrics.get(k) for k in _METRIC_KEYS},
                                                              expected["metrics"]):
        raise StudyCommitmentError("totals_mismatch", "metrics")
    if not _strict_equal(summary.get("primary_metric"), expected["primary_metric"]):
        raise StudyCommitmentError("totals_mismatch", "primary metric")
    if not _strict_equal(summary.get("category_metrics"), expected["category_metrics"]):
        raise StudyCommitmentError("totals_mismatch", "category metrics")
    total = expected["metrics"]["total_count"]
    if not _strict_equal({k: summary.get(k) for k in ("total_cases", "completed_cases")},
                         {"total_cases": total, "completed_cases": total}):
        raise StudyCommitmentError("totals_mismatch", "total or completed cases")
    failures = {k: summary.get(k) for k in ("generation_failure_count", "model_output_failure_count",
                                             "unscored_generation_failure_count")}
    if not _strict_equal(failures, dict.fromkeys(failures, 0)):
        raise StudyCommitmentError("generation_failures_reported")


def _invocations(rows: Sequence[Mapping[str, Any]], performance: Any) -> Dict[str, Any]:
    from infergrade.capabilities import _summarize_task_performance_rows

    receipts: Dict[str, str] = {}
    membership: List[str] = []
    for row in rows:
        raw = row.get("runtime_placement")
        if raw is None:
            raise StudyCommitmentError("placement_receipt_missing")
        receipt = validated_runtime_placement(raw)
        if receipt is None:
            raise StudyCommitmentError("placement_receipt_invalid")
        invocation = receipt["invocation_id"]
        if receipts.setdefault(invocation, receipt["placement_fingerprint"]) != receipt["placement_fingerprint"]:
            raise StudyCommitmentError("placement_receipt_conflict", "one invocation id with two receipts")
        membership.append(invocation)
    # The summary caps receipts and observations. Reapply Runner's limits to
    # check what it retained, but bind every original row above.
    if not _strict_equal(performance, _summarize_task_performance_rows(list(rows))):
        raise StudyCommitmentError("task_performance_mismatch")
    return {"count": len(receipts), "set_sha256": _digest(sorted(receipts.items())),
            "membership_sha256": _digest(membership)}


def build_study_commitment(artifact_sha256: str, summary: Mapping[str, Any], predictions: List[Mapping[str, Any]],
                           cases: List[Mapping[str, Any]], selection_check: Mapping[str, Any],
                           prediction_letter: Callable[[str], Optional[str]],
                           runtime_binding: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Allowlisted commitment for one internally consistent, completed local MMLU-Pro study.

    Passing ``runtime_binding`` (from ``infergrade.study_runtime.runtime_binding``) selects v2, which also
    binds the runtime state: a bound native receipt or an explicit container ``not_bound``."""
    if not _sha(artifact_sha256):
        raise StudyCommitmentError("invalid_artifact_sha256")
    if not callable(prediction_letter):
        raise StudyCommitmentError("scorer_function_missing")
    if not isinstance(summary, Mapping) or summary.get("benchmark_id") != SUPPORTED_BENCHMARK_ID:
        raise StudyCommitmentError("unsupported_benchmark")
    if summary.get("status") != "completed":
        raise StudyCommitmentError("study_not_completed")
    cases_by_task = _cases(cases)
    scorer = _scorer(summary)
    rows = _rows(predictions, cases_by_task)
    protocol = _protocol(summary, list(cases), rows, selection_check)
    expected = _recomputed_results(rows, cases_by_task, prediction_letter)
    _check_outcomes(summary, expected)
    invocations = _invocations(rows, summary.get("task_performance"))
    metrics = expected["metrics"]
    commitment = {
        "commitment_version": COMMITMENT_VERSION,
        "benchmark_id": SUPPORTED_BENCHMARK_ID,
        "artifact_sha256": artifact_sha256,
        "protocol": protocol,
        "scorer": scorer,
        "evidence": {"predictions_sha256": _digest(rows), "case_results_sha256": _digest(expected["case_results"])},
        "invocations": {"set_sha256": invocations["set_sha256"], "membership_sha256": invocations["membership_sha256"]},
        "counts": {"total": metrics["total_count"], "correct": metrics["correct_count"],
                   "invalid": metrics["invalid_count"], "invocations": invocations["count"]},
        "claim_boundary": CLAIM_BOUNDARY,
    }
    if runtime_binding is not None:
        from infergrade.study_runtime import validated_binding  # deferred: study_runtime imports this module

        try:
            validated_binding(runtime_binding)
        except ValueError:
            raise StudyCommitmentError("runtime_binding_invalid")
        commitment["commitment_version"] = COMMITMENT_VERSION_V2
        commitment["runtime"] = {"state": runtime_binding["state"], "binding_sha256": _digest(dict(runtime_binding))}
    commitment["study_commitment_sha256"] = _digest(commitment)
    return commitment


def verify_study_commitment(commitment: Mapping[str, Any], artifact_sha256: str, summary: Mapping[str, Any],
                            predictions: List[Mapping[str, Any]], cases: List[Mapping[str, Any]],
                            selection_check: Mapping[str, Any],
                            prediction_letter: Callable[[str], Optional[str]],
                            runtime_binding: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Recompute from supplied evidence; return the commitment or raise with the first differing part."""
    version = commitment.get("commitment_version") if isinstance(commitment, Mapping) else None
    if version not in (COMMITMENT_VERSION, COMMITMENT_VERSION_V2):
        raise StudyCommitmentError("commitment_malformed")
    if (version == COMMITMENT_VERSION_V2) != (runtime_binding is not None):
        raise StudyCommitmentError("commitment_version_mismatch")  # no implicit upgrade or downgrade
    if set(commitment) != (_COMMITMENT_KEYS_V2 if version == COMMITMENT_VERSION_V2 else _COMMITMENT_KEYS):
        raise StudyCommitmentError("commitment_malformed")
    body = {k: v for k, v in commitment.items() if k != "study_commitment_sha256"}
    if not _sha(commitment["study_commitment_sha256"]) or _digest(body) != commitment["study_commitment_sha256"]:
        raise StudyCommitmentError("commitment_digest_mismatch")
    recomputed = build_study_commitment(artifact_sha256, summary, predictions, cases, selection_check, prediction_letter,
                                        runtime_binding)
    for key, reason in (("runtime", "runtime_mismatch"), ("artifact_sha256", "artifact_mismatch"), ("protocol", "protocol_mismatch"),
                        ("scorer", "scorer_mismatch"), ("evidence", "prediction_evidence_mismatch"),
                        ("invocations", "invocation_membership_mismatch"), ("counts", "counts_mismatch")):
        if not _strict_equal(commitment.get(key), recomputed.get(key)):
            raise StudyCommitmentError(reason)
    if commitment != recomputed:
        raise StudyCommitmentError("commitment_malformed", "fields outside the bound parts differ")
    return recomputed
