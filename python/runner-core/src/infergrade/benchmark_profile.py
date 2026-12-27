"""Experimental, read-only established-benchmark profile for one saved result JSON.

Usage::

    python -m infergrade.benchmark_profile RESULT_JSON [--format text|json]

The profile separates per-benchmark observations for a small allowlist of
established benchmarks (IFEval, MMLU-Pro reference, EvalPlus HumanEval+ and
MBPP+) from the historical local composite score. It only restates fields that
the saved result already records, checks them against each other, and refuses
(``unavailable``) whenever they are missing, incomplete or contradictory.

It never writes files, opens artifact paths named inside the result, re-scores,
runs models, uses the network, or produces a new aggregate, rank or winner.
Emitted text contains no prompts, responses, case ids, answers, hashes, paths,
model or file names. Every emitted string is fixed text or a value allowlisted
against Runner constants and the Runner's own capability catalog; any other
input string is shown only as ``unrecognized``.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from infergrade.answer_constraints import MMLU as _MMLU_ANSWER_CONSTRAINT
from infergrade.benchmark_catalog import (
    check_index,
    evidence_lane_index,
    load_capability_catalog,
    surface_score_policy_index,
)
from infergrade.capabilities import CAPABILITY_REGISTRY_VERSION
from infergrade.protocol_identity import validate_capability_protocol_identity
from infergrade.statistical_bounds import wilson_score_interval


PROFILE_VERSION = "established_benchmark_profile_experimental_v1"
COMPARABILITY = "local_only_not_lab_equivalent"
# Matches the Runner's count-versus-primary-value tolerance for binomial metrics.
_VALUE_TOLERANCE = 0.000001
_MAX_INPUT_BYTES = 64 * 1024 * 1024
# Input bounds. Saved results hold small counts, byte sizes and timestamps; anything
# outside a signed 64-bit integer, a non-finite number or deeper nesting is refused.
_INT_LIMIT = 2 ** 63
_MAX_INT_DIGITS = 19
_MAX_JSON_DEPTH = 64
_TIERS = ("canary", "standard", "gold")
_USE_CASES = ("reasoning", "general_assistant", "agentic_coding")
_NON_COMPLETED_STATUSES = ("failed", "partial", "degraded", "not_comparable", "skipped")
_DEMO_SOURCE_ORIGIN = "infergrade_demo_fixture"
# Display allowlists from Runner constants. Values come from runner.py (result
# spec_version), capability_scoring.py (score roles) and capabilities.py
# (capability_state and capability_status); the registry version is imported.
_KNOWN_SPEC_VERSIONS = frozenset(("0.1-draft",))
_KNOWN_REGISTRY_VERSIONS = frozenset((CAPABILITY_REGISTRY_VERSION,))
_KNOWN_SCORE_ROLES = frozenset(("headline_component", "diagnostic_only"))
_KNOWN_CAPABILITY_STATES = frozenset(
    ("scored", "partial", "failed", "skipped", "not_comparable", "not_yet_benchmarked")
)
_KNOWN_CAPABILITY_STATUSES = frozenset(
    ("completed", "partial", "failed", "skipped", "not_comparable", "simulated")
)

_COMMON_CAVEAT = (
    "Local run with this setup's runtime, quantization, chat template and generation policy; "
    "not lab-equivalent and not automatically comparable to published scores or other results."
)
_SELECTED_COUNT_CAVEAT = (
    "The count shown is the selected local sample recorded in this result; "
    "it is not a full-dataset claim."
)

SUPPORTED_CHECKS: Tuple[Dict[str, Any], ...] = (
    {
        "check_id": "ifeval",
        "name": "IFEval",
        "established_family": "IFEval",
        "scope": "local_run_pinned_upstream_scorer",
        "metric": "prompt_strict_accuracy",
        "success_field": "prompt_strict_correct_count",
        "total_field": "total_count",
        "observation_unit": "prompt",
        # None is the container scorer, which records no policy id.
        "scoring_policies": {None: "container", "ifeval_native_packaged_v1": "native_evaluator"},
        "shape_gate_policy": "visible_response_output_shape_gate_v1",
        "caveats": (
            "Score is prompt-level strict accuracy only; loose and instruction-level metrics are not "
            "substitutes and are not shown.",
        ),
    },
    {
        "check_id": "mmlu_pro_reference_v1",
        "name": "MMLU-Pro reference",
        "established_family": "MMLU-Pro",
        "scope": "local_adapted_reference",
        "metric": "accuracy",
        "success_field": "correct_count",
        "total_field": "total_count",
        "observation_unit": "task",
        "scoring_policies": {"exact_multiple_choice_letter_accuracy_v4": "container"},
        "shape_gate_policy": "multiple_choice_output_shape_gate_v2",
        # Per-row boolean the MMLU-Pro scorer writes; its True count must equal correct_count.
        "case_correct_field": "correct",
        "answer_constraints": (_MMLU_ANSWER_CONSTRAINT[0],),
        "caveats": (
            "Adapted local reference: direct option-letter answer within a short answer budget, "
            "scored by exact letter match; not the published MMLU-Pro chain-of-thought protocol.",
        ),
    },
    {
        "check_id": "evalplus_humaneval",
        "name": "EvalPlus HumanEval+",
        "established_family": "HumanEval+ (EvalPlus)",
        "scope": "local_run_pinned_upstream_scorer",
        "metric": "pass_at_1_plus",
        "success_field": "passed_count",
        "total_field": "total_count",
        "observation_unit": "task",
        "dataset": "humaneval",
        "scoring_policies": {"evalplus_pass_at_1_plus_conjunction_v3": "container"},
        "shape_gate_policy": None,
        "caveats": (
            "pass@1 counts a task only when both base and plus tests pass on one recorded completion; "
            "completions were locally normalized before execution.",
        ),
    },
    {
        "check_id": "evalplus_mbpp",
        "name": "EvalPlus MBPP+",
        "established_family": "MBPP+ (EvalPlus)",
        "scope": "local_run_pinned_upstream_scorer",
        "metric": "pass_at_1_plus",
        "success_field": "passed_count",
        "total_field": "total_count",
        "observation_unit": "task",
        "dataset": "mbpp",
        "scoring_policies": {"evalplus_pass_at_1_plus_conjunction_v3": "container"},
        "shape_gate_policy": None,
        "caveats": (
            "pass@1 counts a task only when both base and plus tests pass on one recorded completion; "
            "completions were locally normalized before execution.",
        ),
    },
)
SUPPORTED_CHECK_IDS = tuple(spec["check_id"] for spec in SUPPORTED_CHECKS)

LIMITATIONS = (
    "Experimental and offline: reads one saved result JSON and the Runner's own capability catalog; "
    "it does not re-score, re-run, download, or open artifact files named in the result.",
    "Profiles only IFEval, MMLU-Pro reference, EvalPlus HumanEval+ and EvalPlus MBPP+; other "
    "checks are listed by id and not profiled.",
    "Every observation is a local run and not lab-equivalent; no comparison across results, "
    "models or published leaderboards is implied.",
    "No aggregate, rank or winner is produced. The historical local composite is copied unchanged "
    "and is not an established benchmark score; diagnostic components are never promoted to a headline.",
    "Fails closed: a missing, incomplete or contradictory field makes a check unavailable instead "
    "of estimated.",
    "Saved results record the selected item count, not the upstream dataset size, so full-dataset "
    "coverage is never claimed.",
    "Emitted strings are fixed text or values allowlisted against Runner constants and its capability "
    "catalog; any other value, including older registry versions or score labels, is shown as unrecognized.",
)


class ProfileInputError(ValueError):
    """The input is not a readable saved result record."""


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        # Bounded so float() never overflows, even when build_profile gets a dict directly.
        return -_INT_LIMIT <= value < _INT_LIMIT
    return isinstance(value, float) and math.isfinite(value)


def _is_count(value: Any) -> bool:
    return type(value) is int and 0 <= value < _INT_LIMIT


def _same_value(left: float, right: float) -> bool:
    return abs(round(float(left), 6) - round(float(right), 6)) <= _VALUE_TOLERANCE


def _allowed(value: Any, known: FrozenSet[str], missing: str = "not_recorded") -> str:
    """Return ``value`` only when it is a trusted known string; never echo anything else."""

    if value is None:
        return missing
    if isinstance(value, str) and value in known:
        return value
    return "unrecognized"


@functools.lru_cache(maxsize=1)
def _display_allowlists() -> Dict[str, Any]:
    """Display values taken from the Runner's own capability catalog, read once.

    The catalog only limits which strings may be shown; it never changes a state.
    If it cannot be read, only the fixed constants above remain trusted.
    """

    try:
        catalog = load_capability_catalog()
        checks = check_index(catalog)
        lanes = evidence_lane_index(catalog)
        policies = list(surface_score_policy_index(catalog).values())
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        checks, lanes, policies = {}, {}, []

    def strings(values: Any) -> FrozenSet[str]:
        return frozenset(value for value in values if isinstance(value, str) and value)

    constraints = {}
    for spec in SUPPORTED_CHECKS:
        catalog_value = _dict(checks.get(spec["check_id"])).get("generation_constraint_id")
        constraints[spec["check_id"]] = strings((catalog_value,) + tuple(spec.get("answer_constraints", ())))
    return {
        "check_ids": strings(checks) | frozenset(SUPPORTED_CHECK_IDS),
        "lanes": strings(lanes),
        "constraints": constraints,
        "score_labels": strings(policy.get("display_name") for policy in policies),
        "score_versions": strings(policy.get("score_version") for policy in policies),
        "score_methods": strings(policy.get("score_method") for policy in policies),
    }


def _dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _entry_for(rows: Any, key: str, check_id: str) -> Optional[Dict[str, Any]]:
    matches = [row for row in _list(rows) if isinstance(row, dict) and row.get(key) == check_id]
    return matches[0] if len(matches) == 1 else None


def _source_context(document: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], Dict[str, List[str]]]:
    """Summarize run-level facts and the reasons that block every check."""

    execution = _dict(document.get("execution"))
    provenance = _dict(document.get("provenance"))
    capability = _dict(document.get("capability"))
    global_reasons: List[str] = []
    if provenance.get("source_bundle_origin") == _DEMO_SOURCE_ORIGIN:
        evidence_state = "demo_fixture"
        global_reasons.append("demo_fixture")
    elif execution.get("simulated") is not False:
        # Same convention as the private report: only an explicit False is a real run.
        evidence_state = "simulated_or_unrecorded"
        global_reasons.append("not_real_local_run")
    else:
        evidence_state = "real_local_run"

    tier_value = capability.get("benchmark_tier")
    if tier_value is None:
        tier = "not_recorded"
    elif tier_value in _TIERS:
        tier = tier_value
    else:
        tier = "unrecognized"
    if tier not in _TIERS:
        global_reasons.append("tier_not_recorded")

    run_count = capability.get("capability_run_count")
    if run_count is not None and run_count != 1:
        global_reasons.append("capability_run_count_unsupported")

    per_check_identity: Dict[str, List[str]] = {}
    identity_state = "not_applicable"
    if isinstance(capability.get("benchmark_results"), dict) and any(
        check_id in capability["benchmark_results"] for check_id in SUPPORTED_CHECK_IDS
    ):
        try:
            report = validate_capability_protocol_identity(capability, require_complete_coverage=False)
        except (AttributeError, KeyError, TypeError, ValueError):
            report = {"status": "fail", "scored_benchmark_ids": [], "errors": ["aggregate: malformed"]}
        identity_state = "pass" if report.get("status") == "pass" else "fail"
        scored_ids = set(report.get("scored_benchmark_ids") or [])
        for error in report.get("errors") or []:
            head = str(error).split(":", 1)[0]
            if head in scored_ids:
                per_check_identity.setdefault(head, []).append("protocol_identity_invalid")
            elif "aggregate_protocol_identity_invalid" not in global_reasons:
                global_reasons.append("aggregate_protocol_identity_invalid")

    source = {
        "spec_version": _allowed(document.get("spec_version"), _KNOWN_SPEC_VERSIONS),
        "evidence_state": evidence_state,
        "use_case": _allowed(capability.get("use_case"), frozenset(_USE_CASES)),
        "benchmark_tier": tier,
        "benchmark_registry_version": _allowed(capability.get("benchmark_registry_version"), _KNOWN_REGISTRY_VERSIONS),
        "protocol_identity_validation": identity_state,
    }
    return source, global_reasons, per_check_identity


def _empty_observation(spec: Dict[str, Any], tier: str) -> Dict[str, Any]:
    return {
        "check_id": spec["check_id"],
        "name": spec["name"],
        "established_family": spec["established_family"],
        "scope": spec["scope"],
        "tier": tier,
        "evidence_lane": "not_recorded",
        "state": "not_in_result",
        "reason_codes": [],
        "observed_score": None,
        "counts": None,
        "uncertainty": None,
        "protocol": None,
        "comparability": COMPARABILITY,
        "caveats": [_COMMON_CAVEAT] + list(spec["caveats"]),
    }


def _check_primary(spec, result, reasons) -> Optional[float]:
    primary = result.get("primary_metric")
    if not isinstance(primary, dict) or "value" not in primary:
        reasons.append("primary_metric_missing")
        return None
    if primary.get("name") != spec["metric"]:
        reasons.append("primary_metric_name_mismatch")
    value = primary.get("value")
    if value is None:
        reasons.append("primary_metric_missing")
        return None
    if not _is_number(value) or not 0.0 <= float(value) <= 1.0:
        reasons.append("primary_metric_out_of_range")
        return None
    return float(value)


def _check_counts(spec, result, value, reasons) -> Dict[str, Any]:
    metrics = _dict(result.get("metrics"))
    success = metrics.get(spec["success_field"])
    total = metrics.get(spec["total_field"])
    total_cases = result.get("total_cases")
    completed_cases = result.get("completed_cases")
    counts: Dict[str, Any] = {
        "success_count": None,
        "observation_count": None,
        "observation_unit": spec["observation_unit"],
        "total_cases": total_cases if _is_count(total_cases) else None,
        "completed_cases": completed_cases if _is_count(completed_cases) else None,
        "generation_failure_count": None,
        "model_output_failure_count": None,
    }
    for field in ("generation_failure_count", "model_output_failure_count"):
        if _is_count(result.get(field)):
            counts[field] = result[field]
    if not _is_count(success) or not _is_count(total):
        reasons.append("counts_missing")
        return counts
    if total <= 0 or success > total:
        reasons.append("counts_out_of_range")
        return counts
    counts["success_count"] = success
    counts["observation_count"] = total
    if value is not None and not _same_value(success / float(total), value):
        reasons.append("count_value_mismatch")
    duplicate = metrics.get(spec["metric"])
    if duplicate is not None and value is not None and (not _is_number(duplicate) or not _same_value(duplicate, value)):
        reasons.append("duplicate_metric_mismatch")
    if counts["total_cases"] is None or counts["completed_cases"] is None:
        reasons.append("case_counts_missing")
    else:
        # Every selected case must be in the denominator; dropped cases are not scored-as-wrong.
        if total != total_cases:
            reasons.append("denominator_mismatch")
        if completed_cases > total_cases:
            reasons.append("case_counts_out_of_range")
    if counts["generation_failure_count"] is None or counts["model_output_failure_count"] is None:
        reasons.append("generation_failure_accounting_missing")
    elif counts["total_cases"] is not None and counts["completed_cases"] is not None and (
        counts["total_cases"] - counts["completed_cases"] != counts["generation_failure_count"]
        or counts["model_output_failure_count"] > counts["generation_failure_count"]
    ):
        reasons.append("generation_failure_accounting_mismatch")
    return counts


def _check_case_results(spec, result, counts, reasons) -> None:
    """When per-case rows are saved, they must agree with the saved counts.

    Rows are only counted, never re-graded: expected and predicted answers are not
    read, so a malformed answer the scorer marked wrong stays a legitimate row.
    """

    rows = result.get("case_results")
    if rows is None:
        # Absent or null: no rows were saved, matching the Runner's ``or []`` reading.
        return
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        reasons.append("case_results_malformed")
        return
    total = counts.get("observation_count")
    if total is not None and len(rows) != total:
        reasons.append("case_results_count_mismatch")
    # Same row key the Runner uses when it joins scorer rows to predictions.
    row_ids = [row.get("task_id") or row.get("case_id") for row in rows]
    if not all(isinstance(row_id, str) and row_id for row_id in row_ids) or len(set(row_ids)) != len(row_ids):
        reasons.append("case_results_id_invalid")
    field = spec.get("case_correct_field")
    if field:
        flags = [row.get(field) for row in rows]
        success = counts.get("success_count")
        if any(type(flag) is not bool for flag in flags) or (success is not None and sum(flags) != success):
            reasons.append("case_results_correctness_mismatch")


def _check_generation_failures(result, reasons) -> None:
    severity = result.get("unscored_generation_failure_severity")
    unscored = result.get("unscored_generation_failure_count")
    if severity is None or not _is_count(unscored):
        reasons.append("generation_failure_accounting_missing")
        return
    failed = result.get("generation_failure_count")
    scored_wrong = result.get("model_output_failure_count")
    if _is_count(failed) and _is_count(scored_wrong) and failed - scored_wrong != unscored:
        reasons.append("generation_failure_accounting_mismatch")
    if severity != "none" or unscored != 0:
        reasons.append("unscored_generation_failures")


def _check_shape_gate(spec, result, counts, reasons) -> str:
    gate = result.get("output_shape_gate")
    policy = spec["shape_gate_policy"]
    if policy is None:
        if gate is None:
            return "not_applicable"
        if not isinstance(gate, dict) or gate.get("status") != "passed":
            reasons.append("output_shape_gate_not_passed")
            return "not_passed"
        return "passed"
    if not isinstance(gate, dict):
        reasons.append("output_shape_gate_missing")
        return "missing"
    if gate.get("policy_id") != policy:
        reasons.append("output_shape_gate_mismatch")
        return "unrecognized"
    if gate.get("status") != "passed":
        reasons.append("output_shape_gate_not_passed")
        return "not_passed"
    evaluated = gate.get("evaluated_count")
    expected = counts.get("observation_count")
    if not _is_count(evaluated) or (expected is not None and evaluated != expected):
        reasons.append("output_shape_gate_mismatch")
    return "passed"


def _check_scorer(spec, result, reasons) -> str:
    policy = result.get("scoring_policy")
    policies = spec["scoring_policies"]
    if not (policy is None or isinstance(policy, str)) or policy not in policies:
        reasons.append("scoring_policy_unsupported")
        return "unsupported"
    path = policies[policy]
    if path == "container" and not isinstance(result.get("container_runtime"), dict):
        reasons.append("scorer_identity_missing")
    if path == "native_evaluator" and not (
        isinstance(result.get("native_evaluator"), dict) and result["native_evaluator"]
    ):
        reasons.append("scorer_identity_missing")
    return path


def _scoring_policy_label(spec: Dict[str, Any], policy: Any) -> str:
    if (policy is None or isinstance(policy, str)) and policy in spec["scoring_policies"]:
        return policy if policy is not None else "none_recorded"
    return "not_recorded" if policy is None else "unrecognized"


def _check_evalplus(spec, result, counts, value, reasons) -> None:
    metrics = _dict(result.get("metrics"))
    if result.get("dataset") != spec["dataset"]:
        reasons.append("evalplus_dataset_mismatch")
    revision = result.get("evalplus_revision")
    if not isinstance(revision, str) or not revision.strip():
        reasons.append("evalplus_revision_missing")
    base = metrics.get("pass_at_1_base")
    if not _is_number(base) or (value is not None and float(base) + _VALUE_TOLERANCE < value):
        # A task that passes plus under the conjunction policy also passes base.
        reasons.append("evalplus_base_plus_contradiction")
    failed = metrics.get("failed_count")
    total = counts.get("observation_count")
    success = counts.get("success_count")
    if failed is not None and (not _is_count(failed) or total is None or success is None or failed + success != total):
        reasons.append("evalplus_failed_count_mismatch")
    case_count = result.get("case_count")
    if case_count is not None and case_count != total:
        reasons.append("denominator_mismatch")
    sample_policy = result.get("sample_policy")
    if sample_policy is not None and sample_policy != "%s_sha256_rank_%s_from_evalplus_revision_v1" % (spec["dataset"], total):
        reasons.append("selection_policy_mismatch")
    normalization = result.get("completion_normalization")
    if not isinstance(normalization, dict):
        reasons.append("completion_normalization_missing")
    elif (
        normalization.get("policy") != "evalplus_code_completion_v1"
        or normalization.get("total_count") != counts.get("total_cases")
        or not _is_count(normalization.get("failed_count"))
    ):
        reasons.append("completion_normalization_mismatch")


def _check_uncertainty(spec, result, counts, value, reasons) -> Optional[Dict[str, Any]]:
    interval = result.get("primary_metric_uncertainty")
    if interval is None:
        return None
    lower = interval.get("lower_bound") if isinstance(interval, dict) else None
    upper = interval.get("upper_bound") if isinstance(interval, dict) else None
    level = interval.get("confidence_level") if isinstance(interval, dict) else None
    consistent = (
        isinstance(interval, dict)
        and interval.get("method") == "wilson_score_interval"
        and interval.get("observation_unit") == spec["observation_unit"]
        and interval.get("success_count") == counts.get("success_count")
        and interval.get("observation_count") == counts.get("observation_count")
        and _is_number(lower)
        and _is_number(upper)
        and level == 0.95
        and counts.get("success_count") is not None
        and counts.get("observation_count") is not None
        and value is not None
        and 0.0 <= lower <= value + _VALUE_TOLERANCE
        and value - _VALUE_TOLERANCE <= upper <= 1.0
    )
    if consistent:
        expected = wilson_score_interval(counts["success_count"], counts["observation_count"], level)
        consistent = expected is not None and (lower, upper) == tuple(round(bound, 6) for bound in expected)
    if not consistent:
        reasons.append("uncertainty_contradicts_counts")
        return None
    return {
        "method": "wilson_score_interval",
        "confidence_level": level,
        "lower_bound": lower,
        "upper_bound": upper,
    }


def _check_saved_metadata(spec, capability, value, completed, reasons, allowlists) -> Dict[str, Any]:
    check_id = spec["check_id"]
    registry_entry = _entry_for(capability.get("benchmark_registry"), "benchmark_id", check_id)
    registry_budget = None
    if registry_entry is None:
        reasons.append("registry_entry_missing")
    else:
        if registry_entry.get("primary_metric_name") != spec["metric"]:
            reasons.append("registry_metric_mismatch")
        if type(registry_entry.get("generation_max_tokens")) is int and registry_entry["generation_max_tokens"] > 0:
            registry_budget = registry_entry["generation_max_tokens"]
    selection = _dict(capability.get("benchmark_selection"))
    check_entry = _entry_for(selection.get("benchmark_checks"), "check_id", check_id)
    lane = "not_recorded"
    constraint = None
    if check_entry is not None:
        if check_entry.get("primary_score_metric") not in (None, spec["metric"]):
            reasons.append("selection_metric_mismatch")
        lane = _allowed(check_entry.get("evidence_lane_id"), allowlists["lanes"])
        constraint = check_entry.get("generation_constraint_id")
        if constraint is not None:
            constraint = _allowed(constraint, allowlists["constraints"][check_id])
    component_scores = capability.get("capability_component_scores")
    if isinstance(component_scores, dict) and check_id in component_scores:
        saved = component_scores[check_id]
        if not _is_number(saved) or value is None or not _same_value(saved, value):
            reasons.append("component_score_mismatch")
    coverage = capability.get("benchmark_coverage")
    scored_ids = coverage.get("scored_benchmark_ids") if isinstance(coverage, dict) else None
    if completed and (not isinstance(scored_ids, list) or check_id not in scored_ids):
        reasons.append("coverage_not_scored")
    return {"registry_budget": registry_budget, "lane": lane, "constraint": constraint}


def _observed_budget(result: Dict[str, Any]) -> Optional[int]:
    performance = _dict(result.get("task_performance"))
    low = performance.get("output_token_budget_min")
    high = performance.get("output_token_budget_max")
    if type(low) is int and low == high and low > 0:
        return low
    return None


def _profile_check(
    spec: Dict[str, Any],
    capability: Dict[str, Any],
    tier: str,
    global_reasons: Sequence[str],
    identity_reasons: Sequence[str],
    allowlists: Dict[str, Any],
) -> Dict[str, Any]:
    observation = _empty_observation(spec, tier)
    results = capability.get("benchmark_results")
    if not isinstance(results, dict) or spec["check_id"] not in results:
        observation["reason_codes"] = ["not_in_result"]
        return observation
    result = results[spec["check_id"]]
    reasons: List[str] = list(global_reasons) + list(identity_reasons)
    if not isinstance(result, dict):
        observation["state"] = "unavailable"
        observation["reason_codes"] = sorted(set(reasons + ["benchmark_result_malformed"]))
        return observation
    if result.get("benchmark_id") != spec["check_id"]:
        reasons.append("benchmark_id_mismatch")
    status = result.get("status")
    if status != "completed":
        reasons.append("status_" + status if status in _NON_COMPLETED_STATUSES else "status_not_completed")
    if status == "completed" and not isinstance(result.get("protocol_identity"), dict):
        reasons.append("protocol_identity_invalid")

    value = _check_primary(spec, result, reasons)
    _check_generation_failures(result, reasons)
    counts = _check_counts(spec, result, value, reasons)
    _check_case_results(spec, result, counts, reasons)
    gate_state = _check_shape_gate(spec, result, counts, reasons)
    scorer_path = _check_scorer(spec, result, reasons)
    if "dataset" in spec:
        _check_evalplus(spec, result, counts, value, reasons)
    uncertainty = _check_uncertainty(spec, result, counts, value, reasons)
    metadata = _check_saved_metadata(spec, capability, value, status == "completed", reasons, allowlists)

    reason_codes = sorted(set(reasons))
    observed = not reason_codes and value is not None
    if not observed:
        counts["success_count"] = None
        uncertainty = None
    observation.update(
        {
            "evidence_lane": metadata["lane"],
            "state": "observed" if observed else "unavailable",
            "reason_codes": reason_codes,
            "observed_score": {"metric": spec["metric"], "value": value, "unit": "fraction_0_to_1"}
            if observed
            else None,
            "counts": counts,
            "uncertainty": uncertainty,
            "protocol": {
                "scoring_policy": _scoring_policy_label(spec, result.get("scoring_policy")),
                "scorer_path": scorer_path,
                "answer_token_budget_registry": metadata["registry_budget"],
                "answer_token_budget_observed": _observed_budget(result),
                "generation_constraint": metadata["constraint"] or "none_recorded",
                "selection": "selected_count_only",
                "output_shape_gate": gate_state,
                "protocol_identity": "verified"
                if isinstance(result.get("protocol_identity"), dict)
                and not identity_reasons
                and "aggregate_protocol_identity_invalid" not in global_reasons
                and status == "completed"
                else "not_verified",
            },
        }
    )
    caveats = observation["caveats"]
    caveats.append(_SELECTED_COUNT_CAVEAT)
    if metadata["constraint"]:
        caveats.append("A runtime answer constraint was recorded for this check.")
    model_output_failures = counts.get("model_output_failure_count")
    if observed and model_output_failures:
        caveats.append(
            "%d response%s could not be normalized and %s scored as wrong."
            % (model_output_failures, "" if model_output_failures == 1 else "s", "was" if model_output_failures == 1 else "were")
        )
    if observed and uncertainty is None:
        caveats.append("No uncertainty interval was recorded for this check.")
    return observation


def _historical_composite(capability: Dict[str, Any], allowlists: Dict[str, Any]) -> Dict[str, Any]:
    details = _dict(capability.get("capability_score_details"))
    score = capability.get("capability_score")
    components = []
    for component in _list(details.get("components")):
        if not isinstance(component, dict):
            continue
        weight = component.get("weight")
        components.append(
            {
                "check_id": _allowed(component.get("benchmark_id"), allowlists["check_ids"], "unrecognized"),
                "role": _allowed(component.get("score_role"), _KNOWN_SCORE_ROLES),
                "weight": weight if _is_number(weight) else None,
            }
        )
    return {
        "present": _is_number(score),
        "label": _allowed(details.get("score_label"), allowlists["score_labels"]),
        "score": score if _is_number(score) else None,
        "score_method": _allowed(capability.get("capability_score_method"), allowlists["score_methods"]),
        "score_version": _allowed(details.get("score_version"), allowlists["score_versions"]),
        "capability_state": _allowed(capability.get("capability_state"), _KNOWN_CAPABILITY_STATES),
        "capability_status": _allowed(capability.get("capability_status"), _KNOWN_CAPABILITY_STATUSES),
        "components": components,
        "diagnostic_component_count": len(_list(details.get("diagnostic_components"))),
        "relationship": (
            "Copied unchanged from the saved result. It is a historical local composite, not an "
            "established benchmark score; the observations above are neither derived from it nor folded into it."
        ),
    }


def build_profile(document: Dict[str, Any]) -> Dict[str, Any]:
    """Return the profile for one parsed result record without modifying it."""

    if not isinstance(document, dict) or "spec_version" not in document or not (
        "capability" in document or "execution" in document
    ):
        raise ProfileInputError("input is not a result record")
    capability = document.get("capability")
    allowlists = _display_allowlists()
    source, global_reasons, identity_reasons = _source_context(document)
    if not isinstance(capability, dict):
        observations = []
        for spec in SUPPORTED_CHECKS:
            observation = _empty_observation(spec, source["benchmark_tier"])
            observation["reason_codes"] = ["capability_not_recorded"]
            observations.append(observation)
        composite = {"present": False, "relationship": "No capability section was recorded."}
        not_profiled: List[str] = []
    else:
        observations = [
            _profile_check(
                spec,
                capability,
                source["benchmark_tier"],
                global_reasons,
                identity_reasons.get(spec["check_id"], []),
                allowlists,
            )
            for spec in SUPPORTED_CHECKS
        ]
        composite = _historical_composite(capability, allowlists)
        results = capability.get("benchmark_results")
        not_profiled = sorted(
            {
                _allowed(key, allowlists["check_ids"], "unrecognized")
                for key in (results if isinstance(results, dict) else {})
                if key not in SUPPORTED_CHECK_IDS
            }
        )
    return {
        "profile_version": PROFILE_VERSION,
        "experimental": True,
        "source": source,
        "established_benchmark_observations": observations,
        "historical_local_composite": composite,
        "not_profiled_check_ids": not_profiled,
        "limitations": list(LIMITATIONS),
    }


def _unique_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    document: Dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise ProfileInputError("input has duplicate JSON keys")
        document[key] = value
    return document


def _bounded_int(text: str) -> int:
    # Length first, so a huge literal is refused before any conversion work.
    if len(text.lstrip("-")) > _MAX_INT_DIGITS:
        raise ProfileInputError("input contains an out-of-range number")
    value = int(text)
    if not -_INT_LIMIT <= value < _INT_LIMIT:
        raise ProfileInputError("input contains an out-of-range number")
    return value


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ProfileInputError("input contains an out-of-range number")
    return value


def _reject_constant(_text: str) -> Any:
    raise ProfileInputError("input contains a non-finite number")


def _within_depth(document: Any) -> bool:
    stack = [(document, 1)]
    while stack:
        value, depth = stack.pop()
        if isinstance(value, (dict, list)):
            if depth > _MAX_JSON_DEPTH:
                return False
            children = value.values() if isinstance(value, dict) else value
            stack.extend((child, depth + 1) for child in children)
    return True


def load_result(path: str) -> Dict[str, Any]:
    """Parse one saved result strictly. Errors are fixed text and never echo the input."""

    try:
        with open(path, "rb") as handle:
            raw = handle.read(_MAX_INPUT_BYTES + 1)
    except OSError as exc:
        raise ProfileInputError("input could not be read") from exc
    if len(raw) > _MAX_INPUT_BYTES:
        raise ProfileInputError("input is too large")
    try:
        document = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_int=_bounded_int,
            parse_float=_finite_float,
            parse_constant=_reject_constant,
        )
    except ProfileInputError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ProfileInputError("input is not valid JSON") from exc
    if not isinstance(document, dict):
        raise ProfileInputError("input is not a JSON object")
    if not _within_depth(document):
        raise ProfileInputError("input nesting is too deep")
    return document


def _fraction(value: Any) -> str:
    return ("%.6f" % value).rstrip("0").rstrip(".") if _is_number(value) else "-"


def render_text(profile: Dict[str, Any]) -> str:
    source = profile["source"]
    lines = [
        "InferGrade established-benchmark profile (experimental, read-only)",
        "Source: %s; tier %s; protocol identity %s"
        % (source["evidence_state"], source["benchmark_tier"], source["protocol_identity_validation"]),
        "",
        "Established benchmark observations (local runs; not lab-equivalent; not automatically comparable)",
    ]
    for item in profile["established_benchmark_observations"]:
        header = "- %s [%s; tier %s; lane %s]: %s" % (
            item["name"], item["scope"], item["tier"], item["evidence_lane"], item["state"],
        )
        lines.append(header)
        counts = item.get("counts") or {}
        if item["state"] == "observed":
            line = "    %s %s (%s/%s %ss)" % (
                item["observed_score"]["metric"],
                _fraction(item["observed_score"]["value"]),
                counts["success_count"],
                counts["observation_count"],
                counts["observation_unit"],
            )
            if item.get("uncertainty"):
                line += "; %g%% Wilson interval %s-%s" % (
                    100 * item["uncertainty"]["confidence_level"],
                    _fraction(item["uncertainty"]["lower_bound"]),
                    _fraction(item["uncertainty"]["upper_bound"]),
                )
            lines.append(line)
        elif counts:
            lines.append(
                "    no score shown; cases %s completed of %s"
                % (_fraction(counts.get("completed_cases")), _fraction(counts.get("total_cases")))
            )
        if item["reason_codes"]:
            lines.append("    reasons: " + ", ".join(item["reason_codes"]))
        protocol = item.get("protocol")
        if protocol:
            lines.append(
                "    protocol: %s; scorer %s; answer budget %s; constraint %s; shape gate %s; identity %s"
                % (
                    protocol["scoring_policy"],
                    protocol["scorer_path"],
                    protocol["answer_token_budget_observed"] or protocol["answer_token_budget_registry"] or "not_recorded",
                    protocol["generation_constraint"],
                    protocol["output_shape_gate"],
                    protocol["protocol_identity"],
                )
            )
        if item["state"] != "not_in_result":
            for caveat in item["caveats"]:
                lines.append("    caveat: " + caveat)
    composite = profile["historical_local_composite"]
    lines.extend(["", "Historical local composite (copied unchanged; not an established benchmark score)"])
    if composite.get("present"):
        lines.append(
            "    %s %s (%s; %s; state %s)"
            % (
                composite["label"],
                composite["score"],
                composite["score_method"],
                composite["score_version"],
                composite["capability_state"],
            )
        )
        if composite["components"]:
            lines.append(
                "    components: "
                + ", ".join(
                    "%s (%s, weight %s)" % (row["check_id"], row["role"], _fraction(row["weight"]))
                    for row in composite["components"]
                )
            )
        if composite["diagnostic_component_count"]:
            lines.append(
                "    %d diagnostic component(s) recorded; never shown as a headline."
                % composite["diagnostic_component_count"]
            )
    else:
        lines.append("    not present")
    if profile["not_profiled_check_ids"]:
        lines.extend(["", "Not profiled: " + ", ".join(profile["not_profiled_check_ids"])])
    lines.extend(["", "Limitations:"] + ["- " + text for text in profile["limitations"]])
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infergrade.benchmark_profile",
        description="Experimental read-only established-benchmark profile for one saved result JSON.",
    )
    parser.add_argument("result_json", help="Saved result-record JSON file (read only)")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)
    try:
        profile = build_profile(load_result(args.result_json))
    except ProfileInputError as exc:
        sys.stderr.write("benchmark_profile: %s\n" % exc)
        return 2
    if args.format == "json":
        sys.stdout.write(json.dumps(profile, indent=2) + "\n")
    else:
        sys.stdout.write(render_text(profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
