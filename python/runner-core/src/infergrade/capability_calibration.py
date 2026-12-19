"""Corpus-level capability headroom audits.

The audit never remaps or caps a model score. It tests whether a raw benchmark
attainment distribution is broad enough to support a calibrated headline.
"""

import json
import math
import os
import re
from collections import Counter
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Optional

from infergrade.benchmark_catalog import (
    benchmark_evidence_exclusion_reason,
    check_index,
    load_capability_catalog,
    surface_score_policy_index,
)
from infergrade.capability_contract import (
    CAPABILITY_SURFACES,
    capability_run_admission_error_summary,
    validate_current_capability_run_artifact,
)
from infergrade.statistical_bounds import wilson_score_upper_bound
from infergrade.utils import stable_hash


DEFAULT_POLICY = {
    "policy_id": "capability_headroom_gate_v1",
    "minimum_observations": 20,
    "minimum_model_families": 5,
    "minimum_parameter_bands": 3,
    "minimum_distinct_scores": 6,
    "maximum_suite_ceiling_fraction": 0.2,
    "ceiling_fraction_confidence_level": 0.95,
    "maximum_largest_family_fraction": 0.4,
}
TRUSTED_EVIDENCE_GROUP_PROVENANCE = "trusted_corpus_operator_v1"
# Artifacts validated against a closed schema: the loader never adds keys to them.
STRICT_ARTIFACT_KINDS = frozenset({"capability_run"})
# EvalPlus item outcomes differ by scorer policy; v2 keeps its historical score version.
EVALPLUS_BENCHMARK_IDS = frozenset({"evalplus_humaneval", "evalplus_mbpp"})
EVALPLUS_LEGACY_SCORING_POLICY = "evalplus_pass_at_1_normalized_v2"
EVALPLUS_PRIMARY_METRIC = "pass_at_1_plus"
_BUNDLE_SUMMARY_MISSING = "missing"
_BUNDLE_SUMMARY_UNREADABLE = "unreadable"


class LoadedDocument(dict):
    """A loaded JSON object. Its origin is loader-held state, never part of the payload.

    ``source_path`` is the trusted file path. ``bundle_summary`` is None for a
    standalone file, else the parsed sibling ``summary.json`` of a bundle-layout
    capability run, or "missing"/"unreadable".
    """

    __slots__ = ("source_path", "bundle_summary")


def load_json_documents(paths: Iterable[str]) -> List[Dict[str, Any]]:
    documents: List[Dict[str, Any]] = []
    for path in paths:
        expanded = os.path.abspath(os.path.expanduser(path))
        candidates = []
        if os.path.isdir(expanded):
            for root, _, filenames in os.walk(expanded):
                candidates.extend(os.path.join(root, name) for name in filenames if name.endswith(".json"))
        else:
            candidates.append(expanded)
        for candidate in sorted(candidates):
            try:
                with open(candidate, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (OSError, ValueError, TypeError):
                continue
            documents.extend(_document_items(payload, candidate))
    return documents


def _document_items(payload: Any, source: str) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [_loaded(item, source) for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("results", "items"):
        if isinstance(payload.get(key), list):
            return [_loaded(item, source) for item in payload[key] if isinstance(item, dict)]
    return [_loaded(payload, source)]


def _is_strict(document: Dict[str, Any]) -> bool:
    kind = document.get("artifact_kind")
    return isinstance(kind, str) and kind in STRICT_ARTIFACT_KINDS


def _loaded(item: Dict[str, Any], source: str) -> "LoadedDocument":
    strict = _is_strict(item)
    # Legacy generic documents keep the historical ``_source`` key; strict artifacts are
    # left byte-for-byte as written, so a user-supplied ``_source`` still fails the schema.
    document = LoadedDocument(item) if strict else LoadedDocument(item, _source=source)
    document.source_path = source
    document.bundle_summary = _bundle_summary(source) if strict else None
    return document


def _bundle_summary(source: str) -> Any:
    """Sibling summary for any capability run in ``.../artifacts/capability/<benchmark>/``; None otherwise.

    The directory decides, not the file name, so a renamed copy beside the run gets the same checks."""
    parts = os.path.normpath(source).split(os.sep)
    if len(parts) < 4 or parts[-4:-2] != ["artifacts", "capability"]:
        return None
    try:
        with open(os.path.join(os.path.dirname(source), "summary.json"), "r", encoding="utf-8") as handle:
            summary = json.load(handle)
    except FileNotFoundError:
        return _BUNDLE_SUMMARY_MISSING
    except (OSError, ValueError, TypeError):
        return _BUNDLE_SUMMARY_UNREADABLE
    return summary if isinstance(summary, dict) else _BUNDLE_SUMMARY_UNREADABLE


def _document_source(document: Dict[str, Any]) -> str:
    trusted = getattr(document, "source_path", None)
    if isinstance(trusted, str):
        return trusted
    if _is_strict(document):
        return ""  # an in-payload origin is never trusted for a strict artifact
    return str(document.get("_source") or "")


# Explicit noncompleted states the runner writes for a benchmark that did not finish. A valid run
# artifact beside one of these is withheld without a score (historical failure), not rejected.
WITHHELD_SIBLING_STATUSES = ("failed", "partial", "degraded")


def _withheld_sibling_reason(document: Dict[str, Any]) -> Optional[str]:
    """``bundle_summary_<status>`` for a sibling in an explicit noncompleted state naming this benchmark."""
    summary = getattr(document, "bundle_summary", None)
    protocol = document.get("protocol") if isinstance(document.get("protocol"), dict) else {}
    if not isinstance(summary, dict):
        return None
    status = summary.get("status")
    if status == "not_comparable":
        # A quarantine is expected only when both records agree that there is no score.
        artifact = document.get("summary") or {}
        # A record may say not_comparable itself. In older writers generation failure severity takes
        # precedence over the shape gate, so those say partial or failed instead.
        state = artifact.get("state")
        if (state not in (status, _writer_artifact_state(summary, None)) or artifact.get("score") is not None
                or _nested(summary, "primary_metric", "value") is not None
                or (state != status and _nested(summary, "output_shape_gate", "status") != "blocked")):
            return None
    elif status not in WITHHELD_SIBLING_STATUSES:
        return None
    if not protocol.get("task_version") or summary.get("benchmark_id") != protocol["task_version"]:
        return None  # a noncompleted summary for another benchmark is contradictory: stays rejected
    return "bundle_summary_%s" % status


IFEVAL_WRITER_SCORING_POLICY = "ifeval_native_packaged_v1"
IFEVAL_WRITER_SCORING_OUTPUTS = ["strict_results.jsonl", "loose_results.jsonl", "summary.json"]
MISSING_IDENTITY_REASON = "missing_benchmark_identity"


def _writer_artifact_state(summary: Dict[str, Any], score: Any) -> str:
    """Expected writer state for this generation severity and status (capabilities._capability_artifact_state)."""
    severity, status = str(summary.get("generation_failure_severity") or ""), str(summary.get("status") or "")
    if severity == "all_failed":
        return "failed"
    if severity in ("partial", "dominant"):
        return "partial"
    if status == "failed":
        return "failed"
    if status == "not_comparable":
        return "not_comparable"
    if status in ("degraded", "partial"):
        return "partial"
    return "scored" if score is not None else "not_yet_benchmarked"


def _missing_identity_reason(document: Dict[str, Any]) -> Optional[str]:
    """``missing_benchmark_identity`` for the native IFEval writer's own shape beside its own summary.

    That writer (capabilities._write_ifeval_capability_run_artifact) omits ``protocol.task_version``.
    Such a run is withheld and counted, never scored, and its benchmark is not inferred (from a path,
    the sibling or the shape). Only the exact writer shape with a fully consistent sibling qualifies:
    a contradictory sibling ID, policy, score or count, an invalid record, or any other protocol stripped
    of its identity stays rejected. A standalone copy has no sibling and gets no exemption.
    """
    protocol = document.get("protocol") if isinstance(document.get("protocol"), dict) else {}
    summary = getattr(document, "bundle_summary", None)
    artifact_summary = document.get("summary") if isinstance(document.get("summary"), dict) else {}
    tasks = document.get("tasks") if isinstance(document.get("tasks"), list) else []
    if "task_version" in protocol or not isinstance(summary, dict) or not tasks:
        return None
    selection = protocol.get("selection_sha256")
    evaluator = protocol.get("native_evaluator")
    writer_shape = (
        protocol.get("scoring_policy") == IFEVAL_WRITER_SCORING_POLICY
        and protocol.get("scorer_type") == "metric_only"
        and protocol.get("task_family") == "instruction_following"
        and isinstance(selection, str) and protocol.get("fixture_revision") == "ifeval_google_ceea2f13_" + selection
        and isinstance(evaluator, dict) and evaluator
        and str(document.get("capability_run_id") or "").startswith("caprun_ifeval_")
        and _nested(document, "artifacts", "scoring_outputs") == IFEVAL_WRITER_SCORING_OUTPUTS
        and type(protocol.get("case_count")) is int and protocol["case_count"] == len(tasks)
        and artifact_summary.get("strict_raw_total_count") == len(tasks)
        and all(isinstance(task, dict) and task.get("task_family") == "instruction_following"
                and task.get("scoring_policy") in (IFEVAL_WRITER_SCORING_POLICY, None) for task in tasks)
    )
    if not writer_shape:
        return None
    metric = summary.get("primary_metric") if isinstance(summary.get("primary_metric"), dict) else {}
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    value = _number(metric.get("value"))
    state = _writer_artifact_state(summary, value)
    score = artifact_summary.get("score")
    consistent = (
        summary.get("benchmark_id") == "ifeval"
        and summary.get("status") in ("completed", "failed", "partial", "degraded", "not_comparable")
        and metric.get("name") == "prompt_strict_accuracy"
        and (metric.get("value") is None or type(metric.get("value")) in (int, float))
        and summary.get("scoring_policy") == IFEVAL_WRITER_SCORING_POLICY
        and summary.get("native_evaluator") == evaluator
        and artifact_summary.get("state") == state
        and (_number(score) is not None and value is not None and math.isclose(_number(score), round(value, 6), abs_tol=1e-9)
             if state in ("scored", "partial") else score is None)
        and metrics == artifact_summary.get("strict_loose_metrics")
        and metrics.get("prompt_strict_correct_count") == artifact_summary.get("strict_raw_correct_count")
        and metrics.get("total_count") == len(tasks)
        and (summary.get("output_shape_gate") or {}) == artifact_summary.get("output_shape_gate")
    )
    return MISSING_IDENTITY_REASON if consistent else None


PERPLEXITY_BENCHMARK_ID = "perplexity_reference_v1"
SEPARATE_METRIC_PERPLEXITY_REASON = "separate_metric_perplexity"
_PERPLEXITY_STATES = ("scored", "skipped", "not_comparable", "failed")


def _separate_metric_reason(document: Dict[str, Any]) -> Optional[str]:
    """``separate_metric_perplexity`` for a validated quant-fidelity perplexity record, in or out of a bundle.

    Perplexity (lower is better, unbounded) is never an attainment score, including a value of 1.0. Only the
    real writer's identity (capabilities._write_quant_fidelity_capability_run_artifact) qualifies, after schema
    admission: its benchmark, family, scorer, policy, surface, run-id prefix and output layout, one internally
    consistent task, and, when a sibling summary.json exists, the same benchmark id, state and measured value.
    Anything else keeps the existing fail-closed path.
    """
    protocol = document.get("protocol") if isinstance(document.get("protocol"), dict) else {}
    summary = document.get("summary") if isinstance(document.get("summary"), dict) else {}
    tasks = document.get("tasks") if isinstance(document.get("tasks"), list) else []
    if protocol.get("task_version") != PERPLEXITY_BENCHMARK_ID or len(tasks) != 1 or not isinstance(tasks[0], dict):
        return None
    task, state, score = tasks[0], summary.get("state"), summary.get("score")
    measured = state == "scored"
    value_ok = (type(score) in (int, float) and math.isfinite(score) and score > 0) if measured else score is None
    metric = summary.get("primary_metric") if isinstance(summary.get("primary_metric"), dict) else {}
    writer = (
        protocol.get("task_family") == "quant_fidelity" and protocol.get("scorer_type") == "perplexity"
        and protocol.get("scoring_policy") == "quant_fidelity_perplexity_v1" and protocol.get("case_count") == 1
        and str(document.get("capability_run_id") or "").startswith("caprun_perplexity_reference_v1_")
        and _nested(document, "evidence", "surface") == "quant_fidelity"
        and _nested(document, "evidence", "lane") == "reference"
        and _nested(document, "artifacts", "scoring_outputs") == ["summary.json"]
        and _nested(document, "artifacts", "raw_outputs") == ["fidelity_raw.json"]
        and summary.get("score_dimension") == "quant_fidelity_perplexity" and summary.get("lower_is_better") is True
        and state in _PERPLEXITY_STATES and value_ok
        and metric.get("name") == "perplexity" and metric.get("value") == score
        and task.get("task_id") == PERPLEXITY_BENCHMARK_ID and task.get("state") == state and task.get("score") == score
        and task.get("scoring_policy") == ("quant_fidelity_perplexity_v1" if measured else None)
    )
    if not writer:
        return None
    sibling = getattr(document, "bundle_summary", None)
    if sibling is not None:
        sibling_metric = sibling.get("primary_metric") if isinstance(sibling, dict) else None
        if not (isinstance(sibling, dict) and sibling.get("benchmark_id") == PERPLEXITY_BENCHMARK_ID
                and sibling.get("state") == state and isinstance(sibling_metric, dict)
                and sibling_metric == metric and sibling.get("metrics") == summary.get("metrics")
                and (sibling.get("status") == "completed") is measured):
            return None
    return SEPARATE_METRIC_PERPLEXITY_REASON


def _bundle_summary_errors(document: Dict[str, Any]) -> List[str]:
    """Why a bundle-layout run is withheld: its sibling summary is absent, failed or contradictory."""
    summary = getattr(document, "bundle_summary", None)
    if summary is None:
        return []
    if not isinstance(summary, dict):
        return ["bundle summary %s" % summary]
    protocol = document.get("protocol") if isinstance(document.get("protocol"), dict) else {}
    artifact_summary = document.get("summary") if isinstance(document.get("summary"), dict) else {}
    errors = []
    if not protocol.get("task_version"):
        errors.append("bundle artifact benchmark identity missing")
    if summary.get("status") != "completed":
        errors.append("bundle summary status is not completed")
    if summary.get("benchmark_id") not in (None, protocol.get("task_version")):
        errors.append("bundle summary benchmark differs")
    metric = summary.get("primary_metric") if isinstance(summary.get("primary_metric"), dict) else {}
    left, right = _number(metric.get("value")), _number(artifact_summary.get("score"))
    if left is None or right is None or not math.isclose(left, right, rel_tol=0.0, abs_tol=1e-9):
        errors.append("bundle summary score differs")
    if "scoring_policy" in summary and summary.get("scoring_policy") != protocol.get("scoring_policy"):
        errors.append("bundle summary scorer policy differs")
    if protocol.get("task_version") in EVALPLUS_BENCHMARK_IDS:
        errors.extend(_evalplus_bundle_errors(document, summary, protocol))
    return sorted(set(errors), key=errors.index)


def _evalplus_pass_rule(policy: Any, base: Any, plus: Any, passed: Any) -> Optional[str]:
    """None when one item's flags follow the producer rule for ``policy``; else "malformed"/"inconsistent".

    v3 (``evalplus_pass_at_1_plus_conjunction_v3``): boolean flags, passed == base and plus.
    v2 (``evalplus_pass_at_1_normalized_v2``): flags may be null; passed follows plus, else base.
    """
    v3 = policy == "evalplus_pass_at_1_plus_conjunction_v3"
    allowed = (True, False) if v3 else (True, False, None)
    if type(passed) is not bool or any(not any(flag is value for value in allowed) for flag in (base, plus)):
        return "malformed"
    expected = (base and plus) if v3 else bool(plus if plus is not None else base)
    return None if passed is expected else "inconsistent"


def _evalplus_artifact_errors(document: Dict[str, Any]) -> List[str]:
    """Sibling-independent EvalPlus checks on the artifact itself (standalone or in a bundle).

    The protocol policy must be supported, every scored task must carry that same policy, and each
    scored task's score must follow the policy's pass rule with strict flag types. Unscored tasks
    (generation failed or blank output) carry no evidence and are not checked or counted.
    """
    protocol = document.get("protocol") if isinstance(document.get("protocol"), dict) else {}
    if protocol.get("task_version") not in EVALPLUS_BENCHMARK_IDS:
        return []
    policy = protocol.get("scoring_policy")
    if not isinstance(policy, str) or policy not in EVALPLUS_KNOWN_SCORING_POLICIES:
        return ["artifact scorer policy is not a supported EvalPlus policy"]
    errors = []
    for task in document.get("tasks") or []:
        if not isinstance(task, dict) or task.get("state") != "scored":
            continue
        if task.get("scoring_policy") != policy:
            errors.append("artifact task scorer policy differs from protocol")
            continue
        score = task.get("score")
        if type(score) not in (int, float) or isinstance(score, bool) or score not in (0, 1):
            errors.append("artifact task score is not a pass/fail value")
            continue
        verdict = _evalplus_pass_rule(policy, task.get("base_passed"), task.get("plus_passed"), score == 1)
        if verdict:
            errors.append("artifact task flags are %s" % verdict)
    return sorted(set(errors + _evalplus_aggregate_errors(document, policy)))


def _evalplus_fraction(value: Any, total: int) -> bool:
    """True when ``value`` is round(k / total, 6) for an integer 0 <= k <= total (one sample per task)."""
    number = _number(value)
    if type(value) not in (int, float) or number is None:
        return False
    return math.isclose(number, round(round(number * total) / float(total), 6), abs_tol=1e-9)


def _evalplus_aggregate_errors(document: Dict[str, Any], policy: str) -> List[str]:
    """Bind the artifact aggregate to its own tasks where the producers make that recoverable.

    Both producers count every evaluated task in passed_count/failed_count (container ``case_results``,
    one row per selected task), and the writer copies those counts plus ``pass_at_1_base``/``pass_at_1_plus``
    and the primary metric (``score``) verbatim. Scored tasks carry the container verdict (score 1 iff
    ``passed``); unscored tasks (generation failed, blank output, timeout) were still counted by the
    container but their verdict is not evidence, so they only widen the allowed range, never fill it.
    v3 pass@1 values are validated by its producer against per-task outcomes, so score equals
    passed_count / total. v2 pass@1 values come from the upstream aggregate and are not recomputed.
    """
    summary = document.get("summary") if isinstance(document.get("summary"), dict) else {}
    if summary.get("score") is None:
        return []
    tasks = [task for task in document.get("tasks") or [] if isinstance(task, dict)]
    total = len(tasks)
    counts = [summary.get("passed_count"), summary.get("failed_count")]
    if not total or any(type(count) is not int or count < 0 for count in counts) or sum(counts) != total:
        return ["artifact summary counts differ from task membership"]
    scored = [task for task in tasks if task.get("state") == "scored"]
    scored_passed = sum(1 for task in scored if task.get("score") == 1)
    unscored = total - len(scored)
    if not scored_passed <= counts[0] <= scored_passed + unscored:
        return ["artifact summary counts differ from scored tasks"]
    score, base, plus = (summary.get(key) for key in ("score", "pass_at_1_base", "pass_at_1_plus"))
    if not all(_evalplus_fraction(value, total) for value in (score, base, plus)):
        return ["artifact summary pass rates are not per-task fractions"]

    def close(left, right):
        return math.isclose(left, right, abs_tol=1e-9)

    if policy == "evalplus_pass_at_1_plus_conjunction_v3":
        if not (close(score, plus) and close(score, round(counts[0] / float(total), 6))):
            return ["artifact summary score differs from passed_count"]
        # Every passing v3 task must also pass base, including any unscored rows
        # the evaluator counted as passes. Do not impute which individual rows.
        scored_base = sum(task.get("base_passed") is True for task in scored)
        extra_passes = counts[0] - scored_passed
        if not scored_base + extra_passes <= round(base * total) <= scored_base + unscored:
            return ["artifact summary base rate differs from task outcomes"]
    elif not (close(score, plus) or (close(plus, 0) and close(score, base))):
        return ["artifact summary score differs from its pass@1 metrics"]
    return []


def _evalplus_bundle_errors(document: Dict[str, Any], summary: Dict[str, Any], protocol: Dict[str, Any]) -> List[str]:
    """Check a bundle summary against what the known EvalPlus producer writes, not just the aggregate.

    Both producers (containers/capability-evalplus: v2 ``evalplus_pass_at_1_normalized_v2`` and v3
    ``evalplus_pass_at_1_plus_conjunction_v3``) evaluate every prediction, so ``case_results`` holds one
    row per task, scored or not, and ``metrics`` counts those rows. v3 rows have boolean flags with
    ``passed == base_passed and plus_passed`` and its pass@1 values equal the row fractions. v2 rows may
    carry null flags, ``passed`` follows plus (falling back to base), and its pass@1 values come from the
    upstream aggregate, so they are not recomputed here.
    """
    errors = []
    policy = protocol.get("scoring_policy")
    if summary.get("benchmark_id") != protocol.get("task_version"):
        errors.append("bundle summary benchmark differs")
    if summary.get("scoring_policy") != policy:
        errors.append("bundle summary scorer policy differs")
    metric = summary.get("primary_metric") if isinstance(summary.get("primary_metric"), dict) else {}
    if metric.get("name") != EVALPLUS_PRIMARY_METRIC:
        errors.append("bundle summary primary metric differs")
    rows = summary.get("case_results")
    if not isinstance(rows, list) or not rows:
        return errors + ["bundle summary has no per-task results"]
    v3 = policy == "evalplus_pass_at_1_plus_conjunction_v3"
    results = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("task_id"), str):
            errors.append("bundle summary has a malformed per-task row")
            continue
        if row["task_id"] in results:
            errors.append("bundle summary repeats a task")
        results[row["task_id"]] = row
        verdict = _evalplus_pass_rule(policy, row.get("base_passed"), row.get("plus_passed"), row.get("passed"))
        if verdict:
            errors.append("bundle summary per-task flags are %s" % verdict)
    tasks = [task for task in document.get("tasks") or [] if isinstance(task, dict)]
    if set(results) != {task.get("task_id") for task in tasks}:
        errors.append("bundle summary task membership differs")
    for task in tasks:
        row = results.get(task.get("task_id"))
        if task.get("state") != "scored" or row is None:
            continue  # unscored tasks: the artifact ignores the container outcome (generation failed or blank)
        if row.get("passed") is not (task.get("score") == 1.0) or any(
                row.get(key) is not task.get(key) for key in ("base_passed", "plus_passed")):
            errors.append("bundle summary per-task outcome differs")
    counts = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    artifact_summary = document.get("summary") if isinstance(document.get("summary"), dict) else {}
    for key in ("passed_count", "failed_count", "pass_at_1_base", "pass_at_1_plus"):
        if artifact_summary.get(key) != counts.get(key) or type(artifact_summary.get(key)) is not type(counts.get(key)):
            errors.append("bundle summary %s differs from artifact" % key)
    passed = sum(1 for row in results.values() if row.get("passed") is True)
    expected_counts = {"total_count": len(rows), "passed_count": passed, "failed_count": len(rows) - passed}
    if any(type(counts.get(key)) is not int or counts.get(key) != value for key, value in expected_counts.items()):
        errors.append("bundle summary counts differ from per-task results")
    if v3:
        base = sum(1 for row in results.values() if row.get("base_passed") is True)
        for key, value in (("pass_at_1_plus", passed), ("pass_at_1_base", base)):
            observed = _number(counts.get(key))
            if observed is None or not math.isclose(observed, round(value / float(len(rows)), 6), abs_tol=1e-9):
                errors.append("bundle summary %s differs from per-task results" % key)
        if _number(metric.get("value")) is None or not math.isclose(
                _number(metric.get("value")), round(passed / float(len(rows)), 6), abs_tol=1e-9):
            errors.append("bundle summary primary metric value differs from per-task results")
    return errors


def extract_calibration_observations(
    documents: Iterable[Dict[str, Any]],
    score_version: Optional[str] = None,
    benchmark_id: Optional[str] = None,
    catalog: Optional[Dict[str, Any]] = None,
    rejected_capability_runs: Optional[List[Dict[str, Any]]] = None,
    withheld_capability_runs: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    observations: List[Dict[str, Any]] = []
    payload = catalog or load_capability_catalog()
    checks = check_index(payload)
    for document in documents:
        source = _document_source(document)
        if document.get("artifact_kind") == "capability_run":
            raw_protocol = document.get("protocol")
            raw_benchmark_id = (
                raw_protocol.get("task_version")
                if isinstance(raw_protocol, dict)
                else None
            )
            if benchmark_evidence_exclusion_reason(raw_benchmark_id, payload):
                continue
            admission_errors = validate_current_capability_run_artifact(document) or _evalplus_artifact_errors(document)
            withheld_reason = None
            if not admission_errors:
                if raw_benchmark_id == PERPLEXITY_BENCHMARK_ID:
                    withheld_reason = _separate_metric_reason(document)
                    if not withheld_reason:
                        admission_errors = ["perplexity record does not match the quant-fidelity writer"]
                else:
                    withheld_reason = _withheld_sibling_reason(document) or _missing_identity_reason(document)
            if withheld_reason:
                protocol = dict(document.get("protocol") or {})
                withheld = {
                    "observation_id": "withheld_%s" % stable_hash(document, length=16),
                    "admission_status": "withheld",
                    "withheld_reason": withheld_reason,
                    "score_version": _component_score_version(str(protocol.get("task_version") or ""), protocol)
                    if protocol.get("task_version") else None,
                    "benchmark_id": _bounded_identifier(protocol.get("task_version")),
                    "surface_id": _nested(document, "evidence", "surface"),
                    "capability_run_id": _bounded_identifier(document.get("capability_run_id")),
                    "source_fingerprint": stable_hash(source) if source else None,
                    **_run_copy_keys(document),
                }
                observations.append(withheld)
                continue
            if not admission_errors:
                admission_errors = _bundle_summary_errors(document)
            if admission_errors:
                protocol = document.get("protocol")
                protocol = protocol if isinstance(protocol, dict) else {}
                rejected_benchmark_id = _bounded_identifier(
                    protocol.get("task_version")
                )
                rejected_fixture_revision = _bounded_identifier(
                    protocol.get("fixture_revision")
                ) or "unknown"
                check = checks.get(rejected_benchmark_id) or {}
                evidence = document.get("evidence")
                evidence = evidence if isinstance(evidence, dict) else {}
                source_fingerprint = stable_hash(source) if source else None
                artifact_fingerprint = stable_hash(document, length=16)
                artifact_spec_version = _bounded_identifier(
                    document.get("artifact_spec_version"),
                    maximum_length=32,
                )
                rejected_surface = check.get("surface_id")
                if rejected_surface not in CAPABILITY_SURFACES:
                    candidate_surface = evidence.get("surface")
                    rejected_surface = (
                        candidate_surface
                        if candidate_surface in CAPABILITY_SURFACES
                        else None
                    )
                rejected = {
                    "observation_id": "rejected_%s" % artifact_fingerprint,
                    "score_version": (
                        "benchmark:%s:%s"
                        % (
                            rejected_benchmark_id,
                            rejected_fixture_revision,
                        )
                        if rejected_benchmark_id
                        else None
                    ),
                    "benchmark_id": rejected_benchmark_id,
                    "surface_id": rejected_surface,
                    "admission_status": "rejected",
                    **capability_run_admission_error_summary(admission_errors),
                    "artifact_spec_version": artifact_spec_version,
                    "artifact_fingerprint": artifact_fingerprint,
                    "source_fingerprint": source_fingerprint,
                    **_run_copy_keys(document),
                }
                observations.append(rejected)
                continue
            protocol = dict(document.get("protocol") or {})
            observation = _component_observation(
                document,
                source,
                checks.get(str(protocol.get("task_version") or "")),
            )
            if observation:
                # Identity of the outcome, excluding the write time, for same-ID copies.
                observation["_outcome_sha256"] = stable_hash(
                    {key: value for key, value in document.items() if key != "created_at"}, length=64
                )
                observation["components"] = [
                    component
                    for component in list(observation.get("components") or [])
                    if not benchmark_evidence_exclusion_reason(component.get("benchmark_id"), payload)
                ]
                observations.append(observation)
            continue
        if document.get("artifact_kind") == "capability_summary":
            raw_surfaces = document.get("surfaces")
            if not isinstance(raw_surfaces, list):
                continue
            for surface in raw_surfaces:
                if not isinstance(surface, dict):
                    continue
                observation = _surface_observation(surface, document, source, payload)
                if observation:
                    observations.append(observation)
            continue
        capability = document.get("capability") if isinstance(document.get("capability"), dict) else {}
        details = capability.get("capability_score_details") if isinstance(capability.get("capability_score_details"), dict) else {}
        version = str(details.get("score_version") or document.get("capability_score_version") or "")
        score = _number(details.get("raw_attainment"))
        if score is None:
            score = _number(details.get("observed_weighted_score"))
        if score is None:
            score = _number(details.get("score"))
        if score is None:
            score = _number(capability.get("capability_score"))
        if score is None:
            score = _number(document.get("capability_score"))
        score_ready = details.get("score_ready") if "score_ready" in details else document.get("capability_score_ready")
        if not version or score is None or score_ready is not True:
            continue
        observation_id = str(document.get("result_id") or document.get("bundle_id") or source)
        family = _nested(document, "ontology", "model_family", "family_name") or document.get("model_family")
        scale = _nested(document, "ontology", "model_family", "parameter_scale") or document.get("parameter_scale")
        checkpoint_name = _nested(document, "ontology", "checkpoint", "checkpoint_name") or document.get("checkpoint_name")
        generic_observation = {
            "observation_id": observation_id,
            "score_version": version,
            "surface_id": details.get("surface_id") or document.get("capability_score_surface_id"),
            "score": score,
            "model_family": str(family or "unknown"),
            "parameter_band": _parameter_band(scale or checkpoint_name),
            "model_identities": sorted(
                _model_identities(document.get("model_id"), document.get("model"), checkpoint_name)
            ),
            "quantization_scheme": str(
                _nested(document, "ontology", "quantization", "quantization_scheme")
                or document.get("quantization_scheme")
                or ""
            ).lower(),
            **_evidence_group_observation(document),
            "components": _component_score_observations(document, capability),
            "source": source,
        }
        generic_observation["components"] = [
            component
            for component in list(generic_observation.get("components") or [])
            if not benchmark_evidence_exclusion_reason(component.get("benchmark_id"), payload)
        ]
        observations.append(generic_observation)
    # A later bundle may invalidate a standalone copy. Publish admission
    # diagnostics only after reconciling the complete scan.
    unadmitted = []
    admitted_observations = []
    sinks = {"rejected": rejected_capability_runs, "withheld": withheld_capability_runs}
    for item in _reconcile_unadmitted_copies(observations):
        status = item.get("admission_status")
        if status not in sinks:
            admitted_observations.append(item)
            continue
        record = _public(item)
        unadmitted.append(record)
        if sinks[status] is not None:
            sinks[status].append(dict(record))
    deduplicated_by_key: Dict[Any, Dict[str, Any]] = {}
    key_order = []
    for item in admitted_observations:
        key = (item.get("score_version"), _observation_scope(str(item.get("source") or "")) or item.get("observation_id"))
        existing = deduplicated_by_key.get(key)
        if existing is None:
            key_order.append(key)
            deduplicated_by_key[key] = item
            continue
        conflicts = sorted(set(
            list(existing.get("integrity_conflicts") or [])
            + list(item.get("integrity_conflicts") or [])
            + _duplicate_integrity_conflicts(existing, item)
        ))
        if _observation_detail_rank(item) > _observation_detail_rank(existing):
            # A bundle can contain a compact capability_summary and a richer
            # normalized Result for the same score version. Keep one corpus
            # observation while preserving component and exact setup detail.
            existing = item
        if conflicts:
            existing = dict(existing, integrity_conflicts=conflicts)
        deduplicated_by_key[key] = existing
    deduplicated = _merge_same_run_copies([deduplicated_by_key[key] for key in key_order]) + unadmitted
    if score_version:
        return [
            item
            for item in deduplicated
            if item.get("score_version") == score_version
            or (
                item.get("admission_status") in ("rejected", "withheld")
                and _unadmitted_applies(item, score_version)
            )
        ]
    if benchmark_id:
        return [
            item
            for item in deduplicated
            if item.get("benchmark_id") == benchmark_id
            or (
                item.get("admission_status") == "rejected"
                and item.get("benchmark_id") is None
            )
        ]
    return deduplicated


def _bounded_identifier(value: Any, maximum_length: int = 128) -> Optional[str]:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if (
        not normalized
        or len(normalized) > maximum_length
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", normalized)
    ):
        return None
    return normalized


def _score_version_benchmark(score_version: Any) -> Optional[str]:
    """Benchmark id named by a ``benchmark:<id>:...`` score version (read only, never rewritten)."""
    if isinstance(score_version, str) and score_version.startswith("benchmark:"):
        return score_version.split(":", 2)[1] or None
    return None


def _unadmitted_applies(item: Dict[str, Any], score_version: str) -> bool:
    """Whether a rejected or withheld record bears on ``score_version``.

    Matches the exact version, a record with no version, or any record naming the same benchmark,
    so an invalid strict artifact cannot block one scorer policy's version and vanish from another's.
    """
    if item.get("score_version") in (None, score_version):
        return True
    target = _score_version_benchmark(score_version)
    return target is not None and item.get("benchmark_id") == target


RUN_COPY_CONFLICT_ERROR = "capability run outcome conflicts with an unadmitted copy of the same run"


def _run_copy_keys(document: Dict[str, Any]) -> Dict[str, Any]:
    """Private same-run identity for an unadmitted capability_run (removed before anything is returned)."""
    return {"_run_id": _bounded_identifier(document.get("capability_run_id")),
            "_outcome_sha256": stable_hash(
                {key: value for key, value in document.items() if key != "created_at"}, length=64)}


def _public(item: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in item.items() if key not in ("_run_id", "_outcome_sha256")}


def _reconcile_unadmitted_copies(observations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A run withheld or rejected anywhere in the scan is never scored through another copy.

    Admitted capability_run observations are matched to unadmitted records by (capability_run_id,
    benchmark_id); records lacking either never match, so unrelated rows are untouched. An admitted copy
    with the same outcome (write time aside) is suppressed: it adds no score and is recorded on the
    unadmitted record (``suppressed_copy_count``), which keeps its own withheld reason or rejection.
    An admitted copy whose outcome differs is a real contradiction and becomes a rejection (fail closed).
    Unadmitted records keep their existing one-record-per-file cardinality. Path order is irrelevant.
    """
    by_run: Dict[Any, List[Dict[str, Any]]] = {}
    for item in observations:
        if item.get("admission_status") in ("rejected", "withheld") and item.get("_run_id") and item.get("benchmark_id"):
            by_run.setdefault((item["_run_id"], item["benchmark_id"]), []).append(item)
    for records in by_run.values():
        records.sort(key=lambda record: (str(record.get("observation_id")), str(record.get("source_fingerprint"))))
    result: List[Dict[str, Any]] = []
    for item in observations:
        if item.get("admission_status") in ("rejected", "withheld"):
            result.append(item)
            continue
        matches = by_run.get((item.get("observation_id"), item.get("benchmark_id"))) \
            if item.get("_outcome_sha256") else None
        if not matches:
            result.append(item)
            continue
        source_fingerprint = stable_hash(str(item.get("source") or "")) if item.get("source") else None
        same = [record for record in matches if record["_outcome_sha256"] == item["_outcome_sha256"]]
        if same and len(same) == len(matches):
            record = same[0]
            record["suppressed_copy_count"] = int(record.get("suppressed_copy_count") or 0) + 1
            record["suppressed_copy_source_fingerprints"] = sorted(
                set(record.get("suppressed_copy_source_fingerprints") or []) | {source_fingerprint} - {None})
            continue
        result.append({
            "observation_id": "rejected_%s" % stable_hash(
                [item.get("observation_id"), item["_outcome_sha256"], source_fingerprint], length=16),
            "score_version": item.get("score_version"),
            "benchmark_id": item.get("benchmark_id"),
            "surface_id": item.get("surface_id"),
            "admission_status": "rejected",
            **capability_run_admission_error_summary([RUN_COPY_CONFLICT_ERROR]),
            "artifact_spec_version": None,
            "artifact_fingerprint": item["_outcome_sha256"][:16],
            "source_fingerprint": source_fingerprint,
        })
    return result


def _merge_same_run_copies(observations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Count one capability run once, wherever its directory was copied.

    Copies with the same capability_run_id and the same outcome (write time
    aside) collapse to one observation. Different outcomes under one ID are
    collapsed too, flagged ``duplicate_run_outcome_conflict``, and so excluded
    by the audit. No copy is preferred by path: the kept view is chosen by
    outcome digest, and every copy's source fingerprint is recorded.
    """
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    order = []
    for item in observations:
        digest = item.get("_outcome_sha256")
        key = (item.get("score_version"), item.get("observation_id")) if digest else ("unique", len(order))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(item)
    merged = []
    for key in order:
        copies = groups[key]
        kept = dict(min(copies, key=lambda item: (item["_outcome_sha256"], stable_hash(item, length=64)))
                    if copies[0].get("_outcome_sha256") else copies[0])
        if len(copies) > 1:
            kept["duplicate_copy_count"] = len(copies)
            kept["duplicate_source_fingerprints"] = sorted(
                stable_hash(str(item.get("source") or "")) for item in copies)
            if len({item["_outcome_sha256"] for item in copies}) > 1:
                kept["integrity_conflicts"] = sorted(
                    set(kept.get("integrity_conflicts") or []) | {"duplicate_run_outcome_conflict"})
        kept.pop("_outcome_sha256", None)
        merged.append(kept)
    return merged


def _observation_detail_rank(observation: Dict[str, Any]) -> tuple:
    """Prefer richer duplicate views without changing corpus cardinality."""
    return (
        len(list(observation.get("components") or [])),
        len(dict(observation.get("saturation_slices") or {})),
        len(list(observation.get("model_identities") or [])),
        int(observation.get("evidence_group_verified") is True),
        int(bool(observation.get("quantization_scheme"))),
        int(str(observation.get("model_family") or "unknown") != "unknown"),
        int(str(observation.get("parameter_band") or "unknown") != "unknown"),
    )


def _duplicate_integrity_conflicts(left: Dict[str, Any], right: Dict[str, Any]) -> List[str]:
    """Identify contradictory claims from two views of one bundle score."""
    conflicts = []
    left_score = _number(left.get("score"))
    right_score = _number(right.get("score"))
    if left_score is not None and right_score is not None and not math.isclose(
        left_score, right_score, rel_tol=0.0, abs_tol=1e-9
    ):
        conflicts.append("composite_score_mismatch")
    left_group = str(left.get("evidence_group_id") or "") if left.get("evidence_group_verified") is True else ""
    right_group = str(right.get("evidence_group_id") or "") if right.get("evidence_group_verified") is True else ""
    if left_group and right_group and left_group != right_group:
        conflicts.append("evidence_group_mismatch")
    left_components = {
        str(item.get("benchmark_id")): float(item["score"])
        for item in list(left.get("components") or [])
        if item.get("benchmark_id") and _number(item.get("score")) is not None
    }
    right_components = {
        str(item.get("benchmark_id")): float(item["score"])
        for item in list(right.get("components") or [])
        if item.get("benchmark_id") and _number(item.get("score")) is not None
    }
    for component_id in sorted(set(left_components).intersection(right_components)):
        if not math.isclose(
            left_components[component_id], right_components[component_id], rel_tol=0.0, abs_tol=1e-9
        ):
            conflicts.append("component_score_mismatch:%s" % component_id)
    left_slices = dict(left.get("saturation_slices") or {})
    right_slices = dict(right.get("saturation_slices") or {})
    for slice_id in sorted(set(left_slices).intersection(right_slices)):
        left_slice = dict(left_slices.get(slice_id) or {})
        right_slice = dict(right_slices.get(slice_id) or {})
        left_score = _number(left_slice.get("score"))
        right_score = _number(right_slice.get("score"))
        if (
            left_score is not None
            and right_score is not None
            and not math.isclose(left_score, right_score, rel_tol=0.0, abs_tol=1e-9)
        ) or left_slice.get("case_count") != right_slice.get("case_count"):
            conflicts.append("saturation_slice_mismatch:%s" % slice_id)
    return conflicts


def _surface_observation(
    surface: Dict[str, Any],
    document: Dict[str, Any],
    source: str,
    catalog: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    version = str(surface.get("score_version") or "")
    score = _number(surface.get("score_raw_attainment"))
    if score is None:
        score = _number(surface.get("score_observed"))
    if not version or score is None or surface.get("score_ready") is not True:
        return None
    surface_artifacts = surface.get("capability_artifacts")
    if surface_artifacts not in (None, []) and not isinstance(surface_artifacts, list):
        return None
    raw_artifacts = (
        surface_artifacts
        if isinstance(surface_artifacts, list) and surface_artifacts
        else document.get("capability_artifacts") or []
    )
    if not isinstance(raw_artifacts, list):
        return None
    artifacts = list(raw_artifacts)
    if any(
        isinstance(artifact, dict)
        and benchmark_evidence_exclusion_reason(artifact.get("benchmark_id"), catalog)
        for artifact in artifacts
    ):
        # Legacy summaries carry an already-aggregated score, so a quarantined
        # input cannot be subtracted safely after the fact. Fail closed rather
        # than admitting a forged or stale aggregate into calibration.
        return None
    subject_model = ""
    for artifact in artifacts:
        subject_model = str(_nested(artifact, "subject", "model", "model") or "")
        if subject_model:
            break
    return {
        "observation_id": str(document.get("bundle_id") or source),
        "score_version": version,
        "surface_id": surface.get("surface"),
        "score": score,
        "model_family": _family_name(subject_model),
        "parameter_band": _parameter_band(subject_model),
        "model_identities": sorted(_model_identities(subject_model)),
        "quantization_scheme": "",
        **_evidence_group_observation(document),
        "source": source,
    }


def _component_score_version(benchmark_id: str, protocol: Dict[str, Any]) -> str:
    """Score version for one capability run; incompatible EvalPlus scorer policies never share one."""
    version = "benchmark:%s:%s" % (benchmark_id, protocol.get("fixture_revision") or "unknown")
    policy = protocol.get("scoring_policy")
    if benchmark_id in EVALPLUS_BENCHMARK_IDS and policy != EVALPLUS_LEGACY_SCORING_POLICY:
        version += ":%s" % (_bounded_identifier(policy) or "unknown_scoring_policy")
    return version


def _component_observation(
    document: Dict[str, Any],
    source: str,
    check: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    protocol = dict(document.get("protocol") or {})
    benchmark_id = str(protocol.get("task_version") or "")
    summary = dict(document.get("summary") or {})
    score = _number(summary.get("score"))
    if not benchmark_id or score is None or summary.get("state") != "scored":
        return None
    subject_model = str(_nested(document, "subject", "model", "model") or "")
    family = (
        _nested(document, "subject", "model", "model_family")
        or document.get("model_family")
        or _family_name(subject_model)
    )
    parameter_scale = (
        _nested(document, "subject", "model", "parameter_scale")
        or document.get("parameter_scale")
        or subject_model
    )
    return {
        "observation_id": str(document.get("capability_run_id") or source),
        "admission_status": "current_verified",
        "score_version": _component_score_version(benchmark_id, protocol),
        "benchmark_id": benchmark_id,
        "surface_id": _nested(document, "evidence", "surface"),
        "score": score,
        "task_count": len(list(document.get("tasks") or [])),
        "model_family": str(family or "unknown"),
        "parameter_band": _parameter_band(parameter_scale),
        "model_identities": sorted(_model_identities(subject_model)),
        "quantization_scheme": str(
            _nested(document, "subject", "model", "quantization_scheme")
            or document.get("quantization_scheme")
            or ""
        ).lower(),
        "saturation_slices": _declared_saturation_slices(summary, check or {}),
        **_evidence_group_observation(document),
        "source": source,
    }


def _declared_saturation_slices(
    summary: Dict[str, Any],
    check: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Extract only catalog-declared score slices with enough cases to be meaningful."""
    policy = check.get("empirical_saturation_slice_policy")
    if not isinstance(policy, dict):
        return {}
    breakdown = summary.get(str(policy.get("breakdown_field") or ""))
    if not isinstance(breakdown, dict):
        return {}
    score_field = str(policy.get("score_field") or "")
    count_field = str(policy.get("count_field") or "")
    minimum_cases = policy.get("minimum_cases_per_slice")
    if (
        isinstance(minimum_cases, bool)
        or not isinstance(minimum_cases, int)
        or minimum_cases <= 0
    ):
        return {}
    slices = {}
    for slice_id in list(policy.get("required_slices") or []):
        item = breakdown.get(slice_id)
        if not isinstance(item, dict):
            continue
        score = _number(item.get(score_field))
        case_count = item.get(count_field)
        if (
            score is None
            or not 0.0 <= score <= 1.0
            or isinstance(case_count, bool)
            or not isinstance(case_count, int)
            or case_count < minimum_cases
        ):
            continue
        slices[str(slice_id)] = {
            "score": score,
            "case_count": case_count,
        }
    return slices


def _observation_contains_quarantined_evidence(
    observation: Dict[str, Any],
    catalog: Dict[str, Any],
) -> bool:
    if benchmark_evidence_exclusion_reason(observation.get("benchmark_id"), catalog):
        return True
    for field in ("components", "capability_artifacts"):
        evidence_items = observation.get(field)
        if not isinstance(evidence_items, list):
            continue
        if any(
            isinstance(item, dict)
            and benchmark_evidence_exclusion_reason(item.get("benchmark_id"), catalog)
            for item in evidence_items
        ):
            return True
    return False


def audit_capability_observations(
    observations: Iterable[Dict[str, Any]],
    score_version: str,
    policy: Optional[Dict[str, Any]] = None,
    catalog: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = catalog or load_capability_catalog()
    observations = list(observations)
    relevant = [
        item
        for item in observations
        if item.get("score_version") == score_version
        and not _observation_contains_quarantined_evidence(item, payload)
    ]
    rejected = [
        item
        for item in observations
        if item.get("admission_status") == "rejected"
        and _unadmitted_applies(item, score_version)
        and not _observation_contains_quarantined_evidence(item, payload)
    ]
    matching = [
        item
        for item in relevant
        if item.get("admission_status") != "rejected"
        and _number(item.get("score")) is not None
    ]
    withheld = [
        item for item in observations
        if item.get("admission_status") == "withheld" and _unadmitted_applies(item, score_version)
    ]
    integrity_conflicts = [item for item in matching if item.get("integrity_conflicts")]
    eligible = [item for item in matching if not item.get("integrity_conflicts")]
    minimum_task_count = int((policy or {}).get("minimum_task_count") or 0)
    selected = [item for item in eligible if int(item.get("task_count") or 0) >= minimum_task_count]
    current_targets = [
        item
        for item in list(payload.get("coverage_expansion_priorities") or [])
        if item.get("calibration_campaign_eligible") is True
        and item.get("model_freshness") in {"current_generation", "recent_generation"}
    ]
    headroom_challenge_targets = [
        item for item in current_targets
        if item.get("headroom_challenge_eligible") is True
        and _priority_matches_score_surface(item, selected, score_version, payload)
    ]
    selected = [dict(item) for item in selected]
    for observation in selected:
        observation["current_generation"] = any(
            _observation_matches_priority_target(observation, priority)
            for priority in current_targets
        )
        observation["headroom_challenge"] = any(
            _observation_matches_priority_target(observation, priority)
            for priority in headroom_challenge_targets
        )
    scores = [float(item["score"]) for item in selected]
    families = Counter(str(item.get("model_family") or "unknown") for item in selected)
    bands = Counter(str(item.get("parameter_band") or "unknown") for item in selected)
    effective_policy = dict(DEFAULT_POLICY)
    effective_policy.update(policy or {})
    count = len(scores)
    ceiling_count = sum(1 for value in scores if math.isclose(value, 1.0, abs_tol=1e-9))
    ceiling_confidence_level = float(
        effective_policy["ceiling_fraction_confidence_level"]
    )
    ceiling_fraction_upper_bound = wilson_score_upper_bound(
        ceiling_count,
        count,
        ceiling_confidence_level,
    )
    largest_family_count = max(families.values()) if families else 0
    setup_counts = Counter(_observation_setup_key(item) for item in selected)
    replicated_setup_count = sum(1 for setup_count in setup_counts.values() if setup_count >= 2)
    setup_evidence_groups: Dict[Any, set] = {}
    for item in selected:
        evidence_group_id = (
            str(item.get("evidence_group_id") or "").strip()
            if item.get("evidence_group_verified") is True
            else ""
        )
        if evidence_group_id:
            setup_evidence_groups.setdefault(_observation_setup_key(item), set()).add(evidence_group_id)
    independently_replicated_setup_count = sum(
        1 for groups in setup_evidence_groups.values() if len(groups) >= 2
    )
    evidence_group_count = len({
        group_id
        for groups in setup_evidence_groups.values()
        for group_id in groups
    })
    largest_setup_count = max(setup_counts.values()) if setup_counts else 0
    current_generation_count = sum(1 for item in selected if item.get("current_generation"))
    headroom_challenge_candidates = [
        item for item in selected if item.get("headroom_challenge")
    ]
    required_headline_component_ids = set(
        _headline_component_ids(selected, score_version, catalog)
    )
    headroom_challenge_observations = [
        item for item in headroom_challenge_candidates
        if not required_headline_component_ids
        or required_headline_component_ids.issubset({
            str(component.get("benchmark_id") or "")
            for component in list(item.get("components") or [])
        })
    ]
    headroom_challenge_families = {
        str(item.get("model_family") or "unknown")
        for item in headroom_challenge_observations
    } - {"unknown"}
    headroom_challenge_setup_groups: Dict[Any, set] = {}
    for item in headroom_challenge_observations:
        evidence_group_id = (
            str(item.get("evidence_group_id") or "").strip()
            if item.get("evidence_group_verified") is True
            else ""
        )
        if evidence_group_id:
            headroom_challenge_setup_groups.setdefault(
                _observation_setup_key(item), set()
            ).add(evidence_group_id)
    headroom_challenge_independently_replicated_setup_count = sum(
        1 for groups in headroom_challenge_setup_groups.values() if len(groups) >= 2
    )
    distinct_scores = len(set(round(value, 6) for value in scores))
    metrics = {
        "observation_count": count,
        "integrity_conflict_count": len(integrity_conflicts),
        "rejected_capability_run_count": len(rejected),
        "withheld_capability_run_count": len(withheld),
        "withheld_capability_run_reasons": dict(sorted(Counter(item["withheld_reason"] for item in withheld).items())),
        "excluded_below_minimum_task_count": len(eligible) - len(selected),
        "model_family_count": len([name for name in families if name != "unknown"]),
        "parameter_band_count": len([name for name in bands if name != "unknown"]),
        "distinct_score_count": distinct_scores,
        "unique_setup_count": len(setup_counts),
        "replicated_setup_count": replicated_setup_count,
        "independently_replicated_setup_count": independently_replicated_setup_count,
        "evidence_group_count": evidence_group_count,
        "ungrouped_observation_count": sum(
            1 for item in selected if item.get("evidence_group_verified") is not True
        ),
        "rejected_evidence_group_claim_count": sum(
            1 for item in selected if item.get("evidence_group_claim_rejected") is True
        ),
        "current_generation_count": current_generation_count,
        "current_generation_fraction": round(current_generation_count / float(count), 6) if count else None,
        "headroom_challenge_observation_count": len(headroom_challenge_observations),
        "headroom_challenge_candidate_observation_count": len(headroom_challenge_candidates),
        "headroom_challenge_incomplete_observation_count": (
            len(headroom_challenge_candidates) - len(headroom_challenge_observations)
        ),
        "headroom_challenge_model_family_count": len(headroom_challenge_families),
        "headroom_challenge_independently_replicated_setup_count": (
            headroom_challenge_independently_replicated_setup_count
        ),
        "minimum": min(scores) if scores else None,
        "median": median(scores) if scores else None,
        "mean": mean(scores) if scores else None,
        "p90": _percentile(scores, 0.9),
        "maximum": max(scores) if scores else None,
        "headroom_to_suite_ceiling": round(1.0 - max(scores), 6) if scores else None,
        "suite_ceiling_count": ceiling_count,
        "suite_ceiling_fraction": round(ceiling_count / float(count), 6) if count else None,
        "suite_ceiling_fraction_confidence_level": ceiling_confidence_level,
        "suite_ceiling_fraction_wilson_upper_bound": (
            round(ceiling_fraction_upper_bound, 6)
            if ceiling_fraction_upper_bound is not None
            else None
        ),
        "largest_family_fraction": round(largest_family_count / float(count), 6) if count else None,
        "largest_setup_fraction": round(largest_setup_count / float(count), 6) if count else None,
        "family_counts": dict(sorted(families.items())),
        "parameter_band_counts": dict(sorted(bands.items())),
    }
    component_metrics = _headline_component_metrics(selected, score_version, catalog, effective_policy)
    if component_metrics:
        metrics["headline_components"] = component_metrics
    blockers = []
    if integrity_conflicts:
        blockers.append("duplicate_observation_integrity_conflict")
    if rejected:
        blockers.append("capability_run_admission_rejected")
    _minimum_gate(blockers, metrics, effective_policy, "observation_count", "minimum_observations")
    _minimum_gate(blockers, metrics, effective_policy, "model_family_count", "minimum_model_families")
    _minimum_gate(blockers, metrics, effective_policy, "parameter_band_count", "minimum_parameter_bands")
    _minimum_gate(blockers, metrics, effective_policy, "distinct_score_count", "minimum_distinct_scores")
    if "minimum_unique_setups" in effective_policy:
        _minimum_gate(blockers, metrics, effective_policy, "unique_setup_count", "minimum_unique_setups")
    if "minimum_replicated_setups" in effective_policy:
        _minimum_gate(blockers, metrics, effective_policy, "replicated_setup_count", "minimum_replicated_setups")
    if "minimum_independently_replicated_setups" in effective_policy:
        _minimum_gate(
            blockers,
            metrics,
            effective_policy,
            "independently_replicated_setup_count",
            "minimum_independently_replicated_setups",
        )
    if (
        "minimum_current_generation_fraction" in effective_policy
        and metrics["current_generation_fraction"] is not None
        and metrics["current_generation_fraction"] < float(effective_policy["minimum_current_generation_fraction"])
    ):
        blockers.append("insufficient_current_generation_fraction")
    for metric, threshold in (
        ("headroom_challenge_observation_count", "minimum_headroom_challenge_observations"),
        ("headroom_challenge_model_family_count", "minimum_headroom_challenge_model_families"),
        (
            "headroom_challenge_independently_replicated_setup_count",
            "minimum_headroom_challenge_independently_replicated_setups",
        ),
    ):
        if threshold in effective_policy:
            _minimum_gate(blockers, metrics, effective_policy, metric, threshold)
    suite_ceiling_blocked = (
        metrics["suite_ceiling_fraction"] is not None
        and metrics["suite_ceiling_fraction"] > float(effective_policy["maximum_suite_ceiling_fraction"])
    )
    if suite_ceiling_blocked:
        blockers.append("suite_ceiling_fraction_above_limit")
    elif (
        "minimum_suite_headroom" in effective_policy
        and metrics["headroom_to_suite_ceiling"] is not None
        and metrics["headroom_to_suite_ceiling"] < float(effective_policy["minimum_suite_headroom"])
    ):
        blockers.append("insufficient_suite_headroom")
    elif (
        metrics["suite_ceiling_fraction_wilson_upper_bound"] is not None
        and metrics["suite_ceiling_fraction_wilson_upper_bound"]
        > float(effective_policy["maximum_suite_ceiling_fraction"])
    ):
        blockers.append("insufficient_suite_ceiling_fraction_confidence")
    if metrics["largest_family_fraction"] is not None and metrics["largest_family_fraction"] > float(effective_policy["maximum_largest_family_fraction"]):
        blockers.append("largest_family_fraction_above_limit")
    if (
        "maximum_single_setup_fraction" in effective_policy
        and metrics["largest_setup_fraction"] is not None
        and metrics["largest_setup_fraction"] > float(effective_policy["maximum_single_setup_fraction"])
    ):
        blockers.append("single_setup_fraction_above_limit")
    minimum_component_observations = effective_policy.get("minimum_headline_component_observations")
    minimum_component_families = effective_policy.get("minimum_headline_component_model_families")
    minimum_component_bands = effective_policy.get("minimum_headline_component_parameter_bands")
    minimum_component_independent_setups = effective_policy.get(
        "minimum_headline_component_independently_replicated_setups"
    )
    maximum_component_ceiling_fraction = effective_policy.get("maximum_headline_component_ceiling_fraction")
    for component_id, component in component_metrics.items():
        component_insufficient = False
        if (
            minimum_component_observations is not None
            and component["observation_count"] < int(minimum_component_observations)
        ):
            blockers.append("insufficient_headline_component_observations:%s" % component_id)
            component_insufficient = True
        if (
            minimum_component_families is not None
            and component["model_family_count"] < int(minimum_component_families)
        ):
            blockers.append("insufficient_headline_component_model_families:%s" % component_id)
            component_insufficient = True
        if (
            minimum_component_bands is not None
            and component["parameter_band_count"] < int(minimum_component_bands)
        ):
            blockers.append("insufficient_headline_component_parameter_bands:%s" % component_id)
            component_insufficient = True
        if (
            minimum_component_independent_setups is not None
            and component["independently_replicated_setup_count"]
            < int(minimum_component_independent_setups)
        ):
            blockers.append(
                "insufficient_headline_component_independently_replicated_setups:%s"
                % component_id
            )
            component_insufficient = True
        if component_insufficient:
            continue
        component_ceiling_blocked = (
            maximum_component_ceiling_fraction is not None
            and component["suite_ceiling_fraction"] is not None
            and component["suite_ceiling_fraction"] > float(maximum_component_ceiling_fraction)
        )
        if component_ceiling_blocked:
            blockers.append("headline_component_ceiling_fraction_above_limit:%s" % component_id)
        elif (
            "minimum_headline_component_headroom" in effective_policy
            and component["headroom_to_suite_ceiling"] is not None
            and component["headroom_to_suite_ceiling"]
            < float(effective_policy["minimum_headline_component_headroom"])
        ):
            blockers.append("insufficient_headline_component_headroom:%s" % component_id)
        elif (
            maximum_component_ceiling_fraction is not None
            and component["suite_ceiling_fraction_wilson_upper_bound"] is not None
            and component["suite_ceiling_fraction_wilson_upper_bound"]
            > float(maximum_component_ceiling_fraction)
        ):
            blockers.append(
                "insufficient_headline_component_ceiling_fraction_confidence:%s"
                % component_id
            )
    insufficient = any(item.startswith("insufficient_") for item in blockers)
    status = (
        "evidence_integrity_risk"
        if integrity_conflicts or rejected
        else ("insufficient_calibration" if insufficient else ("saturation_or_concentration_risk" if blockers else "calibrated_headroom"))
    )
    return {
        "artifact_kind": "capability_calibration_audit",
        "artifact_spec_version": "0.2.0",
        "score_version": score_version,
        "status": status,
        "headline_ready": not blockers,
        "policy": effective_policy,
        "metrics": metrics,
        "blockers": blockers,
        "interpretation": (
            "This audit evaluates corpus diversity and headroom. Independent repeats require distinct, "
            "evidence_group_id values bearing trusted_corpus_operator_v1 provenance; missing or untrusted "
            "provenance never counts as independence. Headroom-challenge membership comes only from an "
            "explicit current or recent Runner campaign target; it is a suite stress role, not a general "
            "capability or frontier claim. Wilson upper bounds prevent a small sample with few ceiling "
            "hits from being treated as proof that the ceiling rate is below policy; they are a screening "
            "bound, not proof of population independence. The audit never rescales, curves, or caps raw "
            "benchmark attainment."
        ),
    }


def policy_for_score_version(score_version: str, catalog: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    for policy in surface_score_policy_index(catalog or load_capability_catalog()).values():
        if policy.get("score_version") == score_version:
            return dict(policy.get("calibration_policy") or {})
    return {}


def policy_for_benchmark_id(benchmark_id: str, catalog: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    check = check_index(catalog or load_capability_catalog()).get(benchmark_id) or {}
    return dict(check.get("calibration_policy") or {})


EVALPLUS_KNOWN_SCORING_POLICIES = frozenset({
    "evalplus_pass_at_1_normalized_v2", "evalplus_pass_at_1_plus_conjunction_v3"})


def _component_scoring_policy(report: Dict[str, Any], benchmark_result: Any,
                              benchmark_id: str = "") -> Dict[str, Any]:
    """The EvalPlus component's scorer policy from the same record's benchmark_results.

    State is "known" only for one recognized policy that no other field in the record contradicts.
    Inner benchmark ids (the summary's and its protocol_identity's) may be absent, as in historical
    records, but when present they must name this component; a present status must be "completed".
    protocol_identity carries the scorer only as a digest, so no plain scorer field exists to compare.
    """
    if isinstance(benchmark_result, dict):
        identity = benchmark_result.get("protocol_identity")
        claimed = [benchmark_result["benchmark_id"]] if "benchmark_id" in benchmark_result else []
        if isinstance(identity, dict) and "benchmark_id" in identity:
            claimed.append(identity["benchmark_id"])
        if any(value != benchmark_id for value in claimed):
            return {"scoring_policy": None, "scoring_policy_state": "contradictory_id"}
        if "status" in benchmark_result and benchmark_result["status"] != "completed":
            return {"scoring_policy": None, "scoring_policy_state": "unsuccessful"}
    stated = benchmark_result.get("scoring_policy") if isinstance(benchmark_result, dict) else None
    if "scoring_policy" in report and report.get("scoring_policy") != stated:
        return {"scoring_policy": None, "scoring_policy_state": "conflicting"}
    if stated is None:
        return {"scoring_policy": None, "scoring_policy_state": "missing"}
    if not isinstance(stated, str) or stated not in EVALPLUS_KNOWN_SCORING_POLICIES:
        return {"scoring_policy": None, "scoring_policy_state": "unrecognized"}
    return {"scoring_policy": stated, "scoring_policy_state": "known"}


def _component_score_observations(document: Dict[str, Any], capability: Dict[str, Any]) -> List[Dict[str, Any]]:
    reports = document.get("capability_component_reports")
    if not isinstance(reports, list):
        reports = capability.get("capability_component_reports")
    if not isinstance(reports, list):
        return []
    observations = {}
    duplicate_ids = set()
    benchmark_results = capability.get("benchmark_results") if isinstance(capability.get("benchmark_results"), dict) else {}
    for report in reports:
        if not isinstance(report, dict):
            continue
        benchmark_id = str(report.get("benchmark_id") or "")
        score = _number(report.get("component_score"))
        if score is None:
            score = _number(report.get("primary_metric_value"))
        if not benchmark_id or score is None or report.get("status") != "completed":
            continue
        if benchmark_id in observations:
            duplicate_ids.add(benchmark_id)
            continue
        observations[benchmark_id] = {"benchmark_id": benchmark_id, "score": score}
        if benchmark_id in EVALPLUS_BENCHMARK_IDS:
            observations[benchmark_id].update(
                _component_scoring_policy(report, benchmark_results.get(benchmark_id), benchmark_id))
    return [
        observations[benchmark_id]
        for benchmark_id in sorted(observations)
        if benchmark_id not in duplicate_ids
    ]


def _headline_component_metrics(
    observations: List[Dict[str, Any]],
    score_version: str,
    catalog: Optional[Dict[str, Any]],
    policy: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    if not catalog or not observations:
        return {}
    headline_ids = _headline_component_ids(observations, score_version, catalog)
    near_ceiling_threshold = float(policy.get("near_ceiling_threshold") or 0.9)
    ceiling_confidence_level = float(
        policy.get("ceiling_fraction_confidence_level") or 0.95
    )
    metrics = {}
    for component_id in headline_ids:
        component_rows = [
            (observation, float(component["score"]))
            for observation in observations
            for component in list(observation.get("components") or [])
            if component.get("benchmark_id") == component_id and _number(component.get("score")) is not None
        ]
        scores = [score for _, score in component_rows]
        families = {
            str(observation.get("model_family") or "unknown")
            for observation, _ in component_rows
        } - {"unknown"}
        bands = {
            str(observation.get("parameter_band") or "unknown")
            for observation, _ in component_rows
        } - {"unknown"}
        setup_evidence_groups: Dict[Any, set] = {}
        for observation, _ in component_rows:
            evidence_group_id = (
                str(observation.get("evidence_group_id") or "").strip()
                if observation.get("evidence_group_verified") is True
                else ""
            )
            if evidence_group_id:
                setup_evidence_groups.setdefault(
                    _observation_setup_key(observation), set()
                ).add(evidence_group_id)
        independently_replicated_setup_count = sum(
            1 for groups in setup_evidence_groups.values() if len(groups) >= 2
        )
        evidence_group_count = len({
            group_id
            for groups in setup_evidence_groups.values()
            for group_id in groups
        })
        ceiling_count = sum(1 for score in scores if math.isclose(score, 1.0, abs_tol=1e-9))
        ceiling_fraction_upper_bound = wilson_score_upper_bound(
            ceiling_count,
            len(scores),
            ceiling_confidence_level,
        )
        near_ceiling_count = sum(1 for score in scores if score >= near_ceiling_threshold)
        maximum = max(scores) if scores else None
        metrics[component_id] = {
            "observation_count": len(scores),
            "model_family_count": len(families),
            "parameter_band_count": len(bands),
            "independently_replicated_setup_count": independently_replicated_setup_count,
            "evidence_group_count": evidence_group_count,
            "ungrouped_observation_count": sum(
                1
                for observation, _ in component_rows
                if observation.get("evidence_group_verified") is not True
            ),
            "distinct_score_count": len(set(round(score, 6) for score in scores)),
            "minimum": min(scores) if scores else None,
            "median": median(scores) if scores else None,
            "maximum": maximum,
            "headroom_to_suite_ceiling": round(1.0 - maximum, 6) if maximum is not None else None,
            "suite_ceiling_count": ceiling_count,
            "suite_ceiling_fraction": round(ceiling_count / float(len(scores)), 6) if scores else None,
            "suite_ceiling_fraction_confidence_level": ceiling_confidence_level,
            "suite_ceiling_fraction_wilson_upper_bound": (
                round(ceiling_fraction_upper_bound, 6)
                if ceiling_fraction_upper_bound is not None
                else None
            ),
            "near_ceiling_threshold": near_ceiling_threshold,
            "near_ceiling_count": near_ceiling_count,
            "near_ceiling_fraction": round(near_ceiling_count / float(len(scores)), 6) if scores else None,
        }
    return metrics


def _headline_component_ids(
    observations: List[Dict[str, Any]],
    score_version: str,
    catalog: Optional[Dict[str, Any]],
) -> List[str]:
    if not catalog:
        return []
    surface_ids = {
        str(item.get("surface_id") or "")
        for item in observations
        if item.get("surface_id")
    }
    surface_ids.update(
        str(surface_id)
        for surface_id, surface_policy in surface_score_policy_index(catalog).items()
        if surface_policy.get("score_version") == score_version
    )
    return sorted(
        check_id
        for check_id, check in check_index(catalog).items()
        if check.get("surface_id") in surface_ids
        and float(check.get("primary_score_weight") or 0.0) > 0.0
        and check.get("score_role") != "diagnostic_only"
    )


def _priority_matches_score_surface(
    priority: Dict[str, Any],
    observations: List[Dict[str, Any]],
    score_version: str,
    catalog: Optional[Dict[str, Any]],
) -> bool:
    surface_ids = {
        str(item.get("surface_id") or "")
        for item in observations
        if item.get("surface_id")
    }
    surface_ids.update(
        str(surface_id)
        for surface_id, policy in surface_score_policy_index(catalog).items()
        if policy.get("score_version") == score_version
    )
    if not surface_ids:
        return True
    from infergrade.capability_scoring import primary_surface_for_use_case

    return primary_surface_for_use_case(priority.get("use_case")) in surface_ids


def _minimum_gate(blockers: List[str], metrics: Dict[str, Any], policy: Dict[str, Any], metric: str, threshold: str) -> None:
    if int(metrics.get(metric) or 0) < int(policy[threshold]):
        blockers.append("insufficient_%s" % metric)


def _percentile(values: List[float], quantile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(math.ceil(quantile * len(ordered))) - 1))
    return ordered[index]


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and 0.0 <= number <= 1.0 else None


def _evidence_group_observation(document: Dict[str, Any]) -> Dict[str, Any]:
    """Accept grouping only when a trusted corpus operator assigned it."""
    evidence = document.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    group_source = evidence if document.get("artifact_kind") == "capability_run" else document
    claimed = str(group_source.get("evidence_group_id") or "").strip()
    verified = bool(
        claimed
        and group_source.get("evidence_group_provenance")
        == TRUSTED_EVIDENCE_GROUP_PROVENANCE
    )
    return {
        "evidence_group_id": claimed if verified else "",
        "evidence_group_verified": verified,
        "evidence_group_claim_rejected": bool(claimed and not verified),
    }


def _nested(payload: Dict[str, Any], *path: str) -> Any:
    value: Any = payload
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _parameter_band(value: Any) -> str:
    text = str(value or "").lower()
    match = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*b(?:\b|[-_])", text)
    if not match:
        return "unknown"
    billions = float(match.group(1))
    if billions < 3:
        return "under_3b"
    if billions < 8:
        return "3b_to_under_8b"
    if billions < 20:
        return "8b_to_under_20b"
    if billions < 40:
        return "20b_to_under_40b"
    return "40b_plus"


def _observation_scope(source: str) -> str:
    normalized = os.path.abspath(source) if source else ""
    for marker in (os.sep + "artifacts" + os.sep, os.sep + "results" + os.sep, os.sep + "provenance" + os.sep):
        if marker in normalized:
            return normalized.split(marker, 1)[0]
    return ""


def _family_name(value: Any) -> str:
    text = str(value or "").split("/")[-1]
    match = re.match(r"(.+?)-\d+(?:\.\d+)?B(?:-|$)", text, flags=re.IGNORECASE)
    return match.group(1) if match else (text or "unknown")


def _observation_matches_priority_target(observation: Dict[str, Any], priority: Dict[str, Any]) -> bool:
    target_identities = _model_identities(priority.get("model_id"), priority.get("checkpoint_name"))
    observed_identities = set(observation.get("model_identities") or [])
    if target_identities:
        if not target_identities.intersection(observed_identities):
            return False
    elif _normalize_family(priority.get("model_family")) != _normalize_family(observation.get("model_family")):
        return False
    target_band = _parameter_band(priority.get("parameter_scale") or priority.get("checkpoint_name"))
    if target_band != "unknown" and target_band != observation.get("parameter_band"):
        return False
    target_quant = str((priority.get("target_quants") or [""])[0]).lower()
    return not target_quant or target_quant == str(observation.get("quantization_scheme") or "").lower()


def _observation_setup_key(observation: Dict[str, Any]) -> tuple:
    identities = tuple(sorted(set(observation.get("model_identities") or [])))
    if not identities:
        identities = (_normalize_family(observation.get("model_family")) or "unknown",)
    return identities + (str(observation.get("quantization_scheme") or "unknown"),)


def _model_identities(*values: Any) -> set:
    return {
        normalized
        for value in values
        for normalized in (_normalize_model_identity(value),)
        if normalized
    }


def _normalize_model_identity(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").split("/")[-1].lower())


def _normalize_family(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())
