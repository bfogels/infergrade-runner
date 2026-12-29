"""Bundle orchestration for InferGrade runner executions."""

from contextlib import contextmanager, suppress
from copy import copy, deepcopy
from datetime import datetime
from itertools import zip_longest
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Dict, Iterator, List, NoReturn, Optional

from infergrade import __version__
from infergrade.adapters import get_adapter
from infergrade.adapters.llama_cpp import LlamaCppAdapter, native_cuda_required
from infergrade.answer_constraints import RAW_CONSTRAINED_CHECKS
from infergrade.atomic_json import write_json_atomic
from infergrade.artifact_address import clean_error, cleaned, download_address
from infergrade.artifacts import download_credentials, resolve_quant_artifact
from infergrade.benchmark_catalog import (
    capability_benchmark_ids_for_request,
    normalize_request_selection,
    selection_metadata_for_request,
)
from infergrade.cuda import WINDOWS_CUDA_BINARY_SET, windows_cuda_preflight
from infergrade.environment import capture_environment
from infergrade import native_cuda_devices, transport
from infergrade.capabilities import (
    CAPABILITY_BENCHMARKS,
    attach_quant_fidelity_capability_artifact,
    remove_capability_case_checkpoints,
    summarize_capability_execution,
)
from infergrade.cache_control import cache_read_lease
from infergrade.models import CapabilityExecution, FidelityExecution, RunRequest
from infergrade.memory_fit import estimate_memory_fit, standard_context_estimates
from infergrade import measurement_readiness as readiness_policy
from infergrade.ontology import build_ontology, resolve_artifact_sha256, resolve_quant_format
from infergrade.progress import (
    initialize_progress,
    load_progress,
    mark_completed,
    mark_capability_benchmark_completed,
    mark_capability_benchmark_started,
    mark_failed,
    mark_profile_completed,
    update_capability_benchmark_progress,
    update_profile_progress,
    mark_profile_started,
    mark_stage_completed,
    mark_stage_started,
    progress_path,
    request_fingerprint,
    save_progress,
)
from infergrade.model_chat_template import refuse_unsupported_run, result_chat_template_id
from infergrade.native_evaluators import evaluators_for, refuse_unsupported_checks
from infergrade.profiles import resolve_capability_behavior, resolve_deployment_profiles, resolve_generation_preset
from infergrade.reports import write_bundle_report, write_failure_report
from infergrade.request import request_to_dict
from infergrade.speed_bench import capture_machine_state
from infergrade.runtime_locks import (
    finalize_runtime_receipt,
    mark_runtime_lock_failed,
    resolve_runtime_lock,
    runtime_receipt_summary,
)
from infergrade.utils import ensure_dir, read_json, slugify, stable_hash, utcnow_iso, write_json
from infergrade.validators import validate_bundle, validate_request


def _bundle_id(request: RunRequest) -> str:
    """Create a time-scoped bundle identifier for a run request."""
    return "qb_%s_%s" % (utcnow_iso().replace("-", "").replace(":", "").replace("T", "_").replace("Z", ""), stable_hash(request_to_dict(request), length=8))


def _planned_capability_benchmarks(request: RunRequest) -> List[Dict[str, Any]]:
    if request.capability == "none":
        return []
    planned = []
    for benchmark_id in capability_benchmark_ids_for_request(request):
        spec = CAPABILITY_BENCHMARKS.get(benchmark_id)
        if spec is None:
            continue
        planned.append(
            {
                "benchmark_id": benchmark_id,
                "display_name": spec.display_name,
                "total_cases": spec.case_limits.get(request.tier),
            }
        )
    return planned


def _canonical_slice_ids(result: Dict[str, Any], request: RunRequest) -> List[str]:
    """Assign official analysis slices for runs that match the curated hardware wedge."""
    hardware = result["hardware"]
    if hardware.get("accelerator_type") != "gpu":
        return []
    if hardware.get("accelerator_count") != 1:
        return []
    vram = hardware.get("accelerator_vram_gb")
    if not vram or not (23 <= float(vram) <= 25):
        return []
    if request.use_case == "agentic_coding":
        return ["coding_24gb_single_gpu_v1"]
    if request.use_case == "general_assistant":
        return ["assistant_24gb_single_gpu_v1"]
    return []


def _local_comparison_grade_candidate(request: RunRequest, verification_level: str, has_capability: bool) -> str:
    """Infer the local comparison grade before the server applies final policy."""
    if request.simulate:
        return "informational_only"
    if verification_level == "experimental":
        return "informational_only"
    if request.tier == "canary":
        return "comparable"
    # Official eligibility requires explicit provenance. Paired Hub ingestion may
    # derive this field from runner identity, but a standalone bundle must not
    # silently promote unattributed or dogfood evidence.
    if request.evidence_source != "external_user":
        return "comparable"
    if has_capability:
        return "official_eligible"
    return "comparable"


def _backend_version_pinned(request: RunRequest, backend_version: str) -> bool:
    return bool(backend_version) and (
        request.execution_mode != "local_native"
        or request.backend != "llama.cpp"
        or bool((request.runtime_lock or {}).get("runtime_build_id"))
    )


def _runtime_receipt_supports_verified(request: RunRequest) -> bool:
    if request.execution_mode != "local_native" or request.backend != "llama.cpp":
        return True
    receipt = request.runtime_lock or {}
    return receipt.get("content_scope") == "managed_package" and receipt.get("provenance_strength") in (
        "checksum_verified",
        "independently_signed",
    )


def _verification_level(request: RunRequest, hardware: Dict[str, Any], backend_version: str) -> str:
    """Estimate the trust level implied by the current run metadata."""
    if request.simulate:
        return "experimental"
    pinned_artifact = bool(request.quant_artifact and request.quant_artifact_sha256)
    hardware_captured = bool(hardware.get("accelerator_type"))
    backend_pinned = _backend_version_pinned(request, backend_version)
    if pinned_artifact and backend_pinned and hardware_captured:
        return "verified" if _runtime_receipt_supports_verified(request) else "community"
    if backend_pinned and hardware_captured:
        return "community"
    return "experimental"


def _recorded_elapsed_seconds(started_at: str, completed_at: str) -> int:
    """Return honest recorded wall time for one result interval."""
    try:
        started = datetime.fromisoformat(str(started_at).replace("Z", "+00:00"))
        completed = datetime.fromisoformat(str(completed_at).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return 0
    try:
        elapsed = (completed - started).total_seconds()
    except TypeError:
        return 0
    if elapsed <= 0:
        return 0
    return max(1, int(elapsed))


def _build_result_record(
    bundle_id: str,
    request: RunRequest,
    ontology: Dict[str, Any],
    environment: Dict[str, Any],
    adapter_version: str,
    runtime_metadata: Dict[str, Any],
    capability: CapabilityExecution,
    fidelity: FidelityExecution,
    deployment: Dict[str, Any],
    deployment_profile: str,
    started_at: str,
    completed_at: str,
) -> Dict[str, Any]:
    """Normalize one deployment-profile run into the shared result-record contract."""
    selection_metadata = selection_metadata_for_request(request)
    quant_format = resolve_quant_format(
        request.quant_artifact_filename or request.quant_artifact or request.quant_artifact_resolved_path or "",
        request.backend,
    ) or "unknown"
    config_payload = {
        "model": request.model,
        "quant_artifact": request.quant_artifact,
        "quant_artifact_revision": request.quant_artifact_revision,
        "quant_artifact_sha256": request.quant_artifact_sha256,
        "backend": request.backend,
        "backend_image": request.backend_image,
        "generation_preset": request.generation_preset,
        "backend_flags": request.backend_flags,
        "runtime_build_id": (request.runtime_lock or {}).get("runtime_build_id"),
    }
    device_layout = native_cuda_devices.logical_layout(request)
    if device_layout is not None:
        config_payload["cuda_device_layout"] = device_layout
    configuration_id = "cfg_%s" % stable_hash(config_payload)
    verification_level = _verification_level(request, environment, adapter_version)
    has_capability = capability.status in ("completed", "partial")
    comparison_grade_candidate = _local_comparison_grade_candidate(request, verification_level, has_capability)
    result_id = "%s_%s" % (bundle_id, slugify(deployment_profile))
    execution_runtime = _recorded_elapsed_seconds(started_at, completed_at)
    artifact_sha256 = (
        request.quant_artifact_sha256
        or resolve_artifact_sha256(request.quant_artifact_resolved_path)
        or resolve_artifact_sha256(request.quant_artifact)
    )
    benchmark_job_cost_usd = None
    if request.hourly_rate_usd:
        benchmark_job_cost_usd = round(request.hourly_rate_usd * (execution_runtime / 3600.0), 4)
    runtime_selector = deepcopy(request.runtime_selector or {})
    record = {
        "spec_version": "0.1-draft",
        "bundle_id": bundle_id,
        "result_id": result_id,
        "ontology": ontology,
        "configuration": {
            "configuration_id": configuration_id,
            "model_base": request.model.split("/")[-1].lower(),
            "model_variant": request.use_case or "unspecified",
            "model_instance_name": request.model.split("/")[-1],
            "model_source": "user_input",
            "model_source_repo": request.model,
            "model_revision": request.quant_artifact_revision or "unspecified",
            "quant_label": request.quant_artifact_filename or (os.path.basename(request.quant_artifact) if request.quant_artifact else "auto_resolved"),
            "quant_format": quant_format,
            "quant_artifact_sha256": artifact_sha256,
            "backend_engine": request.backend,
            "backend_wrapper": None,
            "backend_version": adapter_version,
            "backend_execution": "native" if request.execution_mode == "local_native" else "container",
            "backend_flags": request.backend_flags,
            "tokenizer_id": "%s_default" % slugify(request.model.split("/")[-1]),
            "chat_template_id": result_chat_template_id(request) or request.use_case or "default",
            "generation_preset_id": request.generation_preset,
            "benchmark_selection": selection_metadata,
        },
        "hardware": environment,
        "verification": {
            "verification_level": verification_level,
            "artifact_pinned": bool(request.quant_artifact and artifact_sha256),
            "backend_version_pinned": _backend_version_pinned(request, adapter_version),
            "container_pinned": request.execution_mode in ("local_container", "cloud_container"),
            "hardware_captured": True,
            "repeated_runs": 5 if request.tier != "canary" else 1,
            "variance_captured": request.tier != "canary",
            "run_bundle_sha256": stable_hash({"bundle_id": bundle_id, "result_id": result_id}),
            "missing_requirements": _missing_requirements(request, artifact_sha256),
            "validation_warnings": [],
            "local_comparison_grade_candidate": comparison_grade_candidate,
        },
        "execution": {
            "execution_profile_id": "%s_v1" % request.execution_mode,
            "execution_mode": request.execution_mode,
            "launcher": "infergrade-cli",
            "container_image": runtime_metadata.get("container_image"),
            "container_runtime": runtime_metadata.get("container_runtime"),
            "artifact_cache_dir": request.quant_artifact_cache_dir,
            "cloud_provider": request.cloud_provider,
            "cloud_region": None,
            "cloud_instance_type": request.cloud_instance_type,
            "started_at": started_at,
            "completed_at": completed_at,
            "benchmark_job_runtime_seconds": execution_runtime,
            "execution_cost_source": request.cost_source or ("estimated" if request.hourly_rate_usd else "none"),
            "benchmark_job_cost_usd": benchmark_job_cost_usd,
            "cost_measurement_method": request.cost_source or ("estimated" if request.hourly_rate_usd else "none"),
            "cost_measurement_confidence": 0.25 if benchmark_job_cost_usd is None else 0.75,
            "simulated": request.simulate,
        },
        "cost": {
            "cost_source": request.cost_source or ("estimated" if request.hourly_rate_usd else "none"),
            "hourly_rate_usd": request.hourly_rate_usd,
            "runtime_seconds": execution_runtime,
            "usd_per_run": None,
            "usd_per_1m_output_tokens": None,
            "benchmark_job_cost_usd": benchmark_job_cost_usd,
            "benchmark_job_cost_included": benchmark_job_cost_usd is not None,
            "cost_notes": "Simulated cost capture." if request.simulate else None,
        },
        "derived": {
            "passes_capability_floor": bool(has_capability and capability.score is not None and capability.score >= 0.5),
            "passes_verification_floor": verification_level in ("verified", "community"),
            "canonical_analysis_slice_ids": [],
            "frontier_group_id": None,
            "is_pareto_frontier_member": False,
            "recommendation_labels": [],
            "dominated_by": [],
        },
        "provenance": {
            "submitter": request.submitter,
            "submission_channel": "infergrade_cli",
            "source_bundle_origin": "infergrade_simulated_runner" if request.simulate else "infergrade_runner",
            "normalized_at": completed_at,
            "normalizer_version": __version__,
            "notes": request.notes,
            "run_config_id": request.run_config_id,
            "run_config_name": request.run_config_name,
            "run_config_source": request.run_config_source,
        },
    }
    if request.evidence_source:
        record["provenance"]["evidence_source"] = request.evidence_source
    if runtime_selector:
        record["execution"]["runtime_selector"] = runtime_selector
    record["capability"] = summarize_capability_execution(request, capability, completed_at=completed_at)
    record["capability"]["task_performance"] = deepcopy(capability.task_performance or {})
    record["fidelity"] = {
        "fidelity_state": fidelity.state,
        "fidelity_reason_codes": list(fidelity.reason_codes or []),
        "context": dict(fidelity.context or {}),
        "metrics": dict(fidelity.metrics or {}),
        "artifacts": dict(fidelity.artifacts or {}),
        "perplexity": dict((fidelity.metrics or {}).get("perplexity") or {}),
    }
    record["deployment"] = {
        "deployment_profile_id": deployment_profile,
        "prompt_profile_id": "%s_prompt_v1" % deployment_profile,
        "context_length_bucket": "2k_to_8k" if deployment_profile != "long_context_v1" else "8k_to_32k",
        # Executed shape when the adapter reports it; otherwise the historical profile values (simulation, old adapters).
        "batch_size": deployment.get("executed_batch_size", 1 if deployment_profile != "batch_generation_v1" else 8),
        "concurrency": deployment.get("executed_concurrency", 1 if deployment_profile != "batch_generation_v1" else 4),
        "warmup_runs": deployment.get("warmup_runs", 1 if request.tier == "canary" else 2),
        "measured_runs": deployment.get("measured_runs", 1 if request.tier == "canary" else 5),
        "ttft_p50_ms": deployment["ttft_p50_ms"],
        "ttft_p95_ms": deployment["ttft_p95_ms"],
        "latency_p50_ms": deployment["latency_p50_ms"],
        "latency_p95_ms": deployment["latency_p95_ms"],
        "prompt_tokens_per_second_p50": deployment.get("prompt_tokens_per_second_p50"),
        "prompt_tokens_per_second_p95": deployment.get("prompt_tokens_per_second_p95"),
        "decode_tokens_per_second_p50": deployment["decode_tokens_per_second_p50"],
        "decode_tokens_per_second_p95": deployment["decode_tokens_per_second_p95"],
        "output_tokens_p50": deployment.get("output_tokens_p50"),
        "output_tokens_p95": deployment.get("output_tokens_p95"),
        "natural_stop_rate": deployment.get("natural_stop_rate"),
        "token_budget_exhaustion_rate": deployment.get("token_budget_exhaustion_rate"),
        "semantic_task_completion_proof": bool(deployment.get("semantic_task_completion_proof", False)),
        "completion_semantics": deployment.get("completion_semantics"),
        "request_throughput_per_minute": deployment["request_throughput_per_minute"],
        "peak_vram_mb": deployment["peak_vram_mb"],
        "peak_memory_mb": deployment.get("peak_memory_mb"),
        "peak_memory_measurement_method": deployment.get("peak_memory_measurement_method"),
        "model_weights_bytes": deployment.get("model_weights_bytes"),
        "model_buffer_bytes": deployment.get("model_buffer_bytes"),
        "kv_cache_bytes": deployment.get("kv_cache_bytes"),
        "kv_cache_context_tokens": deployment.get("kv_cache_context_tokens"),
        "load_time_ms": deployment["load_time_ms"],
        "oom_or_failure_rate": deployment["oom_or_failure_rate"],
        "deployment_confidence": deployment["deployment_confidence"],
        "deployment_status": "simulated" if request.simulate else "completed",
    }
    model_weights_bytes = deployment.get("model_weights_bytes")
    if model_weights_bytes is None and request.quant_artifact_resolved_path and os.path.isfile(request.quant_artifact_resolved_path):
        model_weights_bytes = os.path.getsize(request.quant_artifact_resolved_path)
    for key in _REQUEST_EXECUTION_FIELDS + _MODEL_TEMPLATE_DEPLOYMENT_FIELDS:
        if key in deployment:
            record["deployment"][key] = deployment[key]
    record["deployment"]["model_weights_bytes"] = model_weights_bytes
    record["deployment"]["memory_fit"] = _memory_fit_payload(
        deployment, deployment_profile, model_weights_bytes
    )
    slices = _canonical_slice_ids(record, request)
    record["derived"]["canonical_analysis_slice_ids"] = slices
    record["derived"]["frontier_group_id"] = (
        "%s_%s" % (slices[0], deployment_profile) if slices else None
    )
    if slices and record["derived"]["passes_capability_floor"]:
        record["derived"]["is_pareto_frontier_member"] = True
        record["derived"]["recommendation_labels"] = ["candidate_frontier_member"]
    if device_layout is not None:
        record["configuration"]["cuda_device_layout"] = device_layout

    return record


def _path_free_runtime_metadata(runtime_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Keep uploaded provenance useful without exposing absolute local paths."""
    payload = deepcopy(runtime_metadata or {})
    for key in ("native_binary", "native_server_binary", "native_perplexity_binary"):
        value = payload.get(key)
        if value:
            payload[key] = os.path.basename(str(value))
    return payload


def _memory_fit_payload(
    deployment: Dict[str, Any], deployment_profile: str, model_weights_bytes: Optional[int]
) -> Dict[str, Any]:
    """Propagate only context-matched runtime allocations into an estimate."""
    def positive_int_or_none(value: Any, name: str) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("%s must be a positive integer when provided" % name)
        if value == 0:
            return None
        if value < 0:
            raise ValueError("%s must be a positive integer when provided" % name)
        return value

    def peak_bytes_or_none(value: Any) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("peak_memory_mb must be a positive number when provided")
        if value == 0:
            return None
        if value < 0:
            raise ValueError("peak_memory_mb must be a positive number when provided")
        return int(value * 1024 * 1024)

    reported_kv_context = positive_int_or_none(deployment.get("kv_cache_context_tokens"), "kv_cache_context_tokens")
    weights = positive_int_or_none(model_weights_bytes, "model_weights_bytes")
    model_buffer = positive_int_or_none(deployment.get("model_buffer_bytes"), "model_buffer_bytes")
    kv_cache = positive_int_or_none(deployment.get("kv_cache_bytes"), "kv_cache_bytes")
    peak_bytes = peak_bytes_or_none(deployment.get("peak_memory_mb"))
    memory_inputs = {
        "model_weights_bytes": weights,
        "model_buffer_bytes": model_buffer,
        "runtime_reported_kv_cache_bytes": (
            kv_cache if reported_kv_context is not None else None
        ),
        "peak_memory_bytes": peak_bytes,
        "peak_memory_measurement_method": deployment.get("peak_memory_measurement_method"),
        "architecture": deployment.get("model_architecture"),
    }
    return {
        "current_context_status": "runtime_reported" if reported_kv_context is not None else "unknown",
        "current_context": (
            estimate_memory_fit(context_tokens=reported_kv_context, **memory_inputs)
            if reported_kv_context is not None else None
        ),
        "standard_contexts": standard_context_estimates(
            **{
                **memory_inputs,
                "runtime_reported_kv_cache_bytes": None,
                "peak_memory_bytes": None,
                "peak_memory_measurement_method": None,
            }
        ),
    }


def _request_selects_cuda_runtime(request: RunRequest) -> bool:
    selector = request.runtime_selector or {}
    accelerator = selector.get("accelerator") if isinstance(selector, dict) else {}
    delivery = selector.get("delivery") if isinstance(selector, dict) else {}
    if isinstance(accelerator, dict) and accelerator.get("api") == "cpu":
        return False
    return native_cuda_required(request) or (
        isinstance(accelerator, dict)
        and accelerator.get("api") == "cuda"
        and accelerator.get("vendor") in (None, "nvidia", "unknown")
    ) or (
        isinstance(delivery, dict)
        and str(delivery.get("binary_set") or "").startswith("llama_cpp_windows_cuda")
    )


def _enforce_runtime_selector_before_execution(request: RunRequest) -> None:
    """Reject blocked CUDA selectors before any backend can run or upload evidence."""
    if not _request_selects_cuda_runtime(request):
        return
    selector = request.runtime_selector or {}
    driver = selector.get("driver") if isinstance(selector, dict) else {}
    delivery = selector.get("delivery") if isinstance(selector, dict) else {}
    # Only the legacy user-selected Windows candidate retains its admission gate.
    # New managed Windows/Linux packages prove real model offload in adapter preflight.
    if not str((delivery or {}).get("binary_set") or "").startswith("llama_cpp_windows_cuda"):
        return
    preflight = windows_cuda_preflight(
        runtime_binary_path=request.llama_cpp_cli_path,
        cuda_major=str((driver or {}).get("cuda_major") or "12"),
        selected_binary_set=(delivery or {}).get("binary_set") or WINDOWS_CUDA_BINARY_SET,
    )
    request.runtime_selector = preflight["selector"]
    compatibility = request.runtime_selector["compatibility"]
    if compatibility.get("status") != "ready":
        reason_codes = ", ".join(compatibility.get("reason_codes") or ["unknown"])
        raise ValueError(
            "CUDA runtime selector is not ready for evidence-producing execution; "
            "refusing silent fallback. reason_codes=%s" % reason_codes
        )


def _missing_requirements(request: RunRequest, artifact_sha256: Any) -> List[str]:
    """List missing provenance fields that reduce result trust."""
    missing = []
    if not request.quant_artifact:
        missing.append("quant_artifact")
    if request.quant_artifact and not artifact_sha256:
        missing.append("quant_artifact_sha256")
    if request.capability != "none" and (
        not request.simulate
        and request.backend == "llama.cpp"
        and request.execution_mode == "local_native"
        and not (request.runtime_lock or {}).get("runtime_build_id")
    ):
        missing.append("runtime_build_id")
    elif (
        not request.simulate
        and request.backend == "llama.cpp"
        and request.execution_mode == "local_native"
        and not _runtime_receipt_supports_verified(request)
    ):
        missing.append("managed_runtime_provenance")
    return missing


def _emit_progress(callback: Optional[Callable[[str], None]], message: str) -> None:
    """Forward progress updates only when a caller supplied a callback."""
    if callback:
        callback(message)


def _notify_completed(callback: Optional[Callable[[str], None]], message: str) -> None:
    """A failed observer cannot invalidate a durable bundle. Interrupts still propagate."""
    with suppress(Exception):
        _emit_progress(callback, message)


def _output_dir_has_existing_state(output_dir: str) -> bool:
    """Return whether an output directory already contains InferGrade state."""
    if not os.path.isdir(output_dir):
        return False
    with os.scandir(output_dir) as entries:
        return any(True for _entry in entries)


def _validate_resume_progress(progress: Dict[str, Any], request: RunRequest) -> None:
    """Reject resume attempts that point at a bundle from a different request."""
    if progress.get("request_fingerprint") != request_fingerprint(request):
        raise ValueError(
            "Existing progress.json does not match this request. Use a new --output directory or adjust the request."
        )


def _completed_bundle_result(
    output_dir: str, progress: Dict[str, Any], requested_profiles: List[str]
) -> Dict[str, Any]:
    """Check the saved identities before reuse. The validation receipt is historical."""
    def refuse(reason: str) -> NoReturn:
        raise ValueError(
            "Completed bundle in this output directory is inconsistent (%s). "
            "It was left unchanged. Use a new --output directory to run again." % reason
        )

    def load(name: str) -> Dict[str, Any]:
        path = os.path.join(output_dir, name)
        if not os.path.isfile(path):
            refuse("missing %s" % name)
        try:
            value = read_json(path)
        except (OSError, ValueError) as exc:
            refuse("unreadable %s (%s)" % (name, type(exc).__name__))
        if not isinstance(value, dict):
            refuse("%s is not an object" % name)
        return value

    summary = load("summary.json")
    manifest = load("manifest.json")
    validation = load("validation.json")
    bundle_id = progress["bundle_id"]
    for label, document in (("manifest", manifest), ("summary", summary)):
        if document.get("bundle_id") != bundle_id:
            refuse("%s bundle_id differs from progress" % label)

    # Match transport's declared paths, including its older summary fallback.
    try:
        paths = transport._manifest_result_paths(manifest, summary)
    except ValueError as exc:
        refuse(str(exc))
    if not paths or len(set(paths)) != len(paths) or len(paths) != len(requested_profiles):
        refuse("manifest result paths differ from the requested profiles")
    if type(summary.get("result_count")) is not int or summary["result_count"] != len(paths):
        refuse("summary result_count differs from stored results")
    profiles = summary.get("deployment_profiles")
    if profiles != requested_profiles:
        refuse("summary deployment_profiles differ from this request")
    ids = summary.get("result_ids")
    if not isinstance(ids, list) or len(ids) != len(paths) or not all(isinstance(i, str) and i for i in ids):
        refuse("invalid summary result_ids")
    if len(set(ids)) != len(ids):
        refuse("duplicate summary result_ids")

    # Compare each profile, path and ID together. Equal sets alone can hide swaps.
    completed = progress.get("deployment_profiles")
    if not isinstance(completed, dict) or len(completed) != len(paths) or set(completed) != set(profiles):
        refuse("progress completed profile count or names differ from this request")
    declared = set(paths)
    for profile, expected_id in zip(profiles, ids):
        entry = completed[profile]
        if not isinstance(entry, dict) or entry.get("status") != "completed":
            refuse("profile %s was not completed" % profile)
        path = entry.get("result_path")
        if not isinstance(path, str) or os.path.normpath(path) not in declared:
            refuse("progress result for profile %s is not listed in the manifest" % profile)
        path = os.path.normpath(path)
        declared.remove(path)
        record = load(path)
        if record.get("bundle_id") != bundle_id:
            refuse("result bundle_id differs from progress for profile %s" % profile)
        deployment = record.get("deployment")
        if not isinstance(deployment, dict) or deployment.get("deployment_profile_id") != profile:
            refuse("stored deployment profile differs from %s" % profile)
        if record.get("result_id") != expected_id:
            refuse("summary result_ids differ from stored results for profile %s" % profile)
        if entry.get("result_id") != expected_id:
            refuse("progress result_id for %s differs from the stored result" % profile)

    report_path = os.path.join(output_dir, "report.md")
    return {
        "bundle_id": bundle_id,
        "output_dir": output_dir,
        "result_count": summary.get("result_count", 0),
        "summary_path": os.path.join(output_dir, "summary.json"),
        "progress_path": progress_path(output_dir),
        "report_path": report_path if os.path.exists(report_path) else None,
        "validation": validation,
    }


_MODEL_TEMPLATE_DEPLOYMENT_FIELDS = ("visible_answer_rate", "hidden_thinking_rate")
_REQUEST_EXECUTION_FIELDS = ("request_execution", "request_throughput_basis", "aggregate_throughput_measured")


def _deployment_metrics_from_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the deployment-metric subset needed for resumable artifacts."""
    deployment = record["deployment"]
    execution = {key: deployment[key] for key in _REQUEST_EXECUTION_FIELDS if key in deployment}
    if execution:
        execution["executed_batch_size"] = deployment.get("batch_size")
        execution["executed_concurrency"] = deployment.get("concurrency")
    return {
        **execution,
        "warmup_runs": deployment.get("warmup_runs"),
        "measured_runs": deployment.get("measured_runs"),
        "ttft_p50_ms": deployment["ttft_p50_ms"],
        "ttft_p95_ms": deployment["ttft_p95_ms"],
        "latency_p50_ms": deployment["latency_p50_ms"],
        "latency_p95_ms": deployment["latency_p95_ms"],
        "prompt_tokens_per_second_p50": deployment.get("prompt_tokens_per_second_p50"),
        "prompt_tokens_per_second_p95": deployment.get("prompt_tokens_per_second_p95"),
        "decode_tokens_per_second_p50": deployment["decode_tokens_per_second_p50"],
        "decode_tokens_per_second_p95": deployment["decode_tokens_per_second_p95"],
        "output_tokens_p50": deployment.get("output_tokens_p50"),
        "output_tokens_p95": deployment.get("output_tokens_p95"),
        "natural_stop_rate": deployment.get("natural_stop_rate"),
        "token_budget_exhaustion_rate": deployment.get("token_budget_exhaustion_rate"),
        "semantic_task_completion_proof": bool(deployment.get("semantic_task_completion_proof", False)),
        "completion_semantics": deployment.get("completion_semantics"),
        "request_throughput_per_minute": deployment["request_throughput_per_minute"],
        "peak_vram_mb": deployment["peak_vram_mb"],
        "peak_memory_mb": deployment.get("peak_memory_mb"),
        "peak_memory_measurement_method": deployment.get("peak_memory_measurement_method"),
        "model_weights_bytes": deployment.get("model_weights_bytes"),
        "model_buffer_bytes": deployment.get("model_buffer_bytes"),
        "kv_cache_bytes": deployment.get("kv_cache_bytes"),
        "kv_cache_context_tokens": deployment.get("kv_cache_context_tokens"),
        "load_time_ms": deployment["load_time_ms"],
        "oom_or_failure_rate": deployment["oom_or_failure_rate"],
        "deployment_confidence": deployment["deployment_confidence"],
    }


def _run_fidelity(adapter, request: RunRequest) -> FidelityExecution:
    """Collect optional fidelity signals without requiring every adapter to implement them."""
    if hasattr(adapter, "run_fidelity"):
        return adapter.run_fidelity(request)
    if request.simulate:
        return FidelityExecution(state="not_yet_measured", reason_codes=["simulated_run_skips_fidelity"])
    return FidelityExecution(state="not_yet_measured", reason_codes=["backend_fidelity_not_implemented"])


def _write_evidence(path: str, payload: Dict[str, Any]) -> None:
    """Completion evidence is replaced atomically and synced; readers never see a partial document.

    A directory-sync error after the replace still raises: the new document is complete on disk, but the
    write is not reported as durable, so the caller does not record progress past it."""
    write_json_atomic(path, payload, durable=True, mode=None)  # ordinary bundle evidence: historical permissions


def _load_resumable_result(output_dir: str, progress: Dict[str, Any], profile_id: str) -> Optional[Dict[str, Any]]:
    """Load a completed per-profile result when resume state says it is reusable."""
    profile_progress = progress.get("deployment_profiles", {}).get(profile_id, {})
    if profile_progress.get("status") != "completed":
        return None
    result_path = profile_progress.get("result_path")
    if not result_path:
        return None
    absolute_path = os.path.join(output_dir, result_path)
    if not os.path.exists(absolute_path):
        return None
    return read_json(absolute_path)


@contextmanager
def _capability_attempt(request: RunRequest, saved_profiles: Dict[str, Dict[str, Any]]) -> Iterator[RunRequest]:
    """Keep the evidence referenced by completed profiles intact until reuse is safe."""
    checks = capability_benchmark_ids_for_request(request) if saved_profiles and request.capability != "none" else []
    if not checks:
        yield request
        return
    with tempfile.TemporaryDirectory(prefix=".resume-", dir=request.output_dir) as staging:
        attempt = copy(request)
        attempt.output_dir = staging
        root = Path("artifacts", "capability")
        (Path(staging) / root).mkdir(parents=True)
        for benchmark_id in checks:
            checkpoint = root / benchmark_id / "case-checkpoint.jsonl"
            source = Path(request.output_dir) / checkpoint
            if source.is_file():
                destination = Path(staging) / checkpoint
                destination.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, destination)
        yield attempt


def _profile_capability_evidence(summary: Dict[str, Any]) -> tuple:
    """Retain per-case evidence, including timings, but ignore phase durations and paths."""
    checks = {
        key: (
            result.get("status"), result.get("protocol_identity"), result.get("primary_metric"),
            result.get("case_results") or [],
            (result.get("task_performance") or {}).get("item_observations") or [],
        )
        for key, result in (summary.get("benchmark_results") or {}).items()
    }
    return (
        summary.get("capability_status"), summary.get("capability_score"),
        summary.get("capability_component_scores") or {}, checks,
        (summary.get("task_performance") or {}).get("item_observations") or [],
    )


def _check_answer_predictions(output_dir: str, staging: str, checks: List[str]) -> None:
    """Some scorers omit the actual answer, recovery receipt or budget from case_results."""
    for check in RAW_CONSTRAINED_CHECKS.intersection(checks):
        relative = Path("artifacts", "capability", check, "predictions.jsonl")
        # Use only the fixed Runner paths. Never follow links or saved artifact pointers.
        old, new = (Path(root).resolve() / relative for root in (output_dir, staging))
        if old.resolve() != old or new.resolve() != new:
            raise ValueError("Cannot resume with linked answer predictions.")
        if not old.exists() and not new.exists():
            # Some adapters do not produce this artifact on either attempt.
            continue
        if not old.is_file() or not new.is_file():
            raise ValueError(
                "Cannot resume with missing answer predictions for %s. "
                "Start a new run in a different output directory." % check
            )
        with old.open(encoding="utf-8") as previous, new.open(encoding="utf-8") as current:
            for left, right in zip_longest(previous, current):
                if left is None or right is None or json.loads(left) != json.loads(right):
                    raise ValueError(
                        "Cannot resume because answer predictions differ for %s. "
                        "Start a new run in a different output directory." % check
                    )


def _accept_capability_attempt(
    request: RunRequest,
    attempt: RunRequest,
    execution: CapabilityExecution,
    saved_profiles: Dict[str, Dict[str, Any]],
) -> None:
    current = summarize_capability_execution(request, execution)
    expected = _profile_capability_evidence(current)
    for profile_id, record in saved_profiles.items():
        previous = record.get("capability") or {}
        # Older results can carry per-check identities without the aggregate.
        identity = previous.get("benchmark_protocol_identity")
        if _profile_capability_evidence(previous) != expected or (
            identity is not None and identity != current.get("benchmark_protocol_identity")
        ):
            raise ValueError(
                "Cannot resume because capability evidence differs from completed profile %s. "
                "Start a new run in a different output directory." % profile_id
            )

    _check_answer_predictions(request.output_dir, attempt.output_dir, current["selected_benchmark_check_ids"])
    # All profiles agree. Publish only generated files, retaining other bundle artifacts.
    staging = Path(attempt.output_dir)
    for source in (staging / "artifacts").rglob("*"):
        if source.is_file():
            target = Path(request.output_dir) / source.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
    for paths in (execution.artifacts or {}).values():
        if isinstance(paths, dict):
            for key, path in paths.items():
                if isinstance(path, str) and path.startswith(attempt.output_dir + os.sep):
                    paths[key] = os.path.join(request.output_dir, os.path.relpath(path, attempt.output_dir))


def _host_readiness(request: RunRequest, adapter: Any, progress: Dict[str, Any]) -> readiness_policy.RunReadiness:
    """Readiness checkpoints for an opted-in run that loads a model on this host with native llama.cpp.

    Other opted-in runs are recorded as not monitored with the reason, never as passed. The sampler is looked up here
    at call time so tests can inject machine states.
    """
    prior = progress.get("host_readiness")
    if request.simulate:
        return readiness_policy.RunReadiness(None, "simulated_run", prior)
    if request.execution_mode != "local_native":
        return readiness_policy.RunReadiness(None, "execution_mode_%s" % request.execution_mode, prior)
    if not isinstance(adapter, LlamaCppAdapter):
        return readiness_policy.RunReadiness(None, "adapter_not_native_llama_cpp", prior)
    return readiness_policy.RunReadiness(capture_machine_state, None, prior)


@cache_read_lease
def run_infergrade(
    request: RunRequest,
    emit_progress: Optional[Callable[[str], None]] = None,
    *,
    measurement_readiness: bool = False,
) -> Dict[str, Any]:
    """Execute an InferGrade request and write a reproducible bundle to disk.

    The runner owns default resolution, artifact handling, progress tracking, and
    final bundle normalization so callers do not need to assemble result records
    by hand.

    measurement_readiness: explicit opt-in to the host readiness checkpoints in
    ``measurement_readiness.py``. Only a caller that can continue a deferral on the
    same output with ``--resume`` opts in (``infergrade run`` and ``run-config``).
    The default keeps the prior behavior: no host reading, no deferral and no
    ``host_readiness`` record. Listener jobs and ``benchmark-local`` use the default.
    """
    request.generation_preset = resolve_generation_preset(request.generation_preset)
    normalize_request_selection(request)
    refuse_unsupported_run(request)
    request.deployment_profiles = resolve_deployment_profiles(request.use_case, request.deployment_profiles)
    if request.capability != "none" and (
        request.benchmark_check_ids
        or request.benchmark_group_ids
        or request.capability_suite_ids
    ):
        request.capability = "auto"
    else:
        request.capability = resolve_capability_behavior(request.tier, request.use_case, request.capability)
    if request.capability != "none":
        refuse_unsupported_checks(request, capability_benchmark_ids_for_request(request))
    _enforce_runtime_selector_before_execution(request)
    adapter = get_adapter(request.backend)
    if not request.backend_flags:
        accelerator = (request.runtime_selector or {}).get("accelerator") or {}
        if request.execution_mode == "local_native" and request.backend == "llama.cpp" and accelerator.get("api") == "cpu":
            request.backend_flags = ["--n-gpu-layers", "0"]
        elif request.backend != "llama.cpp":
            request.backend_flags = adapter.default_backend_flags()
        # llama.cpp chooses fitting per executable/pinned image when building
        # argv; injecting a layer count here would disable the upstream fitter.
    validate_request(request)
    native_cuda_devices.prepare(request)

    if request.resume and not request.output_dir:
        raise ValueError("Resume requires an explicit output directory.")

    provisional_bundle_id = _bundle_id(request)
    output_dir = request.output_dir or os.path.join("runs", provisional_bundle_id)
    existing_progress = load_progress(output_dir) if request.resume else None
    if existing_progress:
        _validate_resume_progress(existing_progress, request)
        bundle_id = existing_progress.get("bundle_id")
        if not isinstance(bundle_id, str) or not bundle_id:
            raise ValueError("Cannot resume: existing progress.json has no bundle_id.")
    else:
        bundle_id = provisional_bundle_id

    request.output_dir = output_dir

    if not request.resume and _output_dir_has_existing_state(output_dir):
        raise ValueError(
            "Output directory already contains InferGrade state. Re-run with --resume or choose a new --output path."
        )
    if request.resume and _output_dir_has_existing_state(output_dir) and existing_progress is None:
        raise ValueError("Cannot resume: existing output directory has no progress.json to continue from.")

    if existing_progress and existing_progress.get("status") == "completed":
        # Decide before creating directories, running the runtime or touching evidence.
        result = _completed_bundle_result(output_dir, existing_progress, request.deployment_profiles)
        _notify_completed(emit_progress, "Reused completed bundle from %s" % progress_path(output_dir))
        return result

    ensure_dir(output_dir)
    ensure_dir(os.path.join(output_dir, "results"))
    ensure_dir(os.path.join(output_dir, "artifacts", "capability"))
    ensure_dir(os.path.join(output_dir, "artifacts", "receipts"))
    ensure_dir(os.path.join(output_dir, "provenance"))

    started_at = existing_progress.get("started_at") if existing_progress else utcnow_iso()
    progress = existing_progress or initialize_progress(
        bundle_id,
        request,
        started_at,
        planned_capability_benchmarks=_planned_capability_benchmarks(request),
    )
    save_progress(output_dir, progress)

    current_stage = "initializing"
    current_detail = None
    runtime_lock = None
    # None unless the caller opted in: then no reading is taken, nothing defers and nothing is recorded.
    readiness = _host_readiness(request, adapter, progress) if measurement_readiness else None
    first_purpose = readiness_policy.CAPABILITY if request.capability != "none" else readiness_policy.SPEED

    def readiness_gate(stage: str, purpose: str, when: str = readiness_policy.BEFORE, **where: Any) -> None:
        # A deferral raises before anything more is launched; every checkpoint is saved either way.
        try:
            checkpoint = readiness.gate(stage, purpose, when, speed_follows=bool(request.deployment_profiles), **where)
        finally:
            progress["host_readiness"] = readiness.to_dict()
            save_progress(output_dir, progress)
        if checkpoint.get("message"):
            _emit_progress(emit_progress, checkpoint["message"])

    try:
        current_stage = "environment_capture"
        mark_stage_started(output_dir, progress, current_stage)
        _emit_progress(emit_progress, "Capturing environment...")
        environment = native_cuda_devices.selected_environment(request, capture_environment(request.execution_mode))
        mark_stage_completed(output_dir, progress, current_stage, metadata={"path": "artifacts/environment.json"})

        if request.execution_mode == "local_native" and not request.simulate and request.capability != "none":
            evaluators = evaluators_for(capability_benchmark_ids_for_request(request))
            if evaluators:
                current_stage = "native_evaluator_preflight"
                mark_stage_started(output_dir, progress, current_stage)
                identities = {item.benchmark_id: item.preflight() for item in evaluators}
                # A single evaluator keeps the record shape it has always had.
                evaluator = identities if len(identities) > 1 else next(iter(identities.values()))
                mark_stage_completed(output_dir, progress, current_stage, metadata=evaluator)

        if readiness is not None:
            current_stage, current_detail = "host_readiness", "before_artifact_resolution"
            readiness_gate("before_artifact_resolution", first_purpose)
            current_detail = None

        resolved_artifact = None
        current_stage = "artifact_resolution"
        mark_stage_started(output_dir, progress, current_stage)
        if request.quant_artifact and not request.simulate:
            _emit_progress(emit_progress, "Resolving model artifact...")
            resolved_artifact = resolve_quant_artifact(request)
            request.quant_artifact_resolved_path = resolved_artifact.resolved_path
            request.quant_artifact_sha256 = request.quant_artifact_sha256 or resolved_artifact.sha256
            request.quant_artifact_filename = request.quant_artifact_filename or resolved_artifact.filename
            _emit_progress(
                emit_progress,
                "Exact model artifact resolved; configured size and digest constraints passed.",
            )
        mark_stage_completed(
            output_dir,
            progress,
            current_stage,
            metadata={
                "resolved": bool(resolved_artifact),
                "artifact_cache_hit": resolved_artifact.cache_hit if resolved_artifact else None,
            },
        )

        current_stage = "runtime_lock"
        mark_stage_started(output_dir, progress, current_stage)
        existing_lock_summary = existing_progress.get("runtime_lock") if existing_progress else None
        if (
            existing_progress
            and not existing_lock_summary
            and (existing_progress.get("stages") or {}).get("backend_resolution")
            and request.backend == "llama.cpp"
            and request.execution_mode == "local_native"
            and not request.simulate
        ):
            raise RuntimeError(
                "Cannot resume this legacy native run because execution began before exact runtime locks were recorded. "
                "Start a new run attempt; InferGrade will not guess which llama.cpp build was used."
            )
        resolved_runtime = resolve_runtime_lock(
            request,
            bundle_id,
            existing_summary=existing_lock_summary,
        )
        if resolved_runtime:
            runtime_lock, runtime_lock_summary = resolved_runtime
            request.runtime_lock = runtime_lock_summary
            progress["runtime_lock"] = runtime_lock_summary
            save_progress(output_dir, progress)
            _emit_progress(emit_progress, "Immutable runtime bound to this run.")
        mark_stage_completed(
            output_dir,
            progress,
            current_stage,
            metadata={
                "locked": bool(resolved_runtime),
                "runtime_build_id": (request.runtime_lock or {}).get("runtime_build_id"),
                "runtime_lock_id": (request.runtime_lock or {}).get("runtime_lock_id"),
            },
        )

        if readiness is not None:
            current_stage, current_detail = "host_readiness", "before_model_load"
            readiness_gate("before_model_load", first_purpose)
            current_detail = None

        current_stage = "backend_resolution"
        mark_stage_started(output_dir, progress, current_stage)
        _emit_progress(emit_progress, "Resolving backend runtime...")
        adapter_version = adapter.resolve_version(simulate=request.simulate, request=request)
        runtime_metadata = adapter.runtime_metadata(request)
        preflight_model = getattr(adapter, "preflight_model", None)
        if callable(preflight_model):
            _emit_progress(emit_progress, "Checking model/runtime compatibility...")
            preflight_model(request)
            if request.execution_mode == "local_native" and not request.simulate:
                _emit_progress(
                    emit_progress,
                    "Exact model loaded with the locked runtime before scoring.",
                )
        mark_stage_completed(output_dir, progress, current_stage, metadata={"backend_version": adapter_version})

        current_stage = "ontology_build"
        mark_stage_started(output_dir, progress, current_stage)
        ontology = build_ontology(request, adapter_version)
        mark_stage_completed(output_dir, progress, current_stage, metadata={"subject_id": ontology["benchmark_subject"]["subject_id"]})

        current_stage = "capability"
        mark_stage_started(output_dir, progress, current_stage)
        if request.capability != "none":
            _emit_progress(emit_progress, "Running capability suite...")
        def _on_capability_progress(payload: Dict[str, Any]) -> None:
            event = payload.get("event")
            benchmark_id = payload.get("benchmark_id")
            if event == "benchmark_started" and benchmark_id:
                mark_capability_benchmark_started(
                    output_dir,
                    progress,
                    benchmark_id=benchmark_id,
                    display_name=str(payload.get("display_name") or benchmark_id),
                    total_cases=payload.get("total_cases"),
                )
            elif event == "case_progress" and benchmark_id:
                update_capability_benchmark_progress(
                    output_dir,
                    progress,
                    benchmark_id=benchmark_id,
                    completed_cases=payload.get("completed_cases"),
                    total_cases=payload.get("total_cases"),
                    current_case=payload.get("current_case"),
                    progress_detail="%s/%s" % (
                        payload.get("completed_cases") or 0,
                        payload.get("total_cases") or "?",
                    ),
                )
            elif event == "benchmark_completed" and benchmark_id:
                update_capability_benchmark_progress(
                    output_dir,
                    progress,
                    benchmark_id=benchmark_id,
                    completed_cases=payload.get("completed_cases"),
                    total_cases=payload.get("total_cases"),
                    progress_detail="completed" if payload.get("status") == "completed" else "failed",
                )
                mark_capability_benchmark_completed(
                    output_dir,
                    progress,
                    benchmark_id=benchmark_id,
                    status=str(payload.get("status") or "completed"),
                    metadata={
                        key: payload[key]
                        for key in ("primary_metric", "error")
                        if payload.get(key) is not None
                    },
                )
            if payload.get("message"):
                _emit_progress(emit_progress, str(payload["message"]))

        saved_profiles = {}
        if request.resume:
            for profile_id in request.deployment_profiles:
                saved = _load_resumable_result(output_dir, progress, profile_id)
                if saved is not None:
                    saved_profiles[profile_id] = saved

        with _capability_attempt(request, saved_profiles) as attempt:
            capability_execution = adapter.run_capability(attempt, progress_callback=_on_capability_progress)
            mark_stage_completed(output_dir, progress, current_stage, metadata={"status": capability_execution.status})

            current_stage = "fidelity"
            mark_stage_started(output_dir, progress, current_stage)
            _emit_progress(emit_progress, "Measuring quantization fidelity...")
            fidelity_execution = _run_fidelity(adapter, attempt)
            attach_quant_fidelity_capability_artifact(
                request=attempt,
                execution=capability_execution,
                fidelity=fidelity_execution,
                output_dir=attempt.output_dir,
                ontology=ontology,
                environment=environment,
                runtime_metadata=runtime_metadata,
                backend_version=adapter_version,
            )
            mark_stage_completed(output_dir, progress, current_stage, metadata={"state": fidelity_execution.state})
            if attempt is not request:
                current_stage = "capability"
                _accept_capability_attempt(request, attempt, capability_execution, saved_profiles)

        deployment_artifacts: Dict[str, Any] = {}
        existing_metrics_path = os.path.join(output_dir, "artifacts", "deployment_metrics.json")
        if request.resume and os.path.exists(existing_metrics_path):
            deployment_artifacts = read_json(existing_metrics_path)
        result_paths: List[str] = []
        result_records: List[Dict[str, Any]] = []

        for profile_id in request.deployment_profiles:
            existing_record = saved_profiles.get(profile_id)
            if existing_record is not None:
                _emit_progress(emit_progress, "Skipping completed deployment profile %s" % profile_id)
                result_records.append(existing_record)
                result_paths.append(os.path.join("results", "%s.json" % profile_id))
                if profile_id not in deployment_artifacts:
                    deployment_artifacts[profile_id] = _deployment_metrics_from_record(existing_record)
                continue

            if readiness is not None:
                # A speed deferral leaves this profile pending, never failed, and launches nothing more.
                current_stage, current_detail = "host_readiness", profile_id
                readiness_gate("before_measurement", readiness_policy.SPEED, profile=profile_id)
            current_stage = "deployment"
            current_detail = profile_id
            mark_profile_started(output_dir, progress, profile_id)
            _emit_progress(emit_progress, "Running deployment profile %s..." % profile_id)
            def _on_deployment_progress(payload: Dict[str, Any]) -> None:
                event = payload.get("event")
                if event in ("profile_started", "iteration_started", "iteration_completed"):
                    update_profile_progress(
                        output_dir,
                        progress,
                        profile_id=profile_id,
                        total_iterations=payload.get("total_iterations"),
                        completed_iterations=payload.get("completed_iterations"),
                        warmup_runs=payload.get("warmup_runs"),
                        measured_runs=payload.get("measured_runs"),
                        current_iteration=payload.get("current_iteration"),
                        current_phase=payload.get("phase"),
                        progress_detail=(
                            "%s %s/%s"
                            % (
                                payload.get("phase") or "iteration",
                                payload.get("current_iteration") or payload.get("completed_iterations") or 0,
                                payload.get("total_iterations") or "?",
                            )
                        ),
                    )
                if payload.get("message"):
                    _emit_progress(emit_progress, str(payload["message"]))

            execution = adapter.run_deployment_profile(request, profile_id, progress_callback=_on_deployment_progress)
            if readiness is not None:
                # Recorded only: may mark this timing unverified in progress.json, never changes the result record.
                readiness_gate("after_measurement", readiness_policy.SPEED, readiness_policy.AFTER, profile=profile_id)
            record = _build_result_record(
                bundle_id=bundle_id,
                request=request,
                ontology=ontology,
                environment=environment,
                adapter_version=adapter_version,
                runtime_metadata=runtime_metadata,
                capability=capability_execution,
                fidelity=fidelity_execution,
                deployment=execution.metrics,
                deployment_profile=profile_id,
                started_at=started_at,
                completed_at=utcnow_iso(),
            )
            result_records.append(record)
            result_path = os.path.join(output_dir, "results", "%s.json" % profile_id)
            _write_evidence(result_path, record)
            relative_result_path = os.path.relpath(result_path, output_dir)
            result_paths.append(relative_result_path)
            mark_profile_completed(output_dir, progress, profile_id, relative_result_path, record["result_id"])
            if execution.artifacts:
                deployment_artifacts[profile_id] = {
                    "metrics": execution.metrics,
                    "artifacts": execution.artifacts,
                }
            else:
                deployment_artifacts[profile_id] = execution.metrics

        # Every profile is recorded; later failures belong to finalization and must not demote the last profile.
        current_stage = "finalization"
        current_detail = "runtime_receipt" if runtime_lock else None
        runtime_receipt = finalize_runtime_receipt(runtime_lock) if runtime_lock else None
        current_detail = None
        if runtime_receipt:
            request.runtime_receipt = runtime_receipt_summary(runtime_receipt)
            for record, relative_path in zip(result_records, result_paths):
                record["execution"]["runtime_receipt"] = deepcopy(request.runtime_receipt)
                record["verification"]["backend_version_pinned"] = True
                _write_evidence(os.path.join(output_dir, relative_path), record)

        _emit_progress(emit_progress, "Writing bundle artifacts...")
        write_json(os.path.join(output_dir, "artifacts", "environment.json"), environment)
        write_json(os.path.join(output_dir, "artifacts", "ontology.json"), ontology)
        _write_evidence(os.path.join(output_dir, "artifacts", "deployment_metrics.json"), deployment_artifacts)
        if resolved_artifact is not None:
            write_json(
                os.path.join(output_dir, "artifacts", "receipts", "artifact_resolution.json"),
                resolved_artifact.to_dict(),
            )
        if runtime_receipt is not None:
            write_json(
                os.path.join(output_dir, "artifacts", "receipts", "runtime_receipt.json"),
                runtime_receipt,
            )
        if capability_execution.status != "skipped":
            write_json(
                os.path.join(output_dir, "artifacts", "capability", "raw_results.json"),
                {
                    "use_case": capability_execution.use_case,
                    "suite_id": capability_execution.suite_id,
                    "benchmark_tier": capability_execution.benchmark_tier,
                    "components": capability_execution.components,
                    "score": capability_execution.score,
                    "component_scores": capability_execution.component_scores,
                    "benchmark_results": capability_execution.benchmark_results,
                    "artifacts": capability_execution.artifacts,
                    "status": capability_execution.status,
                },
            )
        if fidelity_execution.metrics or fidelity_execution.context or fidelity_execution.reason_codes:
            write_json(
                os.path.join(output_dir, "artifacts", "fidelity.json"),
                {
                    "state": fidelity_execution.state,
                    "reason_codes": list(fidelity_execution.reason_codes or []),
                    "context": dict(fidelity_execution.context or {}),
                    "metrics": dict(fidelity_execution.metrics or {}),
                    "artifacts": dict(fidelity_execution.artifacts or {}),
                },
            )
        write_json(
            os.path.join(output_dir, "provenance", "model_artifact.json"),
            {
                "model": request.model,
                "quant_artifact": request.quant_artifact,
                "quant_artifact_sha256": request.quant_artifact_sha256,
                "quant_artifact_filename": request.quant_artifact_filename,
                "quant_artifact_resolved_path": request.quant_artifact_resolved_path,
                "artifact_resolution": resolved_artifact.to_dict() if resolved_artifact else None,
            },
        )
        write_json(
            os.path.join(output_dir, "provenance", "backend_config.json"),
            {
                "backend": request.backend,
                "backend_version": adapter_version,
                **({"cuda_device_layout": native_cuda_devices.logical_layout(request)}
                   if native_cuda_devices.logical_layout(request) is not None else {}),
                "backend_flags": request.backend_flags,
                "generation_preset": request.generation_preset,
                "simulate": request.simulate,
                "runtime_metadata": _path_free_runtime_metadata(runtime_metadata),
            },
        )
        write_json(os.path.join(output_dir, "provenance", "hardware_snapshot.json"), environment)
        if request.run_config_id or request.run_config_source:
            write_json(
                os.path.join(output_dir, "provenance", "run_config.json"),
                {
                    "run_config_id": request.run_config_id,
                    "run_config_name": request.run_config_name,
                    "run_config_source": request.run_config_source,
                },
            )

        current_stage = "finalization"
        current_detail = None
        mark_stage_started(output_dir, progress, current_stage)

        manifest_files = {
            "results": result_paths,
            "environment": "artifacts/environment.json",
            "ontology": "artifacts/ontology.json",
            "deployment_metrics": "artifacts/deployment_metrics.json",
            "validation": "validation.json",
            "summary": "summary.json",
            "progress": "progress.json",
        }
        if resolved_artifact:
            manifest_files["artifact_resolution"] = "artifacts/receipts/artifact_resolution.json"
        if runtime_receipt is not None:
            manifest_files["runtime_receipt"] = "artifacts/receipts/runtime_receipt.json"
        if fidelity_execution.metrics or fidelity_execution.context or fidelity_execution.reason_codes:
            manifest_files["fidelity"] = "artifacts/fidelity.json"
        capability_summary_path = ((capability_execution.artifacts or {}).get("_summary") or {}).get("capability_summary_path")
        if capability_summary_path:
            manifest_files["capability_summary"] = os.path.relpath(capability_summary_path, output_dir)
        manifest = {
            "bundle_spec_version": "0.1-draft",
            "result_spec_version": "0.1-draft",
            "bundle_id": bundle_id,
            "created_at": utcnow_iso(),
            "runner": {"name": "infergrade", "version": __version__},
            "status": {
                "execution_status": "simulated" if request.simulate else "completed",
                "deployment_status": "simulated" if request.simulate else "completed",
                "capability_status": capability_execution.status,
                "fidelity_status": fidelity_execution.state,
                "validation_status": "pending",
            },
            "files": manifest_files,
        }
        _write_evidence(os.path.join(output_dir, "manifest.json"), manifest)
        validation = validate_bundle(output_dir)
        _write_evidence(os.path.join(output_dir, "validation.json"), validation.to_dict())
        final_validation = validate_bundle(output_dir)
        _write_evidence(os.path.join(output_dir, "validation.json"), final_validation.to_dict())
        selection_metadata = selection_metadata_for_request(request)
        summary = {
            "bundle_id": bundle_id,
            "result_count": len(result_records),
            "result_ids": [record["result_id"] for record in result_records],
            "deployment_profiles": [record["deployment"]["deployment_profile_id"] for record in result_records],
            "benchmark_selection": selection_metadata,
            "benchmark_scope": dict(selection_metadata.get("benchmark_scope") or {}),
            "benchmark_check_ids": list(selection_metadata.get("benchmark_check_ids") or []),
            "benchmark_subject_id": ontology["benchmark_subject"]["subject_id"],
            "checkpoint_name": ontology["checkpoint"]["checkpoint_name"],
            "model_family": ontology["model_family"]["family_name"],
            "artifact_uri": request.quant_artifact,
            "artifact_sha256": request.quant_artifact_sha256,
            "artifact_cache_hit": resolved_artifact.cache_hit if resolved_artifact else None,
            "use_cases": sorted(
                {
                    record.get("capability", {}).get("use_case")
                    for record in result_records
                    if record.get("capability", {}).get("use_case")
                }
            ),
            "verification_levels": sorted(
                {
                    record["verification"]["verification_level"]
                    for record in result_records
                }
            ),
            "local_comparison_grade_candidates": sorted(
                {
                    record["verification"]["local_comparison_grade_candidate"]
                    for record in result_records
                    if record["verification"].get("local_comparison_grade_candidate")
                }
            ),
            "fidelity_states": sorted(
                {
                    record.get("fidelity", {}).get("fidelity_state")
                    for record in result_records
                    if record.get("fidelity", {}).get("fidelity_state")
                }
            ),
            "run_config_id": request.run_config_id,
            "run_config_name": request.run_config_name,
            "simulated": request.simulate,
            "validation": final_validation.to_dict(),
        }
        if capability_summary_path:
            summary["capability_summary"] = os.path.relpath(capability_summary_path, output_dir)
        _write_evidence(os.path.join(output_dir, "summary.json"), summary)
        manifest["status"]["validation_status"] = "valid" if final_validation.valid else "invalid"
        manifest["files"]["report"] = "report.md"
        _write_evidence(os.path.join(output_dir, "manifest.json"), manifest)
        report_path = write_bundle_report(
            output_dir,
            manifest,
            summary,
            final_validation.to_dict(),
            result_records,
            capability_execution=capability_execution,
        )
        mark_stage_completed(output_dir, progress, current_stage, metadata={"result_count": len(result_records)})
        mark_completed(output_dir, progress, len(result_records))
        remove_capability_case_checkpoints(output_dir)
        _notify_completed(emit_progress, "Completed bundle %s" % bundle_id)
        return {
            "bundle_id": bundle_id,
            "output_dir": output_dir,
            "result_count": len(result_records),
            "summary_path": os.path.join(output_dir, "summary.json"),
            "progress_path": progress_path(output_dir),
            "report_path": report_path,
            "validation": final_validation.to_dict(),
        }
    except Exception as exc:
        mark_runtime_lock_failed(runtime_lock)
        clean_error(exc, download_credentials(download_address(request)))  # also for whoever started the run, and prints it
        said = cleaned(str(exc), download_credentials(download_address(request)))
        mark_failed(output_dir, progress, current_stage, current_detail, said)
        write_failure_report(output_dir, request, progress, said, stage=current_stage, detail=current_detail)
        raise
    finally:
        # A compatibility probe kept for capability handover must not outlive a
        # failed or interrupted run (the adapter releases it on normal paths).
        release_preflight_server = getattr(adapter, "release_preflight_server", None)
        if callable(release_preflight_server):
            release_preflight_server()
