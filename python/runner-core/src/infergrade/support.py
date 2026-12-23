"""Support export helpers for local operator debugging."""

import os
import re
from typing import Any, Dict, Optional

from infergrade import __version__
from infergrade.cuda import WINDOWS_CUDA_BINARY_SET, WINDOWS_CUDA_CLAIM_BOUNDARY, windows_cuda_preflight
from infergrade.environment import capture_environment
from infergrade.pairing import load_runner_profile
from infergrade.progress import load_progress
from infergrade.runtimes import selected_llama_cpp_runtime
from infergrade.utils import read_json, utcnow_iso, write_json


def build_support_export(run_dir: Optional[str] = None, execution_mode: Optional[str] = None) -> Dict[str, Any]:
    """Return a compact, secret-free support payload for a local runner session."""
    resolved_run_dir = os.path.abspath(os.path.expanduser(run_dir)) if run_dir else None
    progress = _run_diagnostics(load_progress(resolved_run_dir)) if resolved_run_dir else None
    detected_mode = (
        execution_mode
        or (progress or {}).get("request_context", {}).get("execution_mode")
        or "local_container"
    )
    environment = _redact_support_payload(capture_environment(detected_mode))
    payload = {
        "export_kind": "infergrade_runner_support_v1",
        "generated_at": utcnow_iso(),
        "runner_version": __version__,
        "secrets_excluded": True,
        "runner_profile_path": "[redacted]",
        "runner_profile": _sanitized_runner_profile(load_runner_profile()),
        "environment": environment,
        "cuda": _redact_support_payload(_cuda_support_payload(detected_mode, environment)),
        "run_dir": "[redacted]" if resolved_run_dir else None,
        "progress": progress,
        "manifest": _read_json_if_present(resolved_run_dir, "manifest.json"),
        "summary": _read_json_if_present(resolved_run_dir, "summary.json"),
        "validation": _read_json_if_present(resolved_run_dir, "validation.json"),
        "captured_environment": _read_json_if_present(resolved_run_dir, "artifacts", "environment.json"),
        "artifact_receipt": _read_json_if_present(resolved_run_dir, "artifacts", "receipts", "quant_artifact_resolution.json"),
        "files_present": _support_file_presence(resolved_run_dir),
    }
    return payload


def write_support_export(output_path: str, run_dir: Optional[str] = None, execution_mode: Optional[str] = None) -> str:
    """Write a support export to disk and return the normalized path."""
    resolved_output = os.path.abspath(os.path.expanduser(output_path))
    write_json(resolved_output, build_support_export(run_dir=run_dir, execution_mode=execution_mode))
    return resolved_output


def _cuda_support_payload(execution_mode: str, environment: Dict[str, Any]) -> Dict[str, Any]:
    """Return CUDA preflight context when a support export has CUDA signals."""
    cuda_signal_reason = _cuda_signal_reason(environment)
    if not cuda_signal_reason:
        return {
            "included": False,
            "reason": "no_cuda_signal",
            "claim_boundary": WINDOWS_CUDA_CLAIM_BOUNDARY,
        }
    runtime_path = _cuda_runtime_binary_path()
    preflight = windows_cuda_preflight(
        runtime_binary_path=runtime_path,
        cuda_major=_cuda_major_from_environment(environment),
        platform_snapshot=_platform_snapshot_from_environment(environment),
    )
    return {
        "included": True,
        "reason": cuda_signal_reason,
        "execution_mode": execution_mode,
        "claim_boundary": WINDOWS_CUDA_CLAIM_BOUNDARY,
        # Raw probes repeat local paths, version output and exception text.
        # Keep them in the operator preflight only.
        "summary": _cuda_support_summary(preflight),
    }


def _cuda_support_summary(preflight: Dict[str, Any]) -> Dict[str, Any]:
    selector = preflight.get("selector") or {}
    compatibility = selector.get("compatibility") or {}
    platform = selector.get("platform") or {}
    accelerator = selector.get("accelerator") or {}
    driver = selector.get("driver") or {}
    delivery = selector.get("delivery") or {}
    delivery_gate = delivery.get("runtime_delivery_gate") or {}
    binary = selector.get("binary") or {}
    fingerprint = binary.get("fingerprint") or {}
    selected_gpu = preflight.get("selected_gpu") or {}
    return {
        "status": compatibility.get("status") or "unknown",
        "reason_codes": list(compatibility.get("reason_codes") or []),
        "gpu_count": preflight.get("gpu_count"),
        "platform": {
            "system": platform.get("system"),
            "arch": platform.get("arch"),
            "version": platform.get("version"),
        },
        "gpu": {
            "model": accelerator.get("model"),
            "vram_bytes": accelerator.get("vram_bytes"),
            "compute_capability": accelerator.get("compute_capability"),
            "selected_position": selected_gpu.get("position"),
            "candidate_count": selected_gpu.get("count"),
        },
        "driver": {
            "version": driver.get("version"),
            "minimum_required": driver.get("minimum_required"),
            "cuda_major": driver.get("cuda_major"),
        },
        "runtime": {
            "source": delivery.get("source"),
            "binary_set": delivery.get("binary_set"),
            "binary_path_present": bool(binary.get("path")),
            "version_output_present": bool(binary.get("version_output")),
            "fingerprint_status": fingerprint.get("status"),
            "sha256": fingerprint.get("sha256"),
            "size_bytes": fingerprint.get("size_bytes"),
            "delivery_gate": {
                "status": delivery_gate.get("status"),
                "mode": delivery_gate.get("mode"),
                "managed_download_available": delivery_gate.get("managed_download_available"),
                "pinned_manifest_available": delivery_gate.get("pinned_manifest_available"),
                "checksum_verification_available": delivery_gate.get("checksum_verification_available"),
                "candidate_release": {
                    key: value for key, value in (delivery_gate.get("candidate_release") or {}).items()
                    if key in ("project", "tag", "selected_at")
                },
                "candidate_artifacts": [
                    {
                        "name": item.get("name"),
                        "role": item.get("role"),
                        "sha256": item.get("sha256"),
                        "required": item.get("required"),
                    }
                    for item in list(delivery_gate.get("candidate_artifacts") or [])
                    if isinstance(item, dict) and item.get("name")
                ],
                "candidate_review": _cuda_support_candidate_review(delivery_gate.get("candidate_review")),
                "reason_codes": list(delivery_gate.get("reason_codes") or []),
                "required_step": delivery_gate.get("required_step"),
            },
        },
        "next_action": preflight.get("next_action"),
        "proof_gate": _cuda_support_proof_gate(preflight.get("proof_gate")),
    }


def _cuda_support_candidate_review(candidate_review: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    candidate_review = dict(candidate_review or {})
    checks = [
        item
        for item in list(candidate_review.get("checks") or [])
        if isinstance(item, dict) and item.get("id")
    ]
    return {
        "status": candidate_review.get("status") or "blocked",
        "status_reason": candidate_review.get("status_reason") or "candidate_review_not_complete",
        "checks": [
            {
                "id": item.get("id"),
                "status": item.get("status"),
                "evidence": item.get("evidence"),
            }
            for item in checks
        ],
    }


def _cuda_support_proof_gate(proof_gate: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    proof_gate = dict(proof_gate or {})
    required_steps = [
        item
        for item in list(proof_gate.get("required_steps") or [])
        if isinstance(item, dict) and item.get("id")
    ]
    return {
        "status": proof_gate.get("status") or "blocked",
        "reason_code": proof_gate.get("reason_code") or "full_loop_not_proven",
        "required_step_ids": [item.get("id") for item in required_steps],
        "required_steps": [
            {
                "id": item.get("id"),
                "label": item.get("label"),
                "evidence": item.get("evidence"),
            }
            for item in required_steps
        ],
    }


def _environment_suggests_cuda(environment: Dict[str, Any]) -> bool:
    return bool(_cuda_signal_reason(environment))


def _cuda_signal_reason(environment: Dict[str, Any]) -> Optional[str]:
    if (
        environment.get("hardware_class") == "nvidia_gpu"
        or environment.get("accelerator_vendor") == "nvidia"
        or environment.get("accelerator_api") == "cuda"
    ):
        return "nvidia_cuda_environment"
    if os.environ.get("INFERGRADE_LLAMA_CPP_CUDA_CLI"):
        return "cuda_runtime_env_var"
    if _selected_cuda_runtime_cli_path():
        return "selected_cuda_runtime"
    return None


def _cuda_runtime_binary_path() -> Optional[str]:
    return os.environ.get("INFERGRADE_LLAMA_CPP_CUDA_CLI") or _selected_cuda_runtime_cli_path()


def _selected_cuda_runtime_cli_path() -> Optional[str]:
    selection = selected_llama_cpp_runtime() or {}
    if selection.get("binary_set") != WINDOWS_CUDA_BINARY_SET:
        return None
    binaries = selection.get("binaries") or {}
    path = binaries.get("cli")
    return str(path) if path else None


def _cuda_major_from_environment(environment: Dict[str, Any]) -> str:
    cuda_version = ((environment.get("driver_versions") or {}).get("cuda") or "").strip()
    return cuda_version.split(".", 1)[0] if cuda_version else "12"


def _platform_snapshot_from_environment(environment: Dict[str, Any]) -> Dict[str, str]:
    os_label = str(environment.get("os") or "").lower()
    system = os_label.split("-", 1)[0] if os_label else None
    if system == "win32":
        system = "windows"
    return {
        "system": system or "unknown",
        "arch": str(environment.get("cpu_architecture") or "unknown").lower(),
        "version": str(environment.get("os") or "") or None,
    }


def _sanitized_runner_profile(profile: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not profile:
        return None
    sanitized = dict(profile)
    if sanitized.get("access_token"):
        sanitized["access_token_present"] = True
        sanitized.pop("access_token", None)
    return _run_diagnostics(sanitized)


def _read_json_if_present(base_path: Optional[str], *parts: str) -> Optional[Dict[str, Any]]:
    if not base_path:
        return None
    path = os.path.join(base_path, *parts)
    if not os.path.exists(path):
        return None
    try:
        return _run_diagnostics(read_json(path))
    except Exception:
        return {"error": "unreadable support file"}


def _support_file_presence(run_dir: Optional[str]) -> Dict[str, bool]:
    if not run_dir:
        return {}
    expected = {
        "progress_json": ("progress.json",),
        "manifest_json": ("manifest.json",),
        "summary_json": ("summary.json",),
        "validation_json": ("validation.json",),
        "captured_environment": ("artifacts", "environment.json"),
        "artifact_receipt": ("artifacts", "receipts", "quant_artifact_resolution.json"),
    }
    return {
        key: os.path.exists(os.path.join(run_dir, *relative_parts))
        for key, relative_parts in expected.items()
    }


_SENSITIVE_KEY_MARKERS = (
    "access_token",
    "api_token",
    "authorization",
    "bearer",
    "completion_text",
    "cookie",
    "credential",
    "hf_token",
    "huggingface_token",
    "model_output",
    "output_text",
    "pair_code",
    "pairing_code",
    "password",
    "prompt",
    "raw_output",
    "raw_outputs",
    "secret",
    "signed_url",
    "token",
)

_SENSITIVE_URL_MARKERS = (
    "x-amz-signature=",
    "x-amz-credential=",
    "x-goog-signature=",
    "signature=",
    "signed=",
    "token=",
)


def _run_diagnostics(record: Any, depth: int = 0) -> Dict[str, Any]:
    """Project stored run data onto diagnostic fields. Never copy arbitrary text."""
    if depth > 4 or not isinstance(record, dict):
        return {}
    result = {}
    for key, value in record.items():
        if key in ("request_context", "nested") and isinstance(value, dict):
            result[key] = _run_diagnostics(value, depth + 1)
        elif key == "artifacts" and isinstance(value, list):
            result[key] = [_run_diagnostics(item, depth + 1) for item in value[:30]]
        elif key in ("prompt_tokens", "completion_tokens", "progress_percent") and type(value) is int:
            result[key] = value
        elif key == "access_token_present" and isinstance(value, bool):
            result[key] = value
        elif key in ("safe_id", "safe_detail", "bundle_id", "run_id", "status", "execution_mode",
                     "hardware_class", "current_stage", "progress") and isinstance(value, str):
            result[key] = value if re.fullmatch(r"[a-z0-9_.-]{1,96}", value) else "[redacted]"
        elif key in ("token_expires_at", "pair_code", "signed_url", "raw_outputs",
                     "prompt", "completion_text", "download_url"):
            result[key] = "[redacted]"
    return result


def _redact_support_payload(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: Dict[str, Any] = {}
        for key, item in value.items():
            if str(key).endswith("_present") and isinstance(item, bool):
                redacted[key] = item
            elif _support_key_is_sensitive(str(key)):
                redacted[key] = "[redacted]"
            else:
                redacted[key] = _redact_support_payload(item)
        return redacted
    if isinstance(value, list):
        return [_redact_support_payload(item) for item in value]
    if isinstance(value, str) and _support_value_is_sensitive(value):
        return "[redacted]"
    return value


def _support_key_is_sensitive(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    if normalized.replace("_", "") in {"pairingcode", "paircode", "rawoutputs", "rawoutput", "messages", "content", "completiontext"}:
        return True
    return any(marker in normalized for marker in _SENSITIVE_KEY_MARKERS)


def _support_value_is_sensitive(value: str) -> bool:
    normalized = value.lower()
    if re.search(r"\b(?:cookie|authorization)\s*:", normalized):
        return True
    if "http://" not in normalized and "https://" not in normalized:
        return False
    return any(marker in normalized for marker in _SENSITIVE_URL_MARKERS)
