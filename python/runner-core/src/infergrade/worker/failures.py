"""Map preflight reports and execution exceptions to Hub recovery instructions."""

import re
from typing import Any, Dict, Optional

from infergrade.transport import RunBundleUploadError


def interrupted_failure() -> Dict[str, Any]:
    """Report an interruption without assuming whether Hub accepted the result."""
    return {
        "error_code": "runner_interrupted",
        "message": "Runner was interrupted before it could confirm completion.",
        "recovery": [
            {
                "label": "Check the run in Hub",
                "detail": "If Hub offers a retry, Runner may reuse completed stages.",
            },
        ],
        "details": {"interruption": "keyboard_interrupt"},
    }


def doctor_failure_message(report: Dict[str, Any]) -> str:
    """Condense a doctor report into a short worker-facing failure reason."""
    failing_checks = [item for item in report.get("checks", []) if item.get("status") == "error"]
    if not failing_checks:
        return "Preflight failed."
    labels = ["%s (%s)" % (item.get("id"), item.get("message")) for item in failing_checks[:3]]
    if len(failing_checks) > 3:
        labels.append("and %d more" % (len(failing_checks) - 3))
    return "Preflight failed: %s." % "; ".join(labels)


def _specialized_runtime_requirement(message: str) -> Optional[Dict[str, str]]:
    match = re.search(
        r"requires exact runtime target '([^']+)' \(runtime build ([0-9a-f]{64})\)",
        str(message or ""),
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    return {
        "target_name": match.group(1),
        "runtime_build_id": match.group(2).lower(),
    }


def classify_worker_failure(exc: Exception, doctor_report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Normalize common first-user-path failures into actionable error codes."""
    if doctor_report and not doctor_report.get("ok"):
        return _classify_doctor_failure(doctor_report)
    if isinstance(exc, RunBundleUploadError):
        return {
            "error_code": "bundle_upload_failed",
            "message": str(exc),
            "recovery": [
                {
                    "label": "Check the run in Hub",
                    "detail": "Keep any local output and check Progress & events in Runs before retrying.",
                },
            ],
            "details": {"http_status": exc.status},
        }
    message = str(exc)
    lowered = message.lower()
    required_runtime = _specialized_runtime_requirement(message)
    if required_runtime is not None:
        return {
            "error_code": "specialized_runtime_required",
            "message": "This exact model needs a reviewed specialized runtime. Install it from the Runner prompt, then retry the run.",
            "recovery": [
                {"label": "Install the reviewed runtime", "detail": "Use the install action shown by Desktop Runner; the signed catalog pins the exact build."},
                {"label": "Retry from Hub", "detail": "After installation, retry the failed run from the Runs page."},
            ],
            "details": {
                "raw_error": message,
                "required_runtime": required_runtime,
            },
        }
    if "no valid exact-artifact compatibility assertion" in lowered:
        return {
            "error_code": "specialized_artifact_unsupported",
            "message": "InferGrade has no reviewed runtime for this exact specialized GGUF. Choose the reviewed alternative in Hub instead of guessing a runtime.",
            "recovery": [
                {"label": "Choose the reviewed artifact", "detail": "Return to Build in Hub and use the reviewed alternative offered for this model family."},
            ],
            "details": {"raw_error": message},
        }
    if (
        "curl failed while downloading" in lowered
        or "quant artifact does not exist" in lowered
        or "sha256 mismatch" in lowered
        or "http get" in lowered
        or "http error" in lowered
        or any("http %s" % status in lowered for status in (403, 404, 429, 500, 502, 503, 504))
    ):
        return {
            "error_code": "artifact_download_failed",
            "message": "Artifact download failed: verify the artifact reference and reconnect Hugging Face if access is required.",
            "recovery": [
                {"label": "Check the artifact reference", "detail": "Confirm the Hugging Face path and quant filename are still valid."},
                {"label": "Reconnect Hugging Face if needed", "detail": "Private or gated artifacts need valid access before retrying."},
            ],
            "details": {"raw_error": message},
        }
    if "pull access denied" in lowered or "unable to find image" in lowered or "docker: error response from daemon" in lowered:
        return {
            "error_code": "missing_runtime_image",
            "message": "A required runtime image is missing locally. Build or pull it, then retry the run.",
            "recovery": [
                {"label": "Install the runtime image", "detail": "Use infergrade install-images for the missing image before retrying."},
                {"label": "Restart the listener", "detail": "A rebuilt listener image ensures the next claim sees the new runtime image."},
            ],
            "details": {"raw_error": message},
        }
    if "missing or invalid api token" in lowered or "run token is not valid" in lowered:
        return {
            "error_code": "auth_mismatch",
            "message": "Runner authentication failed. Refresh the paired runner profile or mint a fresh run token before retrying.",
            "recovery": [
                {"label": "Re-pair the runner or refresh the run token", "detail": "Stale tokens are a common first-user-path failure and are safe to rotate."},
            ],
            "details": {"raw_error": message},
        }
    if "no space left on device" in lowered or "path is not writable" in lowered or "insufficient free disk space" in lowered:
        return {
            "error_code": "insufficient_disk",
            "message": "The runner could not write to the output or cache path. Free space or change the path, then retry.",
            "recovery": [
                {"label": "Free space or choose a different path", "detail": "Artifact cache and bundle output both need writable disk."},
            ],
            "details": {"raw_error": message},
        }
    if "output directory already contains infergrade state" in lowered or "cannot resume" in lowered:
        return {
            "error_code": "output_path_conflict",
            "message": "The output path already contains conflicting InferGrade state. Resume the existing run or choose a fresh output path.",
            "recovery": [
                {"label": "Resume the interrupted run", "detail": "If you intend to continue the same run, retry with resume."},
                {"label": "Use a clean output path", "detail": "New runs should avoid reusing partially-populated bundle directories."},
            ],
            "details": {"raw_error": message},
        }
    if "contract version does not match" in lowered:
        return {
            "error_code": "contract_mismatch",
            "message": "Runner contract version does not match the Hub. Update to the pinned release lane before retrying.",
            "recovery": [
                {"label": "Update the runner", "detail": "Install or pull the Hub's pinned runner release before retrying."},
            ],
            "details": {"raw_error": message},
        }
    return {
        "error_code": "worker_execution_failed",
        "message": message,
        "recovery": [
            {"label": "Inspect the local progress and event timeline", "detail": "If the cause is not obvious, export support details and share them with the maintainer."},
        ],
        "details": {"raw_error": message},
    }


def _classify_doctor_failure(report: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a failed doctor report into one operator-facing recovery summary."""
    failing_checks = [item for item in report.get("checks", []) if item.get("status") == "error"]
    primary = failing_checks[0] if failing_checks else {}
    check_id = str(primary.get("id") or "")
    details = dict(primary.get("details") or {})
    message = primary.get("message") or doctor_failure_message(report)
    if check_id in {"docker_cli", "docker_daemon", "backend_image"} or check_id.startswith("capability_image_"):
        suggested = details.get("suggested_command") or "infergrade install-images"
        return {
            "error_code": "missing_runtime_image",
            "message": "Preflight failed because the local runtime image or container runtime is not ready.",
            "recovery": [
                {"label": "Prepare the runtime image", "detail": "Run %s, then restart the listener before retrying." % suggested},
            ],
            "details": {"failed_check": primary},
        }
    if check_id == "api_health":
        return {
            "error_code": "auth_mismatch",
            "message": "Preflight could not reach the Hub API. Confirm the API URL and token, then retry.",
            "recovery": [
                {"label": "Verify Hub reachability", "detail": "Make sure the paired runner can still reach the configured API URL."},
            ],
            "details": {"failed_check": primary},
        }
    if check_id == "artifact_cache_dir":
        return {
            "error_code": "insufficient_disk",
            "message": "Preflight found an unwritable or full artifact cache path.",
            "recovery": [
                {"label": "Free space or choose a different cache path", "detail": "Artifact downloads need a writable cache with enough free disk before retrying."},
            ],
            "details": {"failed_check": primary},
        }
    if check_id == "quant_artifact":
        return {
            "error_code": "artifact_download_failed",
            "message": "Preflight could not prepare the requested artifact.",
            "recovery": [
                {"label": "Fix the artifact reference", "detail": "Check the artifact URI, local file path, and Hugging Face access before retrying."},
            ],
            "details": {"failed_check": primary},
        }
    if check_id in {"output_dir"}:
        return {
            "error_code": "insufficient_disk",
            "message": "Preflight found an unwritable or full output path.",
            "recovery": [
                {"label": "Choose a writable output path", "detail": "Free space or point the run at a different writable directory."},
            ],
            "details": {"failed_check": primary},
        }
    if check_id in {"llama_cli_native", "llama_server_native"} and details.get("source") == "managed_runtime":
        failed_check = {
            "id": check_id,
            "status": "error",
            "message": message,
            "details": {"source": "managed_runtime"},
        }
        return {
            "error_code": "runtime_selection_stale",
            "message": "The saved llama.cpp runtime is no longer available. Runner can repair the selection and retry this benchmark.",
            "recovery": [
                {
                    "label": "Repair the saved runtime",
                    "detail": "Use the Runner repair action to reinstall the exact reviewed build when possible, or the pinned managed fallback.",
                },
            ],
            "details": {"failed_check": failed_check},
        }
    if check_id in {"llama_cli_native", "llama_server_native"}:
        failed_check = {
            "id": check_id,
            "status": "error",
            "message": message,
            "details": {"source": str(details.get("source") or "unknown")},
        }
        return {
            "error_code": "native_runtime_missing",
            "message": "A runnable llama.cpp installation is required before this local benchmark can start.",
            "recovery": [
                {
                    "label": "Install the managed runtime",
                    "detail": "Use the Runner repair action to install the pinned managed build, then retry this benchmark.",
                },
            ],
            "details": {"failed_check": failed_check},
        }
    if check_id in {"apple_silicon_local_container", "native_backend_support"}:
        return {
            "error_code": "worker_execution_failed",
            "message": message,
            "recovery": [
                {"label": "Use the recommended local execution path", "detail": "Apple Silicon local llama.cpp runs should use local_native with the required native binaries installed."},
            ],
            "details": {"failed_check": primary},
        }
    return {
        "error_code": "worker_execution_failed",
        "message": doctor_failure_message(report),
        "recovery": [
            {"label": "Review the failed preflight checks", "detail": "The doctor output names the first blocking dependency and should be fixed before retrying."},
        ],
        "details": {"failed_checks": failing_checks[:5]},
    }
