"""Worker loop for claiming and executing InferGrade run jobs."""

import contextlib
import json
import os
import re
import socket
import time
from typing import Any, Callable, Dict, Optional, Tuple

from infergrade import __version__
from infergrade.admission import admission_heartbeat_metadata, claim_admission
from infergrade.cache_control import cache_read_lease, request_cache_lease
from infergrade.cuda_device_policy import policy_heartbeat_metadata
from infergrade.cuda_job_choices import apply_job_choice, heartbeat_metadata as choice_heartbeat_metadata
from infergrade.doctor import collect_runner_diagnostics, run_doctor
from infergrade.pairing import load_runner_profile
from infergrade.paths import resolve_worker_output_dir
from infergrade.progress import lifecycle_timing_snapshot, load_progress
from infergrade.run_configs import request_from_run_config_document
from infergrade.runner import run_infergrade
from infergrade.transport import (
    RunnerTokenInvalidError,
    claim_run_job,
    complete_run_job,
    fail_run_job,
    fetch_run_config,
    heartbeat_runner,
    heartbeat_run_job,
    register_runner,
    upload_run_bundle,
)

def _machine_metadata(metadata=None):
    return choice_heartbeat_metadata(policy_heartbeat_metadata(admission_heartbeat_metadata(metadata)))


DESKTOP_EVENT_ENV = "INFERGRADE_DESKTOP_EVENTS"
DESKTOP_EVENT_PREFIX = "INFERGRADE_DESKTOP_EVENT "
_PROGRESS_HEARTBEAT_INTERVAL_SECONDS = 10.0
_DESKTOP_EVENT_SENSITIVE_KEY_MARKERS = (
    "access_token",
    "api_token",
    "authorization",
    "bearer",
    "credential",
    "pair_code",
    "pairing_code",
    "password",
    "secret",
    "signed_url",
    "token",
)
_DESKTOP_EVENT_SECRET_PATTERNS = (
    (re.compile(r"\bqbhr_[^\s\"']+", re.IGNORECASE), "qbhr_[redacted]"),
    (re.compile(r"\bigrt_[^\s\"']+", re.IGNORECASE), "igrt_[redacted]"),
    (re.compile(r"\bigrp_[^\s\"']+", re.IGNORECASE), "igrp_[redacted]"),
    (re.compile(r"\bIGRP-[A-Za-z0-9-]+"), "IGRP-[redacted]"),
    (re.compile(r"\bBearer\s+[^\s\"']+", re.IGNORECASE), "Bearer [redacted]"),
    (re.compile(r"([?&](?:token|signature|signed|x-amz-signature|x-goog-signature)=)[^&\s\"']+", re.IGNORECASE), r"\1[redacted]"),
)


def _desktop_event_key_is_sensitive(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    if normalized.endswith("_present"):
        return False
    return any(marker in normalized for marker in _DESKTOP_EVENT_SENSITIVE_KEY_MARKERS)


def _redact_desktop_event_text(value: str) -> str:
    redacted = value
    for pattern, replacement in _DESKTOP_EVENT_SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _redact_desktop_event_payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[redacted]" if _desktop_event_key_is_sensitive(str(key)) else _redact_desktop_event_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_desktop_event_payload(item) for item in value]
    if isinstance(value, str):
        return _redact_desktop_event_text(value)
    return value


def _emit_desktop_event(emit_progress: Optional[Callable[[str], None]], event_type: str, **payload: Any) -> None:
    """Emit structured Desktop Runner progress only when the desktop app asked for it."""
    if not emit_progress or os.environ.get(DESKTOP_EVENT_ENV) != "1":
        return
    safe_payload = {"type": event_type}
    safe_payload.update(
        {
            key: _redact_desktop_event_payload(value)
            for key, value in payload.items()
            if value is not None
        }
    )
    emit_progress(DESKTOP_EVENT_PREFIX + json.dumps(safe_payload, sort_keys=True))


@cache_read_lease
def execute_run_job(
    api_url: str,
    run_job: Dict[str, Any],
    worker_id: str,
    api_token: str = None,
    run_token: str = None,
    simulate: bool = False,
    hostname: str = None,
    provider_id: str = None,
    instance_type_id: str = None,
    emit_progress: Optional[Callable[[str], None]] = None,
    runner_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute one claimed run job and report lifecycle state back to the API."""
    run_id = run_job["run_id"]

    def _runner_heartbeat(status: str, current_run_id: str = None, message: str = None) -> None:
        if not api_token:
            return
        heartbeat_runner(
            api_url,
            runner_id=worker_id,
            api_token=api_token,
            status=status,
            current_run_id=current_run_id,
            hostname=hostname or socket.gethostname(),
            provider_id=provider_id,
            instance_type_id=instance_type_id,
            metadata=_machine_metadata({"message": message} if message else None),
            environment=(runner_snapshot or {}).get("environment"),
            contract=(runner_snapshot or {}).get("contract"),
            diagnostics=(runner_snapshot or {}).get("diagnostics"),
        )

    request_leases = contextlib.ExitStack()
    doctor_report = None
    progress_reporting_warning_emitted = False
    last_hub_progress_at = 0.0
    last_hub_progress_key = None
    worker_started_monotonic = time.perf_counter()
    request = None
    preflight_seconds = None
    preflight_status = None
    upload_seconds = None
    upload_status = None

    def _lifecycle_timing() -> Optional[Dict[str, Any]]:
        output_dir = getattr(request, "output_dir", None)
        if not output_dir:
            return None
        progress_payload = load_progress(output_dir) or {}
        if not progress_payload and preflight_seconds is None:
            return None
        return lifecycle_timing_snapshot(
            progress_payload,
            preflight_seconds=preflight_seconds,
            preflight_status=preflight_status,
            upload_seconds=upload_seconds,
            upload_status=upload_status,
            worker_wall_seconds=time.perf_counter() - worker_started_monotonic,
        )

    try:
        _emit_desktop_event(
            emit_progress,
            "assignment_update",
            phase="Preparing",
            run_id=run_id,
            description="Hub assigned work to this Runner. Fetching run configuration.",
            progress=8,
            check_name="Fetch run config",
        )
        _runner_heartbeat("busy", current_run_id=run_id, message="Fetching run config.")
        heartbeat_run_job(api_url, run_id, worker_id, stage="fetch_run_config", message="Fetching run config.", api_token=api_token, run_token=run_token)
        payload = fetch_run_config(api_url, run_job["run_config_id"], api_token=api_token)
        request = request_from_run_config_document(payload, simulate=simulate)
        request.output_dir = resolve_worker_output_dir(run_job.get("output_dir"), run_id)
        request.resume = True
        if run_job.get("execution_mode"):
            request.execution_mode = run_job["execution_mode"]
        if request.execution_mode == "local_container":
            host_artifact_cache_dir = os.environ.get("INFERGRADE_HOST_ARTIFACT_CACHE_DIR")
            if host_artifact_cache_dir:
                request.quant_artifact_cache_dir = host_artifact_cache_dir
        cloud = run_job.get("cloud") or {}
        if cloud.get("provider_id"):
            request.cloud_provider = cloud.get("provider_id")
        if cloud.get("instance_type_id"):
            request.cloud_instance_type = cloud.get("instance_type_id")
        apply_job_choice(request, run_job)
        request_leases.enter_context(request_cache_lease(request))
        heartbeat_run_job(
            api_url,
            run_id,
            worker_id,
            stage="preflight",
            message="Running local preflight checks.",
            progress_percent=5.0,
            api_token=api_token,
            run_token=run_token,
        )
        _emit_desktop_event(
            emit_progress,
            "assignment_update",
            phase="Preparing",
            run_id=run_id,
            description="Checking local runtime readiness before execution.",
            progress=12,
            check_name="Local preflight",
        )
        preflight_started_monotonic = time.perf_counter()
        preflight_status = "running"
        try:
            doctor_report = run_doctor(request=request, api_url=api_url)
        except Exception:
            preflight_status = "failed"
            raise
        finally:
            preflight_seconds = time.perf_counter() - preflight_started_monotonic
        if not doctor_report.get("ok"):
            preflight_status = "failed"
            raise RuntimeError(_doctor_failure_message(doctor_report))
        preflight_status = "completed"
        heartbeat_run_job(
            api_url,
            run_id,
            worker_id,
            stage="preflight_complete",
            detail=(
                "Hub reachability, runtime executables, reviewed artifact reference and size, disk, and required images "
                "are ready. Exact artifact bytes, immutable runtime binding, and model load remain pending."
            ),
            message="Non-executing run preflight passed.",
            progress_percent=8.0,
            api_token=api_token,
            run_token=run_token,
        )
        _emit_desktop_event(
            emit_progress,
            "assignment_update",
            phase="Preparing",
            run_id=run_id,
            description=(
                "Run config and non-executing readiness checks passed. Exact artifact constraints, immutable runtime "
                "binding, and model load remain pending."
            ),
            progress=16,
            check_name="Claim-bound checks pending",
            preflight={"stage": "non_executing", "status": "passed"},
        )

        def _emit(message: str) -> None:
            nonlocal last_hub_progress_at, last_hub_progress_key, progress_reporting_warning_emitted
            reporting_failed = False

            if emit_progress:
                try:
                    emit_progress(message)
                except Exception:
                    reporting_failed = True
            try:
                stage, detail, desktop_detail, progress_percent = _runtime_progress_update(request.output_dir)
            except Exception:
                reporting_failed = True
                stage, detail, desktop_detail, progress_percent = None, None, None, None
            try:
                projection = _desktop_progress_projection(
                    stage,
                    message,
                    execution_mode=request.execution_mode,
                    simulate=request.simulate,
                )
                _emit_desktop_event(
                    emit_progress,
                    "assignment_update",
                    phase=projection["phase"],
                    run_id=run_id,
                    description=projection["description"],
                    progress=progress_percent,
                    check_name=projection.get("check_name") or desktop_detail or detail or stage or message,
                    preflight=projection.get("preflight"),
                    lifecycle_timing=_lifecycle_timing(),
                )
            except Exception:
                reporting_failed = True

            now = time.monotonic()
            progress_key = (stage, detail)
            lifecycle_message = any(
                token in str(message or "").lower()
                for token in (" started", " completed", " failed", "writing bundle")
            )
            should_report_to_hub = (
                progress_key != last_hub_progress_key
                or now - last_hub_progress_at >= _PROGRESS_HEARTBEAT_INTERVAL_SECONDS
                or lifecycle_message
            )
            if should_report_to_hub:
                try:
                    _runner_heartbeat("busy", current_run_id=run_id, message=message)
                except Exception:
                    reporting_failed = True
                try:
                    heartbeat_run_job(
                        api_url,
                        run_id,
                        worker_id,
                        stage=stage,
                        detail=detail,
                        message=message,
                        progress_percent=progress_percent,
                        lifecycle_timing=_lifecycle_timing(),
                        api_token=api_token,
                        run_token=run_token,
                    )
                except Exception:
                    reporting_failed = True
                last_hub_progress_at = now
                last_hub_progress_key = progress_key

            # Hub heartbeats and Desktop event delivery are observability side
            # channels. A transient failure must never invalidate benchmark work.
            if reporting_failed and emit_progress and not progress_reporting_warning_emitted:
                progress_reporting_warning_emitted = True
                try:
                    emit_progress("Progress reporting is temporarily unavailable; benchmark execution continues.")
                except Exception:
                    pass

        result = run_infergrade(request, emit_progress=_emit)
        upload_status = "running"
        _emit_desktop_event(
            emit_progress,
            "assignment_update",
            phase="Uploading",
            run_id=run_id,
            description="Execution finished. Uploading the result bundle to Hub.",
            progress=95,
            check_name="Upload result bundle",
            lifecycle_timing=_lifecycle_timing(),
        )
        heartbeat_run_job(
            api_url,
            run_id,
            worker_id,
            stage="upload",
            message="Uploading completed bundle.",
            progress_percent=95.0,
            lifecycle_timing=_lifecycle_timing(),
            api_token=api_token,
            run_token=run_token,
        )
        upload_started_monotonic = time.perf_counter()
        try:
            upload = upload_run_bundle(result["output_dir"], api_url, run_id=run_id, run_token=run_token, api_token=api_token)
        except Exception:
            upload_status = "failed"
            raise
        finally:
            upload_seconds = time.perf_counter() - upload_started_monotonic
        upload_status = "completed"
        completed = complete_run_job(
            api_url,
            run_id,
            worker_id,
            bundle_id=result["bundle_id"],
            upload=upload,
            lifecycle_timing=_lifecycle_timing(),
            api_token=api_token,
            run_token=run_token,
        )
    except KeyboardInterrupt:
        failure = {
            "error_code": "runner_interrupted",
            "message": "Runner execution was interrupted before the result bundle was uploaded.",
            "recovery": [
                {
                    "label": "Restart the runner and retry",
                    "detail": "The partial output is preserved; retrying the tracked run can resume completed benchmark stages.",
                },
            ],
            "details": {"interruption": "keyboard_interrupt"},
        }
        lifecycle_timing = _lifecycle_timing()
        if lifecycle_timing:
            failure["details"]["lifecycle_timing"] = lifecycle_timing
        try:
            fail_run_job(
                api_url,
                run_id,
                worker_id,
                message=failure["message"],
                error_code=failure["error_code"],
                recovery=failure["recovery"],
                details=failure["details"],
                api_token=api_token,
                run_token=run_token,
            )
        except Exception:
            pass
        _emit_desktop_event(
            emit_progress,
            "assignment_update",
            phase="Interrupted",
            run_id=run_id,
            description=failure["message"],
            progress=100,
            check_name=failure["error_code"],
        )
        if emit_progress:
            emit_progress("Run %s interrupted; the Hub run was marked failed and can be retried." % run_id)
        raise
    except Exception as exc:
        failure = _classify_worker_failure(exc, doctor_report=doctor_report)
        lifecycle_timing = _lifecycle_timing()
        if lifecycle_timing:
            failure.setdefault("details", {})["lifecycle_timing"] = lifecycle_timing
        try:
            fail_run_job(
                api_url,
                run_id,
                worker_id,
                message=failure["message"],
                error_code=failure["error_code"],
                recovery=failure.get("recovery"),
                details=failure.get("details"),
                api_token=api_token,
                run_token=run_token,
            )
        except Exception:
            pass
        try:
            _runner_heartbeat("listening", current_run_id=None, message="Runner recovered and is listening for more work.")
        except Exception:
            pass
        _emit_desktop_event(
            emit_progress,
            "assignment_update",
            phase="Needs attention",
            run_id=run_id,
            description=failure["message"],
            progress=100,
            check_name=failure["error_code"],
            recovery_kind=failure["error_code"],
            required_runtime=(failure.get("details") or {}).get("required_runtime"),
        )
        if emit_progress:
            emit_progress("Run %s failed: %s" % (run_id, exc))
        return {
            "claimed": True,
            "completed": False,
            "run_id": run_id,
            "error": failure["message"],
            "failure": failure,
        }

    else:
        # Hub has acknowledged completion. Keep each notification outside the
        # failure handlers so even an interrupt cannot fail the completed run.
        with contextlib.suppress(Exception):
            _emit_desktop_event(
                emit_progress,
                "assignment_update",
                phase="Complete",
                run_id=run_id,
                description="Hub-assigned work completed and uploaded.",
                progress=100,
                lifecycle_timing=_lifecycle_timing(),
                check_name=result.get("bundle_id"),
                bundle_id=result.get("bundle_id"),
                result_id=completed.get("result_id"),
                published_result_ids=(completed.get("publication") or {}).get("published_result_ids") or [],
            )
        with contextlib.suppress(Exception):
            _runner_heartbeat("listening", current_run_id=None, message="Runner is listening for the next run.")
        return {
            "claimed": True,
            "completed": True,
            "run": completed.get("run"),
            "bundle": result,
            "upload": upload,
        }
    finally:
        request_leases.close()


@cache_read_lease
def run_worker_once(
    api_url: str,
    execution_mode: str,
    worker_id: str = None,
    run_id: str = None,
    run_config_id: str = None,
    provider_id: str = None,
    instance_type_id: str = None,
    hostname: str = None,
    api_token: str = None,
    run_token: str = None,
    simulate: bool = False,
    emit_progress: Optional[Callable[[str], None]] = None,
    runner_snapshot: Optional[Dict[str, Any]] = None,
    emit_idle_status: bool = True,
) -> Dict[str, Any]:
    """Claim and execute at most one run job."""
    resolved_worker_id = worker_id or _default_worker_id()
    with claim_admission() as allowed:
        if not allowed:
            if emit_progress and emit_idle_status:
                emit_progress("New benchmarks are paused. Queued jobs keep their place.")
            _emit_desktop_event(emit_progress, "admission_status", paused=True)
            return {"claimed": False, "worker_id": resolved_worker_id, "admission_paused": True}
        claimed = claim_run_job(
            api_url,
            worker_id=resolved_worker_id,
            execution_mode=execution_mode,
            run_id=run_id,
            run_config_id=run_config_id,
            provider_id=provider_id,
            instance_type_id=instance_type_id,
            hostname=hostname or socket.gethostname(),
            api_token=api_token,
            run_token=run_token,
        )
    if claimed.get("error") or ("detail" in claimed and "run" not in claimed):
        raise RuntimeError(_claim_error_message(claimed))
    run_job = claimed.get("run")
    if not run_job:
        _emit_desktop_event(emit_progress, "assignment_idle")
        if emit_progress and emit_idle_status:
            emit_progress("No matching run jobs are awaiting execution.")
        return {"claimed": False, "worker_id": resolved_worker_id}
    if emit_progress:
        _emit_desktop_event(
            emit_progress,
            "assignment_update",
            phase="Preparing",
            run_id=run_job["run_id"],
            description="Hub assigned work to this Runner.",
            progress=5,
            check_name="Claim accepted",
        )
        emit_progress("Claimed run %s." % run_job["run_id"])
    result = execute_run_job(
        api_url=api_url,
        run_job=run_job,
        worker_id=resolved_worker_id,
        api_token=api_token,
        run_token=run_token,
        simulate=simulate,
        hostname=hostname,
        provider_id=provider_id,
        instance_type_id=instance_type_id,
        emit_progress=emit_progress,
        runner_snapshot=runner_snapshot,
    )
    result["worker_id"] = resolved_worker_id
    return result


@cache_read_lease
def run_worker_loop(
    api_url: str,
    execution_mode: str,
    worker_id: str = None,
    run_id: str = None,
    run_config_id: str = None,
    provider_id: str = None,
    instance_type_id: str = None,
    hostname: str = None,
    api_token: str = None,
    run_token: str = None,
    simulate: bool = False,
    poll_interval_seconds: float = 10.0,
    max_jobs: Optional[int] = None,
    emit_progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Continuously poll for run jobs and execute them."""
    resolved_worker_id = worker_id or _default_worker_id()
    runner_snapshot = collect_runner_diagnostics([execution_mode])
    profile = load_runner_profile() or {}
    register_runner(
        api_url=api_url,
        runner_id=resolved_worker_id,
        execution_modes=[execution_mode],
        api_token=api_token,
        status="starting",
        label=profile.get("runner_label") or profile.get("label") or resolved_worker_id,
        runner_kind=profile.get("runner_kind") or ("cloud_worker" if execution_mode == "cloud_container" else "local_listener"),
        hostname=hostname or socket.gethostname(),
        provider_id=provider_id,
        instance_type_id=instance_type_id,
        capabilities={"run_token_supported": True, "auto_upload": True},
        version=__version__,
        metadata=_machine_metadata(),
        environment=runner_snapshot.get("environment"),
        contract=runner_snapshot.get("contract"),
        diagnostics=runner_snapshot.get("diagnostics"),
    )
    heartbeat_runner(
        api_url=api_url,
        runner_id=resolved_worker_id,
        api_token=api_token,
        status="listening",
        hostname=hostname or socket.gethostname(),
        provider_id=provider_id,
        instance_type_id=instance_type_id,
        metadata=_machine_metadata({"message": "Runner registered and is listening for jobs."}),
        environment=runner_snapshot.get("environment"),
        contract=runner_snapshot.get("contract"),
        diagnostics=runner_snapshot.get("diagnostics"),
    )
    processed = 0
    completed = 0
    failed = 0
    last_claim_error_summary: Optional[str] = None
    if emit_progress:
        emit_progress("✓ Runner connected · waiting for benchmarks from InferGrade Hub.")
    while True:
        if max_jobs is not None and processed >= max_jobs:
            break
        try:
            result = run_worker_once(
                api_url=api_url,
                execution_mode=execution_mode,
                worker_id=resolved_worker_id,
                run_id=run_id,
                run_config_id=run_config_id,
                provider_id=provider_id,
                instance_type_id=instance_type_id,
                hostname=hostname,
                api_token=api_token,
                run_token=run_token,
                simulate=simulate,
                emit_progress=emit_progress,
                runner_snapshot=runner_snapshot,
                emit_idle_status=False,
            )
        except RunnerTokenInvalidError:
            raise
        except Exception as exc:
            error_summary = _listener_error_summary(exc)
            if emit_progress and error_summary != last_claim_error_summary:
                emit_progress("Hub connection interrupted: %s Retrying quietly." % error_summary)
            last_claim_error_summary = error_summary
            _safe_runner_heartbeat(
                api_url,
                runner_id=resolved_worker_id,
                api_token=api_token,
                status="listening",
                hostname=hostname or socket.gethostname(),
                provider_id=provider_id,
                instance_type_id=instance_type_id,
                metadata=_machine_metadata({"message": "Last claim failed: %s" % error_summary}),
                environment=runner_snapshot.get("environment"),
                contract=runner_snapshot.get("contract"),
                diagnostics=runner_snapshot.get("diagnostics"),
                emit_progress=None,
            )
            time.sleep(max(poll_interval_seconds, 0.1))
            continue
        if last_claim_error_summary is not None:
            if emit_progress:
                emit_progress("✓ Hub connection restored.")
            last_claim_error_summary = None
        if not result.get("claimed"):
            _safe_runner_heartbeat(
                api_url,
                runner_id=resolved_worker_id,
                api_token=api_token,
                status="listening",
                hostname=hostname or socket.gethostname(),
                provider_id=provider_id,
                instance_type_id=instance_type_id,
                metadata=_machine_metadata({"message": "New benchmarks are paused; queued jobs keep their place." if result.get("admission_paused") else "Runner is listening for more work."}),
                environment=runner_snapshot.get("environment"),
                contract=runner_snapshot.get("contract"),
                diagnostics=runner_snapshot.get("diagnostics"),
                emit_progress=emit_progress,
            )
            time.sleep(max(poll_interval_seconds, 0.1))
            continue
        processed += 1
        if result.get("completed"):
            completed += 1
        else:
            failed += 1
    return {
        "worker_id": resolved_worker_id,
        "processed_jobs": processed,
        "completed_jobs": completed,
        "failed_jobs": failed,
    }


def _listener_error_summary(exc: Exception) -> str:
    """Turn transport failures into one bounded, human-readable listener status."""
    raw = str(exc or "").strip()
    html_status = re.search(r"<title>\s*(\d{3})\s*</title>", raw, flags=re.IGNORECASE)
    if html_status:
        return "Hub returned HTTP %s." % html_status.group(1)
    http_status = re.search(r"\bHTTP(?:\s+Error)?\s*:?\s*(\d{3})\b", raw, flags=re.IGNORECASE)
    if http_status:
        return "Hub returned HTTP %s." % http_status.group(1)
    summary = re.sub(r"\s+", " ", _redact_desktop_event_text(raw)).strip()
    if not summary:
        return "Hub is temporarily unavailable."
    if len(summary) > 180:
        summary = summary[:177].rstrip() + "..."
    if summary[-1] not in ".!?":
        summary += "."
    return summary


def _safe_runner_heartbeat(api_url: str, emit_progress: Optional[Callable[[str], None]] = None, **kwargs: Any) -> bool:
    """Best-effort listener heartbeat that should not kill the worker loop."""
    try:
        heartbeat_runner(api_url=api_url, **kwargs)
        return True
    except Exception as exc:
        if emit_progress:
            emit_progress("Runner heartbeat failed: %s Retrying." % exc)
        return False


def _default_worker_id() -> str:
    """Build a host-scoped default worker identifier."""
    return "worker-%s" % socket.gethostname()


def _claim_error_message(payload: Dict[str, Any]) -> str:
    """Extract a stable human message from Hub claim error envelopes."""
    error = payload.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or error.get("detail") or error.get("code") or "Failed to claim run job.")
    if error:
        return str(error)
    detail = payload.get("detail")
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        messages = [
            str(item.get("msg") or item.get("message") or item) if isinstance(item, dict) else str(item)
            for item in detail
        ]
        return "; ".join(messages) or "Failed to claim run job."
    return "Failed to claim run job."


def _doctor_failure_message(report: Dict[str, Any]) -> str:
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


def _classify_worker_failure(exc: Exception, doctor_report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Normalize common first-user-path failures into actionable error codes."""
    if doctor_report and not doctor_report.get("ok"):
        return _classify_doctor_failure(doctor_report)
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
    message = primary.get("message") or _doctor_failure_message(report)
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
        "message": _doctor_failure_message(report),
        "recovery": [
            {"label": "Review the failed preflight checks", "detail": "The doctor output names the first blocking dependency and should be fixed before retrying."},
        ],
        "details": {"failed_checks": failing_checks[:5]},
    }


def _runtime_progress_update(output_dir: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[float]]:
    """Project the local runner progress file into Hub-facing stage and percent updates."""
    if not output_dir:
        return None, None, None, None
    payload = load_progress(output_dir)
    if not payload:
        return None, None, None, None
    detail = payload.get("current_detail")
    return payload.get("current_stage"), detail, _progress_detail(payload), _progress_percent(payload)


def _desktop_progress_projection(
    stage: Optional[str],
    message: Optional[str],
    execution_mode: Optional[str] = None,
    simulate: bool = False,
) -> Dict[str, Any]:
    """Describe Core-owned preflight stages without upgrading checks into evidence."""
    normalized_stage = str(stage or "")
    normalized_message = str(message or "").lower()
    exact_native = execution_mode == "local_native" and not simulate
    if normalized_stage == "artifact_resolution":
        passed = "artifact resolved" in normalized_message
        return {
            "phase": "Preparing",
            "description": (
                "Exact model artifact resolved; configured size and digest constraints passed."
                if passed
                else "Resolving the exact model artifact and enforcing its configured size and digest constraints."
            ),
            "check_name": "Artifact constraints passed" if passed else "Resolve exact artifact",
            "preflight": {"stage": "artifact", "status": "passed" if passed else "checking"},
        }
    if normalized_stage == "runtime_lock":
        if not exact_native:
            return {
                "phase": "Preparing",
                "description": "Runner is resolving execution dependencies before backend startup.",
                "check_name": "Resolve execution dependencies",
            }
        passed = "runtime bound" in normalized_message
        return {
            "phase": "Preparing",
            "description": (
                "Immutable runtime bound to this run."
                if passed
                else "Binding this run to an immutable runtime before model load."
            ),
            "check_name": "Immutable runtime bound" if passed else "Bind immutable runtime",
            "preflight": {"stage": "runtime_lock", "status": "passed" if passed else "checking"},
        }
    if normalized_stage == "backend_resolution":
        if not exact_native:
            return {
                "phase": "Preparing",
                "description": "Runner is resolving the configured backend and its required pre-execution checks.",
                "check_name": "Resolve configured backend",
            }
        passed = "exact model loaded" in normalized_message
        return {
            "phase": "Preparing",
            "description": (
                "Exact model loaded with the locked runtime before scoring."
                if passed
                else "Checking model compatibility by loading it with the locked runtime before scoring."
            ),
            "check_name": "Model load passed" if passed else "Load model with locked runtime",
            "preflight": {"stage": "model_load", "status": "passed" if passed else "checking"},
        }
    if normalized_stage in {"capability", "deployment"}:
        projection = {
            "phase": "Running",
            "description": "Runner is executing Hub-assigned work after its required pre-execution checks passed.",
        }
        if exact_native:
            projection["preflight"] = {"stage": "complete", "status": "passed"}
        return projection
    if normalized_stage == "finalization":
        projection = {
            "phase": "Finalizing",
            "description": "Benchmark execution finished. Runner is finalizing its local result bundle.",
        }
        if exact_native:
            projection["preflight"] = {"stage": "complete", "status": "passed"}
        return projection
    return {
        "phase": "Preparing",
        "description": "Runner is preparing Hub-assigned work; benchmark scoring has not started.",
    }


def _progress_detail(payload: Dict[str, Any]) -> Optional[str]:
    """Return a human-readable current benchmark or deployment detail."""
    stage = payload.get("current_stage")
    detail = payload.get("current_detail")
    if not detail:
        return None

    if stage == "capability":
        benchmark = (payload.get("capability_benchmarks") or {}).get(detail) or {}
        label = benchmark.get("display_name") or detail
        progress_detail = benchmark.get("progress_detail")
        if progress_detail == "completed":
            return "%s complete" % label
        if progress_detail == "failed":
            return "%s failed" % label
        if progress_detail:
            return "%s %s" % (label, progress_detail)
        return label

    if stage == "deployment":
        profile = (payload.get("deployment_profiles") or {}).get(detail) or {}
        progress_detail = profile.get("progress_detail")
        if progress_detail == "completed":
            return "%s complete" % detail
        if progress_detail:
            return "%s %s" % (detail, progress_detail)
        return detail

    return detail


def _progress_percent(payload: Dict[str, Any]) -> Optional[float]:
    """Estimate a user-facing percent complete from the structured progress payload."""
    stage = payload.get("current_stage")
    if stage == "completed":
        return 100.0
    if stage == "finalization":
        return 96.0
    stage_defaults = {
        "environment_capture": 12.0,
        "artifact_resolution": 24.0,
        "runtime_lock": 30.0,
        "backend_resolution": 36.0,
        "ontology_build": 44.0,
    }
    if stage == "capability":
        capability_benchmarks = payload.get("capability_benchmarks") or {}
        if not capability_benchmarks:
            return 52.0
        span = 12.0
        terminal_statuses = {"completed", "partial", "degraded", "failed", "not_comparable", "skipped"}
        total_work = 0.0
        completed_work = 0.0
        for benchmark in capability_benchmarks.values():
            benchmark_work = float(benchmark.get("total_cases") or 1)
            total_work += benchmark_work
            if benchmark.get("status") in terminal_statuses:
                completed_work += benchmark_work
            elif benchmark.get("status") == "running":
                completed_cases = float(benchmark.get("completed_cases") or 0)
                completed_work += min(max(completed_cases, 0.0), benchmark_work)
        progress = 48.0 + (span * completed_work / max(total_work, 1.0))
        return round(min(progress, 60.0), 1)
    if stage in stage_defaults:
        return stage_defaults[stage]
    if stage != "deployment":
        return None
    request_context = payload.get("request_context") or {}
    configured_profiles = list(request_context.get("deployment_profiles") or [])
    deployment_profiles = payload.get("deployment_profiles") or {}
    total_profiles = max(len(configured_profiles), len(deployment_profiles))
    if total_profiles <= 0:
        return 72.0
    completed_profiles = len([item for item in deployment_profiles.values() if item.get("status") == "completed"])
    running_profiles = [item for item in deployment_profiles.values() if item.get("status") == "running"]
    step = 34.0 / float(total_profiles)
    progress = 60.0 + (completed_profiles * step)
    if running_profiles:
        running = running_profiles[0]
        total_iterations = running.get("total_iterations") or 0
        completed_iterations = running.get("completed_iterations") or 0
        if total_iterations:
            progress += step * min(completed_iterations / float(total_iterations), 0.98)
        else:
            progress += min(step * 0.2, 6.0)
    return round(min(progress, 94.0), 1)
