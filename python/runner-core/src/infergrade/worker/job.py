"""Execute one Hub claim, from its run configuration to a terminal report."""

import os
import time
from contextlib import suppress
from typing import Any, Callable, Dict, Optional

from infergrade import one_benchmark, progress, transport
from infergrade.artifact_address import cleaned, download_address
from infergrade.artifacts import download_credentials
from infergrade.cache_control import cache_lease_stack, cache_read_lease, request_cache_lease
from infergrade.cuda_job_choices import apply_job_choice
from infergrade.doctor import run_doctor
from infergrade.local_paths import folders_of, report_without_local_folders
from infergrade.models import RunRequest
from infergrade.paths import resolve_worker_output_dir
from infergrade.run_configs import request_from_run_config_document
from infergrade.runner import run_infergrade

from .events import emit_desktop_event
from .failures import classify_worker_failure, doctor_failure_message, interrupted_failure
from .progress import desktop_progress_projection, runtime_progress_update
from .status import RunnerStatus

_PROGRESS_HEARTBEAT_INTERVAL_SECONDS = 10.0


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
    runner = RunnerStatus(
        api_url=api_url,
        worker_id=worker_id,
        api_token=api_token,
        hostname=hostname,
        provider_id=provider_id,
        instance_type_id=instance_type_id,
        snapshot=runner_snapshot or {},
    )
    job = _ClaimedJob(runner, run_job["run_id"], run_token, emit_progress)
    # A request can select additional cache roots. Hold those leases through
    # the terminal report, even when execution is interrupted.
    with cache_lease_stack() as leases:
        try:
            request = job.fetch_request(run_job, simulate)
            leases.enter_context(request_cache_lease(request))
            if not simulate:
                leases.enter_context(one_benchmark.alone(job.claim_holds))
            job.preflight()
            result = run_infergrade(request, emit_progress=job.report_progress)
            upload = job.upload_bundle(result)
            completed = job.confirm_completion(result["bundle_id"], upload)
        except KeyboardInterrupt:
            job.interrupt()
            raise
        except _ClaimLost as lost:
            result = job.drop(str(lost))
            if lost.__cause__:  # the listener has to stop, as when a claim is refused for this reason
                raise lost.__cause__
            return result
        except one_benchmark.Unconfirmed:
            return job.drop("Hub did not confirm that it is still assigned to this Runner. Check its status in Hub before retrying.")
        except Exception as exc:
            return job.fail(exc)
        else:
            # Only transport can confirm the exact run and bundle. Once it has,
            # even an interrupt during notification must never fail this run.
            job.notify_completion(result, completed)
            return {
                "claimed": True,
                "completed": True,
                "run": completed.get("run"),
                "bundle": result,
                "upload": upload,
            }


class _ClaimLost(Exception):
    """While it waited, this run was taken from this Runner. Says how."""


class _ClaimedJob:
    """State scoped to one attempt. No timing or progress state survives a retry."""

    def __init__(
        self,
        runner: RunnerStatus,
        run_id: str,
        run_token: Optional[str],
        emit_progress: Optional[Callable[[str], None]],
    ):
        self.runner = runner
        self.run_id = run_id
        self.run_token = run_token
        self.emit_progress = emit_progress
        self.request: Optional[RunRequest] = None
        self.doctor_report = None
        self.started = time.perf_counter()
        self.preflight_status = None
        self.preflight_seconds = None
        self.upload_status = None
        self.upload_seconds = None
        self.last_progress_at = 0.0
        self.last_progress_key = None
        self.warned_about_progress = False

    def _update(self, phase: str, **fields: Any) -> None:
        emit_desktop_event(self.emit_progress, "assignment_update", phase=phase, run_id=self.run_id, **fields)

    def _heartbeat(self, **fields: Any) -> None:
        transport.heartbeat_run_job(
            self.runner.api_url,
            self.run_id,
            self.runner.worker_id,
            api_token=self.runner.api_token,
            run_token=self.run_token,
            **self._for_hub(fields),
        )

    def _for_hub(self, said: Any) -> Any:
        """What is sent to Hub names no folder of this machine. The terminal and Desktop still do."""
        return report_without_local_folders(said, folders_of(self.request))

    def _clean(self, said: Any) -> Any:
        """What this run says to Hub and on the terminal, without the parts of an address and the credentials that it was given."""
        address = download_address(self.request) if self.request is not None else None
        return cleaned(said, [self.run_token, self.runner.api_token, *download_credentials(address)])

    def _timing(self) -> Optional[Dict[str, Any]]:
        output_dir = getattr(self.request, "output_dir", None)
        if not output_dir:
            return None
        payload = progress.load_progress(output_dir) or {}
        if not payload and self.preflight_seconds is None:
            return None
        return progress.lifecycle_timing_snapshot(
            payload,
            preflight_seconds=self.preflight_seconds,
            preflight_status=self.preflight_status,
            upload_seconds=self.upload_seconds,
            upload_status=self.upload_status,
            worker_wall_seconds=time.perf_counter() - self.started,
        )

    def fetch_request(self, run_job: Dict[str, Any], simulate: bool) -> RunRequest:
        """Apply the claim's local output, placement and device constraints."""
        self._update(
            "Preparing",
            description="Hub assigned work to this Runner. Fetching run configuration.",
            progress=8,
            check_name="Fetch run config",
        )
        self.runner.report_job("Fetching run config.", self.run_id)
        self._heartbeat(stage="fetch_run_config", message="Fetching run config.")
        payload = transport.fetch_run_config(
            self.runner.api_url, run_job["run_config_id"], api_token=self.runner.api_token
        )
        request = request_from_run_config_document(payload, simulate=simulate)
        self.request = request
        request.output_dir = resolve_worker_output_dir(run_job.get("output_dir"), self.run_id)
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
        return request

    def claim_holds(self, reason: str) -> bool:
        """While another benchmark delays this job, keep its claim and notice when it is cancelled or lost."""
        self._update("Preparing", description=reason, progress=10, check_name="Wait for other benchmark")
        try:
            held = transport.run_claim_held(
                self.runner.api_url,
                self.run_id,
                self.runner.worker_id,
                message=reason,
                api_token=self.runner.api_token,
                run_token=self.run_token,
            )
        except transport.RunnerTokenInvalidError as error:
            raise _ClaimLost("This Runner's pairing is no longer valid.") from error
        if held is False:
            raise _ClaimLost("It was cancelled or assigned elsewhere.")
        return bool(held)

    def drop(self, why: str) -> Dict[str, Any]:
        """Leave a run that may not be ours as Hub has it. Reporting a failure could end someone else's attempt."""
        message = "Run %s waited for another benchmark and was not started. %s" % (self.run_id, why)
        with suppress(Exception):
            self.runner.report_job("Runner is listening for more work.")
        self._update("Interrupted", description=message, progress=100, check_name="claim_lost")
        if self.emit_progress:
            self.emit_progress(message)
        return {"claimed": True, "completed": False, "run_id": self.run_id, "error": message}

    def preflight(self) -> None:
        """Run non-executing checks. The benchmark engine still has to load the model."""
        self._heartbeat(
            stage="preflight",
            message="Running local preflight checks.",
            progress_percent=5.0,
        )
        self._update(
            "Preparing",
            description="Checking local runtime readiness before execution.",
            progress=12,
            check_name="Local preflight",
        )
        started = time.perf_counter()
        self.preflight_status = "running"
        try:
            self.doctor_report = run_doctor(request=self.request, api_url=self.runner.api_url)
        except Exception:
            self.preflight_status = "failed"
            raise
        finally:
            self.preflight_seconds = time.perf_counter() - started
        if not self.doctor_report.get("ok"):
            self.preflight_status = "failed"
            raise RuntimeError(doctor_failure_message(self.doctor_report))
        self.preflight_status = "completed"
        self._heartbeat(
            stage="preflight_complete",
            detail=(
                "Hub reachability, runtime executables, reviewed artifact reference and size, disk, and required images "
                "are ready. Exact artifact bytes, immutable runtime binding, and model load remain pending."
            ),
            message="Non-executing run preflight passed.",
            progress_percent=8.0,
        )
        self._update(
            "Preparing",
            description=(
                "Run config and non-executing readiness checks passed. Exact artifact constraints, immutable runtime "
                "binding, and model load remain pending."
            ),
            progress=16,
            check_name="Claim-bound checks pending",
            preflight={"stage": "non_executing", "status": "passed"},
        )

    def report_progress(self, message: str) -> None:
        """Fan out best-effort updates. One failed destination must not stop the others."""
        message = self._clean(message)
        reporting_failed = False
        if self.emit_progress:
            try:
                self.emit_progress(message)
            except Exception:
                reporting_failed = True
        try:
            stage, detail, desktop_detail, percent = runtime_progress_update(self.request.output_dir)
        except Exception:
            reporting_failed = True
            stage, detail, desktop_detail, percent = None, None, None, None
        try:
            projection = desktop_progress_projection(
                stage, message, execution_mode=self.request.execution_mode, simulate=self.request.simulate
            )
            self._update(
                projection["phase"],
                description=projection["description"],
                progress=percent,
                check_name=projection.get("check_name") or desktop_detail or detail or stage or message,
                preflight=projection.get("preflight"),
                lifecycle_timing=self._timing(),
            )
        except Exception:
            reporting_failed = True

        now = time.monotonic()
        if self._heartbeat_due(now, stage, detail, message):
            try:
                self.runner.report_job(self._for_hub(message), self.run_id)
            except Exception:
                reporting_failed = True
            try:
                self._heartbeat(
                    stage=stage,
                    detail=detail,
                    message=message,
                    progress_percent=percent,
                    lifecycle_timing=self._timing(),
                )
            except Exception:
                reporting_failed = True
            self.last_progress_at = now
            self.last_progress_key = (stage, detail)

        if reporting_failed and self.emit_progress and not self.warned_about_progress:
            self.warned_about_progress = True
            with suppress(Exception):
                self.emit_progress("Progress reporting is temporarily unavailable; benchmark execution continues.")

    def _heartbeat_due(self, now: float, stage: Optional[str], detail: Optional[str], message: str) -> bool:
        if (stage, detail) != self.last_progress_key or now - self.last_progress_at >= _PROGRESS_HEARTBEAT_INTERVAL_SECONDS:
            return True
        text = str(message or "").lower()
        return any(token in text for token in (" started", " completed", " failed", "writing bundle"))

    def upload_bundle(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Upload the local bundle and record how long the transfer took."""
        self.upload_status = "running"
        self._update(
            "Uploading",
            description="Execution finished. Uploading the result bundle to Hub.",
            progress=95,
            check_name="Upload result bundle",
            lifecycle_timing=self._timing(),
        )
        self._heartbeat(
            stage="upload",
            message="Uploading completed bundle.",
            progress_percent=95.0,
            lifecycle_timing=self._timing(),
        )
        started = time.perf_counter()
        try:
            upload = transport.upload_run_bundle(
                result["output_dir"],
                self.runner.api_url,
                run_id=self.run_id,
                run_token=self.run_token,
                api_token=self.runner.api_token,
            )
        except Exception:
            self.upload_status = "failed"
            raise
        finally:
            self.upload_seconds = time.perf_counter() - started
        self.upload_status = "completed"
        return upload

    def confirm_completion(self, bundle_id: str, upload: Dict[str, Any]) -> Dict[str, Any]:
        """Require a Hub acknowledgement before any success notification."""
        return transport.complete_run_job(
            self.runner.api_url,
            self.run_id,
            self.runner.worker_id,
            bundle_id=bundle_id,
            upload=upload,
            lifecycle_timing=self._timing(),
            api_token=self.runner.api_token,
            run_token=self.run_token,
        )

    def notify_completion(self, result: Dict[str, Any], completed: Dict[str, Any]) -> None:
        """Attempt both notifications independently. Let KeyboardInterrupt propagate."""
        with suppress(Exception):
            self._update(
                "Complete",
                description="Hub-assigned work completed and uploaded.",
                progress=100,
                lifecycle_timing=self._timing(),
                check_name=result.get("bundle_id"),
                bundle_id=result.get("bundle_id"),
                result_id=completed.get("result_id"),
                published_result_ids=(completed.get("publication") or {}).get("published_result_ids") or [],
            )
        with suppress(Exception):
            self.runner.report_job("Runner is listening for the next run.")

    def _report_failure(self, failure: Dict[str, Any]) -> None:
        # Optional diagnostics must not prevent the failure report.
        with suppress(Exception):
            timing = self._timing()
            if timing:
                failure.setdefault("details", {})["lifecycle_timing"] = timing
        # Preserve the original failure even when Hub is unreachable.
        with suppress(Exception):
            failure = self._for_hub(failure)
            transport.fail_run_job(
                self.runner.api_url,
                self.run_id,
                self.runner.worker_id,
                message=failure["message"],
                error_code=failure["error_code"],
                recovery=failure.get("recovery"),
                details=failure.get("details"),
                api_token=self.runner.api_token,
                run_token=self.run_token,
            )

    def interrupt(self) -> None:
        """Attempt a failure report, then direct the user to Hub for the run status."""
        failure = interrupted_failure()
        self._report_failure(failure)
        # A broken output pipe must not turn Ctrl-C into a polling retry.
        with suppress(Exception):
            self._update(
                "Interrupted",
                description=failure["message"],
                progress=100,
                check_name=failure["error_code"],
            )
        if self.emit_progress:
            with suppress(Exception):
                self.emit_progress("Run %s interrupted. Check its status in Hub before retrying." % self.run_id)

    def fail(self, exc: Exception) -> Dict[str, Any]:
        """Report a failed attempt and return control to the polling loop."""
        failure = self._clean(classify_worker_failure(exc, doctor_report=self.doctor_report))
        self._report_failure(failure)
        with suppress(Exception):
            self.runner.report_job("Runner recovered and is listening for more work.")
        self._update(
            "Needs attention",
            description=failure["message"],
            progress=100,
            check_name=failure["error_code"],
            recovery_kind=failure["error_code"],
            required_runtime=(failure.get("details") or {}).get("required_runtime"),
        )
        if self.emit_progress:
            if self.upload_status == "completed":
                # Hub may have persisted completion before we lost the response.
                self.emit_progress(
                    "Run %s completion unconfirmed. Check its status in Hub before retrying." % self.run_id
                )
            else:
                self.emit_progress("Run %s failed: %s" % (self.run_id, self._clean(str(exc))))
        return {
            "claimed": True,
            "completed": False,
            "run_id": self.run_id,
            "error": failure["message"],
            "failure": failure,
        }
