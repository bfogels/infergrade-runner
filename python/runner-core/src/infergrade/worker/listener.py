"""Register the machine, poll Hub and hand each admitted claim to the job executor."""

import re
import socket
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from infergrade import __version__, one_benchmark, transport
from infergrade.admission import claim_admission
from infergrade.cache_control import cache_read_lease
from infergrade.doctor import collect_runner_diagnostics
from infergrade.cleanup_hold import REASON as ON_HOLD
from infergrade.pairing import load_runner_profile
from infergrade.stop_latch import LATCH

from .events import emit_desktop_event, redact_desktop_event_text
from .job import execute_run_job
from .status import RunnerStatus

if TYPE_CHECKING:
    from .hold import Hold
    from .index_queue import IndexJobs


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
    index_jobs: Optional["IndexJobs"] = None,
    hold: Optional["Hold"] = None,
) -> Dict[str, Any]:
    """Continuously poll for run jobs and execute them.

    With `index_jobs` the same process also takes capability index jobs, one job of either kind at a time. Each turn asks
    the ordinary queue and then the other, so neither keeps the other waiting for more than one job.
    While a program that a model wrote may still run here, `hold` keeps jobs of both kinds from starting, also without `index_jobs`.
    """
    resolved_worker_id = worker_id or _default_worker_id()
    runner_snapshot = collect_runner_diagnostics([execution_mode])
    profile = load_runner_profile() or {}
    runner = RunnerStatus(
        api_url=api_url,
        worker_id=resolved_worker_id,
        api_token=api_token,
        hostname=hostname,
        provider_id=provider_id,
        instance_type_id=instance_type_id,
        snapshot=runner_snapshot,
    )
    LATCH.check()  # the start can take minutes, and whoever asked for it can be gone
    # Both calls must succeed before Desktop can announce a connected runner.
    transport.register_runner(
        api_url=api_url,
        execution_modes=[execution_mode],
        status="starting",
        label=profile.get("runner_label") or profile.get("label") or resolved_worker_id,
        runner_kind=profile.get("runner_kind") or ("cloud_worker" if execution_mode == "cloud_container" else "local_listener"),
        capabilities={"run_token_supported": True, "auto_upload": True},
        version=__version__,
        **runner.fields(),
    )
    transport.heartbeat_runner(
        api_url=api_url,
        status="listening",
        **runner.fields("Runner registered and is listening for jobs."),
    )
    hold = index_jobs.hold if index_jobs is not None else hold
    processed = 0
    completed = 0
    failed = 0
    last_claim_error_summary: Optional[str] = None
    if emit_progress:
        emit_progress("✓ Runner connected · waiting for benchmarks from InferGrade Hub.")
    if index_jobs is not None:
        index_jobs.begin()

    def index_turn() -> bool:
        """One look at the index queue. Whether a job of it ended here."""
        nonlocal processed, completed, failed
        if index_jobs is None or max_jobs is not None and processed >= max_jobs:
            return False
        outcome = index_jobs.turn(runner)
        if outcome.get("claimed"):
            processed += 1
            completed += bool(outcome["completed"])
            failed += not outcome["completed"]
        if outcome.get("stop"):  # the job was given back or finished first
            raise KeyboardInterrupt
        return bool(outcome.get("claimed"))

    while True:
        if max_jobs is not None and processed >= max_jobs:
            break
        LATCH.check()
        if index_jobs is not None and index_jobs.has_claim() and index_turn():  # an index job that is not settled comes before anything new
            continue
        if hold is not None and hold.on():  # what may still run would disturb a job of any kind
            _report_listening(runner, "No new job from the Hub is started: %s." % ON_HOLD, emit_progress)
            LATCH.pause(max(poll_interval_seconds, 0.1))
            continue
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
        except transport.RunnerTokenInvalidError:
            raise
        except Exception as exc:
            error_summary = _listener_error_summary(exc)
            if emit_progress and error_summary != last_claim_error_summary:
                emit_progress("Hub connection interrupted: %s Retrying quietly." % error_summary)
            last_claim_error_summary = error_summary
            _report_listening(runner, "Last claim failed: %s" % error_summary)
            LATCH.pause(max(poll_interval_seconds, 0.1))
            continue
        if last_claim_error_summary is not None:
            if emit_progress:
                emit_progress("✓ Hub connection restored.")
            last_claim_error_summary = None
        if not result.get("claimed"):
            if not (result.get("admission_paused") or result.get("held_back_by")) and index_turn():
                continue
            message = (
                "New benchmarks are paused; queued jobs keep their place."
                if result.get("admission_paused")
                else "%s Queued jobs keep their place." % result["held_back_by"]
                if result.get("held_back_by")
                else "Runner is listening for more work."
            )
            _report_listening(runner, message, emit_progress)
            LATCH.pause(max(poll_interval_seconds, 0.1))
            continue
        processed += 1
        if result.get("completed"):
            completed += 1
        else:
            failed += 1
        index_turn()
    return {
        "worker_id": resolved_worker_id,
        "processed_jobs": processed,
        "completed_jobs": completed,
        "failed_jobs": failed,
    }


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
            emit_desktop_event(emit_progress, "admission_status", paused=True)
            return {"claimed": False, "worker_id": resolved_worker_id, "admission_paused": True}
        held_back_by = None if simulate else one_benchmark.obstacle()
        if held_back_by:
            if emit_progress and emit_idle_status:
                emit_progress("%s Queued jobs keep their place." % held_back_by)
            return {"claimed": False, "worker_id": resolved_worker_id, "held_back_by": held_back_by}
        LATCH.check()
        claimed = transport.claim_run_job(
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
        emit_desktop_event(emit_progress, "assignment_idle")
        if emit_progress and emit_idle_status:
            emit_progress("No matching run jobs are awaiting execution.")
        return {"claimed": False, "worker_id": resolved_worker_id}
    if emit_progress:
        emit_desktop_event(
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


def _report_listening(
    runner: RunnerStatus, message: str, emit_progress: Optional[Callable[[str], None]] = None
) -> None:
    """After startup, a transient heartbeat failure must not stop the listener."""
    fields = runner.fields(message)
    try:
        transport.heartbeat_runner(api_url=runner.api_url, status="listening", **fields)
    except Exception as exc:
        if emit_progress:
            emit_progress("Runner heartbeat failed: %s Retrying." % exc)


def _listener_error_summary(exc: Exception) -> str:
    """Turn transport failures into one bounded, human-readable listener status."""
    raw = str(exc or "").strip()
    html_status = re.search(r"<title>\s*(\d{3})\s*</title>", raw, flags=re.IGNORECASE)
    if html_status:
        return "Hub returned HTTP %s." % html_status.group(1)
    http_status = re.search(r"\bHTTP(?:\s+Error)?\s*:?\s*(\d{3})\b", raw, flags=re.IGNORECASE)
    if http_status:
        return "Hub returned HTTP %s." % http_status.group(1)
    summary = re.sub(r"\s+", " ", redact_desktop_event_text(raw)).strip()
    if not summary:
        return "Hub is temporarily unavailable."
    if len(summary) > 180:
        summary = summary[:177].rstrip() + "..."
    if summary[-1] not in ".!?":
        summary += "."
    return summary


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
