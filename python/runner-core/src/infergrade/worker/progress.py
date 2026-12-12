"""Project local execution progress onto Hub heartbeats and Desktop phases."""

from typing import Any, Dict, Optional, Tuple

from infergrade import progress


def runtime_progress_update(output_dir: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[float]]:
    """Project the local runner progress file into Hub-facing stage and percent updates."""
    if not output_dir:
        return None, None, None, None
    payload = progress.load_progress(output_dir)
    if not payload:
        return None, None, None, None
    detail = payload.get("current_detail")
    return payload.get("current_stage"), detail, progress_detail(payload), progress_percent(payload)


def desktop_progress_projection(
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


def progress_detail(payload: Dict[str, Any]) -> Optional[str]:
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


def progress_percent(payload: Dict[str, Any]) -> Optional[float]:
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
