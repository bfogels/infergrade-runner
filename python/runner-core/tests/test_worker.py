import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from contextlib import ExitStack, contextmanager
import json
import os
import sys
import tempfile
import unittest
from unittest import mock
from urllib import error as urllib_error

sys.path.insert(0, "python/runner-core/src")

from infergrade.transport import RunnerConnectionError, RunnerTokenInvalidError, upload_run_bundle
from infergrade.worker import execute_run_job, run_worker_loop, run_worker_once
from infergrade.worker.events import emit_desktop_event
from infergrade.worker.failures import classify_worker_failure
from infergrade.worker.listener import _claim_error_message, _listener_error_summary
from infergrade.worker.progress import (
    desktop_progress_projection,
    progress_detail,
    progress_percent,
    runtime_progress_update,
)
from own_harness_cache import use_own_harness_cache


def setUpModule():
    use_own_harness_cache()


DESKTOP_EVENT_PREFIX = "INFERGRADE_DESKTOP_EVENT "


def _patch(stack, target, **kwargs):
    return stack.enter_context(mock.patch(target, **kwargs))


@contextmanager
def _record_lease(events):
    events.append("acquired")
    try:
        yield
    finally:
        events.append("released")


class WorkerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        config_dir = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(mock.patch.dict(os.environ, {"INFERGRADE_CONFIG_DIR": config_dir}))

    def test_worker_once_returns_unclaimed_when_no_job_available(self):
        messages = []
        with mock.patch("infergrade.transport.claim_run_job", return_value={"run": None}):
            result = run_worker_once(
                api_url="http://localhost:8000",
                execution_mode="local_container",
                worker_id="worker-1",
                emit_progress=messages.append,
            )
        self.assertFalse(result["claimed"])
        self.assertEqual(result["worker_id"], "worker-1")
        self.assertEqual([message for message in messages if message.startswith(DESKTOP_EVENT_PREFIX)], [])

    def test_worker_once_emits_desktop_idle_event_when_enabled(self):
        messages = []
        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict("os.environ", {"INFERGRADE_DESKTOP_EVENTS": "1"}, clear=False))
            _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": None})

            result = run_worker_once(
                api_url="http://localhost:8000",
                execution_mode="local_container",
                worker_id="worker-1",
                emit_progress=messages.append,
            )

        self.assertFalse(result["claimed"])
        structured = [
            json.loads(message[len(DESKTOP_EVENT_PREFIX) :])
            for message in messages
            if message.startswith(DESKTOP_EVENT_PREFIX)
        ]
        self.assertEqual(structured, [{"type": "assignment_idle"}])

    def test_worker_once_can_suppress_repeated_human_idle_status(self):
        messages = []
        with mock.patch("infergrade.transport.claim_run_job", return_value={"run": None}):
            result = run_worker_once(
                api_url="http://localhost:8000",
                execution_mode="local_container",
                worker_id="worker-1",
                emit_progress=messages.append,
                emit_idle_status=False,
            )

        self.assertFalse(result["claimed"])
        self.assertNotIn("No matching run jobs are awaiting execution.", messages)

    def test_desktop_structured_events_redact_token_shaped_values(self):
        messages = []
        with mock.patch.dict("os.environ", {"INFERGRADE_DESKTOP_EVENTS": "1"}, clear=False):
            emit_desktop_event(
                messages.append,
                "assignment_update",
                phase="Needs attention",
                description="Bearer qbhr_secret failed for igrt_run_token and pairing code IGRP-8421",
                check_name="signed https://example.test/private?token=secret",
                nested={"api_token": "qbhr_nested_secret", "safe": ["keep", "igrp_pair_secret"]},
            )

        self.assertEqual(len(messages), 1)
        event = json.loads(messages[0][len(DESKTOP_EVENT_PREFIX) :])
        encoded = json.dumps(event)
        self.assertNotIn("qbhr_secret", encoded)
        self.assertNotIn("igrt_run_token", encoded)
        self.assertNotIn("IGRP-8421", encoded)
        self.assertNotIn("qbhr_nested_secret", encoded)
        self.assertNotIn("igrp_pair_secret", encoded)
        self.assertIn("Bearer [redacted]", event["description"])
        self.assertEqual(event["nested"]["api_token"], "[redacted]")
        self.assertEqual(event["nested"]["safe"][1], "igrp_[redacted]")

    def test_worker_once_passes_run_id_filter_when_provided(self):
        with mock.patch("infergrade.transport.claim_run_job", return_value={"run": None}) as claim_mock:
            result = run_worker_once(
                api_url="http://localhost:8000",
                execution_mode="local_container",
                worker_id="worker-1",
                run_id="run_specific",
            )

        self.assertFalse(result["claimed"])
        claim_mock.assert_called_once_with(
            "http://localhost:8000",
            worker_id="worker-1",
            execution_mode="local_container",
            api_token=None,
            run_token=None,
            run_id="run_specific",
            run_config_id=None,
            provider_id=None,
            instance_type_id=None,
            hostname=mock.ANY,
        )

    def test_worker_once_reports_string_claim_errors(self):
        with mock.patch("infergrade.transport.claim_run_job", return_value={"error": "runner session expired"}):
            with self.assertRaisesRegex(RuntimeError, "runner session expired"):
                run_worker_once(
                    api_url="http://localhost:8000",
                    execution_mode="local_container",
                    worker_id="worker-1",
                )

    def test_worker_once_reports_detail_only_claim_errors(self):
        with mock.patch("infergrade.transport.claim_run_job", return_value={"detail": [{"msg": "field required"}]}):
            with self.assertRaisesRegex(RuntimeError, "field required"):
                run_worker_once(
                    api_url="http://localhost:8000",
                    execution_mode="local_container",
                    worker_id="worker-1",
                )

    def test_claim_error_message_handles_common_api_envelopes(self):
        self.assertEqual(_claim_error_message({"error": "plain failure"}), "plain failure")
        self.assertEqual(_claim_error_message({"error": {"message": "structured failure"}}), "structured failure")
        self.assertEqual(_claim_error_message({"detail": "detail failure"}), "detail failure")
        self.assertEqual(_claim_error_message({"detail": [{"msg": "field required"}]}), "field required")

    def test_worker_once_executes_claimed_job_and_uploads_bundle(self):
        claimed_run = {
            "run_id": "run_example",
            "run_config_id": "rcfg_example",
            "execution_mode": "local_container",
            "output_dir": "runs/run_example",
            "cloud": None,
        }
        run_config = {
            "run_config_id": "rcfg_example",
            "name": "Example",
            "request": {
                "run": {
                    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    "backend": "llama.cpp",
                    "tier": "canary",
                }
            },
        }
        fake_request = mock.Mock()
        fake_request.execution_mode = "local_container"
        fake_request.resume = False
        fake_request.output_dir = None
        fake_request.quant_artifact_cache_dir = "~/.cache/infergrade/artifacts"
        fake_request.cloud_provider = None
        fake_request.cloud_instance_type = None

        with tempfile.TemporaryDirectory() as output_root:
            expected_output_dir = os.path.join(os.path.realpath(output_root), "run_example")
            messages = []
            env = {
                "INFERGRADE_HOST_ARTIFACT_CACHE_DIR": os.path.join(output_root, "host-cache"),
                "INFERGRADE_RUNNER_OUTPUT_ROOT": output_root,
                "INFERGRADE_DESKTOP_EVENTS": "1",
            }
            with ExitStack() as stack:
                stack.enter_context(mock.patch.dict("os.environ", env, clear=False))
                claim_mock = _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": claimed_run})
                _patch(stack, "infergrade.transport.fetch_run_config", return_value=run_config)
                _patch(stack, "infergrade.worker.job.request_from_run_config_document", return_value=fake_request)
                doctor_mock = _patch(stack, "infergrade.worker.job.run_doctor", return_value={"ok": True, "checks": []})
                _patch(
                    stack,
                    "infergrade.progress.load_progress",
                    return_value={
                        "current_stage": "deployment",
                        "current_detail": "interactive_chat_v1",
                        "request_context": {"deployment_profiles": ["interactive_chat_v1"]},
                        "deployment_profiles": {"interactive_chat_v1": {"status": "running"}},
                    },
                )
                _patch(
                    stack,
                    "infergrade.worker.job.run_infergrade",
                    side_effect=lambda request, emit_progress=None: (
                        emit_progress("Running deployment profile interactive_chat_v1...") if emit_progress else None,
                        {"bundle_id": "qb_bundle", "output_dir": request.output_dir},
                    )[1],
                )
                upload_mock = _patch(stack, "infergrade.transport.upload_run_bundle", return_value={"stored": True})
                complete_mock = _patch(
                    stack,
                    "infergrade.transport.complete_run_job",
                    return_value={
                        "run": {"run_id": "run_example", "status": "completed"},
                        "result_id": "qb_result_example",
                        "publication": {"published_result_ids": ["qb_result_example"]},
                    },
                )
                heartbeat_mock = _patch(stack, "infergrade.transport.heartbeat_run_job")

                result = run_worker_once(
                    api_url="http://localhost:8000",
                    execution_mode="local_container",
                    worker_id="worker-1",
                    emit_progress=messages.append,
                )

        self.assertTrue(result["claimed"])
        self.assertTrue(result["completed"])
        claim_mock.assert_called_once()
        doctor_mock.assert_called_once()
        upload_mock.assert_called_once_with(
            expected_output_dir,
            "http://localhost:8000",
            run_id="run_example",
            run_token=None,
            api_token=None,
        )
        complete_mock.assert_called_once()
        completion_timing = complete_mock.call_args.kwargs["lifecycle_timing"]
        self.assertEqual(completion_timing["timing_version"], "run_lifecycle_timing_v1")
        self.assertEqual(completion_timing["phases"]["upload"]["status"], "completed")
        self.assertIsNotNone(completion_timing["phases"]["upload"]["elapsed_seconds"])
        self.assertNotIn("output_dir", json.dumps(completion_timing))
        heartbeat_mock.assert_called()
        self.assertTrue(
            any(
                call.kwargs.get("stage") == "deployment"
                and call.kwargs.get("detail") == "interactive_chat_v1"
                and call.kwargs.get("progress_percent") is not None
                and call.kwargs.get("progress_percent") >= 60.0
                and (call.kwargs.get("lifecycle_timing") or {}).get("timing_version") == "run_lifecycle_timing_v1"
                for call in heartbeat_mock.call_args_list
            )
        )
        self.assertTrue(
            any(
                call.kwargs.get("stage") == "preflight_complete"
                and call.kwargs.get("message") == "Non-executing run preflight passed."
                and "model load remain pending" in call.kwargs.get("detail", "")
                for call in heartbeat_mock.call_args_list
            )
        )
        self.assertEqual(fake_request.output_dir, expected_output_dir)
        self.assertEqual(fake_request.quant_artifact_cache_dir, os.path.join(output_root, "host-cache"))
        self.assertTrue(fake_request.resume)
        structured = [
            json.loads(message[len(DESKTOP_EVENT_PREFIX) :])
            for message in messages
            if message.startswith(DESKTOP_EVENT_PREFIX)
        ]
        self.assertEqual(
            [event["phase"] for event in structured if event["type"] == "assignment_update"],
            ["Preparing", "Preparing", "Preparing", "Preparing", "Running", "Uploading", "Complete"],
        )
        self.assertTrue(all(event["run_id"] == "run_example" for event in structured if event["type"] == "assignment_update"))
        self.assertTrue(
            any(
                event.get("check_name") == "interactive_chat_v1"
                for event in structured
                if event["type"] == "assignment_update" and event["phase"] == "Running"
            )
        )
        self.assertTrue(
            any(
                event.get("preflight") == {"stage": "non_executing", "status": "passed"}
                for event in structured
                if event["type"] == "assignment_update"
            )
        )
        self.assertFalse(
            any(event.get("preflight", {}).get("stage") == "complete" for event in structured)
        )
        completed_event = next(
            event
            for event in structured
            if event["type"] == "assignment_update" and event["phase"] == "Complete"
        )
        self.assertEqual(completed_event["bundle_id"], "qb_bundle")
        self.assertEqual(completed_event["result_id"], "qb_result_example")
        self.assertEqual(completed_event["published_result_ids"], ["qb_result_example"])

    def test_completion_outcome_survives_final_reporting_errors(self):
        claim = {"run_id": "run_example", "run_config_id": "cfg"}
        config = {"run_config_id": "cfg", "request": {"run": {"model": "fixture", "backend": "llama.cpp", "tier": "canary"}}}
        completed = {"run_id": "run_example", "bundle_id": "bundle", "status": "completed"}
        for failing, notifications in (
            ("none", ["Complete", "listening"]),
            ("desktop", ["Complete", "listening"]),
            ("heartbeat", ["Complete", "listening"]),
            ("both", ["Complete", "listening"]),
            ("completion", ["listening", "Needs attention"]),
            ("interrupt", ["Complete"]),
            ("heartbeat_interrupt", ["Complete", "listening"]),
        ):
            with self.subTest(failing=failing), tempfile.TemporaryDirectory() as root:
                phases = []
                lease_events = []
                messages = []

                def emit(line):
                    messages.append(line)
                    if line.startswith(DESKTOP_EVENT_PREFIX):
                        phase = json.loads(line[len(DESKTOP_EVENT_PREFIX):])["phase"]
                        phases.append(phase)
                        if phase in ("Complete", "Needs attention"):
                            lease_events.append(phase)
                        if phase == "Complete" and failing in ("desktop", "both"):
                            raise BrokenPipeError("Desktop closed")
                        if phase == "Complete" and failing == "interrupt":
                            raise KeyboardInterrupt()

                def heartbeat(*args, **kwargs):
                    if kwargs["status"] == "listening":
                        lease_events.append("listening")
                        if failing in ("heartbeat", "both"):
                            raise RunnerConnectionError("Listener offline")
                        if failing == "heartbeat_interrupt":
                            raise KeyboardInterrupt()

                env = {"INFERGRADE_DESKTOP_EVENTS": "1", "INFERGRADE_RUNNER_OUTPUT_ROOT": root}
                upload = mock.Mock(return_value={"stored": True})
                complete = mock.Mock(return_value={"run": completed})
                if failing == "completion":
                    complete.side_effect = RunnerConnectionError("Completion rejected")
                fail = mock.Mock()
                presence = mock.Mock(side_effect=heartbeat)
                with mock.patch.dict(os.environ, env), mock.patch.multiple(
                    "infergrade.transport",
                    claim_run_job=mock.Mock(return_value={"run": claim}),
                    fetch_run_config=mock.Mock(return_value=config),
                    heartbeat_runner=presence,
                    heartbeat_run_job=mock.Mock(),
                    upload_run_bundle=upload,
                    complete_run_job=complete,
                    fail_run_job=fail,
                ), mock.patch.multiple(
                    "infergrade.worker.job",
                    request_cache_lease=mock.Mock(return_value=_record_lease(lease_events)),
                    run_doctor=mock.Mock(return_value={"ok": True}),
                    run_infergrade=mock.Mock(return_value={"bundle_id": "bundle", "output_dir": root}),
                ):
                    options = dict(worker_id="worker", api_token="fixture", simulate=True, emit_progress=emit)
                    if failing in ("interrupt", "heartbeat_interrupt"):
                        with self.assertRaises(KeyboardInterrupt):
                            run_worker_once("http://localhost:8000", "local_native", **options)
                    else:
                        result = run_worker_once("http://localhost:8000", "local_native", **options)
                upload.assert_called_once()
                complete.assert_called_once()
                self.assertEqual(lease_events, ["acquired", *notifications, "released"])
                if failing == "completion":
                    self.assertFalse(result["completed"])
                    fail.assert_called_once()
                    self.assertIn("Completion rejected", fail.call_args.kwargs["message"])
                    self.assertEqual(phases[-1], "Needs attention")
                    self.assertNotIn("Complete", phases)
                    self.assertEqual(
                        messages[-1],
                        "Run run_example completion unconfirmed. Check its status in Hub before retrying.",
                    )
                    continue
                fail.assert_not_called()
                self.assertEqual(phases[-1], "Complete")
                statuses = [call.kwargs["status"] for call in presence.call_args_list]
                self.assertEqual(statuses, ["busy"] if failing == "interrupt" else ["busy", "listening"])
                if failing not in ("interrupt", "heartbeat_interrupt"):
                    self.assertTrue(result["completed"])
                    self.assertEqual(result["run"], completed)

    def test_desktop_progress_projection_keeps_claim_bound_preflight_stages_explicit(self):
        artifact_checking = desktop_progress_projection("artifact_resolution", "Resolving model artifact...")
        self.assertEqual(artifact_checking["preflight"], {"stage": "artifact", "status": "checking"})
        artifact_passed = desktop_progress_projection(
            "artifact_resolution",
            "Exact model artifact resolved; configured size and digest constraints passed.",
        )
        self.assertEqual(artifact_passed["preflight"], {"stage": "artifact", "status": "passed"})
        runtime_passed = desktop_progress_projection(
            "runtime_lock",
            "Immutable runtime bound to this run.",
            execution_mode="local_native",
        )
        self.assertEqual(runtime_passed["preflight"], {"stage": "runtime_lock", "status": "passed"})
        model_checking = desktop_progress_projection(
            "backend_resolution",
            "Checking model/runtime compatibility...",
            execution_mode="local_native",
        )
        self.assertEqual(model_checking["preflight"], {"stage": "model_load", "status": "checking"})
        model_passed = desktop_progress_projection(
            "backend_resolution",
            "Exact model loaded with the locked runtime before scoring.",
            execution_mode="local_native",
        )
        self.assertEqual(model_passed["preflight"], {"stage": "model_load", "status": "passed"})
        scoring = desktop_progress_projection(
            "capability",
            "Running capability suite...",
            execution_mode="local_native",
        )
        self.assertEqual(scoring["phase"], "Running")
        self.assertEqual(scoring["preflight"], {"stage": "complete", "status": "passed"})
        container_scoring = desktop_progress_projection(
            "capability",
            "Running capability suite...",
            execution_mode="local_container",
        )
        self.assertNotIn("preflight", container_scoring)
        container_model = desktop_progress_projection(
            "backend_resolution",
            "Checking model/runtime compatibility...",
            execution_mode="local_container",
        )
        self.assertNotIn("preflight", container_model)
        self.assertNotIn("locked runtime", container_model["description"].lower())
        simulated_model = desktop_progress_projection(
            "backend_resolution",
            "Checking model/runtime compatibility...",
            execution_mode="local_native",
            simulate=True,
        )
        self.assertNotIn("preflight", simulated_model)
        self.assertNotIn("locked runtime", simulated_model["description"].lower())
        container_runtime = desktop_progress_projection(
            "runtime_lock",
            "Immutable runtime bound to this run.",
            execution_mode="local_container",
        )
        self.assertNotIn("preflight", container_runtime)
        self.assertNotIn("immutable runtime", container_runtime["description"].lower())
        simulated_runtime = desktop_progress_projection(
            "runtime_lock",
            "Immutable runtime bound to this run.",
            execution_mode="local_native",
            simulate=True,
        )
        self.assertNotIn("preflight", simulated_runtime)
        self.assertNotIn("immutable runtime", simulated_runtime["description"].lower())

    def test_upload_failure_closes_publish_phase_with_elapsed_time(self):
        claimed_run = {
            "run_id": "run_upload_failure",
            "run_config_id": "rcfg_upload_failure",
            "execution_mode": "local_native",
            "output_dir": "runs/run_upload_failure",
            "cloud": None,
        }
        fake_request = mock.Mock(
            execution_mode="local_native",
            resume=False,
            output_dir=None,
            cloud_provider=None,
            cloud_instance_type=None,
        )
        with tempfile.TemporaryDirectory() as output_root:
            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch.dict("os.environ", {"INFERGRADE_RUNNER_OUTPUT_ROOT": output_root}, clear=False)
                )
                _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": claimed_run})
                _patch(
                    stack,
                    "infergrade.transport.fetch_run_config",
                    return_value={"run_config_id": "rcfg_upload_failure"},
                )
                _patch(stack, "infergrade.worker.job.request_from_run_config_document", return_value=fake_request)
                _patch(stack, "infergrade.worker.job.run_doctor", return_value={"ok": True, "checks": []})
                _patch(
                    stack,
                    "infergrade.progress.load_progress",
                    return_value={"current_stage": "finalization", "stages": {"finalization": {"status": "completed"}}},
                )
                _patch(
                    stack,
                    "infergrade.worker.job.run_infergrade",
                    return_value={"bundle_id": "qb_bundle", "output_dir": "runs/run_upload_failure"},
                )
                _patch(stack, "infergrade.transport.upload_run_bundle", side_effect=RuntimeError("upload unavailable"))
                _patch(stack, "infergrade.transport.heartbeat_run_job")
                fail_mock = _patch(
                    stack,
                    "infergrade.transport.fail_run_job",
                    return_value={"run": {"run_id": "run_upload_failure", "status": "failed"}},
                )

                result = run_worker_once(
                    api_url="http://localhost:8000",
                    execution_mode="local_native",
                    worker_id="worker-1",
                )

        self.assertFalse(result["completed"])
        failure_timing = fail_mock.call_args.kwargs["details"]["lifecycle_timing"]
        self.assertEqual(failure_timing["phases"]["upload"]["status"], "failed")
        self.assertIsNotNone(failure_timing["phases"]["upload"]["elapsed_seconds"])

    def test_transient_progress_heartbeat_failure_does_not_abort_benchmark(self):
        claimed_run = {
            "run_id": "run_example",
            "run_config_id": "rcfg_example",
            "execution_mode": "local_native",
            "output_dir": "runs/run_example",
            "cloud": None,
        }
        fake_request = mock.Mock(
            execution_mode="local_native",
            resume=False,
            output_dir=None,
            cloud_provider=None,
            cloud_instance_type=None,
        )
        messages = []

        def heartbeat_side_effect(*_args, **kwargs):
            if kwargs.get("stage") == "capability":
                raise ConnectionResetError(54, "Connection reset by peer")
            return {"run": {"run_id": "run_example"}}

        with tempfile.TemporaryDirectory() as output_root:
            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch.dict("os.environ", {"INFERGRADE_RUNNER_OUTPUT_ROOT": output_root}, clear=False)
                )
                _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": claimed_run})
                _patch(stack, "infergrade.transport.fetch_run_config", return_value={"run_config_id": "rcfg_example"})
                _patch(stack, "infergrade.worker.job.request_from_run_config_document", return_value=fake_request)
                _patch(stack, "infergrade.worker.job.run_doctor", return_value={"ok": True, "checks": []})
                _patch(
                    stack,
                    "infergrade.progress.load_progress",
                    return_value={
                        "current_stage": "capability",
                        "current_detail": "ifeval",
                        "capability_benchmarks": {
                            "ifeval": {"status": "running", "completed_cases": 179, "total_cases": 541}
                        },
                    },
                )
                _patch(
                    stack,
                    "infergrade.worker.job.run_infergrade",
                    side_effect=lambda request, emit_progress=None: (
                        emit_progress("Capability benchmark IFEval 179/541 cases."),
                        {"bundle_id": "qb_bundle", "output_dir": request.output_dir},
                    )[1],
                )
                _patch(stack, "infergrade.transport.upload_run_bundle", return_value={"stored": True})
                _patch(
                    stack,
                    "infergrade.transport.complete_run_job",
                    return_value={"run": {"run_id": "run_example", "status": "completed"}},
                )
                _patch(stack, "infergrade.transport.heartbeat_run_job", side_effect=heartbeat_side_effect)

                result = run_worker_once(
                    api_url="http://localhost:8000",
                    execution_mode="local_native",
                    worker_id="worker-1",
                    emit_progress=messages.append,
                )

        self.assertTrue(result["completed"])
        self.assertEqual(
            messages.count("Progress reporting is temporarily unavailable; benchmark execution continues."),
            1,
        )

    def test_repeated_case_progress_throttles_hub_heartbeats(self):
        claimed_run = {
            "run_id": "run_example",
            "run_config_id": "rcfg_example",
            "execution_mode": "local_native",
            "output_dir": "runs/run_example",
            "cloud": None,
        }
        fake_request = mock.Mock(
            execution_mode="local_native",
            resume=False,
            output_dir=None,
            cloud_provider=None,
            cloud_instance_type=None,
        )

        def emit_three_cases(request, emit_progress=None):
            emit_progress("Capability benchmark IFEval 1/541 cases.")
            emit_progress("Capability benchmark IFEval 2/541 cases.")
            emit_progress("Capability benchmark IFEval 3/541 cases.")
            return {"bundle_id": "qb_bundle", "output_dir": request.output_dir}

        with tempfile.TemporaryDirectory() as output_root:
            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch.dict("os.environ", {"INFERGRADE_RUNNER_OUTPUT_ROOT": output_root}, clear=False)
                )
                _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": claimed_run})
                _patch(stack, "infergrade.transport.fetch_run_config", return_value={"run_config_id": "rcfg_example"})
                _patch(stack, "infergrade.worker.job.request_from_run_config_document", return_value=fake_request)
                _patch(stack, "infergrade.worker.job.run_doctor", return_value={"ok": True, "checks": []})
                _patch(
                    stack,
                    "infergrade.progress.load_progress",
                    return_value={
                        "current_stage": "capability",
                        "current_detail": "ifeval",
                        "capability_benchmarks": {
                            "ifeval": {"status": "running", "completed_cases": 3, "total_cases": 541}
                        },
                    },
                )
                _patch(stack, "infergrade.worker.job.run_infergrade", side_effect=emit_three_cases)
                _patch(stack, "infergrade.transport.upload_run_bundle", return_value={"stored": True})
                _patch(
                    stack,
                    "infergrade.transport.complete_run_job",
                    return_value={"run": {"run_id": "run_example", "status": "completed"}},
                )
                heartbeat_mock = _patch(stack, "infergrade.transport.heartbeat_run_job")
                _patch(stack, "infergrade.worker.job.time.monotonic", side_effect=[100.0, 101.0, 102.0])

                result = run_worker_once(
                    api_url="http://localhost:8000",
                    execution_mode="local_native",
                    worker_id="worker-1",
                )

        capability_heartbeats = [
            call
            for call in heartbeat_mock.call_args_list
            if call.kwargs.get("stage") == "capability"
        ]
        self.assertTrue(result["completed"])
        self.assertEqual(len(capability_heartbeats), 1)

    def test_worker_rehomes_absolute_claim_output_dir_by_default(self):
        with tempfile.TemporaryDirectory() as output_root:
            absolute_output_dir = os.path.join(tempfile.gettempdir(), "hub-requested-explicit")
            claimed_run = {
                "run_id": "run_example",
                "run_config_id": "rcfg_example",
                "execution_mode": "local_native",
                "output_dir": absolute_output_dir,
                "cloud": None,
            }
            fake_request = mock.Mock()
            fake_request.execution_mode = "local_native"
            fake_request.resume = False
            fake_request.output_dir = None
            fake_request.cloud_provider = None
            fake_request.cloud_instance_type = None

            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch.dict("os.environ", {"INFERGRADE_RUNNER_OUTPUT_ROOT": output_root}, clear=False)
                )
                claim_mock = _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": claimed_run})
                _patch(stack, "infergrade.transport.fetch_run_config", return_value={"request": {"run": {}}})
                _patch(stack, "infergrade.worker.job.request_from_run_config_document", return_value=fake_request)
                _patch(stack, "infergrade.worker.job.run_doctor", return_value={"ok": True, "checks": []})
                _patch(
                    stack,
                    "infergrade.worker.job.run_infergrade",
                    side_effect=lambda request, emit_progress=None: {
                        "bundle_id": "qb_bundle",
                        "output_dir": request.output_dir,
                    },
                )
                upload_mock = _patch(stack, "infergrade.transport.upload_run_bundle", return_value={"stored": True})
                _patch(
                    stack,
                    "infergrade.transport.complete_run_job",
                    return_value={"run": {"run_id": "run_example", "status": "completed"}},
                )
                _patch(stack, "infergrade.transport.heartbeat_run_job")

                result = run_worker_once(
                    api_url="http://localhost:8000",
                    execution_mode="local_native",
                    worker_id="worker-1",
                )

        self.assertTrue(result["claimed"])
        self.assertTrue(result["completed"])
        claim_mock.assert_called_once()
        expected_output_dir = os.path.join(os.path.realpath(output_root), "run_example")
        self.assertEqual(fake_request.output_dir, expected_output_dir)
        upload_mock.assert_called_once_with(
            expected_output_dir,
            "http://localhost:8000",
            run_id="run_example",
            run_token=None,
            api_token=None,
        )

    def test_worker_sanitizes_traversal_output_dir_and_run_id(self):
        claimed_run = {
            "run_id": "../run/escape",
            "run_config_id": "rcfg_example",
            "execution_mode": "local_native",
            "output_dir": "runs/../../escape",
            "cloud": None,
        }
        fake_request = mock.Mock()
        fake_request.execution_mode = "local_native"
        fake_request.resume = False
        fake_request.output_dir = None
        fake_request.cloud_provider = None
        fake_request.cloud_instance_type = None

        with tempfile.TemporaryDirectory() as output_root:
            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch.dict("os.environ", {"INFERGRADE_RUNNER_OUTPUT_ROOT": output_root}, clear=False)
                )
                _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": claimed_run})
                _patch(stack, "infergrade.transport.fetch_run_config", return_value={"request": {"run": {}}})
                _patch(stack, "infergrade.worker.job.request_from_run_config_document", return_value=fake_request)
                _patch(stack, "infergrade.worker.job.run_doctor", return_value={"ok": True, "checks": []})
                _patch(
                    stack,
                    "infergrade.worker.job.run_infergrade",
                    side_effect=lambda request, emit_progress=None: {
                        "bundle_id": "qb_bundle",
                        "output_dir": request.output_dir,
                    },
                )
                upload_mock = _patch(stack, "infergrade.transport.upload_run_bundle", return_value={"stored": True})
                _patch(
                    stack,
                    "infergrade.transport.complete_run_job",
                    return_value={"run": {"run_id": claimed_run["run_id"], "status": "completed"}},
                )
                _patch(stack, "infergrade.transport.heartbeat_run_job")

                result = run_worker_once(
                    api_url="http://localhost:8000",
                    execution_mode="local_native",
                    worker_id="worker-1",
                )

            expected_output_dir = os.path.join(os.path.realpath(output_root), "_run_escape")
            self.assertTrue(result["claimed"])
            self.assertEqual(fake_request.output_dir, expected_output_dir)
            upload_mock.assert_called_once_with(
                expected_output_dir,
                "http://localhost:8000",
                run_id="../run/escape",
                run_token=None,
                api_token=None,
            )

    def test_worker_once_fails_when_preflight_fails(self):
        claimed_run = {
            "run_id": "run_example",
            "run_config_id": "rcfg_example",
            "execution_mode": "local_container",
            "output_dir": "runs/run_example",
            "cloud": None,
        }
        run_config = {
            "run_config_id": "rcfg_example",
            "request": {
                "run": {
                    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    "backend": "llama.cpp",
                    "tier": "canary",
                }
            },
        }
        fake_request = mock.Mock()
        fake_request.execution_mode = "local_container"
        fake_request.resume = False
        fake_request.output_dir = None
        fake_request.cloud_provider = None
        fake_request.cloud_instance_type = None

        with ExitStack() as stack:
            _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": claimed_run})
            _patch(stack, "infergrade.transport.fetch_run_config", return_value=run_config)
            _patch(stack, "infergrade.worker.job.request_from_run_config_document", return_value=fake_request)
            _patch(
                stack,
                "infergrade.worker.job.run_doctor",
                return_value={
                    "ok": False,
                    "checks": [
                        {"id": "docker_daemon", "status": "error", "message": "Docker daemon is not reachable."}
                    ],
                },
            )
            fail_mock = _patch(
                stack,
                "infergrade.transport.fail_run_job",
                return_value={"run": {"run_id": "run_example", "status": "failed"}},
            )
            _patch(stack, "infergrade.transport.heartbeat_run_job")

            result = run_worker_once(
                api_url="http://localhost:8000",
                execution_mode="local_container",
                worker_id="worker-1",
            )

        self.assertTrue(result["claimed"])
        self.assertFalse(result["completed"])
        self.assertIn("Preflight failed", result["error"])
        fail_mock.assert_called_once()
        self.assertEqual(fail_mock.call_args.kwargs["error_code"], "missing_runtime_image")
        self.assertTrue(fail_mock.call_args.kwargs["recovery"])
        failure_timing = fail_mock.call_args.kwargs["details"]["lifecycle_timing"]
        self.assertEqual(failure_timing["timing_version"], "run_lifecycle_timing_v1")
        self.assertEqual(failure_timing["phases"]["preflight"]["status"], "failed")
        self.assertIsNotNone(failure_timing["phases"]["preflight"]["elapsed_seconds"])
        self.assertNotIn("output_dir", json.dumps(failure_timing))

    def test_interrupt_survives_each_failure_reporting_error(self):
        for broken in ("timing", "desktop", "stderr", "lease"):
            with self.subTest(broken=broken), ExitStack() as stack:
                stop = KeyboardInterrupt()
                stack.enter_context(mock.patch.dict(os.environ, {"INFERGRADE_DESKTOP_EVENTS": "1"}))
                if broken == "lease":
                    lease = mock.MagicMock()
                    lease.__exit__.side_effect = OSError("lease release failed")
                    _patch(stack, "infergrade.worker.job._ClaimedJob.fetch_request")
                    _patch(stack, "infergrade.worker.job.request_cache_lease", return_value=lease)
                    _patch(stack, "infergrade.worker.job._ClaimedJob.preflight", side_effect=stop)
                else:
                    _patch(stack, "infergrade.worker.job._ClaimedJob.fetch_request", side_effect=stop)
                if broken == "timing":
                    _patch(stack, "infergrade.worker.job._ClaimedJob._timing", side_effect=ValueError("bad timing"))
                fail = _patch(stack, "infergrade.transport.fail_run_job")
                messages = []

                def emit(message):
                    messages.append(message)
                    if broken == ("desktop" if message.startswith(DESKTOP_EVENT_PREFIX) else "stderr"):
                        raise BrokenPipeError()

                with self.assertRaises(KeyboardInterrupt) as caught:
                    execute_run_job("http://localhost", {"run_id": "example"}, "worker", emit_progress=emit)
                self.assertIs(caught.exception, stop)
                fail.assert_called_once()
                self.assertEqual(fail.call_args.kwargs["error_code"], "runner_interrupted")
                self.assertEqual(len(messages), 2)
                self.assertTrue(messages[0].startswith(DESKTOP_EVENT_PREFIX))
                self.assertIn("Check its status in Hub", messages[1])

    def test_interruption_reports_only_what_runner_knows(self):
        claim = {"run_id": "run_interrupted", "run_config_id": "cfg"}
        config = {"run_config_id": "cfg", "request": {"run": {"model": "fixture", "backend": "llama.cpp", "tier": "canary"}}}
        for after_upload, fail_response in (
            (False, (200, {})),
            (True, (409, {"error": "run_not_failable"})),
            (True, RunnerConnectionError("Hub unavailable")),
        ):
            with self.subTest(after_upload=after_upload, fail_response=fail_response), tempfile.TemporaryDirectory() as root:
                messages = []
                lease_events = []
                env = {"INFERGRADE_DESKTOP_EVENTS": "1", "INFERGRADE_RUNNER_OUTPUT_ROOT": root}
                execute = mock.Mock(return_value={"bundle_id": "bundle", "output_dir": root})
                upload = mock.Mock(return_value={"stored": True})
                if not after_upload:
                    execute.side_effect = KeyboardInterrupt
                responses = [KeyboardInterrupt, fail_response] if after_upload else [fail_response]
                with mock.patch.dict(os.environ, env), mock.patch.multiple(
                    "infergrade.transport",
                    claim_run_job=mock.Mock(return_value={"run": claim}),
                    fetch_run_config=mock.Mock(return_value=config),
                    heartbeat_run_job=mock.Mock(),
                    upload_run_bundle=upload,
                ), mock.patch.multiple(
                    "infergrade.worker.job",
                    request_cache_lease=mock.Mock(return_value=_record_lease(lease_events)),
                    run_doctor=mock.Mock(return_value={"ok": True}),
                    run_infergrade=execute,
                ), mock.patch("infergrade.transport._json_request", side_effect=responses) as http:
                    with self.assertRaises(KeyboardInterrupt):
                        run_worker_once(
                            "http://localhost:8000", "local_native", worker_id="worker-1",
                            simulate=True, emit_progress=messages.append,
                        )

                execute.assert_called_once()
                self.assertEqual(lease_events, ["acquired", "released"])
                self.assertEqual(upload.call_count, int(after_upload))
                paths = [call.args[1] for call in http.call_args_list]
                expected = ["/v1/runs/run_interrupted/complete"] if after_upload else []
                self.assertEqual(paths, expected + ["/v1/runs/run_interrupted/fail"])
                report = http.call_args.kwargs["payload"]
                self.assertEqual(report["worker_id"], "worker-1")
                self.assertEqual(report["error_code"], "runner_interrupted")
                self.assertEqual(report["message"], "Runner was interrupted before it could confirm completion.")
                self.assertEqual(report["recovery"], [{
                    "label": "Check the run in Hub",
                    "detail": "If Hub offers a retry, Runner may reuse completed stages.",
                }])
                events = [
                    json.loads(line[len(DESKTOP_EVENT_PREFIX):])
                    for line in messages if line.startswith(DESKTOP_EVENT_PREFIX)
                ]
                self.assertEqual(events[-1]["phase"], "Interrupted")
                self.assertEqual(events[-1]["description"], report["message"])
                self.assertNotIn("Complete", [event["phase"] for event in events])
                self.assertEqual(messages[-1], "Run run_interrupted interrupted. Check its status in Hub before retrying.")

    def test_cloud_worker_passes_provider_filters_when_claiming(self):
        with mock.patch("infergrade.transport.claim_run_job", return_value={"run": None}) as claim_mock:
            result = run_worker_once(
                api_url="http://localhost:8000",
                execution_mode="cloud_container",
                worker_id="worker-cloud-1",
                provider_id="modal",
                instance_type_id="a10g",
                hostname="cloud-host-1",
            )

        self.assertFalse(result["claimed"])
        claim_mock.assert_called_once_with(
            "http://localhost:8000",
            worker_id="worker-cloud-1",
            execution_mode="cloud_container",
            api_token=None,
            run_token=None,
            run_id=None,
            run_config_id=None,
            provider_id="modal",
            instance_type_id="a10g",
            hostname="cloud-host-1",
        )

    def test_run_token_uses_run_scoped_upload(self):
        claimed_run = {
            "run_id": "run_example",
            "run_config_id": "rcfg_example",
            "execution_mode": "local_container",
            "output_dir": "runs/run_example",
            "cloud": None,
        }
        run_config = {
            "run_config_id": "rcfg_example",
            "request": {"run": {"model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "backend": "llama.cpp", "tier": "canary"}},
        }
        fake_request = mock.Mock()
        fake_request.execution_mode = "local_container"
        fake_request.resume = False
        fake_request.output_dir = None
        fake_request.cloud_provider = None
        fake_request.cloud_instance_type = None

        with ExitStack() as stack:
            _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": claimed_run})
            _patch(stack, "infergrade.transport.fetch_run_config", return_value=run_config)
            _patch(stack, "infergrade.worker.job.request_from_run_config_document", return_value=fake_request)
            _patch(stack, "infergrade.worker.job.run_doctor", return_value={"ok": True, "checks": []})
            _patch(
                stack,
                "infergrade.worker.job.run_infergrade",
                return_value={"bundle_id": "qb_bundle", "output_dir": "runs/run_example"},
            )
            scoped_upload_mock = _patch(stack, "infergrade.transport.upload_run_bundle", return_value={"stored": True})
            _patch(
                stack,
                "infergrade.transport.complete_run_job",
                return_value={"run": {"run_id": "run_example", "status": "completed"}},
            )
            _patch(stack, "infergrade.transport.heartbeat_run_job")

            result = run_worker_once(
                api_url="http://localhost:8000",
                execution_mode="local_container",
                worker_id="worker-1",
                run_id="run_example",
                run_token="igrt_example",
            )

        self.assertTrue(result["completed"])
        scoped_upload_mock.assert_called_once_with(
            "runs/run_example",
            "http://localhost:8000",
            run_id="run_example",
            run_token="igrt_example",
            api_token=None,
        )

    def test_runner_session_token_uses_run_scoped_upload(self):
        claimed_run = {
            "run_id": "run_example",
            "run_config_id": "rcfg_example",
            "execution_mode": "local_container",
            "output_dir": "runs/run_example",
            "cloud": None,
        }
        run_config = {
            "run_config_id": "rcfg_example",
            "request": {"run": {"model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "backend": "llama.cpp", "tier": "canary"}},
        }
        fake_request = mock.Mock()
        fake_request.execution_mode = "local_container"
        fake_request.resume = False
        fake_request.output_dir = None
        fake_request.cloud_provider = None
        fake_request.cloud_instance_type = None

        with ExitStack() as stack:
            _patch(stack, "infergrade.transport.claim_run_job", return_value={"run": claimed_run})
            _patch(stack, "infergrade.transport.fetch_run_config", return_value=run_config)
            _patch(stack, "infergrade.worker.job.request_from_run_config_document", return_value=fake_request)
            _patch(stack, "infergrade.worker.job.run_doctor", return_value={"ok": True, "checks": []})
            _patch(
                stack,
                "infergrade.worker.job.run_infergrade",
                return_value={"bundle_id": "qb_bundle", "output_dir": "runs/run_example"},
            )
            scoped_upload_mock = _patch(stack, "infergrade.transport.upload_run_bundle", return_value={"stored": True})
            _patch(
                stack,
                "infergrade.transport.complete_run_job",
                return_value={"run": {"run_id": "run_example", "status": "completed"}},
            )
            _patch(stack, "infergrade.transport.heartbeat_run_job")
            _patch(stack, "infergrade.transport.heartbeat_runner")

            result = run_worker_once(
                api_url="http://localhost:8000",
                execution_mode="local_container",
                worker_id="worker-1",
                api_token="qbhr_runner_session",
            )

        self.assertTrue(result["completed"])
        scoped_upload_mock.assert_called_once_with(
            "runs/run_example",
            "http://localhost:8000",
            run_id="run_example",
            run_token=None,
            api_token="qbhr_runner_session",
        )

    def test_progress_percent_uses_capability_case_progress(self):
        payload = {
            "current_stage": "capability",
            "current_detail": "multi_turn_chat_memory_v1",
            "capability_benchmarks": {
                "multi_turn_chat_memory_v1": {
                    "status": "running",
                    "display_name": "Multi-turn chat memory",
                    "completed_cases": 5,
                    "total_cases": 5,
                    "progress_detail": "5/5",
                }
            },
        }
        self.assertGreater(progress_percent(payload), 52.0)
        self.assertLess(progress_percent(payload), 60.1)
        self.assertEqual(progress_detail(payload), "Multi-turn chat memory 5/5")
        with mock.patch("infergrade.progress.load_progress", return_value=payload):
            stage, hub_detail, desktop_detail, reported_percent = runtime_progress_update("runs/run_example")
        self.assertEqual(stage, "capability")
        self.assertEqual(hub_detail, "multi_turn_chat_memory_v1")
        self.assertEqual(desktop_detail, "Multi-turn chat memory 5/5")
        self.assertGreater(reported_percent, 52.0)

    def test_progress_percent_weights_planned_capability_cases_without_regressing(self):
        capability_benchmarks = {
            "ifeval": {
                "status": "running",
                "display_name": "IFEval",
                "completed_cases": 141,
                "total_cases": 541,
            },
            "multiturn_chat_memory_v1": {
                "status": "pending",
                "display_name": "Multi-turn chat memory",
                "completed_cases": 0,
                "total_cases": 5,
            },
            "assistant_compositional_instruction_v2": {
                "status": "pending",
                "display_name": "Compositional instruction following",
                "completed_cases": 0,
                "total_cases": 24,
            },
        }
        during_ifeval = progress_percent(
            {
                "current_stage": "capability",
                "current_detail": "ifeval",
                "capability_benchmarks": capability_benchmarks,
            }
        )
        self.assertEqual(during_ifeval, 51.0)

        capability_benchmarks["ifeval"]["status"] = "completed"
        capability_benchmarks["multiturn_chat_memory_v1"]["status"] = "running"
        after_transition = progress_percent(
            {
                "current_stage": "capability",
                "current_detail": "multiturn_chat_memory_v1",
                "capability_benchmarks": capability_benchmarks,
            }
        )
        self.assertGreaterEqual(after_transition, during_ifeval)

        capability_benchmarks["multiturn_chat_memory_v1"]["completed_cases"] = 3
        during_memory = progress_percent(
            {
                "current_stage": "capability",
                "current_detail": "multiturn_chat_memory_v1",
                "capability_benchmarks": capability_benchmarks,
            }
        )
        self.assertGreater(during_memory, after_transition)

    def test_progress_percent_uses_deployment_iteration_progress(self):
        payload = {
            "current_stage": "deployment",
            "request_context": {"deployment_profiles": ["interactive_chat_v1"]},
            "deployment_profiles": {
                "interactive_chat_v1": {
                    "status": "running",
                    "completed_iterations": 3,
                    "total_iterations": 7,
                }
            },
        }
        self.assertGreater(progress_percent(payload), 60.0)
        self.assertLess(progress_percent(payload), 94.1)

    def test_worker_loop_registers_runner_diagnostics(self):
        snapshot = {
            "environment": {"hardware_class": "apple_silicon"},
            "contract": {"publisher": "infergrade-runner", "contract_version": "0.1.0"},
            "diagnostics": {"status": "ready", "checks": []},
        }
        with ExitStack() as stack:
            _patch(stack, "infergrade.worker.listener.collect_runner_diagnostics", return_value=snapshot)
            register_mock = _patch(stack, "infergrade.transport.register_runner")
            _patch(stack, "infergrade.transport.heartbeat_runner")
            _patch(
                stack,
                "infergrade.worker.listener.run_worker_once",
                return_value={"claimed": True, "completed": True, "worker_id": "runner-1"},
            )

            result = run_worker_loop(
                api_url="http://localhost:8000",
                execution_mode="local_native",
                worker_id="runner-1",
                max_jobs=1,
            )

        self.assertEqual(result["processed_jobs"], 1)
        register_mock.assert_called_once()
        self.assertEqual(register_mock.call_args.kwargs["environment"], snapshot["environment"])
        self.assertEqual(register_mock.call_args.kwargs["contract"], snapshot["contract"])
        self.assertEqual(register_mock.call_args.kwargs["diagnostics"], snapshot["diagnostics"])

    def test_worker_loop_does_not_claim_connected_when_registration_is_rejected(self):
        messages = []
        with ExitStack() as stack:
            _patch(
                stack,
                "infergrade.worker.listener.collect_runner_diagnostics",
                return_value={"environment": {}, "contract": {}, "diagnostics": {}},
            )
            _patch(
                stack,
                "infergrade.transport.register_runner",
                side_effect=RunnerConnectionError(
                    "Runner registration rejected by Hub: HTTP 403: runner token is bound to another runner. Omit --worker-id to use the paired Runner identity, or re-pair this Runner."
                ),
            )
            heartbeat_mock = _patch(stack, "infergrade.transport.heartbeat_runner")
            once_mock = _patch(stack, "infergrade.worker.listener.run_worker_once")

            with self.assertRaisesRegex(
                RunnerConnectionError,
                r"Runner registration rejected by Hub.*Omit --worker-id",
            ):
                run_worker_loop(
                    api_url="http://localhost:8000",
                    execution_mode="local_native",
                    worker_id="wrong-label",
                    max_jobs=1,
                    emit_progress=messages.append,
                )

        heartbeat_mock.assert_not_called()
        once_mock.assert_not_called()
        self.assertFalse(any("Runner connected" in message for message in messages))

    def test_worker_loop_preserves_revoked_token_as_non_retryable_startup_failure(self):
        messages = []
        with ExitStack() as stack:
            _patch(
                stack,
                "infergrade.worker.listener.collect_runner_diagnostics",
                return_value={"environment": {}, "contract": {}, "diagnostics": {}},
            )
            _patch(
                stack,
                "infergrade.transport.register_runner",
                side_effect=RunnerTokenInvalidError("re-pair this Runner"),
            )
            heartbeat_mock = _patch(stack, "infergrade.transport.heartbeat_runner")
            once_mock = _patch(stack, "infergrade.worker.listener.run_worker_once")

            with self.assertRaises(RunnerTokenInvalidError):
                run_worker_loop(
                    api_url="http://localhost:8000",
                    execution_mode="local_native",
                    worker_id="runner-revoked",
                    max_jobs=1,
                    emit_progress=messages.append,
                )

        heartbeat_mock.assert_not_called()
        once_mock.assert_not_called()
        self.assertFalse(any("Runner connected" in message for message in messages))

    def test_worker_loop_does_not_claim_connected_when_initial_heartbeat_is_rejected(self):
        messages = []
        with ExitStack() as stack:
            _patch(
                stack,
                "infergrade.worker.listener.collect_runner_diagnostics",
                return_value={"environment": {}, "contract": {}, "diagnostics": {}},
            )
            _patch(stack, "infergrade.transport.register_runner")
            _patch(
                stack,
                "infergrade.transport.heartbeat_runner",
                side_effect=RunnerConnectionError(
                    "Runner readiness heartbeat rejected by Hub: HTTP 404: runner not found."
                ),
            )
            once_mock = _patch(stack, "infergrade.worker.listener.run_worker_once")

            with self.assertRaisesRegex(
                RunnerConnectionError,
                r"Runner readiness heartbeat rejected by Hub.*runner not found",
            ):
                run_worker_loop(
                    api_url="http://localhost:8000",
                    execution_mode="local_native",
                    worker_id="runner-1",
                    max_jobs=1,
                    emit_progress=messages.append,
                )

        once_mock.assert_not_called()
        self.assertFalse(any("Runner connected" in message for message in messages))

    def test_worker_loop_announces_listening_once_and_suppresses_poll_spam(self):
        snapshot = {"environment": {}, "contract": {}, "diagnostics": {}}
        messages = []
        attempts = [
            {"claimed": False, "worker_id": "runner-1"},
            {"claimed": True, "completed": True, "worker_id": "runner-1"},
        ]
        with ExitStack() as stack:
            _patch(stack, "infergrade.worker.listener.collect_runner_diagnostics", return_value=snapshot)
            _patch(stack, "infergrade.transport.register_runner")
            _patch(stack, "infergrade.transport.heartbeat_runner")
            _patch(stack, "infergrade.worker.listener.time.sleep")
            once_mock = _patch(stack, "infergrade.worker.listener.run_worker_once", side_effect=attempts)

            result = run_worker_loop(
                api_url="http://localhost:8000",
                execution_mode="local_native",
                worker_id="runner-1",
                max_jobs=1,
                emit_progress=messages.append,
            )

        self.assertEqual(result["completed_jobs"], 1)
        self.assertEqual(messages.count("✓ Runner connected · waiting for benchmarks from InferGrade Hub."), 1)
        self.assertNotIn("No matching run jobs are awaiting execution.", messages)
        self.assertTrue(all(call.kwargs["emit_idle_status"] is False for call in once_mock.call_args_list))

    def test_worker_loop_retries_after_claim_error(self):
        snapshot = {
            "environment": {"hardware_class": "apple_silicon"},
            "contract": {"publisher": "infergrade-runner", "contract_version": "0.1.0"},
            "diagnostics": {"status": "ready", "checks": []},
        }
        messages = []
        attempts = [
            RuntimeError("temporary claim failure"),
            {"claimed": True, "completed": True, "worker_id": "runner-1"},
        ]

        def worker_once_side_effect(**_kwargs):
            next_attempt = attempts.pop(0)
            if isinstance(next_attempt, Exception):
                raise next_attempt
            return next_attempt

        with ExitStack() as stack:
            _patch(stack, "infergrade.worker.listener.collect_runner_diagnostics", return_value=snapshot)
            _patch(stack, "infergrade.transport.register_runner")
            heartbeat_mock = _patch(stack, "infergrade.transport.heartbeat_runner")
            sleep_mock = _patch(stack, "infergrade.worker.listener.time.sleep")
            _patch(stack, "infergrade.worker.listener.run_worker_once", side_effect=worker_once_side_effect)

            result = run_worker_loop(
                api_url="http://localhost:8000",
                execution_mode="local_native",
                worker_id="runner-1",
                max_jobs=1,
                emit_progress=messages.append,
            )

        self.assertEqual(result["processed_jobs"], 1)
        self.assertEqual(result["completed_jobs"], 1)
        self.assertIn("Hub connection interrupted: temporary claim failure. Retrying quietly.", messages)
        self.assertIn("✓ Hub connection restored.", messages)
        sleep_mock.assert_called_once()
        self.assertTrue(
            any(
                "Last claim failed: temporary claim failure." == call.kwargs.get("metadata", {}).get("message")
                for call in heartbeat_mock.call_args_list
            )
        )

    def test_worker_loop_retries_after_transient_api_disconnect(self):
        snapshot = {
            "environment": {"hardware_class": "apple_silicon"},
            "contract": {"publisher": "infergrade-runner", "contract_version": "0.1.0"},
            "diagnostics": {"status": "ready", "checks": []},
        }
        messages = []
        attempts = [
            urllib_error.URLError("connection refused"),
            {"claimed": True, "completed": True, "worker_id": "runner-1"},
        ]

        def worker_once_side_effect(**_kwargs):
            next_attempt = attempts.pop(0)
            if isinstance(next_attempt, Exception):
                raise next_attempt
            return next_attempt

        with ExitStack() as stack:
            _patch(stack, "infergrade.worker.listener.collect_runner_diagnostics", return_value=snapshot)
            _patch(stack, "infergrade.transport.register_runner")
            _patch(
                stack, "infergrade.transport.heartbeat_runner", side_effect=[None, urllib_error.URLError("still down")]
            )
            sleep_mock = _patch(stack, "infergrade.worker.listener.time.sleep")
            _patch(stack, "infergrade.worker.listener.run_worker_once", side_effect=worker_once_side_effect)

            result = run_worker_loop(
                api_url="http://localhost:8000",
                execution_mode="local_native",
                worker_id="runner-1",
                max_jobs=1,
                emit_progress=messages.append,
            )

        self.assertEqual(result["processed_jobs"], 1)
        self.assertEqual(result["completed_jobs"], 1)
        self.assertTrue(any("Hub connection interrupted:" in message and "connection refused" in message for message in messages))
        self.assertIn("✓ Hub connection restored.", messages)
        self.assertFalse(any("Runner heartbeat failed:" in message for message in messages))
        sleep_mock.assert_called_once()

    def test_worker_loop_summarizes_and_deduplicates_html_outages(self):
        snapshot = {"environment": {}, "contract": {}, "diagnostics": {}}
        messages = []
        html_502 = RuntimeError("<!DOCTYPE html><html><head><title>502</title></head><body>private proxy page</body></html>")
        attempts = [
            html_502,
            RuntimeError(str(html_502)),
            {"claimed": True, "completed": True, "worker_id": "runner-1"},
        ]

        with ExitStack() as stack:
            _patch(stack, "infergrade.worker.listener.collect_runner_diagnostics", return_value=snapshot)
            _patch(stack, "infergrade.transport.register_runner")
            _patch(stack, "infergrade.transport.heartbeat_runner")
            sleep_mock = _patch(stack, "infergrade.worker.listener.time.sleep")
            _patch(stack, "infergrade.worker.listener.run_worker_once", side_effect=attempts)

            result = run_worker_loop(
                api_url="http://localhost:8000",
                execution_mode="local_native",
                worker_id="runner-1",
                max_jobs=1,
                emit_progress=messages.append,
            )

        self.assertEqual(result["completed_jobs"], 1)
        self.assertEqual(messages.count("Hub connection interrupted: Hub returned HTTP 502. Retrying quietly."), 1)
        self.assertEqual(messages.count("✓ Hub connection restored."), 1)
        self.assertFalse(any("<!DOCTYPE" in message or "private proxy page" in message for message in messages))
        self.assertEqual(sleep_mock.call_count, 2)

    def test_listener_error_summary_redacts_and_bounds_unstructured_errors(self):
        summary = _listener_error_summary(RuntimeError("Bearer qbhr_secret " + ("failure " * 100)))

        self.assertNotIn("qbhr_secret", summary)
        self.assertIn("Bearer [redacted]", summary)
        self.assertLessEqual(len(summary), 180)

    def test_run_upload_http_errors_preserve_phase(self):
        for status in (400, 401, 403, 404, 409, 413, 429, 500, 502, 503, 504):
            for body in ({}, {"error": {"message": "HTTP GET failed: private-detail"}}):
                with self.subTest(status=status, body=bool(body)):
                    with mock.patch("infergrade.transport.bundle_payload", return_value={}), \
                            mock.patch("infergrade.transport._json_request", return_value=(status, body)) as post:
                        with self.assertRaises(RuntimeError) as caught:
                            upload_run_bundle("fixture", "https://example.invalid", "test-run")
                    post.assert_called_once()
                    failure = classify_worker_failure(caught.exception)
                    self.assertEqual(failure["error_code"], "bundle_upload_failed")
                    self.assertIn(str(status), failure["message"])
                    self.assertTrue(failure["recovery"])
                    self.assertNotIn("Hugging Face", str(failure))
                    self.assertNotIn("private-detail", str(failure))

    def test_same_status_during_download_still_reports_download_failure(self):
        for status in (403, 404, 429, 500, 502, 503, 504):
            with self.subTest(status=status):
                error = RuntimeError("HTTP GET failed with HTTP %d" % status)
                self.assertEqual(classify_worker_failure(error)["error_code"], "artifact_download_failed")

    def test_classify_worker_failure_maps_download_errors_to_actionable_code(self):
        failure = classify_worker_failure(
            RuntimeError("curl failed while downloading https://example.invalid/model.gguf: 404")
        )

        self.assertEqual(failure["error_code"], "artifact_download_failed")
        self.assertIn("Artifact download failed", failure["message"])
        self.assertTrue(failure["recovery"])
        self.assertIn("raw_error", failure["details"])

    def test_classify_worker_failure_distinguishes_recoverable_and_unqualified_specialized_runtimes(self):
        recoverable = classify_worker_failure(
            RuntimeError(
                "requires exact runtime target 'infergrade/prism/runtime.tar.gz' "
                "(runtime build %s)" % ("a" * 64)
            )
        )
        unsupported = classify_worker_failure(
            RuntimeError("signed catalog has no valid exact-artifact compatibility assertion for abc")
        )

        self.assertEqual(recoverable["error_code"], "specialized_runtime_required")
        self.assertIn("Install", recoverable["message"])
        self.assertEqual(
            recoverable["details"]["required_runtime"],
            {
                "target_name": "infergrade/prism/runtime.tar.gz",
                "runtime_build_id": "a" * 64,
            },
        )
        self.assertEqual(unsupported["error_code"], "specialized_artifact_unsupported")
        self.assertIn("reviewed alternative", unsupported["message"])

    def test_classify_worker_failure_treats_http_get_as_download_recovery(self):
        failure = classify_worker_failure(RuntimeError("HTTP GET failed with HTTP 503"))

        self.assertEqual(failure["error_code"], "artifact_download_failed")
        self.assertIn("download", failure["message"].lower())

    def test_classify_worker_failure_maps_low_disk_errors_to_actionable_code(self):
        failure = classify_worker_failure(
            RuntimeError("insufficient free disk space for artifact cache: 1.00 GB free, 5.00 GB required")
        )

        self.assertEqual(failure["error_code"], "insufficient_disk")
        self.assertIn("could not write", failure["message"])
        self.assertIn("raw_error", failure["details"])

    def test_classify_doctor_cache_low_disk_failure_uses_disk_error_code(self):
        failure = classify_worker_failure(
            RuntimeError("Preflight failed."),
            doctor_report={
                "ok": False,
                "checks": [
                    {
                        "id": "artifact_cache_dir",
                        "status": "error",
                        "message": "Insufficient free disk space.",
                        "details": {"path": "/tmp/cache"},
                    }
                ],
            },
        )

        self.assertEqual(failure["error_code"], "insufficient_disk")
        self.assertIn("artifact cache", failure["message"])
        self.assertIn("failed_check", failure["details"])

    def test_classify_doctor_stale_saved_runtime_enables_desktop_repair(self):
        failure = classify_worker_failure(
            RuntimeError("Preflight failed."),
            doctor_report={
                "ok": False,
                "checks": [
                    {
                        "id": "llama_cli_native",
                        "status": "error",
                        "message": "Native llama-cli is required for local_native llama.cpp runs.",
                        "details": {
                            "source": "managed_runtime",
                            "requested": "/missing/llama-cli",
                        },
                    }
                ],
            },
        )

        self.assertEqual(failure["error_code"], "runtime_selection_stale")
        self.assertIn("repair", failure["message"].lower())
        self.assertEqual(failure["details"]["failed_check"]["details"]["source"], "managed_runtime")

    def test_classify_doctor_missing_native_runtime_enables_managed_install(self):
        failure = classify_worker_failure(
            RuntimeError("Preflight failed."),
            doctor_report={
                "ok": False,
                "checks": [
                    {
                        "id": "llama_cli_native",
                        "status": "error",
                        "message": "Native llama-cli is required for local_native llama.cpp runs.",
                        "details": {"source": "system_path", "requested": "llama-cli"},
                    }
                ],
            },
        )

        self.assertEqual(failure["error_code"], "native_runtime_missing")
        self.assertIn("required", failure["message"].lower())


if __name__ == "__main__":
    unittest.main()
