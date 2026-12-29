"""Readiness for capability versus speed: the shared policy, opt-in checkpoints and the entry points that use them.

Only `infergrade run` and `run-config` opt in. Listener jobs, `benchmark-local` and default `run_infergrade` callers
keep the prior behavior. Offline only. A scripted fake host supplies machine-state samples whose macOS pressure level
changes when the fake adapter loads, answers or measures. No model, runtime, host command or network is used.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
import shlex
import shutil
import tempfile
import unittest
from unittest import mock

from infergrade import measurement_readiness as mr
from infergrade.adapters.llama_cpp import LlamaCppAdapter
from infergrade.cli import main
from infergrade.models import CapabilityExecution, DeploymentExecution, FidelityExecution, RunRequest
from infergrade import runner as runner_module
from infergrade.runner import run_infergrade
from infergrade.speed_bench import EXIT_DEFERRED, assess_readiness
from own_harness_cache import use_own_harness_cache


def setUpModule():
    use_own_harness_cache()


PROFILES = ["interactive_chat_v1", "batch_generation_v1"]
METRICS = {
    "ttft_p50_ms": 100.0, "ttft_p95_ms": 110.0, "latency_p50_ms": 400.0, "latency_p95_ms": 450.0,
    "decode_tokens_per_second_p50": 50.0, "decode_tokens_per_second_p95": 48.0,
    "request_throughput_per_minute": 150.0, "peak_vram_mb": 0.0, "load_time_ms": 250.0,
    "oom_or_failure_rate": 0.0, "deployment_confidence": 0.5,
}


def mac_state(level=1, free=55, swap=2048.0):
    return {"load_average_1m": 2.0, "memory_free_percent": free, "swap_used_mib": swap, "power_source": "ac",
            "memory_pressure_level": level}


def checkpoint(level=1, **state):
    return assess_readiness(mac_state(level, **state), "before_model_load")


class PolicyTests(unittest.TestCase):
    def test_only_a_normal_reading_is_ready(self):
        for purpose in mr.PURPOSES:
            for state in mr.STATES:
                decision = mr.decide({"pressure": "elevated", "level": state} if state in ("warning", "critical")
                                     else {"pressure": state}, purpose)["decision"]
                self.assertEqual(decision == mr.READY, state == "normal", (purpose, state))

    def test_capability_and_speed_differ_only_at_warning(self):
        expected = {
            "normal": (mr.READY, mr.READY),
            "warning": (mr.PROCEED_RECORDED, mr.DEFER),
            "critical": (mr.DEFER, mr.DEFER),
            "unknown": (mr.DEFER, mr.DEFER),
            "not_monitored": (mr.NOT_MONITORED, mr.NOT_MONITORED),
        }
        samples = {"normal": mac_state(1), "warning": mac_state(2), "critical": mac_state(4),
                   "unknown": mac_state(None), "not_monitored": {"load_average_1m": 1.0}}
        for state, (capability, speed) in expected.items():
            point = assess_readiness(samples[state], "before_model_load")
            self.assertEqual(mr.pressure_state(point), state)
            self.assertEqual(mr.decide(point, mr.CAPABILITY)["decision"], capability, state)
            self.assertEqual(mr.decide(point, mr.SPEED)["decision"], speed, state)
            self.assertEqual(mr.decide(point, mr.SPEED)["reason"], "pressure_%s" % state)

    def test_after_a_speed_measurement_nothing_defers_and_only_normal_is_verified(self):
        for state, level in (("normal", 1), ("warning", 2), ("critical", 4), ("unknown", 3)):
            decision = mr.decide(checkpoint(level), mr.SPEED, mr.AFTER)["decision"]
            self.assertEqual(decision, mr.READY if state == "normal" else mr.UNVERIFIED)
        with self.assertRaises(ValueError):
            mr.decide(checkpoint(1), mr.CAPABILITY, mr.AFTER)
        with self.assertRaises(ValueError):
            mr.decide(checkpoint(1), "quality")

    def test_unreadable_or_malformed_readings_are_unknown_never_normal(self):
        for level in (None, 0, 3, 5, "1", True, 1.0):
            self.assertEqual(mr.pressure_state(assess_readiness(mac_state(level), "s")), "unknown", level)
        for point in (None, [], {}, {"pressure": "passed"}, {"pressure": "elevated"},
                      {"pressure": "elevated", "level": "normal"}):
            self.assertEqual(mr.pressure_state(point), "unknown", point)
        self.assertEqual(mr.pressure_state(assess_readiness(None, "s")), "unknown")

    def test_no_numeric_threshold_on_free_memory_or_swap(self):
        point = checkpoint(1, free=3, swap=14000.0)  # large historical swap with normal pressure is common on macOS
        self.assertEqual(mr.decide(point, mr.SPEED)["decision"], mr.READY)
        self.assertEqual(mr.decide(checkpoint(2, free=90, swap=0.0), mr.SPEED)["decision"], mr.DEFER)

    def test_speed_policy_matches_speed_bench_except_for_unreadable_levels(self):
        for level in (1, 2, 4):
            self.assertTrue(mr.speed_policy_agrees_with_speed_bench(checkpoint(level)))
        self.assertTrue(mr.speed_policy_agrees_with_speed_bench({"pressure": "not_monitored"}))
        self.assertFalse(mr.speed_policy_agrees_with_speed_bench(checkpoint(None)))

    def test_messages_state_the_reason_and_never_claim_a_result(self):
        deferred = dict(checkpoint(4), **mr.decide(checkpoint(4), mr.CAPABILITY))
        text = mr.explain(deferred)
        for phrase in ("Deferred before loading the model", "critical", "Nothing more was launched",
                       "nothing was scored", "not a model result", "retry"):
            self.assertIn(phrase, text)
        unknown = dict(checkpoint(None), **mr.decide(checkpoint(None), mr.SPEED))
        self.assertIn("unknown, not passed", mr.explain(unknown))
        warned = dict(checkpoint(2), **mr.decide(checkpoint(2), mr.CAPABILITY))
        self.assertIn("never marked wrong", mr.explain(warned))
        self.assertIn("checked again before measurement", mr.explain(warned, speed_follows=True))
        self.assertNotIn("checked again", mr.explain(warned))
        after = dict(checkpoint(2), profile="p", stage="after_measurement", **mr.decide(checkpoint(2), mr.SPEED, mr.AFTER))
        self.assertIn("after measuring speed profile p", mr.explain(after))
        self.assertIn("result is unchanged", mr.explain(after))
        self.assertIsNone(mr.explain(dict(checkpoint(1), **mr.decide(checkpoint(1), mr.SPEED))))
        scope = " ".join(mr.NOT_MONITORED_SCOPE)
        self.assertIn("no continuous monitoring", scope)

    def test_run_readiness_samples_fail_closed_and_keep_earlier_attempts(self):
        def broken():
            raise OSError("sysctl unavailable")

        first = mr.RunReadiness(broken)
        with self.assertRaises(mr.MeasurementDeferred) as caught:
            first.gate("before_model_load", mr.CAPABILITY)
        self.assertEqual(caught.exception.exit_code, EXIT_DEFERRED)
        self.assertEqual(caught.exception.checkpoint["pressure_state"], "unknown")
        second = mr.RunReadiness(lambda: mac_state(1), prior=first.to_dict())
        second.gate("before_model_load", mr.CAPABILITY)
        record = second.to_dict()
        self.assertEqual([(c["attempt"], c["decision"]) for c in record["checkpoints"]],
                         [(1, mr.DEFER), (2, mr.READY)])
        self.assertEqual(mr.RunReadiness(lambda: mac_state(1), prior={"policy": "other", "checkpoints": [{}]})
                         .attempt, 1)
        with self.assertRaises(ValueError):
            mr.RunReadiness(None)

    def test_out_of_scope_runs_are_recorded_without_sampling(self):
        readiness = mr.RunReadiness(None, "simulated_run")
        point = readiness.gate("before_model_load", mr.SPEED)
        self.assertEqual((point["decision"], point["not_monitored_reason"]), (mr.NOT_MONITORED, "simulated_run"))
        self.assertNotIn("message", point)

    def test_non_macos_reading_is_said_once_and_recorded_every_time(self):
        readiness = mr.RunReadiness(lambda: {"load_average_1m": None})
        first = readiness.gate("before_artifact_resolution", mr.CAPABILITY)
        second = readiness.gate("before_model_load", mr.CAPABILITY)
        self.assertIn("unverified, not passed", first["message"])
        self.assertNotIn("message", second)
        self.assertEqual(len(readiness.to_dict()["checkpoints"]), 2)


class Host:
    """A fake macOS host. `script` maps adapter events to the pressure level that follows them."""

    def __init__(self, level=1, script=None):
        self.level, self.script, self.samples = level, dict(script or {}), []

    def event(self, name):
        if name in self.script:
            self.level = self.script[name]

    def sample(self):
        self.samples.append(self.level)
        if self.level == "raise":
            raise OSError("sysctl timed out")
        if self.level == "absent":
            return {"load_average_1m": 1.0}
        return mac_state(self.level)


class FakeNativeAdapter(LlamaCppAdapter):
    """In scope for readiness (native llama.cpp) but launches nothing."""

    def __init__(self, host):
        super().__init__()
        self.host, self.events = host, []

    def _did(self, name):
        self.events.append(name)
        self.host.event(name)

    def default_backend_flags(self):
        return []

    def resolve_version(self, simulate=False, request=None):
        return "version: 9994"

    def runtime_metadata(self, request):
        return {}

    def preflight_model(self, request):
        self._did("load")

    def run_capability(self, request, progress_callback=None):
        self._did("capability")
        return CapabilityExecution(
            use_case="general_assistant", suite_id=None, suite_ids=[], benchmark_tier="canary",
            benchmark_group_ids=[], benchmark_check_ids=[], components=[], score=None,
            score_method=None, component_scores={}, confidence=None, status="skipped",
        )

    def run_fidelity(self, request):
        return FidelityExecution(state="not_yet_measured")

    def run_deployment_profile(self, request, profile_id, progress_callback=None):
        self._did("speed:%s" % profile_id)
        return DeploymentExecution(profile_id=profile_id, metrics=dict(METRICS), status="completed")

    def release_preflight_server(self):
        self.events.append("release")


class NativeRunScaffold(unittest.TestCase):
    """Offline scaffold for a native llama.cpp run with a fake adapter and fake host. Defines no tests itself."""

    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="infergrade-readiness-")
        self.addCleanup(shutil.rmtree, self.tempdir)
        self.output_dir = os.path.join(self.tempdir, "bundle")
        # Inert stand-ins so the real runtime lock (and its resume guard) runs; they are fingerprinted, never executed.
        runtime_dir = os.path.join(self.tempdir, "llama-runtime")
        os.makedirs(runtime_dir)
        self.binaries = {}
        for role, name in (("cli", "llama-cli"), ("server", "llama-server"), ("perplexity", "llama-perplexity")):
            path = os.path.join(runtime_dir, name)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("#!/bin/sh\nexit 97\n")
            os.chmod(path, 0o755)
            self.binaries["llama_cpp_%s_path" % role] = path
        self.env = {"INFERGRADE_RUNTIME_CACHE_DIR": os.path.join(self.tempdir, "cache"), "HOME": self.tempdir,
                    "USERPROFILE": self.tempdir, "INFERGRADE_CONFIG_DIR": os.path.join(self.tempdir, "config")}

    def request(self, **overrides):
        values = dict(model="Qwen/Qwen3.5-4B", backend="llama.cpp", tier="canary", use_case="general_assistant",
                      execution_mode="local_native", deployment_profiles=list(PROFILES),
                      output_dir=self.output_dir, simulate=False, **self.binaries)
        values.update(overrides)
        return RunRequest(**values)

    def scaffold(self, stack, adapter, sample=None):
        """Patch the runner for an offline native run. `self.readiness_spy` records any readiness setup."""
        stack.enter_context(mock.patch("infergrade.runner.get_adapter", return_value=adapter))
        stack.enter_context(mock.patch("infergrade.runner.capture_environment",
                                       return_value={"accelerator_type": "metal", "accelerator_count": 1}))
        stack.enter_context(mock.patch.dict(os.environ, self.env))
        stack.enter_context(mock.patch("infergrade.runtime_locks.selected_llama_cpp_runtime", return_value=None))
        stack.enter_context(mock.patch("infergrade.native_ifeval.preflight",
                                       return_value={"protocol_id": "ifeval_native_packaged_v1"}))
        stack.enter_context(mock.patch("infergrade.runner.capture_machine_state",
                                       side_effect=sample or self.fail_if_sampled))
        self.readiness_spy = stack.enter_context(mock.patch("infergrade.runner._host_readiness",
                                                            side_effect=runner_module._host_readiness))

    def execute(self, request, adapter, sample=None, opt_in=True):
        messages = []
        with ExitStack() as stack:
            self.scaffold(stack, adapter, sample)
            if opt_in:
                result = run_infergrade(request, emit_progress=messages.append, measurement_readiness=True)
            else:
                result = run_infergrade(request, emit_progress=messages.append)
        return result, messages

    def fail_if_sampled(self):
        raise AssertionError("the host must not be sampled for this run")

    def progress(self):
        with open(os.path.join(self.output_dir, "progress.json"), encoding="utf-8") as handle:
            return json.load(handle)

    def readiness(self):
        return [(c["stage"], c.get("profile"), c["purpose"], c["decision"])
                for c in self.progress()["host_readiness"]["checkpoints"]]

    def result(self, profile):
        with open(os.path.join(self.output_dir, "results", "%s.json" % profile), encoding="utf-8") as handle:
            return json.load(handle)


class RunJobReadinessTests(NativeRunScaffold):
    """The checkpoints themselves, as seen by a caller that opted in."""

    def test_healthy_mixed_run_checks_capability_then_speed_and_results_are_unchanged(self):
        host = Host(1)
        adapter = FakeNativeAdapter(host)
        result, messages = self.execute(self.request(), adapter, host.sample)
        self.assertEqual(result["result_count"], 2)
        self.assertEqual(adapter.events[:2], ["load", "capability"])
        self.assertEqual(self.readiness(), [
            ("before_artifact_resolution", None, "capability", "ready"),
            ("before_model_load", None, "capability", "ready"),
            ("before_measurement", PROFILES[0], "speed", "ready"),
            ("after_measurement", PROFILES[0], "speed", "ready"),
            ("before_measurement", PROFILES[1], "speed", "ready"),
            ("after_measurement", PROFILES[1], "speed", "ready"),
        ])
        for profile in PROFILES:
            self.assertEqual(self.result(profile)["deployment"]["ttft_p50_ms"], METRICS["ttft_p50_ms"])
        self.assertFalse([m for m in messages if "pressure" in m])
        self.assertEqual(self.progress()["status"], "completed")

    def test_warning_during_capability_proceeds_and_speed_runs_once_pressure_returns_to_normal(self):
        host = Host(2, {"capability": 1})
        adapter = FakeNativeAdapter(host)
        result, messages = self.execute(self.request(), adapter, host.sample)
        self.assertEqual(result["result_count"], 2)
        self.assertEqual([d for _, _, _, d in self.readiness()][:3], ["proceed_recorded", "proceed_recorded", "ready"])
        self.assertTrue(any("Capability proceeds" in m and "checked again" in m for m in messages))
        self.assertIn("speed:%s" % PROFILES[0], adapter.events)

    def test_warning_that_persists_defers_speed_after_capability_then_resume_completes(self):
        host = Host(2)
        adapter = FakeNativeAdapter(host)
        with self.assertRaises(mr.MeasurementDeferred) as caught:
            self.execute(self.request(), adapter, host.sample)
        self.assertIn("Deferred before measuring speed profile %s" % PROFILES[0], str(caught.exception))
        self.assertIn("would slow the timing", str(caught.exception))
        self.assertEqual(adapter.events, ["load", "capability", "release"])  # nothing measured, probe released
        progress = self.progress()
        self.assertEqual((progress["status"], progress["current_stage"]), ("failed", "host_readiness"))
        self.assertNotIn(PROFILES[0], progress["deployment_profiles"])  # never started, so never a failed profile
        self.assertFalse(os.listdir(os.path.join(self.output_dir, "results")))
        self.assertEqual(self.readiness()[-1], ("before_measurement", PROFILES[0], "speed", "defer"))

        host.level = 1
        resumed = FakeNativeAdapter(host)
        result, _ = self.execute(self.request(resume=True), resumed, host.sample)
        self.assertEqual(result["result_count"], 2)
        attempts = [c["attempt"] for c in self.progress()["host_readiness"]["checkpoints"]]
        self.assertEqual(attempts, [1, 1, 1, 2, 2, 2, 2, 2, 2])

    def test_critical_after_resolution_defers_before_the_model_is_loaded(self):
        host = Host(1)
        adapter = FakeNativeAdapter(host)
        original = host.sample

        def rises_after_first():
            state = original()
            host.level = 4
            return state

        with self.assertRaises(mr.MeasurementDeferred) as caught:
            self.execute(self.request(), adapter, rises_after_first)
        self.assertIn("Deferred before loading the model", str(caught.exception))
        self.assertEqual(adapter.events, ["release"])
        self.assertEqual(self.readiness()[-1], ("before_model_load", None, "capability", "defer"))

    def test_unreadable_pressure_on_macos_defers_before_anything_starts(self):
        for level in ("raise", None):
            with self.subTest(level=level):
                self.output_dir = os.path.join(self.tempdir, "unreadable-%s" % level)
                host = Host(level)
                adapter = FakeNativeAdapter(host)
                with self.assertRaises(mr.MeasurementDeferred) as caught:
                    self.execute(self.request(), adapter, host.sample)
                self.assertIn("unknown, not passed", str(caught.exception))
                self.assertEqual(adapter.events, ["release"])
                self.assertEqual(self.readiness(), [("before_artifact_resolution", None, "capability", "defer")])

    def test_speed_only_run_defers_on_warning_before_loading(self):
        host = Host(2)
        adapter = FakeNativeAdapter(host)
        with self.assertRaises(mr.MeasurementDeferred):
            self.execute(self.request(capability="none"), adapter, host.sample)
        self.assertEqual(self.readiness(), [("before_artifact_resolution", None, "speed", "defer")])

    def test_pressure_during_a_measurement_marks_timing_unverified_and_defers_the_next(self):
        host = Host(1, {"speed:%s" % PROFILES[0]: 2})
        adapter = FakeNativeAdapter(host)
        messages = []
        with self.assertRaises(mr.MeasurementDeferred):
            with mock.patch("infergrade.runner._emit_progress", side_effect=lambda _, m: messages.append(m)):
                self.execute(self.request(), adapter, host.sample)
        self.assertEqual(self.readiness()[-2:], [("after_measurement", PROFILES[0], "speed", "unverified"),
                                                 ("before_measurement", PROFILES[1], "speed", "defer")])
        self.assertTrue(any("not verified as uncontended" in m for m in messages))
        # The completed profile's record is kept exactly as measured; the note lives only in progress.json.
        record = self.result(PROFILES[0])
        self.assertEqual(record["deployment"]["ttft_p50_ms"], METRICS["ttft_p50_ms"])
        self.assertNotIn("readiness", json.dumps(record))
        progress = self.progress()
        self.assertEqual(progress["deployment_profiles"][PROFILES[0]]["status"], "completed")
        self.assertNotIn(PROFILES[1], progress["deployment_profiles"])

    def test_non_macos_native_run_proceeds_as_not_monitored(self):
        host = Host("absent")
        adapter = FakeNativeAdapter(host)
        result, messages = self.execute(self.request(), adapter, host.sample)
        self.assertEqual(result["result_count"], 2)
        self.assertEqual({d for _, _, _, d in self.readiness()}, {"not_monitored"})
        self.assertEqual(len([m for m in messages if "not monitored" in m]), 1)

    def test_simulated_fake_and_container_runs_are_recorded_but_never_sampled(self):
        cases = (
            ("simulated", self.request(simulate=True), FakeNativeAdapter(Host()), "simulated_run"),
            ("container", self.request(execution_mode="local_container"), FakeNativeAdapter(Host()),
             "execution_mode_local_container"),
        )
        for name, request, adapter, reason in cases:
            with self.subTest(name):
                self.output_dir = request.output_dir = os.path.join(self.tempdir, name)
                with mock.patch("infergrade.runner.validate_request"):
                    self.execute(request, adapter)
                checkpoints = self.progress()["host_readiness"]["checkpoints"]
                self.assertTrue(checkpoints)
                self.assertEqual({c["not_monitored_reason"] for c in checkpoints}, {reason})

        fake = mock.MagicMock()
        fake.default_backend_flags.return_value = []
        fake.resolve_version.return_value = "version: 1"
        fake.runtime_metadata.return_value = {}
        fake.run_capability.return_value = FakeNativeAdapter(Host()).run_capability(None)
        fake.run_fidelity.return_value = FidelityExecution(state="not_yet_measured")
        fake.run_deployment_profile.side_effect = lambda request, profile_id, **_: DeploymentExecution(
            profile_id=profile_id, metrics=dict(METRICS), status="completed")
        self.output_dir = os.path.join(self.tempdir, "mock")
        self.execute(self.request(output_dir=self.output_dir), fake)
        reasons = {c["not_monitored_reason"] for c in self.progress()["host_readiness"]["checkpoints"]}
        self.assertEqual(reasons, {"adapter_not_native_llama_cpp"})

    def test_real_runs_still_hold_the_artifact_cache_read_lease(self):
        host = Host(1)
        with mock.patch("infergrade.cache_control.request_cache_lease") as lease:
            self.execute(self.request(), FakeNativeAdapter(host), host.sample)
        lease.assert_called_once()
        self.assertEqual(lease.call_args.args[0].output_dir, self.output_dir)

    def test_reusing_a_completed_bundle_takes_no_reading(self):
        host = Host(1)
        self.execute(self.request(), FakeNativeAdapter(host), host.sample)
        before = len(self.progress()["host_readiness"]["checkpoints"])
        self.execute(self.request(resume=True), FakeNativeAdapter(Host(4)))  # sampling would fail the test
        self.assertEqual(len(self.progress()["host_readiness"]["checkpoints"]), before)


PRESSURED = (("warning", 2), ("critical", 4), ("unreadable", "raise"), ("unsupported", None))


class DefaultCallersKeepPriorBehaviorTests(NativeRunScaffold):
    """Callers that do not opt in take no reading and lose no work, whatever the host reports."""

    def assert_no_readiness(self, host, messages=()):
        self.assertEqual(host.samples, [])
        self.readiness_spy.assert_not_called()
        self.assertNotIn("host_readiness", self.progress())
        self.assertFalse([m for m in messages if "pressure" in m or "Deferred" in m])

    def test_default_run_infergrade_takes_no_reading_and_finishes_under_any_pressure(self):
        for name, level in PRESSURED:
            with self.subTest(name):
                self.output_dir = os.path.join(self.tempdir, "default-%s" % name)
                host = Host(level)
                adapter = FakeNativeAdapter(host)
                result, messages = self.execute(self.request(), adapter, host.sample, opt_in=False)
                self.assertEqual(result["result_count"], 2)
                self.assertEqual(adapter.events[:2], ["load", "capability"])
                self.assertEqual([e for e in adapter.events if e.startswith("speed:")],
                                 ["speed:%s" % p for p in PROFILES])
                self.assertEqual(self.progress()["status"], "completed")
                self.assert_no_readiness(host, messages)

    def test_listener_job_under_persistent_warning_uploads_and_completes_as_before(self):
        """BR F1: a claimed Hub job keeps its finished capability work and reaches Hub completion."""
        from infergrade.worker import run_worker_once

        host = Host(2)
        adapter = FakeNativeAdapter(host)
        output_root = os.path.join(self.tempdir, "listener")
        messages = []
        with ExitStack() as stack:
            self.scaffold(stack, adapter, host.sample)
            stack.enter_context(mock.patch.dict(os.environ, {"INFERGRADE_RUNNER_OUTPUT_ROOT": output_root}))
            network = stack.enter_context(mock.patch("infergrade.transport.urllib_request.urlopen",
                                                     side_effect=AssertionError("no network in tests")))
            claim = stack.enter_context(mock.patch("infergrade.transport.claim_run_job", return_value={
                "run": {"run_id": "run_b2", "run_config_id": "cfg_b2"}}))
            stack.enter_context(mock.patch("infergrade.transport.fetch_run_config", return_value={}))
            stack.enter_context(mock.patch("infergrade.worker.job.request_from_run_config_document",
                                           side_effect=lambda payload, simulate=False: self.request(output_dir=None)))
            doctor = stack.enter_context(mock.patch("infergrade.worker.job.run_doctor",
                                                    return_value={"ok": True, "checks": []}))
            stack.enter_context(mock.patch("infergrade.transport.heartbeat_run_job"))
            stack.enter_context(mock.patch("infergrade.transport.heartbeat_runner"))
            upload = stack.enter_context(mock.patch("infergrade.transport.upload_run_bundle",
                                                    return_value={"stored": True}))
            complete = stack.enter_context(mock.patch("infergrade.transport.complete_run_job", return_value={
                "run": {"run_id": "run_b2", "status": "completed"}}))
            fail = stack.enter_context(mock.patch("infergrade.transport.fail_run_job"))
            outcome = run_worker_once(api_url="http://127.0.0.1:9", execution_mode="local_native",
                                      worker_id="worker_b2", emit_progress=messages.append)
        self.output_dir = os.path.join(os.path.realpath(output_root), "run_b2")
        self.assertTrue(outcome["claimed"])
        self.assertTrue(outcome["completed"], outcome)
        claim.assert_called_once()
        doctor.assert_called_once()  # the existing listener preflight guard still runs
        upload.assert_called_once()
        complete.assert_called_once()
        fail.assert_not_called()
        network.assert_not_called()
        self.assertEqual([e for e in adapter.events if e.startswith("speed:")], ["speed:%s" % p for p in PROFILES])
        self.assertEqual(sorted(os.listdir(os.path.join(self.output_dir, "results"))),
                         sorted("%s.json" % p for p in PROFILES))
        self.assert_no_readiness(host, messages)

    def test_benchmark_local_under_persistent_warning_finishes_and_keeps_its_result(self):
        """BR F2: `infergrade benchmark-local` keeps its fresh-directory, no-resume run whole."""
        import hashlib

        from infergrade import private_benchmark

        host = Host(2)
        adapter = FakeNativeAdapter(host)
        model = os.path.join(self.tempdir, "synthetic.gguf")
        with open(model, "wb") as handle:
            handle.write(b"synthetic control, not a model")
        with open(model, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        config = os.path.join(self.tempdir, "config")
        stdout, stderr = io.StringIO(), io.StringIO()
        with ExitStack() as stack:
            self.scaffold(stack, adapter, host.sample)
            stack.enter_context(mock.patch.object(private_benchmark, "_model_identity",
                                                  return_value=(digest, os.path.getsize(model), None)))
            stack.enter_context(mock.patch.object(private_benchmark, "runner_config_dir", return_value=config))
            stack.enter_context(mock.patch("infergrade.cuda_device_policy.apply_policy"))
            stack.enter_context(redirect_stdout(stdout))
            stack.enter_context(redirect_stderr(stderr))
            code = main(["benchmark-local", "--model-file", model,
                         "--llama-cpp-cli-path", self.binaries["llama_cpp_cli_path"],
                         "--llama-cpp-server-path", self.binaries["llama_cpp_server_path"], "--json"])
        self.assertEqual(code, 0)
        receipt = json.loads(stdout.getvalue())
        self.assertEqual(receipt["status"], "completed")
        self.output_dir = receipt["output_dir"]
        self.assertTrue(os.listdir(os.path.join(self.output_dir, "results")))
        self.assertIn("speed:interactive_chat_v1", adapter.events)
        self.assert_no_readiness(host, stderr.getvalue().splitlines())


class OptInEntryPointTests(NativeRunScaffold):
    """`infergrade run` and `run-config` opt in: a deferral exits 75 with the resume command, and resume completes."""

    def run_cli(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_run_defers_speed_after_capability_then_resume_completes(self):
        host = Host(2)
        argv = ["--all", "run", "--request-file", os.path.join(self.tempdir, "request.json"),
                "--output", self.output_dir, "--real-run"]
        with ExitStack() as stack:
            adapter = FakeNativeAdapter(host)
            self.scaffold(stack, adapter, host.sample)
            stack.enter_context(mock.patch("infergrade.cli.request_from_file",
                                           side_effect=lambda path, simulate=True, warn=None: self.request(output_dir=None)))
            code, stdout, stderr = self.run_cli(argv)
            self.assertEqual(code, EXIT_DEFERRED)
            self.assertEqual(stdout, "")
            self.assertIn("Deferred before measuring speed profile %s" % PROFILES[0], stderr)
            self.assertIn("this run's own model", stderr)
            self.assertIn("rerun the same command with --resume --output %s" % shlex.quote(self.output_dir), stderr)
            self.assertEqual(adapter.events, ["load", "capability", "release"])
            self.readiness_spy.assert_called_once()

            host.level = 1
            adapter.events.clear()
            code, stdout, stderr = self.run_cli(argv + ["--resume"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout)["result_count"], 2)
        self.assertEqual([e for e in adapter.events if e.startswith("speed:")], ["speed:%s" % p for p in PROFILES])
        attempts = [c["attempt"] for c in self.progress()["host_readiness"]["checkpoints"]]
        self.assertEqual(attempts, [1, 1, 1, 2, 2, 2, 2, 2, 2])

    def test_run_config_defers_before_anything_starts_then_resume_completes(self):
        host = Host(4)
        argv = ["--all", "run-config", "--api-url", "https://hub.example.invalid", "--run-config-id", "cfg_b2",
                "--output", self.output_dir, "--real-run"]
        with ExitStack() as stack:
            adapter = FakeNativeAdapter(host)
            self.scaffold(stack, adapter, host.sample)
            fetch = stack.enter_context(mock.patch("infergrade.cli.fetch_run_config", return_value={}))
            stack.enter_context(mock.patch("infergrade.cli.request_from_run_config_document",
                                           side_effect=lambda payload, simulate=True: self.request(output_dir=None)))
            code, stdout, stderr = self.run_cli(argv)
            self.assertEqual(code, EXIT_DEFERRED)
            self.assertEqual(stdout, "")
            self.assertIn("Deferred before resolving the model file", stderr)
            self.assertIn("--resume --output %s" % shlex.quote(self.output_dir), stderr)
            self.assertEqual(adapter.events, ["release"])
            self.assertEqual(self.readiness(), [("before_artifact_resolution", None, "capability", "defer")])

            host.level = 1
            code, stdout, stderr = self.run_cli(argv + ["--resume"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout)["result_count"], 2)
        self.assertEqual(fetch.call_count, 2)

    def test_help_states_the_scope(self):
        for command in ("run", "run-config"):
            with self.subTest(command):
                code = None
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    try:
                        main(["--all", command, "--help"])
                    except SystemExit as exc:
                        code = exc.code
                self.assertEqual(code, 0)
                text = " ".join(stdout.getvalue().split())
                for phrase in ("memory pressure", "exits 75", "--resume and the same --output",
                               "benchmark-local do not take these readings"):
                    self.assertIn(phrase, text)


class CliDeferralTests(unittest.TestCase):
    def test_local_run_deferral_exits_75_with_reason_and_no_result_json(self):
        deferral = mr.MeasurementDeferred("Deferred before loading the model: macOS reports critical memory "
                                          "pressure.", {"decision": "defer"})
        stdout, stderr = io.StringIO(), io.StringIO()
        request = RunRequest(model="example/model", backend="llama.cpp", tier="canary", simulate=False)
        with mock.patch("infergrade.cli.request_from_file", return_value=request), \
                mock.patch("infergrade.cli.run_infergrade", side_effect=deferral) as run_mock, \
                redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["--all", "run", "--request-file", "/tmp/request.json", "--real-run"])
        self.assertIs(run_mock.call_args.kwargs.get("measurement_readiness"), True)
        self.assertEqual(code, EXIT_DEFERRED)
        self.assertIn("critical memory pressure", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_other_failures_still_raise(self):
        request = RunRequest(model="example/model", backend="llama.cpp", tier="canary", simulate=False)
        with mock.patch("infergrade.cli.request_from_file", return_value=request), \
                mock.patch("infergrade.cli.run_infergrade", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                main(["--all", "run", "--request-file", "/tmp/request.json", "--real-run"])


if __name__ == "__main__":
    unittest.main()
