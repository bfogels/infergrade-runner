import assert from "node:assert/strict";
import test from "node:test";

import {
  assignmentClockTransition,
  assignmentEventRecovery,
  assignmentFailureRecovery,
  assignmentPreflightPresentation,
  assignmentProgressStage,
  assignmentStopped,
  assignmentWaiting,
  assignmentUnconfirmed,
  huggingFaceRefused,
  stoppedForSpace,
  stoppedRunStays,
  hubRunState,
  savedRunPanel,
  savedRunStanding,
  assignmentStageStates,
  assignmentTitleFromRunId,
  catalogRuntimeRepairRequirement,
  desktopReadinessPresentation,
  hubAuthenticationFailure,
  connectionEndedLine,
  runReason,
  endedWithListener,
  engineFailureMessage,
  hubContactFromLine,
  hubNotReached,
  pairingFailureMessage,
  displayCacheArtifactName,
  firstRunHandoffFromDeepLink,
  firstRunHandoffFromParams,
  handoffListenerStartDisposition,
  isPairingIntentDeepLink,
  isTerminalHandoffStatus,
  normalizeDesktopApiUrl,
  observedRuntimeHandoffFromDeepLink,
  observedRuntimeHandoffFromParams,
  observedRuntimeUploadPresentation,
  requiredDesktopReadinessFailure,
  shouldPreserveObservedRuntimeStatus,
  shouldPreserveActiveAssignment,
  shouldClearCompletedHandoff,
  shouldAppendAssignmentEventLog,
  userSafeStartFailure,
  connectingFailure,
  connectionLines,
  userSafeUpdateFailure,
  runtimeUpdateNotice,
  serialTasks,
  assignmentUnderWay,
  connectionFailure,
  hubLacksRun,
  hubTrouble,
  resultUnconfirmed,
} from "./desktopHelpers.js";

test("maps assignment progress to stable user-facing stages", () => {
  assert.equal(assignmentProgressStage({ waitingForListener: true }), "");
  assert.equal(assignmentProgressStage({ phase: "Running", checkName: "artifact identity" }), "verify");
  assert.equal(assignmentProgressStage({ phase: "Running", checkName: "llama.cpp readiness check" }), "verify");
  assert.equal(assignmentProgressStage({ phase: "Running", checkName: "model load" }), "load");
  assert.equal(assignmentProgressStage({ phase: "Running", checkName: "assistant suite" }), "benchmark");
  assert.equal(assignmentProgressStage({ phase: "Uploading", progress: 94 }), "publish");
  assert.equal(assignmentProgressStage({ phase: "Complete", progress: 100 }), "complete");
});

test("the worker's own stage outranks the wording of a check, and progress is never a stage", () => {
  // Events as the worker sends them.
  const event = (phase, checkName, stage, progress) => assignmentProgressStage({ phase, checkName, preflightStage: stage, progress });
  // The readiness pass comes before any bytes are fetched: no stage yet.
  assert.equal(event("Preparing", "Claim-bound checks pending", "non_executing", 16), "");
  assert.equal(event("Preparing", "Local preflight", "", 12), "");
  assert.equal(event("Preparing", "Resolve exact artifact", "artifact", 24), "download");
  assert.equal(event("Preparing", "Bind immutable runtime", "runtime_lock", 30), "verify");
  // "runtime" in the check's name does not make loading the model a runtime check.
  assert.equal(event("Preparing", "Load model with locked runtime", "model_load", 36), "load");
  // 93% of the iterations and a finished benchmark are not an upload.
  assert.equal(event("Running", "deployment", "complete", 93), "benchmark");
  assert.equal(event("Finalizing", "finalization", "complete", 96), "benchmark");
  assert.equal(event("Uploading", "", "complete", 97), "publish");
  // Without a structured stage the phase still places a run.
  assert.equal(event("Running", "deployment", "", 93), "benchmark");
  assert.equal(event("Finalizing", "finalization", "", 96), "benchmark");
  assert.equal(event("Preparing", "Resolve configured backend", "", 30), "");
  assert.equal(event("", "", "", 0), "");
  assert.equal(event("Preparing", "Downloading model", "", 20), "download");
  // A state that is not a stage of the run names none, whatever its progress.
  for (const phase of ["New run needed", "Hub action needed", "Check in Hub"]) assert.equal(event(phase, "Terminal Hub handoff cleared", "", 100), "", phase);
  // An unknown structured stage is ignored, not trusted.
  assert.equal(event("Running", "assistant suite", "something_new", 50), "benchmark");
});

test("a stopped run is placed by what its failure names, never by its progress", () => {
  // The worker reports progress 100 with every failure and interruption.
  const stopped = (phase, checkName) => assignmentProgressStage({ phase, checkName, progress: 100 });
  // A failed download did not finish Download, let alone the stages after it.
  assert.equal(stopped("Needs attention", "Model download failed"), "download");
  assert.equal(stopped("Needs attention", "artifact_download_failed"), "download");
  // The last stage the worker reported does not place a run that has stopped.
  assert.equal(assignmentProgressStage({ phase: "Needs attention", checkName: "Model download failed", preflightStage: "complete", progress: 100 }), "download");
  assert.equal(assignmentProgressStage({ phase: "Interrupted", checkName: "runner_interrupted", preflightStage: "model_load", progress: 100 }), "");
  // Failures the stage list can place keep their place.
  assert.equal(stopped("Needs attention", "Model load"), "load");
  assert.equal(stopped("Needs attention", "Runtime installation required"), "verify");
  assert.equal(stopped("Needs attention", "Saved runtime needs repair"), "verify");
  assert.equal(stopped("Needs attention", "assistant suite"), "benchmark");
  assert.equal(stopped("Needs attention", "Upload unconfirmed"), "publish");
  assert.equal(stopped("Needs attention", "Completion unconfirmed"), "publish");
  assert.equal(stopped("Needs attention", "bundle_upload_failed"), "publish");
  // Where nothing names a stage, none is claimed.
  for (const unknown of ["See logs for recovery detail", "worker_execution_failed", "Choose reviewed artifact in Hub", "insufficient_disk", ""]) {
    assert.equal(stopped("Needs attention", unknown), "", unknown);
  }
  // An interrupted run is stopped too, and nothing says where.
  assert.equal(stopped("Interrupted", "runner_interrupted"), "");
  assert.equal(assignmentStopped("Interrupted"), true);
  assert.equal(assignmentStopped("needs attention"), true);
  for (const live of ["Running", "Preparing", "Uploading", "Finalizing", "Complete", "Ready to retry", "", undefined]) {
    assert.equal(assignmentStopped(live), false, String(live));
  }
});

test("accepts only the non-secret pairing intent deep link", () => {
  assert.equal(isPairingIntentDeepLink("infergrade-runner://open?intent=pair"), true);
  assert.equal(isPairingIntentDeepLink("infergrade-runner://open?intent=run"), false);
  assert.equal(isPairingIntentDeepLink("https://infergrade.com/?intent=pair"), false);
  assert.equal(isPairingIntentDeepLink("not a URL"), false);
});

test("turns runtime failures into actionable assignment recovery", () => {
  const required = assignmentFailureRecovery(
    "Cannot use runtime: requires exact runtime target 'infergrade/prism/runtime.tar.gz' (runtime build aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa)"
  );
  assert.equal(required.kind, "install_reviewed_runtime");
  assert.equal(required.requiredRuntime.targetName, "infergrade/prism/runtime.tar.gz");

  const unsupported = assignmentFailureRecovery(
    "the signed catalog has no valid exact-artifact compatibility assertion for abc"
  );
  assert.equal(unsupported.kind, "choose_reviewed_artifact");
  assert.match(unsupported.description, /choose the reviewed model alternative/i);

  const download = assignmentFailureRecovery("curl failed while downloading model: HTTP 404");
  assert.equal(download.kind, "retry_artifact_download");
  assert.match(download.description, /reconnect Hugging Face/i);
});

test("uses structured runtime requirements without depending on log-text parsing", () => {
  const recovery = assignmentEventRecovery({
    recovery_kind: "specialized_runtime_required",
    description: "This exact model needs a reviewed specialized runtime.",
    required_runtime: {
      target_name: "infergrade/prism/runtime.tar.gz",
      runtime_build_id: "A".repeat(64),
    },
  });
  assert.equal(recovery.kind, "install_reviewed_runtime");
  assert.equal(recovery.requiredRuntime.targetName, "infergrade/prism/runtime.tar.gz");
  assert.equal(recovery.requiredRuntime.runtimeBuildId, "a".repeat(64));

  const unsafe = assignmentEventRecovery({
    recovery_kind: "specialized_runtime_required",
    required_runtime: {
      target_name: "../runtime.tar.gz",
      runtime_build_id: "a".repeat(64),
    },
  });
  assert.equal(unsafe.kind, "unknown");
  assert.equal(unsafe.requiredRuntime, null);
});

test("maps structured saved-runtime failures to one-click repair", () => {
  assert.equal(assignmentEventRecovery({ recovery_kind: "runtime_selection_stale" }).kind, "repair_saved_runtime");
  assert.equal(assignmentEventRecovery({ recovery_kind: "native_runtime_missing" }).kind, "install_managed_runtime");
  assert.equal(
    assignmentEventRecovery({ recovery_kind: "specialized_artifact_unsupported" }).kind,
    "choose_reviewed_artifact"
  );
  assert.equal(assignmentEventRecovery({ recovery_kind: "artifact_download_failed" }).kind, "retry_artifact_download");
});

test("extracts only safe signed-catalog targets for runtime repair", () => {
  const required = catalogRuntimeRepairRequirement({
    selected_runtime: {
      selection: {
        catalog_assertion: { target_name: "infergrade/prism/runtime.tar.gz" },
        runtime_build: { runtime_build_id: "A".repeat(64) },
      },
    },
  });
  assert.deepEqual(required, {
    targetName: "infergrade/prism/runtime.tar.gz",
    runtimeBuildId: "a".repeat(64),
  });
  assert.equal(
    catalogRuntimeRepairRequirement({
      selected_runtime: {
        selection: {
          catalog_assertion: { target_name: "../runtime.tar.gz" },
          runtime_build: { runtime_build_id: "a".repeat(64) },
        },
      },
    }),
    null
  );
});

test("turns internal assignment ids into compact model-aware titles", () => {
  assert.equal(
    assignmentTitleFromRunId("run_qwen3_5_9b_complete_the_missing_benchmark_evidence_123"),
    "Qwen3.5-9B · benchmark evidence run"
  );
  assert.equal(assignmentTitleFromRunId("run_gemma_4_12b_reasoning_123"), "Gemma 4 12B · benchmark evidence run");
  assert.equal(assignmentTitleFromRunId("run_opaque_123"), "Hub benchmark run");
});

test("hides cache-address prefixes from model filenames", () => {
  assert.equal(displayCacheArtifactName("03b74727a860a563-Qwen3.5-9B-Q4_K_M.gguf"), "Qwen3.5-9B-Q4_K_M.gguf");
  assert.equal(displayCacheArtifactName("Qwen3.5-9B-Q4_K_M.gguf"), "Qwen3.5-9B-Q4_K_M.gguf");
});

test("maps expired and revoked Hub pairings to direct recovery copy", () => {
  assert.deepEqual(hubAuthenticationFailure('HTTP 401: {"error":"runner_token_expired"}'), {
    invalid: true,
    title: "Pairing expired",
    message: "This machine's Hub pairing expired. Pair it again to resume benchmark work.",
    status: "Pair again",
  });
  assert.equal(hubAuthenticationFailure("runner_token_revoked").title, "Pairing revoked");
  assert.equal(hubAuthenticationFailure("network unavailable").invalid, false);
});

test("expired pairing takes precedence over otherwise saved readiness state", () => {
  const presentation = desktopReadinessPresentation({
    paired: true,
    listening: false,
    runtimeAvailable: true,
    hubVerified: false,
    authFailure: hubAuthenticationFailure("runner_token_expired"),
  });
  assert.equal(presentation.title, "Pairing expired");
  assert.equal(presentation.hubFactState, "blocked");
  assert.equal(presentation.ready, false);
});

test("assignment clocks begin on claim, reset for a new run, and freeze on terminal phases", () => {
  const firstStart = new Date("2026-07-17T12:00:00Z");
  const claimTime = new Date("2026-07-17T12:01:00Z");
  const secondClaimTime = new Date("2026-07-17T12:05:00Z");

  assert.deepEqual(
    assignmentClockTransition({ runId: "run_1", phase: "Ready to claim", now: claimTime }),
    { startedAt: null, shouldRun: false }
  );
  assert.deepEqual(
    assignmentClockTransition({ previousStartedAt: firstStart, previousRunId: "run_1", runId: "run_2", phase: "Running", now: secondClaimTime }),
    { startedAt: secondClaimTime, shouldRun: true }
  );
  assert.deepEqual(
    assignmentClockTransition({ previousStartedAt: firstStart, previousRunId: "run_1", runId: "run_1", phase: "Needs attention", now: secondClaimTime }),
    { startedAt: firstStart, shouldRun: false }
  );
  // The same run, claimed again after it stopped, starts its clock again. A second word about the end does not.
  assert.deepEqual(
    assignmentClockTransition({ previousStartedAt: firstStart, previousRunId: "run_1", previousPhase: "Interrupted", runId: "run_1", phase: "Preparing", now: secondClaimTime }),
    { startedAt: secondClaimTime, shouldRun: true }
  );
  assert.deepEqual(
    assignmentClockTransition({ previousStartedAt: firstStart, previousRunId: "run_1", previousPhase: "Interrupted", runId: "run_1", phase: "Needs attention", now: secondClaimTime }),
    { startedAt: firstStart, shouldRun: false }
  );
  assert.deepEqual(
    assignmentClockTransition({ previousStartedAt: firstStart, previousRunId: "run_1", previousPhase: "Running", runId: "run_1", phase: "Finalizing", now: secondClaimTime }),
    { startedAt: firstStart, shouldRun: true }
  );
});

test("only a matching completed listener run clears its stored handoff", () => {
  assert.equal(shouldClearCompletedHandoff({ phase: "Complete", runId: "run_1", handoffRunId: "run_1" }), true);
  assert.equal(shouldClearCompletedHandoff({ phase: "Running", runId: "run_1", handoffRunId: "run_1" }), false);
  assert.equal(shouldClearCompletedHandoff({ phase: "Complete", runId: "run_2", handoffRunId: "run_1" }), false);
});

test("recognizes every terminal Hub handoff status", () => {
  assert.equal(isTerminalHandoffStatus("completed"), true);
  assert.equal(isTerminalHandoffStatus("failed"), true);
  assert.equal(isTerminalHandoffStatus("cancelled"), true);
  assert.equal(isTerminalHandoffStatus("running"), false);
  assert.equal(isTerminalHandoffStatus("queued"), false);
});

test("turns app-first preflight state into one honest next action", () => {
  assert.deepEqual(
    assignmentPreflightPresentation({ staleRuntimeCleared: true }),
    {
      kind: "runtime_repaired",
      blocking: true,
      phase: "Runtime needed",
      description:
        "InferGrade cleared a selected executable that no longer exists. Immutable runtime files were retained; choose the managed runtime or select an installed llama.cpp binary.",
      checkName: "Stale runtime selection cleared",
      progress: 100,
      waitingForListener: true,
    }
  );
  const queued = assignmentPreflightPresentation({
    runId: "run_queued",
    status: "awaiting_execution",
    listening: false,
    setupReady: true,
  });
  assert.equal(queued.kind, "assignment_ready_to_start");
  assert.match(queued.description, /exact artifact digest and model load remain pending/i);
  const ready = assignmentPreflightPresentation({
    runId: "run_queued",
    status: "awaiting_execution",
    listening: true,
    setupReady: true,
  });
  assert.equal(ready.kind, "assignment_ready_to_claim");
  assert.match(ready.description, /bind an immutable runtime/i);
  const terminal = assignmentPreflightPresentation({
    runId: "run_done",
    status: "completed",
    terminal: true,
    setupReady: true,
  });
  assert.equal(terminal.kind, "terminal_handoff_cleared");
  assert.match(terminal.description, /cleared the stale handoff/i);
});

test("preflight never treats an unobserved queue or running orphan as ready", () => {
  const noHandoff = assignmentPreflightPresentation({ setupReady: true });
  assert.equal(noHandoff.kind, "queue_unconfirmed");
  assert.match(noHandoff.description, /Open Hub to queue/i);

  const observedIdle = assignmentPreflightPresentation({ setupReady: true, observedIdle: true });
  assert.equal(observedIdle.kind, "queue_empty");
  assert.match(observedIdle.description, /no matching queued benchmark/i);

  const running = assignmentPreflightPresentation({
    runId: "run_stale_running",
    status: "running",
    setupReady: true,
    listening: false,
  });
  assert.equal(running.kind, "assignment_already_running");
  assert.match(running.description, /instead of starting duplicate work/i);
});

test("every listener start path blocks paused and already-running Hub handoffs", () => {
  const paused = handoffListenerStartDisposition({ runId: "run_paused", status: "paused" });
  assert.equal(paused.allowed, false);
  assert.equal(paused.kind, "assignment_paused");
  assert.equal(paused.presentation.blocking, true);
  assert.equal(
    assignmentPreflightPresentation({ runId: "run_paused", status: "paused", setupReady: false }).kind,
    "assignment_paused"
  );

  const running = handoffListenerStartDisposition({ runId: "run_running", status: "running" });
  assert.equal(running.allowed, false);
  assert.equal(running.kind, "assignment_already_running");
  assert.equal(running.presentation.blocking, true);
  assert.equal(
    assignmentPreflightPresentation({ runId: "run_running", status: "running", setupReady: false }).kind,
    "assignment_already_running"
  );

  const queued = handoffListenerStartDisposition({ runId: "run_queued", status: "awaiting_execution" });
  assert.equal(queued.allowed, true);
  assert.equal(queued.kind, "assignment_ready_to_start");
});

test("readiness checks preserve active assignment phases", () => {
  for (const phase of ["Preparing", "Downloading", "Running", "Uploading"]) {
    assert.equal(
      shouldPreserveActiveAssignment({ listening: true, runId: "run_active", phase }),
      true
    );
  }
  assert.equal(shouldPreserveActiveAssignment({ listening: false, runId: "run_active", phase: "Running" }), false);
  assert.equal(shouldPreserveActiveAssignment({ listening: true, runId: "", phase: "Running" }), false);
  assert.equal(shouldPreserveActiveAssignment({ listening: true, runId: "run_queued", phase: "Ready to claim" }), false);
});

test("logs assignment idle once per idle transition", () => {
  assert.equal(shouldAppendAssignmentEventLog("", "assignment_idle"), true);
  assert.equal(shouldAppendAssignmentEventLog("assignment_idle", "assignment_idle"), false);
  assert.equal(shouldAppendAssignmentEventLog("assignment_idle", "assignment_update"), true);
  assert.equal(shouldAppendAssignmentEventLog("assignment_update", "assignment_idle"), true);
});

test("requires an authenticated Hub check before presenting the Runner as ready", () => {
  assert.deepEqual(
    desktopReadinessPresentation({ paired: true, listening: true, runtimeAvailable: true, hubVerified: false }),
    {
      ready: false,
      title: "Verify Hub connection",
      message: "Pairing and runtime are available. Run the readiness check to verify Hub access.",
      hubFact: "Hub check needed",
      hubFactState: "warning",
    }
  );
  assert.equal(
    desktopReadinessPresentation({ paired: true, listening: true, runtimeAvailable: true, hubVerified: true }).ready,
    true
  );
  assert.equal(
    desktopReadinessPresentation({ paired: true, listening: false, runtimeAvailable: true, hubVerified: true }).title,
    "Ready to listen"
  );
  assert.equal(
    desktopReadinessPresentation({ paired: true, listening: true, runtimeAvailable: false, hubVerified: true }).title,
    "Runtime needed"
  );
});

test("explicit app preflight requires structured desktop readiness", () => {
  assert.match(requiredDesktopReadinessFailure(), /only available inside the desktop app/i);
  assert.match(
    requiredDesktopReadinessFailure({ sidecarAvailable: true, status: "fallback" }),
    /did not return a successful structured status/i
  );
  assert.match(
    requiredDesktopReadinessFailure({ sidecarAvailable: true, status: "error" }),
    /did not return a successful structured status/i
  );
  assert.equal(requiredDesktopReadinessFailure({ sidecarAvailable: true, status: "ok" }), null);
});

test("normalizes hosted and local desktop API URLs before sidecar invocation", () => {
  assert.equal(normalizeDesktopApiUrl(""), "https://api.infergrade.com/");
  assert.equal(normalizeDesktopApiUrl("api.infergrade.com"), "https://api.infergrade.com/");
  assert.equal(normalizeDesktopApiUrl("https://api.infergrade.com"), "https://api.infergrade.com/");
  assert.equal(normalizeDesktopApiUrl("localhost:8000"), "http://localhost:8000/");
  assert.equal(normalizeDesktopApiUrl("127.0.0.1:8000"), "http://127.0.0.1:8000/");
  assert.equal(normalizeDesktopApiUrl("http://127.0.0.1:8000"), "http://127.0.0.1:8000/");
});

test("rejects invalid or unsafe desktop API URLs with user-facing guidance", () => {
  assert.throws(
    () => normalizeDesktopApiUrl("api.infergrade.com bad"),
    /Enter a valid Hub API URL/
  );
  assert.throws(
    () => normalizeDesktopApiUrl("http://api.infergrade.com"),
    /Hosted Hub URLs must use HTTPS/
  );
});

test("parses token-free first-run handoff URLs", () => {
  assert.deepEqual(
    firstRunHandoffFromDeepLink(
      "infergrade-runner://first-run?first_run_run_id=run_123&first_run_worker_id=worker_456&first_run_api_url=https%3A%2F%2Fapi.infergrade.com&expected_runner_version=0.3.6&expected_contract_version=0.3.5"
    ),
    {
      runId: "run_123",
      workerId: "worker_456",
      apiUrl: "https://api.infergrade.com/",
      expectedRunnerVersion: "0.3.6",
      expectedContractVersion: "0.3.5",
    }
  );
  assert.deepEqual(
    firstRunHandoffFromParams(new URLSearchParams("run_id=run_abc&workerId=worker_def")),
    {
      runId: "run_abc",
      workerId: "worker_def",
      apiUrl: "",
      expectedRunnerVersion: "",
      expectedContractVersion: "",
    }
  );
});

test("parses localhost API URL handoffs for local Hub dogfood", () => {
  assert.deepEqual(
    firstRunHandoffFromParams(new URLSearchParams("run_id=run_local&first_run_api_url=http%3A%2F%2F127.0.0.1%3A8000")),
    {
      runId: "run_local",
      workerId: "",
      apiUrl: "http://127.0.0.1:8000/",
      expectedRunnerVersion: "",
      expectedContractVersion: "",
    }
  );
});

test("rejects first-run handoffs with sensitive parameters", () => {
  const rejected = [];
  assert.deepEqual(
    firstRunHandoffFromDeepLink(
      "infergrade-runner://first-run?first_run_run_id=run_123&upload_token=secret",
      (reason) => rejected.push(reason)
    ),
    { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" }
  );
  assert.equal(rejected[0], "sensitive handoff parameter");
});

test("rejects first-run handoffs with unsafe API URLs or version text", () => {
  const rejected = [];
  assert.deepEqual(
    firstRunHandoffFromDeepLink(
      "infergrade-runner://first-run?first_run_run_id=run_123&first_run_api_url=http%3A%2F%2Fapi.infergrade.com",
      (reason) => rejected.push(reason)
    ),
    { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" }
  );
  assert.deepEqual(
    firstRunHandoffFromDeepLink(
      "infergrade-runner://first-run?first_run_run_id=run_123&first_run_api_url=https%3A%2F%2Fevil.example",
      (reason) => rejected.push(reason)
    ),
    { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" }
  );
  assert.deepEqual(
    firstRunHandoffFromDeepLink(
      "infergrade-runner://first-run?first_run_run_id=run_123&first_run_api_url=https%3A%2F%2Fuser%3Apass%40api.infergrade.com",
      (reason) => rejected.push(reason)
    ),
    { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" }
  );
  assert.deepEqual(
    firstRunHandoffFromDeepLink(
      "infergrade-runner://first-run?first_run_run_id=run_123&first_run_api_url=https%3A%2F%2Fapi.infergrade.com%2F%3Fapi_key%3Dabc",
      (reason) => rejected.push(reason)
    ),
    { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" }
  );
  assert.deepEqual(
    firstRunHandoffFromDeepLink(
      "infergrade-runner://first-run?first_run_run_id=run_123&expected_runner_version=bearer-secret",
      (reason) => rejected.push(reason)
    ),
    { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" }
  );
  assert.equal(rejected[0], "invalid handoff API URL");
  assert.equal(rejected[1], "unapproved handoff API URL");
  assert.equal(rejected[2], "unapproved handoff API URL");
  assert.equal(rejected[3], "unapproved handoff API URL");
  assert.equal(rejected[4], "unsafe handoff version");
});

test("parses only the token-free observed-runtime deep link", () => {
  assert.deepEqual(
    observedRuntimeHandoffFromDeepLink(
      "infergrade-runner://observed-runtime?observed_run_id=obs_123&observed_api_url=https%3A%2F%2Fapi.infergrade.com"
    ),
    { observedRunId: "obs_123", apiUrl: "https://api.infergrade.com/" }
  );
  assert.deepEqual(
    observedRuntimeHandoffFromParams(
      new URLSearchParams("observed_run_id=obs_local&observed_api_url=http%3A%2F%2F127.0.0.1%3A8000")
    ),
    { observedRunId: "obs_local", apiUrl: "http://127.0.0.1:8000/" }
  );
});

test("observed upload presentation separates a completed check from an uploaded failure", () => {
  const completed = observedRuntimeUploadPresentation({
    suite_status: "completed",
    metrics: {
      completed_case_count: 5,
      expected_case_count: 5,
      exact_signed_integer_accuracy: 0.8,
    },
  });
  assert.equal(completed.tone, "good");
  assert.equal(completed.hubLabel, "Open observed result");
  assert.match(completed.message, /5\/5 completed · 80% exact/);
  assert.match(completed.message, /review the result and available next steps/);
  assert.match(completed.message, /does not yet verify the exact model artifact or runtime/);

  for (const summary of [
    {
      suite_status: "failed",
      metrics: { completed_case_count: 0, expected_case_count: 5, exact_signed_integer_accuracy: null },
    },
    {
      suite_status: "partial",
      metrics: { completed_case_count: 3, expected_case_count: 5, exact_signed_integer_accuracy: 0.4 },
    },
  ]) {
    const incomplete = observedRuntimeUploadPresentation(summary);
    assert.equal(incomplete.tone, "warning");
    assert.equal(incomplete.hubLabel, "Review observed result");
    assert.match(incomplete.message, /did not complete successfully/);
  }
  assert.equal(observedRuntimeUploadPresentation({
    suite_status: "failed",
    metrics: { completed_case_count: 0, expected_case_count: 5, exact_signed_integer_accuracy: null },
  }).message.includes("0% exact"), false);
});

test("observed completion distinguishes executed checks from correct answers", () => {
  for (const correct of [0, 1, 4, 5]) {
    const view = observedRuntimeUploadPresentation({
      suite_status: "completed",
      metrics: {
        completed_case_count: 5,
        expected_case_count: 5,
        correct_count: correct,
        exact_signed_integer_accuracy: correct / 5,
      },
    });
    assert.match(view.message, new RegExp(`${correct}/5 answers correct · 5/5 completed`));
    assert.equal(view.tone, correct === 0 ? "warning" : "good");
    assert.equal(view.message.includes("does not establish the model's broader ability"), correct === 0);
    assert.doesNotMatch(view.message, /did not complete successfully/);
    assert.equal(shouldPreserveObservedRuntimeStatus("obs_complete", view.status), false);
  }
  const legacy = observedRuntimeUploadPresentation({
    suite_status: "completed",
    metrics: { completed_case_count: 5, expected_case_count: 5, exact_signed_integer_accuracy: 0 },
  });
  assert.equal(legacy.tone, "warning");
  assert.match(legacy.message, /5\/5 completed · 0% exact/);
  assert.equal(legacy.hubLabel, "Review observed result");
  for (const [correct, accuracy] of [[5, 0], [0, 1]]) {
    const conflicting = observedRuntimeUploadPresentation({
      suite_status: "completed",
      metrics: { completed_case_count: 5, expected_case_count: 5, correct_count: correct, exact_signed_integer_accuracy: accuracy },
    });
    assert.equal(conflicting.tone, correct === 0 ? "warning" : "good");
    assert.equal(conflicting.message.includes("None of these answers passed"), correct === 0);
  }
});

test("observed failure recovery uses bounded hints without echoing server details", () => {
  for (const [hint, expected] of [
    ["load_model", "Load a model"],
    ["serve_one_model", "endpoint reports multiple models"],
    ["check_loaded_model", "intended model is still loaded"],
    ["start_local_server", "Start your local server"],
    ["check_server_load", "server timed out"],
    ["check_chat_response", "complete chat answer"],
  ]) {
    const view = observedRuntimeUploadPresentation({ suite_status: "failed", recovery_hint: hint });
    assert.equal(view.tone, "warning");
    assert.ok(view.message.includes(expected));
  }
  for (const hint of ["/Users/private/token=secret", "toString", "__proto__", null]) {
    const view = observedRuntimeUploadPresentation({ suite_status: "failed", recovery_hint: hint });
    assert.match(view.message, /Return to Hub to review it and start again/);
    assert.equal(view.message.includes("secret"), false);
  }
});

test("observed handoff status survives asynchronous startup updates", () => {
  assert.equal(shouldPreserveObservedRuntimeStatus("obs_123", "Listening"), true);
  assert.equal(shouldPreserveObservedRuntimeStatus("obs_123", "Pairing needed"), true);
  assert.equal(shouldPreserveObservedRuntimeStatus("obs_123", "Local check running"), false);
  assert.equal(shouldPreserveObservedRuntimeStatus("obs_123", "Local result needs review"), false);
  assert.equal(shouldPreserveObservedRuntimeStatus("", "Listening"), false);
});

test("observed-runtime handoffs keep one canonical loopback allowlist", () => {
  assert.deepEqual(
    observedRuntimeHandoffFromParams(
      new URLSearchParams("observed_run_id=obs_local&observed_api_url=http%3A%2F%2F%5B%3A%3A1%5D%3A8000")
    ),
    { observedRunId: "obs_local", apiUrl: "http://[::1]:8000/" }
  );
  for (const apiUrl of ["http://[0:0:0:0:0:0:0:1]:8000", "http://localhost.:8000"]) {
    assert.deepEqual(
      observedRuntimeHandoffFromParams(
        new URLSearchParams(`observed_run_id=obs_local&observed_api_url=${encodeURIComponent(apiUrl)}`)
      ),
      { observedRunId: "", apiUrl: "" }
    );
  }
});

test("rejects observed-runtime handoffs with extra or secret parameters", () => {
  const rejected = [];
  assert.deepEqual(
    observedRuntimeHandoffFromDeepLink(
      "infergrade-runner://observed-runtime?observed_run_id=obs_123&observed_api_url=https%3A%2F%2Fapi.infergrade.com&token=secret",
      (reason) => rejected.push(reason)
    ),
    { observedRunId: "", apiUrl: "" }
  );
  assert.match(rejected[0], /sensitive|unexpected/i);
  assert.deepEqual(
    observedRuntimeHandoffFromDeepLink(
      "infergrade-runner://first-run?observed_run_id=obs_123&observed_api_url=https%3A%2F%2Fapi.infergrade.com",
      (reason) => rejected.push(reason)
    ),
    { observedRunId: "", apiUrl: "" }
  );
  assert.deepEqual(
    observedRuntimeHandoffFromDeepLink(
      "infergrade-runner://observed-runtime:9999?observed_run_id=obs_123&observed_api_url=https%3A%2F%2Fapi.infergrade.com",
      (reason) => rejected.push(reason)
    ),
    { observedRunId: "", apiUrl: "" }
  );
});

test("rejects first-run handoffs with unsafe or sensitive identifier values", () => {
  const rejected = [];
  assert.deepEqual(
    firstRunHandoffFromDeepLink(
      "infergrade-runner://first-run?first_run_run_id=igrt_secret_token&first_run_worker_id=worker_456",
      (reason) => rejected.push(reason)
    ),
    { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" }
  );
  assert.deepEqual(
    firstRunHandoffFromParams(new URLSearchParams("run_id=run_abc/../../secret&workerId=worker_def")),
    { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" }
  );
  assert.equal(rejected[0], "unsafe handoff identifier");
});

test("rejects first-run handoffs from unexpected URL schemes", () => {
  const rejected = [];
  assert.deepEqual(
    firstRunHandoffFromDeepLink(
      "https://example.com/first-run?first_run_run_id=run_123",
      (reason) => rejected.push(reason)
    ),
    { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" }
  );
  assert.equal(rejected[0], "unexpected first-run handoff URL scheme");
});

test("maps noisy update failures to recoverable UI copy", () => {
  assert.equal(
    userSafeUpdateFailure("invalid release JSON"),
    "Update status is unavailable. You can still pair and start the Runner."
  );
});

test("a start that fails after connecting says what is left to do, without asking for a new code", () => {
  assert.match(userSafeStartFailure("Packaged Runner core is unavailable"), /the Runner core is not available\. Run the self-test in Settings, under Advanced\.$/);
  assert.match(userSafeStartFailure("something else"), /could not start\. The reason is in Activity, under Live Runner logs\.$/);
  for (const reason of ["Packaged Runner core is unavailable", "something else"])
    assert.doesNotMatch(userSafeStartFailure(reason), /code|pair/i);
});

test("Settings says what is known about the connection now", () => {
  const connected = { pairingRead: "known", paired: true, connectedBefore: true, label: "Mac" };
  const line = (state) => connectionLines({ ...connected, ...state })[0], below = (state) => connectionLines({ ...connected, ...state })[1];
  assert.equal(line({ listening: true }), "Connected and listening for Hub runs.");
  assert.equal(below({ listening: true }), "Connected to your Hub as Mac.");
  // Only a listener that is up and has Hub is called listening.
  for (const other of [{}, { starting: true }, { starting: true, listening: true }, { installing: true, starting: true }, { listening: true, offline: "unreachable" }, { offline: "unreachable" }, { offline: "unanswered" },
    { listenerEnded: "start", trouble: "Listening could not start." }, { listenerEnded: "later" }, { engineFailure: "llama.cpp could not be downloaded." }, { held: true }, { refused: true }, { refused: true, listening: true }, { paired: false }, { paired: false, connectedBefore: false }])
    assert.doesNotMatch(line(other), /listening for Hub runs\.$(?<!Not listening for Hub runs\.)/, JSON.stringify(other));
  // A stop that somebody asked for is said for as long as it takes, whatever was said before.
  for (const before of [{ listening: true }, { listening: true, offline: "unreachable" }, { listening: true, refused: true }, { listening: true, starting: true }]) assert.match(line({ ...before, stopping: true }), /^Stopping listening\./);
  assert.equal(line({ listening: true, paused: true }), "Connected and listening. New benchmarks are paused.");
  assert.match(line({ listening: true, replaced: true }), /^Listening with the connection it began with\./);
  // Home sends somebody here to try the stop again.
  for (const state of [{}, { paused: true }, { replaced: true }, { offline: "unreachable" }]) assert.match(line({ listening: true, stopFailed: true, ...state }), /^Listening did not stop yet\. Try again in a moment\./);
  assert.match(line({ listening: true, stopFailed: true, stopping: true }), /^Stopping listening\./);
  assert.match(below({ listening: true, replaced: true }), /choose Stop listening, then Start listening\.$/);
  // A refusal ends the connection, whatever else is known. Each trouble says what to do about it.
  assert.match(line({ refused: true, listening: true }), /has ended/);
  assert.match(below({ refused: true }), /Connect in browser/);
  for (const trouble of [{ offline: "unreachable" }, { offline: "unanswered" }, { listenerEnded: "start" }, { listenerEnded: "later" }, { engineFailure: "No." }]) assert.match(below(trouble), /choose Start listening\.$/);
  assert.equal(line({ listenerEnded: "start", trouble: "Why." }), "Connected. Why.");
  // Nobody is told that nothing is saved before that is known.
  const none = { paired: false, connectedBefore: false };
  assert.match(line({ ...none, pairingRead: "pending" }), /^Checking/);
  assert.match(line({ ...none, pairingRead: "failed" }), /^Could not read/);
  assert.equal(line(none), "Connect this machine");
  assert.match(line({ paired: false }), /cannot use this machine’s saved connection/);
});

test("the native side's words about its credential store become a next step", () => {
  for (const raw of ["could not load runner token: User canceled the operation.", "could not replace runner token after x: y", "could not open OS credential store: no", "could not save Runner profile: denied"])
    assert.match(connectingFailure(raw), /^This computer did not let Runner use its credential store.*then try again\.$/, raw);
  for (const plain of ["This machine is already connected. Disconnect it before connecting another account.", "Could not reach Hub. Check your connection and try again."]) assert.equal(connectingFailure(plain), plain);
  // While Runner goes on waiting for the approval, there is nothing to try again.
  assert.equal(connectingFailure("Could not reach Hub. Check your connection and try again.", { waiting: true }), "InferGrade cannot be reached at the moment. Runner keeps trying, and this code stays valid.");
  const trouble = "Hub could not finish this connection. Check your connection and try again.";
  assert.equal(connectingFailure(trouble, { waiting: true }), "InferGrade is having trouble. Runner keeps trying, and this code stays valid.");
  assert.equal(connectingFailure(trouble), trouble);
  for (const raw of ["Hub returned an invalid connection response.", "Could not read the Hub connection response."]) assert.match(connectingFailure(raw, { waiting: true }), /^InferGrade is having trouble\./, raw);
  assert.match(connectingFailure("could not replace runner token after x: y", { waiting: true }), /^This computer did not let Runner/);
});

test("trouble with Hub is told apart from everything else that can go wrong", () => {
  for (const line of ["Could not reach Hub worker endpoint: timed out", "Could not reach Hub endpoint: refused", "Could not reach Hub pairing endpoint: dns"])
    assert.equal(hubTrouble(line), "unreachable", line);
  for (const line of ["Hub worker request failed: HTTP 502: bad gateway", "Hub request failed with HTTP 503: busy", "Runner pairing failed: HTTP 500: oops", "Runner registration rejected by Hub: HTTP 503: busy"])
    assert.equal(hubTrouble(line), "unanswered", line);
  // A refusal is an answer, and a number in another sentence is no answer from Hub.
  for (const line of ["", undefined, "Hub request failed with HTTP 404: gone", "Hub worker request failed: HTTP 401: no", "Download failed: HTTP 503", "llama-server said: Hub request failed with HTTP 503: x"])
    assert.equal(hubTrouble(line), "", String(line));
  assert.equal(hubLacksRun("Hub request failed with HTTP 404: Run not found"), true);
  assert.equal(hubLacksRun("Hub request failed with HTTP 403: other machine"), true);
  for (const line of ["Hub request failed with HTTP 401: x", "Hub request failed with HTTP 503: x", "Runner pairing failed: HTTP 404: x", ""]) assert.equal(hubLacksRun(line), false, line);
});

test("a code that was not used up is not blamed, and one that was is", () => {
  for (const line of ["Hub URL is invalid. Use https://api.infergrade.com or a local http://localhost URL.", "Hub URL must include a host.", "Hosted Hub URLs must use HTTPS. HTTP is allowed only for localhost or loopback addresses."])
    assert.equal(pairingFailureMessage(line), "This Hub URL cannot be used. Check it, then try the same code again.", line);
  for (const line of ["could not open OS credential store: locked", "credential storage was canceled: user", "could not replace runner token after a: b"])
    assert.match(pairingFailureMessage(line), /did not let Runner save the connection.+get a new code in Hub\.$/, line);
  assert.doesNotMatch(pairingFailureMessage("something nobody expected"), /new code/);
});

test("a listener that ends mid-run leaves a reason for every phase the worker can be in", () => {
  for (const phase of ["Preparing", "Downloading", "Running", "Finalizing", "A phase added later"]) {
    const ended = endedWithListener({ phase, runId: "run-1" });
    assert.equal(ended.phase, "Interrupted", phase);
    assert.equal(resultUnconfirmed(ended), false, phase);
    assert.equal(assignmentUnderWay(phase), true, phase);
  }
  for (const phase of ["", "idle", "Complete", "Needs attention", "Interrupted", "Handoff received", "Listening paused", "Ready to claim"]) {
    assert.equal(assignmentUnderWay(phase), false, phase);
    assert.equal(endedWithListener({ phase, runId: "run-1" }), null, phase);
  }
  // Hub may have the result, so starting again is not the first advice.
  for (const asked of [true, false]) {
    const ended = endedWithListener({ phase: "Uploading", runId: "run-1", asked });
    assert.match(ended.description, /while the result was being sent\. InferGrade may have it already\. Check this benchmark in Hub/);
    assert.equal(resultUnconfirmed(ended), true);
  }
  assert.equal(resultUnconfirmed({ phase: "Running", checkName: "Upload unconfirmed" }), false);
});

test("a connection that failed is only said to be Hub's while a result is being sent", () => {
  const line = "<urlopen error [Errno 8] nodename nor servname provided, or not known>";
  assert.match(connectionFailure(line, { sending: true }).description, /^InferGrade could not be reached while the result was being sent/);
  assert.equal(resultUnconfirmed({ phase: "Needs attention", checkName: connectionFailure(line, { sending: true }).checkName }), true);
  assert.match(connectionFailure(line).description, /^A connection failed, and this benchmark stopped\. The details are in Activity/);
  assert.doesNotMatch(connectionFailure(line).description, /InferGrade|Errno|urlopen/);
  for (const other of ["", undefined, "The model file is damaged", "Failed: <urlopen error x>"]) assert.equal(connectionFailure(other), null);
  // These can be about the model server on this machine, except while the result is being sent.
  for (const either of ["[Errno 32] Broken pipe", "timed out", "The read operation timed out"]) {
    assert.equal(connectionFailure(either), null, either);
    assert.match(connectionFailure(either, { sending: true })?.description, /while the result was being sent/, either);
  }
});


test("update failures explain signature, transport, package and permission recovery", () => {
  assert.match(userSafeUpdateFailure("signature verification failed"), /signature verification failed/);
  assert.match(userSafeUpdateFailure("connection timeout"), /Check your connection/);
  assert.match(userSafeUpdateFailure("platform not found"), /No update package/);
  assert.match(userSafeUpdateFailure("Permission denied"), /writable folder/);
});

test("Hub upload and completion failures keep their phase even on HTTP 403 or 404", () => {
  for (const status of [403, 404, 409, 503]) {
    const upload = "Hub did not confirm the result upload (HTTP " + status + ").";
    const completion = "Completion could not be confirmed (status " + status + ").";
    for (const recovery of [
      assignmentFailureRecovery(upload),
      assignmentFailureRecovery("bundle upload failed (HTTP " + status + "): HTTP GET failed"),
      assignmentEventRecovery({ recovery_kind: "bundle_upload_failed", description: "HTTP GET failed" }),
    ]) {
      assert.equal(recovery.kind, "check_hub_upload");
      assert.match(recovery.description, /Runs/);
      assert.doesNotMatch(recovery.description, /Hugging Face|HTTP GET/);
    }
    for (const recovery of [
      assignmentFailureRecovery(completion),
      assignmentEventRecovery({ recovery_kind: "worker_execution_failed", description: completion }),
      assignmentEventRecovery({ recovery_kind: "run_completion_failed" }),
      assignmentFailureRecovery("Completion could not be confirmed for the requested run and bundle."),
    ]) {
      assert.equal(recovery.kind, "check_hub_completion");
      assert.match(recovery.description, /Runs/);
    }
  }
  assert.equal(assignmentFailureRecovery("HTTP GET failed 404").kind, "retry_artifact_download");
  assert.equal(assignmentFailureRecovery("Completion could not be confirmed by a grader.").kind, "unknown");
});

test("runtime update notice speaks only when the engine reports one", () => {
  assert.equal(runtimeUpdateNotice({ runtime_update: { status: "available", message: "Newer build." } }), "Newer build.");
  for (const status of ["current", "unknown", "not_applicable"]) {
    assert.equal(runtimeUpdateNotice({ runtime_update: { status, message: "ignored" } }), "");
  }
  assert.equal(runtimeUpdateNotice({}), "");
  assert.equal(runtimeUpdateNotice(null), "");
  assert.equal(runtimeUpdateNotice({ runtime_update: { status: "available" } }), "");
});

test("runtime installs run one at a time and stay busy until the last one ends", async () => {
  const log = [];
  const run = serialTasks((busy) => log.push(busy ? "busy" : "idle"));
  const slow = (name, fail) => async () => {
    log.push(`start ${name}`);
    await new Promise((resolve) => setTimeout(resolve, 5));
    log.push(`end ${name}`);
    if (fail) throw new Error(name);
    return name;
  };
  const first = run(slow("a", true));
  const second = run(slow("b"));
  await assert.rejects(first, /a/);
  assert.equal(await second, "b");
  assert.deepEqual(log, ["busy", "start a", "end a", "start b", "end b", "idle"]);
  assert.equal(await run(slow("c")), "c");
  assert.deepEqual(log.slice(-4), ["busy", "start c", "end c", "idle"]);
});

test("stages before the current one are marked done only when the run's order proves it", () => {
  const states = (phase, checkName, preflightStage = "") => Object.values(assignmentStageStates({ phase, checkName, preflightStage })).join(" ");
  // A runtime check can fail in the readiness pass, before anything is downloaded.
  assert.equal(states("Needs attention", "Runtime installation required"), "pending blocked pending pending pending pending");
  assert.equal(states("Needs attention", "Saved runtime needs repair"), "pending blocked pending pending pending pending");
  assert.equal(states("Needs attention", "Specialized runtime required"), "pending blocked pending pending pending pending");
  // A failed download finished nothing.
  assert.equal(states("Needs attention", "Model download failed"), "blocked pending pending pending pending pending");
  // An unconfirmed upload did finish everything before it.
  assert.equal(states("Needs attention", "Upload unconfirmed"), "complete complete complete complete blocked pending");
  // A stopped run that names no stage claims none.
  assert.equal(states("Interrupted", "runner_interrupted"), "pending pending pending pending pending pending");
  assert.equal(states("Needs attention", "See logs for recovery detail"), "pending pending pending pending pending pending");
  // A running job has passed the stages before its own.
  assert.equal(states("Preparing", "Bind immutable runtime", "runtime_lock"), "complete current pending pending pending pending");
  assert.equal(states("Running", "deployment", "complete"), "complete complete complete current pending pending");
  assert.equal(states("Uploading", ""), "complete complete complete complete current pending");
  assert.equal(states("Complete", ""), "complete complete complete complete complete complete");
  // Before the worker names a stage, and while waiting for the listener, nothing is marked.
  assert.equal(states("Preparing", "Local preflight"), "pending pending pending pending pending pending");
  assert.equal(Object.values(assignmentStageStates({ phase: "Running", waitingForListener: true })).join(" "), "pending pending pending pending pending pending");
});

test("a run waiting to be claimed, retried or queued again shows no stage and runs no clock", () => {
  const waiting = ["Ready to retry", "Ready to claim", "Ready to start", "Handoff received", "Runtime needed", "New run needed", "Hub action needed", "Hub run needed", "Check in Hub", "No assignment", "Listening paused"];
  for (const phase of waiting) {
    assert.equal(assignmentWaiting(phase), true, phase);
    // After "Repair runtime" the app reports progress 100 and a check named for the runtime. Neither places the run.
    assert.equal(Object.values(assignmentStageStates({ phase, checkName: "Runtime repaired", progress: 100 })).join(" "), "pending pending pending pending pending pending", phase);
    assert.equal(Object.values(assignmentStageStates({ phase, checkName: "Runtime repaired", preflightStage: "model_load" })).join(" "), "pending pending pending pending pending pending", phase);
    const clock = assignmentClockTransition({ previousStartedAt: new Date(0), previousRunId: "run", runId: "run", phase });
    assert.equal(clock.startedAt, null, phase);
    assert.equal(clock.shouldRun, false, phase);
  }
  for (const phase of ["Preparing", "Downloading", "Running", "Finalizing", "Uploading", "Complete", "Needs attention", "Interrupted", "", "Something new"]) {
    assert.equal(assignmentWaiting(phase), false, String(phase));
  }
  // A run doing work keeps its clock, and a stopped one keeps its start without running on.
  assert.equal(assignmentClockTransition({ previousStartedAt: new Date(0), previousRunId: "run", runId: "run", phase: "Running" }).shouldRun, true);
  assert.equal(assignmentClockTransition({ previousStartedAt: new Date(0), previousRunId: "run", runId: "run", phase: "Interrupted" }).shouldRun, false);
});

test("a running task's name never outranks the worker's stage", () => {
  // A benchmark task may be called anything. Only the phase, or a stopped run's failure, places a run at Upload.
  assert.equal(assignmentProgressStage({ phase: "Running", checkName: "file upload task", preflightStage: "complete" }), "benchmark");
  assert.equal(assignmentProgressStage({ phase: "Running", checkName: "file upload task" }), "benchmark");
  assert.equal(assignmentProgressStage({ phase: "Uploading", checkName: "file upload task", preflightStage: "complete" }), "publish");
  assert.equal(assignmentProgressStage({ phase: "Needs attention", checkName: "Upload unconfirmed" }), "publish");
});

test("a run's state in Hub comes only from Hub's answer about that run", () => {
  const answer = (status, extra = {}) => hubRunState("run_1", { run_id: "run_1", status, ...extra });
  assert.equal(answer("awaiting_execution"), "queued");
  assert.equal(answer("running"), "running");
  assert.equal(answer("paused"), "held");
  for (const status of ["completed", "failed", "cancelled", "something_new", "", undefined]) assert.equal(answer(status), "unknown", String(status));
  assert.equal(answer("awaiting_execution", { terminal: true }), "unknown");
  assert.equal(answer("awaiting_execution", { run_id: "run_2" }), "unknown");
  assert.equal(hubRunState("run_1", null), "unknown");
  assert.equal(hubRunState("", { run_id: "", status: "awaiting_execution" }), "unknown");
});

test("the run panel promises a claim only when Hub has said the run is waiting", () => {
  const panel = (state) => savedRunPanel({ listening: true, state });
  assert.equal(panel("queued").phase, "Ready to claim");
  assert.equal(assignmentUnconfirmed(panel("queued").phase), false);
  for (const [state, phase] of [["", "Checking with Hub"], ["running", "Running in Hub"], ["failed", "Not confirmed"], ["none", "Not confirmed"], ["unknown", "Not confirmed"], ["held", "Not confirmed"]]) {
    const shown = panel(state);
    assert.equal(shown.phase, phase, state);
    assert.doesNotMatch(`${shown.phase} ${shown.description} ${shown.checkName}`, /ready to claim|waiting for hub claim|listener is ready|not started/i, state);
    // Nothing is known of any work, so there is no step, no progress and no clock.
    assert.equal(assignmentUnconfirmed(phase), true, state);
    assert.equal(assignmentWaiting(phase), true, state);
    assert.equal(Object.values(assignmentStageStates({ phase, checkName: shown.checkName, progress: 6 })).join(" "), "pending pending pending pending pending pending", state);
    assert.equal(assignmentClockTransition({ previousStartedAt: new Date(0), previousRunId: "run", runId: "run", phase }).startedAt, null, state);
  }
  assert.match(panel("failed").description, /Couldn’t check this run in Hub/);
  // Not listening: only a confirmed run is said not to have started.
  assert.match(savedRunPanel({ state: "queued" }).description, /has not started/);
  for (const state of ["", "failed", "none", "unknown"]) assert.doesNotMatch(savedRunPanel({ state }).description, /has not started/, state);
  // A run at work on this machine is none of these.
  for (const phase of ["Running", "Preparing", "Uploading", "Ready to claim", "Needs attention", "Complete", ""]) assert.equal(assignmentUnconfirmed(phase), false, phase);
});

test("what the hero may say of a saved run follows the run, its phase and Hub's answer", () => {
  const run = { visible: true, runId: "run_1", phase: "Ready to claim", hubState: "queued" };
  assert.equal(savedRunStanding(run), "queued");
  for (const hubState of ["", "failed", "none", "running", "unknown"]) assert.equal(savedRunStanding({ ...run, hubState }), "unconfirmed", hubState);
  for (const phase of ["Ready to start", "Handoff received", "Listening paused"]) assert.equal(savedRunStanding({ ...run, phase }), "queued", phase);
  for (const phase of ["Checking with Hub", "Running in Hub", "Not confirmed"]) assert.equal(savedRunStanding({ ...run, phase }), "unconfirmed", phase);
  for (const phase of ["Hub action needed", "Check in Hub"]) assert.equal(savedRunStanding({ ...run, phase }), "hub", phase);
  for (const phase of ["Running", "Preparing", "Complete", "Needs attention", "Interrupted", "Ready to retry", "Runtime needed", ""]) assert.equal(savedRunStanding({ ...run, phase }), "", phase);
  assert.equal(savedRunStanding({ ...run, visible: false }), "");
  assert.equal(savedRunStanding({ ...run, runId: "" }), "");
});

test("setup passing adds nothing to a run that is not waiting for this machine", () => {
  const waiting = { runId: "run_1", status: "awaiting_execution", listening: true, setupReady: true };
  assert.equal(assignmentPreflightPresentation({ ...waiting, hubState: "queued" }).phase, "Ready to claim");
  assert.equal(assignmentPreflightPresentation({ ...waiting, hubState: "none" }), null);
  // Running in Hub is not work on this machine, and neither is an answer this app does not know.
  for (const status of ["running", "draft", "", "constructor"]) {
    assert.equal(assignmentPreflightPresentation({ ...waiting, status }), null, status);
  }
  assert.equal(assignmentPreflightPresentation({ ...waiting, listening: false, status: "draft" }), null);
  // A run that is held or over still says so, whatever the listener heard.
  for (const [status, kind] of [["paused", "assignment_paused"], ["completed", "terminal_handoff_cleared"]]) {
    assert.equal(assignmentPreflightPresentation({ ...waiting, status, hubState: "none" }).kind, kind);
  }
});

test("only a failed run keeps its reason on screen when Hub has nothing else to do", () => {
  assert.equal(stoppedRunStays({ phase: "Needs attention", runId: "run_a" }), true);
  // An interrupted run ended with its listener. A new listener starts clean.
  for (const phase of ["Interrupted", "Running", "Complete", "Ready to claim", "idle", ""]) assert.equal(stoppedRunStays({ phase, runId: "run_a" }), false, phase);
  assert.equal(stoppedRunStays({ phase: "Needs attention", runId: "" }), false);
  assert.equal(stoppedRunStays(), false);
});

test("a full disk is known by the worker's code, and other failures that name a disk are not one", () => {
  assert.equal(stoppedForSpace({ recovery_kind: "insufficient_disk", description: "The runner could not write to the output or cache path. Free space or change the path, then retry." }), true);
  assert.equal(stoppedForSpace({ check_name: "insufficient_disk", description: "Preflight found an unwritable or full artifact cache path." }), true);
  // Older workers sent text only.
  assert.equal(stoppedForSpace({ description: "[Errno 28] No space left on device" }), true);
  assert.equal(stoppedForSpace({ recovery_kind: "worker_execution_failed", description: "Could not read the disk image of the model." }), false);
  assert.equal(stoppedForSpace({ recovery_kind: "artifact_download_failed", description: "Artifact download failed." }), false);
  assert.equal(stoppedForSpace(), false);
});

test("a token is asked for only when Hugging Face itself refused the download", () => {
  const start = "Run run_a failed: curl failed while downloading https://huggingface.co/org/model/resolve/main/a.gguf:   % Total    % Received";
  for (const code of [401, 403]) assert.equal(huggingFaceRefused([start, "  0     0    0     0", "curl: (22) The requested URL returned error: " + code]), true);
  assert.equal(huggingFaceRefused(["Run run_a failed: curl failed while downloading https://cdn-lfs.hf.co/x: curl: (22) The requested URL returned error: 403"]), true);
  // Not found, no network, another host, and the worker's own advice are no refusal.
  assert.equal(huggingFaceRefused([start, "curl: (22) The requested URL returned error: 404"]), false);
  assert.equal(huggingFaceRefused([start, "curl: (6) Could not resolve host: huggingface.co"]), false);
  assert.equal(huggingFaceRefused(["Run run_a failed: curl failed while downloading https://example.com/huggingface.co/a: curl: (22) The requested URL returned error: 403"]), false);
  assert.equal(huggingFaceRefused(["Artifact download failed: verify the artifact reference and reconnect Hugging Face if access is required."]), false);
  // What an earlier run said does not count for this one.
  assert.equal(huggingFaceRefused([start, "curl: (22) The requested URL returned error: 403", "Claimed run run_b.", "Run run_b failed: The model server stopped."]), false);
  // The refusing line says it once. Later lines do not say it again, for example after a token was saved.
  assert.equal(huggingFaceRefused([start, "curl: (22) The requested URL returned error: 403", "No matching run jobs are awaiting execution."]), false);
  assert.equal(huggingFaceRefused([]), false);
});

test("no answer from Hub is told apart from an answer, in the words of the app and of the worker", () => {
  for (const text of [
    "Could not reach Hub worker endpoint: error sending request for url (https://api.infergrade.com/v1/runners/register)",
    "Could not reach Hub endpoint: timed out",
    "Runner registration could not reach Hub: <urlopen error [Errno 8] nodename nor servname provided>",
    "Could not reach Hub. Check your connection and try again.",
  ]) assert.equal(hubNotReached(text), true, text);
  for (const text of ["Hub worker request failed: HTTP 401: runner_token_expired", "could not download llama.cpp runtime: connection reset", "", undefined])
    assert.equal(hubNotReached(text), false, String(text));
});

test("the worker says when it lost Hub and when it is back", () => {
  assert.equal(hubContactFromLine("Hub connection interrupted: Hub returned HTTP 502. Retrying quietly."), false);
  assert.equal(hubContactFromLine("✓ Hub connection restored."), true);
  assert.equal(hubContactFromLine("✓ Runner connected · waiting for benchmarks from InferGrade Hub."), true);
  // Windows writes the ✓ in its own way.
  for (const mark of ["\\u2713", "\ufffd", "?"]) for (const words of ["Hub connection restored.", "Runner connected \ufffd waiting"]) assert.equal(hubContactFromLine(`${mark} ${words}`), true);
  for (const line of ["Claimed run run_1.", "note: Hub connection interrupted: x", "Another Runner connected", "Runner connected", ""]) assert.equal(hubContactFromLine(line), undefined, line);
});

test("a pasted code that did not work says why, and is never repeated", () => {
  const failed = (status, detail = "x") => pairingFailureMessage(`Runner pairing failed: HTTP ${status}: ${detail}`);
  assert.match(failed(404, "no pair code IGRP-SECRET1"), /does not know this code/);
  assert.match(failed(409), /already used/);
  assert.match(failed(410), /has expired/);
  assert.match(failed(429), /Wait a minute/);
  assert.match(failed(503), /could not check this code/);
  assert.match(failed(403), /was not connected/);
  // Without an answer the code can still be good.
  assert.match(pairingFailureMessage("Could not reach Hub pairing endpoint: error sending request"), /try the same code again/);
  for (const text of [failed(404, "no pair code IGRP-SECRET1"), failed(403, "IGRP-SECRET1"), pairingFailureMessage("IGRP-SECRET1")]) assert.doesNotMatch(text, /SECRET1/);
});

test("a failed engine setup says what it was for and what helps", () => {
  assert.match(engineFailureMessage("could not download llama.cpp runtime: error sending request for url (x)"), /could not be downloaded\. Check your internet connection/);
  assert.match(engineFailureMessage("could not unpack: No space left on device (os error 28)"), /not enough free disk space/);
  const other = engineFailureMessage("checksum mismatch for /Users/someone/x");
  assert.match(other, /could not be set up/);
  assert.doesNotMatch(other, /someone|internet/);
});

test("a run that was under way is over when its listener ends", () => {
  for (const phase of ["Preparing", "Running", "Uploading"]) {
    assert.equal(endedWithListener({ phase, runId: "run_1", asked: true }).phase, "Interrupted");
    assert.match(endedWithListener({ phase, runId: "run_1", asked: true }).description, /^Listening was stopped/);
    assert.match(endedWithListener({ phase, runId: "run_1" }).description, /^Runner stopped/);
  }
  for (const phase of ["Complete", "Needs attention", "Interrupted", "Listening paused", "Ready to claim", "idle", ""])
    assert.equal(endedWithListener({ phase, runId: "run_1", asked: true }), null, phase);
  assert.equal(endedWithListener({ phase: "Running", runId: "" }), null);
});

test("only the worker's own sentence ends the connection", () => {
  const line = "Runner token revoked or expired. Run 'infergrade pair' to re-pair. Cleared saved runner profile at /x.";
  assert.equal(connectionEndedLine(line), true);
  // The worker cannot tell which of the two it was. The command is for a terminal, not for this app.
  const failure = hubAuthenticationFailure(line);
  assert.equal(failure.title, "Connection ended");
  assert.doesNotMatch(JSON.stringify(failure), /infergrade pair|revoked|expired/);
  assert.match(runReason(line), /^This machine's connection to Hub ended/);
  assert.doesNotMatch(runReason(line), /infergrade pair/);
  assert.equal(runReason("The model server stopped."), "The model server stopped.");
  assert.match(assignmentEventRecovery({ description: line, recovery_kind: "worker_execution_failed" }).description, /^This machine's connection to Hub ended/);
  for (const other of [
    "diagnostic: previous runner token expired, new pairing valid",
    "runner_token_revoked seen in an old log",
    "note: Runner token revoked or expired. Run 'infergrade pair' to re-pair.",
  ]) assert.equal(connectionEndedLine(other), false, other);
});
