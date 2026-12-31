const HOSTED_API_URL = "https://api.infergrade.com";
const SENSITIVE_HANDOFF_TEXT = /token|secret|authorization|bearer/i;
const HUB_HANDOFF_ID = /^[A-Za-z0-9_.-]{1,160}$/;
const HUB_HANDOFF_VERSION = /^[A-Za-z0-9_.+-]{1,80}$/;
const OBSERVED_RUNTIME_HANDOFF_KEYS = new Set(["observed_run_id", "observed_api_url"]);

function isLocalHost(hostname) {
  const host = String(hostname || "").toLowerCase();
  const ipv4Octet = "(?:25[0-5]|2[0-4]\\d|1\\d\\d|[1-9]?\\d)";
  return host === "localhost" || host === "::1" || host === "[::1]" || new RegExp(`^127(?:\\.${ipv4Octet}){3}$`).test(host);
}

function hasScheme(value) {
  return String(value || "").includes("://") && /^[a-z][a-z0-9+.-]*:/i.test(value);
}

function isApprovedHandoffApiUrl(parsed) {
  if (parsed.username || parsed.password || parsed.search || parsed.hash || parsed.pathname !== "/") {
    return false;
  }
  return (parsed.protocol === "https:" && parsed.hostname === "api.infergrade.com") || isLocalHost(parsed.hostname);
}

export function normalizeDesktopApiUrl(value = "") {
  const raw = String(value || "").trim();
  const candidate = raw || HOSTED_API_URL;
  if (/\s/.test(candidate)) {
    throw new Error("Enter a valid Hub API URL, such as https://api.infergrade.com.");
  }
  const bracketedHost = candidate.match(/^https?:\/\/\[([^\]]+)\]/i);
  if (bracketedHost && bracketedHost[1].toLowerCase() !== "::1") {
    throw new Error("Use canonical [::1] for an IPv6 localhost URL.");
  }

  let urlText = candidate;
  if (!hasScheme(urlText)) {
    const hostGuess = urlText.split(/[/:]/, 1)[0];
    urlText = isLocalHost(hostGuess) ? `http://${urlText}` : `https://${urlText}`;
  }

  let parsed;
  try {
    parsed = new URL(urlText);
  } catch (_error) {
    throw new Error("Enter a valid Hub API URL, such as https://api.infergrade.com.");
  }

  if (parsed.protocol !== "https:" && !(parsed.protocol === "http:" && isLocalHost(parsed.hostname))) {
    throw new Error("Hosted Hub URLs must use HTTPS. Localhost and 127.0.0.1 can use HTTP for development.");
  }
  if (!parsed.hostname) {
    throw new Error("Enter a valid Hub API URL, such as https://api.infergrade.com.");
  }
  return parsed.href;
}

export function firstRunHandoffFromParams(params, onRejected = () => {}) {
  const searchParams = params instanceof URLSearchParams ? params : new URLSearchParams(params || "");
  const sensitiveKeys = [...searchParams.keys()].filter((key) => SENSITIVE_HANDOFF_TEXT.test(key));
  if (sensitiveKeys.length) {
    onRejected("sensitive handoff parameter");
    return emptyFirstRunHandoff();
  }
  const rawRunId =
    searchParams.get("first_run_run_id") ||
    searchParams.get("firstRunRunId") ||
    searchParams.get("run_id") ||
    searchParams.get("runId") ||
    "";
  const rawWorkerId =
    searchParams.get("first_run_worker_id") || searchParams.get("worker_id") || searchParams.get("workerId") || "";
  const rawApiUrl =
    searchParams.get("first_run_api_url") || searchParams.get("hub_api_url") || searchParams.get("api_url") || "";
  const rawExpectedRunnerVersion =
    searchParams.get("expected_runner_version") || searchParams.get("runner_version") || "";
  const rawExpectedContractVersion =
    searchParams.get("expected_contract_version") || searchParams.get("contract_version") || "";
  const runId = safeHandoffId(rawRunId, onRejected);
  const workerId = safeHandoffId(rawWorkerId, onRejected);
  const apiUrl = safeHandoffApiUrl(rawApiUrl, onRejected);
  const expectedRunnerVersion = safeHandoffVersion(rawExpectedRunnerVersion, onRejected);
  const expectedContractVersion = safeHandoffVersion(rawExpectedContractVersion, onRejected);
  if (runId === null || workerId === null || apiUrl === null || expectedRunnerVersion === null || expectedContractVersion === null) {
    return emptyFirstRunHandoff();
  }
  return {
    runId,
    workerId,
    apiUrl,
    expectedRunnerVersion,
    expectedContractVersion,
  };
}

function emptyFirstRunHandoff() {
  return {
    runId: "",
    workerId: "",
    apiUrl: "",
    expectedRunnerVersion: "",
    expectedContractVersion: "",
  };
}

function safeHandoffId(value, onRejected) {
  const raw = String(value || "");
  if (!raw) {
    return "";
  }
  const trimmed = raw.trim();
  if (
    raw !== trimmed ||
    trimmed === "." ||
    trimmed === ".." ||
    !HUB_HANDOFF_ID.test(trimmed) ||
    SENSITIVE_HANDOFF_TEXT.test(trimmed)
  ) {
    onRejected("unsafe handoff identifier");
    return null;
  }
  return trimmed;
}

function safeHandoffApiUrl(value, onRejected) {
  const raw = String(value || "").trim();
  if (!raw) {
    return "";
  }
  if (SENSITIVE_HANDOFF_TEXT.test(raw)) {
    onRejected("unsafe handoff API URL");
    return null;
  }
  try {
    const normalized = normalizeDesktopApiUrl(raw);
    const parsed = new URL(normalized);
    if (!isApprovedHandoffApiUrl(parsed)) {
      onRejected("unapproved handoff API URL");
      return null;
    }
    return normalized;
  } catch (_error) {
    onRejected("invalid handoff API URL");
    return null;
  }
}

function safeHandoffVersion(value, onRejected) {
  const trimmed = String(value || "").trim();
  if (!trimmed) {
    return "";
  }
  if (SENSITIVE_HANDOFF_TEXT.test(trimmed) || !HUB_HANDOFF_VERSION.test(trimmed)) {
    onRejected("unsafe handoff version");
    return null;
  }
  return trimmed;
}

export function firstRunHandoffFromDeepLink(value, onRejected = () => {}) {
  if (!value || typeof value !== "string") {
    return emptyFirstRunHandoff();
  }
  let parsed;
  try {
    parsed = new URL(value);
  } catch (_error) {
    onRejected("invalid first-run handoff URL");
    return emptyFirstRunHandoff();
  }
  if (parsed.protocol !== "infergrade-runner:") {
    onRejected("unexpected first-run handoff URL scheme");
    return emptyFirstRunHandoff();
  }
  return firstRunHandoffFromParams(parsed.searchParams, onRejected);
}

function emptyObservedRuntimeHandoff() {
  return { observedRunId: "", apiUrl: "" };
}

export function observedRuntimeHandoffFromParams(params, onRejected = () => {}) {
  const searchParams = params instanceof URLSearchParams ? params : new URLSearchParams(params || "");
  const keys = [...searchParams.keys()];
  if (keys.some((key) => SENSITIVE_HANDOFF_TEXT.test(key))) {
    onRejected("sensitive observed-runtime handoff parameter");
    return emptyObservedRuntimeHandoff();
  }
  if (keys.some((key) => !OBSERVED_RUNTIME_HANDOFF_KEYS.has(key))) {
    onRejected("unexpected observed-runtime handoff parameter");
    return emptyObservedRuntimeHandoff();
  }
  const runIdValues = searchParams.getAll("observed_run_id");
  const apiUrlValues = searchParams.getAll("observed_api_url");
  if (runIdValues.length > 1 || apiUrlValues.length > 1) {
    onRejected("duplicate observed-runtime handoff parameter");
    return emptyObservedRuntimeHandoff();
  }
  const observedRunId = safeHandoffId(runIdValues[0] || "", onRejected);
  const apiUrl = safeHandoffApiUrl(apiUrlValues[0] || "", onRejected);
  if (observedRunId === null || apiUrl === null) {
    return emptyObservedRuntimeHandoff();
  }
  return { observedRunId, apiUrl };
}

export function observedRuntimeHandoffFromDeepLink(value, onRejected = () => {}) {
  if (!value || typeof value !== "string") {
    return emptyObservedRuntimeHandoff();
  }
  let parsed;
  try {
    parsed = new URL(value);
  } catch (_error) {
    onRejected("invalid observed-runtime handoff URL");
    return emptyObservedRuntimeHandoff();
  }
  if (
    parsed.protocol !== "infergrade-runner:" ||
    parsed.hostname !== "observed-runtime" ||
    parsed.port ||
    (parsed.pathname !== "" && parsed.pathname !== "/") ||
    parsed.username ||
    parsed.password ||
    parsed.hash
  ) {
    onRejected("unexpected observed-runtime handoff URL");
    return emptyObservedRuntimeHandoff();
  }
  return observedRuntimeHandoffFromParams(parsed.searchParams, onRejected);
}

export function observedRuntimeUploadPresentation(summary = {}) {
  const metrics = summary && typeof summary === "object" && summary.metrics && typeof summary.metrics === "object"
    ? summary.metrics
    : {};
  const completedValue = Number(metrics.completed_case_count);
  const expectedValue = Number(metrics.expected_case_count);
  const completed = Number.isInteger(completedValue) && completedValue >= 0 ? completedValue : 0;
  const expected = Number.isInteger(expectedValue) && expectedValue > 0 ? expectedValue : 0;
  const accuracy = metrics.exact_signed_integer_accuracy;
  const score = typeof accuracy === "number" && Number.isFinite(accuracy) && accuracy >= 0 && accuracy <= 1
    ? ` · ${Math.round(accuracy * 100)}% exact`
    : "";
  const count = expected ? `${completed}/${expected} completed` : `${completed} completed`;
  const completedSuccessfully = summary.suite_status === "completed" && expected > 0 && completed === expected;
  if (completedSuccessfully) {
    const correct = metrics.correct_count;
    const hasCorrectCount = Number.isInteger(correct) && correct >= 0 && correct <= completed;
    const answers = hasCorrectCount
      ? `${correct}/${completed} answers correct · ${count}`
      : `${count}${score}`;
    const noCorrectAnswers = hasCorrectCount ? correct === 0 : accuracy === 0;
    const answerGuidance = noCorrectAnswers
      ? " None of these answers passed the check. This small diagnostic does not establish the model's broader ability."
      : "";
    return {
      message: `Local check uploaded · ${answers}.${answerGuidance} Return to Hub to review the result and available next steps. This does not yet verify the exact model artifact or runtime.`,
      status: noCorrectAnswers ? "Local check completed — review answers" : "Local check uploaded",
      tone: noCorrectAnswers ? "warning" : "good",
      hubLabel: noCorrectAnswers ? "Review observed result" : "Open observed result",
    };
  }
  const recoveryMessages = {
    load_model: "Load a model in your local server, then start a new check from Hub.",
    serve_one_model: "This endpoint reports multiple models. Use an endpoint serving only the model you want to evaluate, then start a new check from Hub.",
    check_loaded_model: "Check that the intended model is still loaded in your local server, then start a new check from Hub.",
    start_local_server: "Start your local server and confirm its OpenAI-compatible endpoint, then start a new check from Hub.",
    check_server_load: "The local server timed out. Wait for other requests to finish or reduce its load, then start a new check from Hub.",
    check_chat_response: "The server did not return a complete chat answer. Check its output limits and OpenAI-compatible chat support, then start a new check from Hub.",
  };
  const recovery = Object.hasOwn(recoveryMessages, summary.recovery_hint)
    ? recoveryMessages[summary.recovery_hint]
    : "Return to Hub to review it and start again.";
  return {
    message: `Local result uploaded · ${count}${score}. The short check did not complete successfully. ${recovery}`,
    status: "Local result needs review",
    tone: "warning",
    hubLabel: "Review observed result",
  };
}

export function shouldPreserveObservedRuntimeStatus(observedRunId, nextStatus) {
  return Boolean(String(observedRunId || "").trim()) && !/^Local (check|result)/.test(String(nextStatus || ""));
}

export function isPairingIntentDeepLink(value) {
  if (!value || typeof value !== "string") return false;
  try {
    const parsed = new URL(value);
    return parsed.protocol === "infergrade-runner:" && parsed.hostname === "open" && parsed.searchParams.get("intent") === "pair";
  } catch (_error) {
    return false;
  }
}

export function userSafeUpdateFailure(message = "") {
  const detail = String(message).toLowerCase();
  if (/signature|pubkey|public key/.test(detail)) return "Update signature verification failed. Retry Check for updates; if it persists, download a verified installer from Hub.";
  if (/permission|access denied|read.only/.test(detail)) return "Runner could not replace this installation. Move the AppImage to a writable folder, or install the latest package with your system installer.";
  if (/network|timeout|fetch|connection/.test(detail)) return "Update download could not connect. Check your connection, then retry Check for updates.";
  if (/platform|target/.test(detail)) return "No update package is published for this platform yet. Check the available downloads in Hub.";
  return "Update status is unavailable. You can still pair and start the Runner.";
}

function hubRecovery(completion) {
  return {
    kind: completion ? "check_hub_completion" : "check_hub_upload",
    description: "Keep any local files. Check Progress & events in Hub Runs before retrying.",
    checkName: completion ? "Completion unconfirmed" : "Upload unconfirmed",
    requiredRuntime: null,
  };
}

export function assignmentFailureRecovery(message = "") {
  const detail = String(message || "").trim();
  // Older workers only emitted text. Match their transport errors before generic HTTP hints.
  if (/^Hub did not confirm the result upload \(HTTP \d{3}\)\.$|^bundle upload failed \(HTTP \d{3}\):/.test(detail)) {
    return hubRecovery(false);
  }
  if (/^Completion could not be confirmed (?:\(status \d{3}\)|for the requested run and bundle)\.$/.test(detail)) {
    return hubRecovery(true);
  }
  const runtimeMatch = detail.match(/requires exact runtime target '([^']+)' \(runtime build ([0-9a-f]{64})\)/i);
  if (runtimeMatch) {
    return {
      kind: "install_reviewed_runtime",
      description: `This model needs a reviewed specialized runtime (${runtimeMatch[2].slice(0, 12).toLowerCase()}…). Install it here, then retry the benchmark from Hub.`,
      checkName: "Specialized runtime required",
      requiredRuntime: { targetName: runtimeMatch[1], runtimeBuildId: runtimeMatch[2].toLowerCase() },
    };
  }
  if (/no valid exact-artifact compatibility assertion/i.test(detail)) {
    return {
      kind: "choose_reviewed_artifact",
      description: "InferGrade does not have a reviewed runtime for this exact specialized GGUF. Open Hub and choose the reviewed model alternative, then retry.",
      checkName: "Choose reviewed artifact in Hub",
      requiredRuntime: null,
    };
  }
  if (/curl failed while downloading|artifact download|http (?:get|error)|\b(?:404|403)\b/i.test(detail)) {
    return {
      kind: "retry_artifact_download",
      description: "The model download did not complete. Check the artifact in Hub, reconnect Hugging Face if it is gated, then retry.",
      checkName: "Model download failed",
      requiredRuntime: null,
    };
  }
  return {
    kind: "unknown",
    description: detail,
    checkName: "See logs for recovery detail",
    requiredRuntime: null,
  };
}

export function assignmentEventRecovery(payload = {}) {
  const description = runReason(String(payload.description || "").trim());
  const recoveryKind = String(payload.recovery_kind || "").trim();
  if (recoveryKind === "bundle_upload_failed" || recoveryKind === "run_completion_failed") {
    return hubRecovery(recoveryKind === "run_completion_failed");
  }
  if (recoveryKind === "runtime_selection_stale") {
    return {
      kind: "repair_saved_runtime",
      description: "The saved llama.cpp executable is unavailable. Repair the runtime here, then Runner will retry this benchmark.",
      checkName: "Saved runtime needs repair",
      requiredRuntime: null,
    };
  }
  if (recoveryKind === "native_runtime_missing") {
    return {
      kind: "install_managed_runtime",
      description: "llama.cpp is not installed yet. Install the verified managed runtime here, then Runner will retry this benchmark.",
      checkName: "Runtime installation required",
      requiredRuntime: null,
    };
  }
  if (recoveryKind === "specialized_artifact_unsupported") {
    return {
      kind: "choose_reviewed_artifact",
      description: "InferGrade does not have a reviewed runtime for this exact GGUF. Open Hub and choose the reviewed model alternative.",
      checkName: "Choose reviewed artifact in Hub",
      requiredRuntime: null,
    };
  }
  if (recoveryKind === "artifact_download_failed") {
    return {
      kind: "retry_artifact_download",
      description: "The model download did not complete. Check the artifact in Hub, reconnect Hugging Face if it is gated, then retry.",
      checkName: "Model download failed",
      requiredRuntime: null,
    };
  }
  if (recoveryKind !== "specialized_runtime_required") {
    return assignmentFailureRecovery(description);
  }
  const required = payload.required_runtime || {};
  const targetName = String(required.target_name || "").trim();
  const runtimeBuildId = String(required.runtime_build_id || "").trim().toLowerCase();
  const safeTarget =
    /^[A-Za-z0-9][A-Za-z0-9._/-]{0,255}$/.test(targetName) &&
    !targetName.startsWith("/") &&
    !targetName.includes("..") &&
    !targetName.includes("\\");
  if (!safeTarget || !/^[0-9a-f]{64}$/.test(runtimeBuildId)) {
    return {
      kind: "unknown",
      description: description || "Runner needs attention before this assignment can continue.",
      checkName: "See logs for recovery detail",
      requiredRuntime: null,
    };
  }
  return {
    kind: "install_reviewed_runtime",
    description: `This model needs a reviewed specialized runtime (${runtimeBuildId.slice(0, 12)}…). Install it here, then retry the benchmark from Hub.`,
    checkName: "Specialized runtime required",
    requiredRuntime: { targetName, runtimeBuildId },
  };
}

export function catalogRuntimeRepairRequirement(plan = {}) {
  const selection = plan?.selected_runtime?.selection || {};
  const targetName = String(selection?.catalog_assertion?.target_name || "").trim();
  const runtimeBuildId = String(selection?.runtime_build?.runtime_build_id || "").trim().toLowerCase();
  const safeTarget =
    /^[A-Za-z0-9][A-Za-z0-9._/-]{0,255}$/.test(targetName) &&
    !targetName.startsWith("/") &&
    !targetName.includes("..") &&
    !targetName.includes("\\");
  if (!safeTarget || !/^[0-9a-f]{64}$/.test(runtimeBuildId)) return null;
  return { targetName, runtimeBuildId };
}

// Both the app and the worker say "could not reach Hub" when no answer came at all.
export const hubNotReached = (message = "") => /could not reach Hub\b/i.test(String(message || ""));

// Why something that needs Hub did not work: "unreachable" when nothing answered, "unanswered" when Hub
// itself could not do it, "" when it was something else.
export function hubTrouble(message = "") {
  if (hubNotReached(message)) return "unreachable";
  return /(?:^Hub worker request failed: HTTP|^Hub request failed with HTTP|^Runner pairing failed: HTTP|rejected by Hub: HTTP) 5\d\d\b/m.test(String(message || "")) ? "unanswered" : "";
}

// Hub does not have the saved run for this machine, for example because the machine was connected anew.
export const hubLacksRun = (message = "") => /^Hub request failed with HTTP 40[34]\b/.test(String(message || ""));

// What the worker says while it listens: true when it lost Hub, false when it has it again,
// undefined when the line is about something else. Where the computer's own text encoding has no ✓, as on
// Windows, something else stands in its place.
export function hubContactFromLine(line = "") {
  if (/^Hub connection interrupted: /.test(line)) return false;
  if (/^\S{1,6} (?:Hub connection restored\.|Runner connected\b)/.test(line)) return true;
  return undefined;
}

// Why a pasted code did not connect this machine. Never repeats the code.
export function pairingFailureMessage(message = "") {
  const text = String(message || "");
  if (hubNotReached(text) || /^Could not read Hub pairing response/.test(text)) {
    return "Could not reach InferGrade. Check your internet connection, then try the same code again.";
  }
  const status = Number(text.match(/^Runner pairing failed: HTTP (\d{3})\b/)?.[1]);
  if (status === 409) return "This code was already used. Get a new one in Hub.";
  if (status === 410) return "This code has expired. Get a new one in Hub.";
  if ([400, 404, 422].includes(status)) return "InferGrade does not know this code. Check it, or get a new one in Hub.";
  if (status === 429) return "Too many tries. Wait a minute, then try again.";
  if (status >= 500) return "InferGrade could not check this code. Try again in a moment.";
  // These never reached Hub, so the code is still good.
  if (/^(?:Hub URL|Hosted Hub URLs) /.test(text)) return "This Hub URL cannot be used. Check it, then try the same code again.";
  // Hub has used up the code by the time the connection is saved.
  if (/credential stor(?:e|age)|could not replace runner token/i.test(text)) return "This computer did not let Runner save the connection. Allow access to its credential store, then get a new code in Hub.";
  return "This machine was not connected. The reason is in Activity, under Live Runner logs.";
}

// Why llama.cpp could not be set up, for somebody who never chose it.
export function engineFailureMessage(message = "") {
  const text = String(message || "");
  if (/no space left|not enough (?:disk )?space|insufficient (?:free )?disk/i.test(text)) {
    return "There is not enough free disk space to set up llama.cpp, which runs the models. Free some space, then try again.";
  }
  if (/error sending request|could not download|timed? ?out|dns|connection/i.test(text)) {
    return "llama.cpp, which runs the models, could not be downloaded. Check your internet connection, then try again.";
  }
  return "llama.cpp, which runs the models, could not be set up. Try again. The reason is in Activity, under Live Runner logs.";
}

// A run is still shown as under way when its listener ends without a last word about it.
export function endedWithListener({ phase = "", runId = "", asked = false } = {}) {
  if (!runId || !assignmentUnderWay(phase)) return null;
  // Hub may have the result already: the worker says nothing between sending it and Hub's answer.
  if (String(phase).toLowerCase() === "uploading") return {
    phase: "Interrupted",
    description: `${asked ? "Listening was stopped" : "Runner stopped"} while the result was being sent. InferGrade may have it already. Check this benchmark in Hub before you start it again.`,
    checkName: "Upload unconfirmed",
  };
  return {
    phase: "Interrupted",
    description: asked
      ? "Listening was stopped before this benchmark finished. Check it in Hub before you start it again."
      : "Runner stopped before this benchmark finished. Check it in Hub before you start it again.",
  };
}

// Python's own words for a connection that failed. They do not say to what, except while a result is
// being sent: then only Hub is asked.
const CONNECTION_FAILED = /^(?:<urlopen error |(?:\[(?:Errno|WinError) -?\d+\] )?(?:connection (?:reset|refused|aborted)|network is (?:unreachable|down)|no route to host|remote end closed connection|an existing connection was forcibly closed)|EOF occurred in violation of protocol|IncompleteRead\()/i;
// These can also be about a program on this machine.
const CUT_WHILE_SENDING = /^(?:\[(?:Errno|WinError) -?\d+\] )?(?:broken pipe|(?:the (?:read|write) operation |operation )?timed out)/i;
export function connectionFailure(message = "", { sending = false } = {}) {
  const text = String(message || "").trim();
  if (!CONNECTION_FAILED.test(text) && !(sending && CUT_WHILE_SENDING.test(text))) return null;
  return sending
    ? { ...hubRecovery(false), description: "InferGrade could not be reached while the result was being sent. Keep any local files, and check this benchmark in Hub before you start it again." }
    : { kind: "unknown", description: "A connection failed, and this benchmark stopped. The details are in Activity, under Live Runner logs.", checkName: "", requiredRuntime: null };
}

// The worker's own last line when Hub refuses its token. Other output can mention tokens too,
// and must not make this machine look disconnected.
export const connectionEndedLine = (line = "") => /^Runner token revoked or expired\. /.test(line);

// The worker can give the same sentence as the reason a run stopped. Its command is for a terminal.
export const runReason = (text = "") => connectionEndedLine(text)
  ? "This machine's connection to Hub ended before this benchmark finished. Connect it again, then check the benchmark in Hub."
  : text;

export function hubAuthenticationFailure(message = "") {
  const text = String(message || "");
  // The worker cannot tell the two apart, so this does not either.
  if (/runner token revoked or expired/i.test(text)) {
    return {
      invalid: true,
      title: "Connection ended",
      message: "This machine's connection to Hub has ended. Connect it again to take benchmarks.",
      status: "Pair again",
    };
  }
  if (/runner_token_expired|runner token (?:has )?expired/i.test(text)) {
    return {
      invalid: true,
      title: "Pairing expired",
      message: "This machine's Hub pairing expired. Pair it again to resume benchmark work.",
      status: "Pair again",
    };
  }
  if (/runner_token_revoked|runner token (?:was |has been )?revoked/i.test(text)) {
    return {
      invalid: true,
      title: "Pairing revoked",
      message: "This machine's Hub pairing was revoked. Pair it again before accepting benchmark work.",
      status: "Pair again",
    };
  }
  return { invalid: false, title: "", message: "", status: "" };
}

export function assignmentTitleFromRunId(value = "") {
  const runId = String(value || "").trim();
  if (!runId) {
    return "Hub benchmark run";
  }
  const qwen = runId.match(/(?:^|_)qwen(\d+)(?:_(\d+))?_(\d+)(?:_(\d+))?b(?:_|$)/i);
  if (qwen) {
    const generation = qwen[2] ? `${qwen[1]}.${qwen[2]}` : qwen[1];
    const size = qwen[4] ? `${qwen[3]}.${qwen[4]}` : qwen[3];
    return `Qwen${generation}-${size}B · benchmark evidence run`;
  }
  const gemma = runId.match(/(?:^|_)gemma(?:_|-)?(\d+)(?:_|-)(\d+)(?:_|-)?b(?:_|$)/i);
  if (gemma) {
    return `Gemma ${gemma[1]} ${gemma[2]}B · benchmark evidence run`;
  }
  return "Hub benchmark run";
}

export function displayCacheArtifactName(value = "") {
  const name = String(value || "").trim();
  return name.replace(/^[a-f0-9]{12,64}-/i, "") || "Cached model";
}

const TERMINAL_ASSIGNMENT_PHASES = new Set(["complete", "needs attention", "interrupted", "failed", "cancelled"]);

export function assignmentClockTransition({
  previousStartedAt = null,
  previousRunId = "",
  previousPhase = "",
  runId = "",
  phase = "",
  waitingForListener = false,
  startedAt = null,
  now = new Date(),
} = {}) {
  const normalizedPhase = String(phase || "").trim().toLowerCase();
  // A run that is waiting to be claimed, retried or queued again has not started: no clock runs for it.
  const hasStarted = !waitingForListener && !assignmentWaiting(phase);
  const runChanged = Boolean(runId && previousRunId && runId !== previousRunId);
  // A run that ended and is at work again is a new attempt.
  const again = TERMINAL_ASSIGNMENT_PHASES.has(String(previousPhase || "").trim().toLowerCase()) && !TERMINAL_ASSIGNMENT_PHASES.has(normalizedPhase);
  const nextStartedAt = hasStarted ? startedAt || (runChanged || again ? now : previousStartedAt) || now : null;
  return {
    startedAt: nextStartedAt,
    shouldRun: Boolean(nextStartedAt) && !TERMINAL_ASSIGNMENT_PHASES.has(normalizedPhase),
  };
}

export function shouldClearCompletedHandoff({ phase = "", runId = "", handoffRunId = "" } = {}) {
  return String(phase || "").trim().toLowerCase() === "complete" && Boolean(runId) && runId === handoffRunId;
}

export function isTerminalHandoffStatus(status = "") {
  return ["completed", "failed", "cancelled"].includes(String(status || "").trim().toLowerCase());
}

// What Hub itself said about a saved run. Receiving a link for a run is not an
// answer. "queued" is the only one that means this run is waiting to be claimed.
export function hubRunState(runId = "", result = null) {
  if (!runId || result?.run_id !== runId || result.terminal === true) return "unknown";
  const status = String(result.status || "").trim().toLowerCase();
  return { awaiting_execution: "queued", running: "running", paused: "held" }[status] || "unknown";
}

// The run panel for a run that arrived from Hub and that this machine has not
// begun. It promises a claim only when Hub has said the run is waiting.
// `state` is Hub's answer, "failed" when it could not be asked, "none" when Hub
// had nothing for this machine to claim, or "" while the question is open.
export function savedRunPanel({ listening = false, state = "", connected = true } = {}) {
  if (!connected) {
    return {
      phase: "Listening paused",
      description: "This run comes from Hub. Connect this machine first; then it claims the run if Hub has it waiting for this machine.",
      checkName: "Waiting for you",
    };
  }
  if (!listening) {
    return {
      phase: "Listening paused",
      description: state === "queued"
        ? "Hub has this run waiting. Start listening to claim it; the benchmark has not started."
        : "Start listening, and this machine will claim this run if Hub still has it waiting.",
      checkName: "Waiting for you",
    };
  }
  if (state === "queued") {
    return {
      phase: "Ready to claim",
      description: "Hub has this run waiting, and this machine is listening for it.",
      checkName: "Waiting for Hub claim",
    };
  }
  if (state === "running") {
    return {
      phase: "Running in Hub",
      description: "Hub reports this run as running. No progress from it has reached this app.",
      checkName: "",
    };
  }
  if (state === "") {
    return { phase: "Checking with Hub", description: "Asking Hub about this run.", checkName: "" };
  }
  return {
    phase: "Not confirmed",
    description: {
      failed: "Couldn’t check this run in Hub. Open it there to see where it stands.",
      none: "Hub has nothing for this machine to claim right now. Open this run in Hub to see where it stands.",
    }[state] || "Hub did not say this run is waiting. Open it there to see where it stands.",
    checkName: "",
  };
}

// Phases that say where a saved run stands with Hub, and nothing about work on
// this machine. They have no steps, no progress and no clock to show.
const UNCONFIRMED_PHASES = new Set(["checking with hub", "running in hub", "not confirmed"]);
export function assignmentUnconfirmed(phase = "") {
  return UNCONFIRMED_PHASES.has(String(phase || "").trim().toLowerCase());
}

// What the ready hero may say about the run on screen: "queued" only when Hub
// confirmed that very run, "hub" when Hub holds it for a decision there, and
// "unconfirmed" for any other run that is saved here and has not begun.
export function savedRunStanding({ visible = false, runId = "", phase = "", hubState = "" } = {}) {
  if (!visible || !runId) return "";
  const normalized = String(phase || "").trim().toLowerCase();
  if (["hub action needed", "check in hub"].includes(normalized)) return "hub";
  if (assignmentUnconfirmed(phase)) return "unconfirmed";
  if (!["ready to claim", "ready to start", "handoff received", "listening paused"].includes(normalized)) return "";
  return hubState === "queued" ? "queued" : "unconfirmed";
}

export function assignmentPreflightPresentation({
  runId = "",
  status = "",
  terminal = false,
  listening = false,
  setupReady = false,
  staleRuntimeCleared = false,
  observedIdle = false,
  hubState = "",
} = {}) {
  const normalizedStatus = String(status || "").trim().toLowerCase();
  if (staleRuntimeCleared) {
    return {
      kind: "runtime_repaired",
      blocking: true,
      phase: "Runtime needed",
      description:
        "InferGrade cleared a selected executable that no longer exists. Immutable runtime files were retained; choose the managed runtime or select an installed llama.cpp binary.",
      checkName: "Stale runtime selection cleared",
      progress: 100,
      waitingForListener: true,
    };
  }
  if (terminal || isTerminalHandoffStatus(normalizedStatus)) {
    return {
      kind: "terminal_handoff_cleared",
      blocking: true,
      phase: "New run needed",
      description: `The saved Hub assignment is ${normalizedStatus || "finished"}. InferGrade cleared the stale handoff; start a new benchmark from Hub.`,
      checkName: "Terminal Hub handoff cleared",
      progress: 100,
      waitingForListener: true,
    };
  }
  if (normalizedStatus === "paused") {
    return {
      kind: "assignment_paused",
      blocking: true,
      phase: "Hub action needed",
      description:
        "This Hub assignment is paused. Resume or replace it in Hub before Runner can claim work; no benchmark has started here.",
      checkName: "Assignment paused",
      progress: 100,
      waitingForListener: true,
    };
  }
  if (normalizedStatus === "running" && !listening) {
    return {
      kind: "assignment_already_running",
      blocking: true,
      phase: "Check in Hub",
      description:
        "Hub already marks this assignment running, but this app is not listening. Inspect or resume it in Hub instead of starting duplicate work.",
      checkName: "Existing Hub assignment",
      progress: 100,
      waitingForListener: true,
    };
  }
  if (!setupReady) {
    return null;
  }
  if (!runId) {
    return {
      kind: observedIdle ? "queue_empty" : "queue_unconfirmed",
      phase: observedIdle ? "No assignment" : "Hub run needed",
      description: observedIdle
        ? "Pairing, Hub access, and the selected runtime are ready. Hub reported no matching queued benchmark for this Runner."
        : "Pairing, Hub access, and the selected runtime are ready. Open Hub to queue a benchmark for this machine.",
      checkName: observedIdle ? "Queue checked · no matching work" : "Queue a benchmark in Hub",
      progress: 100,
      waitingForListener: true,
    };
  }
  // "none": while Hub was looking the run up, it told the listener there was nothing to claim.
  if (normalizedStatus === "awaiting_execution" && hubState !== "none") {
    return {
      kind: listening ? "assignment_ready_to_claim" : "assignment_ready_to_start",
      phase: listening ? "Ready to claim" : "Ready to start",
      description: listening
        ? "Local setup and Hub assignment checks passed. Runner will verify the exact artifact digest, bind an immutable runtime, and load the model before benchmark scoring."
        : "Local setup and Hub assignment checks passed. Start listening to claim this run; exact artifact digest and model load remain pending until the immutable runtime is bound.",
      checkName: listening ? "Waiting for claim-bound preflight" : "Start listening when ready",
      progress: 10,
      waitingForListener: !listening,
    };
  }
  // Anything else is Hub's news, and the saved run's panel tells it. Passing setup adds nothing:
  // it does not make a run claimable, and it is not progress on one that Hub reports as running.
  return null;
}

export function handoffListenerStartDisposition({ runId = "", status = "", terminal = false } = {}) {
  const presentation = assignmentPreflightPresentation({
    runId,
    status,
    terminal,
    listening: false,
    setupReady: true,
  });
  const blocked = ["assignment_paused", "assignment_already_running"].includes(presentation?.kind);
  return {
    allowed: !blocked,
    kind: presentation?.kind || "no_handoff",
    presentation,
  };
}

export function shouldPreserveActiveAssignment({ listening = false, runId = "", phase = "" } = {}) {
  return Boolean(
    listening
      && String(runId || "").trim()
      && assignmentUnderWay(phase)
  );
}

export function shouldAppendAssignmentEventLog(previousType = "", nextType = "") {
  return nextType !== "assignment_idle" || previousType !== "assignment_idle";
}

/**
 * Runs tasks one at a time, in order. Two runtime installs at once can share a
 * staging folder, and the later one would also decide which build is selected.
 * onBusyChange(true) fires when work starts, and (false) only after the last task.
 */
export function serialTasks(onBusyChange = () => {}) {
  let last = Promise.resolve();
  let pending = 0;
  return (task) => {
    pending += 1;
    if (pending === 1) onBusyChange(true);
    const run = last.then(task).finally(() => {
      pending -= 1;
      if (pending === 0) onBusyChange(false);
    });
    last = run.catch(() => {});
    return run;
  };
}

/** Text for "a newer pinned llama.cpp is waiting", or "" when there is nothing to say. */
export function runtimeUpdateNotice(plan) {
  const update = plan?.runtime_update;
  return update?.status === "available" && typeof update.message === "string" ? update.message : "";
}

export function desktopReadinessPresentation({
  paired = false,
  listening = false,
  runtimeAvailable = false,
  hubVerified = false,
  authFailure = null,
} = {}) {
  if (authFailure?.invalid) {
    return {
      ready: false,
      title: authFailure.title,
      message: authFailure.message,
      hubFact: authFailure.status,
      hubFactState: "blocked",
    };
  }
  if (!paired) {
    return {
      ready: false,
      title: "Connect this machine",
      message: "Pair with Hub using a one-time code before this Runner accepts assigned work.",
      hubFact: "Pair with Hub",
      hubFactState: "blocked",
    };
  }
  if (!runtimeAvailable) {
    return {
      ready: false,
      title: "Runtime needed",
      message: "Pairing is saved. Select a llama.cpp runtime before this machine runs assigned work.",
      hubFact: hubVerified ? "Hub verified" : "Hub check needed",
      hubFactState: hubVerified ? "ready" : "warning",
    };
  }
  if (!hubVerified) {
    return {
      ready: false,
      title: "Verify Hub connection",
      message: "Pairing and runtime are available. Run the readiness check to verify Hub access.",
      hubFact: "Hub check needed",
      hubFactState: "warning",
    };
  }
  if (!listening) {
    return {
      ready: false,
      title: "Ready to listen",
      message: "Readiness checks passed. Start listening when this machine should accept assigned work.",
      hubFact: "Hub verified",
      hubFactState: "ready",
    };
  }
  return {
    ready: true,
    title: "Ready",
    message: "Connected to Hub. Backend verified. Waiting for assigned work.",
    hubFact: "Hub verified",
    hubFactState: "ready",
  };
}

export function requiredDesktopReadinessFailure({ sidecarAvailable = false, status = "" } = {}) {
  if (!sidecarAvailable) {
    return "Runner desktop readiness is only available inside the desktop app.";
  }
  if (String(status || "").trim() !== "ok") {
    return "Runner desktop readiness did not return a successful structured status.";
  }
  return null;
}

export function isCredentialCanceled(message = "") {
  return /cancelled|canceled|user interaction|user.*cancel/i.test(String(message || ""));
}

// Why listening could not start, when Hub was not the reason.
export function userSafeStartFailure(message = "") {
  const text = String(message || "");
  if (/runner core|runner-core|packaged runner|infergrade.*not found|not found on PATH/i.test(text)) {
    return "Listening could not start, because the Runner core is not available. Run the self-test in Settings, under Advanced.";
  }
  return "Listening could not start. The reason is in Activity, under Live Runner logs.";
}

// How long the native side waits for a listener to end. An index run ends its tools and its model server first.
export const stopTakes = (indexRunning) => indexRunning ? "This can take up to a minute and a half." : "This can take up to half a minute.";

// What Settings says about this machine's connection: a line, and one below it. Both come from what is
// known now, so neither can outlast the reason for it.
export function connectionLines({
  pairingRead = "pending", paired = false, connectedBefore = false, refused = false, listening = false, starting = false,
  installing = false, engineFailure = "", offline = "", listenerEnded = "", trouble = "", held = false, label = "",
  stopping = false, stopFailed = false, paused = false, replaced = false, indexRunning = false,
} = {}) {
  const reconnect = "To use this machine again, choose Connect in browser.";
  if (stopping) return [`Stopping listening. ${stopTakes(indexRunning)}`, ""];
  if (stopFailed) return ["Listening did not stop yet. Try again in a moment. The reason is in Activity, under Live Runner logs.", ""];
  if (refused) return ["This machine’s connection to InferGrade has ended.", reconnect];
  if (!paired) {
    if (pairingRead === "pending") return ["Checking the saved connection…", ""];
    if (pairingRead === "failed") return ["Could not read this machine’s saved connection.", "Allow access to this computer’s credential store, then try again on Home."];
    if (connectedBefore) return ["Runner cannot use this machine’s saved connection.", reconnect];
    return ["Connect this machine", "You approve it in your browser."];
  }
  const name = label ? `Connected to your Hub as ${label}.` : "Connected to your Hub.";
  const retry = "To try again, choose Start listening.";
  if (installing) return ["Connected. Downloading llama.cpp, which runs the models. This happens once and can take a few minutes.", name];
  if (starting) return ["Connected. Starting to listen…", name];
  if (listening && replaced) return ["Listening with the connection it began with. A different one has been saved since.", "To use the new one, choose Stop listening, then Start listening."];
  if (listening) return offline
    ? ["Connected, but InferGrade cannot be reached. Runner keeps trying, and goes on by itself when it can.", name]
    : [paused ? "Connected and listening. New benchmarks are paused." : "Connected and listening for Hub runs.", name];
  if (engineFailure) return [`Connected. ${engineFailure}`, retry];
  if (offline) return [offline === "unanswered"
    ? "Connected, but InferGrade is having trouble. Nothing is wrong on this machine."
    : "Connected, but InferGrade could not be reached. Check your internet connection.", retry];
  if (listenerEnded === "start") return [`Connected. ${trouble || userSafeStartFailure()}`, retry];
  if (listenerEnded) return ["Connected. Listening stopped by itself. The reason is in Activity, under Live Runner logs.", "To listen again, choose Start listening."];
  if (held) return ["Connected. The run on Home needs a decision in Hub before this machine can listen.", name];
  return ["Connected. Not listening for Hub runs.", name];
}

// The native side's own words can end up in the line above.
export const connectingFailure = (message = "", { waiting = false } = {}) => waiting && hubNotReached(message)
  ? "InferGrade cannot be reached at the moment. Runner keeps trying, and this code stays valid."
  : waiting && /^(Hub (could not finish this connection|returned an invalid connection response)|Could not read the Hub connection response)\b/.test(message)
  ? "InferGrade is having trouble. Runner keeps trying, and this code stays valid."
  : /could not (?:load|save|replace|clear) runner token|credential stor(?:e|age)|runner profile/i.test(String(message))
  ? "This computer did not let Runner use its credential store, so this machine was not connected. Allow access, then try again."
  : String(message);

// A run that stopped without completing: the worker reports "Needs attention"
// for a failure and "Interrupted" when it was cut off. Either way it is no
// longer running, and it reports progress 100 whatever stage it stopped at.
export function assignmentStopped(phase = "") {
  return ["needs attention", "interrupted"].includes(String(phase || "").toLowerCase());
}

// The worker asks Hub for more work right after a failed run, and Hub usually has none.
// That says nothing about the failure, so its reason and its repair stay on screen.
// An interrupted run ended together with its listener. A new listener starts clean.
export function stoppedRunStays({ phase = "", runId = "" } = {}) {
  return String(phase).toLowerCase() === "needs attention" && Boolean(runId);
}

// The worker names a full or unwritable disk by code. Its sentence about it says neither
// "disk" nor "no space", and other failures can say "disk".
export function stoppedForSpace(payload = {}) {
  return [payload.recovery_kind, payload.error_code, payload.check_name].includes("insufficient_disk")
    || /no space left on device|insufficient free disk space/i.test(String(payload.description || ""));
}

// The worker's advice names Hugging Face after every failed download. Only an answer from
// Hugging Face itself says that access is missing. curl reports it some lines further down.
export function huggingFaceRefused(lines = []) {
  const last = lines.map((line) => /^Run \S+ failed: /.test(line)).lastIndexOf(true);
  if (last < 0) return false;
  return /https:\/\/(?:[\w-]+\.)*(?:huggingface\.co|hf\.co)\//.test(lines.slice(last).join("\n"))
    && /returned error: 40[13]\b/.test(lines[lines.length - 1]);
}

// Whether Hub has the result of a stopped run is open when it stopped while the result was being sent.
export const resultUnconfirmed = ({ phase = "", checkName = "" } = {}) =>
  assignmentStopped(phase) && ["Upload unconfirmed", "Completion unconfirmed"].includes(checkName);

// At work on this machine. The worker can add phases, so this names the ones that are not.
export function assignmentUnderWay(phase = "") {
  const normalized = String(phase || "").trim().toLowerCase();
  return Boolean(normalized) && !["idle", "complete"].includes(normalized) && !assignmentStopped(phase) && !assignmentWaiting(phase);
}

// A run that is waiting for something outside it before any work can happen:
// to be claimed or started, retried from Hub, given a runtime, or queued again.
// It is not running and it has not stopped part-way, so it has no stage, no
// progress and no elapsed time to show.
export function assignmentWaiting(phase = "") {
  const normalized = String(phase || "").trim().toLowerCase();
  return assignmentUnconfirmed(phase) || /^ready to |^handoff received$| needed$|^check in hub$|^no assignment$|^listening paused$/.test(normalized);
}

// The worker names its own pre-execution stage. Its word outranks any guess
// from the wording of a check.
// "non_executing" is the readiness check before any bytes are fetched. It is
// not a stage of the strip, so it names none.
const PREFLIGHT_STAGES = {
  artifact: "download",
  runtime_lock: "verify",
  model_load: "load",
  complete: "benchmark",
};

// The stage a run is at, or "" when nothing says. In order: what the phase
// itself states, the worker's structured stage, then the wording of the phase
// and the check. The progress figure is never read as a stage. A stopped run
// reports 100 wherever it stopped, and a benchmark at 93% of its iterations has
// not started to upload.
export function assignmentProgressStage({ phase = "", checkName = "", waitingForListener = false, preflightStage = "" } = {}) {
  if (waitingForListener || assignmentWaiting(phase)) return "";
  const normalizedPhase = String(phase || "").toLowerCase();
  const normalizedCheck = String(checkName || "").toLowerCase();
  const stopped = assignmentStopped(phase);
  if (normalizedPhase === "complete") return "complete";
  // The phase says a run is uploading. Only a stopped run is placed there by its
  // check, which then names the failure: a running task may be called anything.
  if (
    normalizedPhase.includes("upload")
    || normalizedPhase.includes("publish")
    || (stopped && (normalizedCheck.includes("upload") || normalizedCheck.includes("completion unconfirmed")))
  ) return "publish";
  // A stopped run is placed by what its failure names, not by the last stage it reported.
  const structured = stopped ? "" : PREFLIGHT_STAGES[String(preflightStage || "")] || "";
  if (structured) return structured;
  if (
    normalizedCheck.includes("runtime")
    || normalizedCheck.includes("llama.cpp")
    || normalizedCheck.includes("sha")
    || normalizedCheck.includes("verify")
    || normalizedCheck.includes("artifact identity")
  ) return "verify";
  // "Downloading" contains "loading": ask about the download first.
  if (normalizedCheck.includes("download") || normalizedPhase.includes("download")) return "download";
  if (normalizedCheck.includes("model load") || normalizedCheck.includes("loading") || normalizedPhase.includes("load")) return "load";
  if (
    normalizedPhase.includes("running")
    || normalizedPhase.includes("finaliz")
    || normalizedCheck.includes("benchmark")
    || normalizedCheck.includes("suite")
  ) return "benchmark";
  // Preparing is not downloading: readiness checks come first. Nothing names a stage yet.
  return "";
}

export const ASSIGNMENT_STAGE_ORDER = ["download", "verify", "load", "benchmark", "publish", "complete"];

// The state of every stage in the strip: complete, current, blocked or pending.
// Stages before the current one are complete when the run's order proves it.
// It does not for a run blocked at Check: a runtime check can fail in the
// readiness pass, before anything is downloaded, so Download stays unconfirmed.
export function assignmentStageStates({ phase = "", checkName = "", waitingForListener = false, preflightStage = "" } = {}) {
  const current = assignmentProgressStage({ phase, checkName, waitingForListener, preflightStage });
  const currentIndex = ASSIGNMENT_STAGE_ORDER.indexOf(current);
  const complete = String(phase || "").toLowerCase() === "complete";
  const blocked = assignmentStopped(phase);
  const earlier = blocked && current === "verify" ? "pending" : "complete";
  return Object.fromEntries(ASSIGNMENT_STAGE_ORDER.map((stage, index) => [stage,
    !current ? "pending"
      : complete ? "complete"
        : index < currentIndex ? earlier
          : index === currentIndex ? (blocked ? "blocked" : "current")
            : "pending",
  ]));
}

// Sizes are counted in 1024s, as the download cap is, and the units say so.
export function formatBytes(value = 0) {
  const bytes = Number(value) || 0;
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 ** 2) {
    return `${Math.round(bytes / 1024)} KiB`;
  }
  if (bytes < 1024 ** 3) {
    return `${Math.round(bytes / 1024 ** 2)} MiB`;
  }
  return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
}
