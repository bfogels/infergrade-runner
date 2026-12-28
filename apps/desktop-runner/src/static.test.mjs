import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

test("a llama.cpp update installs the offered build and rechecks the notice after every change", () => {
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  assert.match(js, /installManagedRuntime\(\{ runtimeId: llamaRuntimeUpdateId \}\)/);
  const installs = js.match(/llamaRuntimeReadiness = managedRuntimeInstallSummary\(result\);\n/g);
  const rechecked = js.match(/managedRuntimeInstallSummary\(result\);\n {2}await refreshRuntimeUpdate\(\);/g);
  assert.equal(rechecked.length, installs.length);
  assert.match(js, /runtimeRemovalSummary\(result\);\n {2}llamaRuntimeAvailable = false;\n {2}await refreshRuntimeUpdate\(\);/);
});

const listener = readFileSync(new URL("../src-tauri/src/listener.rs", import.meta.url), "utf8");

test("the window fits a small laptop screen, and its side column can always be reached", () => {
  // A 1080p screen at 150% leaves about 1280 by 670 points once the taskbar is gone, title bar included.
  const [main] = JSON.parse(readFileSync(new URL("../src-tauri/tauri.conf.json", import.meta.url), "utf8")).app.windows;
  assert.ok(main.minWidth <= 1000 && main.minHeight <= 560, "the smallest window has to fit that screen");
  // Tauri shrinks a new window to the free part of the screen, but never below the minimum.
  // The margin is in physical pixels. It leaves room for the title bar, which Tauri does not count on a Mac.
  assert.ok(main.preventOverflow.height >= 56);
  const side = readFileSync(new URL("./styles.css", import.meta.url), "utf8").match(/\n\.desktop-side \{([^}]*)\}/)[1];
  assert.match(side, /overflow-y: auto/);
});

test("desktop shell permission shapes keep version separate from URL-scoped commands", () => {
  const capability = JSON.parse(
    readFileSync(new URL("../src-tauri/capabilities/default.json", import.meta.url), "utf8")
  );
  const permissions = capability.permissions.flatMap((permission) => permission.allow || []);
  const shapes = permissions.map((entry) => JSON.stringify(entry.args || []));

  assert.ok(shapes.includes(JSON.stringify(["--version"])));
  assert.ok(shapes.includes(JSON.stringify(["desktop-self-test"])));
  assert.ok(capability.permissions.includes("deep-link:default"));
  assert.ok(capability.permissions.includes("shell:allow-open"));
  assert.ok(shapes.some((shape) => shape.includes('"start"') && shape.includes('"--api-url"')));
  assert.equal(shapes.some((shape) => shape.includes('"pair"') && shape.includes('"--api-url"')), false);
  assert.equal(shapes.includes(JSON.stringify(["install-runtime", "--runtime", "llama.cpp"])), false);
  assert.ok(shapes.some((shape) => shape.includes('"install-runtime"') && shape.includes('"--select-existing"')));
  assert.ok(shapes.some((shape) => shape.includes('"observe-runtime"') && shape.includes('"--endpoint"') && shape.includes('"canary"')));
});

test("desktop observed intake stays narrow, token-free, and endpoint-private", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const helpers = readFileSync(new URL("./desktopHelpers.js", import.meta.url), "utf8");
  const rust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");

  assert.ok(js.includes('invoke("run_observed_runtime"'));
  assert.ok(js.includes("observedRuntimeHandoffFromDeepLink"));
  assert.ok(js.includes("currentObservedRunId"));
  assert.ok(js.includes("This observation expired. Start a fresh observed check from Hub."));
  assert.ok(js.includes("This observation already contains a different result."));
  assert.ok(js.includes("10-minute safety limit"));
  assert.ok(helpers.includes("review the result and available next steps"));
  assert.ok(helpers.includes("does not yet verify the exact model artifact or runtime"));
  assert.equal(js.includes("fixed five-case canary"), false);
  assert.ok(js.includes("showObservedRuntimeHubAction(presentation.hubLabel)"));
  assert.ok(js.includes("showObservedRuntimeUncertainFailureActions()"));
  assert.ok(js.includes('hubUrl.searchParams.set("tab", "build")'));
  assert.ok(js.includes("if (observedRuntimeCheckRunning)"));
  const observedStart = js.indexOf("async function runObservedRuntimeCheck");
  const observedEnd = js.indexOf("function applyPairingIntentFromDeepLinks", observedStart);
  const observedCheck = js.slice(observedStart, observedEnd);
  assert.ok(observedCheck.indexOf("try {") < observedCheck.indexOf("normalizeDesktopApiUrl"));
  assert.equal(js.includes("localStorage.setItem(\"infergrade.runner.observedEndpoint\""), false);
  assert.equal(js.includes("localStorage.setItem(API_URL_STORAGE_KEY, handoff.apiUrl)"), false);
  assert.ok(helpers.includes("observed_run_id"));
  assert.ok(helpers.includes("observed_api_url"));
  assert.ok(helpers.includes("unexpected observed-runtime handoff parameter"));
  assert.ok(rust.includes("async fn run_observed_runtime"));
  assert.ok(rust.includes("/v1/observed-runs/{observed_run_id}/result"));
  assert.ok(rust.includes("OBSERVED_RUNTIME_MAX_CAPTURED_OUTPUT_BYTES"));
  assert.ok(rust.includes("observed_quick_suite"));
  assert.ok(rust.includes("Pair this machine with Hub before running an observed check."));
  assert.ok(rust.includes("OBSERVED_RUNTIME_MAX_SECONDS"));
  assert.ok(rust.includes("observed_exit_matches_suite"));
  assert.equal(rust.includes("DESKTOP_SIDECAR_DIAGNOSTIC_COMMANDS: &[&str] =\n    &[\"--version\", \"desktop-self-test\", \"desktop-readiness\", \"observe-runtime\"]"), false);
});

test("desktop onboarding exposes paste-code pairing, reset, and bundled runner self-test", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const helpers = readFileSync(new URL("./desktopHelpers.js", import.meta.url), "utf8");
  const rust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");

  assert.ok(js.includes("normalizeDesktopApiUrl"));
  assert.ok(js.includes("desktop-self-test"));
  assert.ok(js.includes('invoke("redeem_runner_pairing"'));
  assert.ok(js.includes('invoke("reset_runner_pairing"'));
  assert.ok(js.includes('invoke("runner_pairing_status"'));
  assert.ok(js.includes('invoke("listener_start_plan"'));
  assert.ok(js.includes('invoke("start_runner_listener"'));
  assert.ok(js.includes('invoke("stop_runner_listener"'));
  assert.ok(js.includes('document.querySelectorAll("[data-start-runner]")'));
  assert.ok(js.includes('document.querySelectorAll("[data-reset-pairing]")'));
  assert.ok(js.includes("setRunnerButtonsDisabled"));
  assert.ok(js.includes('mockState === "pairing-expired"'));
  assert.ok(js.includes("applyHubAuthenticationFailure"));
  assert.ok(js.includes('hubUrl.searchParams.set("tab", "setup")'));
  assert.ok(js.includes('hubUrl.searchParams.set("tab", "runs")'));
  assert.ok(js.includes('hubUrl.searchParams.set("run_id", currentAssignmentRunId)'));
  assert.ok(js.includes('openHub(button.dataset.hubTarget || "home")'));
  assert.ok(js.includes('document.documentElement.dataset.listening = listening ? "true" : "false";'));
  assert.ok(js.includes('setStatus(childProcess ? "Listening" : pairedForUi() ? "Paused" : "Pairing needed"'));
  assert.ok(js.includes("childProcess = { preview: true };"));
  assert.ok(helpers.includes("Start listening when this machine should accept assigned work."));
  assert.ok(js.includes('listen("runner-listener-event"'));
  assert.equal(js.includes('Command.sidecar(SIDECAR_NAME, ["start"'), false);
  assert.equal(js.includes('invoke("load_runner_token"'), false);
  assert.equal(js.includes("previewToken"), false);
  assert.equal(js.includes("form.elements.hubToken"), false);
  assert.ok(js.includes("typedToken: null"));
  assert.ok(js.includes("typedTokenPresent: false"));
  assert.ok(helpers.includes("Connected to your Hub"));
  assert.ok(js.includes("Runner profile is saved, but the token is unavailable. Pair again or reset pairing."));
  assert.ok(js.includes("Runner token is saved, but the profile is unavailable. Pair again or reset pairing."));
  assert.ok(rust.includes("fn redeem_runner_pairing"));
  assert.ok(rust.includes("fn reset_runner_pairing"));
  assert.ok(rust.includes("fn runner_pairing_status"));
  assert.ok(rust.includes(".manage(listener::ListenerProcess::default())"));
  for (const command of ["listener_start_plan", "start_runner_listener", "stop_runner_listener"]) {
    assert.ok(rust.includes("listener::" + command));
    assert.ok(listener.includes("fn " + command + "("));
  }
  assert.ok(rust.includes('const SIDECAR_BINARY_NAME: &str = "infergrade-sidecar"'));
  assert.equal(rust.includes('.sidecar("binaries/infergrade-sidecar")'), false);
  assert.ok(listener.includes(".sidecar(SIDECAR_BINARY_NAME)"));
  assert.equal(listener.includes('.sidecar("binaries/infergrade-sidecar")'), false);
  assert.ok(rust.includes("fn worker_protocol_preview"));
  assert.ok(rust.includes("fn worker_protocol_ping"));
  assert.ok(rust.includes("send_worker_json_request"));
  assert.ok(rust.includes("runner_register_payload"));
  assert.ok(rust.includes("claim_run_job_payload"));
  assert.ok(listener.includes("runner-listener-event"));
  assert.equal(rust.includes("#[tauri::command]\nfn load_runner_token"), false);
  assert.equal(listener.includes("fn load_runner_token"), false);
  assert.ok(rust.includes("save_runner_profile"));
  assert.ok(rust.includes("clear_runner_profile"));
  assert.ok(rust.includes("load_runner_profile"));
});

test("desktop pairing keeps successful pairing when automatic start fails", () => {
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");

  assert.ok(js.includes("userSafeStartFailure"));
  // The connection is saved by then. Settings says so before it says what went wrong: see connectionLines.
  assert.ok(js.includes("listenerTrouble = userSafeStartFailure(text);"));
  // One place writes the line about the connection, from what is known.
  assert.doesNotMatch(js, /pairState\.textContent\s*=/);
  assert.ok(js.includes("await startRunner({ confirmStarted: true });"));
  assert.ok(js.includes("Runner exited with code"));
  assert.ok(js.includes("before listening"));
  assert.equal(js.includes("pairState.textContent = \"Pairing failed. Check that the code has not expired, then try again.\";"), false);
  assert.ok(js.includes("checkRunnerStartupSelfTest"));
  assert.ok(js.includes("checkRunnerStartupSelfTest({ required: true })"));
  assert.ok(js.includes("Checking Runner startup self-test"));
});

test("desktop details drawer keeps runtime, logs, and support progressive", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const css = readFileSync(new URL("./styles.css", import.meta.url), "utf8");
  const rust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");
  const engine = readFileSync(new URL("../../../crates/runner-engine/src/lib.rs", import.meta.url), "utf8");

  assert.ok(js.includes("renderLocalReadinessChecklist"));
  assert.ok(js.includes("refreshModelCache"));
  assert.ok(js.includes('invoke("desktop_model_cache_status"'));
  assert.ok(js.includes('invoke("clear_desktop_model_cache"'));
  assert.ok(js.includes("renderPrimaryReadiness"));
  assert.ok(js.includes("renderAssignmentActive"));
  assert.ok(js.includes("@tauri-apps/plugin-shell"));
  assert.ok(js.includes("shell.open(url)"));
  assert.equal(js.includes("form.elements.firstRunModelPath"), false);
  assert.equal(js.includes("form.elements.firstRunUploadRunId"), false);
  assert.equal(js.includes("form.elements.runtimeId"), false);
  assert.ok(js.includes("Paired through the OS credential store. Tokens stay out of this browser UI."));
  // Disconnect asks its own question, waits for the stop, and goes no further after a no.
  // Nothing saved is removed before a yes, whether this machine listens or not.
  const reset = js.slice(js.indexOf("async function resetPairing("), js.indexOf("async function runDesktopSelfTest("));
  assert.match(reset, /title: "Disconnect this machine\?"/);
  assert.match(reset, /const agreed = await askKnowingListener\(question, [\s\S]{0,300}?\);\s*if \(!agreed\) return false;/);
  assert.ok(reset.indexOf("await askKnowingListener(") < reset.indexOf("await removeConnection("));
  // One place removes it, and each way there asks first.
  assert.equal(js.split('invoke("reset_runner_pairing")').length - 1, 1);
  assert.equal(js.split("await removeConnection(").length - 1, 2);
  const connect = js.slice(js.indexOf("async function connectRunnerInBrowser("), js.indexOf("async function listenAfterConnecting("));
  assert.match(connect, /const agreed = await askKnowingListener\([\s\S]{0,900}?if \(!agreed \|\| connecting\(\)\) return;\s*if \(dead && savedConnectionIsDead\(\)\) await removeConnection\(invoke\);/);
  assert.ok(js.includes('invoke("llama_cpp_runtime_plan"'));
  assert.ok(js.includes('invoke("install_managed_llama_cpp_runtime"'));
  assert.ok(js.includes('invoke("remove_selected_llama_cpp_runtime"'));
  assert.ok(js.includes("inspectRuntimePlan({ reconcileStale: true })"));
  assert.ok(js.includes("removeManagedFiles: false"));
  assert.ok(js.includes("renderAssignmentPreflightOutcome"));
  assert.ok(js.includes("handoffListenerStartDisposition"));
  assert.ok(js.includes("return { started: false, disposition: startDisposition };"));
  assert.ok(js.includes("if (preflightOutcome?.blocking)"));
  assert.ok(js.includes("shouldPreserveActiveAssignment"));
  assert.ok(js.includes("Readiness check skipped while the active assignment is running"));
  assert.ok(js.includes("preserveTerminalNotice: true"));
  assert.ok(js.includes("remain claim-bound checks before scoring"));
  assert.ok(js.includes('invoke("select_existing_llama_cpp_runtime"'));
  assert.ok(js.includes("runtimePath,"));
  assert.ok(js.includes("runtimeId: null"));
  assert.ok(js.includes("Choose llama-cli or llama-cli.exe"));
  assert.ok(js.includes("SHA-256 verified"));
  assert.ok(js.includes("no independent signature"));
  assert.ok(js.includes("Retry install, remove the selected runtime, or select an existing llama.cpp binary."));
  assert.ok(js.includes("Replacing the selected llama.cpp runtime with the managed runtime. Local binaries are not deleted."));
  assert.equal(js.includes("executeSidecar(runtimeCommandArgs([\"--select-existing\"])"), false);
  assert.ok(rust.includes("fn llama_cpp_runtime_plan"));
  assert.ok(rust.includes("engine_llama_cpp_runtime_status()"));
  assert.ok(js.includes('plan?.native_runtime_status === "available"'));
  assert.ok(js.includes("The selected executable is missing."));
  assert.ok(rust.includes("runtime_id: Option<String>"));
  assert.ok(rust.includes("fn install_managed_llama_cpp_runtime"));
  assert.ok(rust.includes("engine_install_managed_llama_cpp_runtime"));
  assert.ok(rust.includes("fn remove_selected_llama_cpp_runtime"));
  assert.ok(rust.includes("This is authenticated Hub assignment state only."));
  assert.ok(rust.includes("after claim and before benchmark scoring"));
  assert.ok(rust.includes("engine_remove_selected_llama_cpp_runtime"));
  assert.ok(rust.includes("fn select_existing_llama_cpp_runtime"));
  assert.ok(rust.includes("fn desktop_model_cache_status"));
  assert.ok(rust.includes("fn clear_desktop_model_cache"));
  assert.ok(rust.includes("engine_select_existing_llama_cpp_runtime"));
  assert.ok(engine.includes("fn install_managed_llama_cpp_runtime"));
  assert.ok(engine.includes("fn remove_selected_llama_cpp_runtime"));
  assert.ok(engine.includes("fn select_existing_llama_cpp_runtime"));
  assert.ok(engine.includes("selected_existing"));
  assert.ok(engine.includes("fn verify_runtime_download_manifest"));
  assert.ok(engine.includes("signature_url"));
  assert.ok(engine.includes("rollback_runtime_id"));
  assert.ok(js.includes("recommended.platform?.human"));
  assert.ok(js.includes("selected_channel"));
  assert.ok(js.includes("Runtime channel:"));
  assert.ok(js.includes("Updates are manual."));
});

test("desktop runtime panel keeps readiness truthful and Docker optional", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const rust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");
  const capability = JSON.parse(
    readFileSync(new URL("../src-tauri/capabilities/default.json", import.meta.url), "utf8")
  );
  const permissions = capability.permissions.flatMap((permission) => permission.allow || []);
  const shapes = permissions.map((entry) => JSON.stringify(entry.args || []));

  assert.ok(js.includes("desktop-readiness"));
  assert.ok(js.includes("renderDesktopReadiness"));
  assert.ok(js.includes("parseDesktopReadinessOutput"));
  assert.ok(js.includes("Desktop readiness fallback"));
  assert.ok(js.includes("Open the desktop app to verify local execution readiness."));
  assert.ok(js.includes("Local execution readiness is available for Hub-assigned work."));
  assert.ok(readFileSync(new URL("./desktopHelpers.js", import.meta.url), "utf8").includes("Run the readiness check to verify Hub access."));
  assert.ok(js.includes('invoke("worker_protocol_ping"'));
  assert.ok(js.includes("Exact artifact constraints, immutable runtime binding, and model load remain claim-bound"));
  assert.ok(js.includes('invoke("desktop_sidecar_diagnostic", { args })'));
  assert.ok(js.includes('runDesktopSidecarDiagnostic(["desktop-readiness"])'));
  assert.ok(js.includes("checkDesktopReadiness({ required: true })"));
  assert.ok(js.includes("if (required) {\n      throw error;"));
  assert.ok(js.includes('runDesktopSidecarDiagnostic(["desktop-self-test"])'));
  assert.ok(js.includes('runDesktopSidecarDiagnostic(["--version"])'));
  assert.ok(rust.includes("desktop_sidecar_diagnostic"));
  assert.ok(rust.includes('["--version", "desktop-self-test", "desktop-readiness"]'));
  assert.ok(shapes.includes(JSON.stringify(["desktop-readiness"])));
});

test("desktop readiness copy does not overclaim when native runtime is missing", () => {
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const helpers = readFileSync(new URL("./desktopHelpers.js", import.meta.url), "utf8");

  assert.ok(js.includes("runtime === \"available\""));
  assert.ok(js.includes("Select a native runtime before assigned local work"));
  assert.ok(js.includes("desktopReadinessPresentation"));
  assert.ok(js.includes("verified:hubConnectionVerified"));
  assert.ok(helpers.includes("Pairing is saved. Select a llama.cpp runtime"));
  assert.ok(js.includes("lastReadinessCheckAt = new Date();"));
  assert.ok(js.includes("if (!payload.status)"));
  assert.equal(js.includes("Docker not found. Native benchmarks are available; advanced sandboxed benchmarks are disabled.\";"), false);
});

test("desktop public local check keeps upload recovery fields out of the product UI", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const helpers = readFileSync(new URL("./desktopHelpers.js", import.meta.url), "utf8");
  const rust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");
  const tauriConfig = readFileSync(new URL("../src-tauri/tauri.conf.json", import.meta.url), "utf8");
  const tauriCargo = readFileSync(new URL("../src-tauri/Cargo.toml", import.meta.url), "utf8");
  const packageJson = readFileSync(new URL("../package.json", import.meta.url), "utf8");

  assert.ok(js.includes('listen("runner-first-run-event"'));
  assert.ok(js.includes('invoke("run_desktop_native_first_run"'));
  assert.ok(js.includes("readFirstRunModelPath"));
  assert.ok(js.includes("readFirstRunUploadRunId"));
  assert.ok(js.includes("firstRunHandoffFromUrl"));
  assert.ok(js.includes("firstRunHandoffFromDeepLink"));
  assert.ok(js.includes("initFirstRunDeepLinkHandoff"));
  assert.ok(helpers.includes("infergrade-runner:"));
  assert.ok(js.includes("@tauri-apps/plugin-deep-link"));
  assert.ok(js.includes("@tauri-apps/plugin-dialog"));
  assert.ok(js.includes('invoke("refresh_desktop_runtime_catalog"'));
  assert.ok(rust.includes("refresh_desktop_runtime_catalog"));
  assert.ok(helpers.includes("first_run_run_id"));
  assert.ok(helpers.includes("first_run_worker_id"));
  assert.ok(helpers.includes("sensitive handoff parameter"));
  assert.ok(js.includes("URLSearchParams(window.location.search"));
  assert.ok(js.includes("FIRST_RUN_HANDOFF_RUN_ID_STORAGE_KEY"));
  assert.ok(js.includes("urlHandoff.runId ? urlHandoff.workerId : storedWorkerId"));
  assert.ok(js.includes("removeItem(FIRST_RUN_HANDOFF_WORKER_ID_STORAGE_KEY)"));
  assert.ok(js.includes("applyFirstRunHandoff();"));
  assert.ok(js.includes("selectableLocalModel(modelPath, discoveredModelPath)"));
  assert.ok(js.includes("native_first_run evidence"));
  assert.ok(js.includes("payload?.artifact?.path"));
  assert.ok(js.includes("payload?.bundle_artifact?.path"));
  assert.equal(js.includes("firstRunUploadToken"), false);
  assert.equal(js.includes('params.get("access_token")'), false);
  assert.equal(js.includes("FIRST_RUN_HANDOFF_TOKEN"), false);
  assert.ok(tauriConfig.includes('"deep-link"'));
  assert.ok(tauriConfig.includes('"schemes": ["infergrade-runner"]'));
  assert.ok(tauriConfig.includes('"shell"'));
  assert.ok(tauriConfig.includes('https://infergrade\\\\.com'));
  assert.ok(tauriCargo.includes("tauri-plugin-deep-link"));
  assert.ok(packageJson.includes("@tauri-apps/plugin-deep-link"));
  assert.ok(rust.includes("fn native_first_run_input"));
  assert.ok(rust.includes("async fn run_desktop_native_first_run"));
  assert.ok(rust.includes("fn desktop_first_run_artifact_dir"));
  assert.ok(rust.includes("write_native_first_run_artifact"));
  assert.ok(rust.includes("write_native_first_run_bundle_payload"));
  assert.ok(rust.includes("native_first_run_bundle_payload"));
  assert.ok(rust.includes("LlamaCppRuntime::resolve"));
  assert.ok(rust.includes("engine_run_native_first_run_with_events"));
  assert.ok(rust.includes("build_run_claim_request"));
  assert.ok(rust.includes("build_run_bundle_upload_request"));
  assert.ok(rust.includes("execute_hub_json_request"));
  assert.ok(rust.includes("DesktopTokenStore"));
  assert.ok(rust.includes("RunnerEvent::Error"));
  assert.ok(rust.includes("upload: false"));
  assert.ok(rust.includes("tauri_plugin_deep_link::init()"));
});

test("desktop runner engine logic is separated from the Tauri adapter", () => {
  const tauriCargo = readFileSync(new URL("../src-tauri/Cargo.toml", import.meta.url), "utf8");
  const tauriRust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");
  const rootCargo = readFileSync(new URL("../../../Cargo.toml", import.meta.url), "utf8");
  const cliCargo = readFileSync(new URL("../../../apps/runner-cli/Cargo.toml", import.meta.url), "utf8");
  const cliRust = readFileSync(new URL("../../../apps/runner-cli/src/main.rs", import.meta.url), "utf8");

  assert.ok(tauriCargo.includes("infergrade_runner_engine"));
  assert.ok(tauriRust.includes("use infergrade_runner_engine::"));
  assert.equal(tauriRust.includes("fn runner_register_payload("), false);
  assert.equal(tauriRust.includes("fn verify_runtime_download_manifest("), false);
  assert.equal(tauriRust.includes("fn normalize_desktop_api_url("), false);
  assert.ok(rootCargo.includes("crates/runner-engine"));
  assert.ok(rootCargo.includes("apps/runner-cli"));
  assert.ok(cliCargo.includes("infergrade_runner_engine"));
  assert.ok(cliRust.includes("runtime plan"));
  assert.ok(cliRust.includes("runtime select-existing --runtime-path <path>"));
  assert.ok(cliRust.includes("select_existing_llama_cpp_runtime"));
  assert.ok(cliRust.includes("llama_cpp_runtime_plan"));
});

test("desktop legacy handoff path stays token-free and hidden from normal UI", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const helpers = readFileSync(new URL("./desktopHelpers.js", import.meta.url), "utf8");
  const rust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");

  assert.ok(js.includes("FIRST_RUN_HANDOFF_RUN_ID_STORAGE_KEY"));
  assert.ok(js.includes("firstRunHandoffFromParams"));
  assert.ok(js.includes("firstRunHandoffFromDeepLink"));
  assert.ok(js.includes("urlHandoff.apiUrl"));
  assert.ok(js.includes("expectedRunnerVersion"));
  assert.ok(js.includes("Ignored first-run handoff with"));
  assert.ok(js.includes("window.localStorage.setItem(API_URL_STORAGE_KEY, urlHandoff.apiUrl);"));
  assert.ok(js.includes('invoke("run_desktop_native_first_run"'));
  assert.ok(js.includes("uploadRunId"));
  assert.ok(js.includes("uploadWorkerId"));
  assert.ok(js.includes("clearFirstRunHandoff();"));
  assert.ok(js.includes("Ready to upload this first-run result to Hub run"));
  assert.equal(js.includes("uploadToken"), false);
  assert.equal(js.includes("execution_token"), false);
  assert.equal(js.includes("runnerToken"), false);
  assert.ok(helpers.includes("sensitiveKeys"));
  assert.ok(helpers.includes("first_run_api_url"));
  assert.ok(helpers.includes("expected_runner_version"));
  assert.ok(helpers.includes("token|secret|authorization|bearer"));
  assert.ok(helpers.includes("authorization"));
  assert.ok(helpers.includes("bearer"));
  assert.ok(rust.includes("fn upload_desktop_native_first_run"));
  assert.ok(rust.includes("load_runner_token_value()?"));
  assert.ok(rust.includes("build_run_claim_request"));
  assert.ok(rust.includes("build_run_bundle_upload_request"));
  assert.ok(rust.includes("build_run_completion_request"));
  assert.ok(rust.includes("Pair with Hub before uploading a native first-run result."));
  assert.equal(rust.includes("runner_token: String"), false);
});

test("desktop assignment panel renders real listener progress updates", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const helpers = readFileSync(new URL("./desktopHelpers.js", import.meta.url), "utf8");
  const rust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");

  assert.ok(js.includes("assignmentTitleFromRunId"));
  assert.ok(js.includes("waitingForListener: !childProcess"));
  assert.ok(js.includes('assignmentTime.textContent = assignmentUnconfirmed(currentAssignmentPhase) ? "" : "Not started"'));
  assert.ok(js.includes("assignmentClockTransition"));
  assert.ok(js.includes("currentFirstRunUploadRunId() && !recentCompletion ? renderAssignmentFromHandoff({ idle: true }) : renderAssignmentIdle()"));
  assert.ok(js.includes("renderAssignmentFromHandoff({ force: true })"));
  assert.ok(js.includes("renderAssignmentFromListenerEvent"));
  assert.ok(js.includes("clearFirstRunHandoff({ renderAssignment: false })"));
  assert.ok(js.includes("renderAssignmentFromListenerLine"));
  assert.ok(js.includes("Claimed run"));
  assert.ok(js.includes("Runner claimed Hub-assigned work and is preparing local execution."));
  assert.ok(js.includes("Handoff received"));
  // What the panel says of a run from Hub is decided, and tested, in desktopHelpers.js.
  assert.ok(js.includes("savedRunPanel({ listening: Boolean(childProcess), state: hubRun.state(runId), connected: canListen() })"));
  assert.ok(js.includes("install_required_runtime_catalog_target"));
  assert.ok(js.includes('invoke("resume_hub_run"'));
  assert.ok(js.includes("Runtime installed · Hub run requeued"));
  assert.ok(js.includes("Repair runtime and retry"));
  assert.ok(js.includes("Runtime repaired · Hub run requeued"));
  assert.ok(js.includes("catalogRuntimeRepairRequirement"));
  assert.ok(js.includes('mockAssignment === "runtime-repair"'));
  assert.ok(js.includes("The required runtime is installed, but Hub could not requeue the run."));
  assert.ok(rust.includes("async fn resume_hub_run"));
  assert.ok(rust.includes('format!("/v1/runs/{run_id}/resume")'));
  assert.ok(helpers.includes("Specialized runtime required"));
  assert.ok(helpers.includes("Choose reviewed artifact in Hub"));
  assert.ok(rust.includes("engine_install_active_runtime_catalog_target"));
  assert.ok(js.includes("currentHandoffRunId"));
  assert.equal(js.includes("Waiting for local runtime and model readiness"), false);
  assert.ok(js.includes('payload.type === "assignment_update" || payload.type === "assignment_idle"'));
  assert.ok(js.includes("function assignmentTimingSummary(timing = {})"));
  assert.ok(js.includes('timing?.timing_version !== "run_lifecycle_timing_v1"'));
  assert.ok(js.includes('artifact: "Preparing model"'));
  assert.ok(js.includes('capability: "Running capability tasks"'));
  assert.ok(js.includes("assignmentTimingSummary(payload.lifecycle_timing)"));
  assert.ok(js.includes('remaining: redactSecrets(payload.remaining || assignmentTimingSummary(payload.lifecycle_timing))'));
  assert.equal(js.includes('`${payload.remaining}${/remaining/i.test(payload.remaining)'), false);
  assert.ok(js.includes("in this phase"));
  assert.ok(js.includes("Hub assignment ${payload.phase || \"update\"}"));
  assert.ok(js.includes("renderAssignmentActive({"));
  assert.ok(js.includes("phase === \"Complete\" ? 100 : 32"));
  assert.ok(js.includes("function renderAssignmentTime()"));
  assert.ok(js.includes("function startAssignmentClock()"));
  assert.ok(js.includes("window.setInterval(() => {"));
  assert.ok(js.includes("renderAssignmentTime();"));
  assert.ok(js.includes("stopAssignmentClock();"));
  assert.ok(js.includes("IGRP-[redacted]"));
  assert.ok(js.includes("Bearer [redacted]"));
  assert.ok(js.includes("description: redactSecrets(recovery?.description || payload.description"));
  assert.ok(js.includes("payload.check_name || payload.checkName || payload.stage"));
  assert.ok(js.includes("Capability benchmark (.+?)"));
  assert.ok(js.includes("Runner is executing Hub-assigned benchmark checks."));
  assert.ok(js.includes("No Hub assignment is currently queued for this Runner."));
  assert.ok(js.includes("shouldAppendAssignmentEventLog(lastAssignmentEventType, payload.type)"));
  assert.ok(js.includes('invoke("reconcile_hub_run_handoff"'));
  assert.ok(js.includes("clearFirstRunHandoff();"));
  assert.ok(rust.includes("async fn reconcile_hub_run_handoff"));
  assert.ok(rust.includes('matches!(status, "completed" | "failed" | "cancelled")'));
  assert.ok(listener.includes('const DESKTOP_EVENT_PREFIX: &str = "INFERGRADE_DESKTOP_EVENT "'));
  assert.ok(listener.includes("fn desktop_assignment_event_from_line"));
  assert.ok(listener.includes("fn listener_events_from_output"));
  assert.ok(listener.includes('.env("INFERGRADE_DESKTOP_EVENTS", "1")'));
  assert.ok(listener.includes('emit_listener_event(&event_app, payload);'));
  assert.ok(js.includes("Installed llama.cpp runtime selected. No install command was run."));
});

test("desktop update and local platform states begin honestly", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");

  assert.ok(js.includes('updateChannel.textContent = "Current release"'));
  assert.ok(js.includes('backendTitle.textContent = "Local backend"'));
  assert.ok(js.includes("displayCacheArtifactName"));
});

test("completed Hub work remains visible with a result action after the listener returns idle", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const css = readFileSync(new URL("./styles.css", import.meta.url), "utf8");

  assert.ok(js.includes("let recentCompletion = null"));
  assert.ok(js.includes("function renderRecentCompletion"));
  assert.ok(js.includes('assignmentKicker.textContent = "Completed and uploaded"'));
  assert.ok(js.includes('assignmentOpenHubButton.textContent = completion.resultId ? "Open evidence" : "Open run"'));
  assert.ok(js.includes('assignmentOpenHubButton.textContent = "Open in Hub"'));
  assert.ok(js.includes('hubUrl.searchParams.set("result", currentAssignmentResultId)'));
});

test("tauri commands prepare the platform sidecar before startup", () => {
  const packageJson = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
  const prepareScript = readFileSync(new URL("../scripts/prepare-sidecar.mjs", import.meta.url), "utf8");

  assert.equal(packageJson.scripts.pretauri, "node scripts/prepare-sidecar.mjs");
  assert.equal(packageJson.scripts["prebuild:windows"], "node scripts/prepare-sidecar.mjs");
  assert.ok(prepareScript.includes('run("cargo"'));
  assert.ok(prepareScript.includes("copyFileSync"));
  assert.ok(prepareScript.includes("spawnSync"));
  assert.equal(prepareScript.includes("bash"), false);
});

test("desktop enforces one process around shared pairing state", () => {
  const cargo = readFileSync(new URL("../src-tauri/Cargo.toml", import.meta.url), "utf8");
  const rust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");

  assert.ok(cargo.includes('tauri-plugin-single-instance = { version = "2", features = ["deep-link"] }'));
  assert.ok(rust.includes("tauri_plugin_single_instance::init"));
  assert.ok(rust.includes("PAIRING_STATE_LOCK.read().await"));
  assert.ok(rust.includes("PAIRING_STATE_LOCK.write().await"));
});

test("desktop legacy support actions stay token-free and out of the visible drawer", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const rust = readFileSync(new URL("../src-tauri/src/lib.rs", import.meta.url), "utf8");

  assert.ok(js.includes("lastFirstRunPayload"));
  assert.ok(js.includes('invoke("desktop_support_summary"'));
  assert.ok(js.includes('invoke("retry_desktop_native_first_run_upload"'));
  assert.ok(js.includes("artifactPath"));
  assert.ok(js.includes("bundleArtifactPath"));
  assert.equal(js.includes("payload: lastFirstRunPayload"), false);
  assert.ok(js.includes("Retry upload requires saved local result and bundle artifacts."));
  assert.ok(js.includes("navigator.clipboard.writeText"));
  assert.ok(js.includes("Copy support summary"));
  assert.ok(js.includes("Copy artifact path"));
  assert.ok(js.includes("Retry upload"));
  assert.equal(js.includes("firstRunUploadToken"), false);
  assert.equal(js.includes("runnerToken"), false);
  assert.ok(rust.includes("fn desktop_support_summary"));
  assert.ok(rust.includes("build_support_summary"));
  assert.ok(rust.includes("fn retry_desktop_native_first_run_upload"));
  assert.ok(rust.includes("artifact_path_under_root"));
  assert.ok(rust.includes("load_retry_first_run_payload"));
  assert.ok(rust.includes("load_retry_bundle_payload"));
  assert.ok(rust.includes("upload_desktop_native_first_run"));
});

test("every runtime install goes through the one-at-a-time queue", () => {
  const main = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  const required = main.match(/invoke\("install_required_runtime_catalog_target"/g) || [];
  const queued = main.match(/queueRuntimeInstall\(\(\) => invoke\("install_required_runtime_catalog_target"/g) || [];
  assert.ok(required.length > 0);
  assert.equal(queued.length, required.length);
  // The managed installer has one caller, and that caller is the queue.
  assert.equal((main.match(/runManagedRuntimeInstall\(/g) || []).length, 2);
  assert.match(main, /queueRuntimeInstall\(\(\) => runManagedRuntimeInstall\(options\)\)/);
  assert.equal((main.match(/invoke\("install_managed_llama_cpp_runtime"/g) || []).length, 1);
  assert.match(main, /disabled = disabled \|\| llamaRuntimeInstalling;/);
  // Checking readiness, repairing and starting all wait before deciding what to install.
  assert.equal((main.match(/await runtimeInstallsSettled\(\);/g) || []).length, 3);
  assert.match(main, /setRuntimeActionDisabled\(busy\);\n  renderLocalReadinessChecklist\(\);/);
});

test("nothing to do in Hub never clears a failed run from the screen, by event or by text", () => {
  const js = readFileSync(new URL("./main.js", import.meta.url), "utf8");
  // Both ways in which the worker says that there is nothing to claim use the same rule.
  assert.equal(js.match(/hubRun\.nothingToClaim\(\);/g).length, 1);
  assert.equal(js.match(/renderNothingToClaim\(\);/g).length, 2);
  assert.match(js, /function renderNothingToClaim\(\) \{[\s\S]{0,200}?if \(stoppedRunStays\(\{ phase: currentAssignmentPhase, runId: currentAssignmentRunId \}\)\) return;/);
});
