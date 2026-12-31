// Pages own their markup; command controllers hydrate stable controls in named slots.
import { assignmentProgressStage, formatBytes, stopTakes } from "./desktopHelpers.js";
// Strings from the machine or Hub must pass through escapeHtml.
export const escapeHtml = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const slot = (state, key) =>
  state.components?.[key]?.render(state.components[key].state) || "";
const button = (attribute, label, extra = "") =>
  `<button type="button" ${attribute} ${extra}>${label}</button>`;
export function homePresentation(state = {}) {
  // What somebody has just asked for, for as long as it takes.
  if (state.stopping)
    return {
      title: "Stopping",
      sentence: `Listening is being stopped. ${stopTakes(state.indexRunning)}`,
      action: "Stopping…",
      target: "wait",
    };
  if (state.updating)
    return {
      title: "Updating",
      sentence: "Installing the update. Runner closes when it is ready.",
      action: "Updating…",
      target: "wait",
    };
  if (state.stopFailed)
    return {
      title: "Needs attention",
      sentence: "Listening did not stop yet. Try again in a moment.",
      action: "Open Settings",
      target: "connection",
    };
  if (state.running || state.privateRunning)
    return {
      title: "Running",
      sentence: "This machine is working on your benchmark.",
      action: "View current run",
      target: "run",
    };
  if (state.indexRunning)
    return {
      title: "Running",
      sentence: "This machine is working on a capability index run.",
      action: "View current run",
      target: "index",
    };
  // Runner takes nothing until a person has looked, so this machine is not ready.
  if (state.indexHold)
    return {
      title: "Needs attention",
      sentence: "This machine takes no job from your Hub until you have checked that a program which a model wrote is no longer running.",
      action: "See what to check",
      target: "index",
    };
  // Settings shows how far it is. Here it must not look as if nothing had been pressed.
  if (state.connecting)
    return state.connecting === "approval"
      ? {
          title: "Connecting",
          sentence: "Approve this machine in your browser. Runner is waiting for it.",
          action: "Show the code",
          target: "connecting",
        }
      : {
          title: "Connecting",
          sentence: "Connecting this machine to InferGrade.",
          action: "Connecting…",
          target: "wait",
        };
  if (state.authFailure)
    return {
      title: "Needs attention",
      sentence: "This machine’s connection to InferGrade has ended. Reconnect it to take benchmarks.",
      action: "Reconnect in browser",
      target: "connect",
    };
  // What is under way comes before what was wrong when it began.
  // Setting up comes by itself after connecting, and nothing here can speed it up.
  if (state.paired && !state.runtimeAvailable && state.runtimeInstalling)
    return {
      title: "Setting up",
      sentence: "Downloading llama.cpp, which runs the models. This happens once and can take a few minutes.",
      action: "Setting up…",
      target: "wait",
    };
  if (state.starting && state.paired)
    return {
      title: "Starting",
      sentence: "Starting to listen for benchmarks from Hub.",
      action: "Starting…",
      target: "wait",
    };
  if (state.checking && state.paired)
    return {
      title: "Checking",
      sentence: "Checking this machine and its connection to InferGrade.",
      action: "Checking…",
      target: "wait",
    };
  if (state.lowDisk)
    return {
      title: "Needs attention",
      sentence:
        "The last benchmark could not write to this disk. Free some space before the next one.",
      action: "Manage model storage",
      target: "models",
    };
  if (state.needsHf)
    return {
      title: "Needs attention",
      sentence: "Hugging Face refused this model’s download. It may need a token with access to it.",
      action: "Add Hugging Face token",
      target: "token",
    };
  // Without any answer this machine cannot tell which side is down. An answer that says so can.
  if (state.offline && state.paired)
    return {
      title: "Needs attention",
      sentence: state.listening
        ? "Cannot reach InferGrade. Runner keeps trying, and goes on by itself when it can."
        : state.offline === "unanswered"
          ? "InferGrade is having trouble, and nothing is wrong on this machine. Try again in a few minutes."
          : "Could not reach InferGrade. Check your internet connection, then try again.",
      action: "Check connection",
      target: "ready",
    };
  if (state.paired && !state.runtimeAvailable && state.engineFailure)
    return {
      title: "Needs attention",
      sentence: escapeHtml(state.engineFailure),
      action: "Try again",
      target: "ready",
    };
  if (state.admissionError && state.paired)
    return {
      title: "Needs attention",
      sentence: "Could not confirm whether new benchmarks are paused.",
      action: "Check pause setting",
      target: "pause-retry",
    };
  if (state.replaced)
    return {
      title: "Needs attention",
      sentence: "Runner still listens with an earlier connection. A different one has been saved since.",
      action: "Open Settings",
      target: "connection",
    };
  // Before connecting, pausing is a choice about later. Connecting is still the next step.
  if (state.paused && state.paired)
    return {
      title: "Paused",
      sentence: "Current work can finish; new benchmarks will wait.",
      action: "Resume new benchmarks",
      target: "resume",
    };
  // This machine goes on taking work after a failed run, so it is the run that needs a look.
  // Without a connection, connecting is the next step, whatever failed before.
  if (state.runStopped && !isUnpaired(state))
    return {
      title: "Needs attention",
      sentence: state.runStopped === "unconfirmed"
        ? "InferGrade may not have the result of the last benchmark. What to do is below."
        : "The last benchmark did not finish. The reason is below.",
      action: state.runStopped === "unconfirmed" ? "See what to do" : "See why",
      target: "run",
    };
  if ((state.failed && !isUnpaired(state) && (state.paired || state.hasRun)) || state.privateFailed)
    return {
      title: "Needs attention",
      sentence: "This machine needs help before continuing.",
      action: state.hasRun || state.privateFailed ? "Review current run" : "Review settings",
      target: state.hasRun || state.privateFailed ? "run" : "settings",
    };
  // Not being able to look is not the same as not being connected.
  if (!state.paired && state.pairingRead === "failed")
    return {
      title: "Needs attention",
      sentence: state.pairingRetrying
        ? "Checking the saved connection…"
        : "Could not read this machine’s saved connection. Allow access to this computer’s credential store, then try again.",
      action: "Try again",
      target: "pairing-retry",
    };
  // Part of a saved connection is no connection, but it is not a new machine either.
  if (!state.paired && state.connectedBefore)
    return {
      title: "Needs attention",
      sentence: "Runner cannot use this machine’s saved connection. Reconnect it to take benchmarks.",
      action: "Reconnect in browser",
      target: "connect",
    };
  if (!state.paired)
    return {
      title: "Connect this machine",
      sentence: state.paused
        ? "Run benchmarks from Hub on this computer. New jobs stay paused until you resume them."
        : "Run benchmarks from Hub on this computer.",
      action: "Connect in browser",
      target: "connect",
    };
  if (!state.runtimeAvailable && state.runtimeRead)
    return {
      title: "Needs attention",
      sentence: "Set up the local runtime to run benchmarks on this machine.",
      action: "Make ready",
      target: "ready",
    };
  if (state.listenerEnded)
    return {
      title: "Needs attention",
      sentence: state.listenerEnded === "start"
        ? "Listening could not start. The reason is in Activity, under Live Runner logs."
        : "Listening stopped by itself. The reason is in Activity, under Live Runner logs.",
      action: state.listenerEnded === "start" ? "Try again" : "Start listening",
      target: "listen",
    };
  // A run is already on screen. Sending the reader to Hub to choose one would be wrong, and so would
  // calling it queued before Hub has said so.
  if (state.savedRun === "hub")
    return {
      title: "Ready",
      sentence: "The run shown here needs a decision in Hub before this machine can start it.",
      action: "View current run",
      target: "run",
    };
  // Starting to listen checks everything else by itself.
  if (!state.verified && !state.listening)
    return {
      title: "Not listening",
      sentence: "Start listening to take benchmarks from Hub.",
      action: "Start listening",
      target: "listen",
    };
  if (!state.verified)
    return {
      title: "Needs attention",
      sentence: "Check the connection before receiving your next benchmark.",
      action: "Check connection",
      target: "ready",
    };
  if (state.savedRun === "unconfirmed" && state.listening)
    return {
      title: "Ready",
      sentence: "A run from Hub is saved here. It is not confirmed as queued for this machine.",
      action: "View current run",
      target: "run",
    };
  if (state.savedRun === "queued")
    return {
      title: "Ready",
      sentence: state.listening
        ? "A benchmark is queued for this machine. It starts when this machine claims it."
        : "A benchmark is queued for this machine. Start listening to run it.",
      action: state.listening ? "View queued run" : "Start listening",
      target: state.listening ? "run" : "listen",
    };
  return {
    title: "Ready",
    sentence: state.listening
      ? "Choose a benchmark in Hub; this machine will take it from here."
      : "This machine is connected; start listening when you’re ready.",
    action: state.listening ? "Choose a benchmark in Hub" : "Start listening",
    target: state.listening ? "hub" : "listen",
  };
}
// Files Runner downloaded and files other apps keep are both here, so each says where it is from.
export function homeModels({ downloadedModels, localModels, downloadsUnread, localUnread } = {}) {
  const models = [...(downloadedModels || []), ...(localModels || [])];
  const more = models.length - 3;
  const unread = downloadsUnread || localUnread;
  return `${models.slice(0, 3)
    .map((model) => `<p class="home-model"><span>${escapeHtml(model.name)}</span> <span class="meta">${escapeHtml(model.source)}</span></p>`)
    .join("")}${more > 0 ? `<p class="meta">and ${more} more</p>` : ""}${
    unread ? '<p class="meta">Some model files could not be read. Open the library to try again.</p>'
      : models.length ? "" : `<p class="meta">${downloadedModels && localModels ? "No model files found." : "Checking for model files…"}</p>`}`;
}
// Known not to be connected, as opposed to not having looked yet or not being able to.
export const isUnpaired = (state = {}) => state.paired === false && state.pairingRead === "known";
// A machine that was connected before needs to reconnect, not an introduction.
export const showsSteps = (state = {}) => isUnpaired(state) && !state.authFailure && !state.connectedBefore;
export function renderHome(state = {}) {
  const hero = homePresentation(state);
  return `<header class="hero"><div class="mark" data-ready-mark data-state="${hero.title.toLowerCase().replaceAll(" ", "-")}" aria-hidden="true">${statusIcon(hero)}</div><div><p class="eyebrow">This machine</p><h1 tabindex="-1" data-primary-state-title>${hero.title}</h1><p class="sub" data-primary-state-message role="status">${hero.sentence}</p><div class="actions">${button("data-home-primary", hero.action, 'class="primary" data-action="' + hero.target + '"' + (hero.target === "wait" ? ' aria-disabled="true"' : ""))}${button("data-open-check", "Check a model offline", 'class="ghost"')}</div><div data-home-runtime-update ${state.runtimeUpdate ? "" : "hidden"}><p class="hint" role="status">${escapeHtml(state.runtimeUpdate)}</p>${button("data-install-runtime-update", "Update llama.cpp", state.running || state.privateRunning || state.runtimeInstalling ? 'class="ghost" disabled' : 'class="ghost"')}</div></div></header>
 <div data-slot="index-card">${slot(state, "index-card")}</div><section class="assignment-panel card" data-assignment-panel data-state="${escapeHtml(state.assignment?.state || "idle")}" aria-label="Current run" ${!state.assignment || state.assignment.state === "idle" ? "hidden" : ""}>
 <p class="eyebrow" data-assignment-kicker>Current run</p><h2 tabindex="-1" data-assignment-title>${escapeHtml(state.assignment?.title || "No current run")}</h2><p class="sub" data-assignment-description>${escapeHtml(state.assignment?.description)}</p>
 <div data-assignment-progress-wrap ${state.assignment ? "" : "hidden"}><div class="progress-meta"><span data-assignment-phase role="status">${escapeHtml(state.assignment?.phase)}</span><span data-assignment-time>${escapeHtml(state.assignment?.time)}</span></div><div class="progress-bar" aria-hidden="true"><span data-assignment-progress-bar style="width:${Math.max(0, Math.min(100, Number(state.assignment?.progress) || 0))}%"></span></div><ol class="assignment-stages" aria-label="Benchmark stages">${[
   ["download", "Download"],
   ["verify", "Check"],
   ["load", "Load"],
   ["benchmark", "Benchmark"],
   ["publish", "Upload"],
   ["complete", "Complete"],
 ]
   .map(
     ([id, label]) =>
       `<li data-assignment-stage="${id}" data-state="${stageState(id, state.assignment)}"><span></span><small>${label}</small></li>`,
   )
   .join("")}</ol><p class="hint" data-assignment-check hidden></p></div>
 <p class="destination">Results go to your paired Hub; local checks stay on this machine.</p><div class="actions">${button("data-assignment-start-listening", "Start listening", "hidden")}${button("data-assignment-install-runtime", "Install runtime and retry", "hidden")}${button("data-assignment-dismiss", "Dismiss", "hidden")}${button('data-open-hub data-hub-target="assignment"', "View in Hub")}${button("data-view-logs", "View logs", 'class="ghost"')}${button("data-retry-first-run-upload", "Retry upload", "hidden")}${button("data-copy-artifact-path", "Copy artifact path", "hidden")}${button("data-first-run-again", "Check again", "hidden")}${button("data-first-run-another-model", "Choose another model", "hidden")}</div></section>
 <div data-slot="private-running">${slot(state, "private-running")}</div><section class="card" data-home-recent><div data-home-steps ${showsSteps(state) ? "" : "hidden"}><h2>How benchmarks work</h2><ol class="steps"><li>Approve this machine in your browser.</li><li>Choose a model and a task in Hub.</li><li>Runner downloads the model if needed, runs it here and sends the result to Hub.</li></ol></div><div data-home-results ${showsSteps(state) ? "hidden" : ""}><h2>Recent results</h2><div data-slot="home-results"><p class="meta">Your accepted results appear here after a benchmark.</p></div></div></section>
 <div class="duo"><section class="card"><h2>This machine</h2><strong data-machine-hardware>${escapeHtml(state.hardware || "Checking hardware…")}</strong><p class="meta" data-machine-fit>Model fit is checked before each benchmark.</p></section><section class="card"><h2>Models on this machine</h2><div data-home-models>${homeModels(state)}</div>${button("data-go-models", "View model library", 'class="ghost"')}</section></div>`;
}
// Clear removes InferGrade's own downloads that are not kept. Offer it only when a
// successful read shows one, and never call the cache clean from an empty list.
export function canClearDownloads({ library, cacheError } = {}) {
  return !cacheError && Boolean(library?.downloads?.some(
    (file) => file.managed === true && file.keep === false && file.artifact_id,
  ));
}
export function renderModels(state = {}) {
  return `<h1 tabindex="-1">Models</h1><p class="sub">Your local model library.</p><div class="library card"><h2>Model library</h2><div data-library>${renderLibrary(state.library || {})}</div><div data-slot="discovery"></div><p class="meta" data-model-cache-status role="status">${escapeHtml(state.cacheStatus ?? "Checking downloads…")}</p><div class="actions">${button("data-refresh-model-cache", "Reload list", state.cacheError ? "" : "hidden")}${button("data-clear-model-cache", "Clear unkept downloads", canClearDownloads(state) ? 'class="ghost"' : 'class="ghost" hidden')}</div></div><div data-slot="storage">${slot(state, "storage")}</div>
 <details class="card check-panel" data-check-panel><summary>Check a model offline</summary><p class="meta">Local reports stay on this machine; endpoint checks follow the Hub handoff.</p><div class="seg" role="group" aria-label="Use case">${[
   ["general_assistant", "Assistant"],
   ["agentic_coding", "Coding"],
   ["reasoning", "Reasoning"],
 ]
   .map(([id, label]) =>
     button(
       'data-check-use-case="' + id + '"',
       label,
       'aria-pressed="' + (id === "general_assistant") + '"',
     ),
   )
   .join("")}</div>
 <div data-slot="private-benchmark">${slot(state, "private-benchmark")}</div><section><h2>Quick engine check</h2><div class="actions">${button("data-setup-runtime", "Make runtime ready")}${button("data-download-starter-gguf", "Download starter · 638 MB")}</div><p data-setup-runtime-status role="status"></p><label>Local GGUF file<input name="firstRunModelPath" autocomplete="off" placeholder="Paste a .gguf path"></label><p data-model-path-status role="status"></p>${button("data-first-run-start", "Run local check", "disabled")}<p data-first-run-status role="status"></p></section>${renderEndpoint()}</details>`;
}
function renderEndpoint() {
  return `<section data-observed-runtime-panel><h2>Check a local model endpoint</h2><label>Local API URL<input name="observedRuntimeEndpoint" type="url" placeholder="http://127.0.0.1:8000/v1"></label><p class="meta">The address and full responses stay on this machine.</p>${button("data-observed-runtime-start", "Run endpoint check", "disabled")}${button('data-observed-runtime-open-hub data-open-hub data-hub-target="build"', "View in Hub", "hidden")}<p data-observed-runtime-status role="status">Choose an endpoint check in Hub to begin.</p></section>`;
}
export function renderActivity(state = {}) {
  return `<h1 tabindex="-1">Activity</h1><p class="sub">Queue and results for this machine.</p><div data-slot="activity">${slot(state, "activity")}</div><div data-slot="private-history">${slot(state, "private-history")}</div><details class="card log-disclosure"><summary>Live Runner logs</summary><pre data-log-output tabindex="0" role="region" aria-label="Live Runner logs">Waiting for Runner output…</pre><div class="actions">${button("data-clear-logs", "Clear logs")}${button("data-copy-logs", "Copy logs")}</div><p class="meta" data-copy-status role="status"></p></details>`;
}
export function renderSettings(state = {}) {
  return `<h1 tabindex="-1">Settings</h1><p class="sub">Changes save automatically.</p>
 <section class="settings-group"><h2>General</h2><div class="settings-list"><div data-slot="startup">${slot(state, "startup")}</div><div data-slot="background">${slot(state, "background")}</div><div data-slot="notifications">${slot(state, "notifications")}</div><div class="setting-row"><strong>Theme</strong><div class="seg" role="group" aria-label="Color theme">${["system", "light", "dark"].map((id) => button('data-theme-choice="' + id + '"', id[0].toUpperCase() + id.slice(1), 'aria-pressed="' + (id === "system") + '"')).join("")}</div></div></div></section>
 <section class="settings-group"><h2>This machine</h2><div class="settings-list"><div data-slot="machine">${slot(state, "machine")}</div><div data-slot="gpu">${slot(state, "gpu")}</div><div data-slot="index-jobs">${slot(state, "index-jobs")}</div></div></section>
 <section class="settings-group"><h2>Account</h2><div class="settings-list"><form data-runner-form><div class="setting-row"><div><strong data-pair-state role="status">Connect this machine</strong><p class="meta" data-token-state></p></div><div class="actions">${button("data-browser-pair-runner", "Connect in browser")}${button("data-start-runner", "Start listening")}${button("data-stop-runner", "Stop listening", "disabled")}${button("data-reset-pairing", "Disconnect")}</div></div><div class="actions" data-connected-next hidden>${button('data-open-hub data-hub-target="build"', "Choose a benchmark in Hub")}</div><div data-device-pairing hidden><strong data-device-user-code></strong><p data-device-expiry></p><div class="actions">${button("data-device-open-browser", "Open connection page")}${button("data-device-cancel", "Stop waiting")}</div></div><details class="pair-code"><summary>Use a pasted code</summary><label>Hub URL<input name="apiUrl" type="url" value="https://api.infergrade.com"></label><label>Pairing code<input name="pairCode" autocomplete="off"></label><label>Machine name<input name="runnerLabel" autocomplete="off"></label><div class="actions">${button("data-pair-runner", "Connect with code")}${button('data-open-hub data-hub-target="setup"', "Get a code in Hub")}</div></details></form></div></section>
 <section class="settings-group"><h2>Hugging Face</h2><div class="settings-list" data-slot="hf">${slot(state, "hf")}</div></section>
 <details class="settings-group advanced" data-support-details><summary>Advanced</summary><div class="settings-list"><section data-runtime-tools><h2>Runtime</h2><p data-runtime-llama-status role="status"></p><div class="actions">${button("data-readiness-check", "Make ready")}${button("data-runtime-install-managed", "Make runtime ready")}${button("data-runtime-plan", "Inspect plan")}${button("data-runtime-remove-selected", "Remove runtime")}${button("data-runner-self-test", "Run self-test")}</div><label>Managed build<select name="runtimeId"><option value="">Runner-pinned default</option></select></label>${button("data-runtime-reinstall-managed", "Use selected build")}<label>Reviewed build<select name="runtimeCatalogTarget" disabled><option value="">Load catalog first</option></select></label><p data-runtime-catalog-status role="status"></p>${button("data-runtime-catalog-install", "Install selected build", "disabled")}${button("data-runtime-catalog-refresh", "Retry catalog", "hidden")}<label>Custom llama-cli<input name="firstRunRuntimePath" placeholder="/path/to/llama-cli"></label>${button("data-runtime-browse-existing", "Choose file")}${button("data-runtime-select-existing", "Use this binary")}</section>
 <div class="setting-row"><strong>Local endpoint</strong>${button("data-settings-endpoint", "Check local endpoint")}</div><div class="setting-row"><strong>Logs & support</strong><div class="actions">${button("data-settings-logs", "Open logs")}${button("data-copy-support-summary", "Copy support summary")}</div></div><div class="setting-row"><div><strong>Updates <span data-app-version></span></strong><p data-update-channel>Update status unknown</p><p data-update-status role="status"></p></div>${button("data-check-update", "Check for updates")}</div><div data-update-actions hidden><strong data-update-available></strong><p data-update-detail></p>${button("data-install-update", "Install update")}${button("data-relaunch-update", "Relaunch", "hidden")}</div>
 <details><summary>Checks & connection details</summary><p data-native-suite-status></p><p data-runtime-runner-version></p><p data-runner-cli-version></p><p data-hub-connection-status></p><p data-pairing-readiness-status></p><p data-container-runtime-status></p><p data-model-preflight-status></p><p data-last-check-label></p>${button("data-repair-pairing", "Reconnect")}</details></div></details>`;
}

export function renderLibrary({ found: foundFiles, downloads: downloadedFiles, page = 0, changing = false } = {}) {
  const found = foundFiles || [], downloads = downloadedFiles || [];
  const rows = [
    ...found.map((file) => ({ ...file, origin: "external" })),
    ...downloads.map((file) => ({ ...file, origin: "download" })),
  ];
  const bytes = (value) =>
    Number.isFinite(value)
      ? formatBytes(value)
      : "Size unavailable";
  const pages = Math.max(1, Math.ceil(rows.length / 5));
  page = Math.min(page, pages - 1);
  return rows.length
    ? `<div class="model-list">${rows
        .slice(page * 5, page * 5 + 5)
        .map(
          (file) =>
            `<div class="model-row" data-model-id="${eModel(file.artifact_id || file.path || file.name)}"><div class="grow"><strong title="${eModel(file.name)}">${eModel(modelDisplayName(file.name))}</strong><p class="meta">${eModel(file.quantization || file.quant || "Quant unverified")} · ${bytes(file.size_bytes)} · ${eModel(modelSource(file))}${file.origin === "download" || file.last_used_at != null ? " · " + libraryLastUsed(file.last_used_at) : ""}</p></div>${file.origin === "download" && file.managed ? `<label>Keep <input type="checkbox" data-library-keep="${eModel(file.artifact_id)}" aria-label="Keep ${eModel(file.name)}" ${file.keep ? "checked" : ""} ${changing ? "disabled" : ""}></label><button type="button" data-library-delete="${eModel(file.artifact_id)}" ${file.keep || changing ? "disabled" : ""}>Delete</button>` : `<button type="button" data-library-check="${eModel(file.path)}" ${file.format === "safetensors" ? "disabled" : ""}>Check</button><span class="meta" title="Runner preserves files owned by other apps.">External file</span>`}<details><summary aria-label="Details for ${eModel(file.name)}">Details</summary><p>${eModel(file.name)}</p><p>${eModel(file.path || file.name)}</p><p class="meta">${eModel(file.reason || "File names do not verify publisher, quantization or memory fit.")}</p>${file.format === "safetensors" ? '<p class="meta">Use infergrade models convert with a compatible llama.cpp converter to create a GGUF; source files stay unchanged.</p>' : ""}</details></div>`,
        )
        .join(
          "",
        )}</div>${pages > 1 ? `<div class="actions"><button type="button" data-library-page="${page - 1}" ${page === 0 ? "disabled" : ""}>Previous</button><span>Page ${page + 1} of ${pages}</span><button type="button" data-library-page="${page + 1}" ${page + 1 === pages ? "disabled" : ""}>Next</button></div>` : ""}`
    : foundFiles && downloadedFiles
      ? '<p class="meta">No models found. A benchmark downloads the model it needs. You can also add a folder you already use.</p>'
      : "";
}
// This is filename formatting only, never verified model identity or quantization.
export function modelDisplayName(name) {
  const raw = String(name ?? "");
  if (!/\.gguf$/i.test(raw)) return raw;
  return raw.replace(/\.gguf$/i, "").replace(/[-_](Q\d[\w]*|IQ\d[\w]*|F16|F32|BF16)$/i, " · $1")
    .replaceAll("-", " ");
}
const eModel = escapeHtml;
export const modelSource = (file) => file.origin === "download" ? "InferGrade" : file.source || "Local folder";

function stageState(id, assignment) {
  if (!assignment) return "pending";
  const order = [
    "download",
    "verify",
    "load",
    "benchmark",
    "publish",
    "complete",
  ];
  const current = assignmentProgressStage(assignment);
  const index = order.indexOf(current);
  return assignment.phase === "Complete" || order.indexOf(id) < index
    ? "complete"
    : order.indexOf(id) === index
      ? "current"
      : "pending";
}

function statusIcon(hero) {
  const paths =
    ["Running", "Connecting", "Setting up", "Starting", "Checking"].includes(hero.title)
      ? '<path d="M20 12a8 8 0 1 1-8-8"/>'
      : hero.title === "Ready"
        ? '<path d="m5 12 4 4L19 6"/>'
        : hero.title === "Needs attention"
          ? '<path d="M12 4 3 20h18L12 4Z"/><path d="M12 9v5m0 3h.01"/>'
          : hero.title === "Paused"
            ? '<path d="M8 5v14m8-14v14"/>'
            : '<path d="M8 3v5m8-5v5M6 8h12v3a6 6 0 0 1-12 0V8Zm6 9v4"/>';
  return `<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${paths}</svg>`;
}

function libraryLastUsed(value) {
  // Managed cache timestamps are Unix seconds; ISO strings also occur in UI fixtures.
  const date = new Date(typeof value === "number" ? value * 1000 : value);
  return value != null && Number.isFinite(date.getTime())
    ? "Last used " + escapeHtml(date.toLocaleDateString())
    : "Last used unavailable";
}
