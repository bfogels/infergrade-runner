import { escapeHtml as e } from "./desktopViews.js";
const toggle = (label, checked, disabled) =>
  `<label class="switch"><input type="checkbox" aria-label="${label}" ${checked ? "checked" : ""} ${disabled ? "disabled" : ""}></label>`;
const retry = (error, pending) =>
  `<button type="button" data-retry ${error ? "" : "hidden"} ${pending ? "disabled" : ""}>Retry</button>`;
const errorText = (error) =>
  `<p role="status" ${error ? "" : "hidden"}>${e(error)}</p>`;
export function renderStartup({ state, pending, error } = {}) {
  return `<h2>Open at login</h2>${toggle("Open Runner at login", state?.enabled, pending || !!error || !state?.available)}${errorText(error || state?.warning)}${retry(error, pending)}`;
}
export function renderNotifications({
  state,
  pending,
  error,
  noticeError,
} = {}) {
  return `<h2>Finish notifications</h2>${toggle("Notify when a benchmark finishes", state?.enabled, pending || !!error || !state?.available)}${errorText(error || noticeError || state?.warning)}${retry(error, pending)}<button type="button" data-off ${error ? "" : "hidden"} ${pending ? "disabled" : ""}>Turn off</button>`;
}
export function renderMachine({ key, name, busy, error, held } = {}) {
  return `<h2>Machine name</h2><form><input type="text" aria-label="Machine name" placeholder="${!key ? "Connect this machine to name it" : "Loading machine name…"}" maxlength="120" autocomplete="off" value="${e(name)}" ${!key || busy || !name || held ? "disabled" : ""}><button type="submit" hidden>Save name</button>${retry(error, busy)}${errorText(error)}</form>`;
}
export function renderGpu({ saved, pending, error } = {}) {
  const disabled = pending || !saved?.available || !!error,
    selected =
      saved?.devices.filter((d) => d.selected).map((d) => d.uuid) || [];
  return `<h2>GPUs</h2><div class="seg" role="group" aria-label="GPUs"><button type="button" data-gpu-default aria-pressed="${!selected.length}" ${pending ? "disabled" : ""}>Default</button>${(saved?.devices || []).map((d) => `<button type="button" data-gpu-uuid="${e(d.uuid)}" title="${e(d.model)} · ${e(d.vram_gb)} GB" aria-pressed="${selected.length === 1 && selected[0] === d.uuid}" ${disabled ? "disabled" : ""}>GPU ${e(d.index)}</button>`).join("")}${saved?.devices.length === 2 ? `<button type="button" data-gpu-both aria-pressed="${selected.length === 2}" ${disabled ? "disabled" : ""}>Both</button>` : ""}</div>${(saved?.devices.length || 0) > 2 ? `<form>${saved.devices.map((d) => `<label><input type="checkbox" name="gpu" value="${e(d.uuid)}" ${d.selected ? "checked" : ""} ${disabled ? "disabled" : ""}>GPU ${e(d.index)} · ${e(d.model)}</label>`).join("")}<button type="submit" ${disabled ? "disabled" : ""}>Save selected GPUs</button></form>` : ""}<p class="meta" ${error ? "hidden" : ""}>${saved?.available ? "Applies to your next benchmark; both splits a model across the two GPUs." : "GPU choice is available on machines with NVIDIA GPUs."}</p>${errorText(error)}${retry(error, pending)}`;
}
export function renderAdmission({ paused, pending, error } = {}) {
  return `<label class="pause-label">Pause new jobs <span class="switch">${toggle(
    "Pause new benchmarks",
    paused === true,
    pending || paused === null || !!error,
  )
    .replace('<label class="switch">', "")
    .replace("<input", '<input aria-describedby="pause-help"')
    .replace(
      "</label>",
      "",
    )}</span></label>${errorText(error)}${retry(error, pending)}`;
}
export function renderBackground({ state, pending, error } = {}) {
  return `<h2 tabindex="-1">Keep running in background</h2>${toggle("Keep running in background", state?.keep_running, pending || !state?.tray_available)}${errorText(error || state?.warning || (!pending && state?.tray_available === false ? "The system tray is unavailable; keep this window open." : ""))}${retry(error, pending)}`;
}
export function renderStorage({ saved, pending, error } = {}) {
  const format = (bytes) =>
    `${((bytes || 0) / 1024 ** 3).toLocaleString(undefined, { maximumFractionDigits: 1 })} GiB`;
  return `<h2>Storage</h2><div class="storage-summary"><strong>${saved ? format(saved.managed_bytes) + " in InferGrade downloads" : "Checking downloads…"}</strong><span>${saved ? format(saved.disk_free_bytes) + " free on disk" : ""}</span></div><meter min="0" max="1" value="${saved?.limit_bytes ? Math.min(1, saved.managed_bytes / saved.limit_bytes) : 0}" aria-label="Downloads as a proportion of the saved limit" ${saved && saved.limit_bytes ? "" : "hidden"}></meter><div class="actions"><label>Download cap <select aria-label="Download size limit" ${pending || !saved || error ? "disabled" : ""}><option value="unknown" ${saved ? "hidden" : ""}>Unavailable</option>${[25, 50, 100, 200].map((limit) => `<option value="${limit}" ${saved?.limit_gb === limit ? "selected" : ""}>${limit} GiB</option>`).join("")}<option value="none" ${saved?.limit_gb === null ? "selected" : ""}>No limit</option></select></label>${retry(error, pending)}</div><p class="meta" title="Lowering the cap asks before removing the oldest unkept InferGrade downloads; external files are preserved.">${saved ? format(saved.kept_bytes) + " kept · " + format(saved.reserved_bytes) + " reserved" : "Checking saved storage…"}</p>${errorText(error)}`;
}

const INDEX_WORDS = {
  not_listening: "Runner is not listening. Choose Start listening to take them.",
  next_start: "Runner takes them from the next time that you choose Start listening.",
  waiting: "Listening for a capability index run from your Hub.",
  stopping: "Stopping. The run goes back to the queue first.",
  clearing: "Ending the hold…",
  drive_missing: "The drive with your models is not connected, so no capability index runs are taken. Ordinary benchmarks go on.",
  folder_missing: "The folder for models is not there any more, so no capability index runs are taken. Put it back, or choose another one.",
  folder_away: "The folder for models was not there. Runner looks again every minute.",
  not_paired: "Connect this machine in your browser first. A token that was typed in has no capability index runs.",
  not_given: "Your Hub does not give capability index runs to this account. Ordinary benchmarks go on, and Runner asks again every half hour.",
  no_python: "The benchmark tools need Python 3.11 to 3.13, and Runner found none that it can use. Install one, then stop and start listening.",
  no_build: "Runner has no pinned llama.cpp server for this computer, so it takes no capability index runs.",
  not_taken: "Runner takes no capability index runs now. The reason is in Activity, under Live Runner logs.",
};
// These wait for a person, so Home shows them too.
const INDEX_NEEDS_A_PERSON = ["hold", "clearing", "drive_missing", "folder_missing", "folder_away", "no_python", "not_taken"];
// A drive has a name of its own only below these.
const driveName = ({ path, drive } = {}) => /^\/(Volumes|media|mnt|run\/media)\//.test(path || "") ? drive : "";
const holdWords = (pids) => `On hold. A program that a model wrote may still be running on this machine${pids.length ? ` (process ${pids.join(", ")})` : ""}. Until you have checked, Runner starts no benchmark of any kind, because it would share the machine with that program.`;
function indexRun({ job, line }) {
  const what = [job.model, job.tier && `${job.tier} tier`, job.batch && `batch ${job.batch}`].filter(Boolean).join(" · ");
  const part = job.benchmark && `${job.benchmark.name || "Benchmark"}, ${job.benchmark.number} of ${job.benchmark.of}`;
  const count = job.answered && `${job.answered.count} of ${job.answered.of} questions answered`;
  return [`Running${what ? `: ${what}` : " a capability index run"}`, [part, count].filter(Boolean).join(" · "), line].filter(Boolean);
}
export function indexLines(state) {
  if (state.state === "hold") return [holdWords(state.hold.pids)];
  const later = state.next_start && state.state !== "next_start" ? "Your change counts from the next time that you choose Start listening." : "";
  if (state.state === "running" && state.job) return [...indexRun(state), later].filter(Boolean);
  if (state.state === "off") return [later].filter(Boolean);
  const words = state.state === "drive_missing" && driveName(state.folder)
    ? `The drive ${driveName(state.folder)} is not connected, so no capability index runs are taken. Ordinary benchmarks go on.` : INDEX_WORDS[state.state];
  const back = state.state === "drive_missing" || state.state === "folder_missing" ? state.taken ? "Runner looks again every minute." : "When it is back, stop and start listening." : "";
  return [words, back, state.state === "waiting" && state.last, later].filter(Boolean);
}
const clearHold = (state, off) => `<button type="button" data-index-clear ${state?.state === "hold" ? "" : "hidden"} ${off ? "disabled" : ""}>I checked. End the hold…</button>`;
export function renderIndexJobs({ state, pending, error } = {}) {
  const title = "Take capability index runs", folder = state?.folder, off = pending || !state;
  if (state && !state.supported) return `<h2>${title}</h2><p class="meta">This needs a Mac with Apple silicon or Linux on x86-64.</p>`;
  const room = !folder ? "One model often takes 2 to 25 GB."
    : folder.missing === "drive" ? `${driveName(folder) ? `The drive ${driveName(folder)}` : "Its drive"} is not connected.`
    : folder.missing ? "This folder is not there."
    : `${Number.isFinite(folder.free_bytes) ? `${(folder.free_bytes / 1024 ** 3).toLocaleString(undefined, { maximumFractionDigits: 0 })} GiB free` : "Free space unknown"}. One model often takes 2 to 25 GB.`;
  return `<h2>${title}</h2>${toggle(title, state?.on, off)}`
    + `<ul class="meta index-facts"><li>Experimental. Runner takes them from your Hub beside ordinary benchmarks, one at a time.</li>`
    + `<li>Results are sent to your Hub. Once its public index is open, anyone can see them; until then only your account can.</li>`
    + `<li>Runner downloads each model into the folder below and does not delete it. The benchmark tools take about 1.2 GB more, in Runner’s own cache.</li>`
    + `<li>Programs that a model writes are run here to test them, only in Runner’s sandbox.</li></ul>`
    + `<div class="index-folder"><div><strong>${folder ? e(folder.path) : "No folder for models chosen"}</strong><p class="meta">${e(room)}</p></div><button type="button" data-index-folder ${off ? "disabled" : ""}>${folder ? "Change folder" : "Choose folder"}</button></div>`
    + `<div class="index-now" data-state="${e(state?.state || "")}" role="status">${(state ? indexLines(state) : []).map((line) => `<p>${e(line)}</p>`).join("")}</div>`
    + clearHold(state, off) + errorText(error);
}
// On Home: a run that is running, and what waits for a person. Most people never open Settings to look for it.
export function renderIndexCard(state) {
  if (!state || !(["hold", "clearing", "running", "stopping"].includes(state.state) || state.on && INDEX_NEEDS_A_PERSON.includes(state.state))) return "";
  return `<section class="card" data-state="${e(state.state)}"><h2>Capability index run</h2>${indexLines(state).map((line) => `<p class="sub">${e(line)}</p>`).join("")}<div class="actions"><button type="button" data-index-settings>Open Settings</button></div></section>`;
}
