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
  not_listening: "Runner takes them while it listens.",
  next_start: "Runner takes them from the next time that you choose Start listening.",
  asking: "Waiting for your Hub’s first answer about capability index runs.",
  waiting: "Listening for a capability index run from your Hub.",
  stopping: "Stopping. The run goes back to the queue first.",
  clearing: "Ending the hold…",
  drive_missing: "The drive with your models is not connected, so no capability index runs are taken. Ordinary benchmarks go on.",
  folder_missing: "The folder for models is not there any more, so no capability index runs are taken. Put it back, or choose another one.",
  folder_away: "The folder for models cannot be used. Runner looks again every minute, and ordinary benchmarks go on.",
  not_paired: "Connect this machine in your browser first. A token that was typed in has no capability index runs.",
  not_given: "Your Hub does not give capability index runs to this account. Ordinary benchmarks go on.",
  no_python: "The benchmark tools need Python 3.11 to 3.13, and Runner found none on this computer. Ordinary benchmarks go on.",
  no_build: "Runner has no llama.cpp server for this computer that the index can use. Ordinary benchmarks go on.",
  not_taken: "Runner takes no capability index runs now. The reason is in Activity, under Live Runner logs.",
};
export const INDEX_UNSUPPORTED = "This computer cannot run the capability index. That needs a Mac with Apple silicon or Linux on x86-64.";
export const INDEX_FACTS = [
  "Results are sent to your Hub. Once its public index is open, anyone can see them; until then only your account can.",
  "Runner downloads each model and keeps it. The models that it lists take 1 to 37 GB each, and the benchmark tools about 1.2 GB once.",
  "Programs that a model writes are run here to test them, in Runner’s sandbox and nowhere else.",
];
const indexFacts = () => `<ul class="meta index-facts">${INDEX_FACTS.map((fact) => `<li>${e(fact)}</li>`).join("")}</ul>`;
// These wait for a person, so Home shows them too.
const INDEX_NEEDS_A_PERSON = ["hold", "clearing", "drive_missing", "folder_missing", "folder_away"];
// A drive has a name of its own only below these.
const driveName = ({ path, drive } = {}) => /^\/(Volumes|media|mnt|run\/media)\//.test(path || "") ? drive : "";
const holdWords = ({ pids, name }) => `On hold. A program that a model wrote may still be running on this machine${pids.length ? ` (process ${pids.join(", ")})` : ""}. Until you have checked, this machine takes no job from your Hub, of either kind, because it would share the machine with that program.${name ? "" : " Runner could not write this down yet, so it cannot be ended here. It tries again: check that there is room on the disk."}`;
function indexRun({ job, line }) {
  const what = [job.model, job.tier && `${job.tier} tier`, job.batch && `batch ${job.batch}`].filter(Boolean).join(" · ");
  const part = job.benchmark && `${job.benchmark.name || "Benchmark"}, ${job.benchmark.number} of ${job.benchmark.of}`;
  const count = job.answered && `${job.answered.count} of ${job.answered.of} questions answered`;
  return [`Running${what ? `: ${what}` : " a capability index run"}`, [part, count].filter(Boolean).join(" · "), line].filter(Boolean);
}
export function indexLines(state) {
  if (state.state === "hold") return [holdWords(state.hold)];
  const later = state.next_start && state.state !== "next_start" ? "The new folder counts from the next time that you choose Start listening." : "";
  if (state.state === "running" && state.job) return [...indexRun(state), later].filter(Boolean);
  const words = state.state === "drive_missing" && driveName(state.folder)
    ? `The drive ${driveName(state.folder)} is not connected, so no capability index runs are taken. Ordinary benchmarks go on.` : INDEX_WORDS[state.state];
  const back = state.state === "drive_missing" || state.state === "folder_missing" ? state.taken ? "Runner looks again every minute." : "When it is back, stop and start listening." : "";
  return [words, back, ["waiting", "drive_missing", "folder_missing", "folder_away"].includes(state.state) && state.last, later].filter(Boolean);
}
const clearHold = (state, off) => `<button type="button" data-index-clear ${state?.state === "hold" && state.hold.name ? "" : "hidden"} ${off ? "disabled" : ""}>I checked. End the hold…</button>`;
export function renderIndexJobs({ state, pending, error } = {}) {
  const title = "Capability index runs", folder = state?.folder, off = pending || !state;
  if (state && !state.supported) return `<h2>${title}</h2><p class="meta index-one-line">${INDEX_UNSUPPORTED}</p>`;
  const room = !folder ? "Checking the folder…"
    : folder.missing === "drive" ? `${driveName(folder) ? `The drive ${driveName(folder)}` : "Its drive"} is not connected.`
    : folder.missing ? "This folder is not there."
    : Number.isFinite(folder.free_bytes) ? `${(folder.free_bytes / 1024 ** 3).toLocaleString(undefined, { maximumFractionDigits: 0 })} GiB free` : "Free space unknown";
  return `<h2>${title}</h2><div class="index-now" data-state="${e(state?.state || "")}" role="status">${(state ? indexLines(state) : []).map((line) => `<p>${e(line)}</p>`).join("")}</div>`
    + clearHold(state, off)
    + `<div class="index-folder"><div><span>Folder for models</span><p class="meta index-path">${folder ? e(folder.path) : ""}</p><p class="meta">${e(room)}</p></div><button type="button" data-index-folder ${off ? "disabled" : ""}>Change folder</button></div>`
    + `<details class="index-about"><summary>What these runs do here</summary>${indexFacts()}</details>`
    + errorText(error);
}
// On Home: once, what these runs do here; then a run that is running, and what waits for a person.
export function renderIndexCard({ state, told } = {}) {
  if (!state?.supported) return "";
  const shows = ["running", "stopping", ...INDEX_NEEDS_A_PERSON].includes(state.state), tells = !told && ["waiting", "running"].includes(state.state);
  if (!shows && !tells) return "";
  return `<section class="card" data-state="${e(state.state)}"><h2>${shows ? "Capability index run" : "This machine also takes capability index runs"}</h2>`
    + (shows ? indexLines(state).map((line) => `<p class="sub">${e(line)}</p>`).join("") : '<p class="sub">You queue them in your Hub, like any other benchmark. One runs at a time.</p>')
    + (tells ? indexFacts() : "")
    + `<div class="actions">${tells ? '<button type="button" data-index-told>Got it</button>' : ""}<button type="button" class="ghost" data-index-settings>Open Settings</button></div></section>`;
}
