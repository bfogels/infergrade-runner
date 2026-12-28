// Capability index runs that the paired Hub queues for this machine: the switch, the folder and what runs now.
// The native side decides everything. This page only asks for it, and shows its fixed words and numbers.
import { renderPageComponent, showDesktopPage } from "./desktopNavigation.js";
import { renderIndexNotice, renderIndexWorker } from "./settingViews.js";
import { askFirst } from "./askFirst.js";

const SCHEMA = "infergrade.desktop_index_worker.v1";
const LOOK_EVERY = 5000;
const UNCONFIRMED = "Could not confirm capability index runs. Try again.";
const STATES = new Set(["off", "waiting", "running", "stopping", "stopped", "hold", "clearing", "unsupported", "no_folder", "drive_missing",
  "folder_missing", "not_paired", "pairing_refused", "not_switched_on", "another_worker", "busy", "failed"]);

export function indexWorkerState(value) {
  const wrong = !value || value.schema_version !== SCHEMA || typeof value.on !== "boolean" || typeof value.supported !== "boolean" || !STATES.has(value.state)
    || (value.folder !== null && typeof value.folder?.path !== "string")
    || (value.state === "hold") !== (value.hold !== null) || (value.hold && !(Array.isArray(value.hold.pids) && value.hold.pids.every(Number.isSafeInteger)));
  if (wrong) throw new Error(UNCONFIRMED);
  return value;
}

export const HOLD_QUESTION = (pids) => ({
  title: "Is nothing of it running any more?",
  message: `A program that a model wrote may have been left running on this machine. ${pids.length
    ? `Open Activity Monitor or a terminal, and check that ${pids.length === 1 ? "process" : "processes"} ${pids.join(", ")} ${pids.length === 1 ? "has" : "have"} ended.`
    : "Open Activity Monitor or a terminal, and check that nothing of it is left."} Runner does not check this for you. Afterwards it takes runs again.`,
  yes: "I checked, take runs again",
});

const STOPS_RUN = "The run stops and goes back to your Hub's queue. What it has answered is kept, and it goes on there when this machine takes it again.";

export function createIndexWorkerController({ read, write, retry, clear, chooseFolder, ask, render }) {
  let state = null, pending = false, error = "";
  const show = () => render({ state, pending, error });
  // One thing at a time. A look that comes meanwhile is left out: the answer to a press is newer.
  const run = async (work, { quiet = false } = {}) => {
    if (pending) return;
    pending = !quiet;
    if (!quiet) { error = ""; show(); }
    const before = state;
    try {
      const answer = await work();
      // A press can have begun while a look was under way.
      if (answer !== undefined && (!quiet || (!pending && state === before))) state = indexWorkerState(answer);
      if (quiet && !pending) error = "";
    } catch (reason) {
      const words = typeof reason === "string" ? reason : reason?.message;
      if (!quiet || !pending) error = words && words.length <= 300 ? words : UNCONFIRMED;
    } finally {
      if (!quiet) pending = false;
      if (!quiet || !pending) show();
    }
  };
  const stopping = async (title, yes) => state?.state !== "running" || await ask({ title, message: STOPS_RUN, yes });
  return {
    current: () => state,
    look: () => run(read, { quiet: true }),
    setOn: (on) => run(async () => {
      if (!on) return await stopping("Stop taking capability index runs?", "Stop") ? write(false, null) : undefined;
      if (state?.folder) return write(true, null);
      const folder = await chooseFolder();
      return folder ? write(true, folder) : undefined;
    }),
    choose: () => run(async () => {
      const folder = await chooseFolder();
      if (!folder || folder === state?.folder?.path) return undefined;
      return await stopping("Use another folder now?", "Use it") ? write(state?.on === true, folder) : undefined;
    }),
    retry: () => run(retry),
    clearHold: () => run(async () => {
      const pids = state?.hold?.pids;
      return pids && await ask(HOLD_QUESTION(pids)) ? clear(pids) : undefined;
    }),
  };
}

export function initIndexWorker({ invoke }) {
  const panel = document.querySelector('[data-slot="index-worker"]'), notice = document.querySelector('[data-slot="index-notice"]');
  if (!panel) return null;
  panel.className = "setting-row desktop-index-worker";
  const call = async (command, args) => {
    const native = await invoke();
    if (!native) throw new Error("Open the desktop app to change this setting.");
    return native(command, args);
  };
  const controller = createIndexWorkerController({
    read: () => call("desktop_index_worker_status"),
    write: (on, folder) => call("set_desktop_index_worker", { on, folder }),
    retry: () => call("retry_desktop_index_worker"),
    clear: (pids) => call("clear_desktop_index_hold", { pids }),
    chooseFolder: async () => {
      const { open } = await import("@tauri-apps/plugin-dialog");
      return open({ directory: true, multiple: false, title: "Choose the folder for models and servers" });
    },
    ask: askFirst,
    render: (state) => {
      renderPageComponent("settings", "index-worker", state, renderIndexWorker);
      renderPageComponent("home", "index-notice", state.state, renderIndexNotice);
    },
  });
  panel.onchange = (event) => { if (event.target.type === "checkbox") controller.setOn(event.target.checked); };
  panel.onclick = (event) => {
    if (event.target.matches("[data-index-folder]")) controller.choose();
    if (event.target.matches("[data-index-retry]")) controller.retry();
    if (event.target.matches("[data-index-clear]")) controller.clearHold();
  };
  if (notice) notice.onclick = (event) => {
    if (!event.target.matches("[data-index-settings]")) return;
    showDesktopPage("settings");
    panel.scrollIntoView({ block: "nearest" });
  };
  const look = () => { if (document.visibilityState !== "hidden") controller.look(); };
  window.addEventListener("focus", look);
  setInterval(look, LOOK_EVERY);
  look();
  return {
    ...controller,
    // An update restarts the app, and nothing on the native side can hold that back.
    pause: () => call("pause_desktop_index_worker"),
    resume: () => call("resume_desktop_index_worker"),
  };
}
