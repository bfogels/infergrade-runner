// Capability index jobs in this machine's listener: the switch, the folder for models and what runs now.
// The native side decides everything. This page only asks for it, and shows its fixed words and numbers.
import { renderPageComponent, showDesktopPage } from "./desktopNavigation.js";
import { renderIndexCard, renderIndexJobs } from "./settingViews.js";
import { askFirst } from "./askFirst.js";

const SCHEMA = "infergrade.desktop_index_jobs.v1";
const LOOK_EVERY = 5000;
const UNCONFIRMED = "Could not confirm capability index jobs. Try again.";
const STATES = new Set(["off", "not_listening", "next_start", "waiting", "running", "stopping", "hold", "clearing", "drive_missing", "folder_missing",
  "folder_away", "not_paired", "not_given", "no_python", "no_build", "not_taken"]);

export function indexJobsState(value) {
  const wrong = !value || value.schema_version !== SCHEMA || ["on", "supported", "taken", "next_start"].some((name) => typeof value[name] !== "boolean") || !STATES.has(value.state)
    || (value.folder !== null && typeof value.folder?.path !== "string")
    || ["hold", "clearing"].includes(value.state) !== (value.hold !== null) || (value.hold && !(Array.isArray(value.hold.pids) && value.hold.pids.every(Number.isSafeInteger)));
  if (wrong) throw new Error(UNCONFIRMED);
  return value;
}

// Asked each time it is switched on, before anything is saved.
export const ON_QUESTION = (folder) => ({
  title: "Take capability index jobs?",
  message: `Results are sent to your Hub. Once its public index is open, anyone can see them; until then only your account can.\n\nRunner downloads each model that you queue into ${folder}. One model often takes 2 to 25 GB, and Runner does not delete it there. The benchmark tools take about 1.2 GB more, in Runner's own cache.\n\nPrograms that a model writes are run on this computer to test them, only in Runner's sandbox.`,
  yes: "Take them",
});

export const HOLD_QUESTION = (pids) => ({
  title: "Is nothing of it running any more?",
  message: `A program that a model wrote may have been left running on this machine. ${pids.length
    ? `Open Activity Monitor or a terminal, and check that ${pids.length === 1 ? "process" : "processes"} ${pids.join(", ")} ${pids.length === 1 ? "has" : "have"} ended.`
    : "Open Activity Monitor or a terminal, and check that nothing of it is left."} Runner does not check this for you. Afterwards it takes jobs again.`,
  yes: "I checked, take jobs again",
});

export function createIndexJobsController({ read, write, clear, chooseFolder, ask, render }) {
  let state = null, error = "", pending = false;
  const show = () => render({ state, pending, error });
  // A quiet look changes nothing on the page while a press is being answered.
  const run = async (work, { quiet = false } = {}) => {
    if (pending) return;
    pending = !quiet;
    if (!quiet) { error = ""; show(); }
    const before = state;
    try {
      const answer = await work();
      // A press can have begun while a look was under way.
      if (answer !== undefined && (!quiet || (!pending && state === before))) state = indexJobsState(answer);
      if (quiet && !pending) error = "";
    } catch (reason) {
      const words = typeof reason === "string" ? reason : reason?.message;
      if (!quiet || !pending) error = words && words.length <= 300 ? words : UNCONFIRMED;
    } finally {
      if (!quiet) pending = false;
      if (!quiet || !pending) show();
    }
  };
  return {
    current: () => state,
    look: () => run(read, { quiet: true }),
    setOn: (on) => run(async () => {
      if (!on) return write(false, null);
      const folder = state?.folder && !state.folder.missing ? state.folder.path : await chooseFolder();
      if (!folder || !await ask(ON_QUESTION(folder))) return undefined;
      return write(true, folder);
    }),
    choose: () => run(async () => {
      const folder = await chooseFolder();
      return folder && folder !== state?.folder?.path ? write(state?.on === true, folder) : undefined;
    }),
    clearHold: () => run(async () => {
      const pids = state?.hold?.pids;
      return pids && await ask(HOLD_QUESTION(pids)) ? clear(pids) : undefined;
    }),
  };
}

export function initIndexJobs({ invoke, onState }) {
  const panel = document.querySelector('[data-slot="index-jobs"]'), card = document.querySelector('[data-slot="index-card"]');
  if (!panel) return null;
  panel.className = "setting-row desktop-index-jobs";
  const call = async (command, args) => {
    const native = await invoke();
    if (!native) throw new Error("Open the desktop app to change this setting.");
    return native(command, args);
  };
  const controller = createIndexJobsController({
    read: () => call("desktop_index_jobs_status"),
    write: (on, folder) => call("set_desktop_index_jobs", { on, folder }),
    clear: (pids) => call("clear_desktop_index_hold", { pids }),
    chooseFolder: async () => {
      const { open } = await import("@tauri-apps/plugin-dialog");
      return open({ directory: true, multiple: false, title: "Choose the folder for models" });
    },
    ask: askFirst,
    render: (shown) => {
      renderPageComponent("settings", "index-jobs", shown, renderIndexJobs);
      renderPageComponent("home", "index-card", shown.state, renderIndexCard);
      onState(shown.state);
    },
  });
  panel.onchange = (event) => { if (event.target.type === "checkbox") controller.setOn(event.target.checked); };
  panel.onclick = (event) => {
    if (event.target.matches("[data-index-folder]")) controller.choose();
    if (event.target.matches("[data-index-clear]")) controller.clearHold();
  };
  card.onclick = (event) => {
    if (!event.target.matches("[data-index-settings]")) return;
    showDesktopPage("settings");
    panel.scrollIntoView({ block: "nearest" });
  };
  const look = () => { if (document.visibilityState !== "hidden") controller.look(); };
  window.addEventListener("focus", look);
  setInterval(look, LOOK_EVERY);
  look();
  return controller;
}
