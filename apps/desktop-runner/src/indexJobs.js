// Capability index jobs in this machine's listener: the folder for models and what runs now.
// The native side decides everything. This page only asks for it, and shows its fixed words and numbers.
import { renderPageComponent, showDesktopPage } from "./desktopNavigation.js";
import { renderIndexCard, renderIndexJobs } from "./settingViews.js";
import { askFirst } from "./askFirst.js";

const SCHEMA = "infergrade.desktop_index_jobs.v1";
const LOOK_EVERY = 5000;
// What index runs do here is told on Home the first time this machine listens for them, until the reader has seen it.
const TOLD_KEY = "infergrade.runner.index-runs-told";
const told = () => window.localStorage.getItem(TOLD_KEY) === "yes";
const UNCONFIRMED = "Could not confirm capability index jobs. Try again.";
const STATES = new Set(["not_listening", "next_start", "asking", "waiting", "running", "stopping", "hold", "clearing", "drive_missing", "folder_missing",
  "folder_away", "not_paired", "not_given", "no_python", "no_build", "not_taken"]);

export function indexJobsState(value) {
  const wrong = !value || value.schema_version !== SCHEMA || ["supported", "taken", "next_start"].some((name) => typeof value[name] !== "boolean") || !STATES.has(value.state)
    || typeof value.folder?.path !== "string"
    || ["hold", "clearing"].includes(value.state) !== (value.hold !== null) || (value.hold && !(Array.isArray(value.hold.pids) && value.hold.pids.every(Number.isSafeInteger) && (value.hold.name === null || /^[0-9a-f]{16}$/.test(value.hold.name))));
  if (wrong) throw new Error(UNCONFIRMED);
  return value;
}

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
    choose: () => run(async () => {
      const folder = await chooseFolder();
      return folder && folder !== state?.folder?.path ? write(folder) : undefined;
    }),
    clearHold: () => run(async () => {
      // What was shown is what ends, whatever is heard while the question is open.
      const hold = state?.hold;
      return hold?.name && await ask(HOLD_QUESTION(hold.pids)) ? clear(hold.name) : undefined;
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
    write: (folder) => call("set_desktop_index_folder", { folder }),
    clear: (name) => call("clear_desktop_index_hold", { name }),
    chooseFolder: async () => {
      const { open } = await import("@tauri-apps/plugin-dialog");
      return open({ directory: true, multiple: false, title: "Choose the folder for models" });
    },
    ask: askFirst,
    render: (shown) => {
      renderPageComponent("settings", "index-jobs", shown, renderIndexJobs);
      renderPageComponent("home", "index-card", { state: shown.state, told: told() }, renderIndexCard);
      onState(shown.state);
    },
  });
  panel.onclick = (event) => {
    if (event.target.matches("[data-index-folder]")) controller.choose();
    if (event.target.matches("[data-index-clear]")) controller.clearHold();
  };
  card.onclick = (event) => {
    if (event.target.matches("[data-index-told]")) {
      window.localStorage.setItem(TOLD_KEY, "yes");
      controller.look();
    }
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
