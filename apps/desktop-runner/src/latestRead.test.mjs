import test from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import { readFileSync } from "node:fs";
import { createLatestRead } from "./latestRead.js";
import { canClearDownloads, homePresentation, modelSource, showsSteps } from "./desktopViews.js";

// main.js runs in the app window, so its two reads are taken from the file and run here
// with answers that arrive when the test says so.
const main = readFileSync(new URL("./main.js", import.meta.url), "utf8");
const section = (from, to) => {
  const start = main.indexOf(from), end = main.indexOf(to, start);
  assert.ok(start >= 0 && end > start, from);
  return main.slice(start, end);
};
function app() {
  const pages = { models: {}, home: {} }, asked = [], keys = [];
  const invoke = (command) => new Promise((resolve, reject) => asked.push({ command, resolve, reject }));
  const page = vm.createContext({
    pages, createLatestRead, modelSource, document: { documentElement: { dataset: {} } },
    pageState: (id) => pages[id], setPageState: (id, next) => Object.assign(pages[id], next),
    updateHome: (next) => Object.assign(pages.home, next),
    setDesktopConnectionKey: (key) => keys.push(key), loadTauriInvoke: async () => invoke, isTauriRuntime: () => true,
    formatBytes: String, displayCacheArtifactName: (name) => name, userSafeTokenFailure: () => "unavailable", appendLog() {},
    tokenState: {}, pairState: {}, pairingReadinessStatus: null, modelCachePayload: null, modelCacheStatus: null, refreshModelCacheButton: null,
    savedTokenAvailable: false, runnerProfileAvailable: false, hubConnectionVerified: false,
  });
  vm.runInContext(`function pairedForUi() { return savedTokenAvailable && runnerProfileAvailable; }
    function renderPrimaryReadiness() { updateHome({ paired: pairedForUi(), pairingRead, pairingRetrying, connectedBefore: savedTokenAvailable || runnerProfileAvailable }); }
    const renderLocalReadinessChecklist = renderPrimaryReadiness;
    ${section('let pairingRead = "pending"', "let desktopActivity")}
    ${section("function updateTokenState()", "function setStatus(")}
    ${section("function renderModelCache(", "// A button that has done its job")}`, page);
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  return {
    pages, keys, settle,
    // Starts a call, and returns it with the request it made.
    async ask(name) {
      const done = page[name]().then(() => "done", () => "failed");
      await settle();
      return { done, ...asked.at(-1) };
    },
    confirm: (payload) => page.confirmModelCache(payload),
  };
}
const saved = (present) => ({ token: { status: present ? "present" : "missing" }, profile: present ? { status: "present", profile: { runner_id: "r", api_url: "u" } } : { status: "missing" } });
const file = (name) => ({ name, managed: true, keep: false, artifact_id: name });

test("A saved connection that cannot be read asks to try again, and clears what it showed", async () => {
  const { pages, keys, ask } = app();
  let read = await ask("updateTokenState");
  read.resolve(saved(true));
  await read.done;
  assert.equal(pages.home.paired, true);
  read = await ask("updateTokenState");
  read.reject(new Error("locked"));
  await read.done;
  assert.equal(keys.at(-1), "");
  assert.equal(showsSteps(pages.home), false);
  assert.equal(homePresentation(pages.home).target, "pairing-retry");
  read = await ask("updateTokenState");
  assert.match(homePresentation(pages.home).sentence, /^Checking/);
  read.resolve(saved(false));
  await read.done;
  assert.equal(showsSteps(pages.home), true);
});
for (const late of ["resolve", "reject"]) test(`A late answer about the connection is ignored: ${late}`, async () => {
  const { pages, keys, ask, settle } = app();
  const old = await ask("updateTokenState"), fresh = await ask("updateTokenState");
  let finished = false;
  old.done.then(() => { finished = true; });
  old[late](late === "resolve" ? saved(false) : new Error("locked"));
  await settle();
  // Whoever asked first goes on only when the newer answer is in.
  assert.equal(finished, false);
  assert.equal(pages.home.pairingRead, undefined);
  fresh.resolve(saved(true));
  await Promise.all([old.done, fresh.done]);
  assert.equal(pages.home.paired, true);
  assert.deepEqual(keys, ["r|u"]);
});
test("Clear stays away from a failed read until one succeeds", async () => {
  const { pages, ask } = app();
  const clear = () => canClearDownloads(pages.models);
  let read = await ask("refreshModelCache");
  assert.equal(clear(), false);
  read.resolve({ artifacts: [file("a")] });
  await read.done;
  assert.equal(clear(), true);
  read = await ask("refreshModelCache");
  read.reject(new Error("unreadable"));
  assert.equal(await read.done, "failed");
  assert.equal(clear(), false);
  assert.equal(pages.home.downloadsUnread, true);
  read = await ask("refreshModelCache");
  assert.equal(clear(), false);
  assert.equal(pages.models.cacheError, true);
  read.resolve({ artifacts: [file("a")] });
  await read.done;
  assert.equal(clear(), true);
  assert.equal(pages.home.downloadsUnread, false);
});
for (const late of ["resolve", "reject"]) test(`A read asked before a confirmed change cannot undo it: ${late}`, async () => {
  const { pages, ask, confirm } = app();
  const old = await ask("refreshModelCache");
  confirm({ artifacts: [] });
  old[late](late === "resolve" ? { artifacts: [file("removed")] } : new Error("unreadable"));
  assert.equal(await old.done, "done");
  assert.equal(pages.models.library.downloads.length, 0);
  assert.equal(pages.models.cacheError, false);
  assert.equal(canClearDownloads(pages.models), false);
});
test("The last list asked for wins, whichever answers first", async () => {
  const { pages, ask } = app();
  const old = await ask("refreshModelCache"), fresh = await ask("refreshModelCache");
  fresh.resolve({ artifacts: [file("new")] });
  await fresh.done;
  old.resolve({ artifacts: [file("old")] });
  await old.done;
  assert.deepEqual(pages.models.library.downloads.map(({ name }) => name), ["new"]);
});
