import test from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import { readFileSync } from "node:fs";
import { createLatestRead } from "./latestRead.js";
import { canClearDownloads, homePresentation, modelSource, renderLibrary, showsSteps } from "./desktopViews.js";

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
    formatBytes: String, displayCacheArtifactName: (name) => name, appendLog() {}, keepFocus() {},
    tokenState: {}, pairState: {}, pairingReadinessStatus: null, modelCachePayload: null, modelCacheStatus: null, refreshModelCacheButton: null,
    savedTokenAvailable: false, runnerProfileAvailable: false, hubConnectionVerified: false,
    childProcess: null, connectionLabel: "",
  });
  vm.runInContext(`function pairedForUi() { return savedTokenAvailable && runnerProfileAvailable; }
    function renderPrimaryReadiness() { updateHome({ paired: pairedForUi(), pairingRead, pairingRetrying, connectedBefore: savedTokenAvailable || runnerProfileAvailable }); }
    const renderLocalReadinessChecklist = renderPrimaryReadiness;
    ${section('let pairingRead = "pending"', "let desktopActivity")}
    ${section("function updateTokenState()", "function setStatus(")}
    ${section("function renderModelCache(", "// A control loses focus while it is off")}`, page);
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  return {
    pages, keys, settle,
    listening(now) { page.childProcess = now ? {} : null; },
    // Starts a call, and returns it with the request it made.
    async ask(name) {
      const done = page[name]().then(() => "done", () => "failed");
      await settle();
      return { done, ...asked.at(-1) };
    },
    // Starts a change to Keep, as the switch in the library does.
    async keep(id, wanted) {
      const before = asked.length;
      const done = page.changeModelCache({}, (invoke) => invoke("keep"), {
        failed: () => "Could not save Keep. Try again.",
        applied: (downloads) => downloads.some((row) => row.artifact_id === id && row.keep === wanted),
      });
      await settle();
      return { done, asked: asked.length - before, ...asked.at(-1) };
    },
    last: () => asked.at(-1),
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
test("A look that fails or finds less does not end the connection of a listener at work", async () => {
  for (const vain of [(read) => read.reject(new Error("locked")), (read) => read.resolve({ token: { status: "missing" }, profile: saved(true).profile })]) {
    const { pages, keys, ask, listening } = app();
    let read = await ask("updateTokenState");
    read.resolve(saved(true));
    await read.done;
    listening(true);
    read = await ask("updateTokenState");
    vain(read);
    await read.done;
    assert.equal(pages.home.paired, true);
    assert.deepEqual(keys, ["r|u"]);
    // It was not a good look, so there is another one once the listener is gone, and that one counts.
    assert.equal(pages.home.pairingRead, "failed");
    listening(false);
    read = await ask("updateTokenState");
    vain(read);
    await read.done;
    assert.equal(pages.home.paired, false);
    assert.equal(keys.at(-1), "");
  }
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
  const { pages, ask, keep, last, settle } = app();
  const old = await ask("refreshModelCache");
  const change = await keep("a", true);
  change.resolve({ artifacts: [] });
  await settle();
  const fresh = last();
  old[late](late === "resolve" ? { artifacts: [file("removed")] } : new Error("unreadable"));
  await settle();
  assert.equal(pages.models.library.downloads.length, 0);
  fresh.resolve({ artifacts: [] });
  assert.equal(await old.done, "done");
  await change.done;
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
test("Downloads change one at a time, and nothing else can be changed meanwhile", async () => {
  const { pages, ask, keep, last, settle } = app(), kept = (name) => ({ ...file(name), keep: true });
  const read = await ask("refreshModelCache");
  read.resolve({ artifacts: [kept("a"), kept("b")] });
  await read.done;
  const first = await keep("a", false);
  assert.equal(first.asked, 1);
  const off = renderLibrary(pages.models.library);
  assert.equal(off.match(/data-library-keep="[ab]"[^>]*disabled/g).length, 2);
  assert.equal(off.match(/data-library-delete="[ab]" disabled/g).length, 2);
  // A second change that slips in is not sent, so its answer cannot arrive first.
  const second = await keep("b", false);
  assert.equal(second.asked, 0);
  assert.equal(await second.done, null);
  first.resolve({ artifacts: [file("a"), kept("b")] });
  await settle();
  assert.deepEqual(pages.models.library.downloads.map(({ keep }) => keep), [false, true]);
  const on = renderLibrary(pages.models.library);
  assert.doesNotMatch(on, /data-library-keep="[ab]"[^>]*disabled/);
  assert.match(on, /data-library-delete="a" >/);
  // The next change need not wait for the fresh list, and the last list is one read after both.
  const between = last(), third = await keep("b", false);
  third.resolve({ artifacts: [file("a"), file("b")] });
  await settle();
  between.resolve({ artifacts: [file("a"), kept("b")] });
  await settle();
  assert.deepEqual(pages.models.library.downloads.map(({ keep }) => keep), [false, false]);
  last().resolve({ artifacts: [file("a"), file("b")] });
  await Promise.all([first.done, third.done]);
  assert.deepEqual(pages.models.library.downloads.map(({ keep }) => keep), [false, false]);
});
test("The list is read again after every change", async () => {
  const { pages, ask, keep, last, settle } = app();
  const change = await keep("a", false), during = await ask("refreshModelCache");
  during.resolve({ artifacts: [file("a"), file("b")] });
  await during.done;
  change.resolve({ artifacts: [file("a"), file("b"), file("trimmed")] });
  await settle();
  const again = last();
  assert.equal(again.command, "desktop_model_cache_status");
  assert.equal(pages.models.library.changing, false);
  again.resolve({ artifacts: [file("a"), file("b")] });
  await change.done;
  assert.equal(pages.models.library.downloads.length, 2);
});
for (const [outcome, list, status] of [
  ["did not happen", [{ ...file("a"), keep: true }], "Could not save Keep. Try again."],
  ["happened before it failed", [file("a")], "1 downloaded model using 0."],
]) test(`A failed change is checked against a fresh list: it ${outcome}`, async () => {
  const { pages, keep, last, settle } = app();
  const change = await keep("a", false);
  change.reject(new Error("timed out"));
  await settle();
  assert.equal(last().command, "desktop_model_cache_status");
  assert.equal(canClearDownloads(pages.models), false);
  last().resolve({ artifacts: list });
  await change.done;
  assert.equal(pages.models.cacheStatus, status);
  assert.equal(pages.models.cacheError, false);
  assert.equal(pages.models.library.downloads[0].keep, list[0].keep);
});
test("A failed change whose fresh list also fails offers no Clear", async () => {
  const { pages, ask, keep, last, settle } = app();
  const read = await ask("refreshModelCache");
  read.resolve({ artifacts: [file("a")] });
  await read.done;
  const change = await keep("a", true);
  change.reject(new Error("timed out"));
  await settle();
  last().reject(new Error("unreadable"));
  await change.done;
  assert.equal(canClearDownloads(pages.models), false);
  assert.equal(pages.models.cacheError, true);
  assert.equal(pages.models.cacheStatus, "Could not save Keep. Try again.");
  assert.equal(pages.models.library.changing, false);
});

test("a listener keeps the connection it began with, also when that was read later", () => {
  const cleared = [], none = { setConnectionKey() {} };
  let settled = 0;
  const page = vm.createContext({
    childProcess: { connectionKey: "" }, recentCompletion: null, homeResults: none, finishNotifications: none, desktopActivity: none, desktopMachineSettings: { ...none, settle: () => { settled += 1; } },
    stoppedRunOnScreen: () => false, renderPrimaryReadiness() {}, renderAssignmentIdle: () => cleared.push("run"),
  });
  vm.runInContext(section('let desktopConnectionKey = "",', "let desktopMachineSettings = null;"), page);
  const read = (key) => { vm.runInContext(`setDesktopConnectionKey(${JSON.stringify(key)})`, page); return vm.runInContext("[childProcess.connectionKey, desktopConnectionKey].join()", page); };
  // It is the one that could not be read when listening began: what it did since stays on the screen.
  assert.equal(read("one"), "one,one");
  assert.deepEqual(cleared, []);
  // Another one, saved by a program outside this window. What listens goes on with its own, and its run stays on screen.
  assert.equal(read("two"), "one,one");
  assert.deepEqual(cleared, []);
  assert.equal(vm.runInContext("connectionReplaced()", page), true);
  // An answer about the other one is no fault of the machine name on screen.
  assert.equal(settled, 1);
  // Once it has ended, the run of the old connection is not a run of the new one.
  page.childProcess = null;
  vm.runInContext('setDesktopConnectionKey("two")', page);
  assert.equal(vm.runInContext("desktopConnectionKey", page), "two");
  assert.deepEqual(cleared, ["run"]);
  assert.equal(vm.runInContext("connectionReplaced()", page), false);
});

test("the saved connection changes once at a time, and nothing starts to listen in between", async () => {
  const seen = [], ends = [], page = vm.createContext({ listenerSpawn: null, connectionChange: null });
  vm.runInContext(section("async function changeConnection(work) {", "// What listens stops first"), page);
  const turn = () => new Promise((resolve) => setImmediate(resolve));
  const change = (name) => page.changeConnection(async () => { seen.push(`${name} begins`); await new Promise((resolve) => ends.push(resolve)); seen.push(`${name} ends`); });
  const first = change("one"), second = change("two");
  const start = (async () => { while (page.connectionChange) await page.connectionChange; seen.push("listening"); })();
  await turn();
  ends[0]();
  await first;
  await turn();
  assert.deepEqual(seen, ["one begins", "one ends", "two begins"]);
  ends[1]();
  await Promise.all([second, start]);
  assert.deepEqual(seen.slice(3), ["two ends", "listening"]);
  // One that fails lets the next one through.
  await assert.rejects(page.changeConnection(async () => { throw new Error("no"); }), /no/);
  assert.equal(page.connectionChange, null);
});
