import test from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import { readFileSync } from "node:fs";
import { createLatestRead } from "./latestRead.js";
import { normalizeDesktopApiUrl, pairingFailureMessage } from "./desktopHelpers.js";

// The three ways that remove or replace what is saved, taken from main.js and run here.
const main = readFileSync(new URL("./main.js", import.meta.url), "utf8");
const section = (from, to) => {
  const start = main.indexOf(from), end = main.indexOf(to, start);
  assert.ok(start >= 0 && end > start, from);
  return main.slice(start, end);
};
const present = { status: "present", profile: { runner_id: "r", api_url: "u", label: "Mac" } }, missing = { status: "missing" };
const SAVED = {
  whole: { token: present, profile: present },
  "token only": { token: present, profile: missing },
  // Also what a refused look into the credential store gives.
  "profile only": { token: missing, profile: present },
  nothing: { token: missing, profile: missing },
};
// listening: before the press. begins: listening begins while the first question is open.
function app(saved, { read = true, refused = false, yes = false, listening = false, begins = false, address = true } = {}) {
  const calls = [], questions = [], noop = () => {};
  const page = vm.createContext({
    createLatestRead, tokenState: {}, pairState: {}, pairingReadinessStatus: null, pairingAuthFailure: refused ? { invalid: true } : null,
    indexWorker: null, indexRunning: () => false, codePairing: false, devicePairingCompleting: false, devicePairingStatus: "", browserPairing: null, childProcess: listening ? {} : null, removingConnection: false, connectionChange: null, listenerSpawn: null, connectionLabel: "",
    pairedForUi: () => page.savedTokenAvailable && page.runnerProfileAvailable, stopListening: async () => { calls.push("stop"); page.childProcess = null; },
    focusLost: () => false, focusPairState: noop, showConnection: noop, dismissRun: noop, stoppedRunOnScreen: () => false, renderAssignmentIdle: noop, clearFirstRunHandoff: noop, connectingFailure: String,
    savedTokenAvailable: false, runnerProfileAvailable: false, hubConnectionVerified: false, listenerEnded: "", currentAssignmentPhase: "",
    form: { elements: { pairCode: { value: "IGRP-1" }, runnerLabel: { value: "" }, apiUrl: { value: "", addEventListener: (_, changed) => { page.changed = changed; } } } }, pairingWords: "", normalizeDesktopApiUrl, window: { localStorage: { setItem: noop } }, API_URL_STORAGE_KEY: "", readApiUrl: () => { if (address) return "u"; throw new Error("Hosted Hub URLs must use HTTPS."); },
    isTauriRuntime: () => true, assignmentStopped: () => false, currentFirstRunUploadRunId: () => "", pairingSummary: String,
    setDesktopConnectionKey: noop, renderLocalReadinessChecklist: noop, renderPrimaryReadiness: noop, renderPairingControls: noop, setHubReached: noop, setStatus: noop, sayPairing: noop, appendLog: noop,
    showDesktopPage: noop, openExternalUrl: noop, listenAfterConnecting: async () => {},
    connecting: () => page.codePairing || page.devicePairingCompleting || page.removingConnection,
    devicePairingController: () => ({ isActive: () => false, start: async () => { calls.push("begin"); } }),
    askFirst: async (question) => {
      questions.push(question);
      calls.push("question");
      if (begins && questions.length === 1) page.childProcess = {};
      return yes;
    },
    loadTauriInvoke: async () => async (command) => {
      if (command === "runner_pairing_status") { if (read) return saved; throw new Error("locked"); }
      calls.push(command);
      if (command === "reset_runner_pairing") saved = SAVED.nothing;
      return {};
    },
  });
  vm.runInContext([
    section('let pairingRead = "pending"', "let desktopActivity"), section("function updateTokenState()", "function setStatus("), section("const UNUSABLE_URL = ", "function runtimeCommandArgs("),
    section("// A token without the rest", "// The last step of connecting"), section("async function pairRunner() {", "async function runDesktopSelfTest("),
  ].join("\n"), page);
  return { page, calls, questions };
}
const WAYS = {
  "Disconnect and Reconnect": { press: "resetPairing()", removes: "reset_runner_pairing" },
  "a pasted code": { press: "pairRunner()", removes: "redeem_runner_pairing" },
};
for (const [way, { press, removes }] of Object.entries(WAYS)) test(`${way}: asks unless a look has shown that nothing is saved`, async () => {
  for (const [name, saved] of Object.entries(SAVED)) for (const read of [true, false]) for (const looked of [true, false]) {
    const { page, calls, questions } = app(saved, { read });
    const what = `${name}, look ${read ? "works" : "fails"}, ${looked ? "after" : "before"} the first one`;
    if (looked) await page.updateTokenState();
    await vm.runInContext(press, page);
    if (read && name === "nothing") assert.deepEqual(calls, [removes], what);
    else {
      assert.deepEqual(calls, ["question"], what);
      // It does not claim to know what it could not read.
      assert.match(questions[0].message, read ? /has a saved connection/ : /could not read whether/, what);
    }
  }
});
for (const [way, { press, removes }] of Object.entries(WAYS)) test(`${way}: a yes goes on, once`, async () => {
  for (const read of [true, false]) {
    const { page, calls } = app(SAVED.whole, { read, yes: true });
    await vm.runInContext(`Promise.all([${press}, ${press.replace("resetPairing()", "null")}])`, page);
    assert.equal(calls.filter((call) => call === removes).length, 1);
    assert.ok(calls.indexOf("question") < calls.indexOf(removes));
  }
});
test("a pasted code takes the place of a refused connection without a question only where a look shows that it is that one", async () => {
  const pressed = async (saved, read) => { const { page, calls } = app(saved, { read, refused: true }); await vm.runInContext("pairRunner()", page); return calls; };
  assert.deepEqual(await pressed(SAVED["token only"], true), ["redeem_runner_pairing"]);
  assert.deepEqual(await pressed(SAVED.whole, true), ["question"]);
  for (const saved of Object.values(SAVED)) assert.deepEqual(await pressed(saved, false), ["question"]);
});
test("Connect in browser removes only a connection that cannot work, and asks first", async () => {
  const pressed = async (saved, options) => { const { page, calls } = app(saved, options); await vm.runInContext("connectRunnerInBrowser()", page); return calls; };
  // A whole one is not replaced. The native side would only see that while it can read the token.
  for (const listening of [false, true]) {
    const { page, calls } = app(SAVED.whole, { listening, yes: true });
    await assert.rejects(vm.runInContext("connectRunnerInBrowser()", page), /^Error: This machine is already connected\. Disconnect it before/);
    assert.deepEqual(calls, []);
  }
  assert.deepEqual(await pressed(SAVED.nothing), ["begin"]);
  // One that nobody could read, or whose token could not be read, is replaced when the new one comes. Nothing is removed before.
  for (const [saved, read] of [[SAVED.whole, false], [SAVED["profile only"], true], [SAVED.nothing, false]]) {
    assert.deepEqual(await pressed(saved, { read }), ["question"]);
    assert.deepEqual(await pressed(saved, { read, yes: true }), ["question", "begin"]);
  }
  assert.deepEqual(await pressed(SAVED["token only"]), ["question"]);
  assert.deepEqual(await pressed(SAVED["token only"], { yes: true }), ["question", "reset_runner_pairing", "begin"]);
  for (const read of [true, false]) {
    assert.deepEqual(await pressed(SAVED.whole, { refused: true, read }), ["question"]);
    assert.deepEqual(await pressed(SAVED.whole, { refused: true, read, yes: true }), ["question", "reset_runner_pairing", "begin"]);
  }
});
test("an address that cannot be used is said before anything is asked or removed, and Disconnect does not need one", async () => {
  for (const saved of [SAVED.nothing, SAVED["token only"], SAVED["profile only"]]) {
    const { page, calls } = app(saved, { yes: true, address: false });
    await assert.rejects(vm.runInContext("connectRunnerInBrowser()", page), (error) => error.unasked && error.field === "apiUrl" && /^This Hub URL cannot be used/.test(error.message));
    assert.deepEqual(calls, []);
  }
  const { page, calls } = app(SAVED.whole, { yes: true, address: false });
  await vm.runInContext("resetPairing()", page);
  assert.deepEqual(calls, ["question", "reset_runner_pairing"]);
});
test("the reason about an address goes with the address, and other words stay", async () => {
  const { page } = app(SAVED.whole);
  const said = await vm.runInContext("UNUSABLE_URL", page), field = page.form.elements.apiUrl;
  page.sayPairing = (words) => { page.pairingWords = words; };
  const after = (words, address) => { page.pairingWords = words; field.value = address; page.changed(); return page.pairingWords; };
  // "Connect with code" says it with other words, because its code is still good.
  for (const reason of [said, pairingFailureMessage("Hub URL must include a host.")]) {
    assert.equal(after(reason, "http://infergrade.com"), reason);
    assert.equal(after(reason, "https://infergrade.com"), "");
  }
  assert.equal(after("Pairing did not finish.", "https://infergrade.com"), "Pairing did not finish.");
  // The same when a usable one is used without that event.
  page.pairingWords = said;
  assert.equal(vm.runInContext("usableApiUrl()", page), "u");
  assert.equal(page.pairingWords, "");
});
test("what was said before the first look at the saved connection stays, and goes with the next news", () => {
  const said = [], node = () => ({ contains: () => false }), page = vm.createContext({
    pairingRead: "pending", pairingWords: "", pairingWordsFor: "", savedTokenAvailable: false, runnerProfileAvailable: false, pairingAuthFailure: null, childProcess: null,
    listenerStarting: false, listenerEnded: "", listenerTrouble: "", llamaRuntimeInstalling: false, llamaRuntimeAvailable: true, engineFailure: "", machineName: "", connectionLabel: "",
    isTauriRuntime: () => true, pageState: () => ({}), pairedForUi: () => page.savedTokenAvailable && page.runnerProfileAvailable, connecting: () => false, connectionReplaced: () => false,
    listenerStopping: () => false, listenerNotStopped: () => false, savedRunOnScreen: () => "", nameFromHub: () => "", connectionLines: () => ["Connect this machine", ""], focusPairState: () => {},
    pairState: "state", tokenState: "token", setWords: (where, words) => { if (where === "state") said.push(words); }, document: { documentElement: { dataset: {} }, querySelector: node },
  });
  vm.runInContext(section("function renderConnection() {", "// A status that is written again"), page);
  const now = (change = {}) => { Object.assign(page, change); page.renderConnection(); return said.at(-1); };
  assert.equal(now({ pairingWords: "Paste it below." }), "Paste it below.");
  assert.equal(now({ pairingRead: "known" }), "Paste it below.");
  assert.equal(now(), "Paste it below.");
  assert.equal(now({ savedTokenAvailable: true, runnerProfileAvailable: true }), "Connect this machine");
});
test("what listens is stopped before its connection goes, and the question says so", async () => {
  for (const [press, options, after] of [
    ["resetPairing()", {}, ["stop", "reset_runner_pairing"]],
    // Refused while a benchmark was paused: the listener is still there.
    ["connectRunnerInBrowser()", { refused: true }, ["stop", "reset_runner_pairing", "begin"]],
    // The old listener ends when the new connection is there. A code that does not work changes nothing.
    ["pairRunner()", {}, ["redeem_runner_pairing", "stop"]],
  ]) {
    const { page, calls, questions } = app(SAVED.whole, { listening: true, yes: true, ...options });
    await vm.runInContext(press, page);
    assert.deepEqual(calls, ["question", ...after], press);
    assert.match(questions[0].message, /benchmark that is running (?:will be|is) interrupted/, press);
    const no = app(SAVED.whole, { listening: true, ...options });
    await vm.runInContext(press, no.page);
    assert.deepEqual(no.calls, ["question"], press);
  }
});
test("a yes to words that are no longer true is asked again", async () => {
  for (const press of ["resetPairing()", "pairRunner()"]) {
    const { page, calls, questions } = app(SAVED.whole, { yes: true, begins: true });
    await vm.runInContext(press, page);
    assert.doesNotMatch(questions[0].message, /interrupted/, press);
    assert.match(questions[1].message, /interrupted/, press);
    assert.equal(calls.filter((call) => call === "question").length, 2, press);
    assert.ok(calls.includes("stop"), press);
  }
});
test("a listener that is just starting is waited for, so that it cannot outlive its connection", async () => {
  const { page, calls } = app(SAVED.whole, { yes: true });
  let spawned;
  page.listenerSpawn = new Promise((resolve) => { spawned = resolve; });
  const done = vm.runInContext("resetPairing()", page);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(calls, ["question"]);
  assert.ok(page.connectionChange);
  page.childProcess = {};
  spawned();
  await done;
  assert.deepEqual(calls, ["question", "stop", "reset_runner_pairing"]);
  assert.equal(page.connectionChange, null);
});
test("nothing is removed when listening does not stop", async () => {
  const { page, calls } = app(SAVED.whole, { listening: true, yes: true });
  page.stopListening = async () => { throw new Error("still there"); };
  await assert.rejects(vm.runInContext("resetPairing()", page));
  assert.deepEqual(calls, ["question"]);
  assert.deepEqual([page.removingConnection, page.connectionChange], [false, null]);
});
test("a relaunch for an update asks before it ends any work, and stops listening first", async () => {
  const relaunched = async ({ state = {}, stops = true, ...options }) => {
    const { page, calls } = app(SAVED.whole, options);
    Object.assign(page, { listenerStarting: false, pageState: () => state, updateStatus: { textContent: "Installed." }, setUpdateStatus: (words) => calls.push(words), relaunch: async () => calls.push("relaunch") });
    if (!stops) page.stopListening = async () => { throw new Error("still there"); };
    vm.runInContext(section("// The last step of an update closes the app", "function renderRunnerCliVersion(").replace(/const \{ relaunch \} = await import\([^)]*\);/, ""), page);
    await page.relaunchAfterUpdate();
    return calls;
  };
  assert.deepEqual(await relaunched({}), ["relaunch"]);
  assert.deepEqual(await relaunched({ listening: true }), ["question"]);
  const stopping = "Stopping listening first. This can take up to half a minute.";
  assert.deepEqual(await relaunched({ listening: true, yes: true }), ["question", stopping, "stop", "Installed.", "relaunch"]);
  assert.deepEqual(await relaunched({ state: { privateRunning: true } }), ["question"]);
  const stuck = await relaunched({ listening: true, yes: true, stops: false });
  assert.match(stuck[2], /^Listening did not stop, so Runner stays open/);
  assert.equal(stuck.length, 3);
});
test("where an update closes the app, nothing starts to listen from the press on, and a stop that fails is said", async () => {
  const installed = async ({ closes = true, stops = true, ...options }) => {
    const { page, calls } = app(SAVED.whole, options);
    const seen = [], button = () => ({ disabled: false, hidden: false, focus() {} });
    Object.assign(page, {
      appUpdateBusy: false, appUpdateInstalled: false, updateClosesApp: closes, closingForUpdate: false, listenerStarting: false, pageState: () => ({}), updateDownloadProgress: null,
      pendingUpdate: { version: "9", downloadAndInstall: async () => { calls.push("install"); seen.push(page.closingForUpdate); } }, userSafeUpdateFailure: String, UPDATE_EXPECTED_VERSION_KEY: "",
      updateStatus: { textContent: "Update 9 is available." }, setUpdateStatus: (words) => { page.updateStatus.textContent = words; },
      checkUpdateButton: button(), installUpdateButton: button(), relaunchUpdateButton: button(), localStorage: { setItem() {}, removeItem() {} }, document: { body: {}, activeElement: null },
    });
    const stopping = stops ? page.stopListening : async () => { throw new Error("still there"); };
    const during = [];
    page.stopListening = async () => { during.push(page.closingForUpdate); return stopping(); };
    vm.runInContext(section("async function installPendingUpdate() {", "async function relaunchAfterUpdate("), page);
    await page.installPendingUpdate();
    return { calls, seen, during, says: page.updateStatus.textContent, closing: page.closingForUpdate };
  };
  assert.deepEqual((await installed({})).seen, [true]);
  // A stop takes a while, and nothing may start to listen meanwhile.
  assert.deepEqual((await installed({ listening: true, yes: true })).during, [true]);
  assert.deepEqual((await installed({ closes: false, listening: true })).calls, ["install"]);
  assert.deepEqual((await installed({ closes: false })).seen, [false]);
  assert.deepEqual((await installed({ listening: true, yes: true })).calls, ["question", "stop", "install"]);
  const no = await installed({ listening: true });
  assert.deepEqual([no.calls, no.says, no.closing], [["question"], "Update 9 is available.", false]);
  const stuck = await installed({ listening: true, yes: true, stops: false });
  assert.deepEqual([stuck.calls, stuck.closing], [["question"], false]);
  assert.match(stuck.says, /^Listening did not stop, so the update was not installed/);
});
test("a page that loads again takes over the listener that is there, with what it said last", () => {
  const { page } = app(SAVED.whole);
  const heard = [], over = (status, state = {}) => {
    heard.length = 0;
    Object.assign(page, { childProcess: null, listenerStarting: false, listenerStopAsked: true, desktopConnectionKey: "r|u", listenerEnded: "later", ...state });
    return page.takeOverListener(status);
  };
  let settled = 0, replaced = false;
  const given = [], part = { setConnectionKey: (key) => given.push(key), settle: () => { settled += 1; } };
  Object.assign(page, { connectionReplaced: () => replaced, savedConnectionKey: "r|u", homeResults: part, finishNotifications: part, desktopActivity: part, desktopMachineSettings: part });
  page.onListenerEvent = (payload) => heard.push(payload);
  vm.runInContext(section("let endedListener = null;", "async function findListener() {"), page);
  const last = { type: "assignment_update", run_id: "run_1", phase: "Running" }, lost = { type: "stderr", line: "Hub connection interrupted: x Retrying quietly." };
  assert.equal(over({ pid: 7, last_words: [last] }), true);
  assert.deepEqual([page.childProcess.pid, page.childProcess.connectionKey, page.listenerStarting, page.listenerEnded, page.listenerStopAsked], [7, "r|u", false, "", false]);
  assert.deepEqual(heard.map((payload) => ({ ...payload })), [{ ...last, replayed: true }]);
  // Its last words are heard in the order it said them. One about Hub alone is enough to know that it is not starting.
  over({ pid: 7, last_words: [last, lost] });
  assert.deepEqual(heard.map((payload) => payload.type), ["assignment_update", "stderr"]);
  over({ pid: 7, last_words: [lost] });
  assert.equal(page.listenerStarting, false);
  // It can be on its way to its end, and listen with another connection than the saved one.
  assert.equal(settled, 0);
  replaced = true;
  over({ pid: 7, stopping: true, connection: { runner_id: "old", api_url: "u" }, last_words: [last] });
  assert.deepEqual([page.listenerStopAsked, page.childProcess.connectionKey, page.desktopConnectionKey], [true, "old|u", "old|u"]);
  // The machine name is one of the saved connection, so it hears of it.
  assert.deepEqual([settled, given], [1, []]);
  // Found before the saved connection was read, the rest of the page goes by the listener's own.
  replaced = false;
  over({ pid: 7, connection: { runner_id: "old", api_url: "u" }, last_words: [last] }, { savedConnectionKey: "" });
  assert.deepEqual([settled, given], [1, ["old|u", "old|u", "old|u", "old|u"]]);
  // One that has said nothing yet is still starting.
  over({ pid: 7, last_words: [] });
  assert.equal(page.listenerStarting, true);
  assert.deepEqual(heard, []);
  for (const none of [{}, { pid: null }]) assert.equal(over(none), false);
  assert.equal(page.childProcess, null);
  // It can end between the question and the answer.
  vm.runInContext("endedListener = 7", page);
  assert.equal(over({ pid: 7, last_words: [last] }), false);
  const mine = { pid: 8 };
  assert.equal(over({ pid: 9 }, { childProcess: mine }), false);
  assert.equal(page.childProcess, mine);
});
test("llama.cpp that Runner set up itself is not missing because the whole computer has none", () => {
  const { page } = app(SAVED.whole);
  Object.assign(page, { document: { querySelector: () => ({}) }, setPageState() {}, backendTitle: null, backendPlatformStatus: null, nativeSuiteReadiness: "", containerRuntimeReadiness: "", llamaRuntimeReadiness: "" });
  vm.runInContext(section("function renderDesktopReadiness(", "function parseDesktopReadinessOutput("), page);
  const look = (answer, state) => { Object.assign(page, state); page.renderDesktopReadiness({ status: "ok", llama_cpp_runtime: answer }); return page.llamaRuntimeAvailable; };
  assert.equal(look("missing", { llamaRuntimeRead: true, llamaRuntimeAvailable: true }), true);
  assert.match(page.containerRuntimeReadiness, /Native runtime checks can continue/);
  assert.equal(look("missing", { llamaRuntimeRead: false, llamaRuntimeAvailable: true }), false);
  assert.equal(look("available", { llamaRuntimeRead: true, llamaRuntimeAvailable: false }), true);
});
test("starting to listen twice at once starts one listener, and a failed start can be tried again", async () => {
  let started = 0, fail = null;
  const page = vm.createContext({
    childProcess: null, listenerStarting: false, listenerEnded: "", listenerTrouble: "", removingConnection: false, closingForUpdate: false, HUB_AWAY: "", pairingAuthFailure: null,
    llamaRuntimeAvailable: true, engineFailure: "",
    userSafeStartFailure: () => "why", listeningEnded: (how) => { page.listenerEnded = how; },
    setStatus: () => {}, appendLog: () => {}, renderRunnerButtons: () => {}, renderPrimaryReadiness: () => {}, setHubReached: () => {}, applyHubAuthenticationFailure: () => false, hubTrouble: () => "",
    beginListening: () => new Promise((resolve, reject) => { started += 1; fail = reject; }),
  });
  vm.runInContext(section("async function startRunner(", "\n}\n") + "\n}", page);
  const first = page.startRunner();
  await page.startRunner();
  assert.equal(started, 1);
  fail(new Error("no"));
  await assert.rejects(first);
  assert.equal(page.listenerEnded, "start");
  assert.equal(page.listenerTrouble, "why");
  page.startRunner().catch(() => {});
  assert.equal(started, 2);
  assert.equal(page.listenerTrouble, "");
  // llama.cpp that is not there is said in its own words, which go when it is there.
  page.llamaRuntimeAvailable = false;
  page.engineFailure = "no download";
  const third = [page.listenerEnded, page.listenerTrouble];
  fail(new Error("no engine"));
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual([page.listenerEnded, page.listenerTrouble], third);
  // Not while the connection it would use is being removed.
  page.listenerStarting = false;
  page.removingConnection = true;
  await page.startRunner();
  // And not while an update that closes the app is being installed.
  Object.assign(page, { removingConnection: false, closingForUpdate: true });
  await page.startRunner();
  assert.equal(started, 2);
});
test("what connecting says is read out", () => {
  const views = readFileSync(new URL("./desktopViews.js", import.meta.url), "utf8");
  assert.match(views, /<[^>]*data-pair-state[^>]*role="status"/);
});
test("a control that was just hidden or switched off has lost the keyboard", () => {
  const body = {};
  const on = (...states) => ({ matches: (selector) => selector.split(", ").some((part) => states.includes(part)) });
  const lost = (activeElement) => vm.runInNewContext(`(${section("const focusLost = ", ";\n").slice("const focusLost = ".length)})()`, { document: { body, activeElement } });
  assert.equal(lost(body), true);
  assert.equal(lost(on(":disabled")), true);
  // The browser of the Mac app says for a moment that a hidden control still has it.
  assert.equal(lost(on("[hidden]")), true);
  assert.equal(lost(on("[hidden] *")), true);
  assert.equal(lost(on()), false);
});
test("while an update is installed no local check begins, no panel offers to listen, and each says why", async () => {
  const said = [], spoken = {}, page = vm.createContext({
    closingForUpdate: true, nativeFirstRunBusy: false, observedRuntimeStatus: spoken, firstRunStatus: { set textContent(words) { said.push(words); } },
    observedRuntimeEndpointInput: { value: "http://127.0.0.1:8000/v1" }, readFirstRunModelPath: () => { throw new Error("it began"); },
  });
  vm.runInContext([section("const heldBack =", "\n"), section("async function runNativeFirstRun() {", "const runtimePath = readFirstRunRuntimePath();") + "}", section("async function runObservedRuntimeCheck() {", "  if (!endpoint) {") + '  throw new Error("it began"); }'].join("\n"), page);
  await page.runNativeFirstRun();
  assert.match(said.join(), /^Not started, because an update was being installed\. Try again if Runner is still open\.$/);
  await assert.rejects(page.runObservedRuntimeCheck(), /an update was being installed/);
  assert.match(spoken.textContent, /an update was being installed/);
  page.closingForUpdate = false;
  await assert.rejects(page.runNativeFirstRun(), /it began/);
  await assert.rejects(page.runObservedRuntimeCheck(), /it began/);
  const button = {}, panel = vm.createContext({
    closingForUpdate: false, childProcess: null, listenerStarting: false, removingConnection: false, resetPairingButtons: [], assignmentStartListeningButton: button, assignmentDismissButton: null,
    assignmentPanel: { dataset: { state: "waiting-for-listener" } }, document: { querySelector: () => null }, isTauriRuntime: () => true, nothingSaved: () => false, setRunnerButtonsDisabled() {},
    connecting: () => false, canListen: () => true, listenerStopping: () => false, stoppedRunOnScreen: () => false, assignmentOnScreen: () => true,
  });
  vm.runInContext(section("function renderRunnerButtons() {", "  // A run that came through a Hub link keeps") + "}", panel);
  panel.renderRunnerButtons();
  assert.equal(button.hidden, false);
  panel.closingForUpdate = true;
  panel.renderRunnerButtons();
  assert.equal(button.hidden, true);
});
test("the name that Hub gave is remembered for its own connection only", () => {
  let kept = "r|u\nKitchen Mac";
  const page = vm.createContext({ window: { localStorage: { getItem: () => kept } }, MACHINE_NAME_STORAGE_KEY: "", desktopConnectionKey: "r|u" });
  vm.runInContext(section("const nameFromHub =", "};") + "}; name = nameFromHub;", page);
  assert.equal(page.name(), "Kitchen Mac");
  page.desktopConnectionKey = "r2|u";
  assert.equal(page.name(), "");
  for (kept of [null, "", "\nx"]) { page.desktopConnectionKey = ""; assert.equal(page.name(), ""); }
});
test("the update waits for its yes, and then also stops a listener that was just being started", async () => {
  for (const yes of [false, true]) {
    let begun;
    const calls = [], page = vm.createContext({
      indexRunning: () => false, indexWorker: { pause: async () => { calls.push("pause"); } },
      childProcess: null, listenerStarting: true, listenerSpawn: new Promise((resolve) => { begun = resolve; }), pageState: () => ({}), updateStatus: {}, setUpdateStatus() {},
      askKnowingListener: async () => { calls.push("question"); return yes; }, stopListening: async () => { calls.push("stop"); page.childProcess = null; },
    });
    vm.runInContext(section("async function endsWorkForUpdate(", "async function relaunchAfterUpdate("), page);
    const answer = page.endsWorkForUpdate("Install", () => calls.push("yes"));
    await new Promise(setImmediate);
    page.childProcess = {};
    begun();
    assert.equal(await answer, yes);
    assert.deepEqual(calls, yes ? ["question", "yes", "stop", "pause"] : ["question"]);
  }
});
test("an index worker that only waits ends before a restart too, without a question, and a run is named in the question", async () => {
  const calls = [], page = vm.createContext({
    indexRunning: () => false, indexWorker: { pause: async () => { calls.push("pause"); } }, childProcess: null, listenerStarting: false, listenerSpawn: null, pageState: () => ({}),
    updateStatus: {}, setUpdateStatus() {}, askFirst: async (question) => { calls.push(question.message); return true; },
  });
  vm.runInContext([section("async function endsWorkForUpdate(", "async function relaunchAfterUpdate("), section("async function askKnowingListener(", "// One change at a time")].join("\n"), page);
  assert.equal(await page.endsWorkForUpdate("Relaunch"), true);
  assert.deepEqual(calls.splice(0), ["pause"]);
  page.indexRunning = () => true;
  assert.equal(await page.endsWorkForUpdate("Relaunch"), true);
  assert.match(calls[0], /capability index run stops and goes back to the queue/);
  assert.equal(calls[1], "pause");
  // One that does not stop keeps the app open.
  page.indexWorker.pause = async () => { throw "The capability index run has not stopped yet."; };
  await assert.rejects(async () => { try { await page.endsWorkForUpdate("Relaunch"); } catch (words) { throw new Error(words); } }, /has not stopped yet/);
});
test("the native side says which connection a listener began with, also when it has only just begun", () => {
  const native = readFileSync(new URL("../src-tauri/src/listener.rs", import.meta.url), "utf8");
  assert.match(native, /"status": "started",\s+"pid": pid,\s+"connection": connection,/);
});
