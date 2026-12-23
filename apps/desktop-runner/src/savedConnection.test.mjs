import test from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import { readFileSync } from "node:fs";
import { createLatestRead } from "./latestRead.js";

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
function app(saved, { read = true, refused = false, yes = false, listening = false, begins = false } = {}) {
  const calls = [], questions = [], noop = () => {};
  const page = vm.createContext({
    createLatestRead, tokenState: {}, pairState: {}, pairingReadinessStatus: null, pairingAuthFailure: refused ? { invalid: true } : null,
    codePairing: false, devicePairingCompleting: false, devicePairingStatus: "", browserPairing: null, childProcess: listening ? {} : null, removingConnection: false, connectionChange: null, listenerSpawn: null, connectionLabel: "",
    pairedForUi: () => page.savedTokenAvailable && page.runnerProfileAvailable, stopListening: async () => { calls.push("stop"); page.childProcess = null; },
    focusLost: () => false, focusPairState: noop, showConnection: noop, dismissRun: noop, stoppedRunOnScreen: () => false, renderAssignmentIdle: noop, clearFirstRunHandoff: noop, connectingFailure: String,
    savedTokenAvailable: false, runnerProfileAvailable: false, hubConnectionVerified: false, listenerEnded: "", currentAssignmentPhase: "",
    form: { elements: { pairCode: { value: "IGRP-1" }, runnerLabel: { value: "" } } }, window: { localStorage: { setItem: noop } }, API_URL_STORAGE_KEY: "", readApiUrl: () => "u",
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
    section('let pairingRead = "pending"', "let desktopActivity"), section("function updateTokenState()", "function setStatus("),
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
  // A whole one is left to the native side, which refuses a second one.
  assert.deepEqual(await pressed(SAVED.whole), ["begin"]);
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
    Object.assign(page, { listenerStarting: false, pageState: () => state, setUpdateStatus: (words) => calls.push(words), relaunch: async () => calls.push("relaunch") });
    if (!stops) page.stopListening = async () => { throw new Error("still there"); };
    vm.runInContext(section("// The last step of an update closes the app", "function renderRunnerCliVersion(").replace(/const \{ relaunch \} = await import\([^)]*\);/, ""), page);
    await page.relaunchAfterUpdate();
    return calls;
  };
  assert.deepEqual(await relaunched({}), ["relaunch"]);
  assert.deepEqual(await relaunched({ listening: true }), ["question"]);
  assert.deepEqual(await relaunched({ listening: true, yes: true }), ["question", "stop", "relaunch"]);
  assert.deepEqual(await relaunched({ state: { privateRunning: true } }), ["question"]);
  const stuck = await relaunched({ listening: true, yes: true, stops: false });
  assert.match(stuck[1], /^Listening did not stop, so Runner stays open/);
  assert.equal(stuck.length, 2);
});
test("starting to listen twice at once starts one listener, and a failed start can be tried again", async () => {
  let started = 0, fail = null;
  const page = vm.createContext({
    childProcess: null, listenerStarting: false, listenerEnded: "", listenerTrouble: "", removingConnection: false, HUB_AWAY: "", pairingAuthFailure: null,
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
