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
function app(saved, { read = true, refused = false, yes = false } = {}) {
  const calls = [], questions = [], noop = () => {};
  const page = vm.createContext({
    createLatestRead, tokenState: {}, pairState: {}, pairingReadinessStatus: null, pairingAuthFailure: refused ? { invalid: true } : null,
    codePairing: false, devicePairingCompleting: false, devicePairingStatus: "", connectingTrouble: false, browserPairing: null, childProcess: null,
    savedTokenAvailable: false, runnerProfileAvailable: false, hubConnectionVerified: false, listenerEnded: "", currentAssignmentPhase: "",
    form: { elements: { pairCode: { value: "IGRP-1" }, runnerLabel: { value: "" } } }, window: { localStorage: { setItem: noop } }, API_URL_STORAGE_KEY: "", readApiUrl: () => "u",
    isTauriRuntime: () => true, userSafeTokenFailure: () => "unavailable", assignmentStopped: () => false, currentFirstRunUploadRunId: () => "", pairingSummary: String,
    setDesktopConnectionKey: noop, renderLocalReadinessChecklist: noop, renderPrimaryReadiness: noop, renderPairingControls: noop, setHubReached: noop, setStatus: noop, sayPairing: noop, appendLog: noop,
    showDesktopPage: noop, openExternalUrl: noop, listenAfterConnecting: async () => {},
    connecting: () => page.codePairing || page.devicePairingCompleting,
    devicePairingController: () => ({ isActive: () => false, start: async () => { calls.push("begin"); } }),
    askFirst: async (question) => { questions.push(question); calls.push("question"); return yes; },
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
  // One that may work is left to the native side, which refuses a second one.
  assert.deepEqual(await pressed(SAVED.whole), ["begin"]);
  assert.deepEqual(await pressed(SAVED.whole, { read: false }), ["begin"]);
  assert.deepEqual(await pressed(SAVED.nothing), ["begin"]);
  assert.deepEqual(await pressed(SAVED["token only"]), ["question"]);
  assert.deepEqual(await pressed(SAVED["token only"], { yes: true }), ["question", "reset_runner_pairing", "begin"]);
  for (const read of [true, false]) {
    assert.deepEqual(await pressed(SAVED.whole, { refused: true, read }), ["question"]);
    assert.deepEqual(await pressed(SAVED.whole, { refused: true, read, yes: true }), ["question", "reset_runner_pairing", "begin"]);
  }
});
test("starting to listen twice at once starts one listener, and a failed start can be tried again", async () => {
  let started = 0, fail = null;
  const page = vm.createContext({
    childProcess: null, listenerStarting: false, listenerEnded: "", connectingTrouble: false, HUB_AWAY: "", pairingAuthFailure: null,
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
  page.startRunner();
  assert.equal(started, 2);
});
test("what connecting says is read out", () => {
  const views = readFileSync(new URL("./desktopViews.js", import.meta.url), "utf8");
  assert.match(views, /<[^>]*data-pair-state[^>]*role="status"/);
});
