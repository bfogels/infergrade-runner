import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createIndexJobsController, HOLD_QUESTION, indexJobsState, ON_QUESTION } from "./indexJobs.js";
import { indexLines, renderIndexCard, renderIndexJobs } from "./settingViews.js";
import { homePresentation, renderHome, renderSettings } from "./desktopViews.js";
import { connectionLines, stopTakes } from "./desktopHelpers.js";

const folder = { path: "/Volumes/E/infergrade", drive: "E", missing: null, free_bytes: 812 * 1024 ** 3 };
const status = (more = {}) => ({ schema_version: "infergrade.desktop_index_jobs.v1", supported: true, on: true, taken: true, next_start: false, folder, state: "waiting", line: null, last: null, hold: null, job: null, ...more });
const job = { tier: "Standard", batch: 2, model: "spark-x2.6-4b", benchmark: { number: 2, of: 4, name: "GPQA Diamond" }, answered: { count: 31, of: 50 } };
const held = status({ state: "hold", hold: { pids: [54321, 54322] } });
const off = status({ on: false, taken: false, folder: null, state: "off" });

function bench(first, { yes = true, picks = "/Volumes/E/infergrade" } = {}) {
  const seen = { writes: [], cleared: [], asked: [], picked: 0, shown: [] };
  const answers = { read: first, write: status(), clear: status() };
  const controller = createIndexJobsController({
    read: async () => answers.read,
    write: async (...args) => { seen.writes.push(args); return answers.write; },
    clear: async (pids) => { seen.cleared.push(pids); return answers.clear; },
    chooseFolder: async () => { seen.picked += 1; return picks; },
    ask: async (question) => { seen.asked.push(question); return yes; },
    render: (state) => seen.shown.push(state),
  });
  return { controller, seen, answers };
}

test("opening the page only reads, and it is switched on only with a folder and a yes to what it means", async () => {
  const { controller, seen } = bench(off);
  await controller.look();
  assert.deepEqual([seen.writes, seen.cleared, seen.asked, seen.picked], [[], [], [], 0]);
  await controller.setOn(true);
  assert.deepEqual(seen.writes, [[true, "/Volumes/E/infergrade"]]);
  assert.match(seen.asked[0].message, /anyone can see them; until then only your account/);
  assert.match(seen.asked[0].message, /into \/Volumes\/E\/infergrade\. One model often takes 2 to 25 GB/);
  assert.match(seen.asked[0].message, /only in Runner's sandbox/);
  for (const how of [{ yes: false }, { picks: null }]) {
    const none = bench(off, how);
    await none.controller.look();
    await none.controller.setOn(true);
    assert.deepEqual(none.seen.writes, []);
    assert.equal(none.controller.current().on, false);
    assert.equal(none.seen.shown.at(-1).error, "");
  }
  // A folder that is still there is not asked for again. One that is gone is.
  for (const [missing, picked] of [[null, 0], ["drive", 1]]) {
    const again = bench(status({ on: false, taken: false, state: "off", folder: { ...folder, missing } }));
    await again.controller.look();
    await again.controller.setOn(true);
    assert.equal(again.seen.picked, picked);
  }
});

test("switching off and another folder stop nothing, so they ask nothing", async () => {
  const { controller, seen } = bench(status({ state: "running", job }), { picks: "/Volumes/F/models" });
  await controller.look();
  await controller.setOn(false);
  await controller.choose();
  assert.deepEqual([seen.asked, seen.writes], [[], [[false, null], [true, "/Volumes/F/models"]]]);
});

test("a hold is ended only after a person says that they checked, for the programs they were shown", async () => {
  const no = bench(held, { yes: false });
  await no.controller.look();
  await no.controller.clearHold();
  assert.deepEqual(no.seen.cleared, []);
  assert.equal(no.controller.current().state, "hold");
  const yes = bench(held);
  await yes.controller.look();
  await yes.controller.clearHold();
  assert.deepEqual(yes.seen.cleared, [[54321, 54322]]);
  assert.equal(yes.controller.current().state, "waiting");
  assert.match(HOLD_QUESTION([54321, 54322]).message, /processes 54321, 54322 have ended/);
  assert.match(HOLD_QUESTION([7]).message, /process 7 has ended/);
  assert.match(HOLD_QUESTION([]).message, /does not check this for you/);
  const free = bench(status());
  await free.controller.look();
  await free.controller.clearHold();
  assert.deepEqual([free.seen.asked, free.seen.cleared], [[], []]);
});

test("an answer of another shape and a refused step change nothing that was confirmed", async () => {
  for (const wrong of [null, {}, status({ on: 1 }), status({ taken: undefined }), status({ state: "elsewhere" }), status({ state: "hold" }), status({ hold: { pids: [] } }),
    status({ state: "hold", hold: { pids: ["1; rm"] } }), status({ folder: { path: 1 } })]) assert.throws(() => indexJobsState(wrong));
  const { controller, seen, answers } = bench(status());
  await controller.look();
  answers.write = {};
  await controller.setOn(false);
  assert.equal(controller.current().on, true);
  assert.ok(seen.shown.at(-1).error);
  await controller.look(); // confirmed again
  assert.equal(seen.shown.at(-1).error, "");
});

test("a look that a press overtook does not bring the older state back", async () => {
  let answer;
  const controller = createIndexJobsController({ read: () => new Promise((resolve) => { answer = resolve; }), write: async (on) => status({ on, state: "off" }), render() {} });
  const looking = controller.look();
  await controller.setOn(false);
  answer(status());
  await looking;
  assert.equal(controller.current().on, false);
});

test("the page says what runs and how far, and nothing that Runner did not say", () => {
  assert.deepEqual(indexLines(status({ state: "running", job, line: "Loading the model." })),
    ["Running: spark-x2.6-4b · Standard tier · batch 2", "GPQA Diamond, 2 of 4 · 31 of 50 questions answered", "Loading the model."]);
  const early = { tier: null, batch: null, model: null, benchmark: null, answered: null };
  assert.deepEqual(indexLines(status({ state: "running", job: early, line: "Preparing the run." })), ["Running a capability index run", "Preparing the run."]);
  for (const page of [renderIndexJobs({ state: status({ state: "running", job }) }), renderIndexCard(status({ state: "running", job }))]) assert.doesNotMatch(page, /%|progress|minutes left/);
  assert.deepEqual(indexLines(status({ last: "The last run was delivered to your Hub." })).at(-1), "The last run was delivered to your Hub.");
  assert.match(indexLines(status({ state: "running", job, on: false, next_start: true })).at(-1), /counts from the next time/);
});

test("the page says what is missing, and what to read before it is switched on", () => {
  const page = renderIndexJobs({ state: off });
  assert.match(page, /anyone can see them; until then only your account can/);
  assert.match(page, /does not delete it/);
  assert.match(page, /only in Runner’s sandbox/);
  assert.match(renderIndexJobs({ state: status() }), /812 GiB free/);
  const away = renderIndexJobs({ state: status({ state: "drive_missing", taken: false, folder: { ...folder, missing: "drive", free_bytes: null } }) });
  assert.match(away, /The drive E is not connected/);
  assert.match(away, /stop and start listening/);
  assert.doesNotMatch(away, /GiB free/);
  assert.match(renderIndexJobs({ state: status({ state: "not_given" }) }), /does not give capability index runs to this account/);
  assert.match(renderIndexJobs({ state: status({ state: "no_python" }) }), /Python 3\.11 to 3\.13/);
  const hold = renderIndexJobs({ state: held });
  assert.match(hold, /may still be running on this machine \(process 54321, 54322\)/);
  assert.match(hold, /no benchmark of any kind/);
  assert.match(hold, /data-index-clear  >/);
  assert.match(renderIndexJobs({ state: status() }), /data-index-clear hidden/);
  assert.doesNotMatch(renderIndexJobs({ state: status({ supported: false }) }), /checkbox/);
  assert.match(renderIndexJobs({}), /disabled/);
  assert.doesNotMatch(renderIndexJobs({ state: status({ folder: { ...folder, path: "/Volumes/<img src=x>" } }), error: "<b>" }), /<img|<b>/);
});

test("Home shows a run and what waits for a person, and nothing else", () => {
  for (const state of [undefined, null, status(), off, status({ state: "not_given" }), status({ state: "next_start" }), status({ on: false, state: "drive_missing" })]) assert.equal(renderIndexCard(state), "");
  assert.match(renderIndexCard(held), /On hold/);
  assert.match(renderIndexCard({ ...held, on: false }), /On hold/);
  assert.match(renderIndexCard(status({ state: "running", job })), /31 of 50 questions answered/);
  assert.match(renderIndexCard(status({ state: "drive_missing" })), /data-index-settings/);
  assert.match(renderHome({}), /data-slot="index-card"/);
  assert.match(renderSettings({}), /data-slot="index-jobs"/);
  const ready = { paired: true, runtimeAvailable: true, verified: true, listening: true };
  assert.deepEqual([homePresentation({ ...ready, indexRunning: true }).title, homePresentation({ ...ready, indexRunning: true }).target], ["Running", "index"]);
  assert.deepEqual([homePresentation({ ...ready, indexHold: true }).title, homePresentation({ ...ready, indexHold: true }).target], ["Needs attention", "index"]);
  assert.equal(homePresentation(ready).title, "Ready");
});

test("the words about a stop say how long the native side waits", () => {
  assert.match(stopTakes(true), /a minute and a half/);
  assert.match(homePresentation({ stopping: true, indexTaken: true }).sentence, /a minute and a half/);
  assert.match(homePresentation({ stopping: true }).sentence, /half a minute\.$/);
  assert.match(connectionLines({ stopping: true, indexTaken: true })[0], /a minute and a half/);
  const native = readFileSync(new URL("../src-tauri/src/listener.rs", import.meta.url), "utf8");
  assert.match(native, /STOP_WITHIN: Duration = Duration::from_secs\(30\)/);
  assert.match(native, /STOP_WITH_INDEX_JOBS_WITHIN: Duration = Duration::from_secs\(90\)/);
});

test("the page and the native side agree on states and commands", () => {
  const read = (name) => readFileSync(new URL(name, import.meta.url), "utf8");
  const native = read("../src-tauri/src/index_jobs.rs"), app = read("../src-tauri/src/lib.rs"), page = read("./indexJobs.js"), views = read("./settingViews.js");
  const words = native.slice(native.indexOf("fn state_word"), native.indexOf("fn status(&self"));
  const states = new Set([...words.matchAll(/"([a-z_]+)"/g)].map(([, state]) => state));
  assert.equal(states.size, 16);
  for (const state of states) {
    assert.ok(page.includes(`"${state}"`), state);
    if (!["off", "hold", "running"].includes(state)) assert.ok(views.includes(`  ${state}: "`), state);
  }
  assert.ok(ON_QUESTION("/x").message && HOLD_QUESTION([]).title.endsWith("?"));
  const commands = [...page.matchAll(/call\("(\w+)"/g)].map(([, name]) => name);
  assert.equal(commands.length, 3);
  for (const name of commands) assert.ok(app.includes(`index_jobs::${name},`), name);
});
