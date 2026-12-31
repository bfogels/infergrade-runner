import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createIndexJobsController, HOLD_QUESTION, indexJobsState } from "./indexJobs.js";
import { INDEX_FACTS, indexLines, renderIndexCard, renderIndexJobs } from "./settingViews.js";
import { homePresentation, renderHome, renderSettings } from "./desktopViews.js";
import { connectionLines, stopTakes } from "./desktopHelpers.js";

const folder = { path: "/Volumes/E/infergrade", drive: "E", missing: null, free_bytes: 812 * 1024 ** 3 };
const status = (more = {}) => ({ schema_version: "infergrade.desktop_index_jobs.v1", supported: true, taken: true, next_start: false, folder, state: "waiting", line: null, last: null, hold: null, job: null, ...more });
const job = { tier: "Standard", batch: 2, model: "spark-x2.6-4b", benchmark: { number: 2, of: 4, name: "GPQA Diamond" }, answered: { count: 31, of: 50 } };
const held = status({ state: "hold", hold: { pids: [54321, 54322], name: "0123456789abcdef" } });
const card = (state, told = true) => renderIndexCard({ state, told });

function bench(first, { yes = true, picks = "/Volumes/E/infergrade" } = {}) {
  const seen = { writes: [], cleared: [], asked: [], picked: 0, shown: [] };
  const answers = { read: first, write: status(), clear: status() };
  const controller = createIndexJobsController({
    read: async () => answers.read,
    write: async (...args) => { seen.writes.push(args); return answers.write; },
    clear: async (name) => { seen.cleared.push(name); return answers.clear; },
    chooseFolder: async () => { seen.picked += 1; return picks; },
    ask: async (question) => { seen.asked.push(question); return yes; },
    render: (state) => seen.shown.push(state),
  });
  return { controller, seen, answers };
}

test("opening the page only reads, and another folder is saved without a question, also during a run", async () => {
  const { controller, seen } = bench(status({ state: "running", job }), { picks: "/Volumes/F/models" });
  await controller.look();
  assert.deepEqual([seen.writes, seen.cleared, seen.asked, seen.picked], [[], [], [], 0]);
  await controller.choose();
  assert.deepEqual([seen.asked, seen.writes], [[], [["/Volumes/F/models"]]]);
  for (const picks of [null, folder.path]) {
    const none = bench(status(), { picks });
    await none.controller.look();
    await none.controller.choose();
    assert.deepEqual([none.seen.writes, none.seen.shown.at(-1).error], [[], ""]);
  }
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
  assert.deepEqual(yes.seen.cleared, ["0123456789abcdef"]);
  assert.equal(yes.controller.current().state, "waiting");
  assert.match(HOLD_QUESTION([54321, 54322]).message, /processes 54321, 54322 have ended/);
  assert.match(HOLD_QUESTION([7]).message, /process 7 has ended/);
  assert.match(HOLD_QUESTION([]).message, /does not check this for you/);
  // No disk has taken it: there is nothing to end yet, and the page says why.
  const unwritten = status({ state: "hold", hold: { pids: [7], name: null } }), early = bench(unwritten);
  await early.controller.look();
  await early.controller.clearHold();
  assert.deepEqual([early.seen.asked, early.seen.cleared], [[], []]);
  assert.match(renderIndexJobs({ state: unwritten }), /could not write this down yet[^]*data-index-clear hidden/);
  const free = bench(status());
  await free.controller.look();
  await free.controller.clearHold();
  assert.deepEqual([free.seen.asked, free.seen.cleared], [[], []]);
});

test("an answer of another shape and a refused step change nothing that was confirmed", async () => {
  for (const wrong of [null, {}, status({ taken: undefined }), status({ state: "off" }), status({ folder: null }), status({ state: "hold" }), status({ hold: { pids: [], name: null } }), status({ state: "hold", hold: { pids: [7] } }), status({ state: "hold", hold: { pids: [7], name: "x; rm" } }),
    status({ state: "hold", hold: { pids: ["1; rm"], name: null } }), status({ folder: { path: 1 } })]) assert.throws(() => indexJobsState(wrong));
  const { controller, seen, answers } = bench(status(), { picks: "/Volumes/F/models" });
  await controller.look();
  answers.write = {};
  await controller.choose();
  assert.equal(controller.current().state, "waiting");
  assert.ok(seen.shown.at(-1).error);
  await controller.look(); // confirmed again
  assert.equal(seen.shown.at(-1).error, "");
});

test("a look that a press overtook does not bring the older state back", async () => {
  let answer;
  const controller = createIndexJobsController({ read: () => new Promise((resolve) => { answer = resolve; }), write: async () => status({ next_start: true }), chooseFolder: async () => "/Volumes/F/models", render() {} });
  const looking = controller.look();
  await controller.choose();
  answer(status());
  await looking;
  assert.equal(controller.current().next_start, true);
});

test("the page says what runs and how far, and nothing that Runner did not say", () => {
  assert.deepEqual(indexLines(status({ state: "running", job, line: "Loading the model." })),
    ["Running: spark-x2.6-4b · Standard tier · batch 2", "GPQA Diamond, 2 of 4 · 31 of 50 questions answered", "Loading the model."]);
  const early = { tier: null, batch: null, model: null, benchmark: null, answered: null };
  assert.deepEqual(indexLines(status({ state: "running", job: early, line: "Preparing the run." })), ["Running a capability index run", "Preparing the run."]);
  for (const page of [renderIndexJobs({ state: status({ state: "running", job }) }), card(status({ state: "running", job }))]) assert.doesNotMatch(page, /%|progress|minutes left/);
  assert.deepEqual(indexLines(status({ last: "The last run was delivered to your Hub." })).at(-1), "The last run was delivered to your Hub.");
  assert.match(indexLines(status({ state: "running", job, next_start: true })).at(-1), /folder counts from the next time/);
});

test("the page says what is missing, and has no switch", () => {
  const page = renderIndexJobs({ state: status() });
  assert.doesNotMatch(page, /checkbox/);
  assert.match(page, /\/Volumes\/E\/infergrade/);
  assert.match(page, /812 GiB free/);
  for (const fact of INDEX_FACTS) assert.ok(page.includes(fact), fact);
  const away = renderIndexJobs({ state: status({ state: "drive_missing", taken: false, folder: { ...folder, missing: "drive", free_bytes: null } }) });
  assert.match(away, /The drive E is not connected/);
  assert.match(away, /Ordinary benchmarks go on/);
  assert.match(away, /stop and start listening/);
  assert.doesNotMatch(away, /GiB free/);
  const hold = renderIndexJobs({ state: held });
  assert.match(hold, /may still be running on this machine \(process 54321, 54322\)/);
  assert.match(hold, /no job from your Hub, of either kind/);
  assert.match(hold, /data-index-clear  >/);
  assert.match(page, /data-index-clear hidden/);
  assert.match(renderIndexJobs({}), /disabled/);
  assert.doesNotMatch(renderIndexJobs({ state: status({ folder: { ...folder, path: "/Volumes/<img src=x>" } }), error: "<b>" }), /<img|<b>/);
});

test("a folder that went away during a run is said together with what became of the run", () => {
  const last = "The folder for models went away during the last run, so the run went back to the queue.";
  for (const state of ["drive_missing", "folder_missing", "folder_away"]) assert.ok(indexLines(status({ state, last })).includes(last), state);
  assert.match(card(status({ state: "folder_away", last })), /went back to the queue/);
});

test("where the index cannot run the card says so in one line", () => {
  const none = renderIndexJobs({ state: status({ supported: false, taken: false, state: "not_listening" }) });
  assert.match(none, /cannot run the capability index/);
  assert.doesNotMatch(none, /<button|<details/);
  for (const state of ["no_python", "no_build", "not_given"]) {
    assert.equal(indexLines(status({ state })).length, 1);
    assert.match(indexLines(status({ state }))[0], /Ordinary benchmarks go on\.$/);
    assert.equal(card(status({ state }), false), "");
  }
  assert.equal(card(status({ supported: false, state: "waiting" }), false), "");
});

test("Home tells once what these runs do, and then shows a run and what waits for a person", () => {
  for (const state of [status(), status({ state: "running", job })]) {
    const first = card(state, false);
    for (const fact of INDEX_FACTS) assert.ok(first.includes(fact), fact);
    assert.match(first, /data-index-told/);
    assert.doesNotMatch(card(state), /data-index-told|sandbox/);
  }
  for (const state of [undefined, null, status(), status({ state: "next_start" }), status({ state: "not_listening", taken: false })]) assert.equal(card(state), "");
  assert.equal(card(status({ state: "not_listening", taken: false }), false), "");
  // Before the Hub has answered nobody knows whether this account has them, so nothing is told.
  assert.equal(card(status({ state: "asking" }), false), "");
  assert.match(card(held), /On hold/);
  assert.match(card(status({ state: "running", job })), /31 of 50 questions answered/);
  assert.match(card(status({ state: "drive_missing" })), /data-index-settings/);
  assert.match(renderHome({}), /data-slot="index-card"/);
  assert.match(renderSettings({}), /data-slot="index-jobs"/);
  const ready = { paired: true, runtimeAvailable: true, verified: true, listening: true };
  assert.deepEqual([homePresentation({ ...ready, indexRunning: true }).title, homePresentation({ ...ready, indexRunning: true }).target], ["Running", "index"]);
  assert.deepEqual([homePresentation({ ...ready, indexHold: true }).title, homePresentation({ ...ready, indexHold: true }).target], ["Needs attention", "index"]);
  assert.equal(homePresentation(ready).title, "Ready");
});

test("the words about a stop say how long the native side waits", () => {
  assert.match(stopTakes(true), /a minute and a half/);
  assert.match(homePresentation({ stopping: true, indexRunning: true }).sentence, /a minute and a half/);
  assert.match(homePresentation({ stopping: true }).sentence, /half a minute\.$/);
  assert.match(connectionLines({ stopping: true, indexRunning: true })[0], /a minute and a half/);
  const native = readFileSync(new URL("../src-tauri/src/listener.rs", import.meta.url), "utf8");
  assert.match(native, /STOP_WITHIN: Duration = Duration::from_secs\(30\)/);
  assert.match(native, /STOP_AN_INDEX_JOB_WITHIN: Duration = Duration::from_secs\(90\)/);
});

test("the page and the native side agree on states and commands", () => {
  const read = (name) => readFileSync(new URL(name, import.meta.url), "utf8");
  const native = read("../src-tauri/src/index_jobs.rs"), app = read("../src-tauri/src/lib.rs"), page = read("./indexJobs.js"), views = read("./settingViews.js");
  const words = native.slice(native.indexOf("fn state_word"), native.indexOf("fn status(&self"));
  const states = new Set([...words.matchAll(/"([a-z_]+)"/g)].map(([, state]) => state));
  assert.equal(states.size, 16);
  for (const state of states) {
    assert.ok(page.includes(`"${state}"`), state);
    if (!["hold", "running"].includes(state)) assert.ok(views.includes(`  ${state}: "`), state);
  }
  const commands = [...page.matchAll(/call\("(\w+)"/g)].map(([, name]) => name);
  assert.equal(commands.length, 3);
  for (const name of commands) assert.ok(app.includes(`index_jobs::${name},`), name);
});
