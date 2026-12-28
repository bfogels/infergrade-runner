import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createIndexWorkerController, HOLD_QUESTION, indexWorkerState } from "./indexWorker.js";
import { indexWorkerLines, renderIndexNotice, renderIndexWorker } from "./settingViews.js";
import { renderHome, renderSettings } from "./desktopViews.js";

const folder = { path: "/Volumes/E/infergrade", drive: "E", missing: null, free_bytes: 812 * 1024 ** 3 };
const status = (more = {}) => ({ schema_version: "infergrade.desktop_index_worker.v1", supported: true, on: true, folder, state: "waiting", line: null, last: null, busy: null, hold: null, job: null, ...more });
const job = { tier: "quick", batch: 2, model: "spark-x2.6-4b", benchmark: { number: 2, of: 4, name: "GPQA Diamond" }, answered: { count: 31, of: 50 } };
const held = status({ state: "hold", hold: { pids: [54321, 54322] } });

function bench(first, { yes = true, picks = "/Volumes/E/infergrade" } = {}) {
  const seen = { writes: [], cleared: [], asked: [], retries: 0, picked: 0, shown: [] };
  const answers = { read: first, write: status(), clear: status(), retry: status() };
  const controller = createIndexWorkerController({
    read: async () => answers.read,
    write: async (...args) => { seen.writes.push(args); return answers.write; },
    retry: async () => { seen.retries += 1; return answers.retry; },
    clear: async (pids) => { seen.cleared.push(pids); return answers.clear; },
    chooseFolder: async () => { seen.picked += 1; return picks; },
    ask: async (question) => { seen.asked.push(question); return yes; },
    render: (state) => seen.shown.push(state),
  });
  return { controller, seen, answers };
}

test("opening the page only reads, and the switch asks for a folder before it is on", async () => {
  const off = status({ on: false, folder: null, state: "off" });
  const { controller, seen } = bench(off);
  await controller.look();
  assert.deepEqual([seen.writes, seen.cleared, seen.retries, seen.picked], [[], [], 0, 0]);
  await controller.setOn(true);
  assert.deepEqual(seen.writes, [[true, "/Volumes/E/infergrade"]]);
  assert.equal(controller.current().on, true);
  const none = bench(off, { picks: null });
  await none.controller.look();
  await none.controller.setOn(true);
  assert.deepEqual(none.seen.writes, []);
  assert.equal(none.controller.current().on, false);
  assert.equal(none.seen.shown.at(-1).error, "");
});

test("a run is stopped only after a yes, by the switch and by another folder", async () => {
  for (const press of [(one) => one.setOn(false), (one) => one.choose()]) {
    const no = bench(status({ state: "running", job }), { yes: false, picks: "/Volumes/F/models" });
    await no.controller.look();
    await press(no.controller);
    assert.equal(no.seen.asked.length, 1);
    assert.match(no.seen.asked[0].message, /goes back to your Hub's queue/);
    assert.deepEqual(no.seen.writes, []);
    const yes = bench(status({ state: "running", job }), { picks: "/Volumes/F/models" });
    await yes.controller.look();
    await press(yes.controller);
    assert.equal(yes.seen.writes.length, 1);
  }
  const idle = bench(status());
  await idle.controller.look();
  await idle.controller.setOn(false);
  assert.deepEqual([idle.seen.asked.length, idle.seen.writes], [0, [[false, null]]]);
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
  const { title, message } = HOLD_QUESTION([54321, 54322]);
  assert.match(message, /processes 54321, 54322 have ended/);
  assert.match(message, /does not check this for you/);
  assert.match(title, /\?$/);
  assert.match(HOLD_QUESTION([7]).message, /process 7 has ended/);
  assert.doesNotMatch(HOLD_QUESTION([]).message, /process(es)? /);
  // Without a hold there is nothing to clear.
  const free = bench(status());
  await free.controller.look();
  await free.controller.clearHold();
  assert.deepEqual([free.seen.asked, free.seen.cleared], [[], []]);
});

test("an answer of another shape and a refused step change nothing that was confirmed", async () => {
  for (const wrong of [null, {}, status({ on: 1 }), status({ state: "elsewhere" }), status({ state: "hold" }), status({ hold: { pids: [] } }),
    status({ state: "hold", hold: { pids: ["1; rm"] } }), status({ folder: { path: 1 } })]) assert.throws(() => indexWorkerState(wrong));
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
  const shown = [];
  const controller = createIndexWorkerController({ read: () => new Promise((resolve) => { answer = resolve; }), write: async (on) => status({ on, state: "off" }), render: (state) => shown.push(state) });
  const looking = controller.look();
  await controller.setOn(false);
  answer(status());
  await looking;
  assert.equal(controller.current().on, false);
});

test("the page says in plain words what runs, what is missing and what a hold means", () => {
  assert.deepEqual(indexWorkerLines(status({ state: "running", job, line: "Loading the model." })),
    ["Running: spark-x2.6-4b · quick tier · batch 2", "GPQA Diamond, 2 of 4 · 31 of 50 questions answered", "Loading the model."]);
  assert.deepEqual(indexWorkerLines(status({ last: "The last run was delivered to your Hub." })), ["Waiting for a run from your Hub.", "The last run was delivered to your Hub."]);
  const hold = renderIndexWorker({ state: held });
  assert.match(hold, /may still be running on this machine \(process 54321, 54322\)/);
  assert.match(hold, /data-index-clear  >/);
  assert.match(renderIndexWorker({ state: status() }), /data-index-clear hidden/);
  assert.match(renderIndexWorker({ state: status() }), /812 GiB free/);
  const away = renderIndexWorker({ state: status({ state: "drive_missing", folder: { ...folder, missing: "drive", free_bytes: null } }) });
  assert.match(away, /The drive E is not connected/);
  assert.doesNotMatch(away, /GiB free|empty/i);
  const refused = renderIndexWorker({ state: status({ state: "not_switched_on" }) });
  assert.match(refused, /not switched on for your account/);
  assert.match(refused, /data-index-retry  >/);
  assert.doesNotMatch(renderIndexWorker({ state: status({ supported: false }) }), /checkbox/);
  assert.match(renderIndexWorker({}), /disabled/);
  const odd = renderIndexWorker({ state: status({ folder: { ...folder, path: "/Volumes/<img src=x>" } }), error: "<b>" });
  assert.doesNotMatch(odd, /<img|<b>/);
});

test("Home shows only what waits for a person", () => {
  for (const state of [undefined, status(), status({ state: "running", job }), status({ on: false, state: "off" }), status({ on: false, state: "failed" })]) assert.equal(renderIndexNotice(state), "");
  assert.match(renderIndexNotice(held), /On hold/);
  assert.match(renderIndexNotice({ ...held, on: false }), /On hold/);
  assert.match(renderIndexNotice(status({ state: "drive_missing" })), /data-index-settings/);
  assert.match(renderHome({}), /data-slot="index-notice"/);
  assert.match(renderSettings({}), /data-slot="index-worker"/);
});

test("the page and the native side agree on states, commands and the way out before a restart", () => {
  const read = (name) => readFileSync(new URL(name, import.meta.url), "utf8");
  const native = read("../src-tauri/src/index_worker.rs"), app = read("../src-tauri/src/lib.rs"), page = read("./indexWorker.js"), main = read("./main.js");
  const states = native.slice(native.indexOf("fn status(&self)"), native.indexOf("async fn follow"));
  for (const [, state] of states.matchAll(/=> "([a-z_]+)"/g)) if (!["drive", "folder"].includes(state)) assert.ok(page.includes(`"${state}"`), state);
  const commands = [...page.matchAll(/call\("(\w+)"/g)].map(([, name]) => name);
  assert.equal(commands.length, 6);
  for (const name of commands) assert.ok(app.includes(`index_worker::${name},`), name);
  const leaving = main.slice(main.indexOf("async function endsWorkForUpdate"), main.indexOf("async function relaunchAfterUpdate"));
  assert.equal(leaving.match(/indexWorker\?\.pause\(\)/g).length, 2);
});
