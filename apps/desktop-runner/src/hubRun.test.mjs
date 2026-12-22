import assert from "node:assert/strict";
import test from "node:test";
import { createHubRun } from "./hubRun.js";

// One saved run, a Hub whose answers arrive when the test says, and a log of what the app was told.
function setup(saved = "run_a") {
  const app = { saved, asked: [], log: [] };
  const pending = [];
  const hub = createHubRun({
    currentRunId: () => app.saved,
    ask: (runId) => new Promise((resolve, reject) => {
      app.asked.push(runId);
      pending.push({ runId, resolve, reject });
    }),
    onTerminal: (runId, status, options) => {
      app.log.push(["over", runId, status, options]);
      app.saved = "";
    },
    onChange: () => app.log.push(["changed", hub.state(app.saved)]),
  });
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  const answer = async (runId, status, extra = {}) => {
    const at = pending.findIndex((item) => item.runId === runId);
    pending.splice(at, 1)[0].resolve({ run_id: runId, status, ...extra });
    await settle();
  };
  const fail = async (runId) => {
    const at = pending.findIndex((item) => item.runId === runId);
    pending.splice(at, 1)[0].reject(new Error("offline"));
    await settle();
  };
  return { app, hub, answer, fail };
}

test("Hub's answer about the saved run is kept, and only for that run", async () => {
  for (const [status, state] of [["awaiting_execution", "queued"], ["running", "running"], ["paused", "held"], ["odd", "unknown"]]) {
    const { app, hub, answer } = setup();
    assert.equal(hub.state("run_a"), "");
    const check = hub.check();
    await answer("run_a", status);
    assert.equal((await check).status, status);
    assert.equal(hub.state("run_a"), state);
    assert.equal(hub.state("run_b"), "");
    assert.equal(hub.state(""), "");
    assert.deepEqual(app.log, [["changed", state]]);
  }
});

test("a late answer about the last run never touches the one handed over since", async () => {
  // "completed" is the harmful one: applied to run B it would clear a run that has only just arrived.
  for (const late of ["completed", "failed", "cancelled", "paused", "awaiting_execution"]) {
    const { app, hub, answer } = setup("run_a");
    const first = hub.check();
    app.saved = "run_b";
    const second = hub.check();
    await answer("run_b", "awaiting_execution");
    await answer("run_a", late);
    // The first check goes on to ask about the run that is saved now.
    assert.deepEqual(app.asked, ["run_a", "run_b", "run_b"], late);
    await answer("run_b", "awaiting_execution");
    assert.equal((await first).run_id, "run_b", late);
    assert.equal((await second).run_id, "run_b", late);
    assert.equal(app.saved, "run_b", late);
    assert.equal(hub.state("run_b"), "queued", late);
    assert.equal(app.log.some(([what]) => what === "over"), false, late);
  }
});

test("a late failure about the last run says nothing of the next", async () => {
  const { app, hub, fail, answer } = setup("run_a");
  const first = assert.rejects(hub.check(), /offline/);
  app.saved = "run_b";
  const second = hub.check();
  await answer("run_b", "awaiting_execution");
  await fail("run_a");
  await first;
  await second;
  assert.equal(hub.state("run_b"), "queued");
});

test("an answer asked for before a run was queued again does not undo that", async () => {
  const { app, hub, answer } = setup();
  const check = hub.check();
  hub.queued("run_a");
  await answer("run_a", "failed");
  assert.equal(app.saved, "run_a");
  assert.equal(hub.state("run_a"), "queued");
  await answer("run_a", "awaiting_execution");
  await check;
  assert.equal(hub.state("run_a"), "queued");
  assert.deepEqual(app.asked, ["run_a", "run_a"]);
});

test("a finished run is cleared once, with its status and the caller's options", async () => {
  const { app, hub, answer } = setup();
  const check = hub.check({ preserveTerminalNotice: true });
  await answer("run_a", "Completed");
  assert.equal((await check).stale_handoff_cleared, true);
  assert.deepEqual(app.log, [["over", "run_a", "completed", { preserveTerminalNotice: true }]]);
});

test("a failed check withdraws an earlier answer and reports the failure", async () => {
  const { hub, answer, fail } = setup();
  const first = hub.check();
  await answer("run_a", "awaiting_execution");
  await first;
  const second = assert.rejects(hub.check(), /offline/);
  await fail("run_a");
  await second;
  assert.equal(hub.state("run_a"), "failed");
});

test("being told there is nothing to claim withdraws only a queued answer", async () => {
  const { hub, answer } = setup();
  hub.queued("run_a");
  hub.nothingToClaim();
  assert.equal(hub.state("run_a"), "none");
  const check = hub.check();
  await answer("run_a", "running");
  await check;
  hub.nothingToClaim();
  assert.equal(hub.state("run_a"), "running");
  hub.clear();
  assert.equal(hub.state("run_a"), "");
});

test("with no saved run, or outside the desktop app, nothing is asked or claimed", async () => {
  const { app, hub } = setup("");
  assert.equal(await hub.check(), null);
  assert.deepEqual(app.asked, []);
  let changed = 0;
  const outside = createHubRun({ currentRunId: () => "run_a", ask: async () => undefined, onTerminal: () => assert.fail(), onChange: () => { changed += 1; } });
  assert.equal(await outside.check(), null);
  assert.equal(outside.state("run_a"), "");
  assert.equal(changed, 0);
});
