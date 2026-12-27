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
  // nth: which of the unanswered questions about this run, oldest first.
  const take = (runId, nth) => pending.splice(pending.indexOf(pending.filter((item) => item.runId === runId)[nth]), 1)[0];
  const answer = async (runId, status, nth = 0) => {
    take(runId, nth).resolve({ run_id: runId, status });
    await settle();
  };
  const fail = async (runId, nth = 0) => {
    take(runId, nth).reject(new Error("offline"));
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
    // The first caller gets the answer about the run that is saved now. Nothing is asked twice.
    assert.deepEqual(app.asked, ["run_a", "run_b"], late);
    assert.equal((await first).run_id, "run_b", late);
    assert.equal((await second).run_id, "run_b", late);
    assert.equal(app.saved, "run_b", late);
    assert.equal(hub.state("run_b"), "queued", late);
    assert.equal(app.log.some(([what]) => what === "over"), false, late);
  }
});

test("a late failure about the last run says nothing of the next", async () => {
  const { app, hub, fail, answer } = setup("run_a");
  const first = hub.check();
  app.saved = "run_b";
  const second = hub.check();
  await answer("run_b", "awaiting_execution");
  await fail("run_a");
  assert.equal((await first).run_id, "run_b");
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

test("of two checks on one run, only the last to start counts, whichever is answered first", async () => {
  const states = { awaiting_execution: "queued", running: "running", paused: "held", odd: "unknown" };
  const old = [...Object.keys(states), "completed", "failed", "cancelled", "offline"];
  for (const early of old) {
    for (const late of Object.keys(states)) {
      for (const oldestFirst of [true, false]) {
        const label = `${early}, then ${late}, ${oldestFirst ? "in order" : "out of order"}`;
        const { app, hub, answer, fail } = setup();
        const first = hub.check();
        const second = hub.check();
        const answerFirst = () => (early === "offline" ? fail("run_a", 0) : answer("run_a", early, 0));
        if (oldestFirst) {
          await answerFirst();
          // Overtaken before it was answered: nothing is claimed yet.
          assert.deepEqual(app.log, [], label);
          await answer("run_a", late, 0);
        } else {
          await answer("run_a", late, 1);
          await answerFirst();
        }
        // The overtaken caller cannot act on its own answer: it has the same one.
        assert.equal((await first).status, late, label);
        assert.equal(await first, await second, label);
        assert.equal(app.saved, "run_a", label);
        assert.equal(hub.state("run_a"), states[late], label);
        assert.deepEqual(app.log, [["changed", states[late]]], label);
        assert.deepEqual(app.asked, ["run_a", "run_a"], label);
      }
    }
  }
});

test("a run that ends while two checks overlap is cleared once, and both callers know", async () => {
  for (const nth of [0, 1]) {
    const { app, hub, answer } = setup();
    const first = hub.check({ preserveTerminalNotice: true });
    const second = hub.check();
    if (nth === 0) await answer("run_a", "running", 0);
    await answer("run_a", "completed", nth === 0 ? 0 : 1);
    if (nth === 1) await answer("run_a", "running", 0);
    assert.equal((await first).stale_handoff_cleared, true);
    assert.equal((await second).stale_handoff_cleared, true);
    assert.deepEqual(app.log, [["over", "run_a", "completed", {}]]);
    assert.equal(app.saved, "");
  }
});

test("when the last check fails, an older answer does not stand in for it", async () => {
  for (const nth of [0, 1]) {
    const { app, hub, answer, fail } = setup();
    const first = assert.rejects(hub.check(), /offline/);
    const second = assert.rejects(hub.check(), /offline/);
    if (nth === 0) await answer("run_a", "awaiting_execution", 0);
    await fail("run_a", nth === 0 ? 0 : 1);
    if (nth === 1) await answer("run_a", "completed", 0);
    await first;
    await second;
    assert.equal(hub.state("run_a"), "failed");
    assert.equal(app.saved, "run_a");
  }
});

test("a queued answer from before nothing to claim does not bring the claim back, and polls never ask again", async () => {
  const { app, hub, answer } = setup();
  const check = hub.check();
  for (let poll = 0; poll < 5; poll += 1) hub.nothingToClaim();
  await answer("run_a", "awaiting_execution");
  await check;
  assert.equal(hub.state("run_a"), "none");
  assert.deepEqual(app.asked, ["run_a"]);
  // Any other answer still says something nothing to claim did not.
  for (const [status, state] of [["running", "running"], ["paused", "held"]]) {
    const next = hub.check();
    hub.nothingToClaim();
    await answer("run_a", status);
    await next;
    assert.equal(hub.state("run_a"), state);
  }
  // Asked afterwards, queued means queued.
  const fresh = hub.check();
  await answer("run_a", "awaiting_execution");
  await fresh;
  assert.equal(hub.state("run_a"), "queued");
});

test("queued again while two checks overlap: one more question, and both callers get its answer", async () => {
  const { app, hub, answer } = setup();
  const first = hub.check();
  const second = hub.check();
  hub.queued("run_a");
  await answer("run_a", "failed", 1);
  await answer("run_a", "completed", 0);
  assert.equal(hub.state("run_a"), "queued");
  assert.deepEqual(app.asked, ["run_a", "run_a", "run_a"]);
  await answer("run_a", "running");
  assert.equal((await first).status, "running");
  assert.equal((await second).status, "running");
  assert.equal(hub.state("run_a"), "running");
  assert.equal(app.saved, "run_a");
  assert.equal(app.asked.length, 3);
});

test("a failed lookup from before a run was queued again does not undo that", async () => {
  const { app, hub, fail } = setup();
  const check = assert.rejects(hub.check(), /offline/);
  hub.queued("run_a");
  await fail("run_a");
  await check;
  assert.equal(hub.state("run_a"), "queued");
  assert.deepEqual(app.asked, ["run_a"]);
});
