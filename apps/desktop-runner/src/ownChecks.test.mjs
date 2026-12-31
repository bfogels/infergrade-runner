import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";

import { askFirst } from "./askFirst.js";
import { createTurns, holdChecks } from "./ownChecks.js";

const settle = () => new Promise((resolve) => setTimeout(resolve, 5));

// The native side as it is: a deletion is refused while anything runs, and nothing starts during one.
function runner() {
  const log = [], open = [];
  let active = 0, deleting = false;
  const deletes = (command, args) => command === "clear_desktop_model_cache" || args?.trimOldest === true;
  const invoke = (command, args) => {
    const alone = deletes(command, args), name = args?.args?.[0] || command;
    if (alone ? active : deleting) { log.push("refused " + name); return Promise.reject(new Error("refused " + name)); }
    log.push(name);
    if (alone) deleting = true; else active += 1;
    return new Promise((resolve, reject) => {
      const over = (how) => () => { if (alone) deleting = false; else active -= 1; how(name); };
      open.push({ name, finish: over(resolve), fail: over(reject) });
    });
  };
  const end = (name, how = "finish") => open.splice(open.findIndex((one) => one.name === name), 1)[0][how]();
  return { invoke, log, end };
}

const CHECKS = [["desktop_model_cache_status"], ["desktop_storage_status"], ["desktop_admission_status"], ["desktop_gpu_status"],
  ["desktop_startup_status"], ["desktop_private_benchmark_history"], ["desktop_sidecar_diagnostic", { args: ["desktop-readiness"] }]];
const DELETIONS = [["clear_desktop_model_cache"], ["clear_desktop_model_cache", { artifactId: "a" }], ["set_desktop_download_limit", { limitGb: 25, trimOldest: true }]];

for (const deletion of DELETIONS) test(`${deletion[0]} ${JSON.stringify(deletion[1] || {})} waits for the app's own checks, and later checks wait for it`, async () => {
  for (const [command, args] of CHECKS) {
    const { invoke, log, end } = runner(), call = createTurns().inTurn(invoke), name = args?.args[0] || command;
    const before = call(command, args), gone = call(...deletion), after = call(command, args);
    await settle();
    assert.deepEqual(log, [name]);
    end(name);
    await before; await settle();
    assert.deepEqual(log, [name, deletion[0]]);
    end(deletion[0]);
    assert.equal(await gone, deletion[0]);
    await settle();
    assert.deepEqual(log, [name, deletion[0], name]);
    end(name);
    await after;
  }
});

test("a check that fails does not stop the deletion, and a deletion that fails lets the checks go on", async () => {
  const { invoke, log, end } = runner(), call = createTurns().inTurn(invoke);
  const before = call("desktop_storage_status"), gone = call("clear_desktop_model_cache"), after = call("desktop_storage_status");
  end("desktop_storage_status", "fail");
  await assert.rejects(before);
  await settle();
  end("clear_desktop_model_cache", "fail");
  await assert.rejects(gone);
  await settle();
  assert.deepEqual(log, ["desktop_storage_status", "clear_desktop_model_cache", "desktop_storage_status"]);
  end("desktop_storage_status");
  await after;
});

test("work the reader started is not waited for, so the deletion is refused at once", async () => {
  for (const work of [["start_runner_listener"], ["download_starter_gguf"], ["install_managed_llama_cpp_runtime"], ["start_desktop_private_benchmark"], ["desktop_sidecar_diagnostic", { args: ["desktop-self-test"] }]]) {
    const { invoke, log, end } = runner(), call = createTurns().inTurn(invoke), name = work[1]?.args[0] || work[0];
    const running = call(...work);
    await assert.rejects(call("clear_desktop_model_cache"), /refused/);
    assert.deepEqual(log, [name, "refused clear_desktop_model_cache"]);
    // Nothing stays held afterwards.
    const check = call("desktop_storage_status");
    await settle();
    end("desktop_storage_status"); end(name);
    await check; await running;
  }
});

test("a new limit that deletes nothing waits for nobody", async () => {
  const { invoke, log, end } = runner(), call = createTurns().inTurn(invoke);
  const check = call("desktop_storage_status"), limit = call("set_desktop_download_limit", { limitGb: 200, trimOldest: false });
  assert.deepEqual(log, ["desktop_storage_status", "set_desktop_download_limit"]);
  end("desktop_storage_status"); end("set_desktop_download_limit");
  await Promise.all([check, limit]);
});

test("a check that hangs does not hold a deletion for ever: the native guard decides", async () => {
  const { invoke, log } = runner(), call = createTurns(20).inTurn(invoke);
  call("desktop_storage_status");
  await assert.rejects(call("clear_desktop_model_cache"), /refused/);
  assert.deepEqual(log, ["desktop_storage_status", "refused clear_desktop_model_cache"]);
});

test("checks wait while a question is open, and let the deletion that follows a yes go first", async () => {
  for (const [answer, order] of [[true, ["clear_desktop_model_cache", "desktop_storage_status"]], [false, ["desktop_storage_status"]]]) {
    const { invoke, log, end } = runner(), turns = createTurns(), call = turns.inTurn(invoke);
    let reply;
    const act = askFirst({ title: "?", message: "", yes: "Delete" }, () => new Promise((resolve) => { reply = resolve; }), turns.hold)
      .then((yes) => yes && call("clear_desktop_model_cache"));
    await settle();
    // The window has the focus again before the answer is known.
    const check = call("desktop_storage_status");
    await settle();
    assert.deepEqual(log, []);
    reply(answer);
    await settle();
    assert.deepEqual(log, order.slice(0, 1));
    if (answer) end("clear_desktop_model_cache");
    await act; await settle();
    assert.deepEqual(log, order);
    end("desktop_storage_status");
    await check;
  }
});

test("a question that cannot be shown lets the checks go on", async () => {
  const { invoke, log, end } = runner(), turns = createTurns(), call = turns.inTurn(invoke);
  await assert.rejects(askFirst({ title: "?", message: "", yes: "Delete" }, async () => { throw new Error("no"); }, turns.hold));
  const check = call("desktop_storage_status");
  await settle();
  assert.deepEqual(log, ["desktop_storage_status"]);
  end("desktop_storage_status");
  await check;
  // The app's own question uses the app's own order.
  assert.equal(typeof holdChecks, "function");
});

// A call that goes round the order would be refused again, or have a deletion refused.
test("every call to the native side keeps the order", () => {
  const folder = new URL("./", import.meta.url), read = (name) => readFileSync(new URL(name, folder), "utf8");
  assert.match(read("main.js"), /tauriInvoke = inTurn\(core\.invoke\);/);
  for (const name of readdirSync(folder).filter((one) => one.endsWith(".js") && one !== "main.js"))
    assert.doesNotMatch(read(name), /@tauri-apps\/api\/core|__TAURI_INTERNALS__\.invoke/, name);
  assert.equal(read("main.js").match(/core\.invoke/g).length, 1);
});

// The list has to follow the native side: a new check that takes the guard would have deletions refused.
test("every short status command that takes the native guard is in the order", () => {
  const folder = new URL("../src-tauri/src/", import.meta.url), listed = readFileSync(new URL("./ownChecks.js", import.meta.url), "utf8");
  const guarded = [];
  for (const name of readdirSync(folder).filter((one) => one.endsWith(".rs"))) {
    const text = readFileSync(new URL(name, folder), "utf8");
    if (!/WorkGuard::begin\(\)/.test(text)) continue;
    for (const [, command] of text.matchAll(/#\[tauri::command\]\s*(?:pub(?:\(crate\))? )?(?:async )?fn (desktop_\w*(?:status|history))\b/g)) guarded.push(command);
  }
  assert.ok(guarded.includes("desktop_storage_status") && guarded.includes("desktop_gpu_status"), String(guarded));
  // These only read what the app already knows, and take no guard.
  const free = ["desktop_background_status", "desktop_notification_status", "desktop_private_benchmark_status", "desktop_hf_credential_status", "desktop_experiment_status", "desktop_index_jobs_status"];
  const experiments = readFileSync(new URL("experiments.rs", folder), "utf8");
  const status = experiments.match(/fn desktop_experiment_status\b[\s\S]*?\n}/)?.[0];
  assert.ok(status, "expected the in-memory experiment status command");
  assert.doesNotMatch(status, /WorkGuard|MaintenanceGuard/);
  const index = readFileSync(new URL("index_jobs.rs", folder), "utf8");
  const looks = [index.match(/fn status_now\b[\s\S]*?\n}/)?.[0], index.match(/fn desktop_index_jobs_status\b[\s\S]*?\n}/)?.[0]];
  for (const look of looks) assert.ok(look && !/WorkGuard|MaintenanceGuard/.test(look), "the look at index jobs only reads");
  for (const command of guarded.filter((one) => !free.includes(one))) assert.ok(listed.includes(`"${command}"`), command);
});
