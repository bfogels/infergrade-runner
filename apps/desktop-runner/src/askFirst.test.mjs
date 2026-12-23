import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";

import { askFirst, nativeQuestion } from "./askFirst.js";

const question = { title: "Stop listening?", message: "A running benchmark is interrupted.", yes: "Stop listening" };

test("nothing happens until the question is answered, and only a clear yes counts", async () => {
  let answer, done = false;
  const asked = askFirst(question, () => new Promise((resolve) => { answer = resolve; })).then((yes) => { done = true; return yes; });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(done, false);
  answer(true);
  assert.equal(await asked, true);
  // A promise, a word or nothing at all is not a yes.
  for (const other of [false, undefined, null, "Cancel", 1, {}]) assert.equal(await askFirst(question, async () => other), false);
});

test("a second press while a question is open asks nothing and does nothing", async () => {
  let answer, shown = 0;
  const show = () => { shown += 1; return new Promise((resolve) => { answer = resolve; }); };
  const first = askFirst(question, show);
  assert.equal(await askFirst(question, show), false);
  assert.equal(shown, 1);
  answer(true);
  assert.equal(await first, true);
  // The next one is asked again.
  assert.equal(await askFirst(question, async () => true), true);
});

test("a question that cannot be shown stops the action, says so, and does not block the next one", async () => {
  await assert.rejects(askFirst(question, async () => { throw "dialog.message not allowed by ACL"; }), (error) => {
    assert.match(error.message, /could not ask you to confirm, so nothing was changed/);
    assert.doesNotMatch(error.message, /ACL/);
    assert.equal(error.unasked, true);
    return true;
  });
  assert.equal(await askFirst(question, async () => true), true);
});

test("the app's own question names the action on its button, and reads the answer of every system", async () => {
  const calls = [];
  const system = (answer) => async (...args) => { calls.push(args); return answer; };
  assert.equal(await nativeQuestion(question, system("Stop listening")), true);
  assert.deepEqual(calls[0], [question.message, { title: "Stop listening?", kind: "warning", buttons: { ok: "Stop listening", cancel: "Cancel" } }]);
  // A system that does not use the given label answers with its own word for the same button.
  assert.equal(await nativeQuestion(question, system("Ok")), true);
  for (const no of ["Cancel", "No", "", undefined]) assert.equal(await nativeQuestion(question, system(no)), false);
});

// In the app the dialog plugin replaces window.confirm with a function that answers later.
// A plain test of it always counts as yes, so nothing but askFirst.js may use it.
test("every question goes through askFirst and is waited for", () => {
  const folder = new URL("./", import.meta.url);
  const sources = readdirSync(folder).filter((name) => name.endsWith(".js"));
  let asked = 0, askedKnowing = 0;
  for (const name of sources) {
    const text = readFileSync(new URL(name, folder), "utf8");
    if (name === "askFirst.js") continue;
    assert.doesNotMatch(text, /\b(?:window|globalThis)\.(?:confirm|alert|prompt)\b/, name);
    assert.doesNotMatch(text, /(?<![\w.$])(?:confirm|alert|prompt)\(/, name);
    for (const [, before] of text.matchAll(/(.{0,14})\baskFirst\(/g)) {
      asked += 1;
      assert.match(before, /await $|=> ?$/, name + " uses askFirst without waiting");
    }
    // This one asks through askFirst, in words that fit whether Runner is listening.
    for (const [, before] of text.matchAll(/(.{0,16})\baskKnowingListener\((?!\{ title, yes \}, message\))/g)) {
      askedKnowing += 1;
      assert.match(before, /await $/, name + " uses askKnowingListener without waiting");
    }
  }
  assert.deepEqual([asked, askedKnowing], [5, 4]);
});

test("the main window may show the question", () => {
  const capability = JSON.parse(readFileSync(new URL("../src-tauri/capabilities/default.json", import.meta.url), "utf8"));
  assert.ok(capability.permissions.includes("dialog:allow-message"));
  // Only what is used: choosing a file and asking.
  assert.deepEqual(capability.permissions.filter((one) => typeof one === "string" && one.startsWith("dialog:")).sort(), ["dialog:allow-message", "dialog:allow-open"]);
});
