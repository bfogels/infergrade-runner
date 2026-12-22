// Asks before something is stopped or deleted, and waits for the answer.
// In the app, the dialog plugin replaces window.confirm with a function that answers
// later, so a plain test of window.confirm always counts as yes. Use this instead.
import { holdChecks } from "./ownChecks.js";

let asking = false;

export async function nativeQuestion({ title, message, yes }, show) {
  const answer = await show(message, { title, kind: "warning", buttons: { ok: yes, cancel: "Cancel" } });
  // A system that cannot use the given label answers "Ok" for the same button.
  return answer === yes || answer === "Ok";
}

async function showQuestion(question) {
  // The plain browser preview has no native dialogs.
  if (!("__TAURI_INTERNALS__" in window)) return window.confirm(`${question.title}\n\n${question.message}`);
  const dialog = await import("@tauri-apps/plugin-dialog");
  return nativeQuestion(question, dialog.message);
}

// True only for a clear yes. While one question is open, another press does nothing.
// The app's own checks wait too: closing the question starts them, just before the answer is used.
export async function askFirst(question, show = showQuestion, hold = holdChecks) {
  if (asking) return false;
  asking = true;
  const release = hold();
  try {
    return await show(question) === true;
  } catch {
    throw Object.assign(new Error("Runner could not ask you to confirm, so nothing was changed. Try again."), { unasked: true });
  } finally {
    asking = false;
    // Whoever asked acts on the answer first.
    setTimeout(release);
  }
}
