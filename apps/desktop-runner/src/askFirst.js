// Asks before something is stopped or deleted, and waits for the answer.
// In the app, the dialog plugin replaces window.confirm with a function that answers
// later, so a plain test of window.confirm always counts as yes. Use this instead.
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
export async function askFirst(question, show = showQuestion) {
  if (asking) return false;
  asking = true;
  try {
    return await show(question) === true;
  } catch {
    throw Object.assign(new Error("Runner could not ask you to confirm, so nothing was changed. Try again."), { unasked: true });
  } finally {
    asking = false;
  }
}
