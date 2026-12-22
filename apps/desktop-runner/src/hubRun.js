import { hubRunState, isTerminalHandoffStatus } from "./desktopHelpers.js";

// What Hub last said about the run saved on this machine, and the one way to ask.
//
// Answers take time, and can arrive out of order. While one is on its way a
// second run may be handed over, this one may be queued again, or the same
// question may be asked anew by another link or by Start listening. So:
//
// - Only the check that started last may change anything. A caller whose check
//   was overtaken gets the last check's outcome, never its own old answer, so
//   it cannot act on one either.
// - An answer asked for before the run was queued again, or about a run no
//   longer saved, is dropped and the question asked once more.
// - "Nothing to claim" is news on every poll of an idle listener. It outranks
//   a "queued" asked for before it, but never asks again: against a slow Hub
//   that would not end.
//
// ask(runId)       resolves to Hub's answer, or undefined where Hub cannot be asked
// currentRunId()   the run saved now, or ""
// onTerminal(...)  the saved run is over: clear it
// onChange()       something this module says has changed
export function createHubRun({ ask, currentRunId, onTerminal, onChange }) {
  let run = { runId: "", state: "" };
  let last = null;
  let changes = 0;
  let idles = 0;

  function check(options = {}) {
    const runId = currentRunId();
    if (!runId) return Promise.resolve(null);
    const own = {};
    last = own;
    own.outcome = settle(own, runId, options);
    return own.outcome;
  }

  async function settle(own, runId, options) {
    const before = { changes, idles };
    const current = () => currentRunId() === runId && changes === before.changes;
    let answer;
    try {
      answer = await ask(runId);
    } catch (error) {
      if (last !== own) return last.outcome;
      // An earlier answer may no longer hold, and nothing here can say.
      if (current()) {
        run = { runId, state: "failed" };
        onChange();
      }
      throw error;
    }
    if (last !== own) return last.outcome;
    if (answer === undefined) return null;
    if (!current()) return check(options);
    const state = hubRunState(runId, answer);
    run = { runId, state: state === "queued" && idles !== before.idles ? "none" : state };
    if (answer?.run_id === runId && (answer.terminal === true || isTerminalHandoffStatus(answer.status))) {
      onTerminal(runId, String(answer.status || "finished").toLowerCase(), options);
      return { ...answer, stale_handoff_cleared: true };
    }
    onChange();
    return answer;
  }

  const change = (next) => {
    changes += 1;
    run = next;
  };

  return {
    check,
    // Hub's last word on this run, "" while there is none. See savedRunPanel for the values.
    state: (runId) => (runId && run.runId === runId ? run.state : ""),
    // Hub accepted a request to queue this run again.
    queued: (runId) => change({ runId, state: "queued" }),
    // Hub told this machine there is nothing for it to claim.
    nothingToClaim() {
      idles += 1;
      if (run.state === "queued") run = { ...run, state: "none" };
    },
    clear: () => change({ runId: "", state: "" }),
  };
}
