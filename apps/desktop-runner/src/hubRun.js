import { hubRunState, isTerminalHandoffStatus } from "./desktopHelpers.js";

// What Hub last said about the run saved on this machine, and the one way to ask.
//
// Answers take time, and the saved run can change while one is on its way: a
// second run is handed over, or this one is queued again. An answer is applied
// only to the run, and the moment, it was asked about. Applied late to whatever
// is saved by then, a "completed" about the last run would erase the next one.
//
// ask(runId)       resolves to Hub's answer, or undefined where Hub cannot be asked
// currentRunId()   the run saved now, or ""
// onTerminal(...)  the saved run is over: clear it
// onChange()       something this module says has changed
export function createHubRun({ ask, currentRunId, onTerminal, onChange }) {
  let run = { runId: "", state: "" };
  let marks = 0;
  const mark = (next) => {
    marks += 1;
    run = next;
  };

  async function check(options = {}) {
    const runId = currentRunId();
    if (!runId) return null;
    const asked = marks;
    let answer;
    try {
      answer = await ask(runId);
    } catch (error) {
      // An earlier answer may no longer hold, and nothing here can say.
      if (currentRunId() === runId && marks === asked) {
        run = { runId, state: "failed" };
        onChange();
      }
      throw error;
    }
    if (answer === undefined) return null;
    // The answer is about another run, or about this one before it was queued again. Ask again.
    if (currentRunId() !== runId || marks !== asked) return check(options);
    run = { runId, state: hubRunState(runId, answer) };
    if (answer?.run_id === runId && (answer.terminal === true || isTerminalHandoffStatus(answer.status))) {
      onTerminal(runId, String(answer.status || "finished").toLowerCase(), options);
      return { ...answer, stale_handoff_cleared: true };
    }
    onChange();
    return answer;
  }

  return {
    check,
    // Hub's last word on this run, "" while there is none. See savedRunPanel for the values.
    state: (runId) => (runId && run.runId === runId ? run.state : ""),
    // Hub accepted a request to queue this run again.
    queued: (runId) => mark({ runId, state: "queued" }),
    // Hub told this machine there is nothing for it to claim.
    nothingToClaim() {
      if (run.state === "queued") mark({ ...run, state: "none" });
    },
    clear: () => mark({ runId: "", state: "" }),
  };
}
