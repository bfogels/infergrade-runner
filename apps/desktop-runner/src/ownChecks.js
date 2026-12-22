// Runner deletes downloads only while nothing else uses them, and the app's own short checks count.
// Most of them start whenever the window gets the focus, which it also does when a question closes.
// So a deletion waits for the checks under way, and checks that come later wait for the deletion.
// Work the reader started is not held back or waited for: Runner then refuses to delete, at once.
const CHECKS = new Set([
  "desktop_model_cache_status",
  "desktop_storage_status",
  "desktop_admission_status",
  "desktop_gpu_status",
  "desktop_startup_status",
  "desktop_private_benchmark_history",
]);

function isCheck(command, args) {
  return CHECKS.has(command) || (command === "desktop_sidecar_diagnostic" && args?.args?.[0] === "desktop-readiness");
}

function isDeletion(command, args) {
  return command === "clear_desktop_model_cache" || (command === "set_desktop_download_limit" && args?.trimOldest === true);
}

// A check that hangs must not hold a deletion for ever. Runner's own guard then decides.
const PATIENCE = 60000;

export function createTurns(patience = PATIENCE) {
  const running = new Set();
  let holds = 0;
  let waiting = [];

  // Checks that start from now on wait until every hold has been let go.
  function hold() {
    let held = true;
    holds += 1;
    return () => {
      if (!held) return;
      held = false;
      holds -= 1;
      if (holds) return;
      const ready = waiting;
      waiting = [];
      for (const go of ready) go();
    };
  }

  async function check(work) {
    while (holds) await new Promise((go) => waiting.push(go));
    const one = work();
    running.add(one);
    try { return await one; }
    finally { running.delete(one); }
  }

  async function deletion(work) {
    const release = hold();
    let limit;
    try {
      await Promise.race([Promise.allSettled([...running]), new Promise((go) => { limit = setTimeout(go, patience); })]);
      return await work();
    } finally {
      clearTimeout(limit);
      release();
    }
  }

  const inTurn = (invoke) => (command, args, ...rest) => {
    const work = () => Promise.resolve(invoke(command, args, ...rest));
    return isDeletion(command, args) ? deletion(work) : isCheck(command, args) ? check(work) : work();
  };
  return { hold, inTurn };
}

// One app, one order.
export const { hold: holdChecks, inTurn } = createTurns();
