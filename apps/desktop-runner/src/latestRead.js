// Reads of the same thing can answer out of order. Only the last one asked may change
// the page, and none that was asked before a confirmed change may undo it.
export function createLatestRead() {
  let asked = 0, last = Promise.resolve();
  return {
    // `read` gets a function that says whether its answer is still wanted.
    start(read) {
      const own = ++asked;
      return last = read(() => own === asked);
    },
    changed() { asked += 1; last = Promise.resolve(); },
    // What an overtaken read waits for, so its caller continues with the newer answer.
    latest: () => last,
  };
}
