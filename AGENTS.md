# Working in InferGrade Runner

Only what the code, [ARCHITECTURE](ARCHITECTURE.md) and
[CONTRIBUTING](CONTRIBUTING.md) do not make plain. If a rule can be a check,
write the check and leave it out.

- **This repository is public.** Commits, tests, docs and examples must not
  hold private results, tokens, local paths or names of private machines.
- **Start from `origin/develop`, after a fetch.** Local `main` and `develop`
  are often hundreds of commits behind. Only releases go to `main`. Use one
  worktree for each task.
- **Runner owns the shared contracts.** Hub imports released schemas, the
  capability catalog and `evidence_records.py`. A change here reaches Hub only
  after it is released and imported there.
- **Load changes what a benchmark measures.** On a machine that runs benchmarks,
  see that `pgrep -x llama-server` finds nothing before a full test run or a
  build. Never edit a worktree that a benchmark runs from.
- **When you are corrected, look for the check that would have caught it.**
  Add it in the same change, with a message that says how to fix the cause.

Before you call work done, read the diff against [REVIEW.md](REVIEW.md).
