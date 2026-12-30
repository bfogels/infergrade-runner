# Adding a benchmark

Open an issue first with the benchmark, its licence and what it would add. Two kinds exist, and most proposals fit the first.

## A public benchmark

It runs in [the public benchmark lane](../../runtime/public_harness/README.md) and may later join the
[capability index](../capability-index.md).

**It has to**

- run in an unmodified, pinned public tool. EvalScope, Inspect and Harbor are there already;
- be graded by code. No other model may judge;
- have a licence that lets people download and use the data, without an account;
- run offline after `prepare`, on one machine;
- leave room at both ends: strong models do not reach the top, and small ones do better than guessing.

**It must not** bring a prompt, answer parser or scorer of ours into what is graded. If the tool has a fault, say so in the
README and in the report. Do not patch it.

**What to add**

1. Pins in `runtime/public_harness/harnesses.json`, each file with its SHA-256.
2. A panel in `runtime/public_harness/panels/`: ids and digests, never questions or answers, and the written rule that chose
   them. Fix the rule before any model runs. Make each smaller panel the start of the next.
3. The adapter in `python/runner-core/src/infergrade/public_harness_<name>.py`, and version 1 for it in
   `public_harness_scoring.py`.
4. Tests with a stand-in server: the requests equal those of the plain tool, a changed file is refused, a stopped run
   continues, and a regrade gives the same grades.
5. If it runs code that the model wrote, the [sandbox](../sandbox.md) or a container, and a test that tries to get out.
6. A row in [third-party licences](third-party-licenses.md) and in [benchmarks](../benchmarks.md).
7. `runtime/public_harness/<name>/README.md`, at most about 500 words, with these parts:

| Part | Says |
|---|---|
| First lines | What it measures |
| Table | Panels, tool and version, data with licence, the prepare command, what it needs |
| Grading | What counts as right, and what guessing scores |
| What we changed or left out | Every option and question, with the reason |
| Differs from published scores | Why the numbers do not compare |
| Watch for | Known faults, and what to check before trusting a score |

**Before it counts in the index,** it has to be cited in current model cards and to tell models apart on finished runs.
`scripts/benchmark_citations.py` counts the first. The index then needs a new definition file. A published one is never edited.

## A standard check

It is part of `schemas/capability_catalog.json`, which the Hub reads. Adding or changing one is a
[contract change](../contract_ownership.md).

Each check declares its surface, evidence lane, maturity, sample sizes, scoring rule, usual time, sandbox and what it does not
show. Tests fail while one of these is missing.

| Maturity | Needs |
|---|---|
| `thin_local_sample` | Pinned questions, scoring by code, a stated sample size and claim boundary |
| `reference_runnable` | Also a recognised source, a pinned revision, a reproducible tool, saved raw replies and scoring files |
| `gold_runnable` | Also reviewed evidence, and controls for the claims that a gold result makes |

A new check starts with weight 0. A weight needs results from several model families that show room at the top. A changed weight
or question set needs a new score version. `scripts/audit_benchmark_tiers.py --fail-invalid` and
`scripts/audit_benchmark_adequacy.py` check the catalog.
