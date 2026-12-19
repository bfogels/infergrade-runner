# `infergrade bench` (experimental)

Status: **experimental**. Hidden from default help (`infergrade --all --help`
lists it). The output is an internal record, not part of the Runner contract:
there is no exported schema, no Hub upload and no effect on scores,
recommendations or deployment-profile results.

## Before you start

`infergrade bench` belongs to the Runner's Python core (`python/runner-core`).
The command needs the matching Runner schemas. For development, use the
full checkout and run this from the repository root.

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade bench --help
```

For a private macOS candidate built from this revision, check the packaged
entry point from outside the checkout. Set `APP` to the candidate’s .app path.

```bash
"$APP/Contents/MacOS/infergrade-sidecar" bench --help
```

When the sidecar recognizes the app layout and `bench` is the first argument,
it uses the adjacent Runner core, schemas and receipt-checked Python. Missing
entry files, a missing schemas directory or a failed interpreter check stop
the launch. Relative model paths still resolve from your working directory.
Help checks command discovery only. Verify the app signature and a real
measurement separately before sharing a candidate.

Bench reads the shared runtime cache at `~/.cache/infergrade/runtimes` or
`INFERGRADE_RUNTIME_CACHE_DIR`. It never downloads, installs or selects a runtime.
Open **Advanced** in Desktop or run `infergrade-runner runtime catalog-refresh`
to stage the signed catalog. By default bench requires the exact llama.cpp
build pinned for this machine, including `llama-batched-bench`.

If refresh reports expired metadata and you need to install a build, wait
for the publisher to renew the [signed catalog](runtime_catalog_operations.md).
Reinstalling Runner cannot renew it. If you already have a staged catalog and
a verified installation, you can still run bench offline.

Bench uses the machine's clock and expiry dates from role files that match
the staged digests in `active.json` or, for older caches, the generation
name. Python does not re-verify catalog signatures. One known expired role
is enough to report expiry. If some dates cannot be verified and none of
the known dates has passed, bench reports the expiry as unknown. Both
conditions produce a warning in the record and the summary. The native
installer makes the final decision on any new installation.

### When the pinned build is missing

If the staged catalog has expired, bench names the expiry date and shows only
the refresh step and, when available, the hint for measuring an installed
build. It shows no install commands, because the native installer refuses an
expired catalog. If the expiry is unknown, bench shows the steps below and
notes that the installer makes the final check.

Catalog installation requires a specific rollback build. Bench checks for
the managed selection, registered files and CLI and server paths. The native
installer makes the final check. Compare the full required rollback ID with
`selected_runtime.selection.runtime_build.runtime_build_id` in
`infergrade-runner runtime status`. A release name alone cannot verify a build.

**One verified prerequisite on macOS arm64.** Only for a clean cache, after
a successful refresh, when the required rollback ID is exactly
`b14147180c7fb885c76496ffc052e14d1c8fddaccf47839b7b5d983b386683eb`:
the following native command downloaded and selected that exact build in
a fresh test cache. It changes the runtime selection for other Runner work.
Skip this step if you already have a configured selection.

```bash
infergrade-runner runtime install --runtime-id llama-cpp-b13368-macos-aarch64-metal
infergrade-runner runtime status
```

Check the full ID again. Stop on any mismatch. This installs the rollback
prerequisite only. Run bench again to check whether the pinned build is ready.

**Installing a runtime changes the selected runtime for other Runner work.**
Check it with `infergrade-runner runtime status`. If the rollback is present
and you want to change the selection, use **Advanced** → **Reviewed build** →
**Install selected build** in Desktop. Bench also shows the native catalog
command when it can safely include the exact target and build ID.

If your current managed selection is a different installed build, bench may add
an optional hint with its full build ID for `--runtime-build-id`. The hint appears
only for a default request and only when that build passes package verification,
lists `llama-batched-bench` and has a numbered release. It does not change your
selection. The result applies only to this machine and that build, and the
version and workload checks must still pass.

Desktop’s **Make runtime ready** can install a different managed default.
The Python `install-runtime --execute` command delegates managed installs
to the native `infergrade-runner` on PATH. Neither guarantees the catalog pin.

If a file changed after installation, bench refuses to run it. There is no
verified repair command for immutable builds. If the package lacks
`llama-batched-bench`, reinstalling that package cannot add the tool.
Use `infergrade-runner support summary` for diagnostics.

### Measuring an alternate build on your own machine

To measure an already installed managed build, pass its full SHA-256 build ID
with `--runtime-build-id`. Bench still requires a staged catalog. It checks
file sizes and hashes against the local package registry and leaves your
selected runtime unchanged. These checks establish local integrity. They
cannot establish who built an unpinned package.

An alternate build, including a catalog rollback, must report a commit and a
build number matching its release label. This check cannot verify the commit
against a label that contains only a number. Conflicting context reports or
workload mismatches reported during measurement prevent a result. This
check covers the measurement process only. The separate load probe cannot
confirm the measurement settings. Missing reports leave the corresponding
context size, K/V cache types or Flash Attention mode unconfirmed.

The summary and JSON record mark these observations as local to your machine.
Keep them separate from results on other builds, even if the release labels
match. The build ID alone cannot establish comparable hardware or settings.

## What it does

```bash
infergrade bench path/to/model.gguf            # about 1k filled tokens
infergrade bench path/to/model.gguf --long     # also about 8k, same requested context
infergrade bench path/to/model.gguf --repeat 3 # run-to-run spread
infergrade bench path/to/model.gguf --json     # internal record instead of the summary
```

1. Reads a few GGUF metadata keys (architecture, layer count, declared context,
   declared file type) without reading tensor data.
2. Resolves `llama-batched-bench` from the catalog pin or the exact managed
   build you requested and verifies it. If that fails, nothing is measured.
3. Hashes the file (sha256) and calls the verified tool with `--version`.
   A timeout, nonzero exit, conflicting version reports or a build number
   contradicting the package's numbered release stops the command before
   loading the model. The installed release label must also agree with the
   catalog when both identify the same pinned build.
4. Runs a minimal load probe (16 prompt tokens, 1 generated token, same
   placement and requested context). GPU layers step down only on an
   allocation failure (in the probe or the measurement; a measurement retry
   re-probes so load time, memory and throughput describe one placement), and
   the result is labelled partial. A timeout, an unknown flag or any other tool
   error stops the bench at once with the failure class, exit code and a short
   path-free stderr line; it is not reported as a model loading problem.
5. Runs one `llama-batched-bench` process: one discarded warmup entry, then
   each depth `--repetitions` times (default 3), one sequence, F16 K/V,
   `--offline`.

## The workload

This is a distinct **experimental synthetic speed workload**. A depth of D
filled tokens means a D-token prompt of runtime-generated token ids processed
from an empty cache (prompt tokens/s), then `--n-gen` tokens generated at that
depth (generation tokens/s). It measures raw engine throughput: no text, chat
template, tokenization, sampling chain, HTTP server or scheduling.

It is **not** one of the Runner's deployment profiles and is not equivalent to
them. Its numbers must not populate deployment-profile fields, be compared with
or joined to deployment-profile results, or be used as end-to-end latency,
time-to-first-token or task-duration estimates. The summary prints the measured
prompt-processing time ("time to process the N-token prompt"); a derived
`approx_ttft_s_derived` is kept in `--json` only, and the record's
`derived_fields` entry states how it is derived and that it is not measured.

## Checking the engine output

The probe, warmup and measured rows must match the requested token counts
and single sequence. Rates must be finite and positive. Durations must be
finite and nonnegative. A reported context smaller than the prompt plus
output invalidates the run. The command stops without a result if these
checks fail or if the engine changes thread counts, configured GPU layers
or other workload settings between rows or repeated runs.

The runtime reports actual offloaded layer counts separately. If it reports
conflicting counts during a single probe or measurement, the command keeps
the speed figures, shows both counts and withholds the repeatability verdict.

## What is recorded

- **Runtime identity**: build label, the build number the tool itself reports,
  runtime build id, selection basis (`active_signed_catalog`,
  `catalog_rollback` or `explicit_managed_build_unpinned`), the verification
  performed, and whether the build differs from the runtime currently selected
  for benchmark jobs (shown in the first lines of the summary when it does).
  `runtime.catalog.expiry` adds `state` (`not_expired`, `expired` or
  `unknown`), the earliest known expiry, roles whose files could not be bound,
  what that means for new catalog installs, and the basis of the check. It
  describes a condition for new catalog installations.
  `version_reported.matches_release` is true when the version line includes
  a hexadecimal commit and its build number agrees with a numbered upstream
  tag such as `b10069`. A conflicting number stops the command even if the
  commit is unknown. Otherwise an unrecognized version, missing commit or
  incomparable release gives a warning and a null comparison. `selected_runtime_build_id` and
  `differs_from_selected_runtime` are null if the job selection lacks a
  valid full build ID. A matching release number alone cannot establish
  identical binaries, active devices or chat settings.
- **Settings, requested and reported**: requested values next to the values
  the runtime printed (`n_kv_max`, batch sizes, GPU layers, threads, flash
  attention resolution, K/V cache types, layers offloaded). Any disagreement is
  listed under `settings.mismatches` and shown in the summary.
- **Allocated context**: one context is requested for every depth (deepest
  fill plus output, rounded up to 256, or `--context`). Equal allocation is
  claimed only when the runtime confirms it: every measured row must report
  the same `n_kv_max`, consistent with the `llama_context: n_ctx` log line
  (`context.state = confirmed_equal`). Otherwise the state is `differs` or
  `not_confirmed`, the contexts the runtime reported are kept per depth, the
  summary says depths are not comparable with each other, and the
  repeatability verdict is withheld.
- **Per-stage timings**: runtime verification, hash, version check, each run's
  load probe and measurement wall clock, and the tool-reported seconds for the
  warmup and each depth.
- **Load time**: wall clock of the load probe. The file was just hashed, so it
  was likely in the OS page cache, but this is not controlled (a file larger
  than free memory may not stay cached); the summary label says "likely; not
  controlled".
- **GPU placement**: the offload label comes only from the runtime's
  "offloaded N/M layers" log line: `full`, `partial`, `cpu_only` (0 of M
  layers offloaded), `invalid_report` (an impossible count such as 24/23 or
  0/0, treated as unconfirmed and never as full) or `not_reported` (never
  `full` just because all layers were requested). `settings.placement.state` combines every load probe and
  measurement: `confirmed_consistent` (all report one placement),
  `not_reported` (at least one report is missing and none conflict; this
  includes every run lacking a report) or `conflicting` (two reports differ,
  or the requested layers differ across runs; a conflict wins over a missing
  report). Unless the state is `confirmed_consistent`, the command still
  succeeds (exit 0) and keeps the speed figures, but a `WARNING` line appears
  directly under the summary header and in the record's top-level
  `warnings`, the repeatability verdict is withheld, and
  `comparable_with_confirmed_placement` is false.
  `placement_consistent_across_runs` is true, false (conflicting) or null
  (not reported). A CPU-only run with confirmed placement is a valid control:
  it is not called partial offload, and it is warned about only when GPU
  layers were requested. Set-level statements ("partial GPU offload", "CPU
  inference") are made only when one confirmed placement covers every probe
  and measurement. Otherwise `settings.offload` is `mixed` (conflicting) or
  `not_reported`, a note and the summary's `Placement` line list the measured
  counts per run, and impossible counts are listed in
  `settings.placement.invalid_reports`.
- **Memory, scoped to what is measured**: the benchmark child's peak resident
  set size from `/usr/bin/time` (and, on macOS, its peak memory footprint).
  On Apple Silicon, Metal buffers may be partly or not attributed to the
  process, so these figures can under-count unified memory used by the GPU.
  Runtime-reported buffer sizes (model, KV cache, compute) are listed
  separately and never added to the process figures. No "fits" or "needs N GB"
  statement is made, and memory is never estimated from file size. Without
  `/usr/bin/time` the record says memory is unavailable.
- **Machine state** at start and end: load average, and on macOS memory free
  percentage, swap used, power source and kernel memory pressure level.
- **Readiness checkpoints** (`readiness`; pressure is read on macOS only): the kernel memory pressure
  level before hashing, after hashing before any child starts, and immediately
  before every model-bearing child (each load probe and measurement, including
  GPU-layer fallbacks and later repeats), with free percentage, swap used and
  the change since the previous checkpoint. `not_monitored` means the platform or sample has no pressure field;
  `unknown` means the field was unavailable, unreadable or an unsupported value.
  Neither counts as a pass.
- A **single run** reports the mean of its repetitions
  (`central_basis = mean_of_within_run_repetitions`). The **Spread** lines
  in Details show the sample standard deviation at each prompt length.
  This describes variation within the process. It cannot establish how
  closely another run will match. With one repetition the record contains
  null and the summary says the spread is unavailable.
- **Repeated runs** report the median of the per-run means
  (`central_basis = median_of_run_means`). Spread gives the sample
  standard deviation of those means. The summary also shows their range
  and the individual prompt rates. Only generation rates affect the verdict.
- **Repeatability** (`--repeat N`): per-run generation tokens/s and
  (max - min) / median, against a proposed 10% target. The target is a
  proposal, not a commitment. Runs 2..N are pinned to run 1's final GPU layer
  count; if that placement no longer loads, the repeat fails with no result
  rather than mixing placements. The verdict is given only when placement is
  `confirmed_consistent`; it is withheld with the reason "placement not
  reported by the runtime" or "placement differed between runs" (each run's
  placement is then listed in the summary).

## Readiness checkpoints (macOS)

Bench reads macOS's own memory pressure level (normal, warning or critical)
before hashing the model file, again after hashing and before any child starts,
and immediately before **every** child that loads the model: each load probe
and measurement, including GPU-layer fallbacks and later repeats. A **warning or
critical** reading **defers** the run before that launch. A child that is
already running is never cancelled by this check. No model is loaded, nothing is
measured, completed repeats are not reported, and the command exits with status
**75**. The message names the checkpoint and gives a safe recheck path: wait
until memory pressure returns to normal (green in Activity Monitor), finish or
pause other memory-heavy work if you choose, then run the same command again.
Bench never closes apps or changes settings.

- **What it monitors:** the kernel pressure level at each checkpoint, plus free
  percentage, swap used and power source, recorded for context.
- **What it does not monitor:** pressure while a model child is running (a change
  during a child is seen only at the next checkpoint); GPU
  memory, thermal state or other processes; memory pressure on Linux or Windows.
  A normal reading is not a guarantee that a run fits.
- **No other gates:** there is no free-percentage threshold and no gate on swap
  size. Those values are recorded only, because historical swap and the free
  percentage vary with background activity. An unavailable, unreadable or
  unsupported pressure reading (for example superscript or very long digit
  strings) is reported as `unknown` and does not defer; on other platforms
  checkpoints are `not_monitored`.

## Safety properties

- **Verified managed runtime only.** The active staged catalog's `targets.json`
  digest must match `active.json`. The requested build must pass the Runner's
  existing package verification (`runtime_locks._package_root`); every file in
  the build registry must match on size and sha256; and `llama-batched-bench`
  must be one of those files. There is no fallback to `PATH`, to another build
  or to an operator-supplied binary. Catalog signatures are verified by the
  native installer when a generation is staged and are not re-verified here.
- **Local only.** No Hub, account, upload, download or telemetry. URLs are
  refused. Children get `--offline` and an environment with `LLAMA_ARG_*`,
  `HF_*`, `HUGGING_FACE_*` and InferGrade token/Hub/API variables removed.
  Tests trip on any socket, HTTP or `infergrade.transport` call.
- **Interrupt cleanup.** Each child runs in its own process group. Ctrl-C or
  SIGTERM kills the group (SIGTERM, then SIGKILL after a grace period) and
  prints no result; the exit status is 130 for Ctrl-C and 143 for SIGTERM.
  Further interrupt signals are deferred while the group is being killed, so a
  second Ctrl-C cannot skip the SIGKILL step. A run that does not finish every stage
  never prints a record.
- **No local paths** in the record; logs are parsed from a private temporary
  directory removed on exit.

## Limits

- One machine, one runtime build, one request at a time. Do not generalize.
- `llama-batched-bench` flags (`-fit off`, `--output-format jsonl`) follow the
  b10069 build; a pinned build that rejects them fails cleanly with no result.
- Verification happens before execution; a binary swapped between the check
  and the run is not detected.
- POSIX process groups only; Windows needs a replacement for `os.killpg`.
- Page cache state, thermal state and background load are recorded where
  possible but not controlled.
- Results at the same depth are comparable only at the same allocated context.
  Without `--long` the 1k depth runs at a 1280-token context; with `--long` it
  runs at 8448. Do not compare 1k figures across the two (the record notes say
  so too).
