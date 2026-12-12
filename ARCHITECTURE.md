# Architecture

InferGrade Runner is the open-source execution plane of InferGrade. It resolves
quantized model artifacts, executes benchmarks on the best realistic local path
for the hardware, and emits normalized, provenance-carrying result bundles. The
hosted InferGrade Hub consumes those bundles; the boundary between the two is
documented in [docs/runner_vs_hub.md](docs/runner_vs_hub.md).

Two decisions shape everything else:

1. **The Runner is the schema authority.** All run-config, run-request, result,
   and catalog contracts live in [`schemas/`](schemas/) and are exported as
   versioned contract bundles. The Hub pins a released contract bundle; it
   never consumes live Runner source. See
   [docs/contract_ownership.md](docs/contract_ownership.md).
2. **Local execution is primary, and each platform gets its best real path.**
   Apple Silicon runs `llama.cpp` natively so Metal is actually exercised;
   Linux prefers containerized CUDA/ROCm; CPU-only paths are labeled as such.
   Docker is optional for the first local benchmark and required only for
   sandboxed capability lanes.

## Follow a queued job

**Desktop includes Python.** The installer bundles the interpreter, Runner
core and schemas. Users need no system Python, pip or source checkout. A native
benchmark still needs model weights and a compatible inference runtime.
The separate [headless Linux installer](scripts/install.sh) uses distribution
Python and creates a virtual environment for each release.

1. The [Rust listener](apps/desktop-runner/src-tauri/src/listener.rs) starts
   the worker and forwards redacted events to the UI. The
   [sidecar](apps/desktop-runner/sidecar/src/main.rs) checks the runtime receipt
   and verifies the interpreter, CA bundle and license digests. These checks
   must pass before it launches the [Python CLI](python/runner-core/src/infergrade/cli.py)
   with `start`.
2. The [Python listener](python/runner-core/src/infergrade/worker/listener.py)
   registers the machine, polls Hub and claims work. Pausing blocks the next
   claim. A job already in progress can finish.
3. [Job execution](python/runner-core/src/infergrade/worker/job.py) loads the
   run configuration and runs preflight. It calls the same
   [benchmark engine](python/runner-core/src/infergrade/runner.py) as a local
   run, then uploads the result bundle.
4. [Transport](python/runner-core/src/infergrade/transport.py) accepts completion
   only on HTTP 2xx with status `completed` and the matching run and bundle IDs.
   Once Hub confirms completion, the worker sends the Desktop event and
   any authenticated listener heartbeat independently. A notification error
   cannot reverse the result. Cache leases stay open through terminal
   reporting and close even on interruption.

If Ctrl-C interrupts a job before Runner receives confirmation, Runner tries to
report the interruption. The upload may already have succeeded. Check the run
in Hub before retrying.

The [Python test](python/runner-core/tests/test_worker_desktop_contract.py)
and Rust listener tests share an [event fixture](python/runner-core/tests/fixtures/desktop_listener_events.txt).
Check both when changing a Desktop event.

## Components

```
schemas/            contract authority: run config, run request, result record,
                    capability catalog, runtime selector, examples, policies
python/runner-core/ Python execution core: CLI, orchestration, adapters,
                    transport, scoring — Python standard library only
crates/runner-engine/  Rust engine library: pairing, token storage, Hub client,
                    worker protocol previews, benchmark primitives
apps/runner-cli/    Rust CLI (`infergrade-runner`): managed-runtime install,
                    status, and the native first-run lane
apps/desktop-runner/  Tauri desktop app: pairing, readiness, runtime install,
                    run lifecycle UI; ships the Rust sidecar
containers/         runtime and capability benchmark images (llama.cpp,
                    IFEval, EvalPlus, MMLU-Pro)
runtime/            pinned llama.cpp release policy (stable/candidate channels)
third_party/        vendored benchmark assets with license audit trail
scripts/            test, release, contract-export, and verification tooling
```

### Python runner-core

The execution core. Key modules under
`python/runner-core/src/infergrade/`:

- `cli.py` — all CLI entrypoints (`pair`, `start`, `run-job`, `doctor`,
  `install-runtime`, `export-support`, …)
- `runner.py` — run orchestration from request to finalized bundle
- [`worker/`](python/runner-core/src/infergrade/worker/) — Hub-assigned work
  - `listener.py` handles polling and admission. `status.py` combines machine
    identity, startup diagnostics and current device settings for heartbeats.
  - `job.py` executes one claim. `failures.py` classifies errors and recovery.
  - `progress.py` maps benchmark phases to UI updates. `events.py` writes
    structured Desktop events alongside ordinary logs.
- `adapters/llama_cpp.py` — primary backend adapter; `adapters/base.py`
  defines the interface
- `benchmark_catalog.py` — capability ontology (suites → groups → checks)
- `capabilities.py` — capability execution and score computation
- `transport.py` — all HTTP communication with the Hub (pairing, claiming,
  upload); refuses cleartext non-local Hub URLs
- `doctor.py` — preflight environment checks
- `artifacts.py` — model artifact resolution (Hugging Face, HTTP, local)

Execution modes include `local_native` (for example, Apple Silicon with Metal),
`local_container` (Docker) and `cloud_container`. A cloud machine registers
with the runner kind `cloud_worker`.

### Rust workspace

Desktop packages the Rust and Python components in one installation.
The Rust `runner-engine` library owns pairing, credential storage and
[worker protocol previews](crates/runner-engine/src/worker_protocol.rs).
The Rust `runner-cli` exposes managed runtime commands and an experimental
[native first run](crates/runner-engine/src/benchmark.rs). The Tauri
`desktop-runner` provides the UI and packages the sidecar. Python runner-core
owns live polling, benchmark orchestration, scoring and bundle generation.
[Native IFEval](docs/native_ifeval_execution.md) runs in a separate process
with its own verified runtime and scoring files.

The migration proposals live in
[docs/desktop_runner_rust_migration.md](docs/desktop_runner_rust_migration.md)
and
[docs/desktop_runner_rust_engine_workplan.md](docs/desktop_runner_rust_engine_workplan.md).

### Contract flow

```
schemas/  ──export──▶  contract bundle (versioned)  ──pin──▶  Hub
                       release bundle + container images
```

`scripts/export_contract_bundle.py` and `scripts/build_release_bundle.sh`
produce the versioned artifacts. The `publish-contract-bundle` workflow exports
the contract bundle for `v*` tags or manual dispatch. The `release-bundle`
workflow rebuilds the complete release bundle for matching `v*` tags or manual
dispatch; ordinary `main` promotions do not create release artifacts.
`schemas/contract_manifest.json` declares the contract version and its supporting
docs.

## Principles

- **Honest about failure.** Partial evidence and failed runs are recorded and
  reported as-is; a failure report states the failing stage instead of
  pretending the run produced comparable evidence.
- **Explicit consent for machine changes.** The Runner never silently installs
  or upgrades runtimes; managed installs are checksum-verified and
  user-initiated.
- **Claim boundaries travel with the data.** Every result bundle carries the
  benchmark scope, evidence lane, and protocol identity needed to say exactly
  what a number does and does not prove.
