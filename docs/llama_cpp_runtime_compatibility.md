# llama.cpp Runtime Compatibility

InferGrade Runner treats `llama.cpp` as an explicit runtime dependency for real GGUF runs. This guide makes that dependency more visible before a user spends time on a run that cannot load.

## Runtime Selection

For container execution, Runner uses the configured runtime image, defaulting to the canonical `ghcr.io/bfogels/infergrade-llama-cpp:<runner-version>` release image. Source developers can still select `infergrade-llama-cpp:local` explicitly. The result bundle records the container image, container runtime, and pinned runtime reference when available.

For native execution, Runner resolves binaries in this order:

- CLI flag or Desktop form value, such as `--runtime-path /path/to/llama-cli`
- selected runtime manifest written by `infergrade-runner runtime select-existing --runtime-path /path/to/llama-cli`
- run-config runtime field, such as `--llama-cpp-cli-path` or `runtime.llama_cpp_cli_path`
- environment variables: `INFERGRADE_LLAMA_CPP_CLI`, `INFERGRADE_LLAMA_CPP_SERVER`, `INFERGRADE_LLAMA_CPP_PERPLEXITY`
- system `PATH` defaults: `llama-cli`, `llama-server`, `llama-perplexity` as development and advanced-user fallbacks

Custom native paths are explicit user runtime choices. The selector requires a runnable `llama.cpp` binary before recording it, but it does not imply that InferGrade has endorsed that build or supplied it as a managed runtime.

## Compatibility Preflight

Runner records the selected runtime before deployment and capability phases. It uses ontology hints when present and can read `general.architecture` from local GGUF metadata when practical. Known incompatibilities on the release-default stable container fail before model loading. Explicit native runtimes and custom images remain candidate lanes, where a real load failure preserves the exact runtime version and error instead of being reclassified as compatible.

For real `local_native` runs, Runner also proves the exact GGUF loads with the selected `llama-server` before any capability case or deployment profile runs; a load, readiness or required-offload failure ends the run at `backend_resolution`. Without a capability suite the probe uses a 512-token context and stops immediately. With one, the probe uses the smallest capability-server context (4096) and stays loaded only until the first capability case needs a server. The capability session adopts it only if the binary, model, context, flags, placement arguments and child environment equal what it would launch, and the process is still alive and healthy. Otherwise the probe is stopped and reaped before a replacement starts, so the two loads never overlap. The probe never serves fidelity or deployment (speed) runs: those stages, a skipped or resumed suite, a failure and an interrupt all stop it first.

This compatibility check does not install or upgrade `llama.cpp`. Managed installation remains explicit and inspectable. Managed release assets are SHA-256 verified; independent signature verification is not yet available.

## Upstream Intake and Freshness

InferGrade tracks every shipped or preview llama.cpp pin in
`runtime/llama_cpp_release_policy.json`. CI fails if those recorded pins drift
from the Docker, Python, or Rust source that actually selects them.

A daily read-only workflow checks the official llama.cpp latest-release API and
uploads an advisory intake report. “Latest” is intentionally not a stable
channel: llama.cpp can publish several builds in one day, and a build that loads
a model can still regress chat templates, thinking controls, recurrent cache
behavior, memory parsing, or performance.

The safe flow is:

1. discover and coalesce new upstream releases into one candidate;
2. pin the candidate source or release-asset digest;
3. exercise a legacy control plus recent Qwen and Gemma architecture canaries;
4. verify direct-answer, thinking, multi-turn cache, telemetry, bundle, and
   regression gates;
5. promote the runtime manifest only after review, preserving the previous
   runtime for rollback.

The managed-runtime manifest is currently compiled into Runner, so delivering a
new managed pin requires a Runner release. A future remotely delivered,
signed/checksummed manifest could decouple safe runtime promotion from Runner
product semver, but the intake report must not claim that separation today.

The Windows CUDA preview candidate is b10217, selected after the 24-hour intake
coalescing window and checked against GitHub's published archive digests. Static
archive inspection passed, but license review, Windows/NVIDIA execution, a
known-good GGUF run, Hub publication, Result review, and support export remain
blocked; managed download and technical-beta support therefore remain disabled.

The current stable macOS managed runtime remains b9050, and the release-default
Linux container remains pinned to stable commit
`9f102a1407ed5d73b8c954f32edab50f8dfa3f58`. The reviewed b9994 macOS candidate
and the separate, non-release-default candidate Dockerfile are pinned to full
commit `14d3ba45f3369e75a308212399cfada5d349883b`. An exact Google Gemma 4 E4B QAT
Q4_0 artifact passed native Metal direct-answer and Linux container load/server
protocol canaries; the full native Runner bundle
`qb_20260714_055652_9eb6de27` also validated. That proves this artifact and
protocol on the tested M1 Pro lane, not every Gemma 4 size, quant, backend, or
hardware class. It does not prove Runner's container capability path, which
fails closed until structured container chat generation is implemented.

An explicit native runtime or custom container image remains the escape hatch
for architectures newer than InferGrade's stable pin: Runner permits the real
load attempt, records the selected runtime version, and preserves the exact
failure if the candidate is still incompatible. Qwen3.6 direct-answer checks are restricted to the native
llama-server chat path, which passes `enable_thinking=false`; Runner refuses to
substitute the older `/no_think` prompt directive because Qwen3.6 does not
support that soft switch.

Candidate servers run with llama.cpp log verbosity 4. Recent upstream builds
hide model-buffer and KV-buffer allocation lines at the default verbosity;
InferGrade requests the bounded higher level so an upgrade cannot silently turn
measured memory evidence back into unknown memory.
