# Measurement readiness: capability versus speed

Policy `measurement_readiness_checkpoints_v1` in `python/runner-core/src/infergrade/measurement_readiness.py`.

## Where it applies

Callers opt in explicitly with `run_infergrade(..., measurement_readiness=True)`. The default is off.

| Entry point | Readiness checkpoints |
| --- | --- |
| `infergrade run` | yes |
| `infergrade run-config` | yes |
| Listener jobs: `start`, `worker`, `run-job` | no, prior behavior |
| `infergrade benchmark-local` | no, prior behavior |
| Any other `run_infergrade` call without the opt-in | no, prior behavior |
| `infergrade bench` (`speed_bench.py`) | its own v1 checkpoints, unchanged |

Only `run` and `run-config` opt in, because there a deferral can be continued on the same output with `--resume`.

- A listener job has no deferred outcome in Hub. A deferral there would fail the claimed job after its capability work had finished.
- `benchmark-local` makes a fresh private directory on every invocation and never resumes. A deferral there would discard the finished capability run.

Without the opt-in a run takes no reading, never defers, writes no `host_readiness` record and prints no readiness message. Existing guards are unchanged: listener doctor preflight, memory-fit estimates, runtime locks and the cache lease. Nothing reports a host as ready or passed for a run that took no reading.

## Why capability and speed differ

- **Capability** checks whether the answers are right. Runner accounting protects that: generation is deterministic per request, and a stalled or failed request is excluded as unscored, never marked wrong. Memory pressure is a host-safety question here.
- **Speed** checks how fast the model runs. Contention changes the measured number.

## Checkpoints and decisions

The gating signal is the macOS kernel level `kern.memorystatus_vm_pressure_level`, read and classified by the speed bench's existing `capture_machine_state` and `assess_readiness`. Free memory, swap and power are recorded but never gated. There are no numeric thresholds.

| Reading | Capability (before) | Speed (before) | Speed (after) |
| --- | --- | --- | --- |
| normal (1) | ready | ready | ready |
| warning (2) | proceeds, recorded | **deferred** | timing unverified |
| critical (4) | **deferred** | **deferred** | timing unverified |
| unreadable or unsupported | **deferred** | **deferred** | timing unverified |
| no reading on this platform | not monitored | not monitored | not monitored |

Checkpoints in a run:

- Before the model file is resolved.
- Before the first model load. Both use the capability policy, or the speed policy when capability is `none`.
- Before each deployment profile (speed).
- After each deployment profile (speed). This one is recorded only.

Only a normal reading is `ready`. `unknown` never proceeds on macOS, and `not_monitored` is never reported as passed.

## What a deferral does

- It raises `MeasurementDeferred` before anything more is launched. The retained preflight server is released by the existing cleanup.
- The run is recorded as failed at stage `host_readiness`. The profile that was about to run stays pending, never marked failed.
- No result record is written for that profile and nothing is scored.
- `infergrade run` and `run-config` print the reason, then `To continue, rerun the same command with --resume --output <dir>` with the actual output directory, and exit 75 (`EX_TEMPFAIL`), the speed bench's existing deferral code. Without `--output` the default directory is time-stamped, so the explicit `--output` is required to resume. Other failures are unchanged.
- `--resume` with the same output keeps completed profiles and reuses checkpointed capability answers when their inputs match. A completed bundle being reused is not re-checked.
- Every checkpoint, across resume attempts, is saved under `host_readiness` in `progress.json`.

## Scope and limits

- These are checkpoints, not monitoring. Nothing watches the host while a model runs, and nothing is stopped mid-run.
- The after-measurement reading can mark a speed result's timing as not verified in `progress.json` and on the console. It never changes, withholds or rescores the result record.
- That note stays on this machine. `progress.json` is not part of an uploaded bundle, standalone `run --upload` is already refused, and a later `upload-bundle` does not carry it either. A result uploaded later looks like any other.
- A reading cannot tell whether other apps or this run's own model caused the pressure. The reading before the first speed profile is taken right after the capability server stops, and the one before each later profile right after the previous measurement, so either may still reflect this model. The deferral message says so. Closing other apps may not help, and repeated deferrals for one model on one Mac are not established as a host problem or as a model property. No settle time or re-read was added.
- Out of scope even in an opted-in run, recorded as `not_monitored` with a reason and never sampled:
  - simulated runs
  - container and cloud execution
  - adapters other than native llama.cpp
  - Linux and Windows, which have no pressure reading
- GPU memory, thermal state, swap growth and other processes are not checked.
- `infergrade bench` (`speed_bench.py`) keeps its v1 checkpoints unchanged. It still proceeds on an unreadable level. `speed_policy_agrees_with_speed_bench` documents that this is the only difference.
- Listener jobs and `benchmark-local` are not covered. Covering them first needs a first-class deferred outcome: a Hub state and retry for listener jobs, and resume for `benchmark-local`. No Hub contract was changed.
