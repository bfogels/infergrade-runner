# Measurement readiness: capability versus speed

Policy `measurement_readiness_checkpoints_v1` in `python/runner-core/src/infergrade/measurement_readiness.py`. Applies to `run_infergrade`, which backs `infergrade run`, `run-config` and Hub jobs claimed by the listener.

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
- `infergrade run` and `run-config` print the reason and exit 75 (`EX_TEMPFAIL`), the speed bench's existing deferral code. Other failures are unchanged.
- `--resume` with the same output keeps completed profiles and reuses checkpointed capability answers when their inputs match. A completed bundle being reused is not re-checked.
- Every checkpoint, across resume attempts, is saved under `host_readiness` in `progress.json`.

## Scope and limits

- These are checkpoints, not monitoring. Nothing watches the host while a model runs, and nothing is stopped mid-run.
- The after-measurement reading can mark a speed result's timing as not verified in `progress.json` and on the console. It never changes, withholds or rescores the result record.
- Out of scope, recorded as `not_monitored` with a reason and never sampled:
  - simulated runs
  - container and cloud execution
  - adapters other than native llama.cpp
  - Linux and Windows, which have no pressure reading
- GPU memory, thermal state, swap growth and other processes are not checked.
- `infergrade speed` (`speed_bench.py`) keeps its v1 checkpoints unchanged. It still proceeds on an unreadable level. `speed_policy_agrees_with_speed_bench` documents that this is the only difference.
- Hub listener failures from a deferral still arrive as `worker_execution_failed`, with the reason in the message. No new Hub error code was added.
