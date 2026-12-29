# Terminal-Bench

The model works in a terminal, and each task's own tests decide.

| | |
|---|---|
| Tasks | [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1): `sample_12`, `sample_30`, `all` or one task's name |
| Tool | Harbor 0.30.0 with its Terminus 2 agent |
| Needs | Linux on x86_64, Docker with Compose, 4 processors and 8 GB for Docker, Python 3.12 or 3.13 |

```bash
infergrade agent-tasks prepare
infergrade agent-tasks run --request-file request.json --output runs/agent-one
```

```json
{
  "request_version": "infergrade.agent_task_request.experimental_v1",
  "tasks": "sample_12", "trials": 1, "protocol": "paired_v1",
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 65536, "gpu_layers": 99},
  "limits": {"turns_per_task": 100, "output_tokens_per_reply": 8192, "total_output_tokens": 2000000,
             "wall_seconds": 43200, "time_multiplier": 1, "free_disk_gb": 30}
}
```

**The task's container has Internet access.** Read [what that means](../../../docs/sandbox.md#terminal-bench) and use a machine
that holds nothing sensitive. `"traffic_gb": 20` in `limits` caps the traffic.

**Grading.** Passed or not, by the task's tests, also when the agent ran out of time. There is no score unless every scheduled
task was graded. `--resume` runs a task again only if the model had no real turn at it.

**Watch for**

- Keep the machine awake. A deadline that passes during sleep costs the grade.
- 12 tasks show what a run costs and say almost nothing about quality.
- A server that hangs looks like a slow model. Look at `out_of_time` with `replies_without_an_end`.
- Do not update Runner between a stop and `--resume`.

## Terminal-Bench 4.1

Another, harder set. **It has not been run here yet.** Add `"benchmark": "terminal-bench-4.1"` to the request, with `sample_6`,
`sample_12`, `all` (52 of its 66 tasks) or one name. First play the tasks' own solutions, without a model:

```bash
infergrade agent-tasks prepare --benchmark terminal-bench-4.1
infergrade agent-tasks oracle --benchmark terminal-bench-4.1 --tasks sample_6 --output runs/tb4-solutions
```

The agent gets one hour for a task and not the published eight, so scores do not compare with published ones. Its tests run in a
second container outside the network guard. Docker needs 8 processors and 8 to 16 GB.

A second agent, Pi, is prepared and switched off.
