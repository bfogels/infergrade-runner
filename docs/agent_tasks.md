# Agent tasks (experimental)

Runs pinned [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1)
tasks against one local model server. Harbor 0.30.0 starts each task in its own
container, its Terminus 2 agent writes every prompt and reads every reply, and the
task's own tests decide whether it passed. Runner picks the pinned tasks, the limits
and the server settings, and counts outcomes.

Results stay on this machine. They feed no score and appear in no ranking.

**Needs:** Docker with Compose, Linux on x86_64, Python 3.12 or 3.13, `git`, and free
disk for one task image at a time. Apple Silicon runs these images under emulation,
where some tasks fail for reasons that have nothing to do with the model.

```bash
infergrade agent-tasks prepare
infergrade agent-tasks run --request-file request.json --output runs/agent-one
infergrade agent-tasks run --request-file request.json --output runs/agent-one --resume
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

`tasks` is `sample_12`, `sample_30`, `all` or one task's name. The samples follow a rule
written in `runtime/public_harness/agent_tasks/terminal-bench-2.1.json`: sort by
difficulty, category and hash, then take even steps. No task is left out for its
length, its size or failing on some machine. `protocol` and `server` work as in the
[public benchmark lane](public_harness_lane.md).

## What is pinned and checked

- Every task by content digest, which Harbor reports back for each run.
- Every task image by registry digest. It is pulled for its task and removed after,
  unless it was already here.
- Harbor and all its dependencies by hash. Its telemetry is off.
- The sampler and the number of generated tokens, from the server's own log.

## Isolation

Generated commands run only inside the task's container. It gets no home folder,
credentials, Docker socket or model server.

A small guard container owns the task's network and refuses private, link-local and
carrier addresses, so a task cannot reach this machine, its network or cloud metadata.
**The Internet stays open,** because many tasks and their tests install packages. A
model could therefore look things up. Docker is the only wall between a task and this
machine, so use a machine that holds nothing sensitive.

## Outcomes

| Ending | Counts as |
|---|---|
| Tests ran after the agent finished or used all its turns | Passed or not passed |
| Tests ran after the agent ran out of time | Passed or not passed, shown as `out_of_time` |
| Anything else: container, Harbor or test failure | `ungraded`, so the run gets no score |

There is no score unless the tests ran for every scheduled task, and nothing is
retried. `unreadable_replies` counts replies the agent could not parse. A high number
points at the model's output format more than at its skill.

Ctrl-C or a reached limit stops the run and removes its containers. `--resume` keeps
finished tasks and starts the interrupted one again from scratch.

## Limits of this version

- Harbor has no token limit per task. Turns times reply length is the bound, and
  `total_output_tokens` covers the whole run.
- A longer `time_multiplier` makes results incomparable with published ones.
- 12 tasks measure cost. They say almost nothing about quality, and 30 say little.
