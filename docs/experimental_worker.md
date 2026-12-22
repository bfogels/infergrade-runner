# Experimental worker

Runs typed benchmark jobs that the paired Hub queues for this machine. It is separate
from `infergrade start`: it uses its own queue, and normal runs, results and rankings
never see it. It does nothing unless you start it, and the Hub offers nothing unless its
operator switches a job type on.

| Job type | Runs |
|---|---|
| `public-benchmark` | One pinned panel, as in the [public benchmark lane](public_harness_lane.md) |
| `endpoint-performance` | A timed load, as in [endpoint performance](endpoint_performance.md) |

```bash
infergrade public-benchmark prepare
infergrade experimental-worker --setups setups.json
```

```json
{"setups": {"small-q4": {
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 8192, "gpu_layers": 99}}}}
```

The setup file stays here. When the worker asks for work, the Hub learns only the setup
**names**. A finished report says more; see [What is sent back](#what-is-sent-back).
`--once` runs at most one job and then stops.

## Which GPUs the worker uses

For a managed llama.cpp server, the worker uses the cards saved on this machine
in their saved order. An explicit `CUDA_VISIBLE_DEVICES` takes precedence,
including an empty value. Without either, CUDA keeps its usual visibility.
A missing or replaced selected card blocks new work. If the selection changes
during a claim or between attempts, queue a new job. Finished results can still
be sent. The worker cannot change the placement of an already attached server.

The worker keeps a digest of the requested visibility with local job state.
It does not send the card UUIDs to Hub. Visibility alone cannot establish
whether a server actually ran on each selected card.

## What the Hub can ask for

A job is a type, a setup name, and names and numbers from a closed list. A path, an
address, a command or an unknown field is refused by the Hub and again by this Runner.
The SciCode panels run code that the model wrote, in a closed container on this machine. The Hub
can ask for them only if you prepared them here with `--scicode`; see
[SciCode](public_harness_lane.md#scicode).
The worker never installs anything. If a benchmark is not prepared, the job fails and
says so. Examples that both sides must accept and refuse:
`python/runner-core/tests/experimental_jobs_v1.examples.json`.

Only the `paired_v1` protocol can be queued. `reference_v1` and `default_v1` need a sampler
quoted from a model card, which this job format cannot carry yet.

## No job runs twice

The Runner picks an id for each claim and saves it before asking. Asking again with the
same id returns the same job. The result is saved here before it is sent, and the Hub
confirms the job, the claim and the digest of the exact report.

| What happens | Then |
|---|---|
| Ctrl-C, also while the model loads | The job goes back to the queue and the worker stops. A panel continues where it stopped. A timed run starts over. |
| The Runner is killed or loses power | Start it again with the same `--state` folder: it picks up the same job and does not repeat what it finished. |
| The Hub cannot be reached or is overloaded | The worker keeps trying. A saved result or failure is sent again later. |
| You cancel the job in the Hub | The run stops within about 15 seconds, and nothing is sent. |
| The machine is busy or short of memory | The worker does not take a job, or gives it back. This does not count as an attempt. It looks again every minute. |
| Ten attempts without a result | The Hub marks the job as failed. |

**Beside the normal listener.** `infergrade start`, also when Desktop runs it, and this worker can be
on at the same time. Only one of them runs a benchmark at once. While a measurement runs, the listener takes no
job. While a normal job runs, from download to upload, this worker gives its job back and tries again
every minute. They see each other through one lock file, so both must run as the same user with the same
`INFERGRADE_HARNESS_CACHE_DIR`. Benchmarks started by hand take part too, see [machine admission](machine_admission.md).
A Runner in a container has its own lock file and is not seen.

Only the machine a job was made for can ever claim it. Jobs, replies and logs are kept
in `~/.infergrade/experimental-jobs`, or the folder given with `--state`. That folder is
how the worker knows what it already ran, so use one folder per machine and keep it.

If the pairing expires or is revoked, finished results stay in that folder, but a new
pairing counts as a new machine and cannot send them. The Hub accepts jobs for a machine
only after its worker has been started once.

## What is sent back

The lane's own report: the model label, digests of the model and server files, context
size and GPU layers, all settings, counts, timings, item ids and a memory summary. For an
attached server it includes its loopback address. It holds no questions, replies or file
paths. Reports must be marked experimental and not publishable, or the Hub refuses them.
When something fails, only a short fixed reason is sent.
