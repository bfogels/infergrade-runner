# Hub jobs

The Hub plans runs. Your paired machine claims them, runs them and sends the results back.

| Task | Where |
|---|---|
| Choose a machine, plan a run, review a recommendation | Hub |
| Execute a benchmark, recover a local job | Runner |
| Define schemas, protocols and result bundles | Runner |
| Manage accounts, accept uploads, control publication | Hub |

## Pair a machine

```bash
infergrade pair
```

Open the link that it prints, sign in, check the machine and approve it. `--start` begins listening at once.
With a code from the Hub in place of the link:

```bash
read -rs INFERGRADE_PAIR_CODE && printf '\n'
printf '%s' "$INFERGRADE_PAIR_CODE" | infergrade pair --pair-code-stdin
unset INFERGRADE_PAIR_CODE
```

The token of this machine goes to the Hub that it was paired with and nowhere else. `infergrade unpair` removes it.

## Take jobs

```bash
infergrade start                                 # listen until you stop it
infergrade run-job --run-id <run id>             # one job, then stop
```

Only one benchmark runs at a time. A job belongs to the machine that it was queued for.

**A list of runs without queueing each one.** An owner can grant a paired benchmark agent a bounded list on the Hub:

```bash
infergrade start --autopilot --execution-mode local_native
```

It works through the list and ends. The grant decides the models, tasks, downloads, number of jobs and expiry.
`--max-jobs` can narrow it and never widen it.

## Capability index jobs

Experimental. `infergrade start` takes ordinary jobs and [capability index](capability-index.md) jobs in turn, one job at a time. No option is
needed. What to know first, which it also prints each time it starts:

- **Results are public** on the Hub once its public index is open. Until then only your account sees them. Every index run that
  finishes here is [sent](capability-index.md#send-a-run-to-the-hub).
- **Each job's model is downloaded and kept.** The models that Runner lists take 1 to 37 GB each. The benchmark tools take about 1.2 GB more, once.
  A first Standard run of a 4B model needs about 5 GB of room. On NVIDIA cards the pinned server is
  another 0.8 GB to download, and takes more once it is unpacked.
- **Programs that the model wrote are run** to test them, [in a sandbox](sandbox.md) and nowhere else.

| Option | Use |
|---|---|
| `--no-capability-index` | Take ordinary jobs only |
| `--files <folder>` | Another folder for the models and servers, which has to be there. Default: `~/.cache/infergrade/capability-index`, which Runner makes |
| `--state <folder>` | Another folder for the jobs and their results. Default: `~/.infergrade/experimental-jobs` |

`--once`, `--autopilot` and `--simulate` take no index job.

- What holds for the [separate worker](#experimental-jobs) holds here too: Ctrl-C gives the job back, a killed job continues from
  the same `--state` folder, and a finished result is kept until the Hub has it. Use one of the two, not both, on one `--state` folder.
- If a program that the model wrote may still be running, the machine is on hold: the listener stays connected and takes **no job of either kind** until you
  have checked and ended the hold with the command that it prints. That ends only what it named: if anything was added since, the hold stays and
  is shown again. A hold also counts with
  `--no-capability-index`, for `infergrade worker` on a paired machine, and for the experimental worker. It does not stop what you start by hand, nor
  `--once`, `--autopilot` and `run-job`.
- Both queues are asked as the one machine that you paired. `start` refuses to begin while `INFERGRADE_RUN_TOKEN` is set, which is for one run,
  whichever kinds of jobs it takes. `--once` can still use it.
- If the Hub does not give index jobs to your account, if there is no pinned server for this machine, or if there is no Python that
  the benchmark tools can use, the listener says so once, goes on with ordinary jobs, and looks again every 30 minutes.
- If the folder for models goes away or is replaced, as with a drive that you take out, no index job is taken. One that is running goes back to the queue
  before anything more is downloaded, and nothing is written or made in the folder's place. Ordinary jobs go on.
- A job can change one setting of the index, to show what it does: thinking off, or one reply limit for every benchmark. The report names the change, and the run does not count as a reference run.
  Runner tells the Hub which model files can be asked without thinking, and refuses the job for any other. One reply limit goes only with a tier whose benchmarks all have the same one.
  Such a job names how many questions are asked at once, and the index's own time limit for a benchmark: `component_wall_seconds` is exactly 43200.
- It takes only jobs that name their own model. For your own `--setups`, use the separate worker.

- A job for `capability-index-v0.2.1` names its model file by its link and quotes the sampler from that file's own header. Runner takes one only where it
  fetches the models that jobs name. [What v0.2.1 is for](capability-index.md#what-is-counted).

The desktop app does the same while it listens: [capability index runs in the app](desktop.md#capability-index-runs).

## Pause

```bash
infergrade admission pause
infergrade admission resume
infergrade admission status --json
```

The current job goes on to its upload. Queued jobs keep their place. This also holds the capability index jobs of `infergrade start`:
none is started, and one that was cut off is not continued before you resume. The separate experimental worker does
not read this setting.

**Your own runs take part.** While a job or an experimental measurement runs, a benchmark that you start by hand does not
start and ends with status 75, so that you can try again. While one of yours runs, the listener takes no job. This holds for
one user on one machine: a Runner in a container or of another user is not seen.

## What is sent

For an ordinary run:

- **While it runs:** its progress.
- **When it ends:** the results and their summary, with the model and its address as given, settings, hardware, timings,
  scores and per-question results. For some benchmarks these include the letter the model chose. The bundle's manifest, a
  validation record and, when there is one, the record of the llama.cpp build go with them.
- **When it fails:** the error message. If the model did not load, that includes the last lines of the llama.cpp log.

Results and error messages **can contain folder paths** from this machine, and those often contain your user name. The model
file, the separate files with raw replies and a Hugging Face token saved in the app are not uploaded.
[What leaves your machine](../README.md#what-leaves-your-machine) also says what a paired machine tells about itself, and
why a model's address must hold no password or token.

A run can be public or private on the Hub. You choose that there.

## If something fails

The run's folder is kept. Restart `infergrade start`, and it retries the upload from the saved files. See
[troubleshooting](troubleshooting.md).

## Experimental jobs

A separate worker, or for the index alone [the listener](#capability-index-jobs), runs the [capability index](capability-index.md), [public benchmarks](benchmarks.md) and
[timed loads](speed-and-capacity.md) that a Hub queues. It exists only where the Hub's operator has switched it on. Its
results never enter normal rankings.

```bash
infergrade experimental-worker --capability-index --files /path/for/models
```

This takes capability index jobs that name their own model. The worker then **downloads the model, the pinned server and
the benchmark tools**, and runs programs that the model wrote [in a sandbox](sandbox.md). It sends each finished index run to the
Hub, where index results are [public once the public index is open](capability-index.md#send-a-run-to-the-hub).

A job for a model file that Runner does not list can also say how the reference run asks it to think: with its switch on, or at the highest of the
levels that its maker declares, and the page that says so (`reasoning`). The report names both. For a listed file Runner's own entry decides, and a
job that says anything else is refused before anything is downloaded. A job that says nothing is asked at the template's own default, and its report says that.
A job can have both this and one changed setting: a file's reference, and what was changed. Thinking is turned off only for a model file that Runner itself
lists with a way to do it, whatever the job says of another one.

For models that you prepared yourself, name them first. A job can then ask only for these names, and for no path, address
or command:

```bash
infergrade public-benchmark prepare
infergrade experimental-setup small-q4 --setups setups.json \
  --model-file /models/m.gguf --llama-server-path /path/llama-server --context-tokens 8192
infergrade experimental-setup --check --setups setups.json     # what can run, and why not
infergrade experimental-worker --setups setups.json
```

Add `--capability-index` to `experimental-setup` to allow the index for that model.

| What happens | Then |
|---|---|
| Ctrl-C | The job goes back to the queue. A benchmark or an index run continues later where it stopped, and a timed load starts over |
| Runner is killed or loses power | Start it again with the same `--state` folder. It picks up the same job |
| The Hub cannot be reached | A finished result is kept and sent later |
| You cancel on the Hub | The run stops within about 15 seconds |
| The machine is busy | The worker waits, or gives the job back |
| Memory has no room for the model | An index job that has asked nothing yet fails with `memory estimate exceeded available budget, run not attempted`. One that has begun goes back to the queue and continues when there is room. Neither says that the file cannot run here |
| A program that the model wrote may still be running | The job fails and the machine takes no more jobs. Check and end the processes it names, then run the command that it prints, `infergrade experimental-worker --clear-hold <name> --state <folder>` |

Jobs, replies and logs are in `~/.infergrade/experimental-jobs`, or the folder given with `--state`. Keep that folder: it
is how the worker knows what it already ran.

What is sent back is progress and the report: labels, digests, settings, counts, scores, also per question, times, and the
machine's cards, processor and memory. It holds no questions or replies. In the report of a capability index job, a reason
that names a local folder or user is left out. It also says which questions were answered right, by their place in the benchmark.

To send a capability index run that you started by hand, see
[send it to the Hub](capability-index.md#send-a-run-to-the-hub).
