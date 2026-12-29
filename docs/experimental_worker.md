# Experimental worker

Runs typed benchmark jobs that the paired Hub queues for this machine. It is separate
from `infergrade start`: it uses its own queue, and normal runs, results and rankings
never see it. It does nothing unless you start it, and the Hub offers nothing unless its
operator switches a job type on.

| Job type | Runs |
|---|---|
| `public-benchmark` | One pinned panel, as in the [public benchmark lane](public_harness_lane.md) |
| `endpoint-performance` | A timed load, as in [endpoint performance](endpoint_performance.md) |
| `capability-index` | One run of the capability index for one model file: the benchmarks of one tier. See [The capability index](#the-capability-index) |

```bash
infergrade public-benchmark prepare
infergrade experimental-setup small-q4 --setups setups.json \
  --model-file /models/m.gguf --llama-server-path /path/llama-server --context-tokens 8192
infergrade experimental-worker --setups setups.json
```

`experimental-setup` gives one model and server a name. It reads both files, records their
SHA-256 and adds the setup to the file, which looks like this (a setup for the capability index holds
[one entry more](#the-capability-index)):

```json
{"setups": {"small-q4": {
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 8192, "gpu_layers": 99}}}}
```

It starts nothing and sends nothing. It refuses what the worker would refuse, and it changes a setup
that is already there only with `--replace`. Wait until a download has finished: the command notices a
file that changes while it is read, but not a download that has paused. If you replace the model file or update the server, run
it again: a job fails if the SHA-256 of either no longer matches. The worker reads the setup file only
when it starts, so start the worker again after a change.

`infergrade experimental-setup --check --setups setups.json` writes nothing and uses no network. It says
for each setup and each benchmark why it cannot be used now, or `null` if it can, and ends with 0 only if
everything can. It does not compare the SHA-256 of the model and the server. Each job does that.

The Hub takes at most 64 setups from one machine. The command adds no more than that to a file, and
`--replace` still changes one. If a file has more, for example because it was written by hand, the worker
offers none of them and says so, because it does not choose which ones to leave out. It still finishes a
job that it claimed before and sends the result. Remove some setups from the file and start the worker again.

The setup file stays here. When the worker asks for work, the Hub learns the setup
**names**, and for a setup that allows the capability index also that it does, with the sampler if the setup
names one; see [What the worker tells the Hub](#what-the-worker-tells-the-hub). A finished report says more; see
[What is sent back](#what-is-sent-back).
`--once` runs at most one job and then stops.

**What it prints.** The worker says on stderr what it does, beside the lines of the benchmark that runs. It never prints a token:

```text
worker started: Hub api.infergrade.com, this machine is Mac Studio
offers 1 setup for endpoint-performance, public-benchmark and capability-index jobs that name their model
models and servers that it fetches are kept in /Volumes/E/infergrade/files
This worker sends each finished index run to InferGrade. Index results are public there once its public index is open; until then ...
waiting for jobs
job xjob-0123456789abcdef: capability-index, tier quick, batch 2, model spark-x2.6-4b
...
delivered the report of job xjob-0123456789abcdef to the Hub
```

**A model that this machine has no room for.** Nobody watches a worker, so on a Mac a capability index job whose memory estimate has no room for even one question at a time is not started. It fails
with `memory estimate exceeded available budget, run not attempted`, before anything is prepared or fetched where that is known by then. That is what this machine could give at that moment. It is no
score, and does not say that the file cannot run here: `infergrade capability-index run` starts it with a warning. On NVIDIA cards the same is looked at once the model's server has said what it takes.

The same rule holds before every later start of a model server in the job, by a reading made for that start and for the number at once that it is started with. A reading from before a measurement, a wait or
another benchmark does not count. Where not even one question fits, nothing more is started. Where fewer fit than the run had chosen by itself, a run that has not asked yet begins with as many as fit, and the
report says so (`at_once_chosen.capped`, from what to what). Once the run has asked a benchmark with a number, it asks every later one of the same context with that number, also after a stop
and whatever a later measurement would prefer. Where that many do not fit, it stops, and goes on when they do. Where the job names a number at
once (`slots`), that number has to fit. It is never lowered: too little memory for it ends the job in the same way, and a benchmark whose server cannot load the model for it has no score, with that as the reason.
(Under an older index that asks again what ran out, a later, larger reply limit may ask fewer at once, as in a run by hand, and the report says so.) Memory has four endings, and they are four different events:

| What is said | What happened | The job in the Hub |
|---|---|---|
| `memory estimate exceeded available budget, run not attempted` | Nothing was asked. | Failed. No report. |
| `run started, stopped before the next benchmark because the memory estimate exceeded available budget, 2 of 4 benchmarks complete (GPQA Diamond, MMLU-Pro)` | The estimate had no room for the next start. Nothing that was running was ended. | Back in the queue with that reason. No report yet. What was asked stays in the job's folder, and the same job goes on from there on this machine and asks no finished benchmark again. |
| `run stopped before the next start because the free memory or the model's own memory figure was unavailable, 0 of 4 benchmarks complete` | On a Mac: macOS gave no figure for its free memory, or the model's server did not show what it takes. Whether there is room is not known, so nothing was started. | Back in the queue with that reason, and what was asked is kept. This counts as an attempt, so the Hub ends the job as failed after ten. |
| `started, stopped at the memory guard, because memory pressure was critical`, beside a benchmark in the report | A benchmark was being asked, and the memory guard ended it, because the machine itself said that memory was short. | The report is sent, and that benchmark has no score. |

A job that was given back is claimed again after a minute, and the memory is looked at before anything is started. An attempt that finds still no room asked nothing and does not count as one, so the job waits
for as long as it takes. The Hub hands out this machine's oldest job first, so it also keeps the later ones waiting: cancel it in the Hub to let them through. A worker that takes
a job up again says which of the four it was: `this machine had this job before: ...`.

**Index results are public once the Hub's public index is open.** Until then only your account can see them. A worker that offers the capability index says so once when it starts, before it asks for a job: what anyone can read, what is never shown (your
name, this machine's name and the model's answers), which questions were answered right (by their place, sent to compare runs and not shown), that for public runs InferGrade may ask Hugging Face about the repository and revision in the report, and that a run by hand sends nothing. One that no longer offers the index and still has an index report to send says it before it sends that. The desktop app shows none of the worker's lines but the one of the job that it runs.

A job that ends otherwise has a line that says so with the reason, such as `failed job ...: the model file could not be
fetched` or `gave job ... back to the queue: interrupted`. While nothing changes, `waiting for jobs`, or why the
worker waits, comes again only every five minutes. A file that is fetched has a line `fetching ...`, and one that is there
already `using the model file already in <folder>` or `using the server already in <folder>`.

**Which Hub gets the token.** The token of this machine's pairing goes to the Hub it was paired with and nowhere else. Scheme,
host and port must be the same; case, the scheme's usual port, a dot after the host name and the spelling of an IP address make no
difference. `localhost` and `127.0.0.1` are two hosts, and two ports of one host are two Hubs. With another `--api-url` the worker
stops with one sentence before it sends anything, and so does every other Runner command. The token is known by its value, so a copy of it in an environment variable
is refused in the same way. A different token, given for that Hub in `INFERGRADE_RUN_TOKEN`, `INFERGRADE_HUB_TOKEN` or `INFERGRADE_API_TOKEN`, is sent to the
address you name: that is your choice. No token follows a redirect, and the worker follows none.

**Without a setup file.** To run the capability index for models that nobody prepared on this machine, start the
worker with `--capability-index`:

```bash
infergrade experimental-worker --capability-index --files /Volumes/E/infergrade/files
```

A capability index job may then name its model itself, and this machine fetches it; see
[A model that the job names](#a-model-that-the-job-names). `--files` is the folder for the models and servers that
the index run fetches, by default `capability_index_files` in the state folder. Files that are there already are used,
also those of an `infergrade capability-index run --files` by hand. Give `--setups` as well to take the
other kinds of job too. A worker needs one of the two. With `--setups` alone nothing changes: no job can make it
fetch a model.

**In the desktop app** the same three steps exist as commands for its window, which does not show them
yet: write a setup, prepare a benchmark, run the worker. The setup file is `experimental-setups.json` in
Runner's settings folder. Only one step runs at a time, and the app stays open until it has ended. Stop ends
the worker in order on macOS and Linux. On Windows it ends it by force, as in the second row below.
The app shows fixed sentences of its own and never the text that a process printed.

**`--only-ready`**, which the app always uses, keeps the worker to work that can really run. Before each
claim, also after a restart, it offers the Hub only:
- setups whose server Runner starts itself and whose two files are there. A server that somebody else runs is
  not offered.
- speed jobs if aiperf and evalscope are prepared, and questions if evalscope is prepared.
- the capability index if a usable setup allows it and this copy of Runner carries the files its run reads. Nothing
  has to be prepared for it: its run prepares what it asks.

With nothing to offer it does not start. A job that was claimed before and is not possible any more goes back
to the queue and does not fail. A finished result is still sent. Questions that need another benchmark, such
as Inspect, fail with that reason before a server starts, because the Hub's queue does not say which
questions a machine can ask.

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
address, a command or an unknown field is refused by the Hub and again by this Runner. The one exception is
a capability index job, which may name [a model file on Hugging Face](#a-model-that-the-job-names) in the place of a setup.
The SciCode panels run code that the model wrote, in a closed container on this machine. The Hub
can ask for them only if you prepared them here with `--scicode`; see
[SciCode](public_harness_lane.md#scicode).
For a panel or a timed load the worker never installs anything. If a benchmark is not prepared, the job fails and
says so. The capability index is the exception, and only for a setup that allows it: its run fetches and
installs what it asks. Examples that both sides must accept and refuse:
`python/runner-core/tests/experimental_jobs_v1.examples.json`. The Hub keeps a copy, and the two must be the same
byte for byte. Two of its capability index jobs name an older index, `candidate.3`: they are valid jobs, and no current
Runner says it runs that index.

A panel can be queued under the `paired_v1` protocol only. `reference_v1` and `default_v1` need a sampler
quoted from a model card. Only a capability index job carries one, and it runs under `reference_v1` alone.

## No job runs twice

The Runner picks an id for each claim and saves it before asking. Asking again with the
same id returns the same job. The result is saved here before it is sent, and the Hub
confirms the job, the claim and the digest of the exact report.

| What happens | Then |
|---|---|
| Ctrl-C, also while the model loads | The job goes back to the queue and the worker stops. A panel or an index run continues where it stopped. A timed run starts over. |
| The Runner is killed or loses power | Start it again with the same `--state` folder: it picks up the same job and does not repeat what it finished. |
| The Hub cannot be reached or is overloaded | The worker keeps trying. A saved result or failure is sent again later. |
| You cancel the job in the Hub | The run stops within about 15 seconds, and nothing is sent. |
| The machine is busy or short of memory | The worker does not take a job, or gives it back. This does not count as an attempt. It looks again every minute. |
| Ten attempts without a result | The Hub marks the job as failed. |
| A program that the model wrote may have been left running | The job fails, and the machine is on hold until a person has looked. See [below](#when-a-program-may-still-be-running). |

### When a program may still be running

On a Mac, Runner stops if it cannot tell whether everything that a LiveCodeBench program started has ended
([what it does](livecodebench.md#in-a-sandbox)). For this worker that is not an interruption, and nothing goes on by itself:

- The job fails in the Hub. It does not go back to the queue. The Hub gets one fixed sentence: "a program that the model wrote may
  still be running on this machine, and its worker takes no job until a person has checked there". The PIDs, the
  problem's name and every folder stay in this worker's output and files.
- The worker ends, with 4 as after any failed job under `--once`, or with 3 if the Hub could not be told.
- The machine is on hold. No experimental worker, with a setup file or without one, claims a job of any type, because what is left would take processors
  and memory from a timed load as much as from an index run. A worker that is started says why and ends with 2. One
  that is running a job stops it, and that job goes back to the queue.

The worker's output names the PIDs and the command. Check and end those processes, then:

```bash
infergrade experimental-worker --clear-hold --state <the worker's state folder>
```

Only this command ends the hold. It runs no job and asks the Hub nothing. The hold is `cleanup-hold.json`, once in the state folder and once
in the benchmark cache, which all workers of one user share. Either one holds, also if it cannot be read, and the
command removes both. It does not check that the processes are gone.

Then start the worker again. It takes new jobs. The failed job stays failed in the Hub, so queue a new one, which begins in
a new folder. What the failed one measured is in `<job id>/index` in the state folder. If the Hub had not heard of
the failure, or puts the same job back in the queue, that job continues there. A worker with another
`INFERGRADE_HARNESS_CACHE_DIR` and another state folder, a Runner in a container, `infergrade start` and
benchmarks started by hand are not held. Nor is `infergrade capability-index deliver`, which starts nothing.

**How far a run is.** While a job runs, the worker tells the Hub every 15 seconds that it still has it. For a
capability index job that message also says how far the run is, as the run itself prints it:

```json
{"claim_id": "<32 hexadecimal digits>",
 "progress": {"component": "gpqa_diamond", "answered": 31, "of": 50, "done": 1, "components": 4}}
```

`component` is the benchmark being asked, by its name in the index's definition, and `done` how many of the run's
`components` came before it. `answered` and `of` count the asking that is going on: a benchmark that asks again
what ran out of room begins a new count, of those questions only, so both numbers can go down. From the second asking on, three fields more say why:

```json
{"component": "gpqa_diamond", "answered": 1, "of": 25, "done": 1, "components": 4,
 "asking": 2, "reply_limit": 32768, "cut_off_at": 8192}
```

`asking` counts from 1, `reply_limit` is the limit of this asking in tokens, and `cut_off_at` the limit at which the replies that are asked again were cut off.
All three are absent on the first asking. A Hub that does not know them ignores them.

Before the first question `progress` is a stage, with none of the fields above. While the model or the server is fetched it says how much of the file is
there, as `"fetching_model"` or `"fetching_server"`, and otherwise `"preparing"`:

```json
{"stage": "fetching_model", "bytes": 5368709120, "of_bytes": 22017163264}
```

A run on a Mac looks at its memory and measures how many questions at once are fastest before a benchmark's first question, once for each context that the benchmarks
need. Meanwhile `progress` says `{"stage": "preparing"}`, also between two benchmarks. That takes one to three minutes where nothing is kept
yet, and the measurement itself ends after 300 seconds at the latest. The claim is renewed every 15 seconds from a thread of its own all the while. The report says
how the number was chosen. A job that names `slots` skips the measurement, and its report says that. The memory is still looked at, for whether it holds that number.

`progress` is left out for other job types. A Hub that does not know the field ignores it. If one refuses it (HTTP 400 or 422), the worker sends the
same message without it at once, leaves it out for the rest of that claim and says so once.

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

## The capability index

A `capability-index` job asks for one run of the [capability index](capability_index_run.md): the benchmarks
of one tier, for the model file of one setup, under `reference_v1` (thinking on, the sampler from the model's
card). The worker calls the index run for it, the one behind `infergrade capability-index run`, and sends back the
report that the run wrote.

```json
{"job_version": 1, "type": "capability-index", "setup": "small-q4",
 "index": "capability-index-v0.2", "tier": "quick", "protocol": "reference_v1",
 "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
             "source": "https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md"},
 "limits": {"component_wall_seconds": 43200}}
```

**What the setups file needs.** A setup runs the index only if it says so, with a third entry beside `model`
and `server`:

```json
{"setups": {"small-q4": {
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 8192, "gpu_layers": 99},
  "capability_index": {"sampler": {"settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                                   "source": "https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md"}}}}}
```

`experimental-setup` writes it with `--capability-index`, and the sampler with `--sampler
temperature=0.6,top_p=0.95,top_k=20 --sampler-source <link>`. The sampler is optional: `"capability_index": {}`
allows the index with whatever sampler a job quotes, within the lane's rule for one (a temperature, only
settings a model card can name, at most three decimals, a Hugging Face link at a fixed revision). If the setup
names a sampler, a job that quotes another one fails and nothing runs. The entry may hold nothing else, and only
a setup whose server Runner starts itself may have it, because the run needs the model file. The worker names
`capability-index` to the Hub only if some setup has the entry. `experimental-setup --check` then lists the job
type too.

**Options.** A job may hold four fields more. Each is optional, and a job without them is what it was before.

| Field | Means |
|---|---|
| `batch` | A whole number from 1 on, with tier `quick` only: ask [batch N](capability_index_batches.md) of each benchmark, as `run --batch N` does. The word `next` is not taken: the Hub names the number. |
| `slots` | 1 to 16: how many questions are asked at once, as `run --slots` does. Without it the run chooses. |
| `model` | In the place of `setup`: the model itself. |
| `index_sha256` | The SHA-256 of the definition file of `index`: the job is for this very version. See [Which definition](#which-definition). |

### Which definition

A job names its index, and its `tier` by the id that is stored, never by the name that a person reads. `index_sha256` adds the version. What the worker makes of it,
before it fetches or starts anything:

| The job names | Then |
|---|---|
| the current index or `capability-index-v1.0-candidate.16`, without a version | It runs, as before the field. Their files never change. |
| one of these or an offered draft, with the version that this Runner has | It runs. |
| the same name with another version | Refused: "this Runner's capability-index-v0.2 is another version than the job names". |
| a draft without a version | Refused: "a job for a draft of the index must name its version, and this one does not". A draft changes under one name. |
| a draft that the worker was not started with | Given back, not failed, and no attempt is used: "not started: this worker was not started with --offer-draft ...". What it asked before is kept. |
| an index or a tier that this Runner does not have | Refused: "this Runner does not know that index or tier". |
| an older index that it still has a file of | Refused: "this Runner's index run asks ... under reference_v1, and no other index". |

**A draft** is offered and run only by a worker that was started with its full name:

```bash
infergrade experimental-worker --capability-index --offer-draft capability-index-v0.1-stable-ids
```

The worker says so when it starts. No setting and no environment variable does the same, and the desktop app does not do it.

**The file is read once for a job.** What was checked against `index_sha256` is what the run works by, to its end. A draft's file that is changed meanwhile
changes nothing of that job; the next claim offers the new version, and a job for the old one is refused. A run that was begun under one version of a draft is
not continued under another, by a job or by hand.

**The report names the definition**, by name and SHA-256: `setup.definition` is the one that the run was asked under, and `index.index` with
`index.definition_sha256` the one that it is read with. A Hub can hold the first to its job as it holds `setup.model.sha256`.

### A model that the job names

Either a built-in model of the index run, by its name and SHA-256, or one GGUF file by its link:

```json
{"job_version": 1, "type": "capability-index", "model": {"builtin": "spark-x2.6-4b", "sha256": "<64 hexadecimal digits>"}, "batch": 2, "slots": 4,
 "index": "capability-index-v1.0-candidate.16", "tier": "quick", "protocol": "reference_v1",
 "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
             "source": "https://huggingface.co/XHToken/Spark-X2.6-4B/blob/12ccdad6047e5a42fc84915b73ec854b50b6cba5/README.md"},
 "limits": {"component_wall_seconds": 43200}}
```

```json
"model": {"label": "my-model-q4_k_m", "sha256": "<64 hexadecimal digits>", "size_bytes": 2600225280,
          "url": "https://huggingface.co/ORG/MODEL-GGUF/resolve/<40-digit commit>/My-Model-Q4_K_M.gguf"}
```

- **The job's own `sampler` decides.** It is in every index job, it is what the run samples with, and the report
  repeats it. A built-in model names its sampler, and a job for it must quote the same one, as for a setup that
  names one. A linked model may hold a `sampler` of its own, and then it must be the job's.
- **A built-in model is a name and a file.** Two versions of Runner can know one name with two files. So the Hub names the SHA-256 that this
  worker offered for the name when the job was queued, and a worker whose own file is another refuses the job before it fetches or starts anything: "this Runner's built-in
  model spark-x2.6-4b is another file than the job names". A job without the SHA-256, from an older Hub, is still taken. The report names the SHA-256 of the file that was asked.
- **What is refused:** another host, a branch or a short revision in place of the full commit, a file that is no
  GGUF or one part of several, a link with a query, a path, a `file://` link, and a model without its SHA-256 or size.
- **Fetching** is the index run's own: a broken download continues, and the SHA-256 decides. No more bytes are written than the job's `size_bytes`, whatever the
  server sends. An answer with another length, or with another part of the file than was asked for, is refused. What does not have the size and the SHA-256
  is removed and the job fails. A linked file is stored under its name with the first 12 digits of
  its SHA-256, because many repositories name their files alike. A GGUF file in the folder with the right
  size and SHA-256 is used under whatever name it has. A file with other content is never written over: the model then gets a name with
  a number behind it, `-2` to `-9`, and if all are taken the job fails. An unfinished download has part of its SHA-256 in its name and is continued only for that very file.
  A finished one gets its name in one step that fails if somebody took the name meanwhile. On a disk without hard links and without such a rename, as exFAT on macOS, that is a copy,
  so for that moment the disk needs room for the file twice. If it has none the download is kept and nothing is copied. If the copy breaks off, the job fails, and an empty or incomplete file stays
  under the name: this worker's output says where. The next try needs nothing removed. Remove that file only if you have made sure that it is the incomplete copy. It is never used as the model and never removed for you, because somebody else's file could have taken the name.
  A job whose model does not fit on the disk fails before anything is fetched. Nothing deletes a fetched model.
- Hugging Face is asked without an account, so a model behind a licence gate cannot be fetched.
- A label, a link and a sampler source are all that a job can say about the model. The server is the pinned one, as for a setup.

**What a setup means for this job.** The model file, its label and its SHA-256, which the run checks before it
asks anything. The server is not the setup's: the run starts the llama-server that the index pins, which it
fetches once, with the context each benchmark needs. The setup's server program, context size and GPU layers are
not used. The cards are the worker's, as [above](#which-gpus-the-worker-uses), handed to the run by their
numbers: the saved selection, or the cards an explicit `CUDA_VISIBLE_DEVICES` names by number or full UUID, or
all cards without either. The run's own default of one card does not apply. The seed is 1, and the number of
questions at once is the job's `slots` or the run's own choice.

**What runs.** The benchmarks of the job's tier, or of its batch, in the index's own order, with the index's own reply limits, and
`component_wall_seconds` as the most time for one benchmark (the run's `--hours`). Nothing that runs only on
request: no Terminal-Bench, no AutomationBench, no BFCL. As in a run started by hand, LiveCodeBench is left out where the machine has
no sandbox for the model's programs, tau2 retail where memory is too little for the second model, and in the full
tier SciCode where Docker is not running. The report then names what was not measured, and its index is an
estimate, as every index of the quick tier is, because that tier does not ask MRCR.

**The index runs programs that the model wrote, on this machine.** LiveCodeBench, in every tier, tests them in a
sandbox and nowhere else: macOS's own, Linux's own where the kernel allows it, or a container that the run builds
where Docker is running ([what each sandbox does](livecodebench.md#in-a-sandbox)). SciCode, in the full tier,
tests them in a closed container. Allowing the index for a setup allows both. A job asks a tier and nothing that
runs only on request, so it never asks the extension, whose agent tasks run in containers of their own.

**Which index.** A job can name the index that this copy of Runner defines as its current one, today
`capability-index-v0.2`, or the last candidate, `capability-index-v1.0-candidate.16`. A job that names an older index is accepted as a job if Runner still has
that index's definition file, and then fails with the reason that the run asks no other index. A job for an
index or a tier without a definition here is refused like any job outside the vocabulary. A batch that no benchmark
of the quick tier has fails with the number of batches there are. Some benchmarks have fewer than others: the
report of batch 5 holds IFBench and LiveCodeBench and says that every GPQA Diamond question is in batches 1 to 4.

**Which copies of Runner can run it.** The run is part of Runner's Python package. Beside it, it reads files:
the index's definition, the panels of its tiers, the lock files of the benchmark tools, the sandbox and container
files of LiveCodeBench and SciCode, and the list of pinned servers. A checkout has them, and so has a Runner
installed on Linux with `scripts/install.sh`. The desktop app carries them from the first release built after
this change; none has been built and tried yet. A copy that lacks one of them does not name the job type to the
Hub, and a job that reaches it anyway fails with "this copy of Runner does not carry the capability index run". See
[From an installed Runner](capability_index_run.md#from-an-installed-runner).

**It fetches and installs.** On first use the run installs the benchmark tools (about 1.2 GB, into the harness
cache, with a Python 3.11 to 3.13 found on the PATH) and fetches the questions of GPQA Diamond and LiveCodeBench
(124 MB), from the standard tier on MRCR's conversations, in the full tier SciCode's test data and container, the
pinned server (0.8 GB) and the model that plays the customer in tau2 retail (2.6 GB). Where the machine's own
sandbox cannot be used and Docker is running, it also builds LiveCodeBench's container (about 1.5 GB). The server
and the customer model go to `capability_index_files` in the worker's state folder, or the folder given with `--files`, once for all jobs. Each job's
run is in `<job id>/index` in the state folder, with its questions, replies and logs, the text report and the
page. They stay there.

| What happens | Then |
|---|---|
| The memory estimate has no room for the next benchmark | The job goes back to the queue with what it has measured, and continues there when there is room. See the three endings under "A model that this machine has no room for" above. |
| The run is stopped, or the job is cancelled in the Hub | As for a panel. The same job, claimed again, continues in its folder, and no finished benchmark is asked again. |
| The run stops because a program that the model wrote may still be running | The job fails and the machine is on hold until a person has looked, see [above](#when-a-program-may-still-be-running). |
| The machine stays busy with another benchmark or model server for 30 minutes, or another run holds the benchmark lock, as the normal listener does from download to upload | The job goes back to the queue with what it has measured. This does not count as an attempt. |
| A benchmark gave up on a busy machine, and by the next claim this machine can no longer ask it | It is left out with that reason and the job is done with what it has: it does not go round as "busy". |
| The run cannot start: no Python for the benchmark tools, the model file is gone or is not the one the setup names, the pinned server or the job's model cannot be fetched | The job fails. The Hub gets a short fixed reason, and the run's own sentence is in this worker's output. |
| The run asks no question at all, for example because the server exits while it loads the model | The job fails in the same way, and no report is sent. |
| The run ends without a whole index: a benchmark ran out of its time, could not be prepared or was left out | The report is sent. It says what is missing, and whether the index is partial or an estimate. |

### What the worker tells the Hub

A job type and setup names do not say whether an index job can run here: the index or the tier may be one this
Runner does not have, the setup may not allow the index, or it may name another sampler. So each time the worker
asks for work and names `capability-index`, its request also carries `capability_index`:

```json
{"claim_id": "<32 hexadecimal digits>",
 "types": ["endpoint-performance", "public-benchmark", "capability-index"],
 "setups": ["big-q8", "other-q4", "small-q4"],
 "ready": ["big-q8", "other-q4", "small-q4"],
 "capability_index": {
   "report_format": "infergrade.capability_index_run.candidate_8",
   "indexes": {"capability-index-v0.2": {"protocol": "reference_v1", "tiers": ["quick", "standard"]},
               "capability-index-v1.0-candidate.16": {"protocol": "reference_v1", "tiers": ["quick", "standard", "full"]}},
   "setups": {"big-q8": {},
              "small-q4": {"sampler": {"settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                                       "source": "https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md"}}},
   "options": {"batch": 10, "slots": 16, "model_fetch": true, "ready": true, "builtin_identity": true,
               "builtin_models": {"spark-x2.6-4b": {"label": "spark-x2.6-4b-q4_k_m", "sha256": "<sha256>", "size_bytes": 2600225280,
                                                    "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0}, "source": "https://..."}}},
               "free_disk_bytes": 500000000000, "memory_bytes": 38654705664, "model_memory_bytes": 28991029248,
               "machine": {"accelerator": "metal", "system": "Darwin", "machine": "arm64", "chip": "Apple M5 Max", "gpus": [], "cpu_count": 18, "memory_bytes": 38654705664}}}}
```

- `report_format` is the name of the format this Runner's run writes its report in, the report's own `version`.
  A Hub that cannot read that format can keep the job. Without this, the run would take its hours and the report
  would be refused when it is sent.
- `indexes` is this Runner's current index and the last candidate, each with the one protocol a job may name and the
  tiers in the definition's order. It never names a draft, so a Hub from before `definitions` never hears of one.
- `definitions` holds every index that a job can name here, those two and each draft that the worker was started with:

  ```json
  "definitions": {"capability-index-v0.2":
                    {"sha256": "<sha256>", "protocol": "reference_v1", "state": "released", "default": true, "draft": false,
                     "tiers": [{"id": "quick", "name": "Standard"}, {"id": "standard", "name": "Complete"}], "first_tier": "quick", "batches": 10},
                  "capability-index-v1.0-candidate.16":
                    {"sha256": "<sha256>", "protocol": "reference_v1", "state": "candidate", "default": false, "draft": false,
                     "tiers": [{"id": "quick"}, {"id": "standard"}, {"id": "full"}], "first_tier": "quick", "batches": 10},
                  "capability-index-v0.1-stable-ids":
                    {"sha256": "<sha256>", "protocol": "reference_v1", "state": "draft", "default": false, "draft": true,
                     "tiers": [{"id": "quick", "name": "Standard"}, {"id": "standard", "name": "Complete"}], "first_tier": "quick", "batches": 10}}
  ```

  `default` marks the current one. A tier's `id` is what a job names, and `name`, where the definition gives one, what a person reads.
  A batch goes with `first_tier`, up to `batches`. A claim with this field takes a job with `index_sha256`. A Runner from before it refuses every
  job that has one, so a Hub sends it only to a worker whose claim has `definitions` with that very SHA-256.
- `setups` holds the offered setups that allow the index, each with its `capability_index` entry as the setup file
  has it: `{}` for any sampler a job quotes, or the one sampler the setup names. A setup that is not in it does not
  allow the index. Here that is `other-q4`.
- `options` is what a job may ask beside that. `batch` is the highest batch that some benchmark of the quick tier has
  here, `slots` the most questions at once, and `model_fetch` whether the worker was started with `--capability-index`.
  `ready` is for a job that names its model what the list `ready` is for setups: whether it could start at this moment.
  `builtin_identity` says that a job may hold a built-in model's `sha256` and is refused where it is another file's. A Runner from before
  that leaves it out and refuses every job with that field, so a Hub that names the file gives such a worker no job for a built-in model.
  `builtin_models` are the ones this Runner knows, also where it may not fetch them. `free_disk_bytes` is the free disk where
  fetched models go and `memory_bytes` the machine's main memory. Either is left out if it is not known, and neither decides
  whether a job fits: a model may be there already. `model_memory_bytes` is the memory that a model is loaded into: on a Mac what
  Metal lets a model use, on NVIDIA cards the whole memory of the cards that a job would use, and without a card the main memory. On a Mac where Metal's figure cannot be read it is the main memory too.
  It is left out if it is not known. A model needs room for its context beside its file, so a file that is smaller can still not fit.
  `machine` is the hardware and the system as a report's `setup.machine` has them, from the same code: `accelerator`, `system`, `machine`, `os`, `chip`, `cpu_count`,
  `memory_bytes`, the main memory, and `gpus`, each card with `index`, `name`, `memory.total` (in MiB, as text) and `driver_version`. On NVIDIA cards it also has `cards`, the numbers of
  the cards that a job would use now, as a report's `setup.cards` has them: `"0,1"`. That is the saved selection or CUDA_VISIBLE_DEVICES, and without either every card. What the machine does not say is left out, and Python's version always is. It holds no name of the machine or
  of a person and no serial number. The card or processor that a benchmark's own row names in a report is read from the server's log, so it is not here.

**Older and newer sides.** A job is a closed list of fields, so a Runner from before `options` refuses a job that has
`batch`, `slots` or `model`, and a Hub from before them refuses to queue one. `job_version` therefore stays 1: a Hub hands such
a job only to a claim whose `options` cover it, and jobs without the new fields are the same on every version. A Hub that does
not know `options` does not look at it.

A job without those fields fits if its index is in `indexes`, its tier and protocol are that index's, its setup is in `setups`, and the
setup names no sampler or the job's own. A sampler is the same when it has the same settings with the same values,
`20` and `20.0` being one value, and the same source. A job that names its model needs no setup: it fits if `model_fetch` is
true and, for a built-in model, the claim names it with the job's sampler and the job's `sha256`, and has `builtin_identity`. A `batch` or `slots` must be at most the number in `options`. A job for a
draft, or one with `index_sha256`, fits by `definitions` in the place of `indexes`: the same name, version, tier and protocol, and a `batch` with `first_tier` alone. The Hub can hold a job against this when it is queued and when
it is handed out. `python/runner-core/tests/experimental_offer_v1.examples.json` has one such request with jobs
that fit and jobs that do not, and under `with_definitions` the same request with that field and rows for it. Runner's tests run them: the first all run, and the others all fail before the
run is called.

If the run cannot be loaded, the request names no index, no format and no `definitions`, and no job fits.
The worker leaves `capability_index` out when it does not name the job type. With more than 64 setups in the file it
offers no setup, as [above](#experimental-worker), and `setups` is then empty. A Hub that does not read
`capability_index` is not affected by it: it pairs any job type a machine names with any of its setups, as before,
and a job that does not fit then arrives and fails, for example with "this setup does not allow the capability
index". Nothing runs.

This is the one thing of the setup file beside the names that the Hub learns before a report: which setups allow
the index, and for a setup that names a sampler its settings and the link to the model card, which names the
model's repository. No file, folder, digest or server setting of a setup is in it. Of the machine the claim says how much
memory it has, how much of it a model can use, how much disk is free, and which chip, cards and system it has.

## What is sent back

For a capability index, `index-report.json` as the run wrote it, and nothing else of the run's folder. It holds
the index with its interval and what was not measured, and for each benchmark its panel, score, interval,
counts, timings and remarks. It names the model by its label, the name of its file without the folder, and its
SHA-256. It holds the sampler, the pinned server's name and SHA-256, the label and SHA-256 of the model that
played the customer, the tier, the seed, the cards by number, the time limit and Runner's commit, or from an installed Runner its version. It describes the machine: system, processor, the cards' names, memory and driver,
the number of processor cores and the Python version. It holds no question and no reply. A benchmark that could
not be prepared or asked is in it with the reason that the program gave, and such a sentence can name a folder.
Before the report is sent, such a reason is looked at whole. If anything in it looks like a path (any slash that is not a number's or a public
link's, `~name`, a drive letter, `file://`), or if it holds the name of this machine, of its user or of an account that a path in the report names,
the whole reason stays here. In its place stands what it was about, where that is one of a few known things such as `there was no room left on the disk`,
or else `a local detail was left out here, and the sentence with it`. Only Runner's own beginning, such as `could not be prepared: `, is kept. Nothing
is sent with a part taken out, because a path with a space in it does not say where it ends. Runner's own sentences that quote the reason
quote what was sent. Fields that a program reads, such as the tier, the index, a panel, a label, a digest and the link to the model card, are never changed, also
where the user of this machine is called `quick`. A file name without a folder is not seen as a path. What was sent is `result.json` in the job's folder.
The text report and the page stay on this machine.

A run that somebody started by hand has no job. `infergrade capability-index deliver --output <run folder>` sends its report
afterwards, by the same rule: see
[Send a finished run to the Hub](capability_index_run.md#send-a-finished-run-to-the-hub). A job's own run does not need it.

What a job sets that is not the index's own is in the report's `setup.overrides`: its sampler for a model that Runner does not list, and a time limit other than 12 hours.
See [what shows how a run was asked](capability_index_run.md#what-shows-how-a-run-was-asked).

A job that names its model by a link has no field for the model's levels of reasoning. Such a model is asked at its chat template's default, and the report says
`the_templates_default`. The built-in models have their levels with a source.

For the other job types, the lane's own report: the model label, digests of the model and server files, context
size and GPU layers, all settings, counts, timings, item ids and a memory summary. For an
attached server it includes its loopback address. It holds no questions, replies or file
paths. The Hub takes a report of this queue only with the marks `"experimental": true` and `"publishable": false`. They keep it apart from the Hub's older, verified results, and do not say whether it is
shown: who can see an index result is the Hub's rule. An index report gets the second mark only as it is sent.
When something fails, only a short fixed reason is sent.
