# AutomationBench (experimental)

Business tasks in simulated apps: a sales, marketing, operations, support, finance or HR job that has to be
done by calling the APIs of apps such as Gmail, Slack, Salesforce and Google Sheets. The apps are simulated in
memory. The model gets a task, three tools and a budget of 50 replies. When it stops, code checks the state the
apps are left in. Three panels, `automation-bench-12-v1`, `-30-v1` and `-102-v1`, run in the
[public benchmark lane](public_harness_lane.md) with EvalScope 1.16.0 and its own AutomationBench adapter,
unchanged. The adapter runs Zapier's benchmark package at a pinned commit. That package writes the
instructions, runs the apps and grades. Runner writes no prompt, parses no reply and grades nothing.

No second model takes part, nothing runs in Docker, and no code that the model writes is run: the model can
only call the three tools with JSON arguments.

**Read this before you trust a score:**

- **This is the public task set, not the one behind published scores.** Zapier's leaderboard and the
  AutomationBench score of Artificial Analysis are made on held-out private tasks. See
  [how this differs from published scores](#how-this-differs-from-published-scores).
- **Strict passes are rare.** A task passes only if every one of its checks holds, and a task of these panels has 3 to 55 of
  them. Zapier reports 15% to 30% for the strongest API models on the public tasks. A small local model may
  pass none. `partial_credit`, the share of the checks that hold, is the number with room in it.
- **A task that outgrows the server's context ends the run without a score.** Tool results stay in the
  conversation, and the model decides how much it reads. Give the server as much context as you can.
- **No task passes when nothing is done,** but two of the 102 give part of the credit for it. Each panel says
  what doing nothing scores.

## Use it

```bash
infergrade public-benchmark prepare --harness automation
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark run --request-file request.json --output runs/one --resume
infergrade public-benchmark rescore --output runs/one
```

`prepare --harness automation` needs Python 3.13, a C++ compiler and the network. It installs a second
environment of about 800 MB beside the one of the other EvalScope panels, which it leaves alone. `prepare`
without `--harness` does not include it. Runs are offline. macOS on Apple Silicon and Linux on x86-64 and
ARM64 with glibc 2.28 or later.

**Why a compiler.** EvalScope imports `editdistance` when it starts, and that package has no file for
Python 3.13 on any system: its last release came before 3.13. So it is built from its source, which is C++.
Without a compiler `prepare` stops with an error from the build of `editdistance`.

- On macOS the Xcode command line tools are enough. On Debian and Ubuntu, `apt install g++`.
- On Linux a compiler from PyPI also does it, with nothing installed in the system:
  `pip install ziglang`, then `CC="python3 -m ziglang cc" CXX="python3 -m ziglang c++"` before `prepare`.
  That one is not pinned by Runner. On macOS it fails when it links.
- AutomationBench never calls `editdistance`. It is loaded because EvalScope's package of metrics loads it.

```json
{
  "request_version": "infergrade.public_harness_request.experimental_v1",
  "panel": "automation-bench-12-v1",
  "protocol": "paired_v1",
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "…"},
  "server": {"mode": "managed", "binary": "/opt/llama-server", "binary_sha256": "…", "context_tokens": 65536, "gpu_layers": 99},
  "limits": {"output_tokens_per_item": 4096, "total_output_tokens": 5000000, "wall_seconds": 43200, "request_timeout_seconds": 1800}
}
```

- **Only a managed llama-server.** The harness saves no length of a single reply, so Runner reads them from
  the log of the server it started. An attached server and managed vLLM are refused.
- **The server needs a context of at least 32,768 tokens,** and Runner refuses one that reports less. That is
  a floor, not a recommendation: see [how much a task reads](#how-much-a-task-reads).
- `output_tokens_per_item` limits each reply, not a task.
- Tasks are asked one at a time. `concurrency` and `prompt_cache` are refused for these panels.
- All three protocols work. The adapter itself does not pass a seed to the server, so Runner puts the seed
  into `extra_body`, which the adapter hands on as it is.

## What is pinned

| What | Pin |
|---|---|
| Harness | EvalScope 1.16.0, the same published package as for the other panels, checked file by file on every run |
| Benchmark | `zapier/AutomationBench` at commit `a321764ace3cfbe42289e6a13abef2f0f4f56fad` (16 July 2026), version 1.0.5, MIT. This is the commit that EvalScope's adapter names |
| How it is fetched | As GitHub's source archive of that commit, by its sha256, and built on your machine with hash-locked build tools. It is not on PyPI |
| Built on your machine | With Python 3.13 eight of the 156 locked packages exist as source only. Their build tools are in the lock by digest and are installed first: hatchling for the benchmark; setuptools for `crcmod`, `jieba`, `oss2`, `rouge-score`, `wget` and `zhconv`; pdm-backend, Cython and setuptools for `editdistance`. Only `editdistance` needs a compiler. `crcmod` uses one if it is there and installs without. The other 147 have a published file for each of the three systems |
| Checked on every run | Each of the 484 files of the benchmark's package against a list made from the source archive, and the search index it builds from them |
| Its framework | `verifiers` 0.1.12.dev2, MIT, the version the adapter names, checked file by file |
| Everything else | The other packages in `runtime/public_harness/automation-bench-a321764.lock.txt`, each by its digest. Those that EvalScope also needs are at the versions of its own lock |
| Tasks | Inside the benchmark's package, as Python code. Nothing else is downloaded |

The licence file of the benchmark says that the MIT licence covers Zapier's own work, and that the shapes of
the third-party APIs it imitates are not claimed as Zapier's.

## What is in the panels

- **Data:** the 600 public tasks, 100 in each of six domains: sales, marketing, operations, support, finance, HR.
- **The harness cannot be told which tasks to ask.** EvalScope's adapter takes a seed for its own shuffle of
  each domain and a number of tasks per domain, and nothing else. So the panels are **the first 2, 5 and 17
  tasks of each domain after EvalScope's shuffle with seed 42,** its default. They are not drawn by a hash of
  each id, as the other panels are. The rule was fixed before any model ran.
- **Each smaller panel is the start of the next.** The list takes every domain's first task, then every
  domain's second, and so on.
- **102 and not 100:** the harness takes the same number from every domain, and 100 is not six times anything.
- `scripts/capability_index_panels.py --only automation-bench --check` draws them again from the prepared
  harness and compares.

| Panel | Tasks | Passes when nothing is done | Partial credit when nothing is done |
|---|---|---|---|
| `automation-bench-12-v1` | 2 per domain | 0 | 0 |
| `automation-bench-30-v1` | 5 per domain | 0 | 0 |
| `automation-bench-102-v1` | 17 per domain | 0 | 0.0101 on average: two HR tasks give 0.889 and 0.143 |

Measured with a stand-in model that answers every task with a few words and no call. On all 600 tasks none
passes, and six give part of the credit.

## What the model is given

Read from the requests that reached a stand-in server.

- One system message of the benchmark, the same for every task, and the task as one user message. The
  system message tells the model that it has "a budget of ~50 tool-using turns".
- Three tools, in the request's `tools` field: `api_search` finds API endpoints by keyword in the benchmark's
  descriptions of 47 apps, `api_fetch` calls one by its URL, and `base64_encode` encodes a text. This is the
  benchmark's default set of tools (`api`). Nothing leaves the machine: a URL is matched to a simulated app.
- The first request has 845 to 1,107 tokens, 701 of them the tools. Token counts in this guide are made with
  `o200k_base` over a request's messages and tools as JSON, which is another tokenizer than your model's.
- The run's sampler, thinking switch and reply limit, as for every panel.
- **Earlier thinking is sent again.** The benchmark returns the model's earlier `reasoning_content` with every
  later request, and has no option to leave it out. What the server makes of it is up to the model's chat
  template.
- A call with arguments that are not JSON, or to a tool that does not exist, is answered with an error
  message, and the task goes on.
- **The same text on every machine.** The benchmark reads its API descriptions without naming an encoding,
  and they hold characters beyond ASCII. Under a Latin-1 locale the search results would reach the model
  garbled, and under some locales the benchmark could not read them at all. Runner starts the harness's
  Python with `-X utf8`, so they are read as UTF-8 whatever the locale is.

## How it is graded

By the benchmark's own checks, on the state of the simulated apps when the task has ended.

- A task lists checks such as "this e-mail was sent to that address with these words in it" or "no row was
  added to that sheet".
- **A check that already held before the model did anything is left out,** unless the model broke it. Then it
  counts as failed. So doing nothing earns nothing on almost every task.
- `partial_credit` is the share of the remaining checks that hold, from 0 to 1.
- `pass_rate` is 1 if all of them hold, else 0. EvalScope calls the benchmark's `task_completed_correctly` so.
  This is what Zapier calls the benchmark's pass rate.

Nothing else is looked at: not which calls the model made, how many, or what it said at the end.

The report has both. `summary.scores.pass_rate` has the count, the rate and an interval, and
`summary.scores.partial_credit.mean` the average share.

## How this differs from published scores

| | Here | Zapier's leaderboard | Artificial Analysis |
|---|---|---|---|
| Tasks | The public ones: 12, 30 or 102 of 600 | A held-out private set for each domain | A private set of 100 tasks |
| Headline | Both numbers | Pass rate | With partial credit |
| Run by | EvalScope's adapter around Zapier's package | Zapier's own runner | Their own |
| Model settings | The lane's protocols and reply limit | Each model at its highest reasoning effort | Theirs |

So a score from these panels is not a published AutomationBench score and should not be put beside one.
Zapier's own figures for the public tasks, 15% to 30% for the strongest API models, come from all 600 tasks
and its own runner.

One more difference: some tasks have the model call a simulated ChatGPT app. In Zapier's package that app
asks a real OpenAI model if an API key is in the environment. Here there is none, and the run has no network,
so the app answers with a fixed stand-in text. Seven of the 102 tasks hold that app, one of them among the
first 30 and none among the first 12.

## How much a task reads

This decides how long a run takes and how much context it needs.

- Every reply reads the whole conversation again, because the lane keeps the server's prompt cache off, as
  for every panel. A task of 25 replies that has grown to 20,000 tokens has read some 250,000 by its end.
- What it grows by is the model's choice. An `api_search` result has 500 to 1,300 tokens with its default of
  5 hits, and 2,300 to 4,600 with 20. An `api_fetch` can return a whole inbox or sheet. Written out whole, the
  starting state of a task has a median of some 2,000 tokens and at most some 20,000.
- **When a request no longer fits,** llama-server refuses it. The benchmark ends the task there and grades
  what was done. Runner gives such a task no outcome, and the run no score: see below. The same holds for a
  reply that ends where the context does.

Reports from others give 220,000 to 280,000 input tokens and 6,000 to 8,000 output tokens per task for a model
of 30 billion parameters. We have not measured that.

## How a task ends

| `finish_reason` | Meaning |
|---|---|
| `stop` | The model replied without a call. This is the benchmark's own ending |
| `turn_limit` | The model had replied 50 times, each time with a call. This is the benchmark's own limit, and the task is graded as it stands |
| `empty_reply` | A reply held no words, no call and no thinking. The benchmark ends the task there and grades what was done |
| `unreadable_reply` | llama-server could not read a finished reply, such as a broken tool call, at any of the benchmark's 40 tries. Graded as above |
| `context` | A request was refused as too long. No outcome |
| `error` | Another error ended the task: no connection, a time-out, any other error of the server. No outcome |
| `unfinished` | None of the above. No outcome |

The first four keep the benchmark's grade: what happened is the model's own doing. `hit_token_cap` is true for
a task that ended at the 50 replies or has a reply that was cut off.

## A task without an outcome

The harness saves every task as finished and grades it as it stands, also one that a server's failure ended.
Runner draws the line there. **Such a task has no outcome, and the run ends without a score:**

| Reason | What happened |
|---|---|
| `a_task_did_not_fit_the_context` | A request was refused as longer than the context, or a reply ended because the context was full. Start again with more context |
| `the_server_kept_failing_on_one_reply` | Another error ended the task. The benchmark tries a failed request up to 40 times, with waits of up to a minute between tries |
| `server_log_does_not_account_for_every_reply` | The server's log does not show the task's replies, see below |
| `a_task_ended_in_no_known_way` | It ended in no way listed above, or a reply is longer than its limit |
| `the_harness_gave_a_task_no_single_grade` | No end state was graded, or the two grades do not fit each other |

Each task without an outcome carries its reason as `no_outcome`, and the summary counts them as
`without_an_outcome`.

**Such a run cannot be continued.** The harness holds the task as finished, so `--resume` would not ask it
again. Start again in a new folder, with more context if that was the cause.

## Where the lengths of the replies come from

The benchmark adds up a reply's tokens, and notes how it ended, when it runs the reply's calls. So the last
reply of every task, which has no call or whose calls are not run any more, is in neither. And the adapter
saves sums only, no length of a single reply.

So Runner reads the replies from the log of the server it started, as for every panel, and assigns them:

- Tasks are asked one at a time, and `run.json` says where each attempt begins in the log and how many tasks
  were saved before it. The generations of an attempt belong to its tasks in order, as many to each as the
  benchmark says it had model calls.
- **This is checked against the benchmark's own sum.** The lengths of the replies that the benchmark counted
  have to add up to its figure for that task. From the first task where they do not, nothing of that attempt
  is taken, and those tasks have no outcome.
- A task that was under way when a run was stopped leaves generations behind. They come last in their
  attempt and are left over.

What follows from it:

- `output_tokens`, `reply_tokens`, `input_tokens` and `largest_request_tokens` are the server's figures.
  `counted_by_the_benchmark` holds the benchmark's own, which leave the last reply out.
- **A reply that was cut off is counted.** For every reply but the last the benchmark kept the server's word
  for it. For the last one its length decides: a reply as long as the limit counts as cut off. A cut-off
  reply does not end a task. The harness goes on, and the task keeps its grade, with `hit_token_cap` true.
- A reply that was cut off below the limit, or whose request and reply together fill the context, ended
  where the context did. The task then has no outcome.
- The length of a request is in the log of llama-server b13368 (`task.n_tokens`). A build that does not log
  it leaves `input_tokens` and `largest_request_tokens` null.

## What is recorded

A task is one item. It is never split, and an interrupted one starts again from its first message.

| Field | Meaning |
|---|---|
| `scores.pass_rate`, `scores.partial_credit` | The benchmark's two grades |
| `checks` | How many of the task's checks counted (`scored`), how many of those held (`passed`), and how many were left out (`not_scored`) |
| `finish_reason`, `no_outcome` | How it ended, and why it has no grade, by the names above |
| `seconds` | Time of the model's replies and of the simulated tools, as the benchmark added them up. Waits between tries of a failed request are not in it |
| `response_seconds` | The replies alone. The summary calls the total `generation_seconds` |
| `input_tokens`, `output_tokens`, `reply_tokens`, `largest_request_tokens` | From the server's log: sums over the task's replies, the length of each, and its longest request |
| `replies`, `tool_calls`, `tool_calls_not_json` | How often the model replied, its calls, and those among them whose arguments are not JSON |
| `replies_cut_off`, `replies_cut_by_the_context`, `hit_token_cap` | As described above |
| `empty_answer` | Some reply had neither words nor a call |
| `counted_by_the_benchmark` | The benchmark's own count of replies and tokens |

- **No partial sums.** If one reply has no valid time or length, the total of that task is null, and so is the run's.
- **Nothing is said per reply:** no curve "correct and finished within N tokens", and `check-curve` refuses
  these panels.
- The summary's `tasks` section has the totals, how the tasks `ended`, `without_an_outcome`,
  `graded_after_an_error_of_the_model`, the checks added up, and `by_category` for the six domains.
- The report's `passes_when_nothing_is_done` and `partial_credit_when_nothing_is_done` are the panel's floor.
- The harness's own files are in `private/harness/predictions` and `reviews`: every message of every task,
  and the end state of the apps, about 120 KB a task in each.

## Stop, continue and regrade

- `--resume` continues with EvalScope's own `--use-cache`. Finished tasks are kept. The task that was under
  way was not saved and is asked again from its first message.
- EvalScope grades when its pass ends. An interrupted run shows its tasks as `ungraded`, and the continued
  run grades them.
- `rescore` runs the benchmark's own checks again on every saved end state, with the checks of the pinned
  package and no model server. `rescore.json` says whether the grades are the same
  (`harness_regrade_identical`). A difference does not stop the command: it ends with exit code 4.
- **What the regrade cannot do** is play the saved calls again. The simulated apps make up ids and read the
  clock, so a later call would name an id that fresh apps never gave out. The regrade shows that each grade
  follows from its saved end state. It does not show that the state is what the saved calls lead to.
- `rescore` checks the server's log again, as for every panel. No second, independent grader is pinned.

## What can make a score wrong

Found by reading the benchmark and the adapter, and by playing scripted tasks through them.

- **No solutions come with the tasks.** For tau2 and BFCL every task was played with its own solution, and
  those the harness could not pass were left out. Here nothing shows that every task can be passed, or that a
  right way of doing a task meets every check.
- **Only the end state counts.** A model that does the right thing in a way the checks did not foresee
  fails, and one that reaches the state by a wrong path passes.
- **Not every run sees the same apps.** New records get random ids and the real time of day, and they come
  back to the model in tool results. Two greedy runs of one setup can therefore differ. Use `--repeat`
  before you read a difference.
- **A reply that stops early ends the task.** A model that writes a sentence without a call after its first
  step is done as far as the benchmark is concerned. That is a real failure of the model, and it costs every
  check that was still open.
- **A cut-off reply can end a task or break a call.** A reply that is cut off in the middle of a call has no
  call, or a broken one. With a low reply limit a thinking model may never get to its call. Check
  `replies_cut_off`.
- **The 40 tries.** After an error of the server the benchmark asks again, up to 40 times, and waits up to a
  minute before each. A server that keeps failing on one request holds a run for more than half an hour
  before the task ends. Only `wall_seconds` limits that.
- **A regular expression of the model's.** One simulated app turns a search pattern of the model's into a
  regular expression (`salesforce/query.py`). That is no code, but a pattern can be made slow on purpose.

## What was verified, and what was not

Without any model, with a stand-in server that answers with scripted calls:

- **All 600 tasks run offline** through EvalScope's adapter, and none passes when nothing is done.
- **The panels are what EvalScope's shuffle gives:** a run of all 102 tasks through the lane asks exactly the
  listed tasks, with the pinned text. Every request holds the benchmark's two messages, its three tools, and
  the lane's sampler, seed and reply limit.
- **Calls change the apps and the grade.** A scripted task that creates the Slack channel its task asks for
  gets one of its seven open checks, and the regrade agrees. With the channel taken out of a copy of the saved
  end state, the regrade gives another grade.
- A run that is stopped in its third task goes on, asks that task again and no finished one, and the replies
  of both attempts are found in the server's log.
- A task that outgrows the context ends the run without a score and with the reason above. A model that
  never stops calling is stopped after 50 replies and graded. Replies as long as the limit are counted as
  cut off. An empty reply ends its task with the benchmark's grade for what was done.
- The simulated ChatGPT app answers with its fixed stand-in text.

**Not verified:**

- **No run with a real model.** So nothing here says how long a task takes, how much it reads, how often a
  real model's calls are broken, or what a small model scores.
- llama-server's own error for a reply that it cannot read. The words Runner looks for are those of the
  lane's stand-in server, as for tau2.
- Whether a real llama-server logs a generation for a request that it then fails to parse, or for one that
  the client gave up on. If it does, the count of generations no longer fits and the task has no outcome.
- **`prepare` on a real Linux x86-64 machine.** It ran in Linux containers on an ARM64 Mac: natively for
  ARM64, and for x86-64 under emulation. Every locked file for Linux x86-64 was also fetched and checked
  against its digest from the Mac.
- That GitHub serves the same bytes for the source archive in the future. If it does not, `prepare` refuses
  the download, and the pin has to be renewed.
