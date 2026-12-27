# Endpoint performance (experimental)

Times one local model server under a fixed load, using unmodified NVIDIA AIPerf
0.15.0. Server handling, readiness checks and cleanup are those of the
[public benchmark lane](public_harness_lane.md). Results stay on this machine and
feed no score or recommendation.

```bash
infergrade public-benchmark prepare
infergrade endpoint-performance --request-file request.json --output runs/speed
```

```json
{
  "request_version": "infergrade.endpoint_performance_request.experimental_v1",
  "workload": "short-chat-30-v1",
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 8192, "gpu_layers": 99},
  "load": {"concurrency": [1, 4], "requests_per_level": 30},
  "reply": {"max_tokens": 256, "thinking": false},
  "first_answer_target_ms": 2000,
  "limits": {"wall_seconds": 1800, "request_timeout_seconds": 120}
}
```

`context_tokens` is per slot, and a managed server gets one slot per concurrent
request. `server` also accepts the lane's `attach` form. Runner leaves an attached
server running and labels the result `community_observation`. A run cannot be resumed.
On Linux with NVIDIA cards, Runner can also start [vLLM](#vllm).

A run is refused while another model server or benchmark is running on this machine. `--beside-others`
starts it anyway, for example beside a run on other cards. The report then has `beside_others: true`, and
its times are no timing evidence. Elevated memory pressure on a Mac still refuses.

A managed llama-server can name its [KV cache types](kv_cache_precision.md) with
`server.kv_cache`. The load starts only if the server's log confirms them.

## Workloads

| Name | What is sent |
|---|---|
| `short-chat-30-v1` | 30 short prompts, the questions of the IFBench panel |
| `document-chat-30-v1` | 30 conversations about retrieved documents, 3 questions each, from IBM's [MTRAG](https://github.com/IBM/mt-rag-benchmark) (Apache-2.0) |
| `contract-chat-30-4k-v2`, `-8k-v1`, `-16k-v1`, `-32k-v1` | 30 conversations about whole contracts, 3 questions each, [for one context window](#long-documents) |

In `document-chat-30-v1` the five retrieved passages, the questions and the earlier answers are
the dataset's own and never change. Only a short random mark in front differs, so every setup
reads the same text up to a few tokens. Each conversation asks:

1. **`first`**: five passages and a question.
2. **`follow_up`**: the same beginning, the recorded answer and the next question. A server can
   reuse what it has read.
3. **`fresh`**: five new passages in front, so nothing can be reused.

`context_tokens` must be at least 6,144 plus `max_tokens`.

For every workload that asks in conversations, `requests_per_level` is a multiple of 3 up to 90, or a
[multiple of 90](#long-runs), and `concurrency` is how many conversations run at once. A question waits for the last answer of its own
conversation. Each level reports the three kinds under `by_kind`. If a question and its reply do not
fit and the server refuses it, the run stops with `context_too_small`. A server can instead cut the
prompt and answer very fast. So `shortened_prompts` counts answered requests whose prompt the server
counted as under 80% of the tokens sent, by o200k_base, or whose ratio of the two is far below the
level's median ratio. "Far" is 0.92 times the median for contracts and 0.83 for `document-chat-30-v1`.
Eight current tokenizers never went below 0.96 and 0.88. A wordier tokenizer therefore cannot hide a
cut, and a cut to 85% of a contract shows. llama.cpp and vLLM count the whole prompt, reused or not.
Above 0, the times of that level are too good. Null means the server did not count, so a cut would not
show, and `--compare` says so. Nothing is graded: this says how fast answers come, not
whether they are right.

`prompt_tokens` and `reused_prompt_tokens` are the server's own counts over the answered
requests. Null means it did not report them for every one; vLLM reports reuse only when prompt
token details are switched on, which Runner does for a server it starts. The random mark keeps a level from reusing an earlier one.
`unexpected_reuse` counts first questions and fresh documents of which the server had read over
a quarter before. Null means the server did not say, so nothing was checked. Above 0, look into
the level before using it: a server with `--cache-reuse` gets an unfair head start, while a chat
template with a long built-in system prompt is harmless, because every request shares it.

MTRAG asks to be cited: Katsis et al., *MTRAG: A Multi-Turn Conversational Benchmark for
Evaluating Retrieval-Augmented Generation Systems*, TACL 13, 2025,
[10.1162/TACL.a.19](https://doi.org/10.1162/TACL.a.19).

### Long documents

Four workloads, each made to fill one context window. The documents are commercial contracts from
public company filings, in [CUAD](https://huggingface.co/datasets/theatticusproject/cuad) by The
Atticus Project (CC BY 4.0). Get the data once (40 MB):

```bash
infergrade public-benchmark prepare --harness aiperf --data cuad
```

| Name | Window | One request | 90 requests | `context_tokens` at least |
|---|---|---|---|---|
| `contract-chat-30-4k-v2` | 4K | 1,931 to 2,995 tokens | 0.22 million | 3,584 plus `max_tokens` |
| `contract-chat-30-8k-v1` | 8K | 4,962 to 6,593 | 0.52 million | 7,680 plus `max_tokens` |
| `contract-chat-30-16k-v1` | 16K | 10,992 to 13,967 | 1.1 million | 15,872 plus `max_tokens` |
| `contract-chat-30-32k-v1` | 32K | 21,724 to 29,034 | 2.2 million | 32,256 plus `max_tokens` |

Each conversation sends:

1. **`first`**: one whole contract and a question about it.
2. **`follow_up`**: the same, the annotators' answer, and a second question.
3. **`fresh`**: another whole contract and a question about that one.

`contract-chat-30-4k-v1` held one contract twice under two titles. Use `v2`, whose rule leaves out a
contract with the same text as one before it. Version 1 stays as it is, so that its runs can still be read.

Contracts are never cut or joined. The questions and answers are the dataset's own, and a random mark
goes in front. Which contracts and questions are used follows a hash rule written in each workload
file, fixed before any model was run. No contract is in two workloads, but each is sent in two
conversations of its own: as `first` in one and as `fresh` in the other, with another mark.

- Tokens are counted with o200k_base, the tokenizer pinned for the client, without the mark and the
  chat template. Eleven current models were checked and need up to 9% more for the longest request.
  The room kept above is 11 to 20%, so replies of up to 512 tokens fit the window in the name.
- **Allow enough time.** At 3,000 prompt tokens per second, one full level of the 32K workload takes
  8 to 12 minutes of reading alone.

CUAD asks to be cited: Hendrycks et al., *CUAD: An Expert-Annotated NLP Dataset for Legal Contract
Review*, 2021, [arXiv:2103.06268](https://arxiv.org/abs/2103.06268).

### Long runs

A card can slow down as it warms, which a run of a few minutes does not show. Ask for 180, 270 or more
requests at one level. Runner then asks all 30 conversations again and again on the same server, without a pause,
each time with new random marks. To get 20 minutes, divide 1,200 by the seconds that 90 requests took in a
short run, round up, and multiply by 90. Set `limits.wall_seconds` well above that.

`by_round` has the figures of every 90 requests in order, with the time they began and ended. `requests`
keeps every single one. `by_minute` of each card has its use, power and temperature on the same clock.
Judge such a run by its last rounds: an average lets the cool start hide the warm end. The printed
summary and `--compare` show every round, and call the last one clearly slower if its median time to the
first answer is over 1.5 times the first round's, its 95th percentile over 2 times, its median time to a
finished reply over 1.5 times, or its share on time more than 5 points lower. The first round includes a
cold start, so the rule leans towards saying nothing. It also calls the last round clearly slower if a
percentile that the first round has is null, because too many requests failed; if its share answered
is more than 5 points lower; or if the median first answer of one kind of question is over 1.5 times
the first round's, such as follow-ups that lost what they reused.

## vLLM

**State:** built and tested with stand-ins for the server and the cards. No NVIDIA card has run it
yet, so there is no CUDA result.

Runner starts one image, [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0),
pinned by digest in [`runtime/vllm_container.json`](../runtime/vllm_container.json). It needs Linux
on x86-64, Docker, the NVIDIA Container Toolkit, and driver 595.58.03 or newer.

That driver limit is Runner's own, and cautious. NVIDIA and vLLM say that CUDA 13 programs can run on
driver 580 or newer. Runner asks for the driver that belongs to the image's CUDA 13.2, because the
image itself asks for it and names no exception for GeForce cards, and because a speed result should
not depend on a compatibility mode. Nobody here has tried an older driver.

The [public benchmark lane](public_harness_lane.md#vllm) starts the same container with the same command to grade answers.

Get the image (10 GB) and one model first. This is the only step that uses the network. It prints
the `model` part of the request, with a SHA-256 for every file.

```bash
infergrade endpoint-performance --prepare-vllm ORG/MODEL@FULL_COMMIT --output /models/my-model
```

```json
"model": {"label": "my-model", "repository": "ORG/MODEL", "revision": "<commit>",
          "folder": "/models/my-model", "files": {"config.json": "<sha256>", "model.safetensors": "<sha256>"}},
"server": {"mode": "managed_vllm", "cards": [0], "format": "bfloat16", "context_tokens": 16384,
           "max_sessions": 4, "memory_share": 0.9, "prefix_caching": true}
```

| Option | Meaning |
|---|---|
| `cards` | 1, 2, 4 or 8 cards as `nvidia-smi` numbers them. The model is split across all of them |
| `format` | What the weights are: `bfloat16`, `float16`, `awq`, `gptq`, `compressed-tensors` or `fp8` |
| `context_tokens` | Longest question plus answer of one session |
| `max_sessions` | How many requests run at once; at least the highest `concurrency`. It reserves no memory |
| `memory_share` | Share of each card's memory vLLM may fill. This is a budget, not how busy the card is |
| `prefix_caching` | Reuse what was read before. Must be off for `short-chat-30-v1`, which repeats its prompts |
| `reasoning_parser` | Optional, the name of one of vLLM's own parsers, such as `qwen3`. Needed for `"thinking": true`. vLLM refuses a name it does not know |

`compressed-tensors` covers many formats, so `reported_server.weight_format` names the real one, as
`config.json` gives it. A model is refused if `config.json` names an FP4 format, such as NVFP4 or
MXFP4, or describes 4-bit floating-point numbers. NVIDIA says that the CUDA version in this image can
compute NVFP4 wrongly.

**What the container gets.** The model folder read-only, the chosen cards and one loopback port. It
runs as an ordinary user without capabilities, credentials, proxies or Docker's socket. It has no
name server, and answers from outside this machine cannot reach it. It could still open a connection
to a service on this machine that listens on every address. It may use at most 90% of the main memory
and 8,192 processes and threads.

**What is read back.** Each setting in `reported_server.settings` has what was requested, what is in
use and where that was read: vLLM's start-up log, `/v1/models`, `/version`, `/metrics`, or Docker for the
image that really runs. A difference, a missing value or a second engine is a refusal. The same checks
run again after the last level. `nvidia-smi` must show the container's own processes
on exactly the requested cards, each holding at least its part of the weights.

Two settings rest on weaker evidence. `max_sessions` and `sampler_defaults` are read from the options
as the server understood them, because vLLM prints no final value. `thinking_switch` shows that the
chat template reacts to the switch, not that the model obeys.

**Sampler.** vLLM logs the sampler of every request, and all of them must be plain greedy. Requests are
the same bytes as for llama.cpp, so they hold names vLLM does not know. It ignores those, and the report
lists them under `settings_not_used_by_the_engine`. None changes a greedy answer.

**Accounting.** The container's log and token counter must fit the replies: every logged sampler setting as expected, one
request per reply and exactly their tokens. A request that failed or whose timing disagrees may explain one more request and
one more reply of tokens. Anything beyond that stops the run with `server_logged_more_than_this_run`.

**Batches.** `tokens_per_batch` is the most tokens vLLM works on in one step, from its start-up log. Runner does not set it.
Once per second vLLM also logs how many requests are running and waiting; its own default is every 10 seconds.

**Memory.** `full_contexts_that_fit` says how many sessions could fill their context at the same time.
If it is below the load, vLLM may throw out a running request and start it over. `preemptions` counts
that per level. The number comes from vLLM's start-up log, which rounds it to two decimals, so 2.00 can be slightly
less than two. It is null, like `kv_cache_tokens`, if the log states it for another context length than the requested
one, or states two different values. `full_context_tokens_per_request` is the length that the log named, and null if there is no number. Reports
without that field did not check the length. The number holds for full contexts only. Shorter requests can fit more often, but do not work that out from this number.

**When it fails.** The message names one cause, such as `out_of_memory_at_load`, `context_does_not_fit`,
`unsupported_architecture`, `unsupported_option`, `image_missing` or `driver_too_old`. If it ends during
a run, the report is incomplete and `server_failure` names the cause. The printed summary shows it too,
and null means that no server failed. If a question and its reply do not fit, the run stops with
`context_too_small`, and the failed requests it concerns carry a field of that name.

**Stopping.** The container is removed after every run, after Ctrl-C, and when Runner is killed. If the
small process that does this is killed too, the next run removes what is left. Only containers and
networks with the label of this cache folder on this machine are touched. `server_removed` is Docker's
confirmation. Without it, Runner prints a warning with the command that removes the container.

## Cards

On a machine with `nvidia-smi`, Runner asks it about once per second, from before the server loads
until after it has stopped. `card_readings` in the report has one entry per card. These are
observations. They do not say why a server is fast or slow.

| Field | Meaning |
|---|---|
| `used_before_load_mib`, `used_after_load_mib`, `used_after_stop_mib` | Memory in use on the card at that moment, by anyone |
| `used_peak_mib`, `lowest_free_mib` | The most used and the least free while the server ran |
| `ours_after_load_mib`, `ours_peak_mib` | What the driver counts for the server's own processes |
| `not_ours_peak_mib` | The most held by everything else: other programs, a desktop, the driver |
| `used_by_this_run` | Whether one of the server's processes was on this card |
| `busy_percent`, `power_watts`, `temperature_c` | Mean and peak of the whole card from the end of loading to the end of the last level. Pauses between levels, a few seconds each, are included |
| `by_minute` | The mean of those three for each minute, with the time it began and how many readings it rests on |
| `largest_gap_seconds` | The longest time between two readings. A peak in between would go unseen |

**Whose memory it is.** Runner follows the server's process and everything it starts. If it cannot tell
them from others, `memory_attributable` is false, the `ours` and `not_ours` fields are null, and
`not_attributable_because` says why:

| Reason | When |
|---|---|
| `our_processes_not_listed` | The server should be on a card but nvidia-smi does not show it |
| `process_memory_not_reported` | The driver gives no memory per process, as on Windows and WSL |
| `process_owner_unknown` | A listed process could not be found on this machine |
| `process_list_unreadable` | nvidia-smi listed the cards but not the programs |
| `server_not_started_by_runner` | The server was attached |
| `card_not_readable` | nvidia-smi named the card but never read it, for example `[GPU is lost]`. All its figures are null |
| `another_program_computing` | Memory is still told apart, but `activity_attributable` is false: use, power and temperature are partly another program's |
| `unlisted_memory_grew` | As above. Memory that no listed process holds grew by more than 1 GiB during the run |
| `no_reading_before_load` | As above. There is no reading from before the server, so such growth cannot be seen |

The process list has compute programs only. A desktop, a game or another graphics program is not in it,
so its memory counts as not ours and its use of the card cannot be told apart from ours. Runner notices
it only when that memory grows during the run, which is why `unlisted_memory_grew` exists. Asking
nvidia-smi twice per second may itself cost a little time; this was not measured.

**Not measured.** Without a usable `nvidia-smi` the section says `not_measured` and why, with no figures.
That is always so on a Mac, where only memory pressure is read. A single value the card does not report
is null. A card that disappears keeps its earlier figures and a long `largest_gap_seconds`.

Memory is sampled, so a short peak between two readings can be missed. The report has no serial numbers,
card ids, bus ids or process numbers.

## Comparing two runs

```bash
infergrade endpoint-performance --compare runs/llama-cpp runs/vllm
```

This shows time to the first answer, time to finished replies, share on time and tokens, side by side.

| Label | When |
|---|---|
| `controlled` | Same model files, including settings and tokenizer, same options and same cards. Only the engine build differs |
| `practical_deployment` | Everything else: two whole setups, each in a format its engine supports |

Nobody can choose the label. A GGUF file and safetensors are never the same weights, so llama.cpp
against vLLM is always `practical_deployment`, and `not_controlled_because` says why.

The runs must match in workload, load levels, reply limit, thinking mode, answer target, timeout,
request settings, client, hardware, context per session, and number and model of the cards. Otherwise
they are refused.
A report whose figures do not follow from its own requests is refused too.

`winner` is always empty, because one run of each setup cannot name one. Repeat both in alternating
order, each time on a fresh server.

`weak_spots` and `notes` say what to know before believing a figure. Two examples: only part of a
model ran on the card, or the two weight files differ, so nothing shows they are the same model.

For llama.cpp, choose a card with `CUDA_VISIBLE_DEVICES` and also set `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
Without it, CUDA counts the cards in its own order, the report calls the card `named`, and the
comparison cannot be `controlled`.

## What the numbers mean

- **First answer** is the time to the first visible answer text, not the first
  token. A model that thinks for three seconds first has a three-second first answer.
- **Every scheduled request counts.** Failed requests, streams that do not end with `stop`
  or `length`, replies over the token limit, empty replies and replies that only think
  are misses. If the 95th percentile falls on one of them it is null, not quietly
  computed from the rest.
- **One reply per request.** An error event or conflicting finish reasons count as a
  miss even if the stream also contains text and a normal stop. The final chunk can
  carry answer text and a finish together. Later text, reasoning or tool calls count
  as a miss. Usage counts can still follow the finish. If the stream includes
  `[DONE]`, the finish must precede it. When chunks supply
  completion IDs, they must agree. We confirmed this behavior on llama.cpp only.
  A live vLLM stream remains unverified. A gateway that sends an empty ID first and
  a different ID later, or changes IDs for every chunk, will produce a miss.
- **Finished** replies ended by themselves. `finished_ms` is the time to their last piece of
  text. Failed replies and those that ran into `max_tokens` are misses. So `on_time` says how
  fast an answer began, and `finished_ms` how long the whole task took. It depends on how much
  the model writes, so compare it together with `tokens`.
- **`cut_off_early`** counts replies cut off before `max_tokens`, usually because the context was
  full, and replies cut off without a token count to show it. They are failures.
- **On time** means an answer within `first_answer_target_ms`. The rate per second runs
  from the first request until the client is done with the last one, including requests
  that stalled and then failed.
- **Checked against the stream.** AIPerf's first output must match the first text in the raw
  stream, within 5 ms. Leading blank lines are then skipped, because a reader sees nothing.
  Also, each request must carry the planned prompt and settings. Both
  times come from AIPerf's own clock, so this checks the choice of event, not the clock.
- **Withheld when thinking cannot be told apart.** That is if known markers such as
  `<think>` or `[THINK]` appear in the answer, or if thinking was requested and the server
  did not report it separately. Markers that are not on the list would go unnoticed.
- **`hit_token_cap`** counts answers cut off by `max_tokens`. Their first answer is timed
  like any other, but they are not finished work.
- **`peak_in_flight`** is the most requests open at once, so a load that was never reached
  is visible.
- **Sampler.** For a managed server, the report is complete only if the server's log shows
  the requested sampler and a generation for every reply.

| Exit | Meaning |
|---|---|
| 0 | Every level ran and every request is accounted for, including failed ones |
| 2 | Refused, or an unusable file; no report |
| 3 | Stopped early, the server went away, or the client's records are incomplete or disagree with the stream |

## Limits

- On an attached server the sampler and GPU use cannot be confirmed.
- Load levels run once, in order, on one server start. Comparing two setups needs
  repeats in alternating order.
- There is no warm-up, so the first level includes a cold start. `short-chat-30-v1` repeats the
  same prompts at every level. A managed server does not reuse them, but an attached one may
  answer later levels faster because of it.
- Requests to vLLM pass through Docker's port forwarding. Those to llama.cpp do not.
- The [experimental worker](experimental_worker.md) does not accept vLLM setups yet.
- A managed llama.cpp server keeps only what is still in its slots. It stores no earlier prompts in
  memory, unlike llama-server's default, so someone who returns to an older document waits longer.
- Card readings were tested with recorded `nvidia-smi` output and a stand-in program. No NVIDIA card
  has been read by this code yet.
- AIPerf talks to itself through socket files in the temporary folder. A long `TMPDIR` on
  macOS can exceed the limit for such paths, and the run then ends with
  `client_records_incomplete`.
- For an incomplete run the report names the client's error types only. Its full log can
  hold prompts and paths, so it stays in `private/`.
