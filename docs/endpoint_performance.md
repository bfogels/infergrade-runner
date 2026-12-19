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

## Workloads

| Name | What is sent |
|---|---|
| `short-chat-30-v1` | 30 short prompts, the questions of the IFBench panel |
| `document-chat-30-v1` | 30 conversations about retrieved documents, 3 questions each, from IBM's [MTRAG](https://github.com/IBM/mt-rag-benchmark) (Apache-2.0) |

In `document-chat-30-v1` the five retrieved passages, the questions and the earlier answers are
the dataset's own and never change. Only a short random mark in front differs, so every setup
reads the same text up to a few tokens. Each conversation asks:

1. **`first`**: five passages and a question.
2. **`follow_up`**: the same beginning, the recorded answer and the next question. A server can
   reuse what it has read.
3. **`fresh`**: five new passages in front, so nothing can be reused.

`requests_per_level` is a multiple of 3, up to 90, and `concurrency` is how many conversations run
at once. A question waits for the last answer of its own conversation. Each level reports the
three kinds under `by_kind`. `context_tokens` must be at least 6,144 plus `max_tokens`. Nothing
is graded: this says how fast answers come, not whether they are right.

`prompt_tokens` and `reused_prompt_tokens` are the server's own counts over the answered
requests. Null means it did not report them for every one; vLLM reports reuse only when prompt
token details are switched on. The random mark keeps a level from reusing an earlier one.
`unexpected_reuse` counts first questions and fresh documents of which the server had read over
a quarter before. Null means the server did not say, so nothing was checked. Above 0, look into
the level before using it: a server with `--cache-reuse` gets an unfair head start, while a chat
template with a long built-in system prompt is harmless, because every request shares it.

MTRAG asks to be cited: Katsis et al., *MTRAG: A Multi-Turn Conversational Benchmark for
Evaluating Retrieval-Augmented Generation Systems*, TACL 13, 2025,
[10.1162/TACL.a.19](https://doi.org/10.1162/TACL.a.19).

## What the numbers mean

- **First answer** is the time to the first visible answer text, not the first
  token. A model that thinks for three seconds first has a three-second first answer.
- **Every scheduled request counts.** Failed requests, streams that do not end with `stop`
  or `length`, replies over the token limit, empty replies and replies that only think
  are misses. If the 95th percentile falls on one of them it is null, not quietly
  computed from the rest.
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
- A managed server keeps only what is still in its slots. It stores no earlier prompts in
  memory, unlike llama-server's default, so someone who returns to an older document waits longer.
- No GPU memory, use or power is recorded yet.
- AIPerf talks to itself through socket files in the temporary folder. A long `TMPDIR` on
  macOS can exceed the limit for such paths, and the run then ends with
  `client_records_incomplete`.
- For an incomplete run the report names the client's error types only. Its full log can
  hold prompts and paths, so it stays in `private/`.
