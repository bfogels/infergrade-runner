# Speed and capacity

| Question | Use |
|---|---|
| Will this file fit, and with how much context? | [`context_capacity`](#what-fits), which runs nothing |
| How fast is this machine with this file? | [`speed_grid.py`](#speed-grid) |
| How does a server hold up under a fixed load? | [`endpoint-performance`](#a-server-under-load) |
| Which setup meets my time limit with this many people? | [`endpoint-tune`](#find-a-setup-for-your-traffic) |
| What is the raw engine speed, offline? | [`bench`](#raw-engine-speed) |

All are experimental. What you start yourself is not uploaded; a [Hub job](hub-jobs.md#experimental-jobs) sends its
report. Nothing here feeds a score. They hold for this machine, build, file and load.
One run each cannot tell two close setups apart. Run nothing else beside them.

## What fits

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.context_capacity MODEL.gguf --memory-gb 24 --sequences 1,4
```

It reads the file's header and says how much context each of 1 or 4 parallel requests could have. It is an estimate: the
server's own log is the proof. `--memory-gb` is for weights, context and overhead together. With two cards the memory is
not one pool.

The Hub shows a rougher estimate from the file's size, before anything is downloaded. Its rule is
`schemas/policies/artifact_memory_fit_policy.v1.json`: a range, not a bound, for all memory together and for ordinary
transformer models with an F16 cache.

## Speed grid

```bash
python3 scripts/speed_grid.py plan --model /models/my-model.gguf          # what would be measured
python3 scripts/speed_grid.py run  --model /models/my-model.gguf --quick  # a smaller grid
python3 scripts/speed_grid.py run  --model /models/my-model.gguf
```

It measures context length by requests at once. `--contexts 8192,32768,limit` and `--parallel 1,2,4,8` choose others, and
`--cards 0,1` splits a model across two NVIDIA cards. The same command continues a stopped run.

| Column | Meaning |
|---|---|
| `fits` | The server loaded with this context for this many requests. That does not promise room for longer replies |
| `estimate said` | What the estimate from the file's header expected |
| `first token` | Median time to the first token, and the 95th percentile |
| `tok/s one` | Reply tokens a second for one request while it writes |
| `tok/s all` | Reply tokens over the whole load, reading included |

The longest prompts have about 24,000 tokens. A row with a longer context shows that it fits, not how fast it is when full.
`NOT SPEED EVIDENCE` means that the machine was busy or no GPU was used.

## A server under load

```bash
infergrade public-benchmark prepare
infergrade endpoint-performance --request-file request.json --output runs/speed
infergrade endpoint-performance --compare runs/setup-a runs/setup-b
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

It runs unmodified NVIDIA AIPerf. `context_tokens` is for each request that runs at once. To time a server that is already
running, use the `attach` form of the [benchmark lane](../runtime/public_harness/README.md#the-request).

| Workload | Sends |
|---|---|
| `short-chat-30-v1` | 30 short prompts |
| `document-chat-30-v1` | 30 conversations about retrieved passages, 3 questions each, from IBM's MTRAG |
| `contract-chat-30-4k-v2`, `-8k-v1`, `-16k-v1`, `-32k-v1` | 30 conversations about whole contracts that fill the context in the name, from CUAD. Get them with `prepare --harness aiperf --data cuad` |

The conversations keep three kinds of question apart: a **first** one, a **follow-up** that can reuse what was read, and a
**fresh** document that cannot.

- **First answer** is the first visible text. A model that thinks for three seconds has a three-second first answer.
- Every scheduled request counts. Failed, empty and endless replies are misses, and a percentile that falls on one is null.
- **On time** is the share answered within `first_answer_target_ms`. `finished_ms` is the time to the last text.
- `shortened_prompts` above 0 means that the server cut prompts, so its times are too good.
- A card slows down as it warms. Ask for 180 or more requests at one level and judge by the last rounds in `by_round`.
- With `nvidia-smi`, `card_readings` has memory, use, power and temperature. A Mac has none of these.
- `--compare` names no winner. Repeat both setups in alternating order, each on a fresh server.

The datasets ask to be cited: Katsis et al., *MTRAG*, TACL 13, 2025,
[10.1162/TACL.a.19](https://doi.org/10.1162/TACL.a.19); Hendrycks et al., *CUAD*, 2021,
[arXiv:2103.06268](https://arxiv.org/abs/2103.06268).

### vLLM

**Built and tested with stand-ins only. No NVIDIA card has run it yet.**

Runner starts one pinned container, vLLM 0.35.0 (`runtime/vllm_container.json`). It needs Linux on x86-64, Docker, the
NVIDIA Container Toolkit and driver 595.58.03 or newer. That driver limit is Runner's own and cautious.

```bash
infergrade endpoint-performance --prepare-vllm ORG/MODEL@FULL_COMMIT --output /models/my-model
```

This fetches the image (10 GB) and the model, and prints the `model` part of the request. The server part:

```json
"server": {"mode": "managed_vllm", "cards": [0], "format": "bfloat16", "context_tokens": 16384,
           "max_sessions": 4, "memory_share": 0.9, "prefix_caching": true}
```

`format` is `bfloat16`, `float16`, `awq`, `gptq`, `compressed-tensors` or `fp8`. `max_sessions` must cover the highest
`concurrency`. Prefix caching must be off for `short-chat-30-v1`. Thinking needs a `reasoning_parser`. The container gets
the model read-only, the chosen cards and one local port, and is removed after the run. Every setting is read back, and a
run is refused if one differs.

## KV cache precision

llama.cpp can store its attention cache in fewer bits, which saves memory at long contexts. Add this to a managed server in
a speed or benchmark request:

```json
"kv_cache": {"k": "q8_0", "v": "q8_0"}
```

The types are `f16` (the default), `q8_0`, `q4_0` and `f32`. Runner switches flash attention on and starts only if the
server's log confirms both. On a Mac keep K and V the same, because Metal's fast path needs that. A run that names its types
compares only with a run that does too, so name `f16` for the other side.

One side of the cache takes `context x slots x layers x values x bits / 8` bytes. So `q8_0` takes 53.1% of
`f16` and `q4_0` 28.1%. An example with 40,960 tokens, one slot, 9 layers that hold the whole context, 27 that look at a
window of 1,024 tokens, and 1,024 values each:

| Types | Whole context | Window | Total | Saved |
|---|---|---|---|---|
| `f16` | 1,440.0 MiB | 108.0 MiB | 1,548.0 MiB | |
| `q8_0` | 765.0 | 57.4 | 822.4 | 725.6 MiB |
| `q4_0` | 405.0 | 30.4 | 435.4 | 1,112.6 MiB |

A model without window layers saves more: 36 such layers would take 5,760 MiB at `f16`. Whether the answers suffer is
another question: [compare the setups](comparing-setups.md).

## Find a setup for your traffic

```bash
infergrade endpoint-tune plan   --spec spec.json --runs runs
infergrade endpoint-tune report --spec spec.json --runs runs
```

`plan` writes the next `endpoint-performance` request, and `report` says what the runs so far show. The specification:

```json
{
  "spec_version": "infergrade.endpoint_tuner_spec.experimental_v1",
  "evidence": "measured",
  "cards": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_total_mb": 24564, "memory_free_mb": 24100}],
  "models": [{"label": "my-model-q4", "format": "gguf", "path": "/models/m.gguf", "sha256": "<sha256>", "size_bytes": 9000000000}],
  "engines": {"llama_cpp": {"binary": "/path/llama-server", "binary_sha256": "<sha256>"}},
  "options": {"layouts": ["one_card"], "caches": ["native"], "batches": ["standard"]},
  "workload": "document-chat-30-v1",
  "requests": {"longest_tokens": 2500, "reply_tokens": 512, "thinking": false},
  "sessions": 4,
  "target": {"first_answer_ms": 2000, "share": 0.95},
  "reserve_mb_per_card": 2048,
  "objective": "on_time_per_second",
  "budget": {"gpu_hours": 4.0, "trial_seconds": 600, "long_run_minutes": 20}
}
```

**No real server has been tuned with it.** On invented servers, short tests alone often named a setup that did not hold up.
So a recommendation needs one long run on one server start, and it can still be wrong. It cannot try vLLM, or two copies of
a model, yet, and lists what it could not test.

## Raw engine speed

```bash
infergrade bench /models/my-model.gguf          # --long adds a prompt of about 8,000 tokens
```

This runs `llama-batched-bench` from the pinned build: no chat template, no server, one request at a time, offline. It
downloads nothing. If the pinned build is missing, it says how to get it. `--runtime-build-id` measures another installed
build, and such results stay apart.
