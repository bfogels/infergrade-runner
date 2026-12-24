# How much context per parallel sequence does the memory estimate allow? (experimental, offline)

Status: **experimental**. Not a top-level CLI command, not a Runner contract or schema, and no Hub or upload path. It answers one question before a run: for one local GGUF file and a memory budget, what is the largest context each of *n* parallel sequences could have before the existing memory estimate exceeds the budget?

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.context_capacity MODEL.gguf --memory-gb 16                      # plain-language table
PYTHONPATH=python/runner-core/src python3 -m infergrade.context_capacity MODEL.gguf --memory-gb 16 --sequences 1,4 --json
```

It reads the metadata header of the file and the file's size. It never reads tensors, loads the model, starts a server, measures anything or contacts a service. `--memory-gb` is in GiB (1024^3 bytes) and is the budget for weights, context and runtime overhead together. `--sequences` defaults to `1,2,4,8`.

**Exit status:**
- `0`: a result was printed. A refusal with reasons is a result.
- `2`: the input was invalid (not a readable GGUF header, a non-positive budget, malformed sequence counts), with a reason and nothing estimated.

## What it reports, and what it never claims

Every number is an **estimate from file metadata** under the named assumptions below. Nothing here is a measurement, a guaranteed bound or proof that a setup loads. The output keeps `fit_verdict: not_evaluated` and `support_proof: false`, like the estimator it is built on, and never calls a context usable as a fact.

For each sequence count it prints three per-sequence contexts, in tokens:

| Column | Meaning |
|---|---|
| `conservative` | The largest context at which the estimator's **high** range is at most the budget. Use this one for planning. |
| `with 20% headroom` | The same, but the high range is at most 80% of the budget. |
| `optimistic` | The largest context at which the estimator's **low** range is at most the budget. Above this, even the low estimate exceeds the budget. |

Every estimate says which rule sized the context cache, in `cache_layout_policy` and in the text output:

| Policy | The cache it describes |
|---|---|
| `context_cache_layout_v1` | One cache that holds the full context for every layer. The estimator's own formula, with the same answers as before the policies had names. |
| `context_cache_layout_v2` | The two caches llama.cpp keeps for a file whose header marks some layers as sliding-window: the full context for the other layers, and a small cache that does not grow with the context for the marked ones. Only for architectures checked against llama.cpp ([below](#files-with-sliding-window-layers)). |

A refusal names no policy (`cache_layout_policy` is null).

A value marked `*` was limited by the trained context length in the file, not by memory: more memory would not raise it. `none` means not even one context step stays inside the limit for that column. Contexts are searched in steps of 256 tokens, the step llama.cpp pads a context to, and the trained context length itself is reported when it is the limit.

It says nothing about speed, answer quality, or how many users or agents a machine can serve. A number of parallel sequences is a server setting, not a number of people or agents; whether requests stay responsive at that setting is the separate question of [workload_capacity.md](workload_capacity.md), and that one needs measured timings.

**What would confirm it:** a real load. Start the runtime with this file at *sequences x per-sequence context* total tokens and that many parallel sequences, then check the per-sequence context the server reports (the Runner placement receipt's `observed_context_per_sequence_tokens`) and the peak memory. Runner-managed runs start llama-server with `-np 1` today, so they confirm only the one-sequence row.

## How the number is found

Little is estimated here that the estimator does not already estimate. This tool chooses one of its inputs (the head dimension, below) and, for a file with sliding-window layers, replaces its cache term (further below). The allocation comes from `infergrade.memory_fit.estimate_memory_fit` (`memory_fit_v1`): file size as a proxy for resident weights, plus the dense-transformer KV formula, plus the uncalibrated runtime-overhead range (low `max(256 MiB, 5%)`, high `max(1 GiB, 20%)` of the file size). The planner only searches over the estimator's `context_tokens` input. Because the estimate grows with context, the largest step inside the limit is found by bisection, and a result always satisfies: the reported context is inside the limit and one step more is not.

The ratios come from `fit_thresholds` in `gguf_artifact_memory_fit_v1` ([artifact_memory_fit_policy.md](artifact_memory_fit_policy.md)), so this tool does not define its own. The policy bases its ratio on the high estimate over available capacity: `conservative` is that ratio at most `tight_max_inclusive` (1.00) and the headroom column is that ratio at most `fits_max_inclusive` (0.80). The policy's `fits`/`tight`/`over` words are **not** printed: they name bands for a consumer that has compatible capacity evidence, and this tool has only a number typed by the user. `optimistic` applies the 1.00 ratio to the low estimate; the policy defines no threshold for the low range, so that column is this tool's reading and is labelled as such. KV element size (2 bytes) also comes from the policy.

### The head dimension

The estimator's KV formula is `layers x 2 x KV heads x (embedding_length / head_count) x element bytes`. llama.cpp sizes the cache from `attention.key_length` and `attention.value_length` per KV head, and uses `embedding_length / head_count` only when a file does not declare them. Some files declare a different number: Qwen3-4B has embedding 2560 and 32 heads (quotient 80) and declares 128 for both.

When a file declares both lengths and they are equal, the planner hands the estimator `head_count x declared length` as its embedding input, so the unchanged formula uses the declared head dimension. The output shows the real embedding length, `attention_head_dimension` and `head_dimension_source` (`declared_key_and_value_length` or `embedding_length_over_head_count`). The policy's geometry checks still run on the real values.

One real check, not a calibration: on a 16 GiB M1 Pro with llama.cpp b9960 and Metal, a Qwen3-4B Q4_K_M server's memory footprint grew by 1,155 MiB (as `footprint` reports it) between 8,192 and 16,384 total context tokens. The declared dimension predicts 1,152 MiB for those 8,192 tokens; the quotient predicts 720 MiB.

With a 6 GiB budget the planner gave 4 sequences of 4,864 tokens for that file, with an estimated allocation of 5.25 to 6.0 GiB. Started that way (`-c 19456 -np 4`), the server reported 4,864 tokens per slot, all four slots were filled at once, and its resident memory was 5.01 GiB: inside the budget and below the low end of the range. A tinyllama check at a 1.75 GiB budget (4 x 1,280 tokens) measured 0.81 GiB against an estimated 1.0 to 1.73 GiB. Two files on one machine; the overhead range remains uncalibrated.

The shared estimator and the `gguf_artifact_memory_fit_v1` policy are not changed by this. Used directly, they still take the quotient and understate the cache of such a file.

### Files with sliding-window layers

Some models attend to the whole context only on some layers. The others look back a fixed number of tokens, the sliding window, and llama.cpp keeps a second, small cache for them. The dense formula counts every layer at the full context and overstates such a file several times over: for Spark-X2.6-4B at 8,192 tokens it gives 1,152 MiB where the server allocates 396 MiB. Until `context_cache_layout_v2` the planner refused these files.

**What the header says.** `<arch>.attention.sliding_window` is the window in tokens. `<arch>.attention.sliding_window_pattern` is an array of true/false values, one for each layer; true marks a sliding-window layer. Both real files read for this (headers only, by ranged request) repeat local, local, local, global:

| File | Layers | Window | Sliding-window layers | Full-context layers | KV heads x key length |
|---|---|---|---|---|---|
| Spark-X2.6-4B Q4_K_M (`spark2_5`) | 36 | 512 | 27 | 9 | 4 x 256 |
| Muse-Glimmer-1.5-30B Q4_K_M (`muse-glimmer`) | 52 | 2,048 | 39 | 13 | 2 x 128 |

**The rule, from llama.cpp b13368** (commit `7b923e60`):

- An architecture that sets a window type gets `llama_kv_cache_iswa`, which holds two caches (`src/llama-model.cpp:3603-3651`). The loaders of the two architectures read the window and the pattern and set the type (`src/models/spark2-5.cpp:5-8`, `src/models/muse-glimmer.cpp:5-13`); a true entry of the array marks a sliding-window layer (`src/llama-model-loader.cpp:396-400`).
- The full-context cache has `n_ctx_seq` cells. The window cache has `GGML_PAD(min(n_ctx_seq, n_swa * (unified ? n_seq_max : 1) + n_ubatch), 256)` cells (`src/llama-kv-cache-iswa.cpp:69-73`): the window plus one micro-batch, rounded up to 256, and never more than the other cache. With the default micro-batch of 512 that is 1,024 cells for a window of 512 and 2,560 for a window of 2,048.
- Each layer of a cache holds `KV heads x key length` (and `x value length`) elements for each cell, once for each sequence unless the cache is unified (`src/llama-kv-cache.cpp:85`, `:209-210`, `:233-234`; `src/llama-hparams.cpp:140-166`).
- `n_ctx_seq` is the context of one sequence padded to 256, and `n_ubatch` is the smallest of the context, the batch size and 512 (`src/llama-context.cpp:363-365`, `:441-447`). llama-server started with an explicit `-np` does not unify the cache (`tools/server/server.cpp:153-158`), and `--swa-full`, which makes the window cache as large as the other, is off unless asked for (`common/common.h:606`).

So, for *n* sequences of *c* tokens each, with 2-byte elements:

```
cells_full   = pad256(c)
cells_window = pad256(min(cells_full, window + min(n x c, 512)))
cache bytes  = n x 2 x KV heads x key length x 2 x (full-context layers x cells_full + sliding-window layers x cells_window)
```

Weights and the overhead range are still the estimator's. Only its cache term is replaced.

**Checked against the server's own log**, llama.cpp b13368 on one RTX 4090 (24,564 MiB), Spark-X2.6-4B Q4_K_M, a file of 2,480 MiB:

| Context x at once | Context cache, server | Context cache, estimated | All buffers, server | Estimated range | Buffers beyond file and cache |
|---|---|---|---|---|---|
| 8,192 x 1 | 396 MiB | 396 MiB | 3,251 MiB | 3,132 to 3,900 MiB | 375 MiB |
| 8,192 x 2 | 792 MiB | 792 MiB | 3,647 MiB | 3,528 to 4,296 MiB | 375 MiB |
| 8,192 x 4 | 1,584 MiB | 1,584 MiB | 4,439 MiB | 4,320 to 5,088 MiB | 375 MiB |
| 8,192 x 8 | 3,168 MiB | 3,168 MiB | 6,023 MiB | 5,904 to 6,672 MiB | 375 MiB |
| 32,768 x 1 | 1,260 MiB | 1,260 MiB | 4,163 MiB | 3,996 to 4,764 MiB | 423 MiB |
| 32,768 x 2 | 2,520 MiB | 2,520 MiB | 5,423 MiB | 5,256 to 6,024 MiB | 423 MiB |
| 32,768 x 4 | 5,040 MiB | 5,040 MiB | 7,943 MiB | 7,776 to 8,544 MiB | 423 MiB |
| 32,768 x 8 | 10,080 MiB | 10,080 MiB | 12,983 MiB | 12,816 to 13,584 MiB | 423 MiB |
| 1,048,576 x 1 | did not load: "failed to allocate buffer for kv cache" | 36,972 MiB | - | 39,708 to 40,476 MiB, above the card | - |

The cache estimate is the server's figure in all eight cells, to the whole MiB the table was read at. The second file agrees to the two decimals its log prints: with 2 sequences of 16,384 tokens the server logged 416.00 MiB (16,384 cells, 13 layers) and 195.00 MiB (2,560 cells, 39 layers), and the estimate is 416.00 and 195.00 MiB.

What the server holds besides the file and the cache, its compute buffers and what the weights take beyond their size on disk, was 375 MiB at 8,192 tokens and 423 MiB at 32,768. It did not change with the number of sequences. That is inside the estimator's overhead range of 256 MiB to 1 GiB for this file, near its low end, so every measured cell is inside its estimated range, and the low estimate was 119 to 167 MiB under what the server held. These are the server's buffers as its log names them; memory on the card as `nvidia-smi` reads it is larger by what the process needs besides.

**What `context_cache_layout_v2` still refuses**, with `sliding_window_attention` and the reason in words:

- **Any architecture other than `spark2_5` and `muse-glimmer`.** llama.cpp chooses the cache class by architecture, not by these two keys. At b13368 other architectures with a window share one cache between layers (Gemma 3n, Gemma 4), keep one masked cache for all layers, add an indexer cache, or mix in recurrent state. The header cannot tell these apart, and none was checked against a log.
- **A window without a per-layer pattern in the file**, or a pattern that is a single number. llama.cpp then uses a pattern built into the loader of that architecture, which the file does not carry (the Gemma 3 loader falls back to every sixth layer, `src/models/gemma3.cpp:7`).
- **A pattern that is not true/false values, has another length than the layer count, or marks no layer**, and a window that is not a positive integer.
- **`attention.key_length_swa`, `attention.value_length_swa` or `nextn_predict_layers` present.** llama.cpp reads them for every architecture and they change the size or the number of cached layers. No checked file carries them.

It is also only this layout as llama-server is started by the Runner: f16 cache, default micro-batch, no `--swa-full`, no unified cache. Another llama.cpp build can size the window cache differently; the rule was read at b13368 and is not derived from a runtime at run time.

## Named assumptions

Each appears in the JSON `assumptions` list and in the text output.

- `total_context_is_sequences_times_per_sequence_context`: the KV cache is estimated for *sequences x per-sequence context* tokens. In llama.cpp builds without a unified KV cache, parallel slots divide the context given with `-c`, so `-c` must be the total. The Runner records what a server actually used as `observed_context_per_sequence_tokens`. A build with a unified KV cache shares one pool between sequences instead; the total is the same but no sequence is guaranteed its share.
- `artifact_size_is_resident_tensor_proxy`, `dense_transformer_kv_layout`, `f16_kv_elements`, `runtime_overhead_uncalibrated_range`: the policy's own assumptions, unchanged.
- `sliding_window_two_cache_layout`: listed in place of `dense_transformer_kv_layout` when `context_cache_layout_v2` made the estimate. The sliding-window layers keep the window plus one micro-batch of 512 tokens for each sequence, rounded up to 256 cells, and the other layers keep the full context. This is llama.cpp b13368 without `--swa-full`, without a unified KV cache and with its default micro-batch size.
- `memory_budget_is_one_combined_domain`: the budget is one unified or combined pool holding everything. Device VRAM alone, partial GPU offload and memory already used by other programs are not modelled. Subtract what else is running before choosing the budget.
- `trained_context_caps_each_sequence`: no sequence is planned beyond `<arch>.context_length`.

## When it refuses

The reader fails closed. A refusal prints the reasons, lists no contexts and exits 0. Reason codes:

| Code | Cause |
|---|---|
| `architecture_missing` | `general.architecture` is absent or not a string. |
| `missing_key` | One of `<arch>.block_count`, `.embedding_length`, `.attention.head_count`, `.attention.head_count_kv`, `.context_length` is absent. |
| `per_layer_array` | One of those keys, or a declared `.attention.key_length` / `.attention.value_length`, is an array (a value per layer). The formula takes one value for every layer; nothing is averaged or guessed. |
| `invalid_value` | One of those keys, or a declared key or value length, is not a positive integer. |
| `excluded_architecture` | The architecture name is on the Runner's list of recurrent, hybrid, MLA, encoder-only or non-language architectures, which version 1 of the policy does not cover. |
| `sliding_window_attention` | `.attention.sliding_window` or `.attention.sliding_window_pattern` is present and `context_cache_layout_v2` does not cover the file; the detail says why ([what it still refuses](#files-with-sliding-window-layers)). One more exception: `phi3.attention.sliding_window` = 0, as Phi-4 (14B) files declare, means no window and is accepted under `context_cache_layout_v1`; llama.cpp gives such a file an ordinary full-context cache. Phi-4-mini declares a non-zero window and is still refused. |
| `mla_attention`, `recurrent_or_hybrid_state` | A marker key is present (`.attention.kv_lora_rank`, `.ssm.*`, `.rwkv.*`), whatever the architecture is called. |
| `head_dimension_differs_from_formula` | `.attention.key_length` and `.attention.value_length` are not the same number, after an absent one is taken as `embedding_length / head_count`. The formula takes one head dimension for both. |
| `split_gguf_file` | The file is one part of a split GGUF, so its size is not the model size. |
| `architecture_rejected_by_policy` | The policy's geometry checks failed on the file's real values (for example more KV heads than heads, or an embedding length the head count does not divide, even when key and value lengths are declared). |
| `artifact_size_exceeds_memory_budget` | The file alone is at least as large as the budget. |

## Scope and limits

- **The list of sliding-window architectures is hand-kept too**, and short on purpose: two architectures, each read in llama.cpp's source and checked against a log. A new architecture with the same keys is refused until someone does the same for it.
- **The excluded-architecture list is a conservative hand-kept list**, not derived from a runtime. An unlisted architecture with an unusual cache that sets none of the marker keys would be estimated with the dense formula. The architecture name is printed so a reader can judge.
- **KV precision and offload are runtime choices** the file cannot show. A runtime started with a quantized KV cache, or with layers on a GPU whose VRAM is the real limit, is outside this estimate.
- **Multimodal projectors, LoRA adapters, draft models and prompt caches** take memory and are not counted.
- **Not calibrated.** Two dense estimates have been compared against one real load each (see the head dimension section), and the sliding-window cache against the server's log in eight cells of one file and both caches of one cell of another; the overhead range was only seen to hold for the first, on one card. That is a check, not a calibration. Calibration against context-matched placement receipts is separate Runner work.
- **One file, one budget.** No comparison between quants or models, and no score, rank or recommendation.
