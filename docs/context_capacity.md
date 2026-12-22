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

A value marked `*` was limited by the trained context length in the file, not by memory: more memory would not raise it. `none` means not even one context step stays inside the limit for that column. Contexts are searched in steps of 256 tokens, the step llama.cpp pads a context to, and the trained context length itself is reported when it is the limit.

It says nothing about speed, answer quality, or how many users or agents a machine can serve. A number of parallel sequences is a server setting, not a number of people or agents; whether requests stay responsive at that setting is the separate question of [workload_capacity.md](workload_capacity.md), and that one needs measured timings.

**What would confirm it:** a real load. Start the runtime with this file at *sequences x per-sequence context* total tokens and that many parallel sequences, then check the per-sequence context the server reports (the Runner placement receipt's `observed_context_per_sequence_tokens`) and the peak memory. Runner-managed runs start llama-server with `-np 1` today, so they confirm only the one-sequence row.

## How the number is found

Nothing new is estimated here, with one input chosen by this tool (the head dimension, below). The allocation comes from `infergrade.memory_fit.estimate_memory_fit` (`memory_fit_v1`): file size as a proxy for resident weights, plus the dense-transformer KV formula, plus the uncalibrated runtime-overhead range (low `max(256 MiB, 5%)`, high `max(1 GiB, 20%)` of the file size). The planner only searches over the estimator's `context_tokens` input. Because the estimate grows with context, the largest step inside the limit is found by bisection, and a result always satisfies: the reported context is inside the limit and one step more is not.

The ratios come from `fit_thresholds` in `gguf_artifact_memory_fit_v1` ([artifact_memory_fit_policy.md](artifact_memory_fit_policy.md)), so this tool does not define its own. The policy bases its ratio on the high estimate over available capacity: `conservative` is that ratio at most `tight_max_inclusive` (1.00) and the headroom column is that ratio at most `fits_max_inclusive` (0.80). The policy's `fits`/`tight`/`over` words are **not** printed: they name bands for a consumer that has compatible capacity evidence, and this tool has only a number typed by the user. `optimistic` applies the 1.00 ratio to the low estimate; the policy defines no threshold for the low range, so that column is this tool's reading and is labelled as such. KV element size (2 bytes) also comes from the policy.

### The head dimension

The estimator's KV formula is `layers x 2 x KV heads x (embedding_length / head_count) x element bytes`. llama.cpp sizes the cache from `attention.key_length` and `attention.value_length` per KV head, and uses `embedding_length / head_count` only when a file does not declare them. Some files declare a different number: Qwen3-4B has embedding 2560 and 32 heads (quotient 80) and declares 128 for both.

When a file declares both lengths and they are equal, the planner hands the estimator `head_count x declared length` as its embedding input, so the unchanged formula uses the declared head dimension. The output shows the real embedding length, `attention_head_dimension` and `head_dimension_source` (`declared_key_and_value_length` or `embedding_length_over_head_count`). The policy's geometry checks still run on the real values.

One real check, not a calibration: on a 16 GiB M1 Pro with llama.cpp b9960 and Metal, a Qwen3-4B Q4_K_M server's memory footprint grew by 1,155 MiB (as `footprint` reports it) between 8,192 and 16,384 total context tokens. The declared dimension predicts 1,152 MiB for those 8,192 tokens; the quotient predicts 720 MiB.

With a 6 GiB budget the planner gave 4 sequences of 4,864 tokens for that file, with an estimated allocation of 5.25 to 6.0 GiB. Started that way (`-c 19456 -np 4`), the server reported 4,864 tokens per slot, all four slots were filled at once, and its resident memory was 5.01 GiB: inside the budget and below the low end of the range. A tinyllama check at a 1.75 GiB budget (4 x 1,280 tokens) measured 0.81 GiB against an estimated 1.0 to 1.73 GiB. Two files on one machine; the overhead range remains uncalibrated.

The shared estimator and the `gguf_artifact_memory_fit_v1` policy are not changed by this. Used directly, they still take the quotient and understate the cache of such a file.

## Named assumptions

Each appears in the JSON `assumptions` list and in the text output.

- `total_context_is_sequences_times_per_sequence_context`: the KV cache is estimated for *sequences x per-sequence context* tokens. In llama.cpp builds without a unified KV cache, parallel slots divide the context given with `-c`, so `-c` must be the total. The Runner records what a server actually used as `observed_context_per_sequence_tokens`. A build with a unified KV cache shares one pool between sequences instead; the total is the same but no sequence is guaranteed its share.
- `artifact_size_is_resident_tensor_proxy`, `dense_transformer_kv_layout`, `f16_kv_elements`, `runtime_overhead_uncalibrated_range`: the policy's own assumptions, unchanged.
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
| `sliding_window_attention`, `mla_attention`, `recurrent_or_hybrid_state` | A marker key is present (`.attention.sliding_window`, `.attention.sliding_window_pattern`, `.attention.kv_lora_rank`, `.ssm.*`, `.rwkv.*`), whatever the architecture is called. One exception: `phi3.attention.sliding_window` = 0, as Phi-4 (14B) files declare, means no window and is accepted; llama.cpp gives such a file an ordinary full-context cache. Phi-4-mini declares a non-zero window and is still refused. |
| `head_dimension_differs_from_formula` | `.attention.key_length` and `.attention.value_length` are not the same number, after an absent one is taken as `embedding_length / head_count`. The formula takes one head dimension for both. |
| `split_gguf_file` | The file is one part of a split GGUF, so its size is not the model size. |
| `architecture_rejected_by_policy` | The policy's geometry checks failed on the file's real values (for example more KV heads than heads, or an embedding length the head count does not divide, even when key and value lengths are declared). |
| `artifact_size_exceeds_memory_budget` | The file alone is at least as large as the budget. |

## Scope and limits

- **The excluded-architecture list is a conservative hand-kept list**, not derived from a runtime. An unlisted architecture with an unusual cache that sets none of the marker keys would be estimated with the dense formula. The architecture name is printed so a reader can judge.
- **KV precision and offload are runtime choices** the file cannot show. A runtime started with a quantized KV cache, or with layers on a GPU whose VRAM is the real limit, is outside this estimate.
- **Multimodal projectors, LoRA adapters, draft models and prompt caches** take memory and are not counted.
- **Not calibrated.** Two estimates have been compared against one real load each (see the head dimension section); that is a check, not a calibration. Calibration against context-matched placement receipts is separate Runner work.
- **One file, one budget.** No comparison between quants or models, and no score, rank or recommendation.
