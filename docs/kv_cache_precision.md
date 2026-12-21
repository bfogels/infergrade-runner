# KV cache precision (experimental)

While a model reads a prompt, llama.cpp stores keys (K) and values (V) for every token and
attention layer. This cache grows with the context and can take more memory than a small
model's weights. llama-server can store it in fewer bits. This page says how to ask for
that in the [public benchmark lane](public_harness_lane.md) and the
[speed lane](endpoint_performance.md), what Runner checks, and how to compare one model
file at different cache precisions.

Nothing here writes a prompt, reads an answer or grades. Results stay on this machine.

## Ask for it

Add `kv_cache` to a **managed** server. K and V are named separately:

```json
"server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
           "context_tokens": 40960, "gpu_layers": 99,
           "kv_cache": {"k": "q4_0", "v": "q4_0"}}
```

| Called here | llama.cpp type | Bits per stored value |
|---|---|---|
| Full precision | `f16`, llama.cpp's default and what every earlier run of these lanes used | 16 |
| 8-bit | `q8_0` | 8.5 |
| 4-bit | `q4_0` | 4.5 |
| Wider than the default | `f32` | 32 |

The half bit is a 16-bit scale that each block of 32 quantized values carries. Other
types the server knows are refused here until someone needs and checks them.

Runner adds `-ctk <k> -ctv <v> -fa on` to the server's command line. Flash attention is
asked for by name on every run that names cache types, also for `f16`, so that the runs
differ in the types alone. A quantized V cache does not work without it.

- **A request without `kv_cache` is started, identified and reported exactly as before.**
  Its server gets no new argument and its report no new field.
- The types are part of the run's identity, so a resume with other types is refused.
- An attached server cannot name them: nothing could confirm what it uses.
- `infergrade public-benchmark run` and `infergrade endpoint-performance` take the field.
  Agent tasks and jobs queued by a Hub refuse it as an unknown field.
- A run that names its types cannot be compared with one that names none, and a
  comparison needs one Runner version for all runs. So run the `f16` side again with
  `"kv_cache": {"k": "f16", "v": "f16"}`. Earlier runs cannot stand in for it.

## What is checked

The command line proves nothing. Before the first question Runner reads what the server
logged **while it loaded** in this attempt, up to its line `model loaded`, and asks
nothing unless that shows:

- one type for the K cache and one for the V cache, **equal to the requested ones**. A
  model can have two caches. If they differ in type, nothing is confirmed;
- **flash attention asked for by name and left on**: `llama_context: flash_attn = enabled`.
  A server that is left to choose logs `auto`. So the log of a run that named no cache
  types can never confirm a report that names them.

If a line is missing, the run is refused: a build that logs differently gets no score
until its words are added. Each attempt of a resumed run has to confirm the types again.
A resume is also refused, before any question, if the server's record differs from an
earlier attempt's in any field, such as `graph_splits`. That attempt asked nothing, so the
folder can still be resumed on a server that matches.

What the server writes after loading is not read, by the run or by any later check. A
build that never writes `model loaded` is read to the end of the attempt.

The report then holds both sides:

```json
"kv_cache": {
  "requested": {"k": "q4_0", "v": "q4_0", "flash_attention": "on"},
  "effective": {"k": "q4_0", "v": "q4_0", "flash_attention": "enabled",
                "k_mib": 217.69, "v_mib": 217.69, "cells": [40960, 1024], "layers": [9, 27],
                "rotation_k": 256, "rotation_v": 64, "graph_splits": "2"}
}
```

| Field of `effective` | Meaning |
|---|---|
| `k`, `v` | The types the server says it allocated. Null if its log does not settle one |
| `flash_attention` | `enabled`, `disabled`, or null if the log does not say |
| `k_mib`, `v_mib` | The bytes the server counted for each side, over all caches. This is the memory the cache takes |
| `cells`, `layers` | Tokens and layers of each cache. A second, short one belongs to layers that look at a window |
| `rotation_k`, `rotation_v` | Above 0, this build rotates the values of that side before it quantizes them |
| `graph_splits` | Into how many parts the server cut its work between devices |

The same record is in `reported_server.kv_cache` and in each attempt. `rescore` reads
the load part of every attempt in the saved server log again and refuses a report that
says anything else. The numbers above are an example worked out with the formula below, not a
measurement.

## What llama-server b13368 does

Read in the pinned build's own help text, in its source at commit `7b923e60`
(tag `b13368`), and in logs of real runs on a Mac. **No run with a quantized cache was
made for this page.** The lines such a run logs are known from the source and from `f16`
runs only.

| Fact | How it was checked |
|---|---|
| `-ctk` and `-ctv` default to `f16` and take `f32`, `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`. `-fa` takes `on`, `off`, `auto` and defaults to `auto` | `llama-server --help` of the pinned binary |
| At load it logs `llama_kv_cache: size = ... MiB (... cells, ... layers, .../... seqs), K (f16): ... MiB, V (f16): ... MiB`, once for each cache, and `llama_context: flash_attn = auto` | Real logs of this build, and the same text in the source and in the binary |
| The sizes in that line are the bytes of the allocated cache tensors, so they follow from the type | Source, `llama_kv_cache::size_k_bytes` |
| `/props` and `/slots` do not report the cache types | No mention in the server's sources. Only the log has them |
| The server starts to answer `/health` and then writes `model loaded`. A run can therefore read the log just before that line is there | Source, `server.cpp`, and real logs, where it is the last line of each load |
| A quantized V cache with flash attention on `auto` switches it on and logs `enabling flash_attn since it is required for quantized V cache`. With `off` the server refuses to load | Source, `llama_init_from_model` |
| A quantized K cache alone does not need flash attention. On `auto`, a server that finds no support logs `Flash Attention not supported, set to disabled` and goes on with plain attention | Source, `resolve_fused_ops` |
| With `-fa on` the server does not test whether the device supports it | Source: the test runs only on `auto` |
| A quantized type needs a head size that is a multiple of 32, or the server refuses to load. Some architectures refuse different K and V types | Source, `llama_init_from_model` |
| Quantized values are rotated first where the head size is a multiple of 64. `LLAMA_ATTN_ROT_DISABLE` switches that off, and the log shows `n_rot_k` and `n_rot_v` | Source. Runner starts the server with a fixed environment, so that variable never reaches it |
| Metal's flash attention kernel takes `f32`, `f16`, `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, and **only if K and V have the same type** | Source, `ggml-metal-device.m` |

**Assumed, not checked:** with `-fa on` and no kernel on the device, the attention runs on
the processor instead. On a Mac that would be any run with different K and V types. Its
answers would still come from the requested cache, but it would be slow, and `graph_splits`
should be higher than in the `f16` run. `compare` prints a note when the two sides differ in
it. Until a real run shows what that looks like, keep K and V the same on a Mac if speed matters.

## Compare cache types

```bash
infergrade public-benchmark compare --comparator runs/f16 --candidate runs/q4 --margin 0.03
```

`compare` still refuses two runs that differ in anything but the model file. From the
command line it now also takes **two runs of one model file whose only difference is the
KV cache types**. It then says `"differs_in": "kv_cache"` and shows both sides'
`requested` and `effective` records. For two files started with the same types it says
`"model_file"`, and null where one file ran twice with the same types. It refuses:

- a pair of which only one names its types;
- a pair that differs in the model file **and** in the types;
- any other difference, as before: panel, protocol, sampler, seed, limits, context, GPU
  layers, server file, harness, Runner's code, or what the servers reported;
- a report whose `effective` record does not confirm its request, whichever side it is;
- caches with different cells or layers, or sizes that do not follow the bits of their
  types. A cache labelled `q4_0` that is as large as an `f16` one is not believed;
- on panels with one reply per question, a question that reached the two servers at
  different prompt lengths.

Question ids and order are checked for each run against the pinned panel, as always.

**The size check and rounding.** llama-server prints each size from a 32-bit float, with
two decimals. The check allows for both: half a hundredth of a MiB for each cache, and one
part in eight million of the size. Without the second part an honest pair could be
refused once a side passed about 4 GiB at `f16`, and a search found the first such pairs
near 14 GiB. With it, no size is known at which an honest pair is refused: pairs up to
about 400 GiB a side are tested. The example below has 0.7 GiB a side.

The output keeps `compare_version` 2. `differs_in` and `kv_cache` appear only where both
sides name their types, and every other field keeps its name and meaning.

The statistics are those of every comparison: see
[paired difference](paired_difference.md). MRCR's score stays a fraction from 0 to 1 and is
never turned into pass or fail. Whole conversations are resampled, and the interval is
widened for kinds of conversation that a small panel may have missed. A repeat given with
`--repeat` has to use one side's own cache types.

Code that compares model files or engine builds, such as `index-components` and engine
qualification, does not get this exception and refuses such a pair as before.

**Sets of runs that all name the same types.** `check-curve` and `check-load` take two
runs of one setup. They show both runs' records under `kv_cache`. `index-components`, and
the confirmation report built on it, has no rules for such runs yet and sets each one
aside by name, also when every run names the same types.

## Speed and memory

The speed lane starts and checks its server with the same code, so a request for
`endpoint-performance` takes the same `server.kv_cache`, refuses to start its load on a
server that does not confirm it, and records `request.server.kv_cache` and
`reported_server.kv_cache`. `--compare` of two runs with other types is always a
`practical_deployment`, names `kv_cache` as the difference, and shows both sides' records.
It names no winner from one run each.

What these lanes record that a change of cache type can move:

| Question | Where |
|---|---|
| Memory of the cache itself | `effective.k_mib` and `v_mib`, the server's own count |
| Memory in use on NVIDIA cards, also at its peak | `card_readings` of a speed run. **On a Mac only memory pressure is read, so there is no peak memory figure there** |
| Time to the first answer and to the finished reply, median and 95th percentile | A speed run's `first_answer_ms` and `finished_ms` at each load |
| How much fits | `full_contexts_that_fit` for vLLM only. For llama-server, the largest `context_tokens` that loads is found by trying |
| Seconds and tokens per question in a quality run | `observed` in the report. Indicative only |

## How much memory to expect

One side of one cache takes

    cells x streams x layers x values x bits / 8 bytes

`cells` is the context of one slot, `streams` the number of slots, and `values` what one
layer stores for one token: `n_embd_k_gqa` or `n_embd_v_gqa` in the server's log. Layers
that look at a window have a cache of their own with few cells. So `q8_0` takes 53.1% of
`f16` and `q4_0` 28.1%, whatever the model.

Checked against a real log: 8,192 cells, 6 layers and 512 values at 16 bits are 48.00 MiB,
which is what the server reported.

For a 4B model whose `f16` runs here logged 9 layers with the whole context and 27 with a
1,024-token window, 1,024 values each, at 40,960 tokens of context and one slot:

| Types | K and V, whole context | K and V, window | Total | Saved |
|---|---|---|---|---|
| `f16` | 1,440.0 MiB | 108.0 MiB | 1,548.0 MiB | |
| `q8_0` | 765.0 | 57.4 | 822.4 | 725.6 MiB |
| `q4_0` | 405.0 | 30.4 | 435.4 | 1,112.6 MiB |

This is the cache alone. Weights and working memory do not change. A model without window
layers saves more: 36 such layers would take 5,760 MiB at `f16`.

## A first experiment (planned, not run)

**Purpose.** Find out whether the three settings run at all on this machine, whether the
server confirms them, whether the memory matches the table, and whether anything
collapses. **It is a check of feasibility, memory and timing only.** It is too small to
show that a cache type does no harm, and in many cases too small to show harm.

**Setup.** One model file, the same weights for every run, `paired_v1`, one slot, a
context of 40,960 tokens, every layer on the GPU. Three runs for each panel:
`f16`/`f16`, `q8_0`/`q8_0`, `q4_0`/`q4_0`.

| Panel | Questions | Output limit | Needs |
|---|---|---|---|
| `mrcr-2needle-12-v1` | 12 conversations of 16K to 32K tokens | 1,024 | `prepare --data openai_mrcr`, 191 MB |
| `longbench-v2-docs-24-v1` | 24 questions about whole documents, up to 25,931 tokens | 2,048 | `prepare --data longbench_v2`, 466 MB |

The request for MRCR with a 4-bit cache. The other five differ only in `panel`,
`model.label`, `kv_cache` and the limits:

```json
{
  "request_version": "infergrade.public_harness_request.experimental_v1",
  "panel": "mrcr-2needle-12-v1",
  "protocol": "paired_v1",
  "model": {"label": "my-model-kv-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 40960, "gpu_layers": 99,
             "kv_cache": {"k": "q4_0", "v": "q4_0"}},
  "limits": {"output_tokens_per_item": 1024, "total_output_tokens": 12288,
             "wall_seconds": 7200, "request_timeout_seconds": 1800}
}
```

For LongBench use `"panel": "longbench-v2-docs-24-v1"` and
`"limits": {"output_tokens_per_item": 2048, "total_output_tokens": 49152, "wall_seconds": 7200, "request_timeout_seconds": 1800}`.
For the other settings use `{"k": "f16", "v": "f16"}` and `{"k": "q8_0", "v": "q8_0"}`.

```bash
infergrade public-benchmark run --request-file mrcr-f16.json --output runs/kv/mrcr-f16
infergrade public-benchmark rescore --output runs/kv/mrcr-f16
# the same for mrcr-q8, mrcr-q4, docs-f16, docs-q8, docs-q4
infergrade public-benchmark compare --comparator runs/kv/mrcr-f16 --candidate runs/kv/mrcr-q4 --margin 0.03 --alpha 0.0125
```

Four comparisons are planned, each quantized setting against `f16` on each panel, so each
gets a quarter of the error rate.

**Decide before looking at any answer:**

1. A run that is refused is a finding about the build, not a reason to change the check.
2. `effective.k_mib` and `v_mib` should match the formula. If not, stop and find out why.
3. `hit_token_cap` has to be 0 on MRCR: a reply that is cut off still earns part of the score.
4. If `graph_splits` differs between the settings, treat every time as suspect.
5. Only `damage_beyond_margin` counts as a finding about quality. Any other outcome means
   "not shown".
6. Read `weak_spots`, `hit_token_cap` and `side_by_side` beside every verdict. If more
   than 10% of the replies of either run are cut off or empty, or on LongBench hold no
   answer that EvalScope could read, the verdict is `withheld`. That is also what a
   collapse looks like when the model stops answering, so `withheld` is not "no finding".

**What it can show**

- That each setting loads, is confirmed and answers every question.
- How much memory the server allocates for each setting.
- A collapse, and nothing smaller. At the error rate of 0.0125 the interval for 12
  conversations is widened by about 38 points either way, so only a mean drop of about
  0.7 of the score's range reads as damage. On 24 questions, 8 lost and none gained
  reads as damage, and 7 does not.
- Not even that for a weak model. A score cannot fall by more than it is, so MRCR-12
  can show damage only if the `f16` run's own mean is above about 0.7. On LongBench,
  naming one letter every time passes 11 of 24. A model near that has no 8 answers
  to lose.
- Roughly how long each setting takes for a question, from `observed`.

**What it cannot show**

- That a setting does no harm. With no changed answer at all, 24 questions leave a loss
  of up to 20.6 points open at that error rate, and 12 conversations far more. Clearing
  a 3-point margin then takes at least 202 questions when none changes. At an error
  rate of 0.05 it takes 125, and about 870 if one answer in ten changes.
- Anything from LongBench's first 24 questions that is then confirmed on them: they are
  the panel's selection part. A model that scores near chance there has no loss to show.
- Speed. Use the speed lane for that, on a calm machine, with both orders.
- Anything about other models, other context lengths, thinking, sampling, other builds,
  or a build with rotation switched off. These are one machine's results.

**Cost.** Not measured for long prompts. An earlier run of a 4B model on this Mac read
about 410 prompt tokens a second at 2K to 3K tokens and wrote 26. If long prompts read at
300, one setting takes about 45 to 55 minutes for both panels, and all three about 2.5 to
3 hours. **The 300 tokens a second for prompts of 16K to 32K tokens is a guess. Nobody
has measured it.** A quantized cache may be slower or faster. That is one of the things
to find out.

**What to look for in the first real run.** In `private/server.log`, before `model loaded`:

- `llama_context: flash_attn            = enabled`.
- `llama_kv_cache: size = ... K (q4_0): ... MiB, V (q4_0): ... MiB`, with the requested
  types. Twice for a model with window layers.
- `llama_kv_cache: n_rot_k = ...` and `n_rot_v = ...` above 0 for a quantized type, and 0
  for `f16`.
- `sched_reserve: graph: nodes = ..., splits = N` with the same N as the `f16` run.
- In the report, `k_mib` and `v_mib` at 53.125% of the `f16` run's for `q8_0` and at
  28.125% for `q4_0`, give or take the rounding of each line.

No real quantized log has been seen yet, so any of these refusals could be a false one.
Keep the folder and the log, and compare the lines above with what the server wrote:

| Refusal | It is false if |
|---|---|
| `does not show one type for its K cache and one for its V cache` | the log has the cache line in other words, or one cache of a model keeps another type by design |
| `did not confirm flash attention` | the log says that flash attention is on in other words than `flash_attn = enabled` |
| `the sizes of the servers' K caches do not follow their types` | the server's own sizes are right and include something the formula leaves out |
| `differ in cells or layers` | a quantized cache is laid out with other cells or layers than the `f16` one for the same context |
| `KV cache record changed since the earlier attempt` | the same server, started twice in the same way, logs another `graph_splits` or size |
| `a question reached the two servers at different lengths` | the server counts prompt tokens differently with another cache type |

**After it.** A comparison that could clear a margin needs a larger pinned MRCR panel,
chosen by a written rule before any model runs on it, and the 64 confirmation questions
of `longbench-v2-docs-88-v1`. Neither exists as a KV cache plan yet.

## Limits

- The check reads llama-server's log format at b13368. Nothing but the log says which
  types were used, so a server that logs them wrongly would not be caught, except by the
  size check in a comparison.
- Flash attention is confirmed as requested. Where its kernel ran is not shown.
- No quantized cache has been run through this yet, on any machine.
- Peak memory of the whole server is not recorded on a Mac.
- Split K and V types are allowed in a request, but untested on a real server.
- A Hub cannot queue these runs, and does not show the new fields.
- The reader of earlier sessions (`session_history`) takes a run that names cache types
  like any other and does not show the types.
