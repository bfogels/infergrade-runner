# Document questions at a chosen load (experimental)

A setup can be fast and still answer badly. This checks whether a local model answers
questions about whole public documents, under the context size, number of simultaneous
questions and prompt caching that you picked for speed. It is part of the
[public benchmark lane](public_harness_lane.md), whose rules all apply. Results stay on this
machine and feed no score.

**What it shows:** how often the model picks the right one of four answers after reading the
whole document, at this load.

**What it does not show:** how good a retrieval system is. Nothing is searched, no passages are
chosen, there are no follow-up questions, and answers are letters, not prose or citations. A good
result here says that this setup does not break document reading. It does not say that a document
chat built on it is right.

## The questions

[LongBench v2](https://github.com/THUDM/LongBench) ([paper](https://arxiv.org/abs/2412.15204), data Apache-2.0), asked
and graded by unmodified EvalScope 1.16.0.

| Panel | Items | Tokens read in all | Longest question |
|---|---|---|---|
| `longbench-v2-docs-24-v1` | The first 24 of the 88, to choose settings and see the cost | 422,525 | 25,931 |
| `longbench-v2-docs-88-v1` | Every question about one or several documents that fits | 1,650,570 | 28,307 |

Papers, contracts, government and financial reports, news and stories. Counts are `o200k_base`
tokens of the whole prompt; your model counts differently. The rule was written before any model
ran, and is in the panel files: every item under 28,672 tokens, ordered so that the first part
holds each document type and length in proportion.

Of the 503 questions, 118 have fewer than 32,768 tokens, and 88 of those are about documents and leave
room for a reply. Only 8 would leave the same 4,096 tokens
of room in a context of 16,384, and none in 8,192. **A setup with
less than about 31,000 tokens of context per session cannot be checked here, so make no claim
about its document answers.**

## Use it

```bash
infergrade public-benchmark prepare --harness evalscope --data longbench_v2   # 466 MB of data
infergrade public-benchmark run --request-file loaded.json --output runs/loaded
infergrade public-benchmark rescore --output runs/loaded
```

The request is that of the lane with two more fields, which only these panels take:

```json
{
  "request_version": "infergrade.public_harness_request.experimental_v1",
  "panel": "longbench-v2-docs-88-v1",
  "protocol": "paired_v1",
  "concurrency": 4,
  "prompt_cache": true,
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 32768, "gpu_layers": 99},
  "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 180224,
             "wall_seconds": 14400, "request_timeout_seconds": 1800}
}
```

- **`concurrency`** is how many questions are asked at once, 1 to 8, or 1 if left out. A managed server gets as many
  slots, and `context_tokens` is for **each** of them: this example needs memory for 131,072. With thinking on,
  raise both the output limit and the context.
- **`prompt_cache`** lets the server reuse the beginning of a prompt it has just read, as the
  document workload of the [speed lane](endpoint_performance.md) does. It is off if left out. It is sent by name in every request.
  Each document is asked about once, so there is almost nothing to reuse here. This does
  not test follow-up questions on a document that the server still holds.

Both are part of the run's identity. A resume with another load is refused, and so is an
ordinary `compare` of two loads.

## What is checked

Beside the lane's own checks, a run gets no score if:

- a document does not fit. Too small a `context_tokens` is refused before the model loads. If the
  model counts more tokens than expected, llama-server refuses the question and the run stops;
- a question was not sent with its whole document, exactly as in the data;
- the server reports reading under three quarters of the expected tokens, or does not say. Some servers cut long
  prompts without a word;
- a reply ended because the context was full, not because the model or the limit ended it;
- the server's log never shows `concurrency` questions in progress at the same time;
- the server reused prompts although `prompt_cache` was off, or a managed one does not say.

An attached server is refused unless it states how much context each question gets, as llama-server
and vLLM do. Otherwise it could cut long documents by a fifth and nothing would show it. vLLM may report that it
reused the first lines, which all prompts share, even for questions asked once. With `prompt_cache` off such a run gets no
score, so start vLLM with `--no-enable-prefix-caching`, or set `prompt_cache` to true.

Token counts and reuse are checked after the first two replies, so a server that cannot pass is stopped early.

The report's `load` section holds `most_at_once` and `share_of_time_at_full_load` (null on an attached server),
where the model's weights were, `reused_input_tokens`, and two figures to read beside the score. Towards the end of every run fewer
questions are left, so the share is always under 1 with several at once.
A run on a server that Runner started gets no score if its log shows fewer or more at once than was asked for.

- **`answers_not_read`**: replies in which EvalScope found no answer. They count as wrong. The
  prompt asks for a last line `ANSWER: C`. The reader takes the last such marker and is not
  confused by what follows, so "I hope this helps!" does no harm, unlike in SuperGPQA. But "The correct answer is C.", `ANSWER: c` and
  `ANSWER: "C"` are not read. If this number is high, the score is about format.
  `check-load` treats these replies like cut-off ones.
- **`same_letter_passes`**: what naming one letter every time would pass, 32 of 88 and 11 of 24. Over
  the 64 it is 21, and a model needs 29 of the 64 to be clearly better.
  A model near that number shows nothing.

There is no second scorer. The authors' own script expects another prompt than EvalScope's, so
do not compare these scores with the LongBench v2 leaderboard.

Times in the report were measured under this load. Several at once share the machine, so each answer takes longer.
With several at once, as many replies can pass the total-token limit before the run stops. Such a run gets no score.

## Does the load change the answers?

Batching and prompt caching change the order of the arithmetic. Even with greedy
sampling, some replies can then differ. To see whether that costs right answers, run one setup three
times with request files that differ only in the load:

| File | `concurrency` | `prompt_cache` |
|---|---|---|
| `alone.json` | 1 | false |
| `loaded.json` | your operating point, such as 4 | as in your operating point |

```bash
for name in alone alone-again loaded; do
  infergrade public-benchmark run --request-file "${name%-again}.json" --output "runs/$name" &&
  infergrade public-benchmark rescore --output "runs/$name" || break
done
infergrade public-benchmark compare --reference runs/alone --candidate runs/alone-again --margin 0.10
infergrade public-benchmark check-load --alone runs/alone --loaded runs/loaded --margin 0.10
```

The first comparison shows how much changes when nothing was changed. `check-load` is the only
command that compares two loads. `--alone` must be a run with concurrency 1 and `prompt_cache` false, because any other baseline could
hide what the load does. Two runs that differ in anything else are refused, also if the model's weights
were on different devices. Use one machine for both: nothing proves that.

With two cards, llama.cpp shares out a model by the memory that is free, so two honest runs can differ. A fixed split
avoids that, but a managed server has no setting for it yet. Free both cards before each run, or show
the server one card with `CUDA_VISIBLE_DEVICES`. A different share on the same devices is allowed and noted in the output.

**Choose on 24, confirm on 64.** Choose settings with the small panel, then run the large one once for
each load. `check-load` takes its result from the 64 questions that are only in the large panel. It
shows the 24 under `selection` and never adds the two, because a gain on questions that helped to choose
would hide a loss on the others. If you look at the 64 and then change a setting, they confirm nothing
any more. The command cannot tell.

| `result` | Meaning, for the 64 questions |
|---|---|
| `no_loss_beyond_margin` | A loss larger than the margin is ruled out |
| `loss_beyond_margin` | The loss is larger than the margin |
| `holds_only_as_graded` | One of the two above, but not if every cut-off or unread reply in either run is counted as lost, or as won. If they were cut off, it holds only at this output limit, so raise it |
| `unresolved` | Neither. `confirmation.outcome` still says if some loss was detected |
| `withheld` | A run is too weak to judge by the [comparison's rules](public_harness_lane.md#compare-two-runs), counted over the 64; or EvalScope could not read over 10% of the replies; or the model does not beat naming one letter clearly and by at least the margin, so a loss might not show; or only the small panel was run |

**64 questions see only large losses.** The table shows the largest loss that is still possible, at 95%:

| Gained | Lost | Loss still possible |
|---|---|---|
| 0 | 0 | 5.7 points |
| 1 | 1 | 7.0 points |
| 2 | 2 | 8.1 points |
| 4 | 4 | 9.9 points |
| 0 | 1 | 8.3 points |
| 0 | 2 | 10.7 points |

So a margin of 10 points can be met if few answers change, at best just with 4 gained and 4 lost, and a
margin of 5 can never be met. Two answers lost and none gained already leave 10 points open. The output gives this
number for your runs as `loss_still_possible`, at its worst over the three ways of counting cut-off and unread replies.

The same unreadable reply in both runs counts as no change.

**Two model files** are compared with [`compare`](public_harness_lane.md#compare-two-runs), at the same load. On these panels it
also counts unread replies like cut-off ones, and withholds "no damage" from a model that does not beat naming
one letter by the margin. It uses all 88 questions, so it confirms nothing that was chosen on the first 24.

**"No loss" with the cache on says almost nothing about caching,** because each document is asked about
once. The output repeats this beside the number of reused tokens.

## Why this benchmark

Screened on 19 December 2026 in the code of the two harnesses that the lane already pins.

| Candidate | In a pinned harness | Decision |
|---|---|---|
| **LongBench v2** | EvalScope | **Chosen.** Real documents, sent whole, graded by a fixed rule, Apache-2.0, one file |
| ContractNLI | EvalScope | Not now. Contracts of 305 to 7,741 tokens, so it could serve smaller contexts, but the copy that the harness uses has no stated licence |
| DocMath-Eval | EvalScope | No. Asks another model to judge by default |
| AA-LCR, CL-bench, LongMemEval | EvalScope | No. Another model judges |
| LoCoMo | EvalScope | No. Long conversations, not documents |
| InfiniteBench | inspect-evals | No. Over 100,000 tokens per item on average, and the harness cuts what is too long |
| HELMET retrieval QA | Neither | No. Needs a third harness and 9 to 11 GB of data |
| RULER | Neither | No. Mostly facts planted in filler text, which tests recall, as MRCR does |
| LongBench Pro (2026) | Neither | Look again when a pinned harness has it: 1,500 real documents from 8K tokens up, Apache-2.0 data, no licence on its code |
