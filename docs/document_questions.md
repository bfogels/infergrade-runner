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
| `longbench-v2-docs-24-v1` | The first 24 of the 88, to test the machinery and the cost | 422,525 | 25,931 |
| `longbench-v2-docs-88-v1` | Every question about one or several documents that fits | 1,650,570 | 28,307 |

Papers, contracts, government and financial reports, news and stories. Counts are `o200k_base`
tokens of the whole prompt; your model counts differently. The rule was written before any model
ran, and is in the panel files: every item under 28,672 tokens, ordered so that the first part
holds each document type and length in proportion.

Of the 503 questions, 118 have fewer than 32,768 tokens, and 88 of those are about documents and leave
room for a reply. Only 14 would leave such room in 16,384 tokens, and none in 8,192. **A setup with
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
- the server's log never shows `concurrency` questions in progress at the same time. Towards the end
  of every run fewer are left, so the last answers come at a lower load;
- the server reused prompts although `prompt_cache` was off.

The report's `load` section holds `most_at_once` (null on an attached server), `reused_input_tokens`, and
two figures to read beside the score:

- **`answers_not_read`**: replies in which EvalScope found no answer. They count as wrong. The
  prompt asks for a last line `ANSWER: C`. The reader takes the last such marker and is not
  confused by what follows, so "I hope this helps!" does no harm, unlike in SuperGPQA. But "The correct answer is C.", `ANSWER: c` and
  `ANSWER: "C"` are not read. If this number is high, the score is about format.
- **`same_letter_passes`**: what naming one letter every time would pass, 32 of 88 and 11 of 24.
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
command that compares two loads. It refuses two runs that differ in anything else, and reports gained and lost
answers with the verdicts of [`compare`](public_harness_lane.md#compare-two-runs). It withholds "no damage" when
the model is not shown to do better than naming one letter, because a loss might then not show.

**88 questions see only large losses.** With 4 gained and 4 lost, the 95% interval is 7.3 points either
way: enough to rule out a loss of 10 points, not one of 5. With 24 questions and no change at
all it is 13.8 points, so the small panel can never clear a margin of 10.

Keep the last 64 questions of the large panel unseen while you choose settings with the small one.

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
