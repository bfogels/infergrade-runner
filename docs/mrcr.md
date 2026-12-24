# MRCR as a long-context component (experimental)

Can a model find one particular earlier answer in a long conversation, tell it apart from
near copies and repeat it? OpenAI's MRCR asks exactly that. Runner sends its conversations
through a pinned EvalScope, unchanged, and reads the grades back.

**State:** every length bin up to 128K tokens is pinned, runs, regrades offline and has a
component plan and result. No model has been asked yet: all runs so far used a stand-in
server. Which bins count, and how, is [open](#open-decisions). Nothing here queues,
publishes or admits a result.

## What is upstream, and what is ours

### Established

| | OpenAI MRCR | Source |
|---|---|---|
| Task | A chat with 2, 4 or 8 identical requests ("write a poem about tapirs"). The last message asks for the i-th answer, with a random 10-character code in front | [Dataset card](https://huggingface.co/datasets/openai/mrcr) |
| Score | `difflib` similarity between reply and answer, 0 to 1. 0 if the code is missing | Same, `grade` |
| Prompt | The messages as stored. No system prompt added, no sampler named | Same |
| Lengths | Eight bins, 100 items each per needle count, by tokens of question and answer (`o200k_base`): 4,096 to 8,192, then doubling up to 1,048,576 | Same |
| Reported as | Mean score per bin, 8 needles, highest reasoning effort | [GPT-5.2](https://openai.com/index/introducing-gpt-5-2/) |
| Correction | On 5 December 2025 OpenAI fixed about 10% of items with too many needles and about 5% with a wrong answer. Older scores are not comparable | Dataset card |
| Licence | MIT | Dataset card |

**Two benchmarks share the name.** Google DeepMind's
[MRCR v2](https://github.com/google-deepmind/eval_hub/tree/main/eval_hub/mrcr_v2)
([paper](https://arxiv.org/abs/2409.12640v2)) has other conversations, one long text prompt
and a slightly different scorer. OpenAI also calls its corrected dataset "MRCRv2". Scores from one
must not be set beside scores from the other. This page is about OpenAI's dataset only.

**Maintained implementations.** [EvalScope](https://github.com/modelscope/evalscope) 1.16.0, which
Runner already pins, reads the messages as they are and uses OpenAI's scoring rule. openbench
and NeMo Skills have versions too. We found none in inspect-evals, lm-evaluation-harness, lighteval or simple-evals.

### Pins

| | Pin |
|---|---|
| Dataset | `openai/mrcr@f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d`, six files, each with SHA-256 and size in its panels |
| Harness | EvalScope 1.16.0 with Runner's existing lock. No new dependency |
| OpenAI's `grade` | From the dataset card, SHA-256 `88c53574…`, for the second grading below |

### Where a Runner score differs from OpenAI's

| Difference | Effect |
|---|---|
| EvalScope ignores blank space before the reply | OpenAI's function gives such a reply 0. **This can matter**, so count it with the second grading |
| EvalScope drops blank space at the end of the published answer, which 463 of 2,400 answers have | An exact copy scores at least 0.990 instead of 1. Over all items the mean moves by 0.0002 |
| Replies have a limit | A reply that is cut off still earns part of the score. `cut_off` counts them |
| The three 8K-to-16K panels leave out 1, 3 and 2 items | Those sit in another file of about 200 MB. The panel's rule says so |
| The first panel, `mrcr-2needle-12-v1` | 12 items, 2 needles, one bin. Fine for a smoke test, too small and too easy to guess for more |

## The panels

`mrcr-{2,4,8}needle-{8k,16k,32k,64k,128k}-v1`: 15 panels, one per needle count and bin, 94 to
106 items each. A name gives the upper end of the bin. The order within a panel comes from a hash of the
item ids, so any first part of it is a fixed random draw. `mrcr-8needle-32k-24-v1` is the first 24 of
its bin, for a quick look.

```bash
infergrade public-benchmark prepare --harness evalscope --panel mrcr-8needle-32k-v1
infergrade public-benchmark run --request-file request.json --output runs/mrcr
infergrade public-benchmark rescore --output runs/mrcr
infergrade public-benchmark component --panel mrcr-8needle-32k-v1 --output runs/mrcr
```

`prepare --panel` fetches only that panel's file, 191 to 272 MB. The component command reads
complete, regraded `reference_v1` runs on a server that Runner started, like the other components. It returns
`mean_score`, `cut_off`, `context_tokens` and `reply_limit`, and never a count of right answers.
`paired_v1` runs work in the lane and in `compare`, but give no component result.

**When there is no score:**

| Case | What happens |
|---|---|
| The context is smaller than the longest conversation plus a whole reply | Refused before anything is loaded |
| It fits by `o200k_base` but not by the model's own tokenizer | Refused before the first question. llama-server counts the ten longest conversations |
| The server shows far fewer tokens read than the conversation has (under 75%) | The run ends without a score |
| The context was full before a reply reached its own limit | The run ends without a score |
| Stopped halfway | `incomplete`, and `--resume` asks only what is missing |
| The data was never fetched, or a file changed | Refused, with the `prepare` command to use |

"Does not fit" is never a score of 0. If a server cannot count tokens itself, only the first check and the two during the run apply.

### Second grading by OpenAI's own function

```bash
python3 scripts/mrcr_upstream.py panels --data DATA                    # rebuild all panels and compare
python3 scripts/mrcr_upstream.py regrade --card README.md --output runs/mrcr
```

`regrade` takes `grade` out of the pinned dataset card and names every item on which it disagrees.
Differences from blank space are listed apart. Anything else exits 1.

## Recommended design

**These are recommendations.** The owner decides, and nothing in the code assumes them.

### Use 8 needles

A model that finds *a* matching answer but not the right one still scores, because the answers
are alike and it can copy the code. This is what a random choice among the matches earns,
measured on the real items:

| Needles | Random match, 4K to 8K | Random match, 16K to 32K |
|---|---|---|
| 2 | 0.54 | 0.54 |
| 4 | 0.32 | 0.32 |
| 8 | **0.19** | **0.19** |

With 2 needles a score of 0.5 says almost nothing. The only real run so far shows it: a 4B
model scored 0.53 on the 12-item panel by getting all five "second" requests right and one
of seven "first" requests. It mostly repeated the latest match. OpenAI reports 8 needles too.

The draft index rules say `chance: 0.0` for MRCR. That holds for a model that ignores the task.
For telling models apart, 0.19 is the honest floor with 8 needles.

### Two sizes

| | Quick look | Comprehensive |
|---|---|---|
| Panel | `mrcr-8needle-32k-24-v1` | Whole 8-needle bins, one after the other: 16K, 32K, 64K, then 128K |
| Items | 24 | 94, 98, 100, 100 |
| Answers | Does it work at all, at what cost? | How does the score fall with length? |
| 95% range of one score, at worst | ± 0.19 | ± 0.09 per bin |
| Reported as | A screen, never compared | One mean per bin, as OpenAI does |

**For the one number that an index needs:** the 16K and 32K bins with 8 needles together, 192 items
(± 0.06). Every candidate model below holds them in 40,960 tokens with thinking off. Show 64K and
128K beside it, not inside it.

| Alternative for the index | For | Against |
|---|---|---|
| 16K and 32K, 8 needles, 192 items | Low floor, fits everywhere | Two bins, while the draft recommends one |
| 32K only, 8 needles, 98 items | One bin, as recommended | Below the draft's 125 items. No single upstream bin has more than 106 |
| 32K only, 2, 4 and 8 needles, 299 items | One bin and enough items | Mixes three floors (0.54, 0.32, 0.19) into one number |
| 32K and 64K, 8 needles, 198 items | Tests longer context | About twice the time, and 77,824 tokens of context |

A pooled mean over bins is our own summary, not an upstream score. Items in one bin also share
some text: in the 64K-to-128K bins, about 7 in 10 pairs have at least one message in common, though
very little of it (under 1% on average). So real uncertainty may be a little larger than stated.

### Comparing models with different context lengths

1. **Compare only on bins that both models hold,** on the same panel, protocol and reply limit.
2. **A bin that does not fit is "not measured".** It is not 0, and it is not left out of a mean without a word.
3. **Keep two facts apart.** *How much context can this setup hold?* is a matter of memory and the
   model's limit: [context capacity](context_capacity.md) estimates it, and a full load proves it.
   *How well does it use that context?* is the MRCR score at a stated length.
4. **State the bin, not the context setting.** Another tokenizer may need more tokens for the same text. The one model
   measured so far needed 12% more, so "128K" there means up to about 144,000 tokens. A model limited to
   131,072 cannot take the whole 128K bin.
5. Two models on the same 98 items must differ by roughly 0.12 before the difference is likely to show (if they
   disagree on a fifth of the items). With 192 items it is about 0.08.

## Time and memory

**Estimates.** Only the first row's speeds were measured, on one 4B model at 16K to 32K tokens. Longer
conversations are read more slowly, so treat the 64K and 128K figures as lower bounds. Nothing was measured
on the dual RTX 4090 machine. The second row shows what the time would be at speeds we made up.

8 needles, about 400 tokens per reply, thinking off:

| Speed (read / write, tokens per second) | 24 items | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| M1 Pro, measured: 315 / 32 | 39 min | 1.0 h | 1.4 h | 2.6 h | 5.2 h | 9.5 h |
| Example: 1,500 / 60 | 10 min | 20 min | 24 min | 40 min | 72 min | 2.1 h |

With 4,000 tokens of thinking per item, the M1 Pro needs about 3 h more for every 100 items.

**Context to ask for** (longest conversation, plus 13% for the tokenizer, plus the reply):

| Bin | Reply up to 2,048 | Reply up to 16,384 |
|---|---|---|
| 8K | 12,288 | 28,672 |
| 16K | 20,480 | 36,864 |
| 32K | 40,960 | 53,248 |
| 64K | 77,824 | 90,112 |
| 128K | 147,456 | 163,840 |

**Memory for the context alone,** in GiB at 16-bit, calculated from published model configurations. Add the model
file and the runtime:

| Model | 20,480 | 40,960 | 77,824 | 147,456 |
|---|---|---|---|---|
| LFM3-1.7B | 0.2 | 0.5 | 0.9 | 1.7 |
| Ornith-1.5-35B-A3B | 0.4 | 0.8 | 1.5 | 2.8 |
| MiniCPM5-15B-A2.5B | 0.5 | 1.1 | 2.1 | 3.9 |
| Ornith-1.5-9B | 0.6 | 1.2 | 2.4 | 4.5 |
| Spark-X2.6-4B | 0.7 | 1.4 | 2.7 | 5.1 |
| MiniCPM5-2B | 0.8 | 1.6 | 3.1 | Beyond its limit |

**EvalScope itself needs up to 2.4 GB** while it reads the data file (1.7 GB for the 32K and 64K bins),
next to the running model. On a 16 GB Mac that counts. A whole 128K run leaves about 200 MB on disk.

## Open decisions

| Question | Recommendation |
|---|---|
| Which bins and needle counts count for the index? (`mrcr_panel`) | 16K and 32K, 8 needles, 192 items |
| Is a mean over two bins acceptable as one number? | Yes, if both bins are shown beside it |
| Reply limit | 2,048 with thinking off. The longest answer has 867 tokens by `o200k_base`, so 1,024 is tight. With thinking on, try 16,384 and check `cut_off` |
| Thinking on or off for the index? | Components use `reference_v1`, thinking on. It multiplies the writing time, so measure one bin first |
| `chance` in the index rules | 0.19 for 8 needles instead of 0.0 |
| Blank space before the reply | Keep EvalScope's grade as the score and show how many items OpenAI's function would give 0 |
| Seeds and a second run with more room | As for the other components |

## What only a real machine can show

1. One 24-item run with a current model: speed, tokens read against the count beforehand, blank space before replies.
2. The same run twice. Run-to-run noise is unknown.
3. Whether 2,048 and 16,384 tokens are enough for replies.
4. A 64K and a 128K conversation at full length: peak memory and reading speed, on the dual RTX 4090 machine first.
5. Whether models prefer the latest match with 8 needles too.

## Hub

Hub was only read, at `1fe84167`, and not changed.

- **Works today:** the experimental results reader accepts whole MRCR reports from these panels,
  shows the mean and refuses a report whose mean was altered. It marks them `whole_panel: false`, because
  it does not know the panels yet.
- **Refused today, safely:** the component command turns down the MRCR bundle, because it accepts only plans
  whose digest it lists. It computes the same digest as Runner.
- **Needed in Hub:** the digest of each agreed plan, a `mean_score` field beside the integer
  `correct`, and wording that is not specific to BBEH and Inspect: with the digest alone, a 24-item plan would be described as "46 of the
  planned 460 questions".

## Check it yourself

```bash
cd python/runner-core/tests
PYTHONPATH=../src python3 -m unittest test_mrcr        # offline
PYTHONPATH=../src INFERGRADE_TEST_PUBLIC_HARNESS=1 INFERGRADE_MRCR_CARD=README.md \
  python3 -m unittest test_mrcr.RealTests              # real EvalScope, stand-in server, about 45 s
```

The second needs `prepare --panel mrcr-8needle-32k-24-v1` and the dataset card at the pinned revision. Without the
card it skips only OpenAI's own grading.
