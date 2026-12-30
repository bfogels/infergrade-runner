# Comparing setups

A setup is a model file and how it is served. Two scores side by side rarely settle which setup is better: each has an
interval of several points, and the difference is often smaller. So ask both the same questions and pair each question with
itself. What both got right or wrong cancels out, and only the changed answers count.

All of this is experimental.

## Which command

| Question | Command |
|---|---|
| What does each quantization of this model lose? | [`setup_effects.py`](#a-ladder-of-quantizations) |
| Do these two finished runs differ? | [`public-benchmark compare`](#two-finished-runs) |
| Does asking several at once change the answers? | [`public-benchmark check-load`](../runtime/public_harness/longbench_v2/README.md) |
| How much does the score depend on the reply limit? | [`reply_budget.py`](#the-reply-limit) |
| Which of several setups holds up, with one promise for the list? | [`planned_comparison.py`](#several-setups-one-promise) |
| Which model is more capable? | [`capability-index compare`](capability-index.md#compare-models) |

The scripts are in `scripts/` of a checkout.

## A ladder of quantizations

```bash
python3 scripts/setup_effects.py run --reference Model-Q8_0.gguf \
  --variant Model-Q4_K_M.gguf --variant Model-Q2_K.gguf --output effects/model
```

It asks each file the same 420 questions from MMLU-Pro, BFCL single-turn and IFBench, with thinking off and greedy
sampling, so that the file is all that differs. The report is `effects-report.txt`, `.html` and `.json`. The same command
continues a stopped run. `--kv-cache q8_0` adds the reference file with a smaller
[KV cache](speed-and-capacity.md#kv-cache-precision).

| The report says | Meaning |
|---|---|
| loses X points (a to b) | The whole 95% interval is below zero |
| no loss shown | Any loss is smaller than the 3 points tolerated |
| not enough questions to tell | Neither. The report says how many it would take |
| depends on the reply limit | Counting the cut-off replies as lost or as won gives another answer |
| no result | The number itself is in doubt, mostly because more than 10% of the replies were cut off |

**Include a very low-bit file** such as Q2. If even that shows no loss, the questions are too blunt.

## Two finished runs

```bash
infergrade public-benchmark compare --comparator runs/q8 --candidate runs/q4 --margin 0.03 --repeat runs/q4-again
```

**Choose the margin before the runs.** It is the loss that you would accept. The two runs may differ in the model file or in
the KV cache types and in nothing else; other pairs are refused with the reason.

| `verdict` or `outcome` | The interval of the difference |
|---|---|
| `no_damage_beyond_margin` | Lies entirely above −margin. A gain of any size stays open |
| `damage_beyond_margin` | Lies entirely below −margin |
| `equivalent_within_margin` | Lies entirely between −margin and +margin |
| `loss_detected`, `improvement_detected` | Lies entirely on one side of zero |
| `unresolved` | None of these. **It means too few questions, not "no difference"** |
| `withheld` | The number is in doubt. The output says why |

`--repeat` takes a second run of one side and shows how many answers change when nothing was changed. A real loss still shows
beside it, because noise goes both ways.

**Several seeds.** A run with a sampler draws its answers. Give every setup the same seeds:
`--comparator runs/a-seed1 runs/a-seed2 --candidate runs/b-seed1 runs/b-seed2`. Questions needed for an 80% chance of
"equivalent within the margin":

| Margin | Changed by another draw | 1 seed | 2 seeds | 3 seeds | 5 seeds |
|---|---|---|---|---|---|
| 3 points | 10% | 1,168 | 690 | 460 | 276 |
| 3 points | 20% | 2,335 | 1,380 | 920 | 552 |
| 3 points | 30% | 3,503 | 2,069 | 1,380 | 828 |
| 5 points | 10% | 421 | 249 | 200 | 200 |
| 5 points | 20% | 841 | 497 | 331 | 200 |
| 5 points | 30% | 1,261 | 745 | 497 | 298 |

More seeds do not rescue a panel with too few questions.

## Several setups, one promise

With many comparisons some look different by luck. A plan made before the runs keeps the chance of **any** wrong answer in
the list at 5%:

```bash
python3 scripts/planned_comparison.py plan --panel mmlu-pro-compare-350-v1 --metric correct --comparator q8=q8.json \
  --candidate q4=q4.json --candidate q3=q3.json --margin 0.05 --expected-spread 0.1 --output plan.json
python3 scripts/planned_comparison.py decide --plan plan.json --recorded-sha256 DIGEST --comparator runs/q8 \
  --candidate q4=runs/q4 --candidate q3=runs/q3 --output answer.json
```

Record the printed digest where others can see when you did it. A setup without a finished run still counts: write `q3=`.

## The reply limit

A thinking model writes thousands of tokens before it answers. A reply that reaches its limit first has no answer, so a score
is partly a measure of the limit. The capability index asks with [one limit](capability-index.md#how-a-model-is-asked), the same
on every machine. To compare whole runs at several limits:

```bash
python3 scripts/reply_budget.py run --model spark-x2.6-4b --panels gpqa-diamond-50-v1 --limits 8192,16384,32768
```

It says nothing about more room than the largest limit. The share right among the replies that ended is no estimate of it:
the ones that ran out are not a random part of the questions.

## How many questions

The output's `items_to_clear` and `items_for_equivalence` aim at an 80% chance. These are the exact chances if nothing
really changed:

| Margin | Changed items | `items_to_clear` | No damage | Equivalent | `items_for_equivalence` | Equivalent |
|---|---|---|---|---|---|---|
| 3 points | 3% | 262 | 67% | 34% | 351 | 63% |
| 3 points | 5% | 437 | 75% | 50% | 584 | 73% |
| 3 points | 10% | 873 | 79% | 57% | 1,168 | 79% |
| 3 points | 20% | 1,745 | 80% | 60% | 2,335 | 80% |
| 5 points | 5% | 157 | 67% | 34% | 211 | 62% |
| 5 points | 10% | 314 | 76% | 53% | 421 | 76% |
| 5 points | 20% | 628 | 80% | 59% | 841 | 79% |

Clearing a 3-point margin takes at least 125 questions even when no answer changes.

## How often an answer is wrong

For pass or fail the interval is Tango's score interval for paired proportions. For whole conversations, problems with steps and partial scores, whole groups are resampled. Each statement should be wrong at most 2.5% of the time. The worst cases found, by exact enumeration for questions drawn at random from one pool (10 to 1,000 questions, margins of 3 and 5 points):

| Statement | What is true | Worst | Where |
|---|---|---|---|
| `no_damage_beyond_margin` | The loss equals the margin | 3.05% | 20 items, 5 points, 40% changed |
| `damage_beyond_margin` | The loss equals the margin | 5.28% | 134 items, 3 points, 3.85% changed |
| `equivalent_within_margin` | The difference equals the margin | 2.55% | 284 items, 5 points, 5% changed |
| `loss_detected` | No difference. The same for a gain | 2.68% | 48 items, 5 points, 50% changed |

### A fixed set of questions

A panel that holds every question of its kind is no random draw, and its questions can have very different chances to change. Then errors can be larger. The worst found where some questions always change and the rest never do:

| Statement | Fixed set, worst found | Where |
|---|---|---|
| `no_damage_beyond_margin` | 6.01% | 13 items, 5 points, 3 change |
| `damage_beyond_margin` | 10.15% | 134 items, 3 points, 8 change |
| `equivalent_within_margin` | 2.60% | 510 items, 5 points, 96 change |
| `loss_detected` | 6.25% | 1000 items, 5 points, 4 change |

The output's `method_check` gives the error rates for its own number of questions. It does not cover fixed sets. `python3 scripts/study_paired_difference.py exact` and `fixed` make these figures again.

## Before you believe a result

- **The reference is not the truth.** Q8 is itself a quantization, and a variant can score higher.
- **It holds for this model, these questions and this mode.** With thinking on, a loss can be larger or smaller.
- **Do not add questions until the answer looks right,** and do not choose a setup and judge it on the same questions. Both
  make wrong answers much more common.
- **Several tries of one question are one question.**
- **The interval does not cover what a whole run shares,** such as another build or a busy machine. Only repeating the run
  shows that.
