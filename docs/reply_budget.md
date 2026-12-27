# How much of a score depends on the reply limit? (experimental)

A thinking model writes thousands of tokens before it answers. A reply that reaches its limit first has no
answer and counts as wrong, so for such a model a score is partly a measure of the limit, and people who
run local models choose that limit themselves. `scripts/reply_budget.py` answers one question: how much of
this model's score on a benchmark depends on how many tokens a reply may take?

It asks the same questions under several reply limits, a ladder, and sets the rungs side by side:

```
GPQA Diamond  (gpqa-diamond-50-v1, 50 questions; the index asks it with 8,192 tokens first and up to 65,536 and counts it)
  RESULT   More room helped: 62% at 16K, 74% at 32K; 5 of 50 still ran out.
           At 16,384 tokens 16 of 50 replies ran out and the score was 62.0%. At 32,768 tokens 5 ran out, and the
           score rose to 74.0% (difference +12.0 points, 95% interval +4.0 to +23.8 on the same 50 questions).
           More budget than 32,768 tokens was not measured.
```

The first sentence is the whole ladder (`headline` in the JSON, and the first line of the page). It says "More
room helped" only when the smallest limit against the largest, on the same questions, is told apart from no
change by every test below (`smallest_to_largest`); otherwise "No clear effect of more room".

Those figures are from a stand-in, not from a model.

## What it is not

- **Not a recommendation.** It says what each limit scored and cost. Which limit is right depends on what
  the tokens and the waiting are worth to you.
- **Not a capability score.** The [capability index](capability_index_run.md) asks each benchmark with one
  limit. This shows what that choice does to one model.
- **Not general.** A result holds for this model file, this sampler, this seed and these questions.
- **Not above the highest rung.** What more budget than that gains was not measured, and is never guessed.

## Run a ladder

```bash
python3 scripts/reply_budget.py plan --model spark-x2.6-4b --panels gpqa-diamond-50-v1   # what would be asked; starts nothing
python3 scripts/reply_budget.py run  --model spark-x2.6-4b --panels gpqa-diamond-50-v1 --limits 8192,16384,32768
```

`--model` is what the [index run](capability_index_run.md) takes: a listed model, a GGUF file with
`--sampler` and `--sampler-source`, or a model JSON file. `--panels` names one panel for each benchmark.
Without `--limits` the ladder is the index's own. Where the index asks a benchmark with
[escalating limits](capability_index_run.md#reply-limits), as the index does since `capability-index-v1.0-candidate.6` for every
benchmark in the table below, those are the lane's own limits for it: 8,192, 16,384, 32,768 and 65,536 (up to
32,768 for OpenAI MRCR and BBEH mini), each asked here as a run of its own with that one fixed limit. Where the
index has one fixed limit, the ladder is that limit, half of it and double it.

**This script or an escalated index run?** Since the lane escalates, one index run already shows the score at every
limit: its report's line "What each reply limit gave" and `escalation.rungs` are the ladder from one run, and it
asks again only the replies that ran out. Use that to see how much a score depends on the limit. Use this script
when two limits are to be compared on the same questions with an interval, or when it matters whether a reply that
had ended is the same reply under a larger limit: its rungs are whole runs of every question, which an escalated
run does not have. This script does not read an escalated run's folder, and the lane's `public-benchmark compare`,
on which its pairing rests, refuses one.

Each rung is a run of its own through the [public benchmark lane](public_harness_lane.md), with exactly the
request that the index run would send for that limit: thinking on, the makers' sampler (`reference_v1`),
the same seed on every rung, and the context that the index sizes for the limit. The report is written to
`budget-report.txt`, `.json` and `.html` in the ladder's folder after every rung.

- **One question at a time**, unless `--slots` says otherwise. Then a larger limit continues the same
  replies, and a difference between two rungs is what the limit did. With several at once a ladder is
  faster, but each rung is another draw of the replies (see below), and the luck of the draw is in every
  difference.
- **Stop and continue.** Ctrl-C stops it, and the same command continues. A finished rung is not asked
  again. A later call with another `--limits` or another panel adds rungs to the same folder. A folder
  takes no other model, seed, number at once, cards, `--hours` or server.
- `plan` prints every rung with its context, a guess of its tokens and the most it can write. The guess is
  the index's figure for a small model and is the same for every rung, so read the upper figure too.

It uses the pinned llama-server and the harnesses of the index run, and needs the GPU to itself.

## Report from runs you already have

```bash
python3 scripts/reply_budget.py report --output budget-runs/spark-x2.6-4b-q4_k_m        # a ladder's folder, again
python3 scripts/reply_budget.py report --runs index-runs/a/runs/gpqa_diamond runs/gpqa-32k --output budget
```

`--runs` takes finished and regraded runs of the lane, such as the component folders of index runs: one
model, sorted into panels and limits by what each run says it asked. No model is asked.

## Read a result

For each rung:

| Column | Means |
|---|---|
| score, 95% interval | The harness's score at that limit, as the index run reads it. A reply that ran out counts as the harness graded it, nearly always wrong |
| ran out | Replies that reached the limit. The line under the table says how many of them were still thinking, with no answer text at all |
| reached, right of those | Replies that ended on their own, and how many of those were right. **A diagnostic, biased by which questions got answered**: the replies that ran out are not a random part of the questions, so this is not what a larger limit would score |
| med. tok, p90 tok, tok/quest. | The median and the 90th percentile of a reply's length, and all tokens written divided by the questions. Thinking is included |
| time/quest. | The run's time divided by the questions, on this machine |
| thinking chars | The median length of a reply's thinking text. A run records its characters, not its tokens |

Between two neighbouring rungs, on the same questions: the difference with its interval, the questions that
changed, and where the change came from. Of the replies that had run out, how many ended under the larger
limit and how many became right. Of the replies that had ended, how many are the same reply under the larger
limit: same text, same length, same thinking. A changed grade among those is not the limit's doing.

A difference is "not told apart from no change" when its interval includes zero, when the exact check does not
confirm what the interval says, or, for right-or-wrong grades, when the exact sign test on the questions whose
grade changed does not either (`sign_test` in the JSON: two-sided, at the same 5%). The sentence says no more
than the strictest of the three supports, in a few words: "Not told apart from no change: 4 up and 0 down is
p = 0.125 by the sign test. The interval and the exact check (p = 0.024) alone would call it a rise." The sign test is the strictest with few changes: 4 questions up and
none down is p = 0.125 there, where the interval excludes zero and the exact check gives p = 0.024 against the
0.025 it needs. Five up and none down is still p = 0.0625; six are needed. The pair's `change` keeps what the
interval and the exact check say, so nothing that a program reads has moved.

The page shows the one-sentence result and the charts, and keeps the rest closed until you open it: each
step under its own label as short list items, the table of every limit, what to read before using a derived
point, the setup and "How to read this". The dashed line across the score chart is labelled with what scores
it ("guessing"). The questions whose grade changed are listed by their ids in the text report and the JSON,
and not on the page.

## Measured and derived

A **measured** point is a run with that limit. A **derived** point costs nothing: it is worked out from one
run's token counts, as the index report's table "would a smaller reply limit have changed the score" does.
A reply counts at a smaller limit only if it ended within that many tokens. So the lowest rung also shows
the curve beneath it. Every figure says which of the two it is, and the page draws measured points filled
and derived ones hollow.

Is a derived point what a run at that limit would score? Only if a smaller limit gives the same replies
cut short. The lane sends the same seed and sampler with every question, and the reply limit is not part of
what is drawn, so on one machine and server build it should. llama-server does not log the seed, so no run
can prove it. Every report therefore checks it on its own rungs: each reply that had ended under the
smaller limit must be the same reply under the larger one, and the score derived for the smaller limit from
the larger run is set against the score measured there, question by question.

What runs on disk showed when this was built. None was asked through this command; the third row is its
`report --runs` on two of them:

| Runs | Finding |
|---|---|
| LFM3-1.7B on an Apple GPU, one at a time, temperature 0.1: the same limit twice | 122 of 122 replies the same on IFBench, MMLU-Pro, MRCR and BFCL single-turn |
| The same model on SciCode, 8,192 against 16,384 tokens a step, one at a time | All 10 steps that ended under 8,192 were the same reply at 16,384. The 5 that were cut off went on, three of them to an end |
| The same model on MMLU-Pro, 1,024 with two at once against 8,192 one at a time | Of the 6 replies that had ended at 1,024, 4 are the same reply at 8,192. Derived for 1,024: 3 of 28 right. Measured: 4 of 28 |
| Spark-X2.6-4B on IFBench on rented cards, four at once | The 16,384 run derives 8 of 30 right and 20 replies not ended at 8,192. A separate run at 8,192 scored 8 of 30 with 20 cut off. Only the totals could be compared |

So one at a time, a smaller limit gave the same replies cut short. With several at once it did not always,
as the lane's guide says. Not shown yet: a model at temperature 1.0 on NVIDIA cards, where a tiny numeric
difference can change a long reply. The first ladder there will say.

A derived point cannot see a cut-off reply that the harness grades right all the same, so it can be too low,
and it says nothing above its run's own limit.

## Which benchmarks

A ladder needs one reply for each question, because a limit bounds a reply.

| Benchmark | Ladder |
|---|---|
| GPQA Diamond, IFBench, MMLU-Pro, BBEH mini, BFCL single-turn | Yes |
| LiveCodeBench | Yes, with its programs tested in a sandbox, as in the index run |
| MRCR | Yes. Its answers are short, so a limit only matters while the model thinks. Its score runs from 0 to 1, so a difference is resampled by question and has an interval only if ten or more scores changed |
| tau2 retail, BFCL multi-turn, AutomationBench, SciCode, Terminal-Bench | No. One item is many replies, the limit bounds each of them, and the lane records lengths for the whole item only |

## What is refused

Two rungs are paired only if nothing but the limit differs, by the rules of `public-benchmark compare`:
the same model file, protocol, sampler, seed, harness, Runner version, server build and chat template. Two
things may differ. The context does by design, because the index sizes it for the limit. The number of
questions at once may, so that a run you already have can be a rung: it changes which replies are drawn,
not what they are drawn from, and the report says from the replies themselves whether two rungs hold the
same ones. A pair that is refused still shows both rungs, with the reason. Runs of two model files, and two runs of one panel with the same
limit, are refused altogether. A rung without a finished and regraded run has no score.

## How the numbers are made

Nothing here is new statistics, and nothing here reads a reply or grades. A rung's score, interval and counts
are the index run's own reading of the lane's report. The interval of a difference is Tango's score interval
for paired answers ([paired difference](paired_difference.md)), and a gain or a loss counts only if the exact
p-value carries it too, as in [setup effects](setup_effects.md). In a sentence it is called a rise or a fall only
if the exact sign test (McNemar's exact test) on the changed questions agrees.

An interval treats the questions as a random draw from questions like them. Where two rungs hold the same
replies it covers the choice of questions alone. Where they are separate draws it also holds the luck of
both. It does not cover what a whole run shares, such as a busy machine.

## Not here yet

- Nobody has run `run` on a real model yet. Its tests replace the lane with a stand-in. `report --runs` has
  read real runs of the lane.
- One seed. More seeds would say how much of a score at one limit is the luck of the draw.
- No estimate of a rung's tokens from the rung below it. `plan` gives a guess and an upper figure.
