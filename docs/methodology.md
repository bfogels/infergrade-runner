# Methodology: how to read a result

Runner measures setups on your machine so that you can choose one. Its results are not a leaderboard and not a general measure
of a model.

## What a setup is

A setup is a model file **and how it is served**: the exact file with its quantization, the engine build, context, sampler,
thinking, reply limit, number of requests at once and the hardware. A score belongs to a setup. Change one part and it is
another setup, which can score differently.

Speed belongs to the machine. How good the answers are mostly belongs to the file and its settings, but asking several
questions at once or on another card can change single replies.

## Scores and intervals

A score from 50 or 200 questions is an estimate. Runner shows a 95% interval with it. The interval covers the choice of
questions and the chance in one draw of each answer. It does not cover what a whole run shares, such as another build or a
busy machine. Only a repeat of the whole run shows that.

- Two overlapping intervals do not show that two setups are equal, and two scores a few points apart do not show that they
  differ. Compare them [question by question](comparing-setups.md).
- A reply that was cut off at its limit usually counts as wrong. Look at how many there were.
- Questions without a grade are named. A few count as not right, and more leave the run without a score.

## The three local scores

The [standard checks](benchmarks.md#standard-checks) make three scores. There is no overall score. The
[capability index](capability-index.md) is separate and has its own rules.

| Score | Made of | Appears when |
|---|---|---|
| Assistant, protocol v3.1 | IFEval 0.45, 24 compositional instructions 0.55 | both finished, at tier `standard` or higher |
| Coding, `local_coding_score_v2` | HumanEval+ 0.55, MBPP+ 0.30, static repair 0.15 | checks with half of the weight finished |
| Reasoning, `local_reasoning_score_v2` | MMLU-Pro 0.80, exact answers 0.20 | the same |

Each also needs two finished checks of different kinds. The weights are in `schemas/capability_catalog.json`, and a changed
weight or question set gets a new version. Compare only scores of the same version.

- The value runs from 0 to 1, shown as 0 to 100 benchmark points. It says how much of this set was solved. **1.0 means that
  the set is used up, not that the model is perfect.**
- If something is missing, `capability_score` is null. The finished checks, their share of the weight and what is missing
  are still shown. Missing checks never lower a score.
- Speed, memory, size, cost and closeness to the original model are never mixed into a score.
- **All three are provisional.** They have not been calibrated on enough models. The catalog's `calibration_policy` says what
  that takes: among others 20 results from 5 model families, repeats by independent groups, and at most a fifth at the top.
  Known weak spots: the exact answers and static repair have three questions each, and most models that finish them reach
  the top. A check that many models complete loses its weight, as chat memory did.

Fidelity checks such as perplexity show how close a quantized file is to its original. They compare only files of the same
model, tokenizer, text and protocol, and never rank models.

## How strong the evidence is

A result has three labels, and they say different things. A high score changes none of them.

| Label | Values |
|---|---|
| Lane: what the check is for | `smoke` it runs · `decision` helps to choose on this machine · `reference` more questions and stronger controls · `gold` reviewed data, scoring and origin |
| Confidence: how much was measured | `single_smoke`, `thin_local_sample`, `repeated_local_sample`, `sampled_reference`, `stronger_local_sample`, `gold` |
| Maturity: how good the check is | `planned` to `gold_runnable`, listed in the [catalog](reference/benchmark-catalog.md) |

Repeating a small check makes it `repeated_local_sample`, not a reference.

| State | Means |
|---|---|
| `scored` | A score under the check's own rule |
| `partial` | Only a part was scored |
| `failed` | It was tried, and running, answering or scoring went wrong |
| `skipped`, `not_yet_benchmarked` | It was not asked |
| `not_comparable` | It cannot be compared under this protocol |

Never read `failed`, `skipped` or `not_comparable` as zero.

`coverage_expansion_priorities` in the catalog lists what should be measured next. It is a plan. It shows neither that a check
ran nor that a machine is supported.

## Time to the first token

For deployment profiles, Runner measures from sending the request to the first piece of answer that is not empty. White space
counts. A role, a token counter or thinking alone does not. The median and the 95th percentile appear only if every measured
request has a time, and warm-up requests do not count. Older records can hold estimates that are not marked as such.

Output speed is what the engine reports. Runner does not work it out from the time of a whole task, and it does not invent
token counts that an engine leaves out.

## What you can say

**Yes:** this setup finished this fixed set of tasks; it had this speed on this hardware; this quantized file was this close
to the original under this measure.

**No:** the best model; a place on a public leaderboard; general intelligence, safety or fitness for production; a ranking of
model families from perplexity.
