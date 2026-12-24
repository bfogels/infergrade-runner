# What does another setup of the same model lose? (experimental)

A setup is a model file and how it is served. `scripts/setup_effects.py` answers one question:
against a reference setup of the same model, what does this one lose on the same questions? The
variant is another quantization, or the same file with a lower-precision
[KV cache](kv_cache_precision.md).

Two scores side by side cannot answer that. Each has an interval of several points, and the effect
is often smaller. So every question is paired with itself: what both setups got right or wrong
cancels out, and only the questions that changed count.

```
m-q4_k_m  (another file, sha256 4a4bc916769115e0...)
  RESULT   Against the reference: loses 3.3 points (0.9 to 6.1) over 420 questions. Whether that is more than the tolerated 3 points is open.
```

## What it is not

- **Not a capability score.** The [capability index](capability_index_run.md) says how capable a
  model file is, run as its makers intend. This says what a setup costs against another one.
- **Not how the model is meant to be run.** Questions are asked with thinking off and greedy
  decoding (`paired_v1`), so that the setup is all that differs. A loss with thinking on can be
  larger or smaller.
- **Not general.** A result holds for this model, these questions and this mode.
- **The reference is not the truth.** Q8 is itself a quantization. A variant can score higher.
- **Not a speed test.** Times are in the runs and are not judged here.

## Run a ladder

```bash
python3 scripts/setup_effects.py run --reference Model-Q8_0.gguf \
  --variant Model-Q4_K_M.gguf --variant Model-Q2_K.gguf --kv-cache q8_0 --output effects/model
```

The reference and every variant are asked the same three panels: 200 MMLU-Pro questions, 120 BFCL
single-turn requests and 100 IFBench questions (`--panels` names others). Then the report is
written to `effects-report.txt`, `.json` and `.html` in the output folder.

- **Stop and continue.** Ctrl-C stops it, and the same command continues. A finished panel is not
  asked again. You can add a variant later with the same command. A folder takes no other reply
  limit, server or reference.
- **Include a very low-bit file**, such as Q2. If it shows no loss either, the questions are too
  blunt to show one, and "no loss shown" for the others means little.
- `--kv-cache q8_0` is the reference's file with that cache type for K and V. `q8_0/q4_0` names
  them apart. Every setup of such a ladder then names its cache types, the reference `f16`,
  because a run that names them can only be compared with one that does.
- `--reply-limit` is 2,048 tokens for every setup. If more than 10% of a setup's replies are cut
  off, that benchmark gets no result: run the ladder again with more room, in a new folder.
- **A variant of another model is refused** before anything is asked: by its label, and by the
  architecture and number of tokens that its file declares.

It uses the pinned llama-server and the harnesses of the [index run](capability_index_run.md), and
needs the GPU to itself.

## Report from runs you already have

```bash
python3 scripts/setup_effects.py report --reference runs/q8 --variant runs/q4 --variant runs/q2 \
  --divergence divergence/q4.json divergence/q2.json --output effects
```

Each folder holds one setup's run folders of the [public benchmark lane](public_harness_lane.md),
one for each panel. You can also name the run folders themselves. Every run must be finished and
regraded (`rescore`). No model is asked.

## Read a result

| Result | Means |
|---|---|
| loses X points (a to b) | The whole 95% interval is below zero. The sentence after it says whether the loss is more than the tolerated 3 points, less, or open |
| no loss shown | The whole interval is above minus 3 points, so any loss is smaller than that. Also if the variant scored higher |
| not enough questions to tell | The interval reaches past minus 3 points and includes zero |
| depends on the reply limit | Counting the cut-off replies as lost, or as won, gives another answer |
| no result | A run is too weak to carry one, most often because over 10% of its replies were cut off |

- **The table** shows each benchmark and the pool: how many questions both setups got right, both
  wrong, only the reference and only the variant. Equal totals can hide changed answers.
- **Pooled** means question by question. Every question counts once, so a benchmark with more
  questions weighs more. That is not the index's weighting by category.
- **More questions** says how many paired questions it would take to tell a loss of 1, 2 or 5
  points from none, at the share of answers that differed here. Two figures: for questions drawn
  at random from a large pool, and for a fixed set, which takes about twice as many.
- **Token level** stands beside a variant if you give records of
  [quant divergence](quant_divergence.md): how often the file ranks the same next token first as
  the reference. It needs no benchmark and takes a minute. It says how far the file moved, not how
  good its answers are.
- **Tolerated** is 3 points, from the [draft index rules](index_components.md)
  (`margins.same_checkpoint`). `--margin 0.05` sets another. Choose it before the runs.

## What is refused

A benchmark is not compared, and the report says why, if the two runs differ in anything but the
setup: other panels, another reply limit, protocol or seed, another harness, Runner version or
server build, another chat template, context or number of GPU layers. These are the rules of
`public-benchmark compare`. A variant is not compared at all if nothing shows that it is the same
model: both labels must name a quantization that Runner knows, such as `q8_0` or `fp16`, and be
equal without it. `f16` is not known yet, so name such a file `-fp16`.

A smaller context cannot be a variant yet: the comparison refuses two runs with different contexts.

## How the numbers are made

Nothing here is new statistics. The interval is Tango's score interval for paired answers
([paired difference](paired_difference.md)), as in `public-benchmark compare`. A loss, a gain or a
statement about the tolerated loss counts only if the exact p-value of
[planned comparison](planned_comparison.md) carries it too. That check can only take a statement
back, and the report says when it does. The report also says where the other paired tools of this
repository would answer differently, and where the draft index rules ask for more than was done:
a second run above 5% cut-off replies, a low-bit control beside "no loss", and an error rate split
over all variants.

An interval covers the choice of questions. It does not cover what a whole run shares, such as a
busy machine.

## Not here yet

- No promise for a whole ladder at once. For that, plan the comparison before the runs:
  [planned comparison](planned_comparison.md), one panel at a time.
- The token-level measure is not run by `run`. Use `python -m infergrade.quant_divergence`.
- Nobody has run `run` on a real model yet. Its tests replace the lane with a stand-in.
