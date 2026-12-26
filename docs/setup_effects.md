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
  RESULT   Against the reference: loses 3.3 points (0.9 to 6.1) on MMLU-Pro, BFCL single-turn and IFBench, pooled (420 questions). Whether that is more than the tolerated 3 points is open. The capability index shows BFCL single-turn as a diagnostic and never counts it.
```

The result names what it rests on and how many questions that is. Where only one benchmark could be pooled it
names that one, "loses 16.7 points (9.1 to 25.1) on BFCL single-turn (120 questions)", and the table and the page
show no "all, pooled" row, which would be that benchmark's row a second time. A benchmark that the capability
index shows as a diagnostic and never counts is labelled so, in the result and beside its row (`index_role` in
the JSON): a loss there is no loss of the index.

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
written to `effects-report.txt`, `.json` and `.html` in the output folder. The page is one chart: the reference
is the line in the middle, each benchmark is a group, and each variant is a row in it, so a ladder of
quantizations reads downwards in one place. Over it stands each variant's result with its benchmark and number
of questions. Each variant's table, its notes as short list items and how many questions would settle a loss
of 1, 2 or 5 points are closed until you open them; a note that holds for every variant is said once, under
"Every variant", and how the page is read is one closed list at the end. After `run` the page also says what
each file weighs (`file_bytes` in the JSON), since size is what a smaller quantization buys; `report` from run
folders alone does not know it.

**Who made each file.** A local GGUF file names no repository, and its name is no evidence. Say it with
`--source NAME=owner/repo` for each setup whose Hugging Face repository you know (NAME is the setup's name in
the report, such as `model-q4_k_m`); the folder remembers it. The page then says "quant by <owner>" beside
the reference and beside each variant, and one line, "Files are from different quant providers.", where two
known ones differ: a ladder from several quantizers also measures their choices, not only the bit width. A
file whose source nobody named gets no claim either way. In the JSON it is `source` on the reference and on a
variant: `repository` and `provider`. It is no part of what makes a folder the same setup.

- **Stop and continue.** Ctrl-C stops it, and the same command continues. A finished panel is not
  asked again. You can add a variant later with the same command. A folder takes no other reply
  limit, server or reference.
- **Include a very low-bit file**, such as Q2. If it shows no loss either, the questions are too
  blunt to show one, and "no loss shown" for the others means little.
- `--kv-cache q8_0` is the reference's file with that cache type for K and V. `q8_0/q4_0` names
  them apart. Every setup of such a ladder then names its cache types, the reference `f16`,
  because a run that names them can only be compared with one that does.
- `--reply-limit` is 2,048 tokens for every setup. If more than 10% of a setup's replies are cut
  off and the answer changes with how they are counted, that benchmark gets no result: run the
  ladder again with more room, in a new folder. See [caveats](#what-stands-beside-a-result).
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
one for each panel. You can also name the run folders themselves. Every run must be finished. A
run whose regrade (`rescore`) has not run or could not be done is compared, and the report says
so beside its result. No model is asked.

## Read a result

| Result | Means |
|---|---|
| loses X points (a to b) | The whole 95% interval is below zero. The sentence after it says whether the loss is more than the tolerated 3 points, less, or open |
| no loss shown | The whole interval is above minus 3 points, so any loss is smaller than that. Also if the variant scored higher |
| not enough questions to tell | The interval reaches past minus 3 points and includes zero |
| depends on the reply limit | Counting the cut-off replies as lost, or as won, gives another answer |
| no result | The number itself would be in doubt. Most often: over 10% of a setup's replies were cut off, and counting them as lost or as won gives another answer. The line says what each way gives |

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

## What stands beside a result

A result is withheld only where the number itself is in doubt. Everything else is shown, counted in
the pooled figure, and said beside the result in a line "beside the result, the variant: ...". In
`effects-report.json` each benchmark has `caveats`, a list with the side, a name, the count and a
sentence, and the same lines in words as `beside_the_result`.

| Caveat | Means |
|---|---|
| `replies_cut_off` | Over 10% of that setup's replies were cut off. The lane works the difference out three ways: as graded, with every cut-off reply counted as lost, and with every one counted as won. **If all three say the same, the result stands** and this is a caveat. If not, the benchmark has no result, and the line says what each of the three gives. `cut_off_check` holds the three in points |
| `replies_empty` | Over 10% of its replies were empty |
| `thinking_although_switched_off` | Over 2% of its replies hold thinking, although it was switched off |
| `no_thinking_although_switched_on` | No reply holds thinking, although it was switched on |
| `regrade_missing`, `regrade_of_another_report` | No offline regrade of this report is in the run's folder, so its grades rest on the run's own grading |
| `regrade_could_not_run` | The regrade could not be done: the harness was not prepared, it ran out of time, another Runner version made the run. The reason is given |

**Many cut-off replies still cost most results.** Counting them as lost or as won moves a difference
by up to their share, so the three ways agree only where the loss is larger than that. On a real
ladder with 16% to 37% of the MMLU-Pro replies cut off, none of the three variants kept its
MMLU-Pro result. The fix is more room for the replies.

**A run that asked everything and has no score** is named with its reason, for example that the
grader gave none of its 100 replies a grade. It is not compared, and it is no 0%.

## What is refused

A benchmark is not compared, and the report says why, if the two runs differ in anything but the
setup: other panels, another reply limit, protocol or seed, another harness, Runner version or
server build, another chat template, context or number of GPU layers. So is a run on a server that
Runner did not start, a run whose regrade gave other grades or found that the report contradicts its
saved files, and a run that counts questions without a grade as not right, because every question is
paired with itself. These are the rules of `public-benchmark compare`: this report measures small
differences, and they protect exactly that. A variant is not compared at all if nothing shows that it is the same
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
