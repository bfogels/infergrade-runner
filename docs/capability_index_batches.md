# Batches of the capability index

This is the design of batches, its statistics and a test on finished runs. It began as a prototype beside
`capability-index-v1.0-candidate.5`. **Since `candidate.6` batches are part of the index:** its definition names the
batches of each benchmark, its tiers are numbers of batches, and the owner's decisions at the end of this page are
made. [What is built now](#what-candidate6-built) says what changed against the prototype; the sections after it
are the prototype's design and evidence, kept as they were written, and say "prototype" where they describe it.

**Since `candidate.7` a setup includes every reply limit a benchmark was asked with,** not only the first and the
last, and the tiers ask with different ones: quick with 8,192 and 32,768, standard with 8,192, 32,768 and 65,536.
So a standard run is no longer a run of the quick tier's setup: `--batch next` does not count its batches as held,
and `pool` keeps it apart. Batches of the quick tier pool with each other as before. See
[Reply limits](capability_index_run.md#reply-limits).

**Since `candidate.8` the quick tier does not ask tau2 retail,** so neither does `--batch`, unless it is named:
`--batch 2 --components tau2_retail`.

## What candidate.6 built

- **Tiers are numbers of batches.** `quick` is batch 1, `standard` the first two (GPQA Diamond, MMLU-Pro, OpenAI
  MRCR) or three (IFBench, LiveCodeBench, tau2 retail), `full` all. The definition's `batches` block names, for each
  benchmark, its complete panel, the panel of batch 1, the size and the order.
- **Every batch has its panel.** They were written on a Mac from the benchmarks' pinned data, each with the one
  figure it cannot take from the complete panel's lists, and each is checked by the lane's own rule where it has one:

  | Benchmark | Panels | The figure, and where it is from |
  |---|---|---|
  | GPQA Diamond | `gpqa-diamond-batch-2-v1` to `-4-v1` | none: the complete panel lists a digest of every question |
  | MMLU-Pro | `mmlu-pro-compare-batch-1-v1` to `-4-v1`, and `mmlu-pro-compare-batches-1-2-v1` for the standard tier | what guessing scores on the batch (13.0, 10.4, 12.0 and 11.0%), from the number of choices of each question in the pinned data file |
  | IFBench | `ifbench-batch-2-v1` to `-10-v1`, and `ifbench-batches-1-3-v1` for the standard tier | a digest of the batch's rows in the pinned data file, which the lane checks before a run |
  | LiveCodeBench v6 | `livecodebench-v6-batch-2-v1` to `-6-v1` | the same, taken inside the harness's own environment |
  | OpenAI MRCR | `mrcr-8needle-32k-batch-2-v1` to `-4-v1` | the same |
  | tau2 retail | `tau2-retail-batch-2-v1` to `-10-v1` | how many of the batch's tasks pass when nothing is done: 0, 1, 2, 1, 2, 1, 0, 0, 0, 0 over the ten batches |

  tau2 retail's figure is not counted by playing the tasks, as the three first panels' was. It is read from the
  pinned package's own task file by a rule: a task passes when nothing is done if doing nothing passes the
  harness's database check, which is the complete panel's own stratum, and the task wants nothing said. The rule
  gives the played counts of the three first panels, 0, 3 and 7, and the script refuses to use it if it does not.
  `scripts/capability_index_panels.py --only tau2-retail-batch` and so on write and check the panels where the
  data is prepared, and leave them alone elsewhere. **No harness has asked a model one of the new panels.**
- **Batches are drawn within categories where a panel has blocks.** MMLU-Pro's four batches each hold every one of
  its fourteen subjects by its share, to within one question (`capability_index_batches.within_strata`). The other
  panels are in a hash order and are cut as they stand; GPQA Diamond's batches hold 3 to 6 of its biology
  questions each, which is what chance gives.
- **IFBench keeps its 30 as batch 1,** and the other 270 follow by a hash. Its standard panel is 90 questions.
- **OpenAI MRCR has batches and is shown.** The quick tier does not ask it, so a batch run asks it only when it is
  named (`--batch 2 --components mrcr`).
- **`--batch next` begins again** at batch 1 with the next seed after the last batch, in a folder of its own, and a
  run records which asking it is (`round`).
- **`pool` goes by the scoring version,** a number that the lane keeps by hand for each benchmark
  (`public_harness_scoring.py`, in every run's `identity.runner.scoring_version`), where a run records one. The digest of the lane's code stays in the report for an audit, and decides only for a run from
  before scoring versions. A run that escalated its reply limit is no setup with one that did not.
- **tau2 retail is counted in a pool that holds 36 conversations,** and shown in each run of 12.
- **Every pooled report says in one line that a band narrows and not to nothing,** leads each row with the share
  of replies that reached an answer, and carries each score's interval and number of questions.
- **One format name.** A run that asked a batch writes the run's own format, `candidate_8`, with `batch` in it. The
  pooled report is `infergrade.capability_index_pool.candidate_1`.
- **The desktop app's bundle list** names the batch panels.

**Still not built:** a ledger of batches in a Hub (a job of the worker can ask batch N of the quick tier, and whoever queues it names N); a pooled comparison of two
models over several folders each (`compare` takes one folder for each model); a correction of the interval for
covering most of a benchmark; batches for the extension's tasks, BBEH mini and SciCode. AutomationBench cannot be batched
without a change to how its harness is asked. **Not verified:** no model has been asked a batch after the first.

**The owner's decisions,** to the questions at the end: the tiers are numbers of batches (7); pooling goes by a
hand-kept scoring version (2); IFBench keeps its 30 as batch 1 (4); a repeat of a batch is allowed and is the
measure of run-to-run variation (6); MRCR has batches, is shown, and is not asked in a quick-sized batch run unless
named (3); AutomationBench stays on request (5). Whether a Hub may show an index pooled across other people's
machines (1) is open.

## The prototype, as it was written

**The idea.** The shorter tiers ask part of each benchmark. Today a second short run of the same model asks the
same questions again. With batches, the next short run asks the next part: batch 1 is the quick tier's panel,
batch 2 the questions after it, and so on. Runs of one setup that asked different batches are reported together,
each question counted once, so the interval narrows as batches are added: on one machine over several evenings,
or on several people's machines through a Hub.

```bash
python3 scripts/capability_index.py run  --model spark-x2.6-4b --batch next      # the lowest batch this setup still lacks here
python3 scripts/capability_index.py run  --model spark-x2.6-4b --batch 2         # that batch
python3 scripts/capability_index.py pool index-runs/spark-x2.6-4b-q4_k_m-quick index-runs/spark-x2.6-4b-q4_k_m-quick-batch-2
```

### Verdict

**Batching is the right direction, for two reasons that the real runs support and one that they do not.**

- **Supported: a batch is as good a sample as a random one.** On four setups of MMLU-Pro (200 questions each, cut
  into four batches of 50) the batches scatter around the whole panel's score as chance predicts, and the pooled
  score after 1, 2 and 3 batches lies inside the range that random samples of the same size give. Nothing is lost
  against random sampling.
- **Supported: runs stay comparable.** Two setups that asked the same batch are compared question by question.
  On the real runs that interval is 61% to 90% as wide as the interval of two setups that asked different
  questions, which is worth 1.2 to 2.7 times as many questions. Because batches are asked in order, any two models
  share the smaller of their two numbers of batches, whole. Random samples share only by accident.
- **Not supported: that the interval can narrow to nothing.** A third to a half of a score's variance is the
  model's own run-to-run variation, measured here on the same questions asked twice. New questions do not remove
  it. With a whole benchmark covered the true interval is still about 60% to 70% as wide as with a random sample
  of that size. The prototype therefore applies no correction for covering most of a benchmark.

**What speaks against it, or limits it.**

- **A batch must be drawn the way the panel was.** BFCL single-turn's panel is in blocks by category. Cut in
  that order, one setup's batches scored 70%, 13%, 40% and 27% against 37.5% for the whole. Three questions from
  each category in each batch gave 43%, 40%, 30% and 37%. Hash-ordered panels (GPQA Diamond, LiveCodeBench, tau2
  retail, MRCR, MMLU-Pro) can be cut in order. Panels in blocks or strata (BBEH mini, BFCL, AutomationBench)
  need a batch rule of their own.
- **Scores cannot tell that a setup changed.** A batch of 50 has to lie about 24 points from the rest before the
  check here says so. The reply-limit change that moved one model from 62% to 72% would pass unseen. Only the
  mechanical check of the recorded setup protects a pool, so the setup has to record everything that matters.
- **tau2 retail sets the pace.** With 12 conversations a batch, its interval at 50% is still ±13.6 points after
  four batches, when GPQA Diamond is complete. The index's own interval goes from ±9.2 (one batch) to ±6.8, ±5.6
  and ±4.9 (four), and to ±3.7 only after ten.
- **Three of the four counted quick benchmarks cannot be batched from this machine yet**, and AutomationBench
  not at all without a change to how its harness is asked. See [what a batch is](#what-a-batch-is-for-each-benchmark) (they can since `candidate.6`, see above).

**What I would change in the idea as first stated.**

1. Batches are asked in order for each setup, never handed out at random, so that runs stay nested.
2. A second run of an already asked batch is not waste. It is the only measurement of run-to-run variation, and
   the only real test that "the same setup" on another machine gives the same distribution of answers. A Hub
   should ask for one now and then on purpose.
3. After the last batch the benchmark wraps to batch 1 with another seed. From then on the pool holds repeats
   and can narrow further, with an interval from the spread of the questions.
4. The tiers become numbers of batches in the next definition: `standard` is the first two or three batches in
   one sitting, `full` all of them. Then three quick evenings are, question for question, a standard run.

### What a batch is, for each benchmark

A benchmark's questions are put in one fixed order, and a batch is a stretch of it. The size of a batch is the
quick tier's panel. What is left after the last whole batch is a batch of its own from half a batch on, and
otherwise belongs to the last batch (`capability_index_batches.bounds`).

| Benchmark | Order of its panel today | Batches | In the prototype |
|---|---|---|---|
| GPQA Diamond, 198 | One hash order; 50 and 100 are its start | 50, 50, 50, 48. Standard is batches 1 and 2 | Panels made: `gpqa-diamond-batch-2-v1` to `-4-v1` |
| LiveCodeBench v6, 168 | One hash order; 30 and 90 are its start | 30 × 5 and 18. Standard is batches 1 to 3 | Planned. The panel needs a digest of the batch's rows from the pinned data file |
| tau2 retail, 114 | One hash order; 12 and 36 are its start | 12 × 9 and 6. Standard is batches 1 to 3 | Planned. The panel needs the number of its tasks that pass when nothing is done, which only the harness can count |
| IFBench, 300 | The 30 are a draw of their own, not the start of the 100: 16 are in both | 30 × 10: the 30 first, so that every quick run so far is batch 1, then the other 270 by a hash of each id (`order`) | Planned. Needs a digest of the rows. The 100 cut across batches, so the standard tier needs 90 or a new order |
| MRCR, 98 of one bin | One hash order; 24 and 48 are its start | 24, 24, 24, 26. Standard is batches 1 and 2 | None: the quick tier does not ask MRCR, so there is no first batch. A decision |
| MMLU-Pro, 200 of 1,000, shown | One hash order | 50 × 4, or more of the 1,000 | Not planned: only the full tier asks it |
| BBEH mini, 115, shown | Five questions in each of 23 tasks | One question from each task: five batches of 23 | Not planned |
| SciCode, shown | Whole problems in a hash order | Whole problems, never single steps | Not planned |
| AutomationBench, on request | The first tasks of each domain after the harness's own shuffle | **Cannot be batched**: the harness takes a seed and a number of tasks for each domain, not which tasks. A later batch would have to ask the earlier tasks again | A problem if it takes tau2 retail's place as planned |

Batch 1 is the quick panel itself, so every quick run made so far is a batch 1. A standard or full run counts as
the batches it holds whole (`covers`): `pool` goes by the questions, not by a label.

**The end of a benchmark.** A batch number beyond a benchmark's last batch leaves that benchmark out of the run,
and the report says so. Benchmarks end at different batches (GPQA Diamond after 4, LiveCodeBench after 6, IFBench
and tau2 retail after 10), so later runs are shorter. Wrapping to batch 1 with another seed is described above
and not built.

**Quick, standard and full.** They stay. A batch run is a quick-sized run of other questions, and `--batch`
goes with `--tier quick` only. A standard run is batches 1 and 2 of GPQA Diamond and 1 to 3 of LiveCodeBench and
tau2 retail, and would be 1 to 3 of IFBench after its panel is drawn anew.

### How a run names its batch and its setup

(As the prototype had it. Since `candidate.6` the lane's code digest is no part of the setup where a run records a
scoring version, `identity.runner.scoring_version` from `public_harness_scoring.py`: see [above](#what-candidate6-built).
A batch run's report has the run's own format name.)

- **The batch** is the panel: its name (`gpqa-diamond-batch-2-v1`) and the digest of its questions, which the
  lane already records for every run (`panel_sha256`). The run's setup also holds `"batch": 2`, and its report
  says for each benchmark which questions these are: `"first_question": 51, "last_question": 100,
  "of_questions": 198`. The text report has a line `Batch     2: GPQA Diamond questions 51 to 100 of 198`.
- **The setup** of one benchmark's run is eleven things (`setup_of`), and two runs are pooled only if all are
  equal. From the lane's own record of the run: the model file's sha256, the mode, the sampler's settings, the
  request settings (thinking switch, sampler chain, reply limit as sent), the reply limit, the context, the
  benchmark tools (harness, lock file, package versions, digest of the questions, the kind of sandbox), where the
  model's programs ran, and the digest of the lane's code. From the folder: the server's build (`b13368`, not the
  platform's archive) and for tau2 retail the customer.
- **Not part of the setup, on purpose:** the machine, the seed, how many questions were asked at once, the
  cards, ports, time budgets, the model's label and the Runner's commit. None changes what a model is asked or
  what its replies are drawn from. `pool` names the ones that differ and pools all the same. What the sampling
  counts as is part of the setup since `candidate.11`: the card counts as the processor only for a plain sampler. Since
  `candidate.16` a setup again has [every reply limit in order](capability_index_run.md#matched-by-every-limit), and the
  context at the last one. A server given by `--server-binary` is known by the digests of its file and the libraries beside it. Whether tau2 retail's model
  got its [earlier reasoning](capability_index_run.md#earlier-reasoning) back is part of the benchmark tools. The types of the KV cache are part of the setup too, because they change what is computed.
  One queue is no other setup where the tier asks every question once, as in index v0.2. In the candidates before it a queue also decided whether a question was asked again and with which context, so there it is one.
- **Not tested:** that the same server build on another kind of machine (CUDA, Metal, a processor) gives the
  same distribution of answers. The way to test it is a repeat of one batch there.

A report whose run asked a batch carries its own format name, `infergrade.capability_index_run.batches_prototype_1`,
by the rule above `VERSION`: its index is over other questions than its tier's. A run without `--batch` is
unchanged, byte for byte in its records. The pooled report is `infergrade.capability_index_pool.prototype_1`.

### How the next batch is chosen

**On one machine.** `--batch next` reads the run folders beside this run's own (`index-runs/`, or the folder
that holds `--output`). A folder counts for this setup when its model label, sampler, mode and reply limits are
this run's. For each benchmark it notes the batches that such folders hold with a score, a standard run's
included. The batch asked is the lowest of which something is still to be asked, and what is held already is
left out with the folder's name. A run that was stopped is continued by the same command. When nothing is left,
the command says so and names `pool`. `pool` holds the runs to one setup as a whole, also where they asked different benchmarks: the definition of the index that each run recorded when it was asked, by name and SHA-256 (a run without that record is left out, whatever a later report says), mode, sampler, what the sampling counts as, level of reasoning, server build or the digests
of a server given by hand, the types of the KV cache, a reply limit given by hand, and the context. Each benchmark has a server of its own, so its
log alone says its cache types. Where a folder's other benchmarks show them and one does not, that one is in no pool. A folder that shows none is alike only with another such folder, and the reason says `not recorded`. It pools the largest set of runs that agree, in whatever order they are named, and refuses where two sets are of one size. Tiers of one definition pool as before. A score whose sampling is not known (`unknown`, `both` or not recorded) is in no pool, and its run's own
report stands. A benchmark's own part (its limit, tools, sandbox
and scoring version) is checked within that benchmark. `compare` and `--batch next` go by the same function. `pool` begins with the runs that it left out, and where fewer than two runs of one setup remain it prints no index, says why and ends with
exit code 2. This first check is by label; `pool` then checks the whole setup from
what the lane recorded.

**Through a Hub (described only, nothing built).** The Hub would keep, for each setup digest and benchmark, a
ledger of batches: free, lent to a machine until a time, or done, with how many runs. A machine asks for work
for a model file; the Hub lends the lowest batch that is neither done nor lent, so a setup's batches fill in
order and any two setups share whole batches. A loan that is not returned in time is free again. Two results for
one batch are both kept: they are a repeat. About one loan in five should be a repeat of a done batch on another
machine, which is what shows a setup that differs without its record saying so. A new model always starts at
batch 1. The Runner computes the setup digest; nobody types it.

### The statistics

Write `p_i` for the chance that a setup answers question `i` right in one asking, `P` for their mean over the
`N` questions of a benchmark, `B` for the variance of the `p_i` between questions and `W` for the mean of
`p_i (1 - p_i)`, the variation within a question from run to run. Then `P (1 - P) = B + W`.

**A pooled score.** Batches hold different questions, so `K` batches of one setup are one sample of `n`
questions drawn without replacement, each asked once. The pooled score is the share right among them. Its
variance is

```
W / n  +  (B / n) × (N - n) / (N - 1)
```

- While `n` is small beside `N` this is `P (1 - P) / n`, which is what Wilson's interval uses. The prototype
  prints Wilson's interval over all pooled questions.
- **The correction for a finite benchmark applies to `B` alone.** With every question asked (`n = N`) the
  variance is `W / N`, not zero: each question was still answered once, and another run would answer some
  differently. Wilson's interval is then too wide by the factor `√(W / (B + W))`.
- **`W` is measured by asking the same questions twice:** the share of grades that change is `2W`. Here
  (section D below) 14% to 23% changed, so `W` is 0.07 to 0.12 beside a `P (1 - P)` of 0.21 to 0.25: a third to
  a half. The three runs of the same 50 questions that gave 52, 56 and 62 have a spread of 5 points where
  `√(W / 50)` predicts 4 to 5. So at full coverage the true interval is about 60% to 70% of Wilson's: for GPQA
  Diamond's 198 at 50%, ±4.0 to ±4.9 in place of ±6.9.
- **What the prototype does:** no correction. The interval is right for few batches and too wide, never too
  narrow, for many. A corrected interval needs `W`, which a pool has once it holds repeats.
- **A question asked by several runs** counts once, with the mean of its grades. The interval is then from the
  spread of the questions with Student's t, as for MRCR.
- **What the interval is about.** Read as "this model on questions of this kind", no correction ever applies and
  Wilson's interval is exact. Read as "this model on this benchmark", the correction above applies. The index
  asks the first question.

**Batch-to-batch variation.** Two batches of `b` questions differ by chance with a standard deviation of
`√(2 P (1 - P) / b)`: 10 points for 50 questions at 55%. Batches 10 to 20 points apart are ordinary, and the
real ones were (46% and 64% for one setup). `pool` compares each run with the others of its setup and says when
it lies 3 or more standard errors away. That finds a batch of 50 only when it is about 24 points off, so it
finds a broken run and not a changed reply limit. Better signs of a changed setup, not built: the share of
replies cut off and the median reply length, which move far less by chance than a score does.

**Comparing two models.** On the batches both asked, the difference is paired: what both got right or wrong
cancels, and the lane's interval for paired results applies. Its variance is
`(D + W_a + W_b) / n`, with `D` the variance between questions of `p_a - p_b`: pairing removes what the two
models have in common and none of their run-to-run variation. On batches that only one of them asked, the
difference is unpaired, with variance `P_a (1 - P_a) / n_a + P_b (1 - P_b) / n_b`. The two estimates are of the
same difference and independent, so they can be combined with weights of one over each variance. On the real
runs that mix was liberal with few questions (it called 3 of 24 cuts of one near-zero difference clear), because
the weights are themselves estimated. **`compare` therefore stays as it is: paired, on shared questions only.**
With batches asked in order that is the smaller of the two models' numbers of batches.

**The index.** Each benchmark's pooled score and interval go into the index as a single run's do
(`together`): the benchmarks' questions are independent samples. Benchmarks may be covered to different depths.
At 50% everywhere, without correction:

| Batches | Questions: GPQA Diamond, IFBench, LiveCodeBench, tau2 retail | Each score ± | Index ± |
|---|---|---|---|
| 1 | 50, 30, 30, 12 | 13.4, 16.8, 16.8, 24.6 | 9.2 |
| 2 | 100, 60, 60, 24 | 9.6, 12.3, 12.3, 18.6 | 6.8 |
| 3 | 150, 90, 90, 36 | 7.9, 10.1, 10.1, 15.5 | 5.6 |
| 4 | 198, 120, 120, 48 | 6.9, 8.8, 8.8, 13.6 | 4.9 |
| 6 | 198, 180, 168, 72 | 6.9, 7.2, 7.5, 11.3 | 4.2 |
| 10 | 198, 300, 168, 114 | 6.9, 5.6, 7.5, 9.0 | 3.7 |

A pooled index is compared only with a pooled index of the same batches.

### The prototype

- `run --batch N` and `plan --batch N` (with `--tier quick`): the batch's panel in place of the tier's for each
  benchmark that has one. A benchmark without a panel for that batch is left out with the reason, and the index
  is an estimate that names it. The default folder is `index-runs/<model>-quick-batch-N`. One folder holds one
  batch.
- `run --batch next`: as described above.
- The batch is in `index-run.json` (`setup.batch`), in `index-report.json` (`batch`, and `batch` on each row)
  and in the text report. The page is unchanged.
- `pool RUN...` prints one report over the folders and writes nothing into them; `--json` writes it to a file.
  The first folder says what the setup is. A benchmark's run with another setup is left out with the parts that
  differ, for example `reply limits (16,384; 32,768 tokens)`. So is one without a counted score. It ends with 0 when
  there is a pooled index and 2 when there is none.
- `scripts/capability_index_panels.py --only gpqa-diamond-batch` writes and checks the three GPQA Diamond batch
  panels from the complete panel's file.
- Code: `python/runner-core/src/infergrade/capability_index_batches.py`, and small additions in
  `capability_index.py`. The lane's code is untouched. Tests: `test_capability_index_batches.py`.

**Not verified:** no model has been asked a batch. The GPQA Diamond batch panels have the complete panel's
fields and digests, and no harness has loaded one. A pooled comparison of two models over several folders each
is not built: `compare` takes one folder for each model.

### The test on real runs

Read-only, from `output/develop-claude-index/rental/` of the `develop-claude` worktree. Every finished run there
with 100 or more questions of one benchmark for one setup was used:

- `machine2-4090/effects-runs/spark-ladder`: Spark-X2.6-4B at Q8_0, Q4_K_M, Q3_K_M and Q2_K, each with
  `mmlu-pro-compare-200-v1` (200 questions) and `bfcl-single-turn-120-v1` (120). Its `ifbench-100-v1` runs have
  no grades and were not used.

And for run-to-run variation and for other models, the smaller runs: `machine1-3090/spark-quick-c4` and
`spark-quick-c4-again` (one setup twice), and the quick runs of three models on machines 4, 5 and 7.

**A. Batches against the whole (MMLU-Pro, batches of 50).**

| Setup | Whole 200 | Batches 1 to 4 | Pooled after 1, 2, 3 | Wilson ± after 1, 2, 3, 4 | Random samples of 50, 100, 150: middle 95% |
|---|---|---|---|---|---|
| Q8_0 | 55.5 | 58, 60, 48, 56 | 58.0, 59.0, 55.3 | 13.2, 9.5, 7.9, 6.8 | 44 to 68, 49 to 62, 51.3 to 59.3 |
| Q4_K_M | 54.5 | 64, 46, 52, 56 | 64.0, 55.0, 54.0 | 12.9, 9.6, 7.9, 6.8 | 42 to 66, 48 to 61, 50.7 to 58.7 |
| Q3_K_M | 52.5 | 58, 54, 50, 48 | 58.0, 56.0, 54.0 | 13.2, 9.5, 7.9, 6.9 | 40 to 64, 46 to 59, 48.7 to 56.7 |
| Q2_K | 30.5 | 24, 36, 24, 38 | 24.0, 30.0, 28.0 | 11.6, 8.8, 7.1, 6.3 | 20 to 42, 24 to 37, 26.7 to 34.0 |

Every pooled figure lies inside the random samples' range, and every whole-panel score inside every pooled
interval. The batches' spread (3.8 to 6.5 points) is what the draw alone predicts (5.7 to 6.1); a test of
"one common rate" gives 1.2 to 4.0 where 7.8 would be unusual.

**With the answers held fixed, three ways to spend the next runs** (error of the pooled score against the whole
200, Q8_0, in points):

| Runs of 50 | The next batch | A fresh random sample each time | The same batch again |
|---|---|---|---|
| 2 | 3.6 (100 questions) | 3.9 (88 distinct) | 6.1 (50) |
| 3 | 2.1 (150) | 3.0 (116) | 6.1 (50) |
| 4 | 0.0 (200) | 2.4 (137) | 6.1 (50) |

Fresh random samples overlap, so they cover less. This table ignores run-to-run variation: in truth the same
batch again does narrow the run-to-run part, and the next batch does not reach zero.

**B. A panel in blocks (BFCL single-turn, batches of 30).** In the panel's own order, Q2_K: 70.0, 13.3, 40.0,
26.7 against 37.5 for the whole, a spread of 21 points where the draw predicts 7.7, and the first batch lies
above everything that random samples of 30 gave. With three questions of each category in each batch: 43.3,
40.0, 30.0, 36.7. The other three setups show the same, less sharply.

**C. Two setups, paired on shared batches against unpaired on different ones** (Q8_0 minus the other, points;
the ± is the mean half-width of the 95% interval):

| | Whole panel, paired | One batch each: same, ± | One batch each: different, ± | Two batches each: same, ± | Two each: none shared, ± | Two each: one shared, ± |
|---|---|---|---|---|---|---|
| MMLU-Pro, Q4_K_M | +1.0 (-5.0 to +7.1) | 12.7 | 18.7 | 8.7 | 13.5 | 10.5 |
| MMLU-Pro, Q3_K_M | +3.0 (-2.7 to +8.8) | 12.4 | 18.8 | 8.4 | 13.5 | 10.3 |
| MMLU-Pro, Q2_K | +25.0 (+18.4 to +32.0) | 13.8 | 18.1 | 9.7 | 13.0 | 11.0 |
| BFCL, Q4_K_M | +5.0 (-2.1 to +12.5) | 16.3 | 22.0 | 10.8 | 15.9 | 13.0 |
| BFCL, Q3_K_M | +16.7 (+9.1 to +25.1) | 16.8 | 22.6 | 11.4 | 16.4 | 13.4 |
| BFCL, Q2_K | +35.8 (+25.6 to +45.7) | 19.5 | 22.2 | 14.2 | 16.1 | 14.5 |

The paired interval is 62% to 88% as wide. The error of the estimate against the whole panel's difference was
smaller for the paired cuts in four of the six rows with two batches each, and slightly larger in the other two
(both BFCL). The
Q8_0 to Q3_K_M difference on BFCL was clear in all 6 paired cuts of two batches and in 3 of 6 unpaired ones.
Different models on the quick panels: the paired interval was 61%, 77% and 89% of the unpaired on GPQA Diamond's
50 (three pairs of models), 90% on IFBench's 30 and 67% on LiveCodeBench's 30.

Q8_0 and Q4_K_M differ on 36 of 200 answers (18%). One setup asked twice differs on 14% to 23% (below). So this
panel cannot tell that pair from one setup asked twice, with or without batches.

**D. One setup asked twice** (Spark-X2.6-4B Q4_K_M, the same machine, seed and settings):

| Benchmark | Questions | Scores | Grades that changed | Run-to-run share of a score's variance |
|---|---|---|---|---|
| IFBench | 30 | 40.0, 50.0 | 7 (23%) | 47% |
| MMLU-Pro | 28 | 71.4, 64.3 | 4 (14%) | 33% |
| BBEH mini | 23 | 39.1, 34.8 | 5 (22%) | 47% |

The second folder's BFCL and tau2 retail replies are identical to the first's, reply for reply, so they were not
asked again and say nothing here. These are 81 questions of one small model: the share is a first measurement.

### What it costs

- Panel files: 3 made, about 23 more for LiveCodeBench, tau2 retail and IFBench, plus MRCR's, and a rule for
  each stratified benchmark. Three benchmarks' files have to be written where their harness is prepared.
- A new definition file: IFBench's order, the standard tier's IFBench panel, MRCR in batch runs or not.
- Two more report formats, and a reader in the Hub for each.
- A pooled comparison, which is not built.
- The desktop app's list of bundled files names panels one by one; batch panels are not in it.
- A Hub ledger with loans, expiry and repeats.
- `next` matches folders by label before anything is asked. A relabelled file starts again at batch 1.
- The lane's code digest is part of the setup, so every change to the lane starts new pools. That is safe and
  wasteful.

### For the owner to decide

1. **May a Hub show an index pooled across other people's machines, and under what label?** The mechanical check
   holds only as far as each machine's Runner reports its setup truthfully. A suggested label: "pooled from N runs
   on M machines, batches 1 to K", never beside single-run indexes without it.
2. **How strict "the same lane code" is.** The digest of the lane's code, as here, or a hand-kept number that
   changes only when a change can move a score.
3. **Whether batch runs ask MRCR**, which adds 24 long conversations to each short run, or whether MRCR stays
   out of short runs and is never pooled.
4. **IFBench's panels**: keep the 30 as batch 1 and draw the rest by hash, as planned here, or draw one new order
   and let the existing quick runs go.
5. **AutomationBench**: if it takes tau2 retail's place, tool use cannot be batched until its tasks can be named
   to the harness. That needs a change in the lane.
6. **Whether deliberate repeats are worth their cost**: one run in five that narrows nothing by itself, and is
   the only check on the pool's main assumption.
7. **Whether the tiers become numbers of batches** in the next definition.
